"""Chunked SAML-D preparation and immutable, memory-mapped graph snapshots."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Iterable
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SAML_COLUMNS = (
    "Date", "Time", "Sender_account", "Receiver_account", "Amount",
    "Payment_currency", "Received_currency", "Sender_bank_location",
    "Receiver_bank_location", "Payment_type", "Is_laundering", "Laundering_type",
)
TYPE_NAMES = (
    "Behavioural_Change_1", "Behavioural_Change_2", "Bipartite",
    "Cash_Withdrawal", "Cycle", "Deposit-Send", "Fan_In", "Fan_Out",
    "Gather-Scatter", "Layered_Fan_In", "Layered_Fan_Out", "Over-Invoicing",
    "Scatter-Gather", "Single_large", "Smurfing", "Stacked Bipartite", "Structuring",
)
SPLITS = ("train", "val", "test")
RELATIONS = (("node", "to", "node"), ("node", "rev_to", "node"))
FEATURE_NAMES = ("elapsed_seconds", "Amount", "Received_currency", "Payment_type")
CONTEXT_POLICY = "target_time_strict_past_v1"
PARSER_VERSION = "samld-csv-v2"
FEATURE_VERSION = "causal-ports-codebooks-prefix64-v1"
SAMPLER_VERSION = "directional-csc-disjoint-strict-past-v1"
KNOWN_CSV_SHA256 = "5b71ce2ea7b47fe6f19da1aa151776b04ec74560a852c2c077df91d20b8b4ef9"
RAW_DTYPE = np.dtype([
    ("event_time", "<i8"), ("available_at", "<i8"), ("src", "<i4"), ("dst", "<i4"), ("amount", "<f8"),
    ("received_currency", "<i4"), ("payment_type", "<i4"),
    ("binary", "i1"), ("type_id", "i1"),
])
TYPE_IDS = {name: i for i, name in enumerate(TYPE_NAMES)}
SPLIT_SCHEMA = pa.schema([
    ("transaction_id", pa.string()), ("source_row", pa.int64()),
    ("event_time", pa.timestamp("s", tz="UTC")), ("split", pa.string()),
])
_PUBLISHED_FILES = (
    "dataset_manifest.json", "split_manifest.json", "type_schema.json",
    "context_features.json", *(f"splits/{name}.parquet" for name in SPLITS),
)


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream) -> str:
    digest = sha256()
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _json_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _json_write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _utc_iso(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), timezone.utc).isoformat().replace("+00:00", "Z")


def _first_error(mask: np.ndarray, first_row: int, reason: str) -> None:
    failures = np.flatnonzero(mask)
    if len(failures):
        raise ValueError(f"CSV source_row {first_row + failures[0]}: {reason}")


def _parse_time(frame: pd.DataFrame, zone: ZoneInfo, first_row: int) -> np.ndarray:
    date_time = frame["Date"] + "T" + frame["Time"]
    parsed = pd.to_datetime(date_time, format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    _first_error(parsed.isna().to_numpy(), first_row, "invalid Date or Time (expected YYYY-MM-DD and HH:MM:SS)")
    if zone.key != "UTC":
        parsed = parsed.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        _first_error(parsed.isna().to_numpy(), first_row, f"ambiguous or nonexistent time in {zone.key}")
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed.to_numpy(dtype="datetime64[s]").astype(np.int64)


def _availability(frame: pd.DataFrame, event_time: np.ndarray, zone: ZoneInfo, first_row: int) -> np.ndarray:
    if "available_at" not in frame:
        return event_time
    result = event_time.copy()
    for index, value in enumerate(frame["available_at"]):
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(value)
            if len(value) < 19 or parsed.microsecond:
                raise ValueError("expected an ISO 8601 timestamp at integer-second precision")
            if parsed.tzinfo is None:
                first = parsed.replace(tzinfo=zone, fold=0)
                second = parsed.replace(tzinfo=zone, fold=1)
                if first.utcoffset() != second.utcoffset():
                    raise ValueError(f"ambiguous or nonexistent local time in {zone.key}")
                parsed = first
            result[index] = int(parsed.timestamp())
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"CSV source_row {first_row + index}: invalid available_at ({exc})") from exc
    return result


def _encode(values: pd.Series, mapping: dict[str, int]) -> np.ndarray:
    return np.fromiter((mapping.setdefault(value, len(mapping)) for value in values), dtype=np.int32, count=len(values))


def _records(rows, header, first_row: int, zone: ZoneInfo, accounts, categories, require_labels: bool):
    for offset, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(f"CSV source_row {first_row + offset}: {len(row)} values for {len(header)} columns")
    frame = pd.DataFrame(rows, columns=header, dtype=object)
    required = SAML_COLUMNS if require_labels else SAML_COLUMNS[:-2]
    for field in required:
        _first_error(frame[field].str.strip().eq("").to_numpy(), first_row, f"empty {field}")

    parsed = np.empty(len(frame), dtype=RAW_DTYPE)
    parsed["event_time"] = _parse_time(frame, zone, first_row)
    parsed["available_at"] = _availability(frame, parsed["event_time"], zone, first_row)
    parsed["amount"] = pd.to_numeric(frame["Amount"], errors="coerce").to_numpy(dtype=np.float64)
    _first_error(~np.isfinite(parsed["amount"]), first_row, "Amount must be a finite number")
    parsed["src"] = _encode(frame["Sender_account"], accounts)
    parsed["dst"] = _encode(frame["Receiver_account"], accounts)
    parsed["received_currency"] = _encode(frame["Received_currency"], categories["Received_currency"])
    parsed["payment_type"] = _encode(frame["Payment_type"], categories["Payment_type"])
    parsed["binary"] = -1
    parsed["type_id"] = -1
    if require_labels:
        flags = frame["Is_laundering"].str.strip()
        names = frame["Laundering_type"].str.strip()
        type_ids = names.map(TYPE_IDS).fillna(-1).to_numpy(dtype=np.int8)
        _first_error(~flags.isin(["0", "1"]).to_numpy(), first_row, "Is_laundering must be 0 or 1")
        positive = flags.eq("1").to_numpy()
        _first_error(positive & (type_ids < 0), first_row, "unknown laundering type for positive transaction")
        _first_error(~positive & (type_ids >= 0), first_row, "positive laundering type on normal transaction")
        parsed["binary"] = positive
        parsed["type_id"] = type_ids
    return parsed, frame


def _record_table(frame, fields, source_rows, schema):
    columns = [pa.array(source_rows)]
    columns.extend(pa.array(frame[field], type=pa.string()) for field in fields)
    return pa.Table.from_arrays(columns, schema=schema)


def _open_csv(stack, path, require_labels):
    stream = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
    reader = csv.reader(stream, strict=True)
    header = next(reader, None) or []
    if len(header) != len(set(header)):
        raise ValueError(f"CSV has duplicate column names: {path.name}")
    if "source_row" in header:
        raise ValueError("CSV column source_row is reserved for its original record number")
    required = SAML_COLUMNS if require_labels else SAML_COLUMNS[:-2]
    missing = sorted(set(required) - set(header))
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")
    return reader, header


def _parse_csv(csv_path: Path, stage: Path, zone: ZoneInfo, require_labels: bool, chunk_size: int, history_path):
    accounts: dict[str, int] = {}
    categories = {name: {} for name in FEATURE_NAMES[2:]}
    row_count = 0
    with ExitStack() as stack:
        numbers = stack.enter_context((stage / "parsed.bin").open("wb"))
        reader, header = _open_csv(stack, csv_path, require_labels)
        history_reader, history_header = _open_csv(stack, history_path, False) if history_path else (None, [])
        union = list(dict.fromkeys([*history_header, *header]))
        raw_fields = [name for name in union if name not in SAML_COLUMNS[-2:]]
        label_fields = [name for name in union if name in SAML_COLUMNS[-2:]]
        raw_schema = pa.schema([("source_row", pa.int64()), *((field, pa.string()) for field in raw_fields)])
        label_schema = pa.schema([("source_row", pa.int64()), *((field, pa.string()) for field in label_fields)])
        with pq.ParquetWriter(stage / "raw_transactions.parquet", raw_schema, compression="zstd") as raw_out, \
                pq.ParquetWriter(stage / "raw_labels.parquet", label_schema, compression="zstd") as label_out:
            history_rows = 0
            inputs = [(reader, header, require_labels)]
            if history_reader is not None:
                inputs.insert(0, (history_reader, history_header, False))
            for source_reader, source_header, supervised in inputs:
                first = row_count
                while True:
                    rows = []
                    local_first = row_count - first + 1
                    try:
                        for row in islice(source_reader, chunk_size):
                            rows.append(row)
                    except csv.Error as exc:
                        raise ValueError(f"CSV source_row {local_first + len(rows)}: {exc}") from exc
                    if not rows:
                        break
                    parsed, frame = _records(rows, source_header, local_first, zone, accounts, categories, supervised)
                    parsed.tofile(numbers)
                    source_rows = np.arange(row_count + 1, row_count + 1 + len(rows), dtype=np.int64)
                    frame = frame.reindex(columns=union, fill_value="")
                    raw_out.write_table(_record_table(frame, raw_fields, source_rows, raw_schema))
                    if label_fields:
                        label_out.write_table(_record_table(frame, label_fields, source_rows, label_schema))
                    row_count += len(rows)
                if source_reader is history_reader:
                    history_rows = row_count
                    if history_rows == 0:
                        raise ValueError("Observed history CSV contains no transactions")
    if row_count == history_rows:
        raise ValueError("CSV contains no transactions")
    account_schema = pa.schema([("node_id", pa.int32()), ("account", pa.string())])
    with pq.ParquetWriter(stage / "accounts.parquet", account_schema, compression="zstd") as output:
        items = iter(accounts)
        for start in range(0, len(accounts), chunk_size):
            values = list(islice(items, chunk_size))
            node_ids = np.arange(start, start + len(values), dtype=np.int32)
            output.write_table(pa.Table.from_arrays([node_ids, pa.array(values)], schema=account_schema))
    return row_count, header, len(accounts), categories, history_rows, history_header


def _load_array(directory: Path, name: str, mode: str = "r") -> np.ndarray:
    return np.load(directory / f"{name}.npy", mmap_mode=mode, allow_pickle=False)


def _order_accounts(stage: Path, sources, destinations, node_count: int, chunk_size: int):
    first_use = np.full(node_count, 2 * len(sources), dtype=np.int64)
    for start in range(0, len(sources), chunk_size):
        block = slice(start, start + chunk_size)
        endpoints = np.column_stack((sources[block], destinations[block])).ravel()
        codes, first = np.unique(endpoints, return_index=True)
        first_use[codes] = np.minimum(first_use[codes], 2 * start + first)
    remap = np.empty(node_count, dtype=np.int32)
    remap[np.argsort(first_use, kind="stable")] = np.arange(node_count, dtype=np.int32)
    for start in range(0, len(sources), chunk_size):
        block = slice(start, start + chunk_size)
        sources[block] = remap[sources[block]]
        destinations[block] = remap[destinations[block]]
    raw_path = stage / "accounts.parquet"
    mapped_path = stage / "accounts_sorted_ids.parquet"
    account_keys = np.lib.format.open_memmap(
        stage / "account_key.npy", mode="w+", dtype=np.uint64, shape=(node_count,),
    )
    with pq.ParquetFile(raw_path) as raw_accounts, \
            pq.ParquetWriter(mapped_path, raw_accounts.schema_arrow, compression="zstd") as output:
        for batch in raw_accounts.iter_batches(batch_size=chunk_size):
            ids = remap[batch.column(0).to_numpy()]
            account_keys[ids] = np.fromiter(
                (int.from_bytes(sha256(account.encode("utf-8")).digest()[:8], "little")
                 for account in batch.column(1).to_pylist()),
                dtype=np.uint64, count=len(batch),
            )
            output.write_batch(pa.RecordBatch.from_arrays([pa.array(ids), batch.column(1)], schema=batch.schema))
    mapped_path.replace(raw_path)


def _sort_and_store(stage: Path, row_count: int, node_count: int, categories, history_rows: int, chunk_size: int):
    raw = np.memmap(stage / "parsed.bin", dtype=RAW_DTYPE, mode="r", shape=(row_count,))
    order = np.argsort(raw["event_time"], kind="stable")
    outputs = {
        name: np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=RAW_DTYPE[name], shape=(row_count,))
        for name in RAW_DTYPE.names
    }
    source_row = np.lib.format.open_memmap(stage / "source_row.npy", mode="w+", dtype=np.int64, shape=(row_count,))
    record_key = np.lib.format.open_memmap(stage / "record_key.npy", mode="w+", dtype=np.int64, shape=(row_count,))
    row_position = np.lib.format.open_memmap(stage / "row_position.npy", mode="w+", dtype=np.int64, shape=(row_count,))
    for start in range(0, row_count, chunk_size):
        stop = min(start + chunk_size, row_count)
        indices = order[start:stop]
        rows = raw[indices]
        for name, target in outputs.items():
            target[start:stop] = rows[name]
        record_key[start:stop] = indices + 1
        source_row[start:stop] = np.where(indices < history_rows, indices + 1, indices + 1 - history_rows)
        row_position[indices] = np.arange(start, stop, dtype=np.int64)
    del raw
    (stage / "parsed.bin").unlink()
    del order
    _order_accounts(stage, outputs["src"], outputs["dst"], node_count, chunk_size)

    codebooks, first_observed = {}, {}
    for name, column in (("Received_currency", "received_currency"), ("Payment_type", "payment_type")):
        target = outputs[column]
        mapping = categories[name]
        categories_in_raw_order = list(mapping)
        first_use = np.full(len(mapping), row_count, dtype=np.int64)
        for start in range(0, row_count, chunk_size):
            codes, first = np.unique(target[start:start + chunk_size], return_index=True)
            first_use[codes] = np.minimum(first_use[codes], start + first)
        sorted_codes = np.argsort(first_use, kind="stable")
        remap = np.empty(len(mapping), dtype=np.int32)
        remap[sorted_codes] = np.arange(1, len(mapping) + 1, dtype=np.int32)
        for start in range(0, row_count, chunk_size):
            rows = target[start:start + chunk_size]
            rows[:] = remap[rows]
        codebooks[name] = [categories_in_raw_order[i] for i in sorted_codes]
        first_observed[name] = [
            int(moment) for moment in outputs["event_time"][first_use[sorted_codes]]
        ]
    return codebooks, first_observed


def _split_bounds(times: np.ndarray, require_labels: bool):
    count = len(times)
    if not require_labels:
        return {"train": (0, 0), "val": (0, 0), "test": (0, count)}, []
    t1, t2 = int(times[count * 70 // 100]), int(times[count * 85 // 100])
    first, second = np.searchsorted(times, [t1, t2], side="left").tolist()
    if not 0 < first < second < count:
        raise ValueError("Timestamp ties at the 70% and 85% boundaries leave an empty split")
    if not (times[first - 1] < times[first] and times[second - 1] < times[second]):
        raise ValueError("A timestamp is shared across splits")
    return {"train": (0, first), "val": (first, second), "test": (second, count)}, [t1, t2]


def _ids(digest: str, rows: Iterable[int]) -> tuple[str, ...]:
    prefix = f"TX_{digest}_"
    return tuple(f"{prefix}{row:09d}" for row in rows)


def _transaction_ids(data, source_rows, record_keys):
    history_rows = data["history_rows"]
    if history_rows == 0:
        return _ids(data["csv_sha256"], source_rows)
    history_prefix = f"TX_{data['history_sha256']}_"
    target_prefix = f"TX_{data['csv_sha256']}_"
    return tuple(
        f"{history_prefix if key <= history_rows else target_prefix}{row:09d}"
        for row, key in zip(source_rows, record_keys, strict=True)
    )


def _write_splits(stage: Path, data, bounds, boundaries, require_labels: bool, chunk_size: int):
    times = _load_array(stage, "event_time")
    rows = _load_array(stage, "source_row")
    keys = _load_array(stage, "record_key")
    binary = _load_array(stage, "binary")
    types = _load_array(stage, "type_id")
    positions = _load_array(stage, "row_position")
    split_dir = stage / "splits"
    split_dir.mkdir()
    counts = {}
    digest = data["csv_sha256"]
    for name, (start, stop) in bounds.items():
        path = split_dir / f"{name}.parquet"
        positive, negative = 0, 0
        type_counts = np.zeros(len(TYPE_NAMES), dtype=np.int64)
        with pq.ParquetWriter(path, SPLIT_SCHEMA, compression="zstd", use_dictionary=["split"]) as output:
            for offset in range(start, stop, chunk_size):
                end = min(offset + chunk_size, stop)
                source_rows = rows[offset:end]
                record_keys = keys[offset:end]
                if np.any(record_keys < 1) or np.any(record_keys > len(times)) or not np.array_equal(
                    positions[record_keys - 1], np.arange(offset, end)
                ):
                    raise ValueError("Duplicate or missing source row in the split ordering")
                labels = binary[offset:end]
                positive += int(np.count_nonzero(labels == 1))
                negative += int(np.count_nonzero(labels == 0))
                type_counts += np.bincount(types[offset:end][labels == 1], minlength=len(TYPE_NAMES))
                output.write_table(pa.Table.from_arrays([
                    pa.array(_transaction_ids(data, source_rows, record_keys)), pa.array(source_rows),
                    pa.array(times[offset:end], type=SPLIT_SCHEMA.field("event_time").type),
                    pa.array([name] * (end - offset)),
                ], schema=SPLIT_SCHEMA))
        size = stop - start
        if require_labels and (positive + negative != size or type_counts.sum() != positive):
            raise ValueError(f"Incomplete supervised labels for {name}")
        if require_labels and name in {"val", "test"} and not (positive and negative):
            raise ValueError(f"{name} split must contain normal and anomalous targets: positive={positive}, negative={negative}")
        if pq.ParquetFile(path).metadata.num_rows != size:
            raise ValueError(f"Incomplete Parquet split: {name}")
        counts[name] = {
            "position_start": start, "position_stop": stop, "row_count": size,
            "ratio": size / len(times), "positive_count": positive, "negative_count": negative,
            "unlabeled_count": size - positive - negative, "type_counts": type_counts.tolist(),
            "missing_positive_types": [TYPE_NAMES[i] for i in np.flatnonzero(type_counts == 0)],
            "path": f"splits/{name}.parquet", "sha256": file_sha256(path),
        }
    if sum(split["row_count"] for split in counts.values()) != len(times):
        raise ValueError("Split coverage differs from dataset row count")
    if require_labels and digest == KNOWN_CSV_SHA256 and data["source_timezone"] == "UTC":
        observed = [(entry["row_count"], entry["positive_count"]) for entry in counts.values()]
        expected = [(6_653_394, 6_764), (1_425_730, 1_412), (1_425_728, 1_697)]
        expected_dates = ["2023-05-18T19:28:03Z", "2023-07-05T15:24:42Z"]
        if observed != expected or list(map(_utc_iso, boundaries)) != expected_dates:
            raise ValueError(f"Known SAML-D release failed split verification: {observed}, {boundaries}")
    manifest = {
        "csv_sha256": digest, "history_sha256": data["history_sha256"],
        "policy": "chronological_70_15_15" if require_labels else "observed_prediction_snapshot",
        "boundaries": [_utc_iso(value) for value in boundaries], "boundary_epoch_seconds": boundaries,
        "row_count": len(times), "splits": counts,
    }
    manifest["split_sha256"] = _json_digest(manifest)
    return manifest


def _save_ports(stage: Path, times: np.ndarray, owner: np.ndarray, neighbor: np.ndarray, name: str):
    # Rank distinct neighbors by first event, and give same-time new neighbors the same temporary rank.
    key = (owner.astype(np.uint64) << 32) | neighbor.astype(np.uint64)
    order = np.argsort(key, kind="stable")
    keys = key[order]
    del key
    distinct = np.empty(len(keys), dtype=bool)
    distinct[0] = True
    distinct[1:] = keys[1:] != keys[:-1]
    del keys
    first = order[distinct]
    first_owners = owner[first]
    by_time = np.lexsort((first, first_owners))
    owners_by_time = first_owners[by_time]
    new_owner = np.empty(len(first), dtype=bool)
    new_owner[0] = True
    new_owner[1:] = owners_by_time[1:] != owners_by_time[:-1]
    ranks = np.arange(len(first), dtype=np.int32)
    group_start = np.maximum.accumulate(np.where(new_owner, ranks, 0))
    per_pair = np.empty_like(ranks)
    per_pair[by_time] = ranks - group_start
    first_times = times[first[by_time]]
    new_time = new_owner.copy()
    new_time[1:] |= first_times[1:] != first_times[:-1]
    provisional = np.empty_like(ranks)
    provisional[by_time] = np.maximum.accumulate(np.where(new_time, ranks, 0)) - group_start
    del ranks, group_start, first_times, new_owner, new_time, first_owners, owners_by_time, by_time
    ports = np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=np.int32, shape=(len(order),))
    temporary = np.lib.format.open_memmap(
        stage / f"{name}_target.npy", mode="w+", dtype=np.int32, shape=(len(order),),
    )
    pair_index = np.cumsum(distinct, dtype=np.int32) - 1
    for start in range(0, len(order), 100_000):
        block = slice(start, start + 100_000)
        positions, pairs = order[block], pair_index[block]
        ranks = per_pair[pairs]
        ports[positions] = ranks
        temporary[positions] = np.where(times[positions] == times[first[pairs]], provisional[pairs], ranks)


def _write_csc(directory: Path, source: np.ndarray, destination: np.ndarray, node_count: int, relation: str):
    order = np.argsort(destination, kind="stable")
    offsets = np.empty(node_count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(destination, minlength=node_count), out=offsets[1:])
    np.save(directory / f"{relation}_offsets.npy", offsets, allow_pickle=False)
    np.save(directory / f"{relation}_source.npy", source[order].astype(np.int64), allow_pickle=False)
    np.save(directory / f"{relation}_position.npy", order.astype(np.int32), allow_pickle=False)


def _feature_matrix(times, amount, currency, payment, start_time: int) -> np.ndarray:
    return np.column_stack((times - start_time, amount, currency, payment)).astype(np.float64, copy=False)


def _save_feature_stats(stage: Path, time_origin: int, chunk_size: int):
    arrays = [_load_array(stage, name) for name in ("event_time", "amount", "received_currency", "payment_type")]
    count = len(arrays[0])
    mean = np.lib.format.open_memmap(stage / "prefix_mean.npy", mode="w+", dtype=np.float64, shape=(count + 1, 4))
    std = np.lib.format.open_memmap(stage / "prefix_std.npy", mode="w+", dtype=np.float64, shape=(count + 1, 4))
    mean[0], std[0] = 0, 1
    origin = _feature_matrix(*(values[:1] for values in arrays), time_origin)[0]
    total = np.zeros(4, dtype=np.float64)
    m2 = np.zeros(4, dtype=np.float64)
    previous_mean = np.zeros(4, dtype=np.float64)
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        raw = _feature_matrix(*(values[start:stop] for values in arrays), time_origin) - origin
        n = np.arange(start + 1, stop + 1, dtype=np.float64)[:, None]
        sums = raw.copy()
        sums[0] += total
        np.cumsum(sums, axis=0, out=sums)
        means = sums / n
        # Welford's M2 recurrence avoids subtracting two nearly equal large sums of squares.
        before = np.vstack((previous_mean, means[:-1]))
        contributions = np.maximum((raw - before) * (raw - means), 0)
        contributions[0] += m2
        np.cumsum(contributions, axis=0, out=contributions)
        deviations = np.sqrt(contributions / np.maximum(n - 1, 1))
        deviations[deviations == 0] = 1
        if not np.isfinite(means).all() or not np.isfinite(deviations).all():
            raise ValueError("Non-finite causal feature statistics")
        mean[start + 1:stop + 1], std[start + 1:stop + 1] = means + origin, deviations
        total, m2, previous_mean = sums[-1], contributions[-1], means[-1]


def _build_snapshots(stage: Path, data, split_manifest, codebooks, first_observed, chunk_size: int, time_origin):
    src, dst = _load_array(stage, "src"), _load_array(stage, "dst")
    times = _load_array(stage, "event_time")
    available_at = _load_array(stage, "available_at")
    time_origin = int(times[0]) if time_origin is None else time_origin
    delayed_start = None
    for start in range(0, len(times), chunk_size):
        window = slice(start, start + chunk_size)
        delayed = np.flatnonzero(available_at[window] > times[window])
        if len(delayed):
            delayed_start = int(times[start + delayed[0]])
            break
    _save_ports(stage, times, dst, src, "port_in")
    _save_ports(stage, times, src, dst, "port_out")
    _save_feature_stats(stage, time_origin, chunk_size)
    directory = stage / "adjacency"
    directory.mkdir()
    node_count = data["node_count"]
    _write_csc(directory, src, dst, node_count, "to")
    _write_csc(directory, dst, src, node_count, "rev_to")
    identity = {
        "context_policy": CONTEXT_POLICY, "csv_sha256": data["csv_sha256"],
        "history_sha256": data["history_sha256"], "source_timezone": data["source_timezone"],
        "feature_version": FEATURE_VERSION, "sampler_version": SAMPLER_VERSION,
        "time_origin_epoch_seconds": time_origin,
    }
    snapshot_id = _json_digest(identity)
    snapshots = {}
    for name, split in split_manifest["splits"].items():
        end = split["position_stop"]
        if end == 0:
            continue
        snapshots[name] = {
            **identity, "snapshot_id": snapshot_id, "split": name, "context_rows": end, "node_count": node_count,
            "context_start": _utc_iso(time_origin), "context_start_epoch_seconds": time_origin,
            "context_end": _utc_iso(times[end - 1]), "context_end_epoch_seconds": int(times[end - 1]),
        }
    index_files = [*directory.glob("*.npy"), *stage.glob("*.npy")]
    return {
        **identity, "feature_names": FEATURE_NAMES, "codebooks": codebooks, "snapshots": snapshots,
        "category_first_observed": first_observed, "unknown_category_code": 0,
        "category_code_policy": "first_observation_v1",
        "category_first_observed_basis": "event_time_before_applying_availability",
        "normalization": "strict_past_original_transactions_sample_std_v1",
        "port_numbering": "directional_first_observation_zero_based_v1",
        "first_delayed_event_time": delayed_start,
        "index_hashes": {path.relative_to(stage).as_posix(): file_sha256(path) for path in index_files
                         if path.stem not in {"binary", "type_id"}},
    }


def _build_cache(csv_path, stage, recipe, size, chunk_size, history_path):
    require_labels = recipe["require_labels"]
    zone = ZoneInfo(recipe["source_timezone"])
    row_count, header, node_count, categories, history_rows, history_header = _parse_csv(
        csv_path, stage, zone, require_labels, chunk_size, history_path,
    )
    codebooks, first_observed = _sort_and_store(stage, row_count, node_count, categories, history_rows, chunk_size)
    dataset = {
        "csv_sha256": recipe["csv_sha256"], "byte_size": size, "row_count": row_count, "node_count": node_count,
        "header": header, "source_timezone": zone.key, "parser_version": PARSER_VERSION,
        "target_row_count": row_count - history_rows, "history_rows": history_rows,
        "history_sha256": recipe["history_sha256"], "history_header": history_header,
        "kaggle_version": recipe["kaggle_version"], "require_labels": require_labels,
        "time_source": ["Date", "Time"], "event_time_storage": "UTC epoch seconds",
        "availability_source": "available_at if provided, otherwise event_time",
        "transaction_id_format": "TX_<csv_sha256>_<source_row:09d>",
        "raw_metadata_local": "raw_transactions.parquet", "raw_labels_local": "raw_labels.parquet",
        "raw_local_row_number": "history source rows, followed by prediction source rows",
        "accounts_local": "accounts.parquet",
    }
    times = _load_array(stage, "event_time")
    bounds, boundaries = _split_bounds(times, require_labels)
    del times
    splits = _write_splits(stage, dataset, bounds, boundaries, require_labels, chunk_size)
    features = _build_snapshots(
        stage, dataset, splits, codebooks, first_observed, chunk_size, recipe["feature_time_origin"],
    )
    _json_write(stage / "dataset_manifest.json", dataset)
    _json_write(stage / "split_manifest.json", splits)
    _json_write(stage / "context_features.json", features)
    _json_write(stage / "type_schema.json", {"type_names": TYPE_NAMES, "id_to_name": dict(enumerate(TYPE_NAMES))})
    files = {}
    for path in stage.rglob("*"):
        if path.is_file():
            name = path.relative_to(stage).as_posix()
            files[name] = {"size": path.stat().st_size, "sha256": features["index_hashes"].get(name) or file_sha256(path)}
    _json_write(stage / "cache_manifest.json", {
        "recipe": recipe, "published_sha256": {path: files[path]["sha256"] for path in _PUBLISHED_FILES},
        "files": files,
    })


def _publish(cache: Path, output: Path, manifest: dict):
    if cache.resolve() == output.resolve():
        return
    for name, expected in manifest["published_sha256"].items():
        destination = output / name
        if destination.is_file() and file_sha256(destination) == expected:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            shutil.copyfile(cache / name, temporary)
            if file_sha256(temporary) != expected:
                raise OSError(f"Corrupted publication for {name}")
            os.replace(temporary, destination)
            if file_sha256(destination) != expected:
                raise OSError(f"Published file failed read-back verification: {destination}")
        finally:
            temporary.unlink(missing_ok=True)


def prepare_data(
    csv_path: str | Path, cache_dir: str | Path, output_dir: str | Path | None = None, *, source_timezone: str = "UTC",
    kaggle_version: str | int | None = None, require_labels: bool = True, chunk_size: int = 100_000,
    history_csv_path: str | Path | None = None, expected_history_sha256: str | None = None,
    feature_time_origin: int | None = None,
) -> PreparedData:
    """Validate the source, open the matching local cache, and publish data manifests and splits."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    csv_path, cache_dir = Path(csv_path), Path(cache_dir)
    source_stat = csv_path.stat()
    digest = file_sha256(csv_path)
    history_path = Path(history_csv_path) if history_csv_path is not None else None
    history_stat = history_path.stat() if history_path is not None else None
    history_digest = file_sha256(history_path) if history_path is not None else None
    if expected_history_sha256 is not None and history_digest != expected_history_sha256:
        raise ValueError("Observed history differs from the expected CSV SHA-256")
    if history_path is not None and (require_labels or history_digest == digest or feature_time_origin is None):
        raise ValueError("Prediction history requires a distinct input CSV, require_labels=False, and the model's time origin")
    if feature_time_origin is not None and not isinstance(feature_time_origin, int):
        raise ValueError("feature_time_origin must be an integer epoch second")
    recipe = {
        "csv_sha256": digest, "source_timezone": ZoneInfo(source_timezone).key,
        "require_labels": require_labels, "history_sha256": history_digest, "feature_time_origin": feature_time_origin,
        "context_policy": CONTEXT_POLICY,
        "parsing": PARSER_VERSION, "split": "chronological-70-15-15-v1", "features": FEATURE_VERSION,
        "sampler": SAMPLER_VERSION, "kaggle_version": kaggle_version, "chunk_size": chunk_size,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = (cache_dir / f"samld-{_json_digest(recipe)[:24]}").resolve()
    created = False
    if not cache.exists():
        with TemporaryDirectory(prefix=".samld-building-", dir=cache_dir) as temporary:
            stage = Path(temporary) / "cache"
            stage.mkdir()
            _build_cache(csv_path, stage, recipe, source_stat.st_size, chunk_size, history_path)
            sources = [(csv_path, source_stat)]
            if history_path is not None:
                sources.append((history_path, history_stat))
            for source, original in sources:
                current = source.stat()
                if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
                    raise ValueError(f"Source CSV changed during preparation: {source.name}")
            try:
                stage.rename(cache)
                created = True
            except OSError:
                if not cache.is_dir():
                    raise
    manifest = _json_read(cache / "cache_manifest.json")
    if manifest["recipe"] != recipe:
        raise ValueError(f"Cache recipe mismatch: {cache}")
    for name, info in manifest["files"].items():
        path = cache / name
        if not path.is_file() or path.stat().st_size != info["size"] or (not created and file_sha256(path) != info["sha256"]):
            raise ValueError(f"Local cache is incomplete or damaged: {path}")
    if output_dir is not None:
        _publish(cache, Path(output_dir), manifest)
    return PreparedData(cache)


class PreparedData:
    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.dataset_manifest = _json_read(self.cache_dir / "dataset_manifest.json")
        self.split_manifest = _json_read(self.cache_dir / "split_manifest.json")
        self.snapshot_features = _json_read(self.cache_dir / "context_features.json")
        if self.snapshot_features.get("context_policy") != CONTEXT_POLICY:
            raise ValueError("The prepared cache uses a different context policy")
        self.bounds = {
            name: (part["position_start"], part["position_stop"])
            for name, part in self.split_manifest["splits"].items()
        }
        self._arrays = {}

    def __getstate__(self):
        return {**self.__dict__, "_arrays": {}}

    def __len__(self):
        return self.dataset_manifest["row_count"]

    def close(self) -> None:
        """Release cached array views before deleting the cache on Windows."""
        self._arrays.clear()

    def array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = _load_array(self.cache_dir, name)
        return self._arrays[name]

    @property
    def source_row(self):
        return self.array("source_row")

    @property
    def record_key(self):
        return self.array("record_key")

    @property
    def prediction_positions(self):
        """Chronological positions belonging to the primary prediction CSV."""
        if self.dataset_manifest["require_labels"]:
            raise ValueError("Prediction positions apply to unlabeled snapshots")
        return np.flatnonzero(self.record_key > self.dataset_manifest["history_rows"])

    @property
    def event_time(self):
        return self.array("event_time")

    @property
    def binary(self):
        return self.array("binary")

    @property
    def type_id(self):
        return self.array("type_id")

    def transaction_ids(self, positions: Iterable[int]) -> tuple[str, ...]:
        index = np.asarray(list(positions) if not isinstance(positions, np.ndarray) else positions, dtype=np.int64)
        if np.any(index < 0) or np.any(index >= len(self)):
            raise IndexError("Transaction position is outside the dataset")
        return _transaction_ids(self.dataset_manifest, self.source_row[index], self.record_key[index])

    def positions_for_ids(self, transaction_ids: Iterable[str]) -> np.ndarray:
        manifest = self.dataset_manifest
        history_rows = manifest["history_rows"]
        sources = {manifest["csv_sha256"]: (history_rows, manifest["target_row_count"])}
        if history_rows:
            sources[manifest["history_sha256"]] = (0, history_rows)
        rows = []
        for transaction_id in transaction_ids:
            marker, _, identity = transaction_id.partition("_")
            digest, _, row = identity.partition("_")
            if marker != "TX" or digest not in sources or not row.isascii() or not row.isdecimal() or len(row) < 9:
                raise ValueError(f"Transaction ID does not belong to this CSV: {transaction_id}")
            number = int(row)
            offset, size = sources[digest]
            if number < 1 or number > size or row != f"{number:09d}":
                raise ValueError(f"Transaction ID is outside this CSV: {transaction_id}")
            rows.append(offset + number - 1)
        return self.array("row_position")[np.asarray(rows, dtype=np.int64)]

    def snapshot(self, split: str) -> Snapshot:
        try:
            metadata = self.snapshot_features["snapshots"][split]
        except KeyError as exc:
            raise ValueError(f"Snapshot is unavailable: {split}") from exc
        return Snapshot(data=self, split=split, metadata=metadata)


@dataclass
class Snapshot:
    data: PreparedData
    split: str
    metadata: dict

    @property
    def snapshot_id(self) -> str:
        return self.metadata["snapshot_id"]

    @property
    def end(self) -> int:
        return self.metadata["context_rows"]

    @property
    def context_end(self) -> int:
        return self.metadata["context_end_epoch_seconds"]

    def adjacency(self, relation: str):
        directory = self.data.cache_dir / "adjacency"
        return tuple(_load_array(directory, f"{relation}_{field}") for field in ("offsets", "source", "position"))

    def context(self, cutoff: int, indexes) -> TargetContext:
        return TargetContext(self.data, cutoff, indexes)


class TargetContext:
    """Visible history and feature state before the target's event-time cutoff."""

    def __init__(self, data: PreparedData, cutoff: int, indexes):
        self.data = data
        self.cutoff = cutoff
        self.indexes = indexes
        metadata = data.snapshot_features
        self.time_origin = metadata["time_origin_epoch_seconds"]
        self.history_end = int(np.searchsorted(data.event_time, cutoff, side="left"))
        delayed = metadata["first_delayed_event_time"]
        self.late_history = delayed is not None and delayed < cutoff
        self.port_cache = {}
        self.codes = None
        if self.late_history:
            self._reconstruct()
        else:
            self.mean = data.array("prefix_mean")[self.history_end]
            self.std = data.array("prefix_std")[self.history_end]
            self.first_observed = tuple(
                np.asarray(metadata["category_first_observed"][name], dtype=np.int64) for name in FEATURE_NAMES[2:]
            )

    def _observation_order(self, positions: np.ndarray) -> np.ndarray:
        data = self.data
        observed = np.maximum(data.event_time[positions], data.array("available_at")[positions])
        return np.lexsort((data.record_key[positions], observed))

    def _raw_features(self, positions: np.ndarray) -> np.ndarray:
        data = self.data
        return _feature_matrix(
            data.event_time[positions], data.array("amount")[positions],
            data.array("received_currency")[positions], data.array("payment_type")[positions], self.time_origin,
        )

    def _reconstruct(self):
        # Delayed arrivals receive codes and ports in observation order. The normal SAML-D
        # path never scans the prefix and uses the prepared mmap statistics.
        data = self.data
        visible = np.flatnonzero(data.array("available_at")[:self.history_end] <= self.cutoff)
        observed_order = self._observation_order(visible)
        features = self._raw_features(visible)
        self.codes = []
        for column, name in enumerate(FEATURE_NAMES[2:], 2):
            raw = features[:, column].astype(np.int32)
            ordered = raw[observed_order]
            _, first = np.unique(ordered, return_index=True)
            observed = ordered[np.sort(first)]
            codes = np.zeros(len(data.snapshot_features["codebooks"][name]) + 1, dtype=np.int32)
            codes[observed] = np.arange(1, len(observed) + 1, dtype=np.int32)
            features[:, column] = codes[raw]
            self.codes.append(codes)
        self.mean = features.mean(axis=0) if len(features) else np.zeros(4)
        self.std = features.std(axis=0, ddof=1) if len(features) > 1 else np.ones(4)
        self.std[self.std == 0] = 1

    def neighbor_slots(self, node: int, relation: int):
        offsets, _, positions = self.indexes[relation]
        start, stop = int(offsets[node]), int(offsets[node + 1])
        end = start + int(np.searchsorted(positions[start:stop], self.history_end, side="left"))
        if self.late_history:
            observed = self.data.array("available_at")[positions[start:end]] <= self.cutoff
            return start + np.flatnonzero(observed)
        return range(start, end)

    def _ports_for_owner(self, owner: int, relation: int) -> dict[int, int]:
        key = (owner, relation)
        if key not in self.port_cache:
            _, nodes, positions = self.indexes[relation]
            slots = self.neighbor_slots(owner, relation)
            slots = np.arange(slots.start, slots.stop) if isinstance(slots, range) else slots
            ordered = nodes[slots[self._observation_order(positions[slots])]]
            _, first = np.unique(ordered, return_index=True)
            self.port_cache[key] = {int(node): i for i, node in enumerate(ordered[np.sort(first)])}
        return self.port_cache[key]

    def edge_features(self, positions: np.ndarray, relation: int) -> np.ndarray:
        """The last position is the current target. Earlier positions must be visible history."""
        features = self._raw_features(positions)
        data = self.data
        port_name = "port_in" if relation == 0 else "port_out"
        if self.late_history:
            for column, codes in enumerate(self.codes, 2):
                features[:, column] = codes[features[:, column].astype(np.int32)]
            owner, neighbor = ("dst", "src") if relation == 0 else ("src", "dst")
            owners, neighbors = data.array(owner)[positions], data.array(neighbor)[positions]
            ports = []
            for u, v in zip(owners, neighbors, strict=True):
                known = self._ports_for_owner(int(u), relation)
                ports.append(known.get(int(v), len(known)))
        else:
            for column, first_observed in enumerate(self.first_observed, 2):
                if first_observed[int(features[-1, column]) - 1] >= self.cutoff:
                    features[-1, column] = 0
            ports = data.array(port_name)[positions]
            ports[-1] = data.array(f"{port_name}_target")[positions[-1]]
        normalized = ((features - self.mean) / self.std).astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized input features")
        return np.column_stack((normalized, np.asarray(ports, dtype=np.float32)))
