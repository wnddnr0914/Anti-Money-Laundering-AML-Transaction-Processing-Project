"""Small-HI / SAML-D ingestion and immutable, point-in-time graph arrays."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


SPLITS = ("train", "val", "test")
CACHE_VERSION = 2
BASE_SHARD_ROWS = 131_072
BASE_COLUMNS = ("elapsed_seconds", "amount_received", "receiving_currency_code", "payment_format_code")
# SAML-D (Kaggle berkanoztas/synthetic-transaction-monitoring-dataset-aml) columns used here.
# They map onto the IBM AML fields; Sender/Receiver_bank_location and Laundering_type are not read.
SAML_D_COLUMNS = ("Time", "Date", "Sender_account", "Receiver_account", "Amount", "Payment_currency",
                  "Received_currency", "Payment_type", "Is_laundering")
MOTIF_BINS = {"scatter_gather": (2, 3, 4, 5, 10), "temporal_cycle": tuple(range(2, 11)),
              "simple_cycle": tuple(range(2, 11))}
MOTIF_COLUMNS = tuple(f"{pattern}_ge_{lower}" for pattern, bins in MOTIF_BINS.items() for lower in bins)
MOMENTS = ("mean", "sum", "variance", "skewness", "excess_kurtosis")
VOLUME_STATS = ("unique_counterparties", "transactions", "unique_per_transaction",
                *(f"amount_{value}" for value in MOMENTS), *(f"time_{value}" for value in MOMENTS),
                "amount_samples")
VOLUME_COLUMNS = tuple(f"{endpoint}_{direction}_{value}" for endpoint in ("source", "destination")
                       for direction in ("outgoing", "incoming") for value in VOLUME_STATS)


@dataclass(frozen=True)
class TemporalCSR:
    offsets: np.ndarray
    rows: np.ndarray
    timestamps: np.ndarray

    def past(self, node: int, timestamp: int) -> np.ndarray:
        start, stop = self.offsets[node:node + 2]
        past_count = np.searchsorted(self.timestamps[start:stop], timestamp, side="left")
        return self.rows[start:start + past_count]


@dataclass(frozen=True)
class TransactionGraph:
    edge_id: np.ndarray
    timestamp: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    base: np.ndarray
    ports: np.ndarray  # columns are incoming (to), outgoing (rev_to)
    incoming: TemporalCSR
    outgoing: TemporalCSR
    motif: np.ndarray | None = None
    volume: np.ndarray | None = None


@dataclass(frozen=True)
class TransactionData:
    graph: TransactionGraph
    labels: np.ndarray
    split_codes: np.ndarray
    split_info: dict
    feature_schema: dict
    data_sha256: str
    split_fingerprint: str
    feature_fingerprint: str

    @property
    def edge_id(self) -> np.ndarray:
        return self.graph.edge_id

    @property
    def timestamp(self) -> np.ndarray:
        return self.graph.timestamp

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split_codes == SPLITS.index(split))


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _digest_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _copy_verified(source: Path, destination: Path, expected: str) -> None:
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != expected:
            raise ValueError(f"SHA-256 mismatch after copying {source}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=32768)
def _parse_timestamp(value: str) -> int:
    normalized = value.replace("/", "-")
    if len(normalized) != 16 or normalized[10] != " " or normalized[13] != ":":
        raise ValueError(f"invalid Timestamp {value!r}, expected YYYY/MM/DD HH:MM")
    try:
        return int(datetime.fromisoformat(normalized).replace(tzinfo=timezone.utc).timestamp())
    except ValueError as error:
        raise ValueError(f"invalid Timestamp {value!r}: {error}") from error


@lru_cache(maxsize=4096)
def _parse_date(value: str) -> int:
    normalized = value.strip().replace("/", "-")
    if len(normalized) != 10 or normalized[4] != "-" or normalized[7] != "-":
        raise ValueError(f"invalid Date {value!r}, expected YYYY-MM-DD")
    try:
        return int(datetime.fromisoformat(normalized).replace(tzinfo=timezone.utc).timestamp())
    except ValueError as error:
        raise ValueError(f"invalid Date {value!r}: {error}") from error


def _parse_saml_d_time(date: str, time: str) -> int:
    """SAML-D Date + Time as UTC Unix seconds, keeping the original second resolution."""
    parts = time.strip().split(":")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"invalid Time {time!r}, expected HH:MM:SS")
    hour, minute, second = map(int, parts)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"invalid Time {time!r}, expected HH:MM:SS")
    return _parse_date(date) + hour * 3600 + minute * 60 + second


def _saml_d_fields(header: list[str]) -> dict[str, int] | None:
    """Column positions for a SAML-D header, or None for any other header."""
    if not all(name in header for name in SAML_D_COLUMNS):
        return None
    duplicated = [name for name in SAML_D_COLUMNS if header.count(name) != 1]
    if duplicated:
        raise ValueError(f"CSV row 1: SAML-D columns duplicated ({', '.join(duplicated)})")
    return {name: header.index(name) for name in SAML_D_COLUMNS}


def _fields(header: list[str]) -> dict[str, int]:
    required = ("Timestamp", "From Bank", "To Bank", "Amount Received", "Receiving Currency", "Amount Paid",
                "Payment Currency", "Payment Format", "Is Laundering")
    fields = {}
    for name in required:
        if header.count(name) != 1:
            raise ValueError(f"CSV row 1: expected exactly one {name!r} column")
        fields[name] = header.index(name)
    accounts = [i for i, name in enumerate(header) if name == "Account"]
    if len(accounts) == 1 and header.count("Account.1") == 1:
        accounts.append(header.index("Account.1"))
    if len(accounts) != 2 or not (fields["From Bank"] < accounts[0] < fields["To Bank"] < accounts[1]):
        raise ValueError("CSV row 1: expected sender and receiver Account columns after their bank columns")
    fields["sender"], fields["receiver"] = accounts
    return fields


def _parse_amount(value: str, column: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"invalid {column} {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"invalid {column} {value!r}")
    return number


def _read_csv(path: Path, edge_id_base: int) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    types = {"timestamp": "q", "src": "i", "dst": "i", "amount_received": "d", "amount_paid": "d",
             "receiving_currency": "i", "payment_format": "i", "payment_currency": "i", "labels": "B"}
    buffers = {key: array(dtype) for key, dtype in types.items()}
    accounts = {}
    categories = {key: {} for key in ("receiving_currency", "payment_format", "payment_currency")}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, None)
        except csv.Error as error:
            raise ValueError(f"CSV row 1: {error}") from error
        if header is None:
            raise ValueError("CSV row 1: missing header")
        names = [name.strip() for name in header]
        saml_d_fields = _saml_d_fields(names)
        saml_d = saml_d_fields is not None
        fields = saml_d_fields if saml_d else _fields(names)
        column = fields.__getitem__
        try:
            for row in reader:
                try:
                    if len(row) != len(header):
                        raise ValueError(f"expected {len(header)} columns, found {len(row)}")
                    if saml_d:
                        # SAML-D has no bank ID column and its account IDs are already global, so the
                        # bank part of the account key is empty. Its single Amount fills both amounts.
                        timestamp = _parse_saml_d_time(row[column("Date")], row[column("Time")])
                        sender = ("", row[column("Sender_account")])
                        receiver = ("", row[column("Receiver_account")])
                        if not all(value.strip() for value in (sender[1], receiver[1])):
                            raise ValueError("missing account")
                        received = paid = _parse_amount(row[column("Amount")], "Amount")
                        label = row[column("Is_laundering")].strip()
                        if label not in ("0", "1"):
                            raise ValueError(f"non-binary Is_laundering {label!r}")
                        tokens = (row[column("Received_currency")], row[column("Payment_type")],
                                  row[column("Payment_currency")])
                    else:
                        timestamp = _parse_timestamp(row[column("Timestamp")].strip())
                        sender = (row[column("From Bank")], row[column("sender")])
                        receiver = (row[column("To Bank")], row[column("receiver")])
                        if not all(value.strip() for value in (*sender, *receiver)):
                            raise ValueError("missing bank or account")
                        received = _parse_amount(row[column("Amount Received")], "Amount Received")
                        paid = _parse_amount(row[column("Amount Paid")], "Amount Paid")
                        label = row[column("Is Laundering")].strip()
                        if label not in ("0", "1"):
                            raise ValueError(f"non-binary Is Laundering {label!r}")
                        tokens = (row[column("Receiving Currency")], row[column("Payment Format")],
                                  row[column("Payment Currency")])
                    if not all(value.strip() for value in tokens):
                        raise ValueError("missing currency or payment format")
                except ValueError as error:
                    raise ValueError(f"CSV row {reader.line_num}: {error}") from error
                buffers["timestamp"].append(timestamp)
                buffers["src"].append(accounts.setdefault(sender, len(accounts)))
                buffers["dst"].append(accounts.setdefault(receiver, len(accounts)))
                buffers["amount_received"].append(received)
                buffers["amount_paid"].append(paid)
                buffers["labels"].append(int(label))
                for (key, vocabulary), token in zip(categories.items(), tokens, strict=True):
                    buffers[key].append(vocabulary.setdefault(token, len(vocabulary)))
        except csv.Error as error:
            raise ValueError(f"CSV row {reader.line_num}: {error}") from error

    parsed = {key: np.asarray(value) for key, value in buffers.items()}
    order = np.argsort(parsed["timestamp"], kind="stable")
    arrays = {key: values[order] for key, values in parsed.items()}
    arrays["edge_id"] = order.astype(np.int64, copy=False) + edge_id_base
    # Encoded IDs use sorted account keys so concurrent first ports have stable tie-breaks.
    canonical = {}
    for key, mapping in {"accounts": accounts, **categories}.items():
        tokens = sorted(mapping)
        remap = np.empty(len(tokens), dtype=np.int32)
        for code, token in enumerate(tokens):
            remap[mapping[token]] = code
        canonical[key] = tokens
        if key == "accounts":
            arrays["src"] = remap[arrays["src"]]
            arrays["dst"] = remap[arrays["dst"]]
        else:
            arrays[key] = remap[arrays[key]]
    return arrays, canonical


def _group_cuts(timestamp: np.ndarray) -> np.ndarray:
    return np.r_[0, np.flatnonzero(timestamp[1:] != timestamp[:-1]) + 1, len(timestamp)]


def time_split(timestamp: np.ndarray) -> np.ndarray:
    if np.any(timestamp[1:] < timestamp[:-1]):
        raise ValueError("timestamps must be sorted before splitting")
    cuts = _group_cuts(timestamp)[1:-1]
    if len(cuts) < 2:
        raise ValueError("at least three distinct transaction timestamps are required")
    n = len(timestamp)
    earliest = int(cuts[0])
    train_best = (abs(20 * earliest - 14 * n), earliest)
    global_best = None
    for end in cuts[1:]:
        end = int(end)
        candidate = (train_best[0] + abs(20 * end - 17 * n), train_best[1], end)
        global_best = candidate if global_best is None else min(global_best, candidate)
        train_best = min(train_best, (abs(20 * end - 14 * n), end))
    _, train_end, val_end = global_best
    splits = np.empty(n, dtype=np.int8)
    splits[:train_end] = 0
    splits[train_end:val_end] = 1
    splits[val_end:] = 2
    return splits


def _restore_base_shard(path: Path, values: np.ndarray, state: dict[str, np.ndarray]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as checkpoint:
            columns = {"values": values, **state}
            saved = {name: checkpoint[name] for name in columns}
            if any(saved[name].shape != array.shape or saved[name].dtype != array.dtype
                   or not np.isfinite(saved[name]).all() for name, array in columns.items()):
                return False
            for name, array in columns.items():
                array[...] = saved[name]
    except (OSError, EOFError, ValueError, KeyError, BadZipFile):
        return False
    return True


def _save_base_shard(path: Path, values: np.ndarray, state: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, values=values, **state)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _base_shard(base: np.ndarray, state: dict[str, np.ndarray], cuts: np.ndarray, timestamp: np.ndarray,
                received: np.ndarray, currency: np.ndarray, payment: np.ndarray) -> None:
    mean, m2, currency_codes, payment_codes = (state[name] for name in ("mean", "m2", "currency", "payment"))
    next_currency, next_payment = np.count_nonzero(currency_codes >= 0), np.count_nonzero(payment_codes >= 0)
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        sl = slice(start, stop)
        raw = np.column_stack((timestamp[sl] - timestamp[0], received[sl],
                               currency_codes[currency[sl]], payment_codes[payment[sl]]))
        if not start:
            base[sl] = 0
        else:
            deviation = np.sqrt(m2 / max(1, start - 1))
            deviation[deviation == 0] = 1
            base[sl] = (raw - mean) / deviation
        new_currency = np.unique(currency[sl][currency_codes[currency[sl]] == -1])
        new_payment = np.unique(payment[sl][payment_codes[payment[sl]] == -1])
        currency_codes[new_currency] = np.arange(next_currency, next_currency + len(new_currency))
        payment_codes[new_payment] = np.arange(next_payment, next_payment + len(new_payment))
        next_currency += len(new_currency)
        next_payment += len(new_payment)

        # Commit categories before inserting the minute's observations into the scaler.
        raw[:, 2] = currency_codes[currency[sl]]
        raw[:, 3] = payment_codes[payment[sl]]
        raw = np.sort(raw, axis=0)
        group_mean = raw.mean(axis=0)
        group_count = stop - start
        delta = group_mean - mean
        m2 += np.sum(np.square(raw - group_mean), axis=0) + delta**2 * (start * group_count / stop)
        mean += delta * (group_count / stop)


def _base_features(timestamp: np.ndarray, received: np.ndarray, currency: np.ndarray, payment: np.ndarray,
                   currency_count: int, payment_count: int, resume_dir: Path | None = None) -> np.ndarray:
    base = np.empty((len(timestamp), len(BASE_COLUMNS)), dtype=np.float32)
    state = {"mean": np.zeros(len(BASE_COLUMNS)), "m2": np.zeros(len(BASE_COLUMNS)),
             "currency": np.full(currency_count, -1, dtype=np.int32),
             "payment": np.full(payment_count, -1, dtype=np.int32)}
    cuts = _group_cuts(timestamp)
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)
    pos = 0
    while pos < len(cuts) - 1:
        start = cuts[pos]
        end = int(np.searchsorted(cuts, min(len(timestamp), start + BASE_SHARD_ROWS)))
        stop = cuts[end]
        values = base[start:stop]
        path = resume_dir / f"base-{start}-{stop}.npz" if resume_dir is not None else None
        if path is None or not _restore_base_shard(path, values, state):
            _base_shard(base, state, cuts[pos:end + 1], timestamp, received, currency, payment)
            if path is not None:
                _save_base_shard(path, values, state)
        pos = end
    if not np.isfinite(base).all():
        raise ValueError("base-feature normalization produced non-finite values")
    return base


def _ports(timestamp: np.ndarray, src: np.ndarray, dst: np.ndarray, node_count: int) -> np.ndarray:
    pairs = src.astype(np.int64) * node_count + dst
    keys, first, inverse = np.unique(pairs, return_index=True, return_inverse=True)
    first_time = timestamp[first]
    pair_src, pair_dst = np.divmod(keys, node_count)
    known = timestamp > first_time[inverse]
    ports = np.full((len(timestamp), 2), -1, dtype=np.int32)
    for column, center, neighbor in ((0, pair_dst, pair_src), (1, pair_src, pair_dst)):
        order = np.lexsort((neighbor, first_time, center))
        sorted_center = center[order]
        start = np.r_[0, np.flatnonzero(sorted_center[1:] != sorted_center[:-1]) + 1]
        offsets = np.repeat(start, np.diff(np.r_[start, len(order)]))
        by_pair = np.empty(len(order), dtype=np.int32)
        by_pair[order] = np.arange(len(order)) - offsets
        ports[known, column] = by_pair[inverse[known]]
    return ports


def _csr(arrays: dict[str, np.ndarray], name: str, endpoints: np.ndarray, node_count: int) -> None:
    row_indices = np.argsort(endpoints, kind="stable").astype(np.int32)
    arrays[f"{name}_offsets"] = np.r_[0, np.cumsum(np.bincount(endpoints, minlength=node_count))]
    arrays[f"{name}_rows"] = row_indices
    arrays[f"{name}_timestamps"] = arrays["timestamp"][row_indices]


def _split_info(arrays: dict[str, np.ndarray], data_sha256: str, edge_id_base: int) -> dict:
    digest = hashlib.sha256()
    for key, dtype in (("edge_id", "<i8"), ("timestamp", "<i8"), ("split_codes", "i1")):
        digest.update(memoryview(np.asarray(arrays[key], dtype=dtype)))
    groups = {}
    total = len(arrays["labels"])
    for code, name in enumerate(SPLITS):
        idx = np.flatnonzero(arrays["split_codes"] == code)
        positives = int(arrays["labels"][idx].sum())
        groups[name] = {"count": len(idx), "positive_count": positives, "positive_rate": positives / len(idx),
                        "fraction": len(idx) / total, "min_timestamp": int(arrays["timestamp"][idx[0]]),
                        "max_timestamp": int(arrays["timestamp"][idx[-1]])}
    return {"data_sha256": data_sha256, "split_fingerprint": digest.hexdigest(), "edge_id_base": edge_id_base,
            "timezone": "UTC", "total": total, "target_fractions": [0.70, 0.15, 0.15],
            "boundaries": {"val_start": groups["val"]["min_timestamp"], "test_start": groups["test"]["min_timestamp"]},
            "splits": groups}


def _local_cache(source: Path, folder: Path, data_sha256: str, edge_id_base: int,
                 resume_dir: Path | None) -> None:
    if (folder / "split.json").exists():
        return
    local_source = folder.parent / f"{data_sha256}.csv"
    if not local_source.is_file() or sha256_file(local_source) != data_sha256:
        _copy_verified(source, local_source, data_sha256)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        scratch = Path(temp)
        arrays, keys = _read_csv(local_source, edge_id_base)
        timestamp, src, dst = (arrays[name] for name in ("timestamp", "src", "dst"))
        arrays["split_codes"] = time_split(timestamp)
        arrays["base"] = _base_features(timestamp, arrays["amount_received"], arrays["receiving_currency"],
                                         arrays["payment_format"], len(keys["receiving_currency"]),
                                         len(keys["payment_format"]), resume_dir)
        node_count = len(keys["accounts"])
        arrays["ports"] = _ports(timestamp, src, dst, node_count)
        _csr(arrays, "incoming", dst, node_count)
        _csr(arrays, "outgoing", src, node_count)
        stage = scratch / "arrays"
        stage.mkdir()
        for name, values in arrays.items():
            np.save(stage / f"{name}.npy", values, allow_pickle=False)
        _write_json(stage / "keys.json", keys)
        _write_json(stage / "split.json", _split_info(arrays, data_sha256, edge_id_base))
        try:
            stage.rename(folder)
        except FileExistsError:
            if not (folder / "split.json").exists():
                raise


def _shared_split(folder: Path, metadata: dict, arrays: dict[str, np.ndarray]) -> None:
    index = pq.ParquetFile(folder / "split_index.parquet")
    inverse = _id_positions(arrays["edge_id"], metadata["edge_id_base"])
    seen = np.zeros(len(inverse), dtype=bool)
    for batch in index.iter_batches(columns=["edge_id", "timestamp", "split"]):
        rows = _validated_rows(batch["edge_id"], inverse, seen, metadata["edge_id_base"])
        timestamps = batch["timestamp"].to_numpy(zero_copy_only=False)
        labels = pc.index_in(batch["split"], value_set=pa.array(SPLITS)).to_numpy(zero_copy_only=False)
        if not np.array_equal(timestamps, arrays["timestamp"][rows]) or not np.array_equal(labels, arrays["split_codes"][rows]):
            raise ValueError("shared split index disagrees with source timestamps or the 70/15/15 split")
    if not seen.all():
        raise ValueError("shared split index is missing source edge IDs")


def _id_positions(edge_id: np.ndarray, edge_id_base: int) -> np.ndarray:
    positions = np.empty(len(edge_id), dtype=np.int64)
    positions[edge_id - edge_id_base] = np.arange(len(edge_id), dtype=np.int64)
    return positions


def _validated_rows(ids: pa.Array, positions: np.ndarray, seen: np.ndarray, edge_id_base: int) -> np.ndarray:
    if not pa.types.is_integer(ids.type) or ids.null_count:
        raise ValueError("edge_id must contain non-null integers")
    offsets = ids.to_numpy(zero_copy_only=False).astype(np.int64, copy=False) - edge_id_base
    if np.any(offsets < 0) or np.any(offsets >= len(positions)):
        raise ValueError("edge_id outside source row range")
    rows = positions[offsets]
    if len(np.unique(rows)) != len(rows) or np.any(seen[rows]):
        raise ValueError("shared Parquet contains a duplicate edge_id")
    seen[rows] = True
    return rows


def _feature_names(schema: dict, value: str, columns: tuple[str, ...]) -> tuple[str, ...]:
    names = schema.get(f"{value}_columns")
    relation_columns = schema.get("relations", {}).get("to", [])
    if names is None and isinstance(relation_columns, list) and len(relation_columns) == 84:
        selected = relation_columns[5:28] if value == "motif" else relation_columns[28:84]
        names = [column["name"] for column in selected]
    if names is None:
        names = columns
    if (not isinstance(names, (list, tuple)) or len(names) != len(columns)
            or not all(isinstance(name, str) for name in names) or len(set(names)) != len(names)):
        raise ValueError(f"invalid {value}_columns in shared feature schema")
    return tuple(names)


def _read_feature_batch(batch: pa.RecordBatch, name: str, columns: tuple[str, ...]) -> np.ndarray:
    if name in batch.schema.names:
        values = batch[name]
        if pa.types.is_fixed_size_list(values.type):
            if values.type.list_size != len(columns) or values.null_count:
                raise ValueError(f"invalid {name} vector length or null values")
        elif pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
            if values.null_count or np.any(pc.list_value_length(values).to_numpy() != len(columns)):
                raise ValueError(f"invalid {name} vector length or null values")
        else:
            raise ValueError(f"{name} must be a list of floats")
        data = pc.list_flatten(values).to_numpy(zero_copy_only=False).reshape(len(batch), len(columns))
    else:
        data = np.column_stack([batch[column].to_numpy(zero_copy_only=False) for column in columns])
    data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"invalid non-finite values in shared {name} features")
    return data


def _shared_features(path: Path, schema: dict, edge_id: np.ndarray, edge_id_base: int,
                     folder: Path) -> tuple[np.ndarray, np.ndarray, str]:
    digest = sha256_file(path)
    if schema.get("features_sha256") not in (None, digest):
        raise ValueError("shared M/V Parquet SHA-256 differs from feature schema")
    names = {"motif": _feature_names(schema, "motif", MOTIF_COLUMNS),
             "volume": _feature_names(schema, "volume", VOLUME_COLUMNS)}
    target = folder / f"mv-{digest}-{_digest_json(names)[:12]}"
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp) / "features"
            stage.mkdir()
            local = Path(temp) / "input.parquet"
            _copy_verified(path, local, digest)
            output = {name: np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=np.float32,
                                                     shape=(len(edge_id), len(fields))) for name, fields in names.items()}
            try:
                with pq.ParquetFile(local) as features:
                    packed = {name: name for name in names}
                    if "volume" not in features.schema_arrow.names and "vertex" in features.schema_arrow.names:
                        packed["volume"] = "vertex"
                    columns = ["edge_id"]
                    for name, fields in names.items():
                        packed_name = packed[name]
                        columns.extend([packed_name] if packed_name in features.schema_arrow.names else fields)
                    inverse = _id_positions(edge_id, edge_id_base)
                    seen = np.zeros(len(inverse), dtype=bool)
                    for batch in features.iter_batches(batch_size=32768, columns=columns):
                        rows = _validated_rows(batch["edge_id"], inverse, seen, edge_id_base)
                        for name, fields in names.items():
                            output[name][rows] = _read_feature_batch(batch, packed[name], fields)
                    if not seen.all():
                        raise ValueError("shared M/V is missing source edge IDs")
            finally:
                for values in output.values():
                    values.flush()
                    values._mmap.close()  # Windows requires mappings closed before the atomic rename.
            try:
                stage.rename(target)
            except FileExistsError:
                if not target.is_dir():
                    raise
    return (*(np.load(target / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names), digest)


def _native_schema(shared: Path) -> dict:
    motif, volume = (json.loads((shared / f"feature_schema_{name}.json").read_text(encoding="utf-8"))
                     for name in ("M", "V"))
    if (motif["version"], motif["parameters"]) != (volume["version"], volume["parameters"]):
        raise ValueError("Part 1 M and V schemas use different feature parameters")
    expected = {"scatter_window": 21600, "cycle_window": 86400, "vertex_window": 86400, "simple_cycle_max": 10,
                "scatter_bins": list(MOTIF_BINS["scatter_gather"]), "temporal_bins": list(MOTIF_BINS["temporal_cycle"]),
                "simple_bins": list(MOTIF_BINS["simple_cycle"])}
    if motif["parameters"] != expected:
        raise ValueError("Part 1 feature parameters differ from the T/MVT experiment configuration")
    if motif["edge_dim"] != 28 or volume["edge_dim"] != 61:
        raise ValueError("Part 1 M and V feature widths must be 23 and 56")
    relations = {name: motif["relations"][name] + volume["relations"][name][5:] for name in ("to", "rev_to")}
    return {"version": motif["version"], "parameters": motif["parameters"], "relations": relations}


def _native_chain(archive: Path, timestamp: np.ndarray) -> list[tuple[int, int, Path, str, int]]:
    records = []
    start = 0
    while start < len(timestamp):
        for path in sorted(archive.glob(f"{start:012d}-*.json"), reverse=True):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                stop, size, digest = record["next_position"], record["bytes"], record["sha256"]
                shard = path.with_suffix(".npy")
                if (record["start"] != start or not isinstance(stop, int) or not start < stop <= len(timestamp)
                        or path.stem != f"{start:012d}-{stop:012d}"
                        or len(digest) != 64 or shard.stat().st_size != size
                        or (stop != len(timestamp) and timestamp[stop - 1] == timestamp[stop])):
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            records.append((start, stop, shard, digest, size))
            start = stop
            break
        else:
            raise ValueError(f"Part 1 feature cache is incomplete at row {start}: {archive}")
    return records


def _native_features(shared: Path, schema: dict, data_id: str, timestamp: np.ndarray,
                     folder: Path) -> tuple[np.ndarray, np.ndarray, str]:
    base_key = hashlib.sha256(f"{schema['version']}:{data_id}".encode()).hexdigest()
    parameters = json.dumps(schema["parameters"], sort_keys=True)
    feature_key = hashlib.sha256(f"{base_key}:{parameters}".encode()).hexdigest()
    chains = {name: _native_chain(shared / "features" / f"{name}-{feature_key}", timestamp)
              for name in ("motif", "vertex")}
    identity = {name: [(start, stop, source_hash, size) for start, stop, _, source_hash, size in records]
                for name, records in chains.items()}
    digest = _digest_json({"schema": schema, "shards": identity})
    target = folder / f"mv-native-{digest}"
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp) / "features"
            stage.mkdir()
            for name, width in (("motif", len(MOTIF_COLUMNS)), ("vertex", len(VOLUME_COLUMNS))):
                out = np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=np.float32,
                                                shape=(len(timestamp), width))
                try:
                    for start, stop, shard, source_hash, _ in chains[name]:
                        if sha256_file(shard) != source_hash:
                            raise ValueError(f"Part 1 feature shard SHA-256 differs from its manifest: {shard}")
                        values = np.load(shard, allow_pickle=False)
                        if values.shape != (stop - start, width) or values.dtype != np.float32 or not np.isfinite(values).all():
                            raise ValueError(f"invalid Part 1 feature array: {shard}")
                        out[start:stop] = values
                finally:
                    out.flush()
                    out._mmap.close()
            try:
                stage.rename(target)
            except FileExistsError:
                if not target.is_dir():
                    raise
    return (*(np.load(target / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in chains), digest)


def _feature_schema(shared: dict | None, data_sha256: str, split_fingerprint: str, mv_digest: str | None,
                    time_dim: int) -> dict:
    motif = _feature_names(shared or {}, "motif", MOTIF_COLUMNS)
    volume = _feature_names(shared or {}, "volume", VOLUME_COLUMNS)

    def column(name, formula, scale="identity", window=None):
        return {"name": name, "formula": formula, "scale": scale, "window_seconds": window, "dtype": "float32"}

    standardization = "z-score from prior timestamps, sample standard deviation, denominator 1 for n<2 or zero variance"
    base_definitions = [column(name, formula, standardization) for name, formula in zip(BASE_COLUMNS, (
        "timestamp minus first timestamp in UTC seconds", "Amount Received",
        "past receiving currency code, newly observed -1", "past payment format code, newly observed -1",
    ), strict=True)]
    motif_definitions = []
    motif_index = 0
    for pattern, bins in MOTIF_BINS.items():
        window = 21600 if pattern == "scatter_gather" else 86400
        measure = "distinct intermediate accounts" if pattern == "scatter_gather" else "number of edges"
        for position, lower in enumerate(bins):
            upper = bins[position + 1] if position + 1 < len(bins) else "infinity"
            formula = f"query-participating {pattern} with {measure} in [{lower}, {upper})"
            motif_definitions.append(column(motif[motif_index], formula, "log1p", window))
            motif_index += 1
    statistics = ("distinct counterparties", "transactions", "distinct counterparties / transactions",
                  *(f"population {moment} of Amount Received in matching receiving currency" for moment in MOMENTS),
                  *(f"population {moment} of seconds since first transaction" for moment in MOMENTS),
                  "transactions in matching receiving currency")
    volume_formulas = [f"{endpoint} {direction} {formula}" for endpoint in ("source", "destination")
                       for direction in ("outgoing", "incoming") for formula in statistics]
    volume_definitions = [column(name, formula, standardization, 86400)
                          for name, formula in zip(volume, volume_formulas, strict=True)]
    source_columns = (shared or {}).get("relations", {}).get("to", [])
    if isinstance(source_columns, list) and len(source_columns) == 84:
        motif_definitions = source_columns[5:28]
        volume_definitions = source_columns[28:84]
    time_definitions = [column(f"relative_time_{index}", f"cos(omega[{index}] * delta_seconds + phase[{index}])")
                        for index in range(time_dim)]
    variants = {}
    for variant, suffix in (("B5", ()), ("T", ("T",)), ("MVT", ("M", "V", "T"))):
        relations = {}
        for relation, port, v in (("to", "receiving_port", volume_definitions),
                                   ("rev_to", "sending_port", volume_definitions[28:] + volume_definitions[:28])):
            definitions = [*base_definitions, column(port, "previously assigned local counterparty port, unknown -1")]
            if "M" in suffix:
                definitions.extend(motif_definitions)
            if "V" in suffix:
                definitions.extend(v)
            if "T" in suffix:
                definitions.extend(time_definitions)
            relations[relation] = {"columns": [item["name"] for item in definitions], "definitions": definitions,
                                   "dimension": len(definitions), "dtype": "float32"}
        variants[variant] = relations
    return {"version": CACHE_VERSION, "data_sha256": data_sha256, "split_fingerprint": split_fingerprint,
            "features_sha256": mv_digest, "motif_columns": motif, "volume_columns": volume, "variants": variants,
            "query_relation": "to", "nodes": {"columns": ["constant", "ego"], "dtype": "float32"},
            "base": {"scale": "past-only sample z-score using committed category codes", "initial": 0, "missing_category": -1,
                     "elapsed_seconds": "timestamp - first timestamp, in UTC seconds"},
            "ports": {"first_unseen": -1, "registration": "after timestamp group, sorted by counterparty key"},
            "motif": {"transform": "log1p", "bins": MOTIF_BINS, "window": "open", "max_simple_cycle_length": 10,
                      "window_seconds": {"scatter_gather": 21600, "temporal_cycle": 86400, "simple_cycle": 86400}},
            "volume": {"window_seconds": 86400, "window": "open", "scale": "past-only sample z-score",
                       "amounts": "Amount Received in query receiving currency", "empty": 0,
                       "moments": "population", "block_order": ["sender_out", "sender_in", "receiver_out", "receiver_in"]},
            "time": {"formula": "cos(omega * (query_timestamp - timestamp) + phase)", "scale": "seconds",
                     "dimension": time_dim, "initial_omega": f"10 ** (-9 * k / {time_dim - 1})",
                     "initial_phase": 0, "learnable": True}}


def _publish(dest: Path, data: TransactionData, local: Path, source: Path, mv_path: Path | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    index = dest / "split_index.parquet"
    if index.exists():
        _shared_split(dest, data.split_info, {"edge_id": data.edge_id, "timestamp": data.timestamp,
                                             "split_codes": data.split_codes})
    else:
        temporary = index.with_name(f".{index.name}.{uuid4().hex}.tmp")
        try:
            table = pa.table({"edge_id": data.edge_id, "timestamp": data.timestamp,
                              "split": pa.DictionaryArray.from_arrays(pa.array(data.split_codes), pa.array(SPLITS))})
            pq.write_table(table, temporary)
            temporary.replace(index)
        finally:
            temporary.unlink(missing_ok=True)
    _write_json(dest / "split.json", data.split_info)
    _write_json(dest / "feature_schema.json", data.feature_schema)
    files = sorted(path.name for path in local.glob("*.npy"))
    _write_json(dest / "cache_manifest.json", {"version": CACHE_VERSION, "data_sha256": data.data_sha256,
        "split_fingerprint": data.split_fingerprint, "feature_fingerprint": data.feature_fingerprint,
        "source": str(source), "shared_features": str(mv_path) if mv_path is not None else None,
        "local_arrays": files, "metadata": ["keys.json"], "preprocessing_shards": f"preprocess/{local.name}",
        "restore": "Rebuild local arrays using the source CSV and optional shared M/V Parquet with matching SHA-256."})


def prepare_dataset(data_path: Path, cache_dir: Path, *, expected_sha256: str | None = None,
                    shared_dir: Path | None = None, require_mv: bool = False,
                    dataset_dir: Path | None = None, mv_path: Path | None = None,
                    time_dim: int = 16) -> TransactionData:
    """Load the source and validate an optional Part 1 split and M/V handoff."""
    source = Path(data_path).resolve()
    cache_dir = Path(cache_dir)
    data_sha256 = sha256_file(source)
    if expected_sha256 is not None and data_sha256 != expected_sha256.strip().lower():
        raise ValueError(f"source SHA-256 mismatch for {source}")
    shared = Path(shared_dir) if shared_dir is not None else None
    dest = Path(dataset_dir) if dataset_dir is not None else None
    if shared is not None and dest is not None and dest.resolve() == shared.resolve():
        raise ValueError("dataset_dir must differ from the Part 1 handoff directory")
    if time_dim < 2:
        raise ValueError("time_dim must be at least 2")
    shared_split = source_metadata = None
    shared_fingerprint = None
    if shared is not None:
        shared_split = json.loads((shared / "split.json").read_text(encoding="utf-8"))
        if (shared / "source.json").is_file():
            source_metadata = json.loads((shared / "source.json").read_text(encoding="utf-8"))
            if source_metadata.get("sha256") != data_sha256:
                raise ValueError("Part 1 source.json SHA-256 differs from the transaction CSV")
        shared_fingerprint = shared_split.get("split_fingerprint", shared_split.get("sha256"))
        if shared_split.get("data_sha256", data_sha256) != data_sha256 or not shared_fingerprint:
            raise ValueError("shared split must carry matching data_sha256 and a split_fingerprint")
    edge_id_base = shared_split.get("edge_id_base", 1) if shared_split else 1
    if edge_id_base not in (0, 1):
        raise ValueError("shared split edge_id_base must be 0 or 1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    folder = cache_dir / f"v{CACHE_VERSION}-{data_sha256}-{edge_id_base}"
    resume_dir = dest / "preprocess" / folder.name if dest is not None else None
    _local_cache(source, folder, data_sha256, edge_id_base, resume_dir)
    arrays = {path.stem: np.load(path, mmap_mode="r", allow_pickle=False) for path in folder.glob("*.npy")}
    split_info = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    if shared_split is not None:
        _shared_split(shared, split_info, arrays)
        if shared_fingerprint != split_info["split_fingerprint"]:
            raise ValueError("shared split fingerprint disagrees with the canonical transaction index")
    split_fingerprint = split_info["split_fingerprint"]
    motif = volume = feature_digest = shared_schema = selected_mv = None
    if require_mv or mv_path is not None:
        if shared is None:
            raise ValueError("MVT requires Part 1 shared_dir with feature_schema.json and M/V Parquet")
        selected_mv = Path(mv_path) if mv_path is not None else shared / "features.parquet"
        if mv_path is not None or selected_mv.is_file():
            shared_schema = json.loads((shared / "feature_schema.json").read_text(encoding="utf-8"))
            if (shared_schema.get("data_sha256") != data_sha256
                    or shared_schema.get("split_fingerprint") != split_fingerprint):
                raise ValueError("shared feature schema data or split fingerprint mismatch")
            motif, volume, feature_digest = _shared_features(selected_mv, shared_schema, arrays["edge_id"], edge_id_base, folder)
        else:
            if source_metadata is None or not source_metadata.get("data_id"):
                raise ValueError("MVT requires native Part 1 source metadata and feature shards, or features.parquet")
            shared_schema = _native_schema(shared)
            motif, volume, feature_digest = _native_features(shared, shared_schema, source_metadata["data_id"],
                                                              arrays["timestamp"], folder)
            selected_mv = shared / "features"
    schema = _feature_schema(shared_schema, data_sha256, split_fingerprint, feature_digest, time_dim)
    fingerprint = _digest_json(schema)
    schema["feature_fingerprint"] = fingerprint
    incoming, outgoing = (TemporalCSR(*(arrays[f"{name}_{field}"] for field in ("offsets", "rows", "timestamps")))
                          for name in ("incoming", "outgoing"))
    graph = TransactionGraph(*(arrays[key] for key in ("edge_id", "timestamp", "src", "dst", "base", "ports")),
                             incoming, outgoing, motif, volume)
    result = TransactionData(graph, arrays["labels"], arrays["split_codes"], split_info, schema, data_sha256,
                             split_fingerprint, fingerprint)
    if dest is not None:
        _publish(dest, result, folder, source, selected_mv)
    return result
