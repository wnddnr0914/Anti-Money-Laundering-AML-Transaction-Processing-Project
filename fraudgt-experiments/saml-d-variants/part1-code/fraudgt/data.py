"""IBM AML (HI-Small) and SAML-D CSV parsing and timestamp-grouped split artifacts."""

from __future__ import annotations

from array import array
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, mkstemp

import numpy as np


SPLIT_NAMES = ("train", "val", "test")
CSV_COLUMNS = (
    "Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
    "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
)
# SAML-D (Kaggle berkanoztas/synthetic-transaction-monitoring-dataset-aml) columns used here.
# They map onto the IBM AML fields above; Sender/Receiver_bank_location and Laundering_type are not read.
SAML_D_COLUMNS = (
    "Time", "Date", "Sender_account", "Receiver_account", "Amount", "Payment_currency",
    "Received_currency", "Payment_type", "Is_laundering",
)
ARRAY_FIELDS = (
    "edge_id", "timestamp", "src", "dst", "amount_received", "amount_paid",
    "receiving_currency", "payment_currency", "payment_format",
)


@dataclass(frozen=True)
class Transactions:
    edge_id: np.ndarray
    timestamp: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    amount_received: np.ndarray
    amount_paid: np.ndarray
    receiving_currency: np.ndarray
    payment_currency: np.ndarray
    payment_format: np.ndarray
    accounts: tuple[tuple[str, str], ...]

    def __len__(self) -> int:
        return len(self.edge_id)

    @property
    def num_nodes(self) -> int:
        return len(self.accounts)

    def validate(self) -> None:
        count = len(self)
        for name in ARRAY_FIELDS:
            if getattr(self, name).shape != (count,):
                raise ValueError(f"{name} must have shape ({count},)")
        ids = np.sort(self.edge_id)
        duplicate = np.flatnonzero(ids[1:] == ids[:-1])
        if duplicate.size:
            raise ValueError(f"Duplicate edge_id {int(ids[duplicate[0]])}")
        if np.any(self.timestamp[1:] < self.timestamp[:-1]):
            raise ValueError("Timestamp rows must be sorted in ascending order")
        same_time = self.timestamp[1:] == self.timestamp[:-1]
        if np.any(same_time & (self.edge_id[1:] < self.edge_id[:-1])):
            raise ValueError("Rows in the same timestamp must be sorted by edge_id")
        for name in ("src", "dst"):
            endpoints = getattr(self, name)
            if endpoints.size and (endpoints.min() < 0 or endpoints.max() >= self.num_nodes):
                raise ValueError(f"{name} contains indexes outside the account table")


@dataclass(frozen=True)
class Dataset:
    transactions: Transactions
    labels: np.ndarray
    sha256: str


@dataclass(frozen=True)
class Split:
    codes: np.ndarray
    metadata: dict
    sha256: str

    def indices(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.codes == SPLIT_NAMES.index(name))


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_verified(
    source: Path | str, local_cache: Path | str, *, expected_sha256: str | None = None
) -> tuple[Path, str]:
    """Use verified content-addressed copies in the local cache."""
    source = Path(source)
    local_cache = Path(local_cache)
    local_cache.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if len(expected_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in expected_sha256
        ):
            raise ValueError("expected_sha256 must be a 64-digit SHA-256 digest")
        cached = local_cache / expected_sha256 / source.name
        if cached.is_file() and sha256_file(cached) == expected_sha256:
            if sha256_file(source) != expected_sha256:
                raise ValueError(f"Source SHA-256 mismatch for {source}")
            return cached, expected_sha256

    digest = hashlib.sha256()
    descriptor, name = mkstemp(dir=local_cache, prefix=".source.")
    temporary_path = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as temporary, source.open("rb") as raw:
            for block in iter(lambda: raw.read(4 * 1024 * 1024), b""):
                digest.update(block)
                temporary.write(block)
        fingerprint = digest.hexdigest()
        if expected_sha256 is not None and fingerprint != expected_sha256:
            raise ValueError(
                f"Source SHA-256 mismatch for {source}: "
                f"expected {expected_sha256}, found {fingerprint}"
            )
        destination = local_cache / fingerprint / source.name
        if sha256_file(temporary_path) != fingerprint:
            raise IOError(f"Local copy verification failed for {source}")
        if not destination.is_file() or sha256_file(destination) != fingerprint:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.replace(destination)
        return destination, fingerprint
    finally:
        temporary_path.unlink(missing_ok=True)


@lru_cache(maxsize=32768)
def _parse_minute(value: str) -> int:
    timestamp = value.strip().replace("/", "-")
    if len(timestamp) != 16 or timestamp[10] != " " or timestamp[13] != ":":
        raise ValueError(f"invalid Timestamp {value!r}: expected YYYY/MM/DD HH:MM in UTC")
    try:
        parsed = datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise ValueError(f"invalid Timestamp {value!r}: {error}") from error
    return int(parsed.timestamp())


@lru_cache(maxsize=4096)
def _parse_date(value: str) -> int:
    date = value.strip().replace("/", "-")
    if len(date) != 10 or date[4] != "-" or date[7] != "-":
        raise ValueError(f"invalid Date {value!r}: expected YYYY-MM-DD in UTC")
    try:
        parsed = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise ValueError(f"invalid Date {value!r}: {error}") from error
    return int(parsed.timestamp())


def _parse_saml_d_time(date: str, time: str) -> int:
    """SAML-D Date + Time as UTC Unix seconds, keeping the original second resolution."""
    parts = time.strip().split(":")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"invalid Time {time!r}: expected HH:MM:SS")
    hour, minute, second = map(int, parts)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"invalid Time {time!r}: expected HH:MM:SS")
    return _parse_date(date) + hour * 3600 + minute * 60 + second


def _parse_amount(value: str, column: str) -> float:
    try:
        amount = float(value)
    except ValueError as error:
        raise ValueError(f"invalid {column} {value!r}") from error
    if not math.isfinite(amount):
        raise ValueError(f"invalid {column} {value!r}: a finite amount is required")
    return amount


def _header_positions(header: list[str]) -> tuple[int, ...]:
    by_name: dict[str, list[int]] = {}
    for index, column in enumerate(header):
        by_name.setdefault(column, []).append(index)
    accounts = by_name.get("Account", [])
    issues = []
    if len(accounts) != 2:
        issues.append("two Account columns in sender/receiver order")
    for column in CSV_COLUMNS:
        if column != "Account" and len(by_name.get(column, [])) != 1:
            issues.append(f"exactly one {column}")
    if issues:
        raise ValueError(f"CSV line 1: required columns missing or duplicated ({', '.join(issues)})")
    account_positions = iter(accounts)
    return tuple(
        next(account_positions) if column == "Account" else by_name[column][0]
        for column in CSV_COLUMNS
    )


def _saml_d_positions(header: list[str]) -> tuple[int, ...] | None:
    """Column positions for a SAML-D header, or None for any other header."""
    names = [column.strip() for column in header]
    if not all(column in names for column in SAML_D_COLUMNS):
        return None
    duplicated = [column for column in SAML_D_COLUMNS if names.count(column) != 1]
    if duplicated:
        raise ValueError(f"CSV line 1: SAML-D columns duplicated ({', '.join(duplicated)})")
    return tuple(names.index(column) for column in SAML_D_COLUMNS)


def read_transactions(
    path: Path | str, *, max_rows: int | None = None, sha256: str | None = None
) -> Dataset:
    """Assign one-based source record IDs before stable sorting. Keep labels separate."""
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be positive")
    source = Path(path)
    fingerprint = sha256 if sha256 is not None else sha256_file(source)
    accounts: dict[tuple[str, str], int] = {}
    currencies: dict[str, int] = {}
    formats: dict[str, int] = {}
    timestamps, src, dst = array("q"), array("q"), array("q")
    received, paid = array("d"), array("d")
    receiving_currency, payment_currency, payment_format = array("i"), array("i"), array("i")
    labels = array("B")

    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, None)
            if header is None:
                raise ValueError("CSV line 1: missing header")
            saml_d_positions = _saml_d_positions(header)
            saml_d = saml_d_positions is not None
            positions = saml_d_positions if saml_d else _header_positions(header)
            native_order = not saml_d and tuple(header) == CSV_COLUMNS
            for row_number, row in enumerate(reader, start=1):
                try:
                    if len(row) != len(header):
                        raise ValueError(f"expected {len(header)} columns, found {len(row)}")
                    if saml_d:
                        (
                            time_text, date_text, sender, receiver, amount, payment_code,
                            receiving_code, format_code, label,
                        ) = (row[index] for index in positions)
                        # SAML-D has no bank ID column and its account IDs are already global, so the
                        # bank part of the account key is empty. Its single Amount fills both amounts.
                        from_bank = to_bank = ""
                        amount_received = amount_paid = amount
                    else:
                        (
                            timestamp, from_bank, sender, to_bank, receiver, amount_received,
                            receiving_code, amount_paid, payment_code, format_code, label,
                        ) = row if native_order else (row[index] for index in positions)
                    for name, value in (
                        ("From Bank", from_bank), ("sender Account", sender), ("To Bank", to_bank),
                        ("receiver Account", receiver), ("Receiving Currency", receiving_code),
                        ("Payment Currency", payment_code), ("Payment Format", format_code),
                    ):
                        if saml_d and name in ("From Bank", "To Bank"):
                            continue
                        if not value.strip():
                            raise ValueError(f"{name} is empty")
                    label = label.strip()
                    if label not in {"0", "1"}:
                        raise ValueError(f"invalid Is Laundering {label!r}: expected 0 or 1")
                    timestamps.append(
                        _parse_saml_d_time(date_text, time_text) if saml_d else _parse_minute(timestamp)
                    )
                    src.append(accounts.setdefault((from_bank, sender), len(accounts)))
                    dst.append(accounts.setdefault((to_bank, receiver), len(accounts)))
                    received.append(_parse_amount(amount_received, "Amount Received"))
                    paid.append(_parse_amount(amount_paid, "Amount Paid"))
                    receiving_currency.append(currencies.setdefault(receiving_code, len(currencies)))
                    payment_currency.append(currencies.setdefault(payment_code, len(currencies)))
                    payment_format.append(formats.setdefault(format_code, len(formats)))
                    labels.append(int(label))
                except ValueError as error:
                    raise ValueError(f"CSV line {reader.line_num} (edge_id {row_number}): {error}") from error
                if row_number == max_rows:
                    break
        except csv.Error as error:
            raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    if not timestamps:
        raise ValueError("CSV has no transaction rows")

    order = np.argsort(timestamps, kind="stable")
    account_keys = tuple(sorted(accounts))
    account_ids = np.empty(len(accounts), dtype=np.int64)
    for index, key in enumerate(account_keys):
        account_ids[accounts[key]] = index
    currency_names = np.asarray(tuple(currencies))
    format_names = np.asarray(tuple(formats))
    transactions = Transactions(
        edge_id=order + 1,
        timestamp=np.asarray(timestamps)[order],
        src=account_ids[np.asarray(src)[order]],
        dst=account_ids[np.asarray(dst)[order]],
        amount_received=np.asarray(received)[order],
        amount_paid=np.asarray(paid)[order],
        receiving_currency=currency_names[np.asarray(receiving_currency)[order]],
        payment_currency=currency_names[np.asarray(payment_currency)[order]],
        payment_format=format_names[np.asarray(payment_format)[order]],
        accounts=account_keys,
    )
    transactions.validate()
    sorted_labels = np.asarray(labels)[order]
    for name in ARRAY_FIELDS:
        getattr(transactions, name).flags.writeable = False
    sorted_labels.flags.writeable = False
    return Dataset(transactions, sorted_labels, fingerprint)


def chronological_split(transactions: Transactions, labels: np.ndarray | None = None) -> Split:
    """Find the earliest minimum of the two boundary errors in O(timestamp groups)."""
    timestamps = transactions.timestamp
    count = len(transactions)
    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("Transactions must be sorted by timestamp before splitting")
    if labels is not None and (labels.shape != (count,) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Labels must be binary and aligned to transaction rows")
    candidates = np.flatnonzero(timestamps[:-1] != timestamps[1:]) + 1
    if candidates.size < 2:
        raise ValueError("At least three distinct timestamps are required for three nonempty splits")
    first = int(candidates[0])
    best_first = (abs(100 * first - 70 * count), first)
    best_pair = None
    for ending in candidates[1:]:
        boundary = int(ending)
        pair = (best_first[0] + abs(100 * boundary - 85 * count), best_first[1], boundary)
        if best_pair is None or pair < best_pair:
            best_pair = pair
        best_first = min(best_first, (abs(100 * boundary - 70 * count), boundary))

    _, val_start, test_start = best_pair
    codes = np.empty(count, dtype=np.uint8)
    metadata = {
        "source_rows": count,
        "timestamp_basis": "UTC Unix seconds, original source resolution (HI-Small: minute, SAML-D: second)",
        "target_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "boundaries": {"val_start": int(timestamps[val_start]), "test_start": int(timestamps[test_start])},
        "splits": {},
    }
    boundaries = (0, val_start, test_start, count)
    for code, name in enumerate(SPLIT_NAMES):
        start, end = boundaries[code : code + 2]
        codes[start:end] = code
        item = {
            "count": end - start,
            "ratio": (end - start) / count,
            "min_timestamp": int(timestamps[start]),
            "max_timestamp": int(timestamps[end - 1]),
        }
        if labels is not None:
            item["positive_count"] = int(labels[start:end].sum())
            item["positive_rate"] = item["positive_count"] / item["count"]
        metadata["splits"][name] = item

    digest = hashlib.sha256()
    for array_values in (transactions.edge_id.astype("<i8", copy=False), timestamps.astype("<i8", copy=False), codes):
        digest.update(np.ascontiguousarray(array_values))
    fingerprint = digest.hexdigest()
    metadata["sha256"] = fingerprint
    return Split(codes, metadata, fingerprint)


def write_split(directory: Path | str, transactions: Transactions, split: Split) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(directory)
    split_column = pa.DictionaryArray.from_arrays(pa.array(split.codes), pa.array(SPLIT_NAMES))
    table = pa.table(
        {"edge_id": transactions.edge_id, "timestamp": transactions.timestamp, "split": split_column}
    )
    with _atomic_path(root / "split_index.parquet") as output:
        pq.write_table(table, output, compression="zstd")
    with _atomic_path(root / "split.json") as output:
        output.write_text(json.dumps(split.metadata, indent=2) + "\n", encoding="utf-8")


def save_transactions(directory: Path | str, dataset: Dataset) -> None:
    """Write individual arrays so local workers can reopen read-only memory maps."""
    root = Path(directory)
    for name in ARRAY_FIELDS + ("labels",):
        values = dataset.labels if name == "labels" else getattr(dataset.transactions, name)
        with _atomic_path(root / f"{name}.npy") as temporary:
            with temporary.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
    with _atomic_path(root / "dataset.json") as temporary:
        temporary.write_text(
            json.dumps({"version": 1, "sha256": dataset.sha256, "accounts": dataset.transactions.accounts}),
            encoding="utf-8",
        )


def load_transactions(directory: Path | str) -> Dataset:
    root = Path(directory)
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if metadata["version"] != 1:
        raise ValueError(f"Unsupported transaction cache version {metadata['version']}")
    arrays = {
        name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in ARRAY_FIELDS
    }
    labels = np.load(root / "labels.npy", mmap_mode="r", allow_pickle=False)
    if any(values.shape != labels.shape for values in arrays.values()):
        raise ValueError("Cached transaction arrays have different lengths")
    transactions = Transactions(**arrays, accounts=tuple(tuple(key) for key in metadata["accounts"]))
    return Dataset(transactions, labels, metadata["sha256"])
