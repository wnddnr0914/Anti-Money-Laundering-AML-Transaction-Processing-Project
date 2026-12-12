"""Past-only transaction attributes for the Part 1 Multi-FraudGT variants."""

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import file_digest, sha256
from itertools import groupby, islice
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter
from uuid import uuid4

import numpy as np


FEATURE_VERSION = 1
BASE_NAMES = ("elapsed_seconds", "amount_received", "receiving_currency_code", "payment_format_code")
MOMENT_NAMES = ("mean", "sum", "variance", "skewness", "excess_kurtosis")
STAT_NAMES = (
    "unique_counterparties", "transactions", "unique_per_transaction",
    *(f"amount_{name}" for name in MOMENT_NAMES),
    *(f"time_{name}" for name in MOMENT_NAMES),
    "amount_samples",
)
VERTEX_WIDTH = 4 * len(STAT_NAMES)


@dataclass(frozen=True)
class FeatureConfig:
    scatter_window: int = 6 * 60 * 60
    cycle_window: int = 24 * 60 * 60
    vertex_window: int = 24 * 60 * 60
    simple_cycle_max: int = 10
    scatter_bins: tuple[int, ...] = (2, 3, 4, 5, 10)
    temporal_bins: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10)
    simple_bins: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10)

    def __post_init__(self):
        if min(self.scatter_window, self.cycle_window, self.vertex_window) <= 0:
            raise ValueError("feature windows must be positive")
        if self.simple_cycle_max < 2:
            raise ValueError("simple_cycle_max must be at least 2")
        for bins in (self.scatter_bins, self.temporal_bins, self.simple_bins):
            if not bins or bins[0] != 2 or tuple(bins) != tuple(sorted(set(bins))):
                raise ValueError("motif bins must increase strictly from 2")

    @property
    def motif_width(self):
        return len(self.scatter_bins) + len(self.temporal_bins) + len(self.simple_bins)


@dataclass(frozen=True)
class FeatureStore:
    base: np.ndarray
    ports: np.ndarray
    motif: np.ndarray | None = None
    vertex: np.ndarray | None = None
    timings: dict | None = None

    @property
    def edge_dim(self):
        return 5 + sum(block.shape[1] for block in (self.motif, self.vertex) if block is not None)

    def attrs(self, positions, reverse=False):
        """Gather one relation's float32 attributes by chronological row position."""
        positions = np.atleast_1d(np.asarray(positions, dtype=np.int64))
        parts = [self.base[positions], self.ports[positions, int(reverse), None]]
        if self.motif is not None:
            parts.append(self.motif[positions])
        if self.vertex is not None:
            vertex = self.vertex[positions]
            if reverse:
                half = self.vertex.shape[1] // 2
                vertex = np.concatenate((vertex[:, half:], vertex[:, :half]), axis=1)
            parts.append(vertex)
        return np.concatenate(parts, axis=1)


def feature_schema(*, motif=False, vertex=False, config=None):
    config = FeatureConfig(**config) if isinstance(config, dict) else config or FeatureConfig()
    standardization = "z-score using prior timestamps and sample standard deviation; denominator 1 for n<2 or zero variance"

    def column(name, formula, scale="identity", window=None):
        return {"name": name, "formula": formula, "scale": scale, "window_seconds": window, "dtype": "float32"}

    base = [
        column(BASE_NAMES[0], "timestamp minus first observed timestamp", standardization),
        column(BASE_NAMES[1], "Amount Received", standardization),
        column(BASE_NAMES[2], "receiving currency registered in lexical order after each minute; unknown code -1", standardization),
        column(BASE_NAMES[3], "payment format registered in lexical order after each minute; unknown code -1", standardization),
    ]
    motif_columns = []
    if motif:
        definitions = (
            ("scatter_gather", config.scatter_bins, config.scatter_window, "patterns containing the query, binned by distinct intermediate accounts"),
            ("temporal_cycle", config.temporal_bins, config.cycle_window, "simple cycles closed by the query with strictly increasing prior edge times, binned by edge count"),
            ("simple_cycle", config.simple_bins, config.cycle_window, f"directed simple cycles containing the query of at most {config.simple_cycle_max} edges, binned by edge count"),
        )
        for name, bins, window, description in definitions:
            for index, low in enumerate(bins):
                interval = f"[{low}, {bins[index + 1]})" if index + 1 < len(bins) else f"[{low}, infinity)"
                motif_columns.append(column(f"{name}_ge_{low}", f"{description}; range {interval}", "log1p", window))

    vertex_columns = []
    if vertex:
        stat_formulas = (
            "number of distinct counterparties", "number of transactions", "distinct counterparties / transactions",
            *(f"population {name} of Amount Received in current receiving currency" for name in MOMENT_NAMES),
            *(f"population {name} of seconds since the first observed timestamp" for name in MOMENT_NAMES),
            "number of transactions in current receiving currency",
        )
        for node in ("source", "destination"):
            for direction in ("outgoing", "incoming"):
                for name, formula in zip(STAT_NAMES, stat_formulas, strict=True):
                    vertex_columns.append(column(f"{node}_{direction}_{name}", formula, standardization, config.vertex_window))

    relations = {}
    for relation, direction in (("to", "receiving"), ("rev_to", "sending")):
        port = column(f"{direction}_port", f"{direction} account's zero-based local counterparty number; unseen -1")
        relations[relation] = base + [port] + motif_columns + vertex_columns
    return {
        "version": FEATURE_VERSION,
        "dtype": "float32",
        "edge_dim": len(relations["to"]),
        "node_columns": [column("constant", "1"), column("ego", "1 for either query endpoint, 0 otherwise")],
        "relations": relations,
        "relation_rules": {"rev_to": "shares base and motif; swaps source/destination vertex blocks, preserving actual transaction directions"},
        "parameters": asdict(config),
        "time_window": "(query_timestamp - window_seconds, query_timestamp)",
        "base_first_minute": "zero vector; registered category codes enter the scaler after the minute commits",
        "vertex_zero_rule": "empty samples, zero denominators and undefined standardized moments map to 0 before z-score",
    }


class _RunningScale:
    def __init__(self, width, state=None):
        state = state or {}
        self.count = state.get("count", 0)
        self.mean = np.asarray(state.get("mean", np.zeros(width)), dtype=np.float64)
        self.m2 = np.asarray(state.get("m2", np.zeros(width)), dtype=np.float64)

    def transform(self, values):
        if not self.count:
            return np.zeros_like(values)
        if self.count == 1:
            return values - self.mean
        std = np.sqrt(self.m2 / (self.count - 1))
        return (values - self.mean) / np.where(std > 0, std, 1.0)

    def update(self, values):
        # Sort each column so roundoff is independent of the order within a minute.
        values = np.sort(values, axis=0)
        size = len(values)
        mean = values.mean(axis=0)
        m2 = np.square(values - mean).sum(axis=0)
        total = self.count + size
        delta = mean - self.mean
        self.m2 += m2 + np.square(delta) * (self.count * size / total)
        self.mean += delta * (size / total)
        self.count = total

    def state(self):
        return {"count": self.count, "mean": self.mean.tolist(), "m2": self.m2.tolist()}


def _groups(timestamp, start=0):
    changes = np.flatnonzero(timestamp[start + 1:] != timestamp[start:-1]) + start + 1
    for stop in changes:
        yield start, int(stop)
        start = int(stop)
    if start < len(timestamp):
        yield start, len(timestamp)


def _write_json(path, payload):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as out:
            json.dump(payload, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _file_sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


class _CacheBlock:
    def __init__(self, root, key, name, timestamp, width, durable_root=None):
        self.cursor = 0
        self.seconds = 0.0
        self.state = {}
        self.commit_clock = perf_counter()
        self.metadata_path = None
        self.archive = durable_root / f"{name}-{key}" if durable_root is not None else None
        self.timestamp = timestamp
        shape = (len(timestamp), width)
        if root is None:
            self.values = np.empty(shape, dtype=np.float32)
            return

        root.mkdir(parents=True, exist_ok=True)
        values_path = root / f"{name}-{key}.npy"
        self.metadata_path = root / f"{name}-{key}.json"
        try:
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            cached = np.load(values_path, mmap_mode="r+")
            cursor = meta["next_position"]
            if cached.shape != shape or cached.dtype != np.float32 or not self._at_boundary(cursor):
                raise ValueError("local feature cache differs from its manifest")
            self.values = cached
            self._set_progress(meta)
        except (OSError, ValueError, KeyError, TypeError):
            self.metadata_path.unlink(missing_ok=True)
            self.values = np.lib.format.open_memmap(values_path, mode="w+", dtype=np.float32, shape=shape)
        if self.archive is not None:
            self.archive.mkdir(parents=True, exist_ok=True)
            self._restore_archive()

    def _at_boundary(self, cursor):
        size = len(self.timestamp)
        return isinstance(cursor, int) and (
            cursor in (0, size) or 0 < cursor < size and self.timestamp[cursor - 1] < self.timestamp[cursor]
        )

    def _set_progress(self, payload):
        self.seconds = float(payload["seconds"])
        self.state = payload["state"]
        self.cursor = payload["next_position"]

    def _restore_archive(self):
        if self.cursor and not any(self.archive.glob(f"*-{self.cursor:012d}.json")):
            payload = {"next_position": self.cursor, "state": self.state, "seconds": self.seconds}
            self._archive_range(0, payload)
        while manifests := sorted(self.archive.glob(f"{self.cursor:012d}-*.json"), reverse=True):
            for manifest in manifests:
                try:
                    payload = json.loads(manifest.read_text(encoding="utf-8"))
                    start, stop = payload["start"], payload["next_position"]
                    if start != self.cursor or stop <= start or not self._at_boundary(stop):
                        continue
                    path = manifest.with_suffix(".npy")
                    if path.stat().st_size != payload["bytes"] or _file_sha(path) != payload["sha256"]:
                        continue
                    values = np.load(path, mmap_mode="r")
                    if values.dtype != np.float32 or values.shape != (stop - start, self.values.shape[1]):
                        continue
                    self.values[start:stop] = values
                    self.values.flush()
                    _write_json(self.metadata_path, payload)
                    self._set_progress(payload)
                    break
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            else:
                break

    def _archive_range(self, start, payload):
        cursor = payload["next_position"]
        prefix = f"{start:012d}-{cursor:012d}"
        ticket = uuid4().hex
        local = self.metadata_path.with_name(f".{prefix}.{ticket}.npy")
        remote_tmp = self.archive / f".{prefix}.{ticket}.tmp"
        try:
            np.save(local, self.values[start:cursor], allow_pickle=False)
            byte_count = local.stat().st_size
            checksum = _file_sha(local)
            shutil.copyfile(local, remote_tmp)
            if remote_tmp.stat().st_size != byte_count or _file_sha(remote_tmp) != checksum:
                raise OSError(f"feature shard verification failed: {prefix}")
            os.replace(remote_tmp, self.archive / f"{prefix}.npy")
            manifest = {**payload, "start": start, "bytes": byte_count, "sha256": checksum}
            _write_json(self.archive / f"{prefix}.json", manifest)
        finally:
            local.unlink(missing_ok=True)
            remote_tmp.unlink(missing_ok=True)

    def commit(self, cursor, state, seconds):
        payload = {"next_position": cursor, "state": state, "seconds": seconds}
        if self.metadata_path is not None:
            self.values.flush()
            if self.archive is not None:
                self._archive_range(self.cursor, payload)
            _write_json(self.metadata_path, payload)
        self._set_progress(payload)
        self.commit_clock = perf_counter()

    def due(self, cursor, shard_rows):
        return (
            cursor - self.cursor >= shard_rows
            or cursor == len(self.timestamp)
            or self.metadata_path is not None and perf_counter() - self.commit_clock >= 15 * 60
        )


class _PortRegistry:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.next_send = np.zeros(num_nodes, dtype=np.int64)
        self.next_receive = np.zeros(num_nodes, dtype=np.int64)
        self.pairs = {}

    def keys(self, source, destination):
        return source * self.num_nodes + destination

    def ports(self, keys):
        values = np.fromiter((self.pairs.get(int(key), -1) for key in keys), dtype=np.int64, count=len(keys))
        ports = np.column_stack(divmod(values, self.num_nodes))
        ports[values < 0] = -1
        return ports

    def register(self, keys):
        # Lexically sorted account IDs make both directional neighbour insertions stable.
        for pair in np.unique(keys):
            key = int(pair)
            if key not in self.pairs:
                source, destination = divmod(key, self.num_nodes)
                self.pairs[key] = int(self.next_receive[destination]) * self.num_nodes + int(self.next_send[source])
                self.next_send[source] += 1
                self.next_receive[destination] += 1


def _lookup(values, vocabulary):
    return np.fromiter((vocabulary.get(value, -1) for value in values), dtype=np.float64, count=len(values))


def _build_base(block, tx, shard_rows):
    if block.cursor == len(tx.timestamp):
        return
    start_time = perf_counter()
    seconds = block.seconds
    scale = _RunningScale(4, block.state.get("scale"))
    categories = block.state.get("categories", [{}, {}])
    ports = _PortRegistry(tx.num_nodes)
    if block.cursor:
        for start, stop in _groups(tx.timestamp[:block.cursor]):
            ports.register(ports.keys(tx.src[start:stop], tx.dst[start:stop]))

    for start, stop in _groups(tx.timestamp, block.cursor):
        rows = slice(start, stop)
        elapsed = tx.timestamp[rows] - tx.timestamp[0]
        amount = tx.amount_received[rows]
        categorical = (tx.receiving_currency[rows], tx.payment_format[rows])
        keys = ports.keys(tx.src[rows], tx.dst[rows])
        codes = [_lookup(values, vocabulary) for values, vocabulary in zip(categorical, categories, strict=True)]
        block.values[rows, :4] = scale.transform(np.column_stack((elapsed, amount, *codes)))
        block.values[rows, 4:] = ports.ports(keys)

        for values, vocabulary in zip(categorical, categories, strict=True):
            for value in np.unique(values):
                vocabulary.setdefault(str(value), len(vocabulary))
        committed = [_lookup(values, vocabulary) for values, vocabulary in zip(categorical, categories, strict=True)]
        scale.update(np.column_stack((elapsed, amount, *committed)))
        ports.register(keys)
        if block.due(stop, shard_rows):
            block.commit(stop, {"scale": scale.state(), "categories": categories}, seconds + perf_counter() - start_time)


def _moments(values):
    count = len(values)
    if count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    if count == 1:
        return float(values[0]), float(values[0]), 0.0, 0.0, 0.0
    total = float(np.sum(values, dtype=np.float64))
    mean = total / count
    centered = values - mean
    variance = float(np.dot(centered, centered) / count)
    if variance == 0:
        return mean, total, 0.0, 0.0, 0.0
    normalized = centered / math.sqrt(variance)
    squared = normalized * normalized
    return mean, total, variance, float(np.dot(squared, normalized) / count), float(np.dot(squared, squared) / count - 3)


def _vertex_group(tx, index, start, stop, window):
    timestamp = int(tx.timestamp[start])
    values = np.empty((stop - start, VERTEX_WIDTH), dtype=np.float64)
    zero = (0.0,) * len(STAT_NAMES)

    @lru_cache(maxsize=None)
    def account_history(account, relation):
        rows = index.history(account, relation, timestamp, since=timestamp - window)
        other = tx.src if relation == "to" else tx.dst
        distinct = len(np.unique(other[rows]))
        times = _moments(tx.timestamp[rows] - tx.timestamp[0])
        return tx.receiving_currency[rows], tx.amount_received[rows], distinct, times

    @lru_cache(maxsize=None)
    def account_features(account, relation, currency):
        currencies, amounts, distinct, times = account_history(account, relation)
        if not len(amounts):
            return zero
        matching = amounts[currencies == currency]
        return distinct, len(amounts), distinct / len(amounts), *_moments(matching), *times, len(matching)

    for row in range(start, stop):
        source, destination = int(tx.src[row]), int(tx.dst[row])
        currency = tx.receiving_currency[row]
        values[row - start] = (
            *account_features(source, "rev_to", currency),
            *account_features(source, "to", currency),
            *account_features(destination, "rev_to", currency),
            *account_features(destination, "to", currency),
        )
    account_features.cache_clear()
    account_history.cache_clear()
    return values


def _build_vertex(block, tx, index, config, shard_rows):
    start_time = perf_counter()
    seconds = block.seconds
    scale = _RunningScale(VERTEX_WIDTH, block.state.get("scale"))
    for start, stop in _groups(tx.timestamp, block.cursor):
        raw = _vertex_group(tx, index, start, stop, config.vertex_window)
        block.values[start:stop] = scale.transform(raw)
        scale.update(raw)
        if block.due(stop, shard_rows):
            block.commit(stop, {"scale": scale.state()}, seconds + perf_counter() - start_time)


def _window_adjacency(tx, index, timestamp, window):
    @lru_cache(maxsize=4096)
    def neighbors(account, reverse=False):
        relation = "to" if reverse else "rev_to"
        other = tx.src if reverse else tx.dst
        rows = index.history(account, relation, timestamp, since=timestamp - window)
        adjacency = {}
        for neighbor, edge_time in zip(other[rows], tx.timestamp[rows], strict=True):
            adjacency.setdefault(int(neighbor), []).append(int(edge_time))
        return adjacency

    return neighbors


def _scatter_gather(source, destination, neighbors, bins):
    counts = [0] * len(bins)
    # Treat the query first as scatter -> intermediate, then as intermediate -> gather.
    for outer, middle, reverse in ((source, destination, False), (destination, source, True)):
        intermediates = set(neighbors(outer, reverse)) | {middle}
        for other_outer in neighbors(middle, reverse):
            if other_outer in (outer, middle):
                continue
            common = intermediates.intersection(neighbors(other_outer, not reverse))
            common.difference_update((outer, other_outer))
            if len(common) >= 2:
                counts[bisect_right(bins, len(common)) - 1] += 1
    return counts


def _simple_cycles(source, destination, neighbors, max_length, bins):
    counts = [0] * len(bins)
    if not neighbors(source, True):
        return counts

    # A reverse hop distance is a lower bound for every simple completion.
    distance = {source: 0}
    frontier = {source}
    for hops in range(1, max_length):
        frontier = {other for node in frontier for other in neighbors(node, True)} - distance.keys()
        if not frontier:
            break
        distance.update(dict.fromkeys(frontier, hops))
    if destination not in distance:
        return counts

    visited = {destination}

    def walk(node, length, multiplicity):
        for other, times in neighbors(node).items():
            if other == source:
                counts[bisect_right(bins, length + 1) - 1] += multiplicity * len(times)
            elif other not in visited and length + 1 + distance.get(other, max_length) <= max_length:
                visited.add(other)
                walk(other, length + 1, multiplicity * len(times))
                visited.remove(other)

    walk(destination, 1, 1)
    return counts


def _temporal_cycles(source, destination, neighbors, cutoff, bins):
    counts = [0] * len(bins)
    closing_times = neighbors(source, True)
    if not closing_times:
        return counts
    last_close = max(times[-1] for times in closing_times.values())

    def steps(node, after):
        for other, times in neighbors(node).items():
            eligible = islice(times, bisect_right(times, after), None)
            if other == source:
                matches = len(times) - bisect_right(times, after)
                if matches:
                    yield source, after, matches
            else:
                for when, group in groupby(eligible):
                    if when >= last_close:
                        break
                    yield other, when, sum(1 for _ in group)

    # The temporal cycle is defined by time order and a simple vertex path.
    # Its final bin accepts cycles longer than ten, so there is no fixed depth cap.
    visited = {destination}
    stack = [(destination, steps(destination, cutoff), 1)]
    while stack:
        node, candidates, multiplicity = stack[-1]
        candidate = next(candidates, None)
        if candidate is None:
            stack.pop()
            visited.remove(node)
            continue
        other, when, matches = candidate
        if other == source:
            length = len(stack) + 1
            counts[bisect_right(bins, length) - 1] += multiplicity * matches
        elif other not in visited:
            visited.add(other)
            stack.append((other, steps(other, when), multiplicity * matches))
    return counts


def _motif_group(tx, index, config, group):
    start, stop = group
    timestamp = int(tx.timestamp[start])
    values = np.zeros((stop - start, config.motif_width), dtype=np.float32)
    scatter_neighbors = _window_adjacency(tx, index, timestamp, config.scatter_window)
    cycle_neighbors = _window_adjacency(tx, index, timestamp, config.cycle_window)

    @lru_cache(maxsize=None)
    def motifs(source, destination):
        scatter = _scatter_gather(source, destination, scatter_neighbors, config.scatter_bins)
        temporal = _temporal_cycles(source, destination, cycle_neighbors, timestamp - config.cycle_window, config.temporal_bins)
        simple = _simple_cycles(source, destination, cycle_neighbors, config.simple_cycle_max, config.simple_bins)
        counts = scatter + temporal + simple
        return [math.log1p(count) if count.bit_length() < 1024 else math.log(count) for count in counts]

    for position in range(start, stop):
        source, destination = int(tx.src[position]), int(tx.dst[position])
        if source != destination:
            values[position - start] = motifs(source, destination)
    return values


def _motif_results(groups, tx, index, config, workers):
    if workers <= 1:
        for group in groups:
            yield group, _motif_group(tx, index, config, group)
        return

    def calculate(group):
        return _motif_group(tx, index, config, group)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(groups, workers * 2)):
            yield from zip(batch, pool.map(calculate, batch), strict=True)


def _build_motif(block, tx, index, config, shard_rows, workers):
    start_time = perf_counter()
    seconds = block.seconds
    groups = _groups(tx.timestamp, block.cursor)
    for (start, stop), values in _motif_results(groups, tx, index, config, workers):
        block.values[start:stop] = values
        if block.due(stop, shard_rows):
            block.commit(stop, {}, seconds + perf_counter() - start_time)


def _transaction_key(tx):
    digest = sha256()
    for array in (tx.edge_id, tx.timestamp, tx.src, tx.dst, tx.amount_received, tx.receiving_currency, tx.payment_format):
        digest.update(str(array.dtype).encode())
        digest.update(memoryview(np.ascontiguousarray(array).view(np.uint8)))
    return digest.hexdigest()


def build_features(
    transactions, index, *, motif=False, vertex=False, cache_dir=None, config=None,
    workers=0, shard_rows=100_000, data_id=None, durable_dir=None,
):
    """Build reusable FP32 attributes and journal progress at closed time-group boundaries."""
    config = FeatureConfig(**config) if isinstance(config, dict) else config or FeatureConfig()
    if shard_rows < 1 or workers < 0 or not len(transactions.timestamp):
        raise ValueError("expected positive shard_rows, nonnegative workers and nonempty transactions")
    root = Path(cache_dir) if cache_dir is not None else None
    durable_root = Path(durable_dir) if durable_dir is not None else None
    if durable_root is not None and root is None:
        raise ValueError("durable feature shards require a local cache_dir")
    tx = transactions
    if root is not None:
        data_key = data_id or _transaction_key(tx)
        base_key = sha256(f"{FEATURE_VERSION}:{data_key}".encode()).hexdigest()
        config_key = json.dumps(asdict(config), sort_keys=True)
        feature_key = sha256(f"{base_key}:{config_key}".encode()).hexdigest()
    else:
        base_key = feature_key = ""

    base = _CacheBlock(root, base_key, "base-ports", tx.timestamp, 6, durable_root)
    _build_base(base, tx, shard_rows)
    times = {"base_ports_s": base.seconds}
    motif_values = vertex_values = None
    if motif:
        block = _CacheBlock(root, feature_key, "motif", tx.timestamp, config.motif_width, durable_root)
        _build_motif(block, tx, index, config, shard_rows, workers)
        motif_values = block.values
        times["motif_s"] = block.seconds
    if vertex:
        block = _CacheBlock(root, feature_key, "vertex", tx.timestamp, VERTEX_WIDTH, durable_root)
        _build_vertex(block, tx, index, config, shard_rows)
        vertex_values = block.values
        times["vertex_s"] = block.seconds
    return FeatureStore(base.values[:, :4], base.values[:, 4:], motif_values, vertex_values, times)
