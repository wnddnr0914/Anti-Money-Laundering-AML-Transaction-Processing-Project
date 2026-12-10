"""Immutable timestamp-ordered CSR indexes and target-specific causal sampling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import SPLIT_NAMES, Transactions, _atomic_path


RELATIONS = ("to", "rev_to")


@dataclass(frozen=True)
class _CSR:
    offsets: np.ndarray
    rows: np.ndarray
    timestamps: np.ndarray

    @classmethod
    def build(cls, endpoint: np.ndarray, timestamp: np.ndarray, nodes: int) -> _CSR:
        rows = np.argsort(endpoint, kind="stable")
        offsets = np.empty(nodes + 1, dtype=np.int64)
        offsets[0] = 0
        np.bincount(endpoint, minlength=nodes).cumsum(out=offsets[1:])
        timestamps = timestamp[rows]
        for values in (offsets, rows, timestamps):
            values.flags.writeable = False
        return cls(offsets, rows, timestamps)

    def history(self, node: int, before: int, since: int | None) -> np.ndarray:
        start, stop = self.offsets[node : node + 2]
        timestamps = self.timestamps[start:stop]
        right = start + np.searchsorted(timestamps, before, side="left")
        left = start if since is None else start + np.searchsorted(timestamps, since, side="right")
        return self.rows[left:right]


def _graph_fingerprint(transactions: Transactions) -> str:
    fingerprint = hashlib.sha256()
    for values in (transactions.edge_id, transactions.timestamp, transactions.src, transactions.dst):
        fingerprint.update(np.ascontiguousarray(values, dtype="<i8"))
    return fingerprint.hexdigest()


class CausalIndex:
    """Return source row positions for both directed model relations."""

    def __init__(self, transactions: Transactions):
        if np.any(transactions.timestamp[1:] < transactions.timestamp[:-1]):
            raise ValueError("Transactions must be sorted by timestamp before building the causal index")
        self.transactions = transactions
        self._relations = {
            "to": _CSR.build(transactions.dst, transactions.timestamp, transactions.num_nodes),
            "rev_to": _CSR.build(transactions.src, transactions.timestamp, transactions.num_nodes),
        }

    def history(self, node: int, relation: str, t: int, *, since: int | None = None) -> np.ndarray:
        """Get strictly preceding rows in timestamp and edge-ID order."""
        if node < 0 or node >= self.transactions.num_nodes:
            raise IndexError(f"Account index {node} is outside the graph")
        if since is not None and since >= t:
            return self._relations[relation].rows[:0]
        return self._relations[relation].history(node, t, since)

    def sample(
        self, query_index: int, *, split: str, seed: int = 42, fanouts: tuple[int, ...] = (50, 50)
    ) -> dict[str, np.ndarray]:
        """Uniformly sample incoming edges per node, hop and relation."""
        if query_index < 0 or query_index >= len(self.transactions):
            raise IndexError(f"Query position {query_index} is outside the transactions")
        split_code = SPLIT_NAMES.index(split)
        query_time = int(self.transactions.timestamp[query_index])
        query_id = int(self.transactions.edge_id[query_index])
        frontier = {
            int(self.transactions.src[query_index]),
            int(self.transactions.dst[query_index]),
        }
        visited = set(frontier)
        selected: dict[str, set[int]] = {relation: set() for relation in RELATIONS}
        neighbor_ends = {"to": self.transactions.src, "rev_to": self.transactions.dst}
        for hop, fanout in enumerate(fanouts):
            if fanout < 0:
                raise ValueError("Fanouts must be nonnegative")
            if not frontier or fanout == 0:
                break
            next_frontier: set[int] = set()
            ordered_nodes = sorted(frontier)
            for code, relation in enumerate(RELATIONS):
                rng = None
                csr = self._relations[relation]
                for node in ordered_nodes:
                    candidates = csr.history(node, query_time, None)
                    if len(candidates) > fanout:
                        if rng is None:
                            rng = np.random.default_rng([seed, split_code, query_id, hop, code])
                        candidates = candidates[rng.choice(len(candidates), fanout, replace=False)]
                    selected[relation].update(candidates.tolist())
                    next_frontier.update(neighbor_ends[relation][candidates].tolist())
            frontier = next_frontier - visited
            visited.update(frontier)
        return {
            relation: np.asarray(sorted(rows), dtype=np.int64)
            for relation, rows in selected.items()
        }

    def save(self, directory: Path | str) -> None:
        root = Path(directory)
        for relation, csr in self._relations.items():
            for name in ("offsets", "rows", "timestamps"):
                with _atomic_path(root / f"{relation}_{name}.npy") as temporary:
                    with temporary.open("wb") as stream:
                        np.save(stream, getattr(csr, name), allow_pickle=False)
        with _atomic_path(root / "csr.json") as temporary:
            temporary.write_text(
                json.dumps({"version": 1, "graph_sha256": _graph_fingerprint(self.transactions)}),
                encoding="utf-8",
            )

    @classmethod
    def load(cls, transactions: Transactions, directory: Path | str) -> CausalIndex:
        root = Path(directory)
        metadata = json.loads((root / "csr.json").read_text(encoding="utf-8"))
        if metadata["version"] != 1 or metadata["graph_sha256"] != _graph_fingerprint(transactions):
            raise ValueError("CSR cache does not match the source transaction graph")
        index = cls.__new__(cls)
        index.transactions = transactions
        index._relations = {
            relation: _CSR(
                **{
                    name: np.load(root / f"{relation}_{name}.npy", mmap_mode="r", allow_pickle=False)
                    for name in ("offsets", "rows", "timestamps")
                }
            )
            for relation in RELATIONS
        }
        for relation, csr in index._relations.items():
            if (
                csr.offsets.shape != (transactions.num_nodes + 1,)
                or csr.rows.shape != (len(transactions),)
                or csr.timestamps.shape != csr.rows.shape
            ):
                raise ValueError(f"Invalid CSR array shapes for relation {relation}")
        return index
