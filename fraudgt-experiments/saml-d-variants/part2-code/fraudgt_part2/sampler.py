"""Disjoint, query-time causal neighbor sampling for FraudGT."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch

from .data import SPLITS, TransactionGraph


@dataclass(frozen=True)
class RelationEdges:
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    edge_id: torch.Tensor
    timestamp: torch.Tensor
    query_owner: torch.Tensor
    delta_t: torch.Tensor

    def _map(self, action: Callable[[torch.Tensor], torch.Tensor]) -> RelationEdges:
        return RelationEdges(*(action(getattr(self, field.name)) for field in fields(self)))


@dataclass(frozen=True)
class GraphBatch:
    node_x: torch.Tensor
    relations: dict[str, RelationEdges]
    query_index: torch.Tensor
    query_attr: torch.Tensor
    query_id: torch.Tensor
    query_timestamp: torch.Tensor

    def _map(self, action: Callable[[torch.Tensor], torch.Tensor]) -> GraphBatch:
        return GraphBatch(action(self.node_x), {name: edge._map(action) for name, edge in self.relations.items()},
                          action(self.query_index), action(self.query_attr), action(self.query_id),
                          action(self.query_timestamp))

    def to(self, device: torch.device | str, non_blocking: bool = False) -> GraphBatch:
        return self._map(lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> GraphBatch:
        return self._map(torch.Tensor.pin_memory)


class CausalSampler:
    """Sample independent two-hop graphs using strict per-query history cutoffs."""

    def __init__(self, data: TransactionGraph, *, variant: str = "T", fanouts: tuple[int, int] = (50, 50), seed: int = 42):
        if variant not in ("B5", "M", "V", "T", "MVT"):
            raise ValueError(f"unknown variant {variant!r}")
        if len(fanouts) != 2 or any(fanout < 0 for fanout in fanouts):
            raise ValueError("fanouts must specify two non-negative hop sizes")
        if ("M" in variant and data.motif is None) or ("V" in variant and data.volume is None):
            raise ValueError(f"{variant} requires a shared M/V feature cache")
        self.data = data
        self.variant = variant
        self.fanouts = fanouts
        self.seed = seed

    def _feature_rows(self, rows: np.ndarray, reverse: bool = False) -> np.ndarray:
        data = self.data
        motif_width = data.motif.shape[1] if "M" in self.variant else 0
        volume_width = data.volume.shape[1] if "V" in self.variant else 0
        volume_start = 5 + motif_width
        attributes = np.empty((len(rows), volume_start + volume_width), dtype=np.float32)
        attributes[:, :4] = data.base[rows]
        attributes[:, 4] = data.ports[rows, int(reverse)]
        if "M" in self.variant:
            attributes[:, 5:volume_start] = data.motif[rows]
        if "V" in self.variant:
            midpoint = volume_width // 2
            if reverse:
                attributes[:, volume_start:volume_start + midpoint] = data.volume[rows, midpoint:]
                attributes[:, volume_start + midpoint:] = data.volume[rows, :midpoint]
            else:
                attributes[:, volume_start:] = data.volume[rows]
        return attributes

    def _sample(self, query_row: int, split_code: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        data = self.data
        query_time = data.timestamp[query_row]
        query_id = int(data.edge_id[query_row])
        frontier = sorted({int(data.src[query_row]), int(data.dst[query_row])})
        visited = set(frontier)
        selected = ([], [])
        relationships = ((data.incoming, data.src), (data.outgoing, data.dst))
        for hop, fanout in enumerate(self.fanouts):
            if not frontier or not fanout:
                break
            neighbors = set()
            for relation, (csr, origins) in enumerate(relationships):
                rng = None
                for node in frontier:
                    candidates = csr.past(node, query_time)
                    if len(candidates) > fanout:
                        if rng is None:
                            rng = np.random.default_rng([self.seed, split_code, query_id, hop, relation])
                        taken = candidates[rng.choice(len(candidates), fanout, replace=False)]
                    else:
                        taken = candidates
                    if len(taken):
                        selected[relation].append(taken)
                        neighbors.update(origins[taken].tolist())
            frontier = sorted(neighbors - visited)
            visited.update(frontier)
        nodes = np.asarray(sorted(visited), dtype=np.int64)
        edges = tuple(np.unique(np.concatenate(pieces)) if pieces else np.empty(0, dtype=np.int32)
                      for pieces in selected)
        return nodes, edges

    def batch(self, row_indices: Sequence[int] | np.ndarray, *, split: str, epoch: int = 0) -> GraphBatch:
        query_rows = np.asarray(row_indices, dtype=np.int64)
        data = self.data
        if query_rows.ndim != 1 or len(query_rows) == 0 or np.any((query_rows < 0) | (query_rows >= len(data.edge_id))):
            raise ValueError("expected a nonempty, one-dimensional sequence of valid source row positions")
        split_code = SPLITS.index(split)
        query_at = data.timestamp[query_rows]
        node_features = []
        edge_rows = ([], [])
        edge_indices = ([], [])
        edge_owners = ([], [])
        query_index = np.empty((2, len(query_rows)), dtype=np.int64)
        offset = 0
        for query_owner, row in enumerate(query_rows):
            nodes, sampled = self._sample(row, split_code)
            endpoints = np.searchsorted(nodes, [data.src[row], data.dst[row]])
            x = np.ones((len(nodes), 2), dtype=np.float32)
            x[:, 1] = 0
            x[endpoints, 1] = 1
            query_index[:, query_owner] = endpoints + offset
            node_features.append(x)
            for relation, indices in enumerate(sampled):
                if not len(indices):
                    continue
                src, dst = data.src[indices], data.dst[indices]
                if relation:
                    src, dst = dst, src
                edge_indices[relation].append(np.searchsorted(nodes, np.stack((src, dst))) + offset)
                edge_rows[relation].append(indices)
                edge_owners[relation].append(np.full(len(indices), query_owner, dtype=np.int64))
            offset += len(nodes)

        result = {}
        for relation, name in enumerate(("to", "rev_to")):
            if edge_rows[relation]:
                rows = np.concatenate(edge_rows[relation])
                index = np.concatenate(edge_indices[relation], axis=1)
                owners = np.concatenate(edge_owners[relation])
            else:
                rows = np.empty(0, dtype=np.int64)
                index = np.empty((2, 0), dtype=np.int64)
                owners = np.empty(0, dtype=np.int64)
            history_at = data.timestamp[rows]
            delta_t = query_at[owners] - history_at
            if np.any(delta_t <= 0):
                raise RuntimeError("strict temporal cutoff violated in sampled graph")
            result[name] = RelationEdges(torch.from_numpy(index), torch.from_numpy(self._feature_rows(rows, bool(relation))),
                                         torch.from_numpy(data.edge_id[rows]), torch.from_numpy(history_at),
                                         torch.from_numpy(owners), torch.from_numpy(delta_t))
        return GraphBatch(torch.from_numpy(np.concatenate(node_features)), result, torch.from_numpy(query_index),
                          torch.from_numpy(self._feature_rows(query_rows)), torch.from_numpy(data.edge_id[query_rows]),
                          torch.from_numpy(query_at))
