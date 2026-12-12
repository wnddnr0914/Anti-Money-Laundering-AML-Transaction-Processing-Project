"""Assemble disjoint sampled histories for a physical batch of transactions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Self

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from .data import Transactions
    from .features import FeatureStore
    from .sampler import CausalIndex

RELATIONS = ("to", "rev_to")


@dataclass(frozen=True, slots=True)
class HistoryEdges:
    edge_index: Tensor
    edge_attr: Tensor
    e_id: Tensor
    timestamp: Tensor
    query_owner: Tensor

    def map_tensors(self, transform: Callable[[Tensor], Tensor]) -> Self:
        return type(self)(*(transform(getattr(self, field.name)) for field in fields(self)))


@dataclass(frozen=True, slots=True)
class GraphBatch:
    node_x: Tensor
    history: dict[str, HistoryEdges]
    query_index: Tensor
    query_attr: Tensor
    query_id: Tensor
    query_timestamp: Tensor

    def _map_tensors(self, transform: Callable[[Tensor], Tensor]) -> Self:
        return type(self)(
            node_x=transform(self.node_x),
            history={name: edges.map_tensors(transform) for name, edges in self.history.items()},
            query_index=transform(self.query_index),
            query_attr=transform(self.query_attr),
            query_id=transform(self.query_id),
            query_timestamp=transform(self.query_timestamp),
        )

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> Self:
        return self._map_tensors(lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> Self:
        return self._map_tensors(Tensor.pin_memory)


def collate_queries(
    transactions: Transactions,
    sampler: CausalIndex,
    features: FeatureStore,
    rows: Sequence[int] | np.ndarray,
    *,
    split: str,
    seed: int = 42,
    fanouts: Sequence[int] = (50, 50),
) -> GraphBatch:
    """Collate sorted-row positions and retain original edge IDs in request order."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or rows.size == 0:
        raise ValueError("A physical batch requires a nonempty vector of query rows.")
    if np.min(rows) < 0 or np.max(rows) >= len(transactions.edge_id):
        raise IndexError("A query row is outside the transaction table.")

    endpoints = {
        "to": (transactions.src, transactions.dst),
        "rev_to": (transactions.dst, transactions.src),
    }
    local_indices: dict[str, list[np.ndarray]] = {name: [] for name in RELATIONS}
    history_rows: dict[str, list[np.ndarray]] = {name: [] for name in RELATIONS}
    owners: dict[str, list[np.ndarray]] = {name: [] for name in RELATIONS}
    node_features = []
    query_indices = np.empty((2, rows.size), dtype=np.int64)
    offset = 0

    for owner, row in enumerate(rows):
        sampled = sampler.sample(int(row), split=split, seed=seed, fanouts=fanouts)
        query_endpoints = np.asarray([transactions.src[row], transactions.dst[row]], dtype=np.int64)
        graph_nodes = [query_endpoints]
        for name, (sources, destinations) in endpoints.items():
            positions = sampled[name]
            if np.any(transactions.timestamp[positions] >= transactions.timestamp[row]):
                raise ValueError(f"Noncausal {name} edge for query {transactions.edge_id[row]}.")
            graph_nodes.extend((sources[positions], destinations[positions]))
        unique_nodes = np.unique(np.concatenate(graph_nodes))
        ego = np.searchsorted(unique_nodes, query_endpoints)
        query_indices[:, owner] = offset + ego
        node_x = np.ones((unique_nodes.size, 2), dtype=np.float32)
        node_x[:, 1] = 0
        node_x[ego, 1] = 1
        node_features.append(node_x)

        for name, (sources, destinations) in endpoints.items():
            positions = sampled[name]
            local = np.searchsorted(unique_nodes, (sources[positions], destinations[positions]))
            local_indices[name].append(offset + local)
            history_rows[name].append(positions)
            owners[name].append(np.full(positions.size, owner, dtype=np.int64))
        offset += unique_nodes.size

    history = {}
    for name in RELATIONS:
        positions = np.concatenate(history_rows[name])
        history[name] = HistoryEdges(
            edge_index=torch.from_numpy(np.concatenate(local_indices[name], axis=1)),
            edge_attr=torch.from_numpy(features.attrs(positions, reverse=(name == "rev_to"))),
            e_id=torch.from_numpy(transactions.edge_id[positions]),
            timestamp=torch.from_numpy(transactions.timestamp[positions]),
            query_owner=torch.from_numpy(np.concatenate(owners[name])),
        )

    return GraphBatch(
        node_x=torch.from_numpy(np.concatenate(node_features)),
        history=history,
        query_index=torch.from_numpy(query_indices),
        query_attr=torch.from_numpy(features.attrs(rows)),
        query_id=torch.from_numpy(transactions.edge_id[rows]),
        query_timestamp=torch.from_numpy(transactions.timestamp[rows]),
    )
