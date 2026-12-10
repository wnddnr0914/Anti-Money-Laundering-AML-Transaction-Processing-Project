"""Sample each transaction's visible history with time-ordered CSC indexes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Iterable

import numpy as np
import torch

from .data import RELATIONS, SAMPLER_VERSION, Snapshot


RELATION_NAMES = tuple(relation[1] for relation in RELATIONS)
_EMPTY = np.empty(0, dtype=np.int64)


@dataclass
class GraphBatch:
    transaction_ids: tuple[str, ...]
    positions: np.ndarray
    node_ids: torch.Tensor
    edge_ids: tuple[torch.Tensor, torch.Tensor]
    x: torch.Tensor
    edge_index: tuple[torch.Tensor, torch.Tensor]
    edge_attr: tuple[torch.Tensor, torch.Tensor]
    target_index: torch.Tensor
    target_missing: int
    target_inserted: int
    snapshot_id: str
    context_cutoff: np.ndarray
    max_context_event_time: tuple[int | None, ...]
    target_context_ids: tuple[str, ...]
    node_ptr: torch.Tensor

    @property
    def missing_targets(self) -> int:
        return self.target_missing

    @property
    def inserted_targets(self) -> int:
        return self.target_inserted

    def _move_features(self, apply) -> GraphBatch:
        # Identity and metadata tensors are used by CPU-side audits and output writing.
        return replace(
            self, x=apply(self.x), edge_index=tuple(map(apply, self.edge_index)),
            edge_attr=tuple(map(apply, self.edge_attr)), target_index=apply(self.target_index),
        )

    def to(self, device, non_blocking: bool = False) -> GraphBatch:
        return self._move_features(lambda value: value.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> GraphBatch:
        return self._move_features(torch.Tensor.pin_memory)


def _select_slots(candidates, width: int, seed: tuple[int, ...]) -> np.ndarray:
    if width < 0 or len(candidates) <= width:
        if isinstance(candidates, range):
            return np.arange(candidates.start, candidates.stop, dtype=np.int64)
        return candidates
    rng = np.random.default_rng(seed)
    choices = np.sort(rng.choice(len(candidates), size=width, replace=False))
    return candidates.start + choices if isinstance(candidates, range) else candidates[choices]


class GraphSampler:
    """Sample uniform neighbors per relation and build one component per target."""

    def __init__(self, snapshot: Snapshot, fanouts=(50, 50), backend: str = "auto"):
        if len(fanouts) != 2 or any(not isinstance(width, int) or width < -1 for width in fanouts):
            raise ValueError("fanouts must contain two integers greater than or equal to -1")
        if backend not in {"auto", "numpy"}:
            raise ValueError("Strict-past sampling requires the numpy backend or auto")
        self.snapshot = snapshot
        self.fanouts = tuple(fanouts)
        self.backend = "numpy"
        self.fallback_reason = None
        self._adjacency = None

    def __getstate__(self):
        # A spawned worker reopens the same mapped files instead of copying their contents.
        return {**self.__dict__, "_adjacency": None}

    def close(self) -> None:
        self._adjacency = None

    def _indexes(self):
        if self._adjacency is None:
            self._adjacency = tuple(self.snapshot.adjacency(name) for name in RELATION_NAMES)
        return self._adjacency

    def _sample_history(self, context, seed_nodes: np.ndarray, target_key: int, seed: int, sampling_round: int):
        selected = [[], []]
        seen, frontier = seed_nodes, seed_nodes
        node_keys = self.snapshot.data.array("account_key")
        for hop, width in enumerate(self.fanouts):
            if not len(frontier) or width == 0:
                break
            sources = []
            for relation, (_, src, rows) in enumerate(self._indexes()):
                for node in frontier:
                    slots = _select_slots(
                        context.neighbor_slots(int(node), relation), width,
                        (seed, sampling_round, target_key, int(node_keys[node]), hop, relation),
                    )
                    if len(slots):
                        selected[relation].append(rows[slots])
                        sources.append(src[slots])
            if not sources:
                break
            frontier = np.setdiff1d(np.unique(np.concatenate(sources)), seen, assume_unique=True)
            seen = np.union1d(seen, frontier)
        return tuple(np.concatenate(parts) if parts else _EMPTY for parts in selected)

    def _sample_target(self, context, position: int, seed: int, sampling_round: int):
        data = self.snapshot.data
        src, dst = data.array("src"), data.array("dst")
        seed_nodes = np.unique((src[position], dst[position]))
        target_key = int(data.source_row[position])
        past = self._sample_history(context, seed_nodes, target_key, seed, sampling_round)
        edge_positions = tuple(np.append(rows, position) for rows in past)
        forward, reverse = edge_positions
        if any(np.any(rows >= context.history_end) for rows in past):
            raise RuntimeError("Sampled history includes a future or simultaneous transaction")
        if context.late_history and any(np.any(data.array("available_at")[rows] > context.cutoff) for rows in past):
            raise RuntimeError("Sampled history includes an unobserved transaction")
        maximum = max((int(data.event_time[rows.max()]) for rows in past if len(rows)), default=None)
        endpoints = ((src[forward], dst[forward]), (dst[reverse], src[reverse]))
        sorted_ids = np.unique(np.concatenate((seed_nodes, *endpoints[0], *endpoints[1])))
        order = np.argsort(data.array("account_key")[sorted_ids], kind="stable")
        node_ids = sorted_ids[order]
        local_ids = np.argsort(order)
        x = np.ones((len(node_ids), 2), dtype=np.float32)
        x[:, 1] = np.isin(node_ids, seed_nodes)
        edge_index = tuple(local_ids[np.searchsorted(sorted_ids, pair)] for pair in endpoints)
        edge_attr = tuple(context.edge_features(rows, rel) for rel, rows in enumerate(edge_positions))
        edge_ids = tuple(data.record_key[rows] for rows in edge_positions)
        digest = sha256(
            f"{SAMPLER_VERSION}:{seed}:{sampling_round}:{self.fanouts}:{target_key}:{context.cutoff}".encode()
        )
        digest.update(data.array("account_key")[node_ids].astype("<u8", copy=False).tobytes())
        digest.update(x.astype("<f4", copy=False).tobytes())
        history_rows = data.dataset_manifest["history_rows"]
        for ids, rows, index, attr in zip(edge_ids, edge_positions, edge_index, edge_attr, strict=True):
            digest.update(len(ids).to_bytes(8, "little"))
            # Sign distinguishes history CSV rows from prediction CSV rows without a whole-file hash.
            fixed_keys = np.where(ids <= history_rows, -data.source_row[rows], data.source_row[rows]) if history_rows else ids
            digest.update(fixed_keys.astype("<i8", copy=False).tobytes())
            digest.update(index.astype("<i8", copy=False).tobytes())
            digest.update(attr.astype("<f4", copy=False).tobytes())
        return node_ids, x, edge_index, edge_attr, edge_ids, maximum, digest.hexdigest()

    def sample(self, positions: Iterable[int], seed: int, *, sampling_round: int = 0) -> GraphBatch:
        positions = np.asarray(list(positions) if not isinstance(positions, np.ndarray) else positions, dtype=np.int64)
        if positions.ndim != 1 or not len(positions) or len(np.unique(positions)) != len(positions):
            raise ValueError("A logical batch needs a one-dimensional list of distinct target positions")
        if np.any(positions < 0) or np.any(positions >= self.snapshot.end):
            raise ValueError("Target position is outside the requested graph snapshot")
        if seed < 0 or sampling_round < 0:
            raise ValueError("The seed and sampling round must be nonnegative")
        data = self.snapshot.data
        cutoffs = data.event_time[positions]
        contexts = {}
        nodes, features, maximum_times, context_ids = [], [], [], []
        edges, attributes, ids = [[], []], [[], []], [[], []]
        node_ptr, target_indices = [0], []
        forward_count = 0
        for position, cutoff in zip(positions, cutoffs, strict=True):
            cutoff = int(cutoff)
            if cutoff not in contexts:
                contexts[cutoff] = self.snapshot.context(cutoff, self._indexes())
            result = self._sample_target(contexts[cutoff], int(position), int(seed), int(sampling_round))
            node_ids, x, edge_index, edge_attr, edge_ids, maximum, context_id = result
            for relation in range(len(RELATIONS)):
                edges[relation].append(edge_index[relation] + node_ptr[-1])
                attributes[relation].append(edge_attr[relation])
                ids[relation].append(edge_ids[relation])
            nodes.append(node_ids)
            features.append(x)
            node_ptr.append(node_ptr[-1] + len(node_ids))
            forward_count += len(edge_ids[0])
            target_indices.append(forward_count - 1)
            maximum_times.append(maximum)
            context_ids.append(context_id)
        return GraphBatch(
            transaction_ids=data.transaction_ids(positions), positions=positions,
            node_ids=torch.from_numpy(np.concatenate(nodes)),
            edge_ids=tuple(torch.from_numpy(np.concatenate(parts)) for parts in ids),
            x=torch.from_numpy(np.concatenate(features)),
            edge_index=tuple(torch.from_numpy(np.concatenate(parts, axis=1)) for parts in edges),
            edge_attr=tuple(torch.from_numpy(np.concatenate(parts)) for parts in attributes),
            target_index=torch.tensor(target_indices, dtype=torch.long),
            target_missing=0, target_inserted=len(positions), snapshot_id=self.snapshot.snapshot_id,
            context_cutoff=cutoffs, max_context_event_time=tuple(maximum_times),
            target_context_ids=tuple(context_ids), node_ptr=torch.tensor(node_ptr, dtype=torch.long),
        )
