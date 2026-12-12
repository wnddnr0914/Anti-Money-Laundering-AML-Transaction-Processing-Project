"""Multi-FraudGT for causal query-only transaction readout.

The active operations follow the Small-HI SparseNodeTransformer branch in
FraudGT commit f88db9dc003a6f521a90631c4741541686043119. Relation and module
names follow that implementation so historical tensors can be compared directly.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .sampler import GraphBatch

NODE = "node"
RELATIONS = ("to", "rev_to")
RELATION_KEYS = tuple(f"{NODE}__{name}__{NODE}" for name in RELATIONS)
BASE_EDGE_DIM = 5
RAW_EDGE_WIDTH = {"B5": 5, "M": 28, "V": 61, "T": 5, "MVT": 84}


class TimeEncode(nn.Module):
    """Trainable TGAT cosine basis on query-relative seconds."""

    def __init__(self, dimension: int = 16):
        super().__init__()
        if dimension < 1:
            raise ValueError("The time encoding dimension must be positive.")
        powers = torch.linspace(0, -9, dimension, dtype=torch.float64)
        self.frequency = nn.Parameter(torch.pow(10.0, powers).float())
        self.phase = nn.Parameter(torch.zeros(dimension))

    def forward(self, delta_seconds: Tensor) -> Tensor:
        delta = delta_seconds.to(dtype=self.frequency.dtype)
        return torch.cos(delta.unsqueeze(-1) * self.frequency + self.phase)


class _RawProjection(nn.Module):
    def __init__(self, inputs: dict[str, int], hidden: int):
        super().__init__()
        self.linear = nn.ModuleDict({name: nn.Linear(width, hidden) for name, width in inputs.items()})


class _FeatureEncoder(nn.Module):
    def __init__(self, hidden: int, time_dim: int):
        super().__init__()
        self.node_encoder = _RawProjection({NODE: 2}, hidden)
        self.edge_encoder = _RawProjection(dict.fromkeys(RELATION_KEYS, BASE_EDGE_DIM), hidden)
        self.time_encode = TimeEncode(time_dim) if time_dim else None

    def expand_edges(self, edge_dim: int) -> None:
        """Keep all common initialization identical when adding feature columns."""
        if edge_dim == BASE_EDGE_DIM:
            return
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for name, original in self.edge_encoder.linear.items():
                expanded = nn.Linear(edge_dim, original.out_features)
                expanded.weight[:, :BASE_EDGE_DIM].copy_(original.weight)
                expanded.bias.copy_(original.bias)
                self.edge_encoder.linear[name] = expanded

    def _append_time(self, attributes: Tensor, delta_seconds: Tensor) -> Tensor:
        if self.time_encode is None:
            return attributes
        return torch.cat((attributes, self.time_encode(delta_seconds)), dim=-1)

    def forward(self, batch: GraphBatch) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        edge_projections = self.edge_encoder.linear
        query = self._append_time(batch.query_attr, torch.zeros_like(batch.query_timestamp))
        history = {
            name: self._append_time(edges.edge_attr, edges.delta_t)
            for name, edges in batch.relations.items()
        }
        return (
            self.node_encoder.linear[NODE](batch.node_x),
            {name: edge_projections[key](history[name])
             for name, key in zip(RELATIONS, RELATION_KEYS, strict=True)},
            edge_projections[RELATION_KEYS[0]](query),
        )


def _sparse_attention(logits: Tensor, destinations: Tensor, nodes: int) -> Tensor:
    """Normalize across all incoming edges, including both model relations."""
    expanded = destinations[:, None].expand_as(logits)
    maxima = logits.new_full((nodes, logits.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, expanded, logits.detach(), reduce="amax", include_self=True)
    numerators = (logits - maxima.index_select(0, destinations)).exp()
    denominator = logits.new_zeros((nodes, logits.shape[1]))
    denominator.scatter_add_(0, expanded, numerators)
    return numerators / denominator.index_select(0, destinations)


class SparseNodeTransformer(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float = 0.2, attention_dropout: float = 0.3):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.activation = nn.GELU()

        # The fixed residual and edge mask leave these upstream tensors dormant.
        # Keep their state-dict entries and parameter count for source comparison.
        self.bias = nn.Parameter(torch.zeros(2))
        self.attn_bi = nn.Parameter(torch.zeros(heads, 2))
        self.skip_local = nn.ParameterDict({NODE: nn.Parameter(torch.zeros(1))})
        self.skip_global = nn.ParameterDict({NODE: nn.Parameter(torch.zeros(1))})
        self.k_lin = nn.ModuleDict({NODE: nn.Linear(hidden, hidden)})
        self.q_lin = nn.ModuleDict({NODE: nn.Linear(hidden, hidden)})
        self.v_lin = nn.ModuleDict({NODE: nn.Linear(hidden, hidden)})
        self.e_lin = nn.ModuleDict()
        self.g_lin = nn.ModuleDict()
        self.oe_lin = nn.ModuleDict()
        self.o_lin = nn.ModuleDict({NODE: nn.Linear(hidden, hidden)})
        for key in RELATION_KEYS:
            self.e_lin[key] = nn.Linear(hidden, hidden)
            self.g_lin[key] = nn.Linear(hidden, hidden)
            self.oe_lin[key] = nn.Linear(hidden, hidden)
        weight_shape = (len(RELATION_KEYS), heads, self.head_dim, self.head_dim)
        self.edge_weights = nn.Parameter(torch.empty(weight_shape))
        self.msg_weights = nn.Parameter(torch.empty(weight_shape))
        nn.init.xavier_uniform_(self.edge_weights)
        nn.init.xavier_uniform_(self.msg_weights)
        self.norm1_local = nn.ModuleDict({NODE: nn.LayerNorm(hidden)})
        self.norm1_global = nn.ModuleDict({NODE: nn.LayerNorm(hidden)})
        self.norm2_ffn = nn.ModuleDict({NODE: nn.LayerNorm(hidden)})
        self.project = nn.ModuleDict({NODE: nn.Linear(2 * hidden, hidden)})
        self.norm1_edge_local = nn.ModuleDict({key: nn.LayerNorm(hidden) for key in RELATION_KEYS})
        self.norm1_edge_global = nn.ModuleDict({key: nn.LayerNorm(hidden) for key in RELATION_KEYS})
        self.ff_linear1_type = nn.ModuleDict({NODE: nn.Linear(hidden, 2 * hidden)})
        self.ff_linear2_type = nn.ModuleDict({NODE: nn.Linear(2 * hidden, hidden)})
        self.ff_linear1_edge_type = nn.ModuleDict()
        self.ff_linear2_edge_type = nn.ModuleDict()
        for key in RELATION_KEYS:
            self.ff_linear1_edge_type[key] = nn.Linear(hidden, 2 * hidden)
            self.ff_linear2_edge_type[key] = nn.Linear(2 * hidden, hidden)
        self.dropout_global = nn.Dropout(dropout)
        self.dropout_attn = nn.Dropout(attention_dropout)
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def _heads(self, x: Tensor) -> Tensor:
        return x.reshape(-1, self.heads, self.head_dim)

    def _edge_scores(
        self, normalized_edge: Tensor, edge_index: Tensor, q: Tensor, keys: Tensor, relation: str
    ) -> Tensor:
        source, destination = edge_index
        return q.index_select(0, destination) * keys.index_select(0, source) + self._heads(
            self.e_lin[relation](normalized_edge)
        )

    def _update_edges(self, edge: Tensor, scores: Tensor, relation: str) -> Tensor:
        residual = self.oe_lin[relation](scores.flatten(1)) + edge
        hidden = self.ff_dropout1(self.activation(self.ff_linear1_edge_type[relation](residual)))
        return residual + self.ff_dropout2(self.ff_linear2_edge_type[relation](hidden))

    def forward(
        self, node: Tensor, history: dict[str, Tensor], query: Tensor, batch: GraphBatch
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        normalized_node = self.norm1_global[NODE](node)
        q = self._heads(self.q_lin[NODE](normalized_node))
        k = self._heads(self.k_lin[NODE](normalized_node))
        v = self._heads(self.v_lin[NODE](normalized_node))
        weighted_keys = [torch.einsum("hij,nhj->nhi", weight, k) for weight in self.edge_weights]
        edge_scores = {}
        messages = []
        incoming = []
        for name, key, keys in zip(RELATIONS, RELATION_KEYS, weighted_keys, strict=True):
            edge_index = batch.relations[name].edge_index
            source, destination = edge_index
            normalized_edge = self.norm1_edge_global[key](history[name])
            edge_scores[name] = self._edge_scores(normalized_edge, edge_index, q, keys, key)
            gate = self._heads(self.g_lin[key](normalized_edge)).sigmoid()
            messages.append(v.index_select(0, source) * gate)
            incoming.append(destination)

        logits = torch.cat([scores.sum(dim=-1) for scores in edge_scores.values()])
        logits = (logits / math.sqrt(self.head_dim)).clamp(-5, 5)
        destinations = torch.cat(incoming)
        weights = self.dropout_attn(_sparse_attention(logits, destinations, node.shape[0]))
        pooled = node.new_zeros(v.shape)
        pooled.index_add_(0, destinations, weights.unsqueeze(-1) * torch.cat(messages))
        residual = node + self.dropout_global(self.o_lin[NODE](pooled.flatten(1)))
        normalized_residual = self.norm2_ffn[NODE](residual)
        hidden = self.ff_dropout1(self.activation(self.ff_linear1_type[NODE](normalized_residual)))
        node = normalized_residual + self.ff_dropout2(self.ff_linear2_type[NODE](hidden))

        history = {
            name: self._update_edges(history[name], edge_scores[name], key)
            for name, key in zip(RELATIONS, RELATION_KEYS, strict=True)
        }
        query_relation = RELATION_KEYS[0]
        query_scores = self._edge_scores(
            self.norm1_edge_global[query_relation](query),
            batch.query_index, q, weighted_keys[0], query_relation,
        )
        query = self._update_edges(query, query_scores, query_relation)
        return node, history, query


class _MLP(nn.Module):
    def __init__(self, input_dim: int, layers: int):
        super().__init__()
        # GraphGym uses the default GNN activation in the head, independently of GT.
        hidden = OrderedDict()
        for layer in range(layers - 1):
            hidden[f"Layer_{layer}"] = nn.Sequential(OrderedDict(
                layer=nn.Sequential(OrderedDict(model=nn.Linear(input_dim, input_dim))),
                post_layer=nn.Sequential(nn.Dropout(0.2), nn.ReLU()),
            ))
        final = nn.Sequential(OrderedDict(model=nn.Linear(input_dim, 1)))
        self.model = nn.Sequential(nn.Sequential(hidden), final) if hidden else nn.Sequential(final)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class _HeteroEdgeHead(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        self.layer_post_mp = _MLP(3 * hidden, layers)

    def forward(self, node: Tensor, query: Tensor, index: Tensor) -> Tensor:
        source, destination = index
        attributes = torch.cat((node[source], node[destination], query), dim=-1)
        return self.layer_post_mp(attributes).squeeze(-1)


class MultiFraudGT(nn.Module):
    """Sparse GT blocks, independent relation encoders, one logit per query."""

    def __init__(
        self,
        edge_dim: int,
        *,
        time_dim: int = 0,
        hidden_dim: int = 64,
        heads: int = 8,
        layers: int = 2,
        post_layers: int = 2,
        dropout: float = 0.2,
        attention_dropout: float = 0.3,
    ):
        super().__init__()
        if time_dim < 0 or edge_dim - time_dim < BASE_EDGE_DIM:
            raise ValueError(f"The edge tensor must contain the {BASE_EDGE_DIM} base and port columns.")
        if heads < 1 or hidden_dim < 1 or hidden_dim % heads:
            raise ValueError("The positive hidden dimension must be divisible by the head count.")
        if layers < 1 or post_layers < 1:
            raise ValueError("GT and classification each require at least one layer.")
        self.edge_width = edge_dim
        self.input_drop = nn.Dropout(0.0)
        self.encoder = _FeatureEncoder(hidden_dim, time_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(SparseNodeTransformer(hidden_dim, heads, dropout, attention_dropout))
            # GTModel registers an additional output norm per block. The forward
            # path applies the pre-norms of the block itself.
            self.norms.append(nn.ModuleDict({NODE: nn.LayerNorm(hidden_dim)}))
        self.post_gt = _HeteroEdgeHead(hidden_dim, post_layers)
        self.encoder.expand_edges(edge_dim)

    def encode(self, batch: GraphBatch) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        node, history, query = self.encoder(batch)
        node = self.input_drop(node)
        for layer in self.convs:
            node, history, query = layer(node, history, query, batch)
        return node, history, query

    def forward(self, batch: GraphBatch) -> Tensor:
        node, _, query = self.encode(batch)
        return self.post_gt(node, query, batch.query_index)

    def optimizer_groups(self, weight_decay: float) -> list[dict]:
        """Preserve the pinned optimizer's effective one-pass parameter groups."""
        exclusions = ("bias", "LayerNorm.bias", "LayerNorm.weight")
        decay = [parameter for name, parameter in self.named_parameters()
                 if parameter.requires_grad and not any(suffix in name for suffix in exclusions)]
        # GraphGym passes a filter to AdamW. The first group consumes it entirely.
        # Preserve the second, empty group in the scheduler and checkpoint state.
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": [], "weight_decay": 0.0},
        ]


class FraudGT(MultiFraudGT):
    def __init__(self, variant: str, *, time_dim: int = 16, **model_options):
        if variant not in RAW_EDGE_WIDTH:
            raise ValueError(f"Unknown FraudGT variant: {variant}")
        active_time_dim = time_dim if variant in ("T", "MVT") else 0
        super().__init__(RAW_EDGE_WIDTH[variant] + active_time_dim, time_dim=active_time_dim, **model_options)
