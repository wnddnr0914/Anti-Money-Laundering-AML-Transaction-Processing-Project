"""Multi-FraudGT for causal query-only transaction readout.

The active operations follow the Small-HI SparseNodeTransformer branch in
FraudGT commit f88db9dc003a6f521a90631c4741541686043119. Relation and module
names follow that implementation so historical tensors can be compared directly.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import Tensor, nn

from .batch import RELATIONS, GraphBatch

NODE = "node"
RELATION_KEYS = tuple(f"{NODE}__{name}__{NODE}" for name in RELATIONS)
BASE_EDGE_DIM = 5


class _RawProjection(nn.Module):
    def __init__(self, inputs: dict[str, int], hidden: int):
        super().__init__()
        self.linear = nn.ModuleDict({name: nn.Linear(width, hidden) for name, width in inputs.items()})


class _FeatureEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.node_encoder = _RawProjection({NODE: 2}, hidden)
        self.edge_encoder = _RawProjection(dict.fromkeys(RELATION_KEYS, BASE_EDGE_DIM), hidden)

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

    def forward(self, batch: GraphBatch) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        edge_projections = self.edge_encoder.linear
        return (
            self.node_encoder.linear[NODE](batch.node_x),
            {name: edge_projections[key](batch.history[name].edge_attr)
             for name, key in zip(RELATIONS, RELATION_KEYS, strict=True)},
            edge_projections[RELATION_KEYS[0]](batch.query_attr),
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
            edge_index = batch.history[name].edge_index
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
    def __init__(self, input_dim: int):
        super().__init__()
        # GraphGym uses the default GNN activation in the head, independently of GT.
        first = nn.Sequential(OrderedDict(
            layer=nn.Sequential(OrderedDict(model=nn.Linear(input_dim, input_dim))),
            post_layer=nn.Sequential(nn.Dropout(0.2), nn.ReLU()),
        ))
        self.model = nn.Sequential(
            nn.Sequential(OrderedDict(Layer_0=first)),
            nn.Sequential(OrderedDict(model=nn.Linear(input_dim, 1))),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class _HeteroEdgeHead(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.layer_post_mp = _MLP(3 * hidden)

    def forward(self, node: Tensor, query: Tensor, index: Tensor) -> Tensor:
        source, destination = index
        attributes = torch.cat((node[source], node[destination], query), dim=-1)
        return self.layer_post_mp(attributes).squeeze(-1)


class MultiFraudGT(nn.Module):
    """Two sparse GT blocks, independent relation encoders, one logit per query."""

    def __init__(self, edge_dim: int):
        super().__init__()
        if edge_dim < BASE_EDGE_DIM:
            raise ValueError(f"The edge tensor must contain the {BASE_EDGE_DIM} base and port columns.")
        hidden = 64
        self.edge_dim = edge_dim
        self.input_drop = nn.Dropout(0.0)
        self.encoder = _FeatureEncoder(hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(2):
            self.convs.append(SparseNodeTransformer(hidden=hidden, heads=8))
            # GTModel registers an additional output norm per block. The forward
            # path applies the pre-norms of the block itself.
            self.norms.append(nn.ModuleDict({NODE: nn.LayerNorm(hidden)}))
        self.post_gt = _HeteroEdgeHead(hidden)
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
