"""SparseNodeTransformer for the two-relation Multi-FraudGT transaction graph."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TargetBatch(Protocol):
    transaction_ids: Sequence[str]
    x: Tensor
    edge_index: tuple[Tensor, Tensor]
    edge_attr: tuple[Tensor, Tensor]
    target_index: Tensor


def destination_softmax(logits: Tensor, destinations: Tensor, node_count: int) -> Tensor:
    """Normalize [heads, edges] logits over incoming edges from both relations."""
    indices = destinations.expand(logits.size(0), -1)
    maxima = logits.new_full((logits.size(0), node_count), -torch.inf)
    maxima.scatter_reduce_(1, indices, logits.detach(), reduce="amax", include_self=True)
    exp_logits = (logits - maxima.gather(1, indices)).exp()
    denominator = torch.zeros_like(maxima).scatter_add_(1, indices, exp_logits)
    return exp_logits / denominator.gather(1, indices)


def feed_forward(hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden, 2 * hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(2 * hidden, hidden),
        nn.Dropout(dropout),
    )


class SparseNodeTransformer(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float, attention_dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.hidden = hidden
        self.node_norm = nn.LayerNorm(hidden)
        self.edge_norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(2))
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.edge_bias = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(2))
        self.edge_gate = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(2))
        self.key_weights = nn.Parameter(torch.empty(2, heads, self.head_dim, self.head_dim))
        nn.init.xavier_uniform_(self.key_weights)
        self.node_out = nn.Linear(hidden, hidden)
        self.edge_out = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(2))
        self.node_out_dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.ff_node_norm = nn.LayerNorm(hidden)
        self.ff_node = feed_forward(hidden, dropout)
        self.ff_edge = nn.ModuleList(feed_forward(hidden, dropout) for _ in range(2))

    def forward(
        self, nodes: Tensor, indices: tuple[Tensor, Tensor], edges: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        heads, dim = self.heads, self.head_dim
        normalized_nodes = self.node_norm(nodes)
        query = self.query(normalized_nodes).reshape(-1, heads, dim)
        key = self.key(normalized_nodes).reshape(-1, heads, dim).transpose(0, 1)
        value = self.value(normalized_nodes).reshape(-1, heads, dim)

        relations, logits, messages = [], [], []
        for relation, (edge_index, edge_features) in enumerate(zip(indices, edges, strict=True)):
            source, destination = edge_index
            normalized_edges = self.edge_norm[relation](edge_features)
            # Transform keys once per node and relation to avoid expanding weights per edge.
            transformed_key = torch.bmm(key, self.key_weights[relation].transpose(1, 2))
            transformed_key = transformed_key.transpose(0, 1)[source]
            bias = self.edge_bias[relation](normalized_edges).reshape(-1, heads, dim)
            gate = self.edge_gate[relation](normalized_edges).reshape(-1, heads, dim)
            relation_vector = query[destination].float() * transformed_key.float() + bias.float()
            logits.append((relation_vector.sum(dim=-1) / math.sqrt(dim)).clamp(-5, 5))
            messages.append(value[source].float() * gate.float().sigmoid())
            relations.append(relation_vector.reshape(-1, self.hidden))

        destinations = torch.cat((indices[0][1], indices[1][1]))
        logits_by_head = torch.cat(logits).transpose(0, 1).contiguous()
        attention = destination_softmax(logits_by_head, destinations, len(nodes))
        weights = self.attention_dropout(attention.unsqueeze(-1))
        weighted_value = weights * torch.cat(messages).transpose(0, 1)
        scatter_index = destinations.view(1, -1, 1).expand_as(weighted_value)
        aggregated = weighted_value.new_zeros((heads, len(nodes), dim))
        aggregated.scatter_add_(1, scatter_index, weighted_value)
        projected_nodes = self.node_out(aggregated.transpose(0, 1).reshape(-1, self.hidden))

        nodes = nodes + self.node_out_dropout(projected_nodes)
        nodes = self.ff_node_norm(nodes)
        nodes = nodes + self.ff_node(nodes)

        # The upstream edge FFN uses the residual sum directly, with no second norm.
        edge_updates = []
        for relation, edge_features in enumerate(edges):
            residual = edge_features + self.edge_out[relation](relations[relation])
            edge_updates.append(residual + self.ff_edge[relation](residual))
        return nodes, (edge_updates[0], edge_updates[1])


class TransactionEncoder(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float, attention_dropout: float):
        super().__init__()
        self.node_input = nn.Linear(2, hidden)
        self.edge_input = nn.ModuleList(nn.Linear(5, hidden) for _ in range(2))
        self.layers = nn.ModuleList(
            SparseNodeTransformer(hidden, heads, dropout, attention_dropout) for _ in range(2)
        )

    def forward(self, batch: TargetBatch) -> Tensor:
        nodes = self.node_input(batch.x)
        edges = self.edge_input[0](batch.edge_attr[0]), self.edge_input[1](batch.edge_attr[1])
        for layer in self.layers:
            nodes, edges = layer(nodes, batch.edge_index, edges)
        source, destination = batch.edge_index[0][:, batch.target_index]
        return torch.cat((nodes[source], nodes[destination], edges[0][batch.target_index]), dim=-1)


def transaction_head(width: int, outputs: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout), nn.ReLU(), nn.Linear(width, outputs))


def binary_loss(logits: Tensor, labels: Tensor) -> Tensor:
    labels = labels.to(dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logits.float(), labels, weight=1 + 5 * labels)


class MultiFraudGT(nn.Module):
    """One graph encoder, with independent detection and typology heads."""

    def __init__(self, hidden: int = 64, heads: int = 8, dropout: float = 0.2, attention_dropout: float = 0.3):
        super().__init__()
        if hidden < 1 or heads < 1 or hidden % heads:
            raise ValueError("Hidden dimension must be a positive multiple of heads")
        self.encoder = TransactionEncoder(hidden, heads, dropout, attention_dropout)
        self.binary_head = transaction_head(3 * hidden, 1, dropout)
        self.type_head = transaction_head(3 * hidden, 17, dropout)

    def encode_targets(self, batch: TargetBatch) -> tuple[Sequence[str], Tensor]:
        return batch.transaction_ids, self.encoder(batch)

    def detect(self, embeddings: Tensor) -> Tensor:
        return self.binary_head(embeddings).squeeze(-1)

    def classify_type(self, embeddings: Tensor) -> Tensor:
        return self.type_head(embeddings)

    def score_targets(
        self, embeddings: Tensor, threshold: float = 0.5, type_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return logit, score, alert, type ID and type confidence for each embedding."""
        logits = self.detect(embeddings).float()
        scores = logits.sigmoid()
        alerts = scores > threshold
        predicted_type = torch.full_like(alerts, -1, dtype=torch.long)
        confidence = scores.new_full(scores.shape, -1.0)
        alerted_embeddings = embeddings[alerts]
        if len(alerted_embeddings):
            type_logits = self.classify_type(alerted_embeddings).float()
            if type_mask is not None:
                mask = torch.as_tensor(type_mask, dtype=torch.bool, device=type_logits.device)
                if mask.shape != type_logits.shape[-1:] or not mask.any():
                    raise ValueError("Expected a 17-entry typology mask with at least one enabled type")
                type_logits = type_logits.masked_fill(~mask, -torch.inf)
            confidence[alerts], predicted_type[alerts] = type_logits.softmax(dim=-1).max(dim=-1)
        return logits, scores, alerts, predicted_type, confidence

    @torch.inference_mode()
    def predict(self, batch: TargetBatch, threshold: float = 0.5, type_mask: Tensor | None = None) -> list[dict]:
        from .data import TYPE_NAMES

        transaction_ids, embeddings = self.encode_targets(batch)
        scored = self.score_targets(embeddings, threshold, type_mask)
        logits, scores, alerts, predicted_types, confidences = [value.tolist() for value in scored]
        return [
            {
                "transaction_id": transaction_id,
                "fraud_logit": logit,
                "fraud_score": score,
                "binary_threshold": threshold,
                "is_alert": alert,
                "pred_type_id": type_id if alert else None,
                "pred_type_name": TYPE_NAMES[type_id] if alert else None,
                "type_confidence": confidence if alert else None,
            }
            for transaction_id, logit, score, alert, type_id, confidence in zip(
                transaction_ids, logits, scores, alerts, predicted_types, confidences, strict=True
            )
        ]
