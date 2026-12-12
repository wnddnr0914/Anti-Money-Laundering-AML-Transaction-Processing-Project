"""Frozen B5 with an independent SAML-D typology head."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

TYPE_NAMES = (
    "Behavioural_Change_1", "Behavioural_Change_2", "Bipartite",
    "Cash_Withdrawal", "Cycle", "Deposit-Send", "Fan_In", "Fan_Out",
    "Gather-Scatter", "Layered_Fan_In", "Layered_Fan_Out", "Over-Invoicing",
    "Scatter-Gather", "Single_large", "Smurfing", "Stacked Bipartite", "Structuring",
)
N = len(TYPE_NAMES)


def read_types(path, edge_ids, binary):
    """Part 1 edge IDs start at 1 before chronological sorting."""
    mapping = {name: i for i, name in enumerate(TYPE_NAMES)}
    raw = np.full(len(edge_ids), -1, dtype=np.int64)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = [name.strip() for name in next(rows)]
        if header.count("Laundering_type") != 1:
            raise ValueError("Expected one Laundering_type column")
        col = header.index("Laundering_type")
        for i in range(len(raw)):
            row = next(rows, None)
            if row is None or len(row) != len(header):
                raise ValueError(f"Invalid CSV record {i+1}")
            raw[i] = mapping.get(row[col].strip(), -1)
    types = raw[edge_ids - 1]
    bad = np.flatnonzero((types >= 0) != (binary == 1))
    if bad.size:
        raise ValueError(f"Unknown or inconsistent typology at edge_id {edge_ids[bad[0]]}")
    return types


def class_weights(train_types):
    counts = np.bincount(train_types, minlength=N)
    seen = counts > 0
    if not seen.any():
        raise ValueError("No training positives")
    weights = np.zeros(N, dtype=np.float32)
    weights[seen] = 1 / np.sqrt(counts[seen])
    weights[seen] /= weights[seen].mean()
    return torch.from_numpy(weights)


class B5TwoHead(nn.Module):
    def __init__(self, b5, weights):
        super().__init__()
        self.b5 = b5.requires_grad_(False).eval()
        self.type_head = nn.Sequential(
            nn.Linear(192, 192), nn.Dropout(0.2), nn.ReLU(), nn.Linear(192, N)
        )
        self.register_buffer("weights", weights)

    def train(self, mode=True):
        super().train(mode)
        self.b5.eval()
        return self

    @staticmethod
    def join(node, query, index):
        src, dst = index
        return torch.cat((node[src], node[dst], query), dim=-1)

    @torch.no_grad()
    def embeddings(self, batch):
        node, _, query = self.b5.encode(batch)
        return self.join(node, query, batch.query_index)

    def classify(self, embeddings):
        return self.type_head(embeddings).masked_fill(self.weights == 0, -torch.inf)

    @torch.no_grad()
    def predict(self, batch):
        """Live inference on a Part 1 GraphBatch. No labels required."""
        self.eval()
        node, _, query = self.b5.encode(batch)
        scores = self.b5.post_gt(node, query, batch.query_index).sigmoid()
        alerts = scores > 0.5
        types = torch.full_like(scores, -1, dtype=torch.long)
        confidence = torch.full_like(scores, -1.)
        if alerts.any():
            x = self.join(node, query, batch.query_index)[alerts]
            confidence[alerts], types[alerts] = self.classify(x).softmax(-1).max(-1)
        return scores, types, confidence


def metrics(truth, pred):
    """-1 indicates normal or no alert. Count missed and false alerts in F1."""
    both = (truth >= 0) & (pred >= 0)
    matrix = np.bincount(truth[both]*N + pred[both], minlength=N*N).reshape(N, N)
    support = np.bincount(truth[truth >= 0], minlength=N)
    called = np.bincount(pred[pred >= 0], minlength=N)
    f1 = 2 * matrix.diagonal() / np.maximum(1, support + called)
    return {
        "macro_f1_fixed": float(f1.mean()),
        "accuracy": float(matrix.trace()/support.sum()) if support.sum() else None,
        "support": int(support.sum()),
        "typed_false_positive": int(((truth < 0) & (pred >= 0)).sum()),
        "classes": [{"name": name, "support": int(support[i]), "predicted": int(called[i]),
                     "f1": float(f1[i])} for i, name in enumerate(TYPE_NAMES)],
        "confusion_matrix": matrix.tolist(),
    }
