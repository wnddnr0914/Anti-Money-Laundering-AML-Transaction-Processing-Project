import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from .storage import atomic_path


def score_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels, dtype=np.uint8)
    probabilities = np.asarray(probabilities)
    if labels.shape != probabilities.shape or not np.all(np.isfinite(probabilities)):
        raise ValueError("Invalid label/score alignment or nonfinite model scores")
    positive = labels == 1
    prediction = probabilities > threshold
    tp = int(np.count_nonzero(positive & prediction))
    fp = int(np.count_nonzero(~positive & prediction))
    fn = int(np.count_nonzero(positive & ~prediction))
    tn = int(np.count_nonzero(~positive & ~prediction))
    return {
        "test_n": len(labels), "test_positive_n": tp + fn,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else None,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "AP": float(average_precision_score(labels, probabilities)) if tp + fn else None,
        "threshold": threshold,
        "missing_metric_reason": None if tp + fn else "no_positive_labels",
    }


def write_predictions(path, transactions, rows, labels, scores, *, variant, seed,
                      checkpoint_id, threshold):
    if len(rows) != len(scores) or np.any(np.diff(rows) <= 0):
        raise ValueError("Test prediction rows must match the unique, ordered test index")
    n = len(rows)
    table = pa.table({
        "edge_id": transactions.edge_id[rows], "timestamp": transactions.timestamp[rows],
        "split": pa.array(["test"] * n).dictionary_encode(), "y_true": labels[rows],
        "p_illicit": np.asarray(scores, dtype=np.float32), "y_pred": (scores > threshold).astype(np.uint8),
        "variant": pa.array([variant] * n).dictionary_encode(),
        "seed": pa.array(np.full(n, seed, dtype=np.int64)),
        "checkpoint_id": pa.array([checkpoint_id] * n).dictionary_encode(),
    })
    with atomic_path(path) as temporary:
        pq.write_table(table, temporary)


def write_rows(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_path(Path(path)) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
