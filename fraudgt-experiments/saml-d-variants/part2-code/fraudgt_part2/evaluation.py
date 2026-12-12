from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from .config import VARIANTS
from .storage import file_fingerprint, write_json


def metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.ndim != 1 or labels.shape != scores.shape or not np.isin(labels, (0, 1)).all():
        raise ValueError("Predictions must match the one-dimensional binary label array")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Predictions must contain finite probabilities in [0, 1]")
    actual = labels == 1
    predicted = scores > threshold
    tp = int(np.count_nonzero(actual & predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    tn = len(labels) - tp - fp - fn
    positive = tp + fn
    return {
        "n": len(labels), "positive_n": positive, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / positive if positive else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if positive else None,
        "ap": float(average_precision_score(labels, scores)) if positive else None,
        "threshold": threshold, "missing_reason": None if positive else "no_positive_labels",
    }


def _atomic_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    os.close(fd)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_parquet(path, table):
    _atomic_file(path, lambda temp: pq.write_table(table, temp, compression="zstd"))


def write_csv(path, fields, rows):
    def write(temp):
        with open(temp, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    _atomic_file(path, write)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_population(data, rows):
    return pa.table({"edge_id": pa.array(data.edge_id[rows], type=pa.int64()),
                     "timestamp": pa.array(data.timestamp[rows], type=pa.int64()),
                     "y_true": pa.array(data.labels[rows], type=pa.int8())})


def write_evaluation(directory, data, rows, scores, variant, seed, checkpoint_id, threshold, timing):
    if not np.array_equal(rows, data.indices("test")):
        raise ValueError("Final evaluation must contain the complete ordered test split")
    population = test_population(data, rows)
    if len(np.unique(data.edge_id[rows])) != len(rows):
        raise ValueError("Final evaluation contains duplicate edge IDs")
    result = metrics(data.labels[rows], scores, threshold)
    predictions = population
    for name, values in {
        "split": pa.repeat("test", len(rows)), "p_illicit": pa.array(scores, type=pa.float32()),
        "y_pred": pa.array(scores > threshold, type=pa.int8()), "variant": pa.repeat(variant, len(rows)),
        "seed": pa.repeat(seed, len(rows)), "checkpoint_id": pa.repeat(checkpoint_id, len(rows)),
    }.items():
        predictions = predictions.append_column(name, values)
    predictions = predictions.select(("edge_id", "timestamp", "split", "y_true", "p_illicit", "y_pred",
                                      "variant", "seed", "checkpoint_id"))
    prediction_path = directory / "test_predictions.parquet"
    metrics_path = directory / "test_metrics.json"
    write_parquet(prediction_path, predictions)
    write_json(metrics_path, {**result, "variant": variant, "seed": seed,
                              "checkpoint_id": checkpoint_id, "inference": timing})
    write_json(directory / "confusion_matrix.json", {"label_order": [0, 1],
               "matrix": [[result["TN"], result["FP"]], [result["FN"], result["TP"]]]})
    return result, {
        "predictions": {"path": "evaluation/test_predictions.parquet", **file_fingerprint(prediction_path)},
        "metrics": {"path": "evaluation/test_metrics.json", **file_fingerprint(metrics_path)},
        "confusion_matrix": {"path": "evaluation/confusion_matrix.json",
                             **file_fingerprint(directory / "confusion_matrix.json")},
    }


def val_rows(data, config, shared_dir, validation_ids=None):
    candidates = data.indices("val")
    cap = config.val_batches * config.batch_size
    if config.smoke:
        order = np.random.default_rng(config.seed).permutation(candidates)[:cap]
    else:
        source = validation_ids or shared_dir / "val_ids.parquet"
        if validation_ids is None and not source.is_file():
            source = shared_dir / "validation_ids.parquet"
        if not source.is_file():
            raise FileNotFoundError(f"Part 1 validation IDs are required at {source}")
        ids = pq.read_table(source, columns=["edge_id"])["edge_id"].to_numpy()
        if not np.issubdtype(ids.dtype, np.integer) or len(ids) != min(cap, len(candidates)):
            raise ValueError("Shared validation IDs must match the configured validation population size")
        sorted_rows = candidates[np.argsort(data.edge_id[candidates])]
        sorted_ids = data.edge_id[sorted_rows]
        positions = np.searchsorted(sorted_ids, ids)
        if (len(np.unique(ids)) != len(ids) or np.any(positions >= len(sorted_ids)) or
                not np.array_equal(sorted_ids[positions], ids)):
            raise ValueError("Shared validation IDs contain duplicates or do not belong to the validation split")
        order = sorted_rows[positions]
    return order


def _column(table, name):
    if table[name].null_count:
        raise ValueError(f"Missing values in predictions column {name}")
    return table[name].to_numpy()


def _prediction_metrics(table, expected, *, variant, seed):
    required = {"edge_id", "timestamp", "split", "y_true", "p_illicit", "y_pred", "variant", "seed", "checkpoint_id"}
    if required.difference(table.column_names):
        raise ValueError(f"{variant} predictions are missing columns {sorted(required.difference(table.column_names))}")
    if not len(table) or table.num_rows != len(expected):
        raise ValueError(f"{variant} predictions do not cover the complete test split")
    actual_order = np.argsort(_column(table, "edge_id"))
    expected_order = np.argsort(_column(expected, "edge_id"))
    if len(np.unique(_column(table, "edge_id"))) != len(table):
        raise ValueError(f"{variant} predictions contain duplicate edge IDs")
    for name in ("edge_id", "timestamp", "y_true"):
        if not np.array_equal(_column(table, name)[actual_order], _column(expected, name)[expected_order]):
            raise ValueError(f"{variant} predictions differ from the shared test population in {name}")
    for name, value in (("split", "test"), ("variant", variant), ("seed", seed)):
        if not np.all(_column(table, name) == value):
            raise ValueError(f"{variant} predictions have unexpected {name}")
    if len(np.unique(_column(table, "checkpoint_id"))) != 1:
        raise ValueError(f"{variant} predictions must come from one checkpoint")
    scores, labels = _column(table, "p_illicit"), _column(table, "y_true")
    if not np.array_equal(_column(table, "y_pred"), scores > 0.5):
        raise ValueError(f"{variant} predictions do not use p > 0.5")
    return metrics(labels, scores)


def find_B5(directory, plan, population):
    manifest = read_json(directory / "run_manifest.json")
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"]:
        raise ValueError("The B5 manifest requires a run_id")
    if (manifest.get("status") != "complete" or manifest.get("variant") != "B5" or
            manifest.get("seed") != plan["seed"] or manifest.get("mode", "full") != "full"):
        raise ValueError("The baseline must be a completed full B5 run with the plan's seed")
    identity = manifest.get("identity", {})
    data_sha = manifest.get("data_sha256", identity.get("data_sha256"))
    if data_sha is None and identity.get("data_id"):
        # In the Part 1 run identity, source_sha256 identifies implementation source code.
        source_json = directory.parent.parent / "datasets" / identity["data_id"] / "source.json"
        data_sha = read_json(source_json)["sha256"]
    split_sha = manifest.get("split_fingerprint", identity.get("split_fingerprint", identity.get("split_sha256")))
    if data_sha != plan["data_sha256"] or split_sha != plan["split_fingerprint"]:
        raise ValueError("B5 data or split fingerprint differs from the plan")
    if identity.get("validation_ids_sha256") not in (None, plan.get("validation_ids_sha256")):
        raise ValueError("B5 validation ID order differs from the plan")
    stem = directory / "evaluation"
    if not stem.is_dir():
        stem = directory
    predictions_path = stem / "test_predictions.parquet"
    metrics_path = stem / "test_metrics.json"
    for key, path in (("predictions", predictions_path), ("metrics", metrics_path)):
        declared = manifest.get("artifacts", {}).get(key, manifest.get(key, {}))
        if declared.get("sha256") and file_fingerprint(path)["sha256"] != declared["sha256"]:
            raise ValueError(f"B5 {key} do not match the manifest checksum")
    result = _prediction_metrics(pq.read_table(predictions_path), population, variant="B5", seed=plan["seed"])
    declared_metrics = read_json(metrics_path)
    f1 = declared_metrics.get("f1", declared_metrics.get("F1"))
    if "f1" not in declared_metrics and "F1" not in declared_metrics:
        raise ValueError("B5 test_metrics.json must contain F1 in [0, 1] or null")
    if declared_metrics.get("threshold", 0.5) != 0.5 or not _same_score(f1, result["f1"]):
        raise ValueError("B5 metrics are inconsistent with its predictions at threshold 0.5")
    return {"run_id": manifest["run_id"], "f1": result["f1"], "ap": result["ap"]}


def _same_score(first, second):
    if first is None or second is None:
        return first is second
    return 0 <= first <= 1 and abs(first - second) <= 1e-7


def rebuild_summary(drive_root, plan_dir, b5_dir=None, population=None):
    plan = read_json(plan_dir / "plan.json")
    results = {}
    for entry in plan["runs"]:
        run_dir = drive_root / entry["path"]
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if manifest.get("status") != "complete":
            continue
        for key, value in {"mode": plan["mode"], "run_id": entry["run_id"], "variant": entry["variant"],
                           "seed": plan["seed"], "config_hash": entry["config_hash"],
                           "data_sha256": plan["data_sha256"], "split_fingerprint": plan["split_fingerprint"]}.items():
            if manifest.get(key) != value:
                raise ValueError(f"Completed run {entry['run_id']} does not match the plan's {key}")
        key = manifest["artifacts"]["predictions"]
        path = run_dir / key["path"]
        if file_fingerprint(path) != {name: key[name] for name in ("sha256", "size")}:
            raise ValueError(f"Prediction checksum or size mismatch at {path}")
        table = pq.read_table(path)
        if population is None:
            population = table.select(("edge_id", "timestamp", "y_true"))
        results[entry["variant"]] = _prediction_metrics(table, population, variant=entry["variant"], seed=plan["seed"])
    if plan["mode"] == "smoke":
        b5_dir = None
    baseline = find_B5(b5_dir, plan, population) if b5_dir and population is not None else None
    rows = []
    for entry in plan["runs"]:
        variant = entry["variant"]
        motif, volume, relative_time = VARIANTS[variant]
        result = results.get(variant)
        f1 = result["f1"] if result else None
        b5_f1 = baseline["f1"] if baseline else None
        rows.append({"variant": variant, "M": motif, "V": volume, "T": relative_time, "seed": plan["seed"],
                     "run_id": entry["run_id"], "status": "complete" if result else entry["status"],
                     "test_f1": f1, "AP": result["ap"] if result else None,
                     "b5_run_id": baseline["run_id"] if baseline else None, "b5_test_f1": b5_f1,
                     "delta_f1_pp": 100 * (f1 - b5_f1) if f1 is not None and b5_f1 is not None else None})
        if result:
            entry["status"] = "complete"
    write_csv(plan_dir / ("smoke_summary.csv" if plan["mode"] == "smoke" else "summary.csv"), tuple(rows[0]), rows)
    plan["status"] = "complete" if all(row["status"] == "complete" for row in rows) else "pending"
    write_json(plan_dir / "plan.json", plan)
    return {"B5": baseline, "runs": rows}
