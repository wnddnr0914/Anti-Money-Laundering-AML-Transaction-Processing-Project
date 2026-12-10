"""Scoring, metrics, and resumable Parquet output for strict-past graphs."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data import CONTEXT_POLICY
from .storage import file_record, read_json, verified_copy, verify_file, write_json


PREDICTION_SCHEMA = pa.schema([
    pa.field("transaction_id", pa.string(), nullable=False),
    pa.field("source_row", pa.int64(), nullable=False),
    pa.field("event_time", pa.timestamp("s", tz="UTC"), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("fraud_logit", pa.float32(), nullable=False),
    pa.field("fraud_score", pa.float32(), nullable=False),
    pa.field("binary_threshold", pa.float32(), nullable=False),
    pa.field("is_alert", pa.bool_(), nullable=False),
    pa.field("pred_type_id", pa.int8()),
    pa.field("pred_type_name", pa.string()),
    pa.field("type_confidence", pa.float32()),
    pa.field("model_version", pa.string(), nullable=False),
    pa.field("snapshot_id", pa.string(), nullable=False),
    pa.field("sample_batch_id", pa.string(), nullable=False),
    pa.field("context_cutoff", pa.timestamp("s", tz="UTC"), nullable=False),
    pa.field("max_context_event_time", pa.timestamp("s", tz="UTC")),
    pa.field("target_context_id", pa.string(), nullable=False),
])

EVALUATION_SCHEMA = PREDICTION_SCHEMA.append(pa.field("true_binary", pa.int8(), nullable=False))
EVALUATION_SCHEMA = EVALUATION_SCHEMA.append(pa.field("true_type_id", pa.int8()))
EVALUATION_SCHEMA = EVALUATION_SCHEMA.append(pa.field("diagnostic_type_id", pa.int8()))
# Parquet stores timestamps with millisecond or finer resolution.
PARQUET_SCHEMA = pa.schema([
    field.with_type(pa.timestamp("ms", tz="UTC")) if pa.types.is_timestamp(field.type) else field
    for field in EVALUATION_SCHEMA
])


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


@torch.inference_mode()
def score_batch(model, batch, data, positions, *, model_version, snapshot_id, sample_batch_id,
                split, threshold=0.5, type_names, type_mask=None, with_labels=True):
    """Score operational alerts, then diagnose missed positive types when labels are supplied."""
    expected_ids = data.transaction_ids(positions)
    actual_ids, embeddings = model.encode_targets(batch)
    if tuple(actual_ids) != tuple(expected_ids) or batch.snapshot_id != snapshot_id:
        raise ValueError("Encoder transaction IDs or observation snapshot do not match the prediction request")
    event_time = data.event_time[positions]
    cutoff = np.asarray(batch.context_cutoff, dtype=np.int64)
    max_context = batch.max_context_event_time
    context_ids = batch.target_context_ids
    if (not np.array_equal(cutoff, event_time) or len(context_ids) != len(positions)
            or not all(context_ids)
            or any(earlier is not None and earlier >= target
                   for earlier, target in zip(max_context, cutoff, strict=True))):
        raise ValueError("Prediction context must be strictly earlier than each target")
    logits, scores, alerts, predictions, confidence = model.score_targets(embeddings, threshold, type_mask)
    alert_np = _numpy(alerts)
    prediction_np = _numpy(predictions)
    confidence_np = _numpy(confidence)
    logit_np = _numpy(logits)
    score_np = _numpy(scores)
    alerted_types = prediction_np[alert_np]
    if (not np.isfinite(logit_np).all() or not np.isfinite(score_np).all()
            or not np.isfinite(confidence_np[alert_np]).all()
            or ((alerted_types < 0) | (alerted_types >= len(type_names))).any()):
        raise ValueError("Inference produced non-finite output or an invalid alert type")
    count = len(positions)
    columns = {
        "transaction_id": expected_ids,
        "source_row": data.source_row[positions],
        "event_time": event_time,
        "split": [split] * count,
        "fraud_logit": logit_np,
        "fraud_score": score_np,
        "binary_threshold": np.full(count, threshold, np.float32),
        "is_alert": alert_np,
        "pred_type_id": pa.array(prediction_np, mask=~alert_np, type=pa.int8()),
        "pred_type_name": [type_names[index] if alert else None for index, alert in zip(prediction_np, alert_np)],
        "type_confidence": pa.array(confidence_np, mask=~alert_np, type=pa.float32()),
        "model_version": [model_version] * count,
        "snapshot_id": [snapshot_id] * count,
        "sample_batch_id": [str(sample_batch_id)] * count,
        "context_cutoff": cutoff,
        "max_context_event_time": pa.array(max_context, type=pa.int64()).cast(pa.timestamp("s", tz="UTC")),
        "target_context_id": context_ids,
    }
    if with_labels:
        binary = data.binary[positions]
        true_type = data.type_id[positions]
        positive = binary == 1
        if not np.isin(binary, [0, 1]).all() or not np.array_equal(positive, true_type >= 0):
            raise ValueError("Evaluation requires a known label for each target")
        diagnostic = prediction_np.copy()
        missed = positive & ~alert_np
        if missed.any():
            indices = torch.as_tensor(np.flatnonzero(missed), device=embeddings.device)
            type_logits = model.classify_type(embeddings[indices]).float()
            if type_mask is not None:
                visible = torch.as_tensor(type_mask, dtype=torch.bool, device=type_logits.device)
                type_logits = type_logits.masked_fill(~visible, -torch.inf)
            if not torch.isfinite(type_logits.max(dim=-1).values).all():
                raise ValueError("Non-finite type logits in positive-only assessment")
            diagnostic[missed] = _numpy(type_logits.argmax(dim=-1))
        columns.update({
            "true_binary": binary,
            "true_type_id": pa.array(true_type, mask=~positive, type=pa.int8()),
            "diagnostic_type_id": pa.array(diagnostic, mask=~positive, type=pa.int8()),
        })
    schema = EVALUATION_SCHEMA if with_labels else PREDICTION_SCHEMA
    return pa.Table.from_pydict(columns, schema=schema)


def binary_metrics(true_binary, fraud_score, threshold=0.5):
    labels = np.asarray(true_binary)
    scores = np.asarray(fraud_score)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary metric inputs must be aligned 1-D vectors with 0/1 labels")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Binary scores must be finite values between 0 and 1")
    positive = labels == 1
    alert = scores > threshold
    tp = int(np.count_nonzero(positive & alert))
    fp = int(np.count_nonzero(~positive & alert))
    fn = int(np.count_nonzero(positive & ~alert))
    tn = int(np.count_nonzero(~positive & ~alert))
    positives = tp + fn
    negatives = fp + tn
    ap = pr_auc = auc = None
    if positives:
        order = np.argsort(scores, kind="stable")[::-1]
        ordered_scores = scores[order]
        group_ends = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), labels.size - 1]
        cumulative_tp = np.cumsum(positive[order], dtype=np.int64)[group_ends]
        cumulative_fp = group_ends + 1 - cumulative_tp
        precision_curve = np.r_[1, cumulative_tp / (group_ends + 1)]
        recall_curve = np.r_[0, cumulative_tp / positives]
        recall_step = np.diff(recall_curve)
        ap = float(np.dot(recall_step, precision_curve[1:]))
        pr_auc = float(np.dot(recall_step, (precision_curve[1:] + precision_curve[:-1]) * 0.5))
        if negatives:
            fpr = np.r_[0, cumulative_fp / negatives]
            auc = float(np.dot(np.diff(fpr), (recall_curve[1:] + recall_curve[:-1]) * 0.5))
    return {
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "accuracy": (tp + tn) / labels.size if labels.size else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "ap": ap, "pr_auc": pr_auc, "roc_auc": auc,
        "positive_ratio": positives / labels.size if labels.size else None,
        "positive_support": positives, "negative_support": negatives,
        "valid_for_selection": bool(positives and negatives),
        "threshold": threshold,
    }


def typology_metrics(true_type_ids, pred_type_ids, type_names):
    true = np.asarray(true_type_ids, dtype=np.int64)
    pred = np.asarray(pred_type_ids, dtype=np.int64)
    size = len(type_names)
    if (true.shape != pred.shape or true.ndim != 1 or ((true < -1) | (true >= size)).any()
            or ((pred < -1) | (pred >= size)).any()):
        raise ValueError("Type IDs must be aligned 1-D vectors of known classes or -1")
    has_truth = true >= 0
    has_prediction = pred >= 0
    both = has_truth & has_prediction
    support = np.bincount(true[has_truth], minlength=size)
    predicted = np.bincount(pred[has_prediction], minlength=size)
    confusion = np.bincount(true[both] * size + pred[both], minlength=size * size).reshape(size, size)
    correct = confusion.diagonal()
    per_type = []
    for index, name in enumerate(type_names):
        tp, actual, called = (int(values[index]) for values in (correct, support, predicted))
        per_type.append({
            "type_id": index, "name": name, "support": actual, "predicted": called,
            "tp": tp, "fp": called - tp, "fn": actual - tp,
            "precision": tp / called if called else None,
            "recall": tp / actual if actual else None,
            "f1": 2 * tp / (actual + called) if actual + called else None,
            "precision_defined": bool(called), "recall_defined": bool(actual),
            "f1_defined": bool(actual + called),
        })
    total_positive, total_correct = int(support.sum()), int(correct.sum())
    fixed_macro = sum(cell["f1"] or 0.0 for cell in per_type) / size if size else None
    observed = [cell["f1"] for cell in per_type if cell["support"]]
    observed_macro = sum(observed) / len(observed) if observed else None
    return {
        "accuracy": total_correct / total_positive if total_positive else None,
        "support": total_positive, "correct": total_correct,
        "macro_f1": fixed_macro, "macro_f1_fixed": fixed_macro, "macro_f1_observed": observed_macro,
        "observed_classes": len(observed), "classes": per_type, "confusion_matrix": confusion.tolist(),
    }


def _column(table, name, fill_value=None):
    values = table[name]
    if fill_value is not None:
        values = values.fill_null(fill_value)
    return values.to_numpy(zero_copy_only=False)


def _id_bytes(transaction_ids):
    return ("\n".join(transaction_ids) + "\n").encode("utf-8")


def _json_sha256(payload):
    content = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def _validate_table(table, data, positions, plan):
    if table.schema not in (EVALUATION_SCHEMA, PARQUET_SCHEMA):
        raise ValueError("Evaluation record does not match the required Parquet schema")
    if len(table) != len(positions) or any(table[field.name].null_count for field in table.schema if not field.nullable):
        raise ValueError("Evaluation record count or nullable columns do not match the split")
    expected_ids = data.transaction_ids(positions)
    if tuple(table["transaction_id"].to_pylist()) != tuple(expected_ids):
        raise ValueError("Evaluation transaction IDs do not match the requested range in order")
    event = table["event_time"].cast(pa.int64()).to_numpy()
    event_scale = 1000 if table.schema == PARQUET_SCHEMA else 1
    if not (np.array_equal(_column(table, "source_row"), data.source_row[positions])
            and np.array_equal(event, data.event_time[positions] * event_scale)
            and np.array_equal(_column(table, "true_binary"), data.binary[positions])
            and np.array_equal(_column(table, "true_type_id", -1), data.type_id[positions])):
        raise ValueError("Evaluation rows do not match the source data metadata or labels")
    for field in ("split", "model_version", "snapshot_id"):
        if (_column(table, field) != plan[field]).any():
            raise ValueError(f"Evaluation {field} does not match the scoring plan")
    cutoff = table["context_cutoff"].cast(pa.int64()).to_numpy()
    max_context = table["max_context_event_time"].cast(pa.int64())
    has_context = max_context.is_valid().to_numpy()
    if (not np.array_equal(cutoff, event)
            or (max_context.drop_null().to_numpy() >= cutoff[has_context]).any()
            or (_column(table, "target_context_id") == "").any()
            or (_column(table, "sample_batch_id") == "").any()):
        raise ValueError("Evaluation context violates the target cutoff or is missing an identifier")
    threshold = plan["threshold"]
    logits, scores, alerts = (_column(table, column) for column in ("fraud_logit", "fraud_score", "is_alert"))
    predicted = _column(table, "pred_type_id", -1)
    diagnostic = _column(table, "diagnostic_type_id", -1)
    positive = _column(table, "true_binary") == 1
    confidence = _column(table, "type_confidence", -1.0)
    names = table["pred_type_name"].to_pylist()
    schema_names = plan["type_names"]
    if (not np.isfinite(logits).all() or not np.isfinite(scores).all()
            or ((scores < 0) | (scores > 1)).any()
            or not np.allclose(scores, np.exp(-np.logaddexp(0.0, -logits)), atol=1e-6, rtol=1e-5)
            or (_column(table, "binary_threshold") != threshold).any()
            or not np.array_equal(alerts, scores > threshold)):
        raise ValueError("Evaluation fraud scores or gates are invalid")
    if (not np.array_equal(table["pred_type_id"].is_valid().to_numpy(), alerts)
            or not np.array_equal(table["pred_type_name"].is_valid().to_numpy(), alerts)
            or not np.array_equal(table["type_confidence"].is_valid().to_numpy(), alerts)
            or not np.array_equal(table["diagnostic_type_id"].is_valid().to_numpy(), positive)
            or ((predicted[alerts] < 0) | (predicted[alerts] >= len(schema_names))).any()
            or ((diagnostic[positive] < 0) | (diagnostic[positive] >= len(schema_names))).any()
            or not np.isfinite(confidence[alerts]).all()
            or ((confidence[alerts] < 0) | (confidence[alerts] > 1)).any()
            or any(name != schema_names[index] for name, index, alert in zip(names, predicted, alerts) if alert)):
        raise ValueError("Evaluation type outputs are incompatible with the gates, labels, or type schema")
    return _id_bytes(expected_ids)


def _range_paths(split_directory, start, stop):
    stem = f"part-{start:09d}-{stop:09d}"
    return split_directory / f"{stem}.parquet", split_directory / f"{stem}.json"


def _ranges(plan):
    first, last = plan["bounds"]
    width = plan["batch_size"] * plan["shard_batches"]
    for start in range(0, last - first, width):
        yield start, min(start + width, last - first)


def _open_shard(directory, data, plan, start, stop):
    target, receipt = _range_paths(directory / plan["split"], start, stop)
    part = read_json(receipt)
    if (part["plan_sha256"] != _json_sha256(plan) or part["range"] != [start, stop]
            or part["rows"] != stop - start
            or (directory / part["file"]["path"]).resolve() != target.resolve()):
        raise ValueError(f"Unexpected scoring metadata in {receipt}")
    first = plan["bounds"][0]
    positions = np.arange(first + start, first + stop, dtype=np.int64)
    table = pq.read_table(verify_file(directory, part["file"]))
    transaction_ids = _validate_table(table, data, positions, plan)
    if hashlib.sha256(transaction_ids).hexdigest() != part["transaction_ids_sha256"]:
        raise ValueError(f"Transaction ID checksum mismatch for {target}")
    return table, part, transaction_ids


def _collect_split(directory, data, plan):
    count = plan["bounds"][1] - plan["bounds"][0]
    if count == 0:
        raise ValueError(f"Empty evaluation split {plan['split']}")
    labels = np.empty(count, dtype=np.int8)
    scores = np.empty(count, dtype=np.float32)
    truth = np.empty(count, dtype=np.int8)
    diagnosed = np.empty(count, dtype=np.int8)
    predicted = np.empty(count, dtype=np.int8)
    parts = []
    ids = hashlib.sha256()
    split_dir = directory / plan["split"]
    expected = {_range_paths(split_dir, start, stop)[0].name for start, stop in _ranges(plan)}
    actual = {file.name for file in split_dir.glob("part-*.parquet")}
    if expected != actual:
        raise ValueError(f"Parquet shard coverage mismatch in {split_dir}")
    for start, stop in _ranges(plan):
        table, part, transaction_ids = _open_shard(directory, data, plan, start, stop)
        for array, field, sentinel in (
            (labels, "true_binary", None), (scores, "fraud_score", None), (truth, "true_type_id", -1),
            (diagnosed, "diagnostic_type_id", -1), (predicted, "pred_type_id", -1),
        ):
            array[start:stop] = _column(table, field, sentinel)
        parts.append(part)
        ids.update(transaction_ids)
    alert_positive = (predicted >= 0) & (labels == 1)
    combined = typology_metrics(truth, predicted, plan["type_names"])
    combined["typed_false_positive"] = int(np.count_nonzero((predicted >= 0) & (labels == 0)))
    metrics = {
        "binary": binary_metrics(labels, scores, plan["threshold"]),
        "typology": typology_metrics(truth, diagnosed, plan["type_names"]),
        "detected_positive_typology": typology_metrics(truth[alert_positive], predicted[alert_positive], plan["type_names"]),
        "end_to_end": combined,
        "coverage": {"expected": count, "scored": len(labels), "duplicate": 0, "missing": 0},
        "drive_publish_seconds": sum(part["publish_seconds"] for part in parts),
    }
    batch_seconds = [elapsed for part in parts for elapsed in part.get("batch_seconds", [])]
    if batch_seconds:
        metrics["target_edges_per_second"] = count / sum(batch_seconds)
        metrics["p95_batch_latency_ms"] = float(np.percentile(batch_seconds, 95) * 1000)
    return metrics, parts, ids.hexdigest()


def evaluate_split(evaluation_dir, data, split, score, *, batch_size, model_version, sampling_identity,
                   type_names, threshold=0.5, shard_batches=16, score_shard=None):
    """Score full split ranges. A verified receipt permits skipping a shard on retry."""
    if split not in {"val", "test"} or batch_size < 1 or shard_batches < 1:
        raise ValueError("Evaluation requires val/test and positive batch and shard sizes")
    directory = Path(evaluation_dir)
    snapshot = data.snapshot(split)
    plan = {
        "version": 2, "split": split, "bounds": list(data.bounds[split]),
        "snapshot_id": snapshot.snapshot_id, "snapshot_end_epoch_seconds": int(snapshot.context_end),
        "context_policy": CONTEXT_POLICY, "batch_size": batch_size, "shard_batches": shard_batches,
        "model_version": model_version, "threshold": float(threshold), "sampling_identity": sampling_identity,
        "type_names": list(type_names),
    }
    plan_file = directory / split / "plan.json"
    plan_hash = _json_sha256(plan)
    try:
        stored_plan = read_json(plan_file)
    except (FileNotFoundError, ValueError):
        write_json(plan_file, plan)
    else:
        if _json_sha256(stored_plan) != plan_hash:
            raise ValueError(f"Scoring plan changed in {plan_file}; select a new --evaluation-id or use the original scoring runtime")
    first = plan["bounds"][0]
    for start, stop in _ranges(plan):
        try:
            _open_shard(directory, data, plan, start, stop)
        except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
            pass
        else:
            continue
        specs = []
        for begin in range(start, stop, batch_size):
            positions = np.arange(first + begin, first + min(begin + batch_size, stop), dtype=np.int64)
            specs.append((positions, begin // batch_size))
        started = time.perf_counter()
        batch_outputs = score_shard(specs) if score_shard is not None else (score(*spec) for spec in specs)
        tables, batch_seconds = [], []
        for _, table in zip(specs, batch_outputs, strict=True):
            now = time.perf_counter()
            tables.append(table)
            batch_seconds.append(now - started)
            started = now
        table = pa.concat_tables(tables)
        positions = np.arange(first + start, first + stop, dtype=np.int64)
        transaction_ids = _validate_table(table, data, positions, plan)
        destination, receipt = _range_paths(directory / split, start, stop)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as staging:
            local_part = Path(staging) / destination.name
            pq.write_table(table, local_part, compression="zstd")
            record = verified_copy(local_part, destination)
        elapsed = time.perf_counter() - started
        record["path"] = destination.relative_to(directory).as_posix()
        write_json(receipt, {
            "plan_sha256": plan_hash, "range": [start, stop], "rows": stop - start, "file": record,
            "transaction_ids_sha256": hashlib.sha256(transaction_ids).hexdigest(),
            "publish_seconds": elapsed, "batch_seconds": batch_seconds,
        })
        print(f"{split}: {stop:,}/{plan['bounds'][1] - first:,} targets saved and verified", flush=True)
    metrics, parts, digest = _collect_split(directory, data, plan)
    metrics_file = directory / f"{split}_metrics.json"
    write_json(metrics_file, metrics)
    manifest = {
        "plan": plan, "parts": parts, "coverage": metrics["coverage"],
        "transaction_ids_sha256": digest, "metrics": file_record(metrics_file, directory),
    }
    write_json(directory / f"{split}_manifest.json", manifest)
    return metrics, manifest


def verify_split(evaluation_dir, data, split):
    """Reopen every committed shard, validate coverage and recompute saved metrics."""
    directory = Path(evaluation_dir)
    manifest = read_json(directory / f"{split}_manifest.json")
    plan = manifest["plan"]
    if (plan.get("version") != 2 or plan.get("context_policy") != CONTEXT_POLICY
            or plan["split"] != split or plan["bounds"] != list(data.bounds[split])
            or plan["snapshot_id"] != data.snapshot(split).snapshot_id):
        raise ValueError(f"Evaluation manifest cannot be matched to the current {split} snapshot")
    metrics, parts, digest = _collect_split(directory, data, plan)
    if (manifest["parts"] != parts or manifest["transaction_ids_sha256"] != digest
            or manifest["coverage"] != metrics["coverage"]
            or read_json(verify_file(directory, manifest["metrics"])) != metrics):
        raise ValueError(f"Evaluation manifest validation failed for {split}")
    return manifest
