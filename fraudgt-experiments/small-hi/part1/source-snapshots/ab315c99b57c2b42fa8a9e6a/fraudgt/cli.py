import argparse
import csv
import difflib
import json
import os
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from .config import DEFAULT_CONFIG, PROJECT, fingerprint, load_config
from .data import (chronological_split, copy_verified, load_transactions, read_transactions,
                   save_transactions, write_split)
from .evaluate import score_metrics, write_predictions, write_rows
from .features import FeatureConfig, build_features, feature_schema
from .model import MultiFraudGT
from .runtime import diagnostics, memory_peaks, verify_root
from .sampler import CausalIndex
from .storage import (CheckpointStore, FileLease, atomic_path, file_record, read_json, utc_now,
                      write_json, write_text)
from .train import (BatchMemoryExhausted, BatchSource, predict, profile_settings, seed_all,
                    train_model, validation_order)


def _fixture(cache):
    path = cache / "fixture" / "HI-Small_Trans.csv"
    with atomic_path(path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
                "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format",
                "Is Laundering",
            ])
            start = datetime(2022, 9, 1, 9)
            pairs = [(1, 2), (1, 3), (2, 4), (3, 4), (2, 3), (3, 1), (4, 1), (4, 4)]
            for row in range(36):
                sender, receiver = pairs[row % len(pairs)]
                stamp = (start + timedelta(minutes=row - int(row % 7 == 3))).strftime("%Y/%m/%d %H:%M")
                currency = "US Dollar" if row % 6 else "Euro"
                amount = 10 + row * 3
                writer.writerow([stamp, "001", f"{sender:04}", "001", f"{receiver:04}",
                                 amount, currency, amount, currency, "ACH", int(row % 5 == 0)])
    return path


def _code_provenance():
    names = [*sorted((PROJECT / "fraudgt").glob("*.py")), *sorted((PROJECT / "configs").glob("*.yaml"))]
    files = {path.relative_to(PROJECT).as_posix(): file_record(path)["sha256"] for path in names}
    try:
        head = subprocess.run(
            ["git", "-C", str(PROJECT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return {"files": files, "head": head, "sha256": fingerprint(files)}


def _source_patch(files):
    parts = []
    for name in files:
        lines = (PROJECT / name).read_text(encoding="utf-8").splitlines(keepends=True)
        parts.extend(difflib.unified_diff([], lines, fromfile="/dev/null", tofile=f"b/{name}"))
    return "".join(parts)


def _feature_config(cfg):
    experiment = cfg["experiment"]
    return FeatureConfig(
        scatter_window=experiment["scatter_hours"] * 3600,
        cycle_window=experiment["cycle_hours"] * 3600,
        vertex_window=experiment["vertex_hours"] * 3600,
        simple_cycle_max=experiment["simple_cycle_max"],
        scatter_bins=tuple(experiment["scatter_bins"]),
        temporal_bins=tuple(experiment["temporal_cycle_bins"]),
        simple_bins=tuple(experiment["simple_cycle_bins"]),
    )


def _prepare(args, cfg, root, cache, provenance):
    raw = args.data_path or _fixture(cache)
    started = time.perf_counter()
    local_csv, digest = copy_verified(raw, cache / "source", expected_sha256=args.expected_sha256)
    limit = 300 if args.mode == "smoke" and args.data_path else None
    data_id = fingerprint({
        "source": digest, "row_limit": limit,
        "preprocessing_code": {name: provenance["files"][f"fraudgt/{name}.py"]
                               for name in ("data", "sampler", "features")},
    })
    local = cache / "datasets" / data_id
    data_dir = root / "datasets" / data_id
    with FileLease(local / ".prepare"):
        if not (local / "transactions" / "dataset.json").is_file():
            dataset = read_transactions(local_csv, max_rows=limit, sha256=digest)
            save_transactions(local / "transactions", dataset)
            del dataset
        dataset = load_transactions(local / "transactions")
        if dataset.sha256 != digest:
            raise ValueError("Local parsed transaction cache does not match the source hash")
        tx = dataset.transactions
        split = chronological_split(tx, dataset.labels)
        try:
            index = CausalIndex.load(tx, local / "csr")
        except (OSError, ValueError, KeyError):
            CausalIndex(tx).save(local / "csr")
            index = CausalIndex.load(tx, local / "csr")
    with FileLease(data_dir / ".split-writer"):
        split_file = data_dir / "split.json"
        if not split_file.exists() or not (data_dir / "split_index.parquet").exists():
            write_split(data_dir, tx, split)
        elif read_json(split_file)["sha256"] != split.sha256:
            raise ValueError("Split differs from the persisted split")
        write_json(data_dir / "source.json", {
            "file": str(raw), "sha256": digest, "data_id": data_id, "utc_resolution": "minute",
            "row_limit": limit, "rebuild": "Original CSV plus the experiment source snapshot",
            "local_cache": {"transactions": "transactions/*.npy", "csr": "csr/*.npy"},
        })
    print(json.dumps({"data_id": data_id, "source_sha256": digest, "split": split.metadata,
                      "prepare_seconds": time.perf_counter() - started}, indent=2), flush=True)
    return dataset, split, index, local, data_dir, data_id


def _make_plan(root, cfg, provenance, data_id, split, val_ids, upstream_text, overlay_text):
    val_hash = fingerprint(np.asarray(val_ids, dtype=np.int64).tolist())
    identity = {
        "data_id": data_id, "split_sha256": split.sha256, "source_sha256": provenance["sha256"],
        "validation_ids_sha256": val_hash, "config_sha256": fingerprint(cfg),
    }
    plan_id = fingerprint(identity)[:24]
    directory = root / "experiments" / plan_id
    feature_cfg = _feature_config(cfg)
    runs = []
    for variant, switches in cfg["variants"].items():
        config_hash = fingerprint({"config": cfg, "active_variant": variant})
        run_id = f"{plan_id}-{variant}"
        runs.append({
            "run_id": run_id, "run_path": f"runs/{run_id}", "variant": variant, "seed": cfg["seed"],
            **switches, "config_hash": config_hash,
            "feature_schema_sha256": fingerprint(feature_schema(**switches, config=feature_cfg)),
            "status": "pending",
        })
    with FileLease(directory / ".writer"):
        if not (directory / "plan.json").exists():
            write_text(directory / "upstream.yaml", upstream_text)
            write_text(directory / "overrides.yaml", overlay_text)
            write_text(directory / "resolved.yaml", yaml.safe_dump(cfg, sort_keys=False))
            write_text(directory / "source.patch", _source_patch(provenance["files"]))
            write_json(directory / "source.json", provenance)
            with atomic_path(directory / "validation_ids.parquet") as temporary:
                pq.write_table(pa.table({"edge_id": val_ids}), temporary)
            write_json(directory / "plan.json", {
                "plan_id": plan_id, **identity, "mode": cfg["mode"], "runs": runs, "created_at": utc_now(),
                "maximum_epochs": cfg["optim"]["max_epoch"],
                "maximum_rows_per_training_epoch": cfg["train"]["batch_size"] * cfg["train"]["iter_per_epoch"],
                "runtime_estimate": "Available after the first measured training epoch",
            })
    return directory, identity, runs


def _manifest(run):
    path = run / "run_manifest.json"
    if not path.exists():
        return None
    payload = read_json(path)
    item = payload["predictions"]
    prediction_file = run / item["path"]
    if payload["status"] != "complete" or not prediction_file.exists():
        return None
    if file_record(prediction_file) != {key: item[key] for key in ("sha256", "size")}:
        return None
    return payload


def _summarize(root, plan_dir, *, rebuild=False):
    with FileLease(plan_dir / ".writer"):
        plan = read_json(plan_dir / "plan.json")
        result = []
        baseline = None
        expected_test_ids = None
        pending_estimates = []
        for entry in plan["runs"]:
            run = root / entry["run_path"]
            manifest = _manifest(run)
            row = {key: entry[key] for key in ("variant", "motif", "vertex", "seed", "run_id")}
            progress_file = run / "progress.json"
            progress = read_json(progress_file) if progress_file.exists() else {}
            entry["status"] = "complete" if manifest else progress.get("status", "pending")
            estimate_path = run / "time_estimate.json"
            if manifest:
                entry["remaining_seconds_estimate"] = 0
            elif estimate_path.exists():
                entry["remaining_seconds_estimate"] = read_json(estimate_path)["total_seconds"]
            else:
                entry["remaining_seconds_estimate"] = None
            if not manifest:
                pending_estimates.append(entry["remaining_seconds_estimate"])
            row.update(status=entry["status"], test_f1=None, AP=None)
            if manifest:
                if rebuild:
                    table = pq.read_table(run / manifest["predictions"]["path"])
                    ids = table["edge_id"].to_numpy()
                    if len(np.unique(ids)) != len(ids) or (
                        expected_test_ids is not None and not np.array_equal(expected_test_ids, ids)
                    ):
                        raise ValueError("Completed runs do not share the same ordered, unique test IDs")
                    expected_test_ids = ids
                    metrics = score_metrics(table["y_true"].to_numpy(), table["p_illicit"].to_numpy())
                else:
                    metrics = manifest["test_metrics"]
                row.update(test_f1=metrics["F1"], AP=metrics["AP"])
                if row["variant"] == "B5":
                    baseline = row
            result.append(row)
        for row in result:
            row["B5_run_id"] = baseline["run_id"] if baseline is not None else None
            row["delta_f1_pp"] = (100 * (row["test_f1"] - baseline["test_f1"])
                                  if baseline and baseline["test_f1"] is not None and
                                  row["test_f1"] is not None else None)
        write_rows(plan_dir / "summary.csv", result)
        plan["measured_remaining_seconds"] = sum(value for value in pending_estimates if value is not None)
        plan["runs_without_estimate"] = pending_estimates.count(None)
        write_json(plan_dir / "plan.json", plan)
    return result


def _run(args, cfg, root, cache, plan_dir, identity, entry, prepared, val_rows, device, diag):
    dataset, split, index, local, data_dir, data_id = prepared
    tx = dataset.transactions
    run = root / entry["run_path"]
    run.mkdir(parents=True, exist_ok=True)
    with FileLease(run / ".writer") as lease:
        if args.operation == "train" and _manifest(run):
            print(f"{entry['variant']} complete, reusing {run}", flush=True)
            return
        store = CheckpointStore(run / "checkpoints", cache / "spool" / entry["run_id"],
                                {**identity, "config_hash": entry["config_hash"],
                                 "feature_schema_sha256": entry["feature_schema_sha256"]}, lease)
        store.flush()
        if (args.mode == "full" and args.operation == "train" and entry["variant"] == "M"
                and store.latest("last", load=False)[1] is None
                and store.latest("final", load=False)[1] is None):
            old_run = root / "runs" / "a0f14eb55c348162d6a42d1d-M"
            old_identity = read_json(old_run / "identity.json")

            def compatible(identity):
                return {k: v for k, v in identity.items() if k != "source_sha256"}

            if compatible(old_identity) != compatible(store.identity):
                raise ValueError("기존 M과 데이터·분할·설정·피처가 다릅니다.")

            old = CheckpointStore(old_run / "checkpoints", cache / "resume-source", old_identity)
            resumed, record = old.latest("last")
            if resumed is None:
                raise FileNotFoundError(f"검증된 last 체크포인트가 없습니다: {old_run}")

            if resumed.get("best_id"):
                best, _ = old.latest("best", expected_id=resumed["best_id"])
                if best is None:
                    raise FileNotFoundError(f"기존 best 체크포인트를 찾을 수 없습니다: {resumed['best_id']}")
                best["identity"] = store.identity
                resumed["best_id"] = store.save("best", best)["id"]

            resumed["identity"] = store.identity
            store.save("last", resumed)
            print(f"Imported M checkpoint: epoch={record['epoch']}, step={record['step']}", flush=True)
        final_state, _ = store.latest("final")
        if args.operation == "infer" and (
            final_state is None or store.latest("best", load=False)[1] is None
        ):
            raise FileNotFoundError(f"Inference requires verified final and best checkpoints at {run}")
        needs_training = args.operation == "train" and final_state is None
        switches = {key: entry[key] for key in ("motif", "vertex")}
        feature_cfg = _feature_config(cfg)
        schema = feature_schema(**switches, config=feature_cfg)
        schema_path = run / "feature_schema.json"
        write_json(schema_path, schema)
        with FileLease(data_dir / ".feature-writer"):
            feature_options = {
                **switches, "config": feature_cfg, "cache_dir": local / "features", "data_id": data_id,
            }
            features = build_features(
                tx, index, **feature_options, workers=args.motif_workers,
                durable_dir=data_dir / "features" if args.mode == "full" else None,
            )
            write_json(data_dir / f"feature_schema_{entry['variant']}.json", schema)
            write_json(data_dir / "feature_cache.json", {
                "schemas": sorted(path.name for path in data_dir.glob("feature_schema_*.json")),
                "verified_feature_blocks": sorted(path.name for path in (data_dir / "features").glob("*")),
                "local_feature_cache": "features/*.npy",
            })
        seed_all(cfg["seed"])
        source = BatchSource(tx, index, features, local=local, feature_options=feature_options,
                             seed=cfg["seed"], fanouts=tuple(cfg["train"]["neighbor_sizes"]))
        train_rows, test_rows = split.indices("train"), split.indices("test")
        tuning = profile_settings(
            source, dataset.labels, train_rows, cfg, device, diag, microbatch=args.microbatch,
            workers=args.max_workers, enabled=not args.no_tune and args.mode == "full",
            phases=("train", "inference") if needs_training else ("inference",),
        )
        infer_settings = tuning["inference"][0]
        settings = {phase: asdict(value[0]) for phase, value in tuning.items()}
        resource_log = {
            "diagnostics": diag, "settings": settings,
            "measurements": {phase: value[1] for phase, value in tuning.items()},
            "feature_seconds": features.timings,
        }
        runtime_path = run / "runtime.json"
        progress_path = run / "progress.json"
        write_json(runtime_path, resource_log)
        write_json(run / f"runtime_{device.type}_{args.operation}.json", resource_log)
        write_json(run / "identity.json", store.identity)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _write_estimate(run, tuning, cfg, train_rows, val_rows, test_rows, store, needs_training)
        if needs_training:
            train_settings = tuning["train"][0]
            torch.set_num_threads(max(1, min(args.threads, diag["effective_cores"] - train_settings.workers)))
            write_json(progress_path, {"status": "training"})
            state, infer_settings = train_model(
                source, dataset, train_rows, val_rows, cfg, device, store, train_settings,
                infer_settings, runtime_path, resource_log, progress_path,
            )
        else:
            state = final_state
        torch.set_num_threads(max(1, min(args.threads, diag["effective_cores"] - infer_settings.workers)))
        expected = state.get("best_id") if state else None
        best, best_record = store.latest("best", expected_id=expected)
        if best is None:
            best, best_record = store.latest("best")
        if best is None:
            raise RuntimeError("No valid best checkpoint after training")
        model = MultiFraudGT(features.edge_dim).to(device)
        model.load_state_dict(best["model"])
        write_json(progress_path, {"status": "testing", "checkpoint": best_record["id"]})
        try:
            scores, test_seconds, infer_settings = predict(
                model, test_rows, source, dataset.labels, "test", cfg, device, infer_settings,
            )
        except BatchMemoryExhausted as error:
            write_json(progress_path, {"status": "paused_out_of_memory", "stage": error.stage,
                                      "batch": error.batch, "checkpoint": best_record["id"]})
            raise
        state = state or best
        threshold = cfg["experiment"]["threshold"]
        prediction_path = run / "evaluation" / "test_predictions.parquet"
        write_predictions(prediction_path, tx, test_rows, dataset.labels, scores, variant=entry["variant"],
                          seed=entry["seed"], checkpoint_id=best_record["id"], threshold=threshold)
        metrics = score_metrics(dataset.labels[test_rows], scores, threshold)
        write_json(run / "evaluation" / "test_metrics.json", metrics)
        write_json(run / "evaluation" / "confusion_matrix.json",
                   [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
        resource_log["final_inference_settings"] = asdict(infer_settings)
        resource_log["observed_peak"] = memory_peaks(device)
        write_json(runtime_path, resource_log)
        write_json(run / f"runtime_{device.type}_{args.operation}.json", resource_log)
        write_rows(run / "run_metrics.csv", [{
            "variant": entry["variant"], "seed": entry["seed"], "best_epoch": best["best_epoch"],
            "val_f1": best["val_f1"], **metrics, "training_seconds": state["train_seconds"],
            "validation_seconds": state["validation_seconds"], "checkpoint_seconds": state["checkpoint_seconds"],
            "inference_seconds": test_seconds, "inference_tx_per_second": len(test_rows) / max(1e-9, test_seconds),
            "training_tx_per_second": state["transaction_count"] / max(1e-9, state["train_seconds"]),
            **resource_log["observed_peak"],
        }])
        checkpoints = {"best": best_record}
        for kind in ("last", "final"):
            checkpoints[kind] = store.latest(kind, load=False)[1]
        lease.check()
        write_json(run / "run_manifest.json", {
            **entry, "status": "complete", "identity": store.identity, "finished_at": utc_now(),
            "mode": cfg["mode"], "split": split.metadata, "best_epoch": best["best_epoch"],
            "val_f1": best["val_f1"], "test_metrics": metrics, "model_parameters": sum(
                p.numel() for p in model.parameters()
            ), "feature_schema": {"path": schema_path.name, **file_record(schema_path)},
            "runtime": resource_log, "checkpoints": checkpoints,
            "predictions": {"path": prediction_path.relative_to(run).as_posix(), **file_record(prediction_path)},
            "metrics": {"path": "evaluation/test_metrics.json",
                        **file_record(run / "evaluation" / "test_metrics.json")},
        })
        write_json(progress_path, {"status": "complete", "checkpoint": best_record["id"]})
    _summarize(root, plan_dir)


def _write_estimate(run, tuning, cfg, train_rows, val_rows, test_rows, store, needs_training):
    def throughput(phase):
        if phase not in tuning:
            return None
        settings, measurements = tuning[phase]
        return next((row["median_tx_per_second"] for row in measurements
                     if "median_tx_per_second" in row and all(
                         row[key] == value for key, value in asdict(settings).items()
                     )), None)

    training_rate = throughput("train")
    inference_rate = throughput("inference")
    if inference_rate is None:
        return
    _, cursor = store.latest("last", load=False)
    started = cursor["epoch"] if cursor else 0
    batch_size = cfg["train"]["batch_size"]
    rows_per_epoch = min(len(train_rows), batch_size * cfg["train"]["iter_per_epoch"])
    epochs = cfg["optim"]["max_epoch"]
    period = cfg["train"]["eval_period"]
    left = list(range(started + 1, epochs + 1)) if needs_training else []
    validations = sum(epoch == 1 or epoch % period == 0 or epoch == epochs for epoch in left)
    remaining_rows = max(0, len(left) * rows_per_epoch - (cursor or {}).get("next_batch", 0) * batch_size)
    training_seconds = remaining_rows / training_rate if training_rate else 0
    validation_seconds = len(val_rows) * validations / inference_rate
    inference_seconds = len(test_rows) / inference_rate
    estimate = {
        "training_seconds": training_seconds, "validation_seconds": validation_seconds,
        "inference_seconds": inference_seconds, "estimated_at": utc_now(),
        "total_seconds": training_seconds + validation_seconds + inference_seconds,
    }
    write_json(run / "time_estimate.json", estimate)
    print(f"Profile estimate for {run.name}: {estimate}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Part 1 Multi-FraudGT experiments")
    parser.add_argument("operation", nargs="?", choices=("train", "infer", "report", "diagnose", "plan"),
                        default="train")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--root", type=Path, default=Path("fraudgt-output"))
    parser.add_argument("--cache", type=Path, default=Path(".fraudgt-cache"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", choices=("all", "M", "B5", "V"), default="all")
    parser.add_argument("--plan-id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-workers", type=int, choices=(8,), default=8)
    parser.add_argument("--motif-workers", type=int, default=0)
    parser.add_argument("--microbatch", type=int, choices=(512,), default=512)
    parser.add_argument("--no-tune", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1 or args.motif_workers < 0:
        parser.error("threads must be positive and motif workers nonnegative")
    root = args.root.expanduser().resolve()
    cache = args.cache.expanduser().resolve()
    if args.mode == "smoke":
        root = root / "smoke"
        cache = cache / "smoke"
    if args.operation == "report":
        plans = sorted((root / "experiments").glob("*/plan.json"))
        if args.plan_id:
            plans = [path for path in plans if path.parent.name == args.plan_id]
        if not plans:
            parser.error(f"No matching plans in {root}")
        for path in plans:
            print(json.dumps({"plan_id": path.parent.name, "results": _summarize(
                root, path.parent, rebuild=True,
            )}, indent=2))
        return
    if args.operation in ("train", "infer", "plan") and args.mode == "full" and args.data_path is None:
        parser.error("--data-path must point to HI-Small_Trans.csv in full mode")
    device, diag = diagnostics(cache, args.device)
    verify_root(root, diag)
    torch.set_num_threads(min(args.threads, diag["effective_cores"]))
    print(json.dumps(diag, indent=2), flush=True)
    if args.operation == "diagnose":
        return
    cfg, upstream_text, overlay_text = load_config(args.config, args.mode)
    provenance = _code_provenance()
    prepared = _prepare(args, cfg, root, cache, provenance)
    dataset, split, _, _, _, data_id = prepared
    val_rows = validation_order(split.indices("val"), cfg)
    plan_dir, identity, runs = _make_plan(
        root, cfg, provenance, data_id, split, dataset.transactions.edge_id[val_rows],
        upstream_text, overlay_text,
    )
    print(f"Plan {plan_dir.name}: {plan_dir / 'plan.json'}", flush=True)
    print(json.dumps(_summarize(root, plan_dir), indent=2), flush=True)
    if args.operation == "plan":
        return
    for entry in runs:
        if args.variant in ("all", entry["variant"]):
            _run(args, cfg, root, cache, plan_dir, identity, entry, prepared, val_rows, device, diag)
    print(json.dumps(_summarize(root, plan_dir), indent=2), flush=True)
    print(f"Results: {plan_dir / 'summary.csv'}", flush=True)
