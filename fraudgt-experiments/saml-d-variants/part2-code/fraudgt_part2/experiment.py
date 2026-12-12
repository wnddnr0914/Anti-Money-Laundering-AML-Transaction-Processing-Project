from __future__ import annotations

import argparse
import csv
import difflib
import json
import time
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from .config import DEFAULT_CONFIG, fingerprint, load_config
from .data import MOTIF_COLUMNS, VOLUME_COLUMNS, prepare_dataset
from .engine import evaluate_scores, fit, profile_benchmark, seed_run
from .evaluation import (metrics, read_json, rebuild_summary, test_population, val_rows, write_csv,
                         write_evaluation, write_parquet)
from .model import FraudGT
from .runtime import RuntimeSettings, diagnose, probe_drive, tune_runtime
from .sampler import CausalSampler
from .storage import CheckpointStore, atomic_path, file_fingerprint, sha256_file, write_json


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


def _smoke_source(root):
    path = root / "HI-Small_Trans-smoke.csv"
    if not path.exists():
        started = datetime(2022, 9, 1)
        with atomic_path(path) as temp:
            with temp.open("w", encoding="utf-8", newline="") as file:
                output = csv.writer(file)
                output.writerow(("Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
                                 "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"))
                for row in range(48):
                    timestamp = (started + timedelta(hours=row // 2 * 25)).strftime("%Y/%m/%d %H:%M")
                    sender, receiver = f"{row % 5:04}", f"{(row * 3 + 2) % 5:04}"
                    amount = 10 + (row % 8) * 5
                    output.writerow((timestamp, "01", sender, "01", receiver, amount, "US Dollar", amount,
                                     "US Dollar", "ACH" if row % 6 else "Wire", int(row % 5 == 0)))
    shared = root / "shared"
    # Consecutive timestamp groups are 25 hours apart. Every M/V history window is empty.
    # The same-timestamp member is excluded, so the exact M/V features are zero.
    if not (shared / "fixture_features_complete.json").exists():
        base = prepare_dataset(path, root / "arrays", dataset_dir=shared)
        _write_smoke_features(shared, base)
        write_json(shared / "fixture_features_complete.json", {"data_sha256": base.data_sha256})
    return path, shared


def _write_smoke_features(shared, data):
    def zeros(width):
        return pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(len(data.edge_id) * width, dtype=np.float32)), width)

    write_parquet(shared / "features.parquet", pa.table({"edge_id": pa.array(data.edge_id, type=pa.int64()),
                  "motif": zeros(len(MOTIF_COLUMNS)), "volume": zeros(len(VOLUME_COLUMNS))}))
    write_json(shared / "feature_schema.json", {"data_sha256": data.data_sha256,
               "split_fingerprint": data.split_fingerprint, "motif_columns": list(MOTIF_COLUMNS),
               "volume_columns": list(VOLUME_COLUMNS)})


def _implementation():
    modules = sorted(Path(__file__).parent.glob("*.py"))
    return modules, fingerprint({path.name: sha256_file(path) for path in modules})


def _make_plan(root, data, config, val_ids, upstream, overrides):
    sources, code_hash = _implementation()
    identity = {"mode": "smoke" if config.smoke else "full", "seed": config.seed,
                "data_sha256": data.data_sha256, "split_fingerprint": data.split_fingerprint,
                "feature_fingerprint": data.feature_fingerprint, "implementation_sha256": code_hash,
                "validation_ids_sha256": fingerprint([int(edge) for edge in val_ids]),
                "upstream_yaml_sha256": fingerprint(upstream), "override_yaml_sha256": fingerprint(overrides),
                "effective_config": config.identity()}
    plan_id = fingerprint(identity)[:20]
    runs = []
    for variant in config.variants:
        config_hash = fingerprint({**identity, "variant": variant})
        run_id = f"{plan_id}-{variant}-{config.seed}"
        mode_prefix = "smoke/" if config.smoke else ""
        runs.append({"variant": variant, "seed": config.seed, "run_id": run_id, "config_hash": config_hash,
                     "status": "pending", "path": f"{mode_prefix}runs/{run_id}"})
    parent = root / ("smoke/experiments" if config.smoke else "experiments")
    folder = parent / plan_id
    folder.mkdir(parents=True, exist_ok=True)
    with CheckpointStore(folder / ".plan-lock").writer():
        if (folder / "plan.json").exists():
            plan = read_json(folder / "plan.json")
        else:
            for name, value in (("upstream.yaml", upstream), ("overrides.yaml", overrides)):
                with atomic_path(folder / name) as temp:
                    temp.write_text(value, encoding="utf-8")
            write_json(folder / "effective_config.json", config.identity())
            with atomic_path(folder / "source.zip") as temp:
                with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
                    for path in sources:
                        archive.write(path, f"fraudgt_part2/{path.name}")
            with atomic_path(folder / "source.patch") as temp:
                with temp.open("w", encoding="utf-8", newline="\n") as stream:
                    for path in sources:
                        stream.writelines(difflib.unified_diff([], path.read_text(encoding="utf-8").splitlines(True),
                                                              fromfile="/dev/null", tofile=f"b/fraudgt_part2/{path.name}"))
            plan = {**identity, "plan_id": plan_id, "status": "pending", "runs": runs,
                    "source_snapshot": {"path": "source.zip", **file_fingerprint(folder / "source.zip")},
                    "upstream_commit": config.upstream_commit,
                    "created_at": datetime.now(timezone.utc).isoformat()}
            write_json(folder / "plan.json", plan)
        write_parquet(folder / "val_ids.parquet", pa.table({"edge_id": pa.array(val_ids, type=pa.int64())}))
    return folder, plan


def _set_entry(plan_dir, variant, **updates):
    with CheckpointStore(plan_dir / ".plan-lock").writer():
        plan = read_json(plan_dir / "plan.json")
        next(entry for entry in plan["runs"] if entry["variant"] == variant).update(updates)
        plan["status"] = "complete" if all(entry["status"] == "complete" for entry in plan["runs"]) else "pending"
        write_json(plan_dir / "plan.json", plan)


def _summarize(root, plan_dir, baseline, population=None):
    with CheckpointStore(plan_dir / ".plan-lock").writer():
        plan_file = plan_dir / "plan.json"
        plan = read_json(plan_file)
        if baseline is None and plan.get("baseline_path"):
            baseline = Path(plan["baseline_path"])
        result = rebuild_summary(root, plan_dir, baseline, population)
        if result["B5"] and plan.get("baseline_path") != str(baseline.resolve()):
            plan = read_json(plan_file)
            plan["baseline_path"] = str(baseline.resolve())
            write_json(plan_file, plan)
        return result


def _runtime(data, sampler, config, variant, args, runtime_cfg, diagnostic, device, output):
    previous = read_json(output) if output.is_file() else None
    profiles = {}
    training = {}
    fixed_loader = RuntimeSettings(workers=8, microbatch_size=512, fixed_batching=True)

    def pick(label, current, runtime_diagnostic, for_training):
        if not config.smoke and runtime_cfg["profile"] and not args.no_profile:
            settings, measurements = tune_runtime(
                runtime_diagnostic, config.batch_size,
                profile_benchmark(data, sampler, config, variant, device=current, training=for_training),
                fixed_loader=fixed_loader, warmup=runtime_cfg["warmup_batches"], measured=runtime_cfg["measured_batches"],
            )
        else:
            settings, measurements = fixed_loader, []
        record = {"settings": asdict(settings), "measurements": measurements}
        (training if for_training else profiles)[label] = record
        return settings

    train_settings = pick(str(device), device, diagnostic, True) if args.mode != "inference" else None
    eval_settings = pick(str(device), device, diagnostic, False)
    if device.type == "cuda" and not config.smoke and not args.no_profile and runtime_cfg["profile"]:
        cpu = torch.device("cpu")
        pick("cpu", cpu, {**diagnostic, "device": "cpu"}, False)
    else:
        profiles.setdefault("cuda" if device.type == "cpu" else "cpu", {"status": "not_measured"})
    runtime = {"diagnostics": diagnostic, "training": training, "inference": profiles, "precision": "FP32",
               "previous_environment": previous.get("diagnostics") if previous else None}
    write_json(output, runtime)
    return train_settings, eval_settings, runtime


def _run_variant(root, plan_dir, plan, entry, data, validation, test_rows, config, args, runtime_cfg, diagnostics):
    run_dir = root / entry["path"]
    manifest_path = run_dir / "run_manifest.json"
    store = CheckpointStore(run_dir / "checkpoints", local_dir=args.cache_root / "checkpoints" / entry["run_id"])
    with store.writer():
        if manifest_path.exists() and read_json(manifest_path).get("status") == "complete" and args.mode != "inference":
            print(f"Reusing completed {entry['variant']} run {entry['run_id']}", flush=True)
            return
        store.flush_pending()
        if args.mode == "inference" and store.latest("best") is None:
            raise FileNotFoundError(f"No verified best checkpoint exists for {entry['run_id']}")
        variant = entry["variant"]
        device = torch.device(diagnostics["device"])
        sampler = CausalSampler(data.graph, variant=variant, fanouts=config.fanouts, seed=config.seed)
        runtime_path = run_dir / "runtime.json"
        _set_entry(plan_dir, variant, status="inference" if args.mode == "inference" else "running")
        try:
            train_settings, inference_settings, runtime = _runtime(data, sampler, config, variant, args, runtime_cfg,
                                                                    diagnostics, device, runtime_path)
        except (RuntimeError, OSError, MemoryError) as error:
            write_json(runtime_path, {"diagnostics": diagnostics, "status": "profiling_failed", "error": str(error),
                                      "recoverable_checkpoint": store.latest("last")})
            _set_entry(plan_dir, variant, status="profiling_failed", error=str(error))
            raise
        seed_run(config.seed)
        model = FraudGT(variant, **config.model_options()).to(device)
        identity = {key: plan[key] for key in ("data_sha256", "split_fingerprint", "feature_fingerprint",
                    "implementation_sha256", "upstream_commit", "validation_ids_sha256")}
        identity.update(variant=variant, config_hash=entry["config_hash"], seed=config.seed)

        def update_settings(stage, settings):
            section = "training" if stage == "train" else "inference"
            runtime[section][str(device)]["settings"] = asdict(settings)
            write_json(runtime_path, runtime)

        def validate(current_model):
            nonlocal inference_settings
            scores, _, inference_settings = evaluate_scores(
                current_model, sampler, data, validation, "val", config, inference_settings, device,
                lambda settings: update_settings("val", settings),
            )
            return metrics(data.labels[validation], scores, config.threshold)["f1"]

        def on_epoch(cursor, seconds):
            final_epoch = cursor["epoch"] if cursor["early_stopped"] else config.epochs
            epochs_left = final_epoch - cursor["epoch"]
            val_passes = sum(epoch % config.eval_period == 0 or epoch == config.epochs
                             for epoch in range(cursor["epoch"] + 1, final_epoch + 1))
            validations = sum(epoch == 1 or epoch % config.eval_period == 0 or epoch == config.epochs
                              for epoch in range(1, cursor["epoch"] + 1))
            eval_seconds = cursor["validation_seconds"] / max(1, validations)
            remaining = (epochs_left * cursor["train_seconds"] / cursor["epoch"] + val_passes * eval_seconds +
                         len(test_rows) * eval_seconds / max(1, len(validation)))
            progress = {"epoch": cursor["epoch"], "step": cursor["step"], "best_epoch": cursor["best_epoch"],
                        "best_val_f1": cursor["best_f1"], "early_stopped": cursor["early_stopped"],
                        "last_epoch_seconds": seconds,
                        "estimated_remaining_seconds": remaining}
            if epochs_left == 0 or cursor["epoch"] % config.checkpoint_epochs == 0:
                _set_entry(plan_dir, variant, progress=progress)
            print(f"{variant}: epoch {cursor['epoch']}/{config.epochs}, best val F1={cursor['best_f1']}, ETA {remaining:.0f}s", flush=True)

        cursor = None
        if args.mode != "inference":
            try:
                cursor = fit(model, sampler, data, config, train_settings, device, store, identity, validate,
                             lambda settings: update_settings("train", settings), on_epoch)
            except (RuntimeError, OSError, MemoryError) as error:
                recovered = store.latest("last")
                status = "resumable" if recovered else "training_failed"
                _set_entry(plan_dir, variant, status=status, error=str(error), recoverable_checkpoint=recovered)
                raise
        best = store.load("best", map_location="cpu")
        if best is None:
            raise RuntimeError("No comparable validation F1 was available, so no best checkpoint could be selected")
        state, best_info = best
        if state["identity"] != identity:
            raise ValueError("Best checkpoint inputs do not match this run")
        model.load_state_dict(state["model"])
        if cursor is None:
            saved = store.load("last", map_location="cpu")
            cursor = saved[0]["cursor"] if saved else state["cursor"]
        try:
            scores, inference, _ = evaluate_scores(model, sampler, data, test_rows, "test", config, inference_settings, device,
                                                    lambda settings: update_settings("test", settings))
        except (RuntimeError, OSError, MemoryError) as error:
            _set_entry(plan_dir, variant, status="evaluation_pending", error=str(error), recoverable_checkpoint=best_info)
            raise
        result, artifacts = write_evaluation(run_dir / "evaluation", data, test_rows, scores, variant, config.seed,
                                             best_info["id"], config.threshold, {**inference, "device": str(device)})
        run_metrics = {"variant": variant, "seed": config.seed, "best_epoch": state["cursor"]["best_epoch"],
                       "val_f1": state["cursor"]["best_f1"], "test_n": result["n"], "test_positive_n": result["positive_n"],
                       **{key: result[key] for key in ("TP", "FP", "FN", "TN", "precision", "recall", "threshold")},
                       "F1": result["f1"], "AP": result["ap"], "train_seconds": cursor["train_seconds"],
                       "validation_seconds": cursor["validation_seconds"], "inference_seconds": inference["seconds"],
                       "train_transactions_per_second": cursor["train_n"] / max(cursor["train_seconds"], 1e-9),
                       "inference_transactions_per_second": inference["transactions_per_second"],
                       "peak_ram_bytes": max(cursor["peak_ram_bytes"], inference["peak_ram_bytes"]),
                       "peak_vram_bytes": max(cursor["peak_vram_bytes"], inference["peak_vram_bytes"] or 0)}
        write_csv(run_dir / "run_metrics.csv", tuple(run_metrics), [run_metrics])
        artifacts["run_metrics"] = {"path": "run_metrics.csv", **file_fingerprint(run_dir / "run_metrics.csv")}
        artifacts["runtime"] = {"path": "runtime.json", **file_fingerprint(runtime_path)}
        status = "complete" if cursor.get("early_stopped") or cursor["epoch"] == config.epochs else "inference_only"
        write_json(manifest_path, {**identity, "run_id": entry["run_id"], "plan_id": plan["plan_id"],
                   "status": status, "early_stopped": cursor.get("early_stopped", False),
                   "epochs_completed": cursor["epoch"],
                   "mode": plan["mode"], "split": data.split_info, "metrics": run_metrics, "artifacts": artifacts,
                   "model": {"parameters": sum(parameter.numel() for parameter in model.parameters()),
                             "configuration": config.model_options()}, "runtime": runtime,
                   "checkpoints": {kind: store.latest(kind) for kind in ("last", "best", "final")}})
        _set_entry(plan_dir, variant, status=status)


def _validation_path(args):
    if args.validation_ids is not None or args.b5_dir is None or args.smoke:
        return args.validation_ids
    manifest = read_json(args.b5_dir / "run_manifest.json")
    plan_id = manifest.get("plan_id")
    if not plan_id and manifest.get("run_id", "").endswith("-B5"):
        plan_id = manifest["run_id"].removesuffix("-B5")
    if plan_id:
        directory = args.b5_dir.parent.parent / "experiments" / plan_id
        for name in ("validation_ids.parquet", "val_ids.parquet"):
            if (directory / name).is_file():
                return directory / name
    return None


def run(args):
    root = args.drive_root.resolve()
    args.cache_root = args.cache_root.resolve()
    config, runtime_cfg, upstream, overrides = load_config(args.config, smoke=args.smoke)
    diagnostic = diagnose(args.cache_root, args.device, require_extensions=args.require_extensions or runtime_cfg["require_extensions"])
    diagnostic["drive"] = probe_drive(root)
    _print(diagnostic)
    prepare_started = time.monotonic()
    if args.smoke:
        csv_path, shared = _smoke_source(args.cache_root / "fixture")
    else:
        csv_path, shared = args.data_path, args.shared_dir
        if not csv_path or not shared:
            raise ValueError("Full mode requires --data-path and --shared-dir")
    raw_sha = sha256_file(csv_path)
    data = prepare_dataset(csv_path, args.cache_root / "arrays", expected_sha256=args.sha256 or raw_sha, shared_dir=shared,
                           mv_path=args.mv_path, require_mv=True, time_dim=config.time_dim,
                           dataset_dir=root / ("smoke/datasets" if args.smoke else "datasets") / raw_sha)
    validation = val_rows(data, config, shared, _validation_path(args))
    test_rows = data.indices("test")
    plan_dir, plan = _make_plan(root, data, config, data.edge_id[validation], upstream, overrides)
    _print({"plan_id": plan["plan_id"], "split": data.split_info, "variants": config.variants,
            "preparation_seconds": time.monotonic() - prepare_started,
            "epoch_budget": config.epochs, "validation_transactions": len(validation), "test_transactions": len(test_rows)})
    population = test_population(data, test_rows)
    _summarize(root, plan_dir, args.b5_dir, population)
    for entry in plan["runs"]:
        if args.variant and entry["variant"] not in args.variant:
            continue
        _run_variant(root, plan_dir, plan, entry, data, validation, test_rows, config, args, runtime_cfg, diagnostic)
        _summarize(root, plan_dir, args.b5_dir, population)
    return _summarize(root, plan_dir, args.b5_dir, population)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate the FraudGT Small-HI Part 2 experiment.")
    parser.add_argument("--mode", choices=("train", "inference", "summarize", "diagnose"), default="train")
    parser.add_argument("--smoke", action="store_true", help="Use a deterministic synthetic fixture and reduced epochs.")
    parser.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/FraudGT"))
    parser.add_argument("--cache-root", type=Path, default=Path(".fraudgt-cache"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--shared-dir", type=Path, help="Part 1 split, validation IDs, and M/V schema and features.")
    parser.add_argument("--mv-path", type=Path, help="Override shared-dir/features.parquet.")
    parser.add_argument("--validation-ids", type=Path, help="Part 1 validation_ids.parquet if stored separately.")
    parser.add_argument("--b5-dir", type=Path, help="Part 1's completed B5 run directory.")
    parser.add_argument("--sha256", help="Expected SHA-256 of the original CSV.")
    parser.add_argument("--variant", action="append", choices=("T", "MVT"))
    parser.add_argument("--plan-id", help="Existing plan ID for summarize mode.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--max-workers", type=int, help="Legacy option. Part 2 uses 8 workers.")
    parser.add_argument("--no-profile", action="store_true", help="Skip runtime profiling.")
    parser.add_argument("--require-extensions", action="store_true", help="Require verified PyG/scatter/sparse operators.")
    args = parser.parse_args(argv)
    if args.mode == "summarize":
        if not args.plan_id:
            parser.error("--mode summarize requires --plan-id")
        plan_root = args.drive_root / ("smoke/experiments" if args.smoke else "experiments")
        result = _summarize(args.drive_root, plan_root / args.plan_id, args.b5_dir)
    elif args.mode == "diagnose":
        result = diagnose(args.cache_root, args.device, require_extensions=args.require_extensions)
        result["drive"] = probe_drive(args.drive_root)
    else:
        result = run(args)
    _print(result)
    return 0
