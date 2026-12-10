from argparse import ArgumentParser
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from .config import load_config
from .data import CONTEXT_POLICY, TYPE_NAMES, prepare_data
from .evaluation import evaluate_split, score_batch, verify_split
from .model import MultiFraudGT
from .runtime import BatchStream, Runtime, choose_runtime, diagnostics
from .sampling import GraphSampler
from .storage import CheckpointStore, append_jsonl, file_record, read_json, verified_copy, verify_file, write_complete, write_json
from .training import load_modules, train_stage, type_support


OFFICIAL_COMMIT = "f88db9dc003a6f521a90631c4741541686043119"
KAGGLE_DATASET = "berkanoztas/synthetic-transaction-monitoring-dataset-aml"
RUN_VERSION = 2
DATA_FILES = ("dataset_manifest.json", "split_manifest.json", "type_schema.json", "context_features.json",
              "splits/train.parquet", "splits/val.parquet", "splits/test.parquet")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _implementation():
    files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return _digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files})


def _dataset_path(args, run):
    if args.csv is not None:
        return args.csv.resolve()
    if run.get("csv_path"):
        original = Path(run["csv_path"])
        if original.is_file():
            return original
    if args.download or run.get("download"):
        import kagglehub

        version = args.kaggle_version or run.get("kaggle_version")
        locator = f"{KAGGLE_DATASET}/versions/{version}" if version else KAGGLE_DATASET
        directory = Path(kagglehub.dataset_download(locator))
        matches = list(directory.rglob("SAML-D.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one SAML-D.csv in {directory}")
        if version is None and directory.parent.name == "versions" and directory.name.isdecimal():
            args.kaggle_version = int(directory.name)
        return matches[0]
    raise FileNotFoundError("Specify --csv or --download to locate SAML-D.csv")


def _stage_csv(source, cache):
    stat = source.stat()
    descriptor = dict(path=str(source), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    local = cache / "sources" / _digest(descriptor) / "SAML-D.csv"
    if local.is_file() and local.stat().st_size == stat.st_size:
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(f".{uuid4().hex}.csv")
    try:
        shutil.copyfile(source, temporary)
        latest = source.stat()
        if latest.st_mtime_ns != stat.st_mtime_ns or latest.st_size != stat.st_size or temporary.stat().st_size != stat.st_size:
            raise OSError(f"The source CSV changed while it was copied: {source}")
        temporary.replace(local)
    finally:
        temporary.unlink(missing_ok=True)
    return local


def _settings(args, run):
    config = load_config(args.config, run.get("config"), profile=args.profile, device=args.device,
                         precision=args.precision, workers=args.workers, source_timezone=args.source_timezone,
                         seed=args.seed, sampling_backend=args.sampling_backend)
    stable = config.as_dict()
    for name in ("device", "precision", "workers"):
        stable.pop(name)
    if run and run["config_sha256"] != _digest(stable):
        raise ValueError("Run settings changed. Resume with the original settings or choose a new run ID.")
    return config, _digest(stable)


def _prepare(args, run, config, cache, run_dir):
    source = _dataset_path(args, run)
    version = args.kaggle_version or run.get("kaggle_version")
    print(f"Preparing source {source}", flush=True)
    data = prepare_data(_stage_csv(source, cache), cache / "data", None,
                        source_timezone=config.source_timezone, kaggle_version=version)
    identity = dict(dataset_sha256=data.dataset_manifest["csv_sha256"], split_sha256=data.split_manifest["split_sha256"],
                    config_sha256=run["config_sha256"], implementation_sha256=run["implementation_sha256"],
                    official_commit=OFFICIAL_COMMIT, context_policy=CONTEXT_POLICY,
                    context_features_sha256=file_record(data.cache_dir / "context_features.json", data.cache_dir)["sha256"],
                    snapshot_ids={name: meta["snapshot_id"] for name, meta in data.snapshot_features["snapshots"].items()})
    if run.get("identity") and identity != run["identity"]:
        raise ValueError("CSV, split, implementation or configuration differs from the run manifest")
    if not run.get("data_files"):
        records = {}
        for name in DATA_FILES:
            destination = run_dir / "data" / name
            verified_copy(data.cache_dir / name, destination)
            records[name] = file_record(destination, run_dir)
        run.update(identity=identity, data_files=records, csv_path=str(source), kaggle_version=version,
                   download=args.download or run.get("download", False))
        write_json(run_dir / "run.json", run)
    elif str(source) != run["csv_path"]:
        run["csv_path"] = str(source)
        write_json(run_dir / "run.json", run)
    print(f"CSV SHA-256 {identity['dataset_sha256']} | " + " | ".join(
        f"{split} {stop - start:,}" for split, (start, stop) in data.bounds.items()), flush=True)
    return data


def _runtime(args, run, config, data, environment, run_dir):
    locked = run.get("runtime")
    same_host = run.get("environment") == _host_key(environment)
    same_preferences = run.get("runtime_preferences") == [config.device, config.precision, config.workers]
    if locked and same_host and same_preferences and not args.rebenchmark:
        runtime = Runtime(**locked)
        runtime.activate()
        return runtime
    runtime, profile = choose_runtime(config, data, environment, locked=locked)
    append_jsonl(run_dir / "runtime_profiles.jsonl", profile)
    run.update(runtime=asdict(runtime), environment=_host_key(environment),
               runtime_preferences=[config.device, config.precision, config.workers])
    resolved = dict(config=config.as_dict(), runtime=asdict(runtime), reference_commit=OFFICIAL_COMMIT)
    with tempfile.TemporaryDirectory() as staging:
        local = Path(staging) / "config_resolved.yaml"
        local.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        verified_copy(local, run_dir / local.name)
    write_json(run_dir / "run.json", run)
    print(json.dumps(dict(runtime=asdict(runtime), estimates=profile["estimates"], failures=profile["failures"]),
                     ensure_ascii=False), flush=True)
    return runtime


def _host_key(environment):
    return dict(python=environment["python"], platform=environment["platform"],
                packages=environment["packages"], torch_cuda_build=environment["torch_cuda_build"],
                cpu_budget=environment["cpu_budget"], cuda=[gpu["name"] for gpu in environment["cuda"]])


def _inference_runtime(run, config, environment, *, verify_only=False):
    locked = Runtime(**run["runtime"])
    if verify_only:
        return replace(locked, device="cpu", precision="fp32", workers=0)
    requested = locked.device if config.device == "auto" else config.device
    if requested == "cuda":
        requested = "cuda:0"
    if requested != "cpu" and int(requested.split(":")[1]) >= len(environment["cuda"]):
        print(f"{requested} is unavailable. Using CPU/FP32 with the saved logical batch size.", flush=True)
        requested = "cpu"
    precision = locked.precision
    if (requested == "cpu" or requested != locked.device or run["environment"] != _host_key(environment)
            or config.precision == "fp32"):
        precision = "fp32"
    if config.precision in {"bf16", "fp16"} and precision != config.precision:
        print(f"Using {precision} for scoring. The run's benchmark did not validate the requested {config.precision} on this device.",
              flush=True)
    worker_limit = max(0, int(environment["cpu_budget"]) - 1)
    workers = locked.workers if config.workers == "auto" else config.workers
    workers = min(workers, worker_limit)
    if environment["shm_available"] is not None and environment["shm_available"] < workers * locked.prefetch * (32 << 20):
        workers = 0
    return replace(locked, device=requested, precision=precision, workers=workers,
                   threads=max(1, min(8, int(environment["cpu_budget"]) - workers)))


def _store(run_dir, run, runtime, stage, cache, parent=None):
    identity = dict(run["identity"], backend=runtime.backend, batch_size=runtime.batch_size,
                    eval_batch_size=runtime.eval_batch_size)
    if parent is not None:
        identity["parent_binary_sha256"] = parent["sha256"]
    return CheckpointStore(run_dir, stage, identity, local_root=cache)


def _load_best(store):
    state, manifest = store.load("best")
    if manifest != read_json(store.directory / "complete.json"):
        raise ValueError(f"{store.stage} best does not match the completed checkpoint")
    return state["modules"], manifest


def _write_model(run_dir, data, run, config, runtime, cache):
    model_dir = run_dir / "model"
    model_manifest = model_dir / "inference_manifest.json"
    binary, binary_record = _load_best(_store(run_dir, run, runtime, "binary", cache))
    head_two, type_record = _load_best(_store(run_dir, run, runtime, "typology", cache, binary_record))
    parents = {"binary": binary_record, "typology": type_record}
    if model_manifest.exists():
        manifest = read_json(model_manifest)
        if manifest["parents"] != parents:
            raise ValueError("Saved inference bundle does not match the selected checkpoints")
        verify_file(run_dir, manifest["weights"])
        return manifest
    with tempfile.TemporaryDirectory(dir=cache) as workspace:
        path = Path(workspace) / "inference.pt"
        torch.save(dict(binary, **head_two), path)
        verified_copy(path, model_dir / path.name)
    weights = file_record(model_dir / "inference.pt", run_dir)
    support, class_weights = type_support(data)
    manifest = dict(model_version=weights["sha256"], weights=weights, parents=parents, data=run["data_files"],
                    identity=run["identity"], type_names=list(TYPE_NAMES), type_mask=support.tolist(),
                    train_type_counts=data.split_manifest["splits"]["train"]["type_counts"],
                    type_class_weights=class_weights.tolist(),
                    context_policy=CONTEXT_POLICY, source_timezone=config.source_timezone,
                    model_selection_end_exclusive_epoch_seconds=data.split_manifest["boundary_epoch_seconds"][1],
                    observed_history=dict(dataset_sha256=run["identity"]["dataset_sha256"],
                                          dataset_manifest=run["data_files"]["dataset_manifest.json"],
                                          context_features=run["data_files"]["context_features.json"]),
                    binary_threshold=config.binary_threshold, fanout=list(config.fanout), seed=config.seed,
                    eval_batch_size=runtime.eval_batch_size, backend=runtime.backend)
    write_json(model_manifest, manifest)
    return manifest


def _open_model(run_dir, run, runtime):
    manifest = read_json(run_dir / "model/inference_manifest.json")
    if (manifest["identity"] != run["identity"] or manifest["type_names"] != list(TYPE_NAMES)
            or manifest["data"] != run["data_files"]
            or manifest.get("context_policy") != CONTEXT_POLICY):
        raise ValueError("Inference bundle identity or type schema mismatch")
    model = MultiFraudGT().to(runtime.device)
    state = torch.load(verify_file(run_dir, manifest["weights"]), map_location="cpu", weights_only=True)
    if set(state) != {"encoder", "binary_head", "type_head"}:
        raise ValueError("Unexpected inference weights contract")
    load_modules(model, state)
    return model.eval(), manifest


def _scorer(model, manifest, runtime, config, data, split, *, labels, run_dir):
    snapshot = data.snapshot("test" if split == "predict" else split)
    stream = BatchStream(snapshot, config.fanout, runtime)
    sampler = GraphSampler(snapshot, config.fanout, backend=runtime.backend)
    execution_size = runtime.inference_size

    def score_graph(batch, positions, batch_id):
        with runtime.autocast():
            return score_batch(model, runtime.transfer(batch), data, positions, model_version=manifest["model_version"],
                               snapshot_id=snapshot.snapshot_id, sample_batch_id=batch_id, split=split,
                               threshold=manifest["binary_threshold"], type_names=TYPE_NAMES,
                               type_mask=manifest["type_mask"], with_labels=labels)

    def score_with_retry(batch, positions, batch_id):
        nonlocal execution_size
        if len(positions) <= execution_size:
            try:
                return [score_graph(batch, positions, batch_id)]
            except torch.cuda.OutOfMemoryError:
                if len(positions) == 1:
                    raise
                execution_size = max(1, len(positions) // 2)
            torch.cuda.empty_cache()
            append_jsonl(run_dir / "logs/events.jsonl", dict(event="scoring_oom_retry", split=split,
                                                             execution_batch_size=execution_size))
        blocks = []
        offset = 0
        while offset < len(positions):
            part = positions[offset:offset + execution_size]
            blocks.extend(score_with_retry(sampler.sample(part, config.seed), part, batch_id))
            offset += len(part)
        return blocks

    def score(requests):
        parts = [[positions[start:start + execution_size] for start in range(0, len(positions), execution_size)]
                 for positions, _ in requests]
        batches = iter(stream([(part, config.seed) for group in parts for part in group]))
        for (positions, index), group in zip(requests, parts, strict=True):
            batch_hash = hashlib.sha256(np.asarray(positions, dtype="<i8").tobytes()).hexdigest()[:16]
            batch_id = f"{split}:{index}:{batch_hash}"
            outputs = [table for part in group for table in score_with_retry(next(batches), part, batch_id)]
            yield outputs[0] if len(outputs) == 1 else pa.concat_tables(outputs)
        next(batches, None)
    return score


def _evaluation_dir(run_dir, evaluation_id):
    return run_dir / "evaluation" if evaluation_id is None else run_dir / "evaluation_revisions" / evaluation_id


def _run_evaluation(run_dir, evaluation_id, data, manifest, model, runtime, config):
    directory = _evaluation_dir(run_dir, evaluation_id)
    results = {}
    for split in ("val", "test"):
        _, result = evaluate_split(directory, data, split, None,
                                   score_shard=_scorer(model, manifest, runtime, config, data, split, labels=True, run_dir=run_dir),
                                   batch_size=runtime.eval_batch_size, model_version=manifest["model_version"],
                                   sampling_identity={"backend": runtime.backend, "fanout": list(config.fanout),
                                                      "seed": config.seed, "sampling_round": 0,
                                                      "precision": runtime.precision, "device_type": runtime.device.split(":")[0]},
                                   type_names=TYPE_NAMES, threshold=config.binary_threshold,
                                   shard_batches=config.evaluation_shard_batches)
        results[split] = result["coverage"]
    write_json(directory / "evaluation_manifest.json", dict(model_version=manifest["model_version"], coverage=results,
                                                             splits={name: file_record(directory / f"{name}_manifest.json", run_dir)
                                                                     for name in ("val", "test")}))


def _verify_run(run_dir, evaluation_id, run, data, manifest):
    directory = _evaluation_dir(run_dir, evaluation_id)
    aggregate = read_json(directory / "evaluation_manifest.json")
    if aggregate["model_version"] != manifest["model_version"]:
        raise ValueError("Evaluation model version does not match inference")
    files = {name: run_dir / record["path"] for name, record in run["data_files"].items()}
    for name, path in files.items():
        verify_file(run_dir, run["data_files"][name])
        if name.endswith(".parquet"):
            split = path.stem
            first, last = data.bounds[split]
            parquet = pq.ParquetFile(path)
            required = {"transaction_id", "source_row", "event_time", "split"}
            if parquet.metadata.num_rows != last - first or not required.issubset(parquet.schema.names):
                raise ValueError(f"Split count or schema mismatch for {path}")
    loaded_model = torch.load(verify_file(run_dir, manifest["weights"]), map_location="cpu", weights_only=True)
    if manifest["parents"]["typology"]["identity"]["parent_binary_sha256"] != manifest["parents"]["binary"]["sha256"]:
        raise ValueError("Typology is not derived from the published binary checkpoint")
    for stage, checkpoint in manifest["parents"].items():
        files[f"best_{stage}"] = verify_file(run_dir, checkpoint["file"])
        maps = torch.load(files[f"best_{stage}"], map_location="cpu", weights_only=False)["modules"]
        for name, state in maps.items():
            if set(state) != set(loaded_model[name]) or any(not torch.equal(value, loaded_model[name][key])
                                                           for key, value in state.items()):
                raise ValueError(f"Inference weights do not match the verified {stage} checkpoint")
        marker = run_dir / "checkpoints" / stage / "complete.json"
        if read_json(marker) != checkpoint:
            raise ValueError(f"Stage marker does not match best {stage}")
        files[f"{stage}_complete"] = marker
    files.update(inference=verify_file(run_dir, manifest["weights"]),
                 inference_manifest=run_dir / "model/inference_manifest.json",
                 config=run_dir / "config_resolved.yaml", evaluation_manifest=directory / "evaluation_manifest.json")
    for split in ("val", "test"):
        result = verify_split(directory, data, split)
        if aggregate["coverage"][split] != result["coverage"]:
            raise ValueError(f"Aggregate coverage mismatch for {split}")
        files[f"{split}_manifest"] = verify_file(run_dir, aggregate["splits"][split])
        files[f"{split}_metrics"] = verify_file(directory, result["metrics"])
        for index, part in enumerate(result["parts"]):
            files[f"{split}_part_{index}"] = directory / part["file"]["path"]
    records = {name: file_record(path, run_dir) for name, path in files.items()}
    complete = write_complete(run_dir, records, details={"model_version": manifest["model_version"], "evaluation_id": evaluation_id,
                                                         "coverage": aggregate["coverage"]})
    print(f"Verified {complete}", flush=True)


def _predict(args, run_dir, model, manifest, data, runtime, config, cache):
    split = "predict" if args.predict_csv is not None else args.split
    ids = list(args.id or [])
    if args.ids_file:
        ids.extend(line.strip() for line in args.ids_file.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    if args.row:
        ids.extend(f"TX_{data.dataset_manifest['csv_sha256']}_{number:09d}" for number in args.row)
    if len(set(ids)) != len(ids):
        raise ValueError("Prediction target IDs must be distinct")
    if split == "predict":
        available = data.prediction_positions
        available = available[np.argsort(data.source_row[available], kind="stable")]
        positions = data.positions_for_ids(ids) if ids else available
        if ids and not np.isin(positions, available).all():
            raise ValueError("A prediction target ID is outside --predict-csv")
        minimum = manifest["model_selection_end_exclusive_epoch_seconds"]
        if np.any(data.event_time[positions] < minimum):
            raise ValueError("New prediction targets must occur on or after the end of the model selection window")
    else:
        begin, end = data.bounds[split]
        positions = data.positions_for_ids(ids) if ids else np.arange(begin, end, dtype=np.int64)
        if np.any((positions < begin) | (positions >= end)):
            raise ValueError("Prediction targets must belong to --split")
    if len(positions) == 0:
        raise ValueError("No prediction targets in the requested split")
    size = runtime.eval_batch_size
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = args.output or run_dir / "predictions" / f"{split}-{stamp}-{uuid4().hex[:8]}.parquet"
    if destination.exists():
        raise FileExistsError(f"Prediction file already exists: {destination}")
    score = _scorer(model, manifest, runtime, config, data, split, labels=False, run_dir=run_dir)
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        local = Path(staging) / "predictions.parquet"
        writer = None
        try:
            block_size = size * config.evaluation_shard_batches
            for offset in range(0, len(positions), block_size):
                requests = [(positions[index:min(index + size, len(positions))], index // size)
                            for index in range(offset, min(offset + block_size, len(positions)), size)]
                for table in score(requests):
                    if writer is None:
                        writer = pq.ParquetWriter(local, table.schema, compression="zstd")
                    writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        record = verified_copy(local, destination)
    if pq.ParquetFile(destination).metadata.num_rows != len(positions):
        raise ValueError("Saved predictions did not contain all requested targets")
    snapshot = data.snapshot("test" if split == "predict" else split)
    write_json(destination.with_suffix(".manifest.json"), dict(file=record, rows=len(positions),
               model_version=manifest["model_version"], snapshot_id=snapshot.snapshot_id,
               snapshot_end_epoch_seconds=int(snapshot.context_end), context_policy=manifest["context_policy"],
               source_sha256=data.dataset_manifest["csv_sha256"], seed=config.seed, fanout=list(config.fanout),
               history_sha256=data.dataset_manifest.get("history_sha256"), sampling_round=0,
               backend=runtime.backend, batch_size=size, precision=runtime.precision,
               target_order="input_ids" if ids else ("source_row" if split == "predict" else "chronological")))
    print(f"Verified {len(positions):,} predictions in {destination}", flush=True)


def _args(argv):
    parser = ArgumentParser(description="Train and run Multi-FraudGT on SAML-D")
    parser.add_argument("--mode", choices=["new", "resume", "evaluate", "predict", "diagnose"], default="new")
    parser.add_argument("--phase", choices=["all", "prepare", "benchmark", "binary", "typology", "evaluate", "verify"], default="all")
    parser.add_argument("--run-id")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--kaggle-version", type=int)
    parser.add_argument("--drive-root", type=Path, default=Path("."))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=["reference", "adaptive"])
    parser.add_argument("--device")
    parser.add_argument("--precision")
    parser.add_argument("--workers", type=lambda value: value if value == "auto" else int(value))
    parser.add_argument("--source-timezone")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sampling-backend", choices=["auto", "numpy"])
    parser.add_argument("--rebenchmark", action="store_true")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--evaluation-id", help="Write a fresh evaluation plan when the scoring runtime changes")
    parser.add_argument("--id", action="append")
    parser.add_argument("--row", type=int, action="append")
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--predict-csv", type=Path, help="Predict new rows with the saved run's verified CSV as observed history")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interrupt-after-steps", type=int, help="Stop after a verified optimizer boundary for recovery tests")
    args = parser.parse_args(argv)
    if args.mode != "diagnose" and (args.run_id is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id)):
        parser.error("--run-id is required and must be a single safe directory name")
    if args.evaluation_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.evaluation_id):
        parser.error("--evaluation-id must be a single safe directory name")
    if args.interrupt_after_steps is not None and args.phase not in {"binary", "typology"}:
        parser.error("--interrupt-after-steps requires --phase binary or typology")
    if args.predict_csv is not None and args.mode != "predict":
        parser.error("--predict-csv requires --mode predict")
    return args


def main(argv=None):
    args = _args(argv)
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    root = args.drive_root.resolve()
    environment = diagnostics(cache, root)
    if args.mode == "diagnose":
        print(json.dumps(environment, ensure_ascii=False, indent=2))
        return
    run_dir = root / "runs" / args.run_id
    manifest_path = run_dir / "run.json"
    if args.mode == "new":
        config, settings_hash = _settings(args, {})
        if args.csv is None and not args.download:
            raise ValueError("New runs require --csv or --download")
        run_dir.mkdir(parents=True, exist_ok=False)
        run = dict(version=RUN_VERSION, context_policy=CONTEXT_POLICY, run_id=args.run_id,
                   config=config.as_dict(), config_sha256=settings_hash,
                   implementation_sha256=_implementation(), csv_path=str(args.csv.resolve()) if args.csv else None,
                   download=args.download, kaggle_version=args.kaggle_version)
        write_json(manifest_path, run)
    else:
        run = read_json(manifest_path)
        if run.get("version") != RUN_VERSION or run.get("context_policy") != CONTEXT_POLICY:
            raise ValueError("Run uses an incompatible context policy. Start a new run with this version.")
        config, _ = _settings(args, run)
        if _implementation() != run["implementation_sha256"]:
            raise ValueError("The implementation differs from the code recorded for this run")
    if args.mode == "predict" and args.predict_csv is not None:
        features = read_json(verify_file(run_dir, run["data_files"]["context_features.json"]))
        source = _stage_csv(_dataset_path(args, run), cache)
        data = prepare_data(_stage_csv(args.predict_csv.resolve(), cache), cache / "data", None,
                            source_timezone=config.source_timezone, require_labels=False,
                            history_csv_path=source, expected_history_sha256=run["identity"]["dataset_sha256"],
                            feature_time_origin=features["time_origin_epoch_seconds"])
    else:
        data = _prepare(args, run, config, cache, run_dir)
    if args.phase == "prepare":
        return
    if args.mode in {"evaluate", "predict"} and args.phase not in {"prepare", "benchmark"}:
        runtime = _inference_runtime(run, config, environment, verify_only=args.phase == "verify")
        runtime.activate()
        if args.phase != "verify":
            append_jsonl(run_dir / "runtime_profiles.jsonl",
                         dict(mode=args.mode, selected=asdict(runtime), runtime_diagnostics=environment))
    else:
        runtime = _runtime(args, run, config, data, environment, run_dir)
    if args.phase == "benchmark":
        return
    if args.mode in {"new", "resume"} and args.phase in {"all", "binary", "typology"}:
        binary_store = _store(run_dir, run, runtime, "binary", cache)
        if args.phase in {"all", "binary"}:
            train_stage("binary", data, runtime, config, binary_store, interrupt_after_steps=args.interrupt_after_steps)
        if args.phase == "binary":
            return
        binary, binary_record = _load_best(binary_store)
        type_store = _store(run_dir, run, runtime, "typology", cache, binary_record)
        train_stage("typology", data, runtime, config, type_store, parent=binary, interrupt_after_steps=args.interrupt_after_steps)
        _write_model(run_dir, data, run, config, runtime, cache)
        if args.phase == "typology":
            return
    model, inference = _open_model(run_dir, run, runtime)
    if args.mode == "predict":
        _predict(args, run_dir, model, inference, data, runtime, config, cache)
        return
    marker = run_dir / "COMPLETE.json"
    already_complete = args.mode == "resume" and marker.is_file() and (
        read_json(marker)["details"].get("evaluation_id") == args.evaluation_id)
    if args.phase != "verify" and not already_complete:
        _run_evaluation(run_dir, args.evaluation_id, data, inference, model, runtime, config)
    if args.phase != "evaluate":
        _verify_run(run_dir, args.evaluation_id, run, data, inference)


if __name__ == "__main__":
    main()
