"""Train or evaluate a typology head using a completed Part 1 B5 run."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from typology import B5TwoHead, TYPE_NAMES, class_weights, metrics, read_types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part1-code"))
from fraudgt.cli import _code_provenance, _feature_config, _prepare
from fraudgt.config import DEFAULT_CONFIG, fingerprint, load_config
from fraudgt.features import build_features, feature_schema
from fraudgt.model import MultiFraudGT
from fraudgt.storage import CheckpointStore, atomic_path, file_record, read_json, write_json
from fraudgt.train import BatchSource, seed_all


def prepare(args):
    run = args.b5_run
    manifest = read_json(run / "run_manifest.json")
    if (manifest["status"] != "complete" or manifest["variant"] != "B5"
            or manifest["motif"] or manifest["vertex"] or manifest["mode"] != args.mode):
        raise ValueError("Expected a completed B5 run matching --mode")
    identity = manifest["identity"]
    cfg, _, _ = load_config(DEFAULT_CONFIG, args.mode)
    provenance = _code_provenance()
    feature_cfg = _feature_config(cfg)
    if (identity["source_sha256"] != provenance["sha256"]
            or identity["config_sha256"] != fingerprint(cfg)
            or identity["feature_schema_sha256"] != fingerprint(feature_schema(config=feature_cfg))):
        raise ValueError("Use the exact Part 1 source and config that trained B5")
    best = manifest["checkpoints"]["best"]
    store = CheckpointStore(run / "checkpoints", args.cache / "spool", identity)
    state, record = store.latest("best", expected_id=best["id"])
    if state is None or record != best:
        raise ValueError("B5 best checkpoint failed verification")
    b5 = MultiFraudGT(5)
    b5.load_state_dict(state["model"], strict=True)

    # Keep all Part 1 writes in a private cache, including regenerated split files.
    args.expected_sha256 = None
    ds, split, index, local, _, data_id = _prepare(
        args, cfg, args.cache / "metadata", args.cache, provenance)
    if data_id != identity["data_id"] or split.sha256 != identity["split_sha256"]:
        raise ValueError("B5 data or chronological split mismatch")
    tx = ds.transactions
    types = read_types(args.cache / "source" / ds.sha256 / args.data_path.name,
                       tx.edge_id, ds.labels)
    options = dict(motif=False, vertex=False, config=feature_cfg,
                   cache_dir=local / "features", data_id=data_id)
    source = BatchSource(tx, index, build_features(tx, index, **options), local=local,
                         feature_options=options, seed=cfg["seed"],
                         fanouts=tuple(cfg["train"]["neighbor_sizes"]))
    rows = {name: split.indices(name) for name in ("train", "val", "test")}
    for name in ("train", "val"):
        rows[name] = rows[name][ds.labels[rows[name]] == 1]
        if not len(rows[name]):
            raise ValueError(f"No {name} positives")
    weights = class_weights(types[rows["train"]])
    seed_all(cfg["seed"])
    model = B5TwoHead(b5, weights).to(args.device)
    parent = dict(run=manifest["run_id"], best_id=best["id"], sha256=best["sha256"],
                  data_id=data_id, split=split.sha256, types=list(TYPE_NAMES), seed=cfg["seed"])
    return model, source, rows, types, parent, manifest


def embed(model, source, rows, split, size):
    model.eval()
    device = model.weights.device
    parts = []
    for start in range(0, len(rows), size):
        part = rows[start:start+size]
        batch = source.collate(part, split)
        if not np.array_equal(batch.query_id.numpy(), source.loaded[0].edge_id[part]):
            raise ValueError("Query order mismatch")
        parts.append(model.embeddings(batch.to(device)).cpu())
    return torch.cat(parts).to(device)


def fit(model, source, rows, types, parent, path, args):
    # Frozen eval-mode B5 and deterministic per-edge sampling allow one encoding pass.
    x = embed(model, source, rows["train"], "train", args.microbatch)
    v = embed(model, source, rows["val"], "val", args.microbatch)
    y = torch.as_tensor(types[rows["train"]], device=args.device)
    optimizer = torch.optim.AdamW(model.type_head.parameters(), lr=0.001, weight_decay=1e-5)
    best, stale = -1., 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids in torch.randperm(len(x), device=args.device).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.classify(x[ids]), y[ids], weight=model.weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.type_head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model.classify(v).argmax(-1).cpu().numpy()
        score = metrics(types[rows["val"]], pred)["macro_f1_fixed"]
        print(f"Epoch {epoch} validation macro F1 {score:.6f}", flush=True)
        if score > best:
            best, stale = score, 0
            with atomic_path(path) as tmp:
                torch.save(dict(parent=parent, epoch=epoch, val_macro_f1=score,
                                weights=model.weights.cpu(), head=model.type_head.state_dict()), tmp)
        else:
            stale += 1
            if stale >= 5:
                break


def restore(model, path, parent):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["parent"] != parent or not torch.equal(state["weights"], model.weights.cpu()):
        raise ValueError("Typology checkpoint does not belong to this B5 run or label schema")
    model.type_head.load_state_dict(state["head"])
    model.eval()
    return state


@torch.no_grad()
def evaluate(model, source, test, types, manifest, args, out):
    # Preserve the verified Part 1 decisions exactly, even across different devices.
    path = args.b5_run / "evaluation/test_predictions.parquet"
    if file_record(path)["sha256"] != manifest["predictions"]["sha256"]:
        raise ValueError("Part 1 predictions checksum mismatch")
    table = pq.read_table(path, columns=["edge_id", "p_illicit", "y_pred", "y_true"])
    truth = types[test]
    positive = truth >= 0
    alerts = table["y_pred"].to_numpy().astype(bool)
    if (not np.array_equal(table["edge_id"].to_numpy(), source.loaded[0].edge_id[test])
            or not np.array_equal(table["y_true"].to_numpy(), positive)
            or not np.array_equal(alerts, table["p_illicit"].to_numpy() > 0.5)):
        raise ValueError("B5 test alignment or threshold mismatch")
    # True positives missed by the detector are scored for diagnostic metrics only.
    selected = np.flatnonzero(positive | alerts)
    pred = np.full(len(test), -1, dtype=np.int64)
    conf = np.full(len(test), -1., dtype=np.float32)
    if len(selected):
        x = embed(model, source, test[selected], "test", args.microbatch)
        confidence, ids = model.classify(x).softmax(-1).max(-1)
        pred[selected], conf[selected] = ids.cpu().numpy(), confidence.cpu().numpy()
    diagnostic = metrics(truth[positive], pred[positive])
    pred[~alerts], conf[~alerts] = -1, -1
    detected = positive & alerts
    results = dict(binary=manifest["test_metrics"], typology=diagnostic,
                   detected_positive_typology=metrics(truth[detected], pred[detected]),
                   end_to_end=metrics(truth, pred))
    table = table.append_column("type_id", pa.array(pred))
    table = table.append_column("type_name", pa.DictionaryArray.from_arrays(
        pa.array(pred, mask=~alerts), pa.array(TYPE_NAMES)))
    table = table.append_column("type_confidence", pa.array(conf))
    with atomic_path(out / "test_predictions.parquet") as tmp:
        pq.write_table(table, tmp)
    write_json(out / "test_metrics.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["train", "evaluate"])
    parser.add_argument("--b5-run", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".fraudgt-cache/part3"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--microbatch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.microbatch < 1 or args.epochs < 1:
        parser.error("microbatch and epochs must be positive")
    model, source, rows, types, parent, manifest = prepare(args)
    if Path(parent["run"]).name != parent["run"] or not parent["run"].endswith("-B5"):
        raise ValueError("Invalid B5 run ID")
    out = args.output / parent["run"]
    if out.resolve().is_relative_to(args.b5_run.resolve()):
        raise ValueError("Choose a Part 3 output directory outside the Part 1 run")
    path = out / "typology_best.pt"
    if args.operation == "train":
        fit(model, source, rows, types, parent, path, args)
    elif (out / "run_manifest.json").exists():
        if file_record(path) != read_json(out / "run_manifest.json")["head"]:
            raise ValueError("Typology checkpoint checksum mismatch")
    state = restore(model, path, parent)
    results = evaluate(model, source, rows["test"], types, manifest, args, out)
    write_json(out / "run_manifest.json", dict(
        parent=parent, head=file_record(path), epoch=state["epoch"],
        val_macro_f1=state["val_macro_f1"], weights=state["weights"].tolist(),
        predictions=file_record(out / "test_predictions.parquet")))
    print(out, "test end-to-end macro F1", results["end_to_end"]["macro_f1_fixed"])


if __name__ == "__main__":
    main()
