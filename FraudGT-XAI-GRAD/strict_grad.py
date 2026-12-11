"""Attach previous GRAD mathematics to the supplied two-relation strict model.

The original notebook source is never edited. Full prediction shards are reused,
not retrained. Each sampled original transaction has one mask shared by both
directions, duplicate occurrences, all heads and both encoder layers.
"""
from contextlib import contextmanager
from functools import lru_cache
import argparse
import ast
import base64
import csv
import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
import textwrap
import time
from types import MethodType
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from torch_geometric.explain.algorithm.utils import set_masks, clear_masks

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"source/src"
sys.path.insert(0, str(SOURCE))
from multi_fraudgt.cli import _implementation
from multi_fraudgt.data import PreparedData, prepare_data, file_sha256
from multi_fraudgt.model import MultiFraudGT, SparseNodeTransformer
from multi_fraudgt.sampling import GraphSampler
from multi_fraudgt.training import load_modules

LEGACY = ROOT/"vendor/explain_message.py"
spec = importlib.util.spec_from_file_location("verified_legacy_attention", LEGACY)
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_source(notebook):
    """Extract the notebook's literal archive, without executing its cells."""
    document = read(notebook)
    candidates = []
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_ARCHIVE" for t in node.targets):
                candidates.append(ast.literal_eval(node.value))
    assert len(candidates) == 1
    payload = base64.b64decode(candidates[0])
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            if name.endswith("/"):
                continue
            destination = (ROOT/"source"/name).resolve()
            assert destination.is_relative_to((ROOT/"source").resolve())
            value = archive.read(name)
            if destination.exists():
                assert destination.read_bytes() == value
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(value)
    return hashlib.sha256(payload).hexdigest()


def prepare(csv_path):
    run = read(ROOT/"bundle/run.json")
    assert _implementation() == run["implementation_sha256"], "노트북 코드가 가중치와 다릅니다"
    print("새 모델의 원본 전처리 캐시 확인/구성 중", flush=True)
    data = prepare_data(csv_path, ROOT/"cache", source_timezone="UTC")
    assert data.snapshot_features == read(ROOT/"bundle/data/context_features.json"), "전처리 인덱스·특징이 학습 때와 다릅니다"
    expected = read(ROOT/"bundle/data/split_manifest.json")
    for split, entry in expected["splits"].items():
        actual = data.split_manifest["splits"][split]
        for key in ("position_start", "position_stop", "row_count", "positive_count", "negative_count"):
            assert actual[key] == entry[key]
    save(ROOT/"prepared_cache.json", dict(path=str(data.cache_dir), implementation_sha256=_implementation()))
    return data


def opened_data():
    metadata = read(ROOT/"prepared_cache.json")
    assert metadata["implementation_sha256"] == _implementation()
    data = PreparedData(metadata["path"])
    assert data.snapshot_features == read(ROOT/"bundle/data/context_features.json")
    return data


def model_and_manifest(device):
    manifest = read(ROOT/"bundle/model/inference_manifest.json")
    assert _implementation() == manifest["identity"]["implementation_sha256"]
    weights = ROOT/"bundle"/manifest["weights"]["path"]
    assert file_sha256(weights) == manifest["weights"]["sha256"]
    model = MultiFraudGT().to(device)
    load_modules(model, torch.load(weights, map_location=device, weights_only=True))
    return model.eval().requires_grad_(False), manifest


def attach(model):
    # Keep every original forward operation except its final incoming aggregation.
    # Replace that operation with the exact previous ExplainableAttentionSum.
    original = textwrap.dedent(inspect.getsource(SparseNodeTransformer.forward))
    start = original.index("    scatter_index =")
    stop = original.index("    projected_nodes =", start)
    replacement = (
        "    joined_index = torch.cat(indices, dim=1)\n"
        "    aggregated = self.grad_attention(joined_index, weighted_value.transpose(0, 1), "
        "weights.transpose(0, 1), len(nodes)).transpose(0, 1)\n"
    )
    namespace = dict(SparseNodeTransformer.forward.__globals__)
    exec(compile(original[:start]+replacement+original[stop:], "<legacy-attention-adapter>", "exec"), namespace)
    for layer in model.encoder.layers:
        if not hasattr(layer, "grad_attention"):
            layer.grad_attention = legacy.ExplainableAttentionSum()
            layer.forward = MethodType(namespace["forward"], layer)
    return model


def unique_mask_mapping(batch, device):
    occurrences = torch.cat(batch.edge_ids).numpy()
    keys, inverse = np.unique(occurrences, return_inverse=True)
    return keys, torch.as_tensor(inverse, device=device, dtype=torch.long)


@contextmanager
def masked(model, batch, masks):
    keys, mapping = unique_mask_mapping(batch, batch.x.device)
    assert len(masks) == len(keys)
    edge_index = torch.cat(batch.edge_index, dim=1)
    set_masks(model, masks[mapping], edge_index, apply_sigmoid=False)
    try:
        yield keys
    finally:
        clear_masks(model)


def logits(model, batch):
    return model.detect(model.encoder(batch))


def calculate(model, batch):
    assert len(batch.transaction_ids) == 1
    keys, _ = unique_mask_mapping(batch, batch.x.device)
    target = int(batch.edge_ids[0][int(batch.target_index[0])])
    with torch.no_grad():
        original = logits(model, batch)
    probe = torch.nn.Parameter(torch.ones(len(keys), device=batch.x.device))
    with masked(model, batch, probe):
        current = logits(model, batch)
        torch.testing.assert_close(current, original, atol=1e-4, rtol=1e-5)
        sign = torch.where(original >= 0, 1, -1)
        loss = F.softplus(-sign*current)
        gradient, = torch.autograd.grad(loss.sum(), probe)
    assert torch.isfinite(gradient).all()
    raw = gradient.detach().abs().double().cpu().numpy()
    candidates = keys != target
    return dict(logit=float(original.item()), score=float(original.sigmoid().item()),
                keys=keys[candidates], raw=raw[candidates], mask_keys=keys,
                target=target, signed_gradient=gradient.detach().double().cpu().numpy())


def saved_test(manifest, alerts_only=True):
    descriptor = read(ROOT/"bundle/evaluation/test_manifest.json")
    assert descriptor["plan"]["model_version"] == manifest["model_version"]
    results, count, previous_end = [], 0, 0
    for entry in descriptor["parts"]:
        first, last = entry["range"]
        assert first == previous_end and last-first == entry["rows"]
        previous_end = last
        path = ROOT/"bundle/evaluation"/entry["file"]["path"]
        assert file_sha256(path) == entry["file"]["sha256"]
        table = pq.read_table(path)
        assert len(table) == entry["rows"]
        count += len(table)
        alert = table["is_alert"].to_numpy()
        scores = table["fraud_score"].to_numpy()
        assert np.array_equal(alert, scores > manifest["binary_threshold"])
        if alerts_only:
            table = table.filter(table["is_alert"])
        results.extend(table.to_pylist())
    assert count == descriptor["coverage"]["expected"] == 1425728
    assert len({row["transaction_id"] for row in results}) == len(results)
    return results


def identity(manifest):
    return dict(model_sha256=manifest["weights"]["sha256"], implementation_sha256=_implementation(),
                context_features_sha256=manifest["identity"]["context_features_sha256"],
                legacy_adapter_sha256=file_sha256(LEGACY), wrapper_sha256=file_sha256(Path(__file__)),
                method="GRAD", mask_mode="previous attention mask with incoming renormalization",
                mask_sharing="original transaction, both relations, duplicates, heads, layers",
                target_mask_fixed=False, target_excluded_from_output=True,
                gradient_target="absolute gradient of softplus(-predicted_sign * logit) at all-one masks",
                precision="fp32; saved prediction comparison additionally uses original bf16",
                normalization="per-target maximum absolute context gradient")


def external(row):
    return f"TX_SAML_D_V1_{int(row):010d}"


@lru_cache(maxsize=1)
def account_lookup(cache_path):
    accounts = pq.read_table(Path(cache_path)/"accounts.parquet")
    assert accounts.num_columns == 2
    return dict(zip(accounts.column(0).to_pylist(), accounts.column(1).to_pylist()))


def output(manifest, data, batch, result, archived, version):
    transaction = external(archived["source_row"])
    maximum = float(result["raw"].max()) if len(result["raw"]) else 0.
    importance = [dict(transaction_id=external(key), importance=float(value/maximum) if maximum else 0.)
                  for key, value in zip(result["keys"], result["raw"])]
    # Physical Parquet row order differs from remapped node IDs: join by ID.
    names = account_lookup(str(data.cache_dir))
    node_ids = batch.node_ids.numpy()
    graph = dict(graph_id="G_"+batch.target_context_ids[0], transaction_id=transaction, model_version=version,
                 preprocessing_version=manifest["identity"]["context_features_sha256"],
                 sampler=data.snapshot_features["sampler_version"], seed=manifest["seed"], hops=2,
                 lookback_days=None,  # native strict sampler has no fixed day window
                 edge_transaction_ids=[external(key) for key in result["mask_keys"]],
                 node_account_ids=[str(names[int(i)]) for i in node_ids])
    response = dict(transaction_id=transaction,
        explanation_id="EXP-"+hashlib.sha256(f"{transaction}\0{version}".encode()).hexdigest(),
        status="completed", method="GRAD", model_version=version, graph_snapshot=graph,
        edge_importance=importance, error=None)
    diagnostics = dict(identity=identity(manifest), archived_transaction_id=archived["transaction_id"],
        fraud_score_fp32=result["score"], fraud_score_saved=archived["fraud_score"],
        fraud_logit_fp32=result["logit"], fraud_logit_saved=archived["fraud_logit"],
        target_context_id=batch.target_context_ids[0], normalization_denominator=maximum,
        zero_context_gradient=maximum == 0, original_transaction_masks=len(result["mask_keys"]),
        relation_occurrences=[len(ids) for ids in batch.edge_ids],
        raw_edge_importance=[dict(transaction_id=external(key), importance=float(value))
                             for key, value in zip(result["keys"], result["raw"])])
    assert {edge["transaction_id"] for edge in importance} == set(graph["edge_transaction_ids"])-{transaction}
    assert all(0 <= edge["importance"] <= 1 for edge in importance)
    return response, diagnostics


def check(model, manifest, data, device):
    sampler = GraphSampler(data.snapshot("test"), manifest["fanout"], backend="numpy")
    alerts = saved_test(manifest)
    # Cover alerts across the complete period, plus normal targets near the boundary.
    selected = [alerts[int(i)] for i in np.linspace(0, len(alerts)-1, 12, dtype=int)]
    first = pq.read_table(ROOT/"bundle/evaluation/test"/"part-000000000-000008192.parquet")
    selected += first.slice(0, 4).to_pylist()
    import copy
    adapted = attach(copy.deepcopy(model))
    records = []
    for index, archived in enumerate(selected):
        position = data.positions_for_ids([archived["transaction_id"]])
        batch = sampler.sample(position, manifest["seed"], sampling_round=0)
        assert batch.target_context_ids[0] == archived["target_context_id"], "샘플링 그래프가 저장 결과와 다름"
        assert int(data.source_row[position[0]]) == archived["source_row"]
        current = batch.to(device)
        with torch.no_grad():
            reference_embedding = model.encoder(current)
            before = model.detect(reference_embedding)
            attached_embedding = adapted.encoder(current)
            after = adapted.detect(attached_embedding)
            torch.testing.assert_close(reference_embedding, attached_embedding, atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(before, after, atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(model.classify_type(reference_embedding), adapted.classify_type(attached_embedding), atol=1e-4, rtol=1e-5)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reproduced = logits(model, current)
        # bf16 source used different hardware; record tolerances, never silently call it bitwise equality.
        saved_error = abs(float(reproduced.item())-archived["fraud_logit"])
        assert saved_error <= .5, (archived["transaction_id"], saved_error)
        assert (float(reproduced.sigmoid().item()) > manifest["binary_threshold"]) == archived["is_alert"]
        result = calculate(adapted, current)
        finite_difference = None
        if index < 3 and len(result["raw"]):
            # A larger step verifies an observable derivative without rounding away saturated loss.
            best = int(result["keys"][np.argmax(result["raw"])])
            slot = int(np.flatnonzero(result["mask_keys"] == best)[0])
            eps = .01
            values = []
            with torch.no_grad():
                for delta in (-eps, eps):
                    mask = torch.ones(len(result["mask_keys"]), device=device); mask[slot] += delta
                    with masked(adapted, current, mask):
                        values.append(float(logits(adapted, current).item()))
            measured = (values[1]-values[0])/(2*eps)
            logit = result["logit"]
            sign = 1 if logit >= 0 else -1
            scale = -sign*float(torch.sigmoid(torch.tensor(-sign*logit, dtype=torch.float64)))
            analytical = result["signed_gradient"][slot]/scale if scale else 0.
            if scale and abs(analytical) > .001:
                np.testing.assert_allclose(measured, analytical, rtol=.15, atol=.003)
            finite_difference = dict(mask_transaction=external(best), logit_derivative_autograd=float(analytical), logit_derivative_finite_difference=measured)
        response, diagnostic = output(manifest, data, batch, result, archived, "fraudgt-two-head-v1")
        if index < 3:
            save(ROOT/"check_examples"/(response["transaction_id"]+".json"), response)
            save(ROOT/"check_examples"/(response["transaction_id"]+".diagnostics.json"), diagnostic)
        records.append(dict(transaction_id=response["transaction_id"], saved_logit_difference=saved_error,
                            unmasked_logit_difference=float(abs(before-after).max()),
                            context_edges=len(result["raw"]), max_raw_gradient=diagnostic["normalization_denominator"],
                            finite_difference=finite_difference))
        print(f"연결 검사 {index+1}/{len(selected)} 통과", flush=True)
    save(ROOT/"checks.json", dict(identity=identity(manifest), graph_context_ids_exact=True,
        both_heads_without_mask_equal=True, cases=records, alert_count=len(alerts),
        existing_test_predictions_reused=True, model_training_executed=False,
        api_contract_note="Native sampler has no fixed day window: graph_snapshot.lookback_days=null; existing API requires nullable lookback_days before import."))


def explain(model, manifest, data, device, version, output_name="explanations"):
    assert read(ROOT/"checks.json")["identity"] == identity(manifest), "check를 먼저 실행하세요"
    alerts = saved_test(manifest)
    sampler = GraphSampler(data.snapshot("test"), manifest["fanout"], backend="numpy")
    model = attach(model)
    folder = ROOT/output_name
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    for number, archived in enumerate(alerts, 1):
        transaction = external(archived["source_row"])
        destination = folder/"individual_json"/(transaction+".json")
        diagnostic_path = folder/"diagnostics"/(transaction+".json")
        if destination.exists() and diagnostic_path.exists():
            assert read(diagnostic_path)["identity"] == identity(manifest)
            assert read(destination)["model_version"] == version
        else:
            positions = data.positions_for_ids([archived["transaction_id"]])
            batch = sampler.sample(positions, manifest["seed"], sampling_round=0)
            assert batch.target_context_ids[0] == archived["target_context_id"]
            result = calculate(model, batch.to(device))
            assert result["score"] > manifest["binary_threshold"], "FP32 예측과 저장 경보가 불일치함"
            assert abs(result["score"]-archived["fraud_score"]) < .02
            response, diagnostic = output(manifest, data, batch, result, archived, version)
            save(destination, response); save(diagnostic_path, diagnostic)
        if number % 50 == 0 or number == len(alerts):
            print(f"GRAD {number:,}/{len(alerts):,}, {time.monotonic()-started:.0f}초", flush=True)
    csv_path = folder/"explanations.csv"
    with csv_path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["transaction_id", "model_version", "result_json"])
        writer.writeheader()
        for archived in alerts:
            transaction = external(archived["source_row"])
            response = read(folder/"individual_json"/(transaction+".json"))
            writer.writerow(dict(transaction_id=transaction, model_version=version,
                result_json=json.dumps(response, ensure_ascii=False, separators=(",", ":"))))
    csv_path.with_suffix(".tmp").replace(csv_path)
    save(folder/"complete.json", dict(identity=identity(manifest), model_version=version, explanations=len(alerts),
        database_upload_performed=False, api_contract_requires_nullable_lookback_days=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "explain", "run"])
    parser.add_argument("--csv", type=Path, default=ROOT.parent/"SAML-D.csv")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model-version", default="fraudgt-two-head-v1")
    parser.add_argument("--output-name", default="explanations", help="별도 결과 폴더: explanations-my-run 등")
    args = parser.parse_args()
    if not args.output_name.startswith("explanations") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.output_name):
        parser.error("output-name은 explanations로 시작하는 영문·숫자·하이픈·밑줄 폴더명이어야 합니다")
    if args.action == "prepare":
        prepare(args.csv).close()
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. fraudgt-original 환경을 확인하세요")
    device = torch.device(args.device)
    data = opened_data() if (ROOT/"prepared_cache.json").exists() else prepare(args.csv)
    model, manifest = model_and_manifest(device)
    try:
        if args.action in ("check", "run"):
            check(model, manifest, data, device)
        if args.action in ("explain", "run"):
            explain(model, manifest, data, device, args.model_version, args.output_name)
    finally:
        data.close()


if __name__ == "__main__":
    main()
