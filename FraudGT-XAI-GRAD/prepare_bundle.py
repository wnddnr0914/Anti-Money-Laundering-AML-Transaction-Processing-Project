"""Verify and stage supplied strict-model weights and saved Test predictions.

Does not execute supplied code, rerun inference, or manufacture an explainer.
Original model and graph-building source are required for the next step.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT/"input/model_bundle.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    args = parser.parse_args()
    bundle = ROOT/"bundle"
    with zipfile.ZipFile(args.zip) as archive:
        names = archive.namelist()
        roots = {name.split("/")[0] for name in names if "/" in name}
        assert len(roots) == 1
        prefix = roots.pop()+"/"
        load = lambda name: json.loads(archive.read(prefix+name))
        complete = load("COMPLETE.json")
        manifest = load("model/inference_manifest.json")
        test_manifest = load("evaluation/test_manifest.json")
        metrics = load("evaluation/test_metrics.json")
        files = {value["path"]: value for value in complete["files"].values()}
        selected = [name[len(prefix):] for name in names if not name.endswith("/") and (
            name[len(prefix):] in {"run.json", "config_resolved.yaml", "COMPLETE.json", "evaluation/test_manifest.json",
                                  "evaluation/test_metrics.json", "evaluation/val_metrics.json", "evaluation/evaluation_manifest.json"}
            or name.startswith(prefix+"model/") or name.startswith(prefix+"data/")
            or name.startswith(prefix+"evaluation/test/"))]
        verified = 0
        for relative in selected:
            parts = PurePosixPath(relative).parts
            assert not PurePosixPath(relative).is_absolute() and ".." not in parts
            destination = bundle.joinpath(*parts)
            assert destination.resolve().is_relative_to(bundle.resolve())
            content = archive.read(prefix+relative)
            entry = files.get(relative)
            if entry:
                assert len(content) == entry["bytes"] and digest(content) == entry["sha256"], relative
                verified += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                assert digest(destination.read_bytes()) == digest(content), relative
            else:
                destination.write_bytes(content)
        weight = manifest["weights"]
        assert digest((bundle/weight["path"]).read_bytes()) == weight["sha256"]
        position = 0
        for part in test_manifest["parts"]:
            first, last = part["range"]
            assert first == position and last-first == part["rows"]
            position = last
            entry = part["file"]
            data = (bundle/"evaluation"/entry["path"]).read_bytes()
            assert digest(data) == entry["sha256"] and len(data) == entry["bytes"]
        coverage = test_manifest["coverage"]
        assert position == coverage["expected"] == coverage["scored"] == 1425728
        assert coverage["duplicate"] == coverage["missing"] == 0
        binary = metrics["binary"]
        report = dict(
            status="bundle_verified_and_staged",
            source_code_in_zip=[name for name in names if name.endswith((".py", ".ipynb"))],
            model_sha256=weight["sha256"], model_version=manifest["model_version"],
            staged_files=len(selected), completion_manifest_hash_checks=verified,
            saved_test_shards=len(test_manifest["parts"]), saved_test_rows=position,
            alert_threshold=manifest["binary_threshold"],
            reported_alerts=binary["tp"]+binary["fp"], reported_binary_metrics=binary,
            explanation_method_requested="Previous GRAD: absolute predicted-class loss gradient at all-one masks; attention renormalization; per-target maximum normalization",
            differences_from_previous=dict(node_features="2 vs previous 5", edge_features="5 per relation vs previous 80",
                relations=2, heads=8, fanout=manifest["fanout"],
                context_policy=manifest["context_policy"],
                preprocessing="strict-past prefix statistics and causal ports; do not reuse old graph builder"),
            required_source="Included under source/src/multi_fraudgt",
            gradient_computed=False, explanation_json_created=False, database_upload_performed=False)
        (ROOT/"preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key:report[key] for key in ("status", "staged_files", "saved_test_rows", "reported_alerts", "source_code_in_zip")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
