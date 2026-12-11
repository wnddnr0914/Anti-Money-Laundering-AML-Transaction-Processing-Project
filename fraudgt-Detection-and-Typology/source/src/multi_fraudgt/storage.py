"""Verified publication of files and recovery of immutable checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import warnings
from itertools import islice
from pathlib import Path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.25 * 2**attempt)


def _atomic_write(path, emit):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, payload):
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

    def publish():
        _atomic_write(path, lambda stream: stream.write(data))
        if Path(path).read_bytes() != data:
            raise OSError(f"JSON readback failed for {path}")

    _retry(publish)


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(row + "\n")


def file_record(path, root=None):
    path = Path(path)
    name = path if root is None else path.resolve().relative_to(Path(root).resolve())
    return {"path": name.as_posix(), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def verify_file(root, record):
    root = Path(root).resolve()
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"File record is outside {root}: {record['path']}")
    if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
        raise OSError(f"Size or SHA-256 verification failed for {path}")
    return path


def verified_copy(source, destination):
    source, destination = Path(source), Path(destination)
    record = {"path": destination.name, "bytes": source.stat().st_size, "sha256": file_sha256(source)}

    def emit(stream):
        with source.open("rb") as original:
            shutil.copyfileobj(original, stream, length=1 << 20)

    def publish():
        if source.resolve() != destination.resolve():
            _atomic_write(destination, emit)
        verify_file(destination.parent, record)

    _retry(publish)
    return record


class CheckpointStore:
    """Commit a generation only after the checkpoint bytes verify from the run directory."""

    def __init__(self, run_dir, stage, identity, *, local_root=None):
        if stage not in {"binary", "typology"}:
            raise ValueError(f"Unknown checkpoint stage {stage!r}")
        self.root = Path(run_dir)
        self.directory = self.root / "checkpoints" / stage
        self.stage = stage
        self.identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        self.local_root = local_root

    def _paths(self, kind):
        if kind == "last":
            return self.directory / "generations", self.directory / "last.json"
        if kind == "best":
            return self.directory / "best", self.directory / "best" / "last.json"
        raise ValueError(f"Unknown checkpoint kind {kind!r}")

    def save(self, state, kind="last"):
        import torch

        directory, pointer = self._paths(kind)
        generation = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
        destination = directory / f"{generation}.pt"
        with tempfile.TemporaryDirectory(dir=self.local_root) as workspace:
            local_file = Path(workspace) / "checkpoint.pt"
            torch.save(state, local_file)
            record = verified_copy(local_file, destination)
        record["path"] = destination.resolve().relative_to(self.root.resolve()).as_posix()
        manifest = {
            "version": 1,
            "stage": self.stage,
            "kind": kind,
            "generation": generation,
            "identity": self.identity,
            "file": record,
            "sha256": record["sha256"],
        }
        generation_manifest = directory / f"{generation}.json"
        write_json(generation_manifest, manifest)
        write_json(pointer, file_record(generation_manifest, self.root))
        if kind == "last":
            try:
                self._prune_last(directory)
            except OSError as error:
                warnings.warn(f"Checkpoint {generation} is committed but pruning failed: {error}", stacklevel=2)
        return manifest

    def _prune_last(self, directory):
        retained = list(islice(self._valid_generations("last"), 3))
        if len(retained) < 3:
            return
        if not directory.resolve().is_relative_to(self.root.resolve()):
            raise OSError(f"Checkpoint generations are outside the run directory: {directory}")
        oldest_retained = retained[-1][0]["generation"]
        for path in directory.iterdir():
            if re.fullmatch(r"\d{20}-[0-9a-f]{32}\.(?:json|pt)", path.name) and path.stem < oldest_retained:
                path.unlink(missing_ok=True)

    def _valid_generations(self, kind):
        directory, pointer = self._paths(kind)
        manifests = sorted(directory.glob("*-*.json"), reverse=True)
        try:
            pointed = verify_file(self.root, read_json(pointer))
            if pointed.parent == directory.resolve() and pointed.name not in {path.name for path in manifests}:
                manifests.append(pointed)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        wrong_identity = False
        for path in manifests:
            try:
                manifest = read_json(path)
                generation = path.stem
                expected_path = (directory / f"{generation}.pt").resolve()
                if (manifest["version"], manifest["stage"], manifest["kind"], manifest["generation"]) != (
                    1, self.stage, kind, generation
                ):
                    continue
                if manifest["identity"] != self.identity:
                    wrong_identity = True
                    continue
                if (self.root / manifest["file"]["path"]).resolve() != expected_path:
                    continue
                payload = verify_file(self.root, manifest["file"])
                if manifest["sha256"] == manifest["file"]["sha256"]:
                    yield manifest, payload
            except (OSError, ValueError, TypeError, KeyError):
                continue
        if wrong_identity:
            raise ValueError(f"Checkpoint identity mismatch for {self.stage}/{kind} in {self.root}")

    def find(self, kind="last"):
        return next((manifest for manifest, _ in self._valid_generations(kind)), None)

    def load(self, kind="last"):
        import torch

        for manifest, payload in self._valid_generations(kind):
            # These files belong to this run and contain optimizer and RNG Python objects.
            state = torch.load(payload, map_location="cpu", weights_only=False)
            return state, manifest
        directory, pointer = self._paths(kind)
        if pointer.exists() or next(directory.glob("*-*.json"), None) is not None:
            raise OSError(f"All checkpoint generations for {self.stage}/{kind} in {self.root} failed verification")
        raise FileNotFoundError(f"No verified checkpoint for {self.stage}/{kind} in {self.root}")

    def publish_complete(self, best_manifest):
        current = self.find("best")
        if current is None or current != best_manifest:
            raise ValueError(f"Stage {self.stage} needs a verified best checkpoint before completion")
        marker = self.directory / "complete.json"
        if marker.exists():
            if read_json(marker) != best_manifest:
                raise ValueError(f"Stage {self.stage} already completed with a different checkpoint")
        else:
            write_json(marker, best_manifest)
        return best_manifest


def write_complete(run_dir, records, details=None):
    root = Path(run_dir)
    for record in records.values():
        verify_file(root, record)
    destination = root / "COMPLETE.json"
    payload = {"version": 1, "files": records, "details": details or {}}
    try:
        if read_json(destination) == payload:
            return destination
    except (FileNotFoundError, ValueError):
        pass
    write_json(destination, payload)
    return destination
