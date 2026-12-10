"""Publish verified files and resume from immutable checkpoint generations."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


_KINDS = {"last", "best", "final"}
_BLOCK_BYTES = 4 * (1 << 20)


def file_fingerprint(path: str | Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(_BLOCK_BYTES), b""):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size": size}


def sha256_file(path: str | Path) -> str:
    return file_fingerprint(path)["sha256"]


@contextlib.contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Publish a file in the target directory only after its writer has closed it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: str | Path, payload: object) -> None:
    """Close a complete JSON file before replacing its public path."""
    with atomic_path(path) as temporary:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (FileNotFoundError, UnicodeError, ValueError):
        return None


def _verified(path: Path, metadata: dict) -> bool:
    try:
        return path.stat().st_size == metadata["size"] and sha256_file(path) == metadata["sha256"]
    except FileNotFoundError:
        return False


def _same_host_process_alive(owner: dict) -> bool | None:
    if owner.get("host") != socket.gethostname():
        return None
    try:
        pid = int(owner["pid"])
        if pid < 1:
            return None
    except (KeyError, ValueError, TypeError):
        return None
    try:
        import psutil

        process = psutil.Process(pid)
        start = owner.get("process_start")
        return start is None or abs(process.create_time() - start) < 0.01
    except ImportError:
        if os.name == "nt":
            return None
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return None


def _process_start() -> float | None:
    try:
        import psutil

        return psutil.Process().create_time()
    except ImportError:
        return None
    except psutil.Error:
        return None


class CheckpointPublishError(OSError):
    """The generation is staged locally but publication could not be verified."""


class CheckpointStore:
    """Maintain independent last, best and final generation histories."""

    def __init__(
        self,
        directory: str | Path,
        *,
        local_dir: str | Path | None = None,
        retention: int = 3,
        retries: int = 3,
        lease_seconds: int = 180,
    ):
        if retention < 1 or retries < 1 or lease_seconds < 3:
            raise ValueError("retention and retries must be positive, and the lease must be at least three seconds")
        self.directory = Path(directory).resolve()
        local_base = Path(local_dir) if local_dir is not None else Path(tempfile.gettempdir()) / "fraudgt"
        scope = hashlib.sha256(os.fsencode(self.directory)).hexdigest()[:24]
        self.pending_dir = local_base / "checkpoint-pending" / scope
        self.retention = retention
        self.retries = retries
        self.lease_seconds = lease_seconds
        self._lock = self.directory / ".writer.lock"
        self._token: str | None = None

    @contextlib.contextmanager
    def writer(self) -> Iterator[CheckpointStore]:
        """Hold the run's checkpoint writer lease across training and evaluation."""
        if self._token is not None:
            raise RuntimeError("This CheckpointStore already holds its writer lease")
        self.directory.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        owner = {
            "token": token, "host": socket.gethostname(), "pid": os.getpid(),
            "process_start": _process_start(),
        }
        self._acquire(owner)
        self._token = token
        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(token, stop), daemon=True)
        heartbeat.start()
        try:
            yield self
        finally:
            stop.set()
            heartbeat.join(timeout=2)
            try:
                current = _read_json(self._lock)
                if current and current.get("token") == token:
                    self._lock.unlink(missing_ok=True)
            finally:
                self._token = None

    def _acquire(self, owner: dict) -> None:
        for _ in range(4):
            try:
                with self._lock.open("x", encoding="utf-8") as stream:
                    json.dump(owner, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                return
            except FileExistsError:
                self._reclaim_stale()
        raise RuntimeError(f"Could not acquire the checkpoint writer lease at {self.directory}")

    def _reclaim_stale(self) -> None:
        before = _read_json(self._lock)
        try:
            snapshot = self._lock.stat()
        except FileNotFoundError:
            return
        alive = _same_host_process_alive(before or {})
        age = max(0, time.time() - snapshot.st_mtime)
        if alive is True or (alive is None and age < self.lease_seconds):
            raise RuntimeError(
                f"Another process holds the checkpoint writer lease at {self.directory} "
                f"(last heartbeat {age:.0f}s ago)",
            )
        try:
            current = self._lock.stat()
            if current.st_mtime_ns == snapshot.st_mtime_ns and _read_json(self._lock) == before:
                self._lock.unlink()
        except FileNotFoundError:
            return

    def _heartbeat(self, token: str, stop: threading.Event) -> None:
        while not stop.wait(self.lease_seconds / 3):
            try:
                current = _read_json(self._lock)
                if current is None or current.get("token") != token:
                    return
                os.utime(self._lock, None)
            except OSError:
                continue

    def _assert_writer(self) -> None:
        current = _read_json(self._lock)
        if self._token is None or current is None or current.get("token") != self._token:
            raise RuntimeError(f"Checkpoint writer does not own the lease at {self.directory}")

    @staticmethod
    def _assert_kind(kind: str) -> None:
        if kind not in _KINDS:
            raise ValueError(f"Unknown checkpoint kind {kind!r}; expected last, best or final")

    @staticmethod
    def _valid_record(record: dict | None, manifest: Path, kind: str) -> bool:
        if record is None:
            return False
        identity = record.get("id")
        return (
            record.get("format_version") == 1
            and record.get("complete") is True
            and record.get("kind") == kind
            and isinstance(identity, str)
            and identity.startswith(f"{kind}-")
            and manifest.stem == identity
            and record.get("path") == f"{identity}.pt"
            and type(record.get("step")) is int
            and type(record.get("epoch")) is int
            and type(record.get("size")) is int
            and isinstance(record.get("sha256"), str)
            and isinstance(record.get("created_at"), str)
        )

    def _records(self, kind: str, directory: Path | None = None) -> list[dict]:
        self._assert_kind(kind)
        if directory is None:
            directory = self.directory
        records = []
        for manifest in directory.glob(f"{kind}-*.json"):
            data = _read_json(manifest)
            if self._valid_record(data, manifest, kind):
                records.append(data)
        return sorted(
            records, key=lambda record: (record["step"], record["epoch"], record["created_at"], record["id"]),
            reverse=True,
        )

    def latest(self, kind: str) -> dict | None:
        """Find the newest completed generation whose bytes still match its manifest."""
        return next(
            (record for record in self._records(kind) if _verified(self.directory / record["path"], record)),
            None,
        )

    def load(self, kind: str, *, map_location: str = "cpu") -> tuple[dict, dict] | None:
        import torch

        record = self.latest(kind)
        if record is None:
            return None
        # Experiment checkpoints include Python and NumPy RNG state as well as tensor weights.
        return torch.load(self.directory / record["path"], map_location=map_location, weights_only=False), record

    def save(self, kind: str, state: dict, *, step: int, epoch: int) -> dict:
        """Stage the full state locally, then return only after a successful Drive readback."""
        import torch

        self._assert_kind(kind)
        if self._token is None:
            with self.writer():
                return self.save(kind, state, step=step, epoch=epoch)
        self._assert_writer()
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        identity = f"{kind}-{step:012d}-{uuid.uuid4().hex}"
        payload = self.pending_dir / f"{identity}.pt"
        temporary = self.pending_dir / f".{identity}.pt.tmp"
        try:
            with temporary.open("xb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, payload)
        finally:
            temporary.unlink(missing_ok=True)
        record = {
            "format_version": 1,
            "id": identity,
            "kind": kind,
            "path": payload.name,
            "step": int(step),
            "epoch": int(epoch),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **file_fingerprint(payload),
            "complete": True,
        }
        write_json(self.pending_dir / f"{identity}.json", record)
        return self._publish_with_retry(record)

    def flush_pending(self) -> list[dict]:
        """Publish complete local generations left by an interrupted Drive upload."""
        if self._token is None:
            with self.writer():
                return self.flush_pending()
        records = [record for kind in sorted(_KINDS) for record in self._records(kind, self.pending_dir)]
        return [
            self._publish_with_retry(record)
            for record in reversed(records)
            if _verified(self.pending_dir / record["path"], record)
        ]

    def _publish_with_retry(self, record: dict) -> dict:
        for attempt in range(self.retries):
            try:
                self._publish(record)
                break
            except OSError as exc:
                if attempt + 1 == self.retries:
                    raise CheckpointPublishError(
                        f"Checkpoint {record['id']} is staged at {self.pending_dir} "
                        f"but could not be verified at {self.directory}: {exc}",
                    ) from exc
                time.sleep(0.25 * (2 ** attempt))
        with contextlib.suppress(OSError):
            (self.pending_dir / f"{record['id']}.json").unlink(missing_ok=True)
            (self.pending_dir / record["path"]).unlink(missing_ok=True)
        self._prune(record["kind"])
        return record

    def _publish(self, record: dict) -> None:
        self._assert_writer()
        destination = self.directory / record["path"]
        if not _verified(destination, record):
            temporary = self.directory / f".{record['id']}.{uuid.uuid4().hex}.part"
            try:
                with (self.pending_dir / record["path"]).open("rb") as source:
                    with temporary.open("xb") as stream:
                        shutil.copyfileobj(source, stream, _BLOCK_BYTES)
                        stream.flush()
                        os.fsync(stream.fileno())
                self._assert_writer()
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            if not _verified(destination, record):
                raise OSError(f"Drive copy for {record['id']} did not match its SHA-256 and size")
        self._assert_writer()
        manifest = self.directory / f"{record['id']}.json"
        write_json(manifest, record)
        if _read_json(manifest) != record:
            raise OSError(f"Drive manifest readback failed for {record['id']}")

    def _prune(self, kind: str) -> None:
        with contextlib.suppress(OSError):
            records = self._records(kind)
            if len(records) <= self.retention:
                return
            valid_count = 0
            boundary = None
            for index, record in enumerate(records):
                if _verified(self.directory / record["path"], record):
                    valid_count += 1
                    if valid_count == self.retention:
                        boundary = index + 1
                        break
            if boundary is None:
                return
            for record in records[boundary:]:
                self._assert_writer()
                (self.directory / f"{record['id']}.json").unlink(missing_ok=True)
                (self.directory / record["path"]).unlink(missing_ok=True)
