import hashlib
import json
import os
import shutil
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_record(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size": size}


@contextmanager
def atomic_path(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")


def write_text(path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(value, encoding="utf-8", newline="\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class FileLease:
    def __init__(self, directory, *, stale_seconds=180):
        self.directory = Path(directory)
        self.owner = self.directory / "owner.json"
        self.token = uuid.uuid4().hex
        self.stale_seconds = stale_seconds
        self.stop = threading.Event()

    def check(self):
        if read_json(self.owner)["token"] != self.token:
            raise RuntimeError(f"Lost writer lease for {self.directory}")

    def _renew(self):
        write_json(self.owner, {"token": self.token, "pid": os.getpid(),
                                "host": socket.gethostname(), "heartbeat": time.time()})

    def _heartbeat(self):
        while not self.stop.wait(min(15, self.stale_seconds / 3)):
            try:
                self.check()
                self._renew()
            except (OSError, ValueError, KeyError, RuntimeError):
                return

    def __enter__(self):
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.stale_seconds + 10
        while True:
            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                try:
                    owner = read_json(self.owner)
                    heartbeat = owner["heartbeat"]
                    dead = owner["host"] == socket.gethostname() and not psutil.pid_exists(owner["pid"])
                except (OSError, KeyError, ValueError):
                    dead = False
                    try:
                        heartbeat = self.directory.stat().st_mtime
                    except FileNotFoundError:
                        continue
                if dead or time.time() - heartbeat > self.stale_seconds:
                    abandoned = self.directory.with_name(f".abandoned-{uuid.uuid4().hex}")
                    try:
                        self.directory.rename(abandoned)
                    except OSError:
                        pass
                    else:
                        shutil.rmtree(abandoned, ignore_errors=True)
                        continue
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Active writer at {self.directory.parent}")
                time.sleep(1)
        self._renew()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.check()
            self.owner.unlink()
            self.directory.rmdir()
        except (OSError, ValueError, KeyError, RuntimeError):
            pass


class CheckpointStore:
    def __init__(self, directory, spool, identity, lease=None):
        self.directory = Path(directory)
        self.spool = Path(spool)
        self.identity = identity
        self.lease = lease

    def save(self, kind, state):
        serial = time.time_ns()
        generation = f"{kind}-{state['step']:09d}-{serial}-{uuid.uuid4().hex[:8]}"
        local = self.spool / f"{generation}.pt"
        with atomic_path(local) as temporary:
            torch.save(state, temporary)
        record = {
            "id": generation, "kind": kind, "step": state["step"], "epoch": state["epoch"],
            "next_batch": state.get("next_batch", 0), "created_at": utc_now(), "serial": serial,
            "identity": self.identity, "file": local.name, **file_record(local),
        }
        write_json(self.spool / f"{generation}.json", record)
        self.flush()
        return record

    def flush(self):
        for ticket in sorted(self.spool.glob("*.json")):
            record = read_json(ticket)
            if record["identity"] != self.identity:
                continue
            local = self.spool / record["file"]
            destination = self.directory / local.name
            for attempt in range(3):
                try:
                    if self.lease:
                        self.lease.check()
                    with atomic_path(destination) as temporary:
                        shutil.copyfile(local, temporary)
                    if not self._valid(record):
                        raise OSError(f"Drive checkpoint hash differs at {destination}")
                    if self.lease:
                        self.lease.check()
                    write_json(self.directory / ticket.name, record)
                    break
                except OSError as error:
                    if attempt == 2:
                        raise OSError(f"Checkpoint upload pending locally in {self.spool}") from error
                    time.sleep(2 ** attempt)
            ticket.unlink()
            local.unlink()
            self._prune(record["kind"])
            print(f"Checkpoint confirmed on disk: {record['id']}", flush=True)

    def _generations(self, kind):
        records = []
        for path in self.directory.glob(f"{kind}-*.json"):
            try:
                record = read_json(path)
                if (
                    record["identity"] == self.identity and record["kind"] == kind
                    and isinstance(record["serial"], int) and isinstance(record["id"], str)
                ):
                    records.append((path, record))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(records, key=lambda item: item[1]["serial"], reverse=True)

    def _valid(self, record):
        try:
            return Path(record["file"]).name == record["file"] and file_record(
                self.directory / record["file"]
            ) == {key: record[key] for key in ("sha256", "size")}
        except (OSError, KeyError):
            return False

    def _prune(self, kind):
        valid = 0
        for path, record in self._generations(kind):
            if self._valid(record):
                valid += 1
                if valid > 2:
                    path.unlink(missing_ok=True)
                    (self.directory / record["file"]).unlink(missing_ok=True)

    def latest(self, kind, *, device="cpu", load=True, expected_id=None):
        for _, record in self._generations(kind):
            if (expected_id is None or record["id"] == expected_id) and self._valid(record):
                state = (torch.load(self.directory / record["file"], map_location=device, weights_only=True)
                         if load else None)
                return state, record
        return None, None
