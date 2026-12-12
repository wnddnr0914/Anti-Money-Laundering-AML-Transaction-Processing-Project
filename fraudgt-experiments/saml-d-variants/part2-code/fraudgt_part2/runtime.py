"""Measure resources available to this process and benchmark loader settings."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import psutil
import torch


@dataclass(frozen=True)
class RuntimeSettings:
    workers: int = 0
    microbatch_size: int = 2048
    pin_memory: bool = False
    non_blocking: bool = False
    prefetch_factor: int | None = None
    persistent_workers: bool = False
    torch_threads: int = 1
    fixed_batching: bool = False


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _cgroups(controller: str):
    root = Path("/sys/fs/cgroup")
    v1_roots = [root / controller]
    if controller == "cpu":
        v1_roots.append(root / "cpu,cpuacct")
    roots = [(root, root, True), *((base, base, False) for base in v1_roots)]
    for line in _read(Path("/proc/self/cgroup")).splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, relative_group = fields
        group = Path(relative_group.lstrip("/"))
        if ".." in group.parts:
            continue
        if not controllers:
            roots.append((root / group, root, True))
        elif controller in controllers.split(","):
            roots.extend((base / group, base, False) for base in v1_roots)

    visited = set()
    for directory, base, unified in roots:
        while directory not in visited:
            visited.add(directory)
            yield directory, unified
            if directory == base:
                break
            directory = directory.parent


def _cpu_quota() -> tuple[float | None, str | None]:
    quotas = []
    for group, unified in _cgroups("cpu"):
        fields = (
            _read(group / "cpu.max").split()
            if unified
            else [_read(group / "cpu.cfs_quota_us"), _read(group / "cpu.cfs_period_us")]
        )
        try:
            quota, period = map(int, fields)
        except ValueError:
            continue
        if quota > 0 and period > 0:
            quotas.append((quota / period, str(group)))
    return min(quotas) if quotas else (None, None)


def _memory() -> tuple[int, int, str]:
    physical = psutil.virtual_memory()
    available, total, source = int(physical.available), int(physical.total), "psutil"
    for group, unified in _cgroups("memory"):
        limit_file, usage_file = (
            ("memory.max", "memory.current")
            if unified
            else ("memory.limit_in_bytes", "memory.usage_in_bytes")
        )
        try:
            limit, used = int(_read(group / limit_file)), int(_read(group / usage_file))
        except ValueError:
            continue
        if 0 < limit < (1 << 60):
            total = min(total, limit)
            headroom = max(limit - used, 0)
            if headroom < available:
                available, source = headroom, str(group)
    return available, total, source


def rss_bytes(include_children: bool = True) -> int:
    """Return the current RSS of this process and its active loader workers."""
    process = psutil.Process()
    result = process.memory_info().rss
    if include_children:
        for worker in process.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                result += worker.memory_info().rss
    return int(result)


def _file_limit() -> int | None:
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        return int(soft) if soft != resource.RLIM_INFINITY else None
    except (ImportError, OSError, ValueError):
        return None


def _cuda_driver() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return {"reported": result.stdout.strip().splitlines(), "source": "nvidia-smi"}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"reported": [], "source": "unavailable", "reason": str(exc)}


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def setup_colab_graph() -> None:
    """Install graph extension wheels for the runtime's existing Torch/CUDA build."""
    torch_series = re.match(r"(\d+\.\d+)", torch.__version__)[1]
    cuda_tag = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda.replace('.', '')}"
    subprocess.run([sys.executable, "-m", "pip", "install", "torch-geometric"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--only-binary=:all:",
         "torch-scatter", "torch-sparse", "-f",
         f"https://data.pyg.org/whl/torch-{torch_series}.0+{cuda_tag}.html"],
        check=True,
    )
    importlib.invalidate_caches()


def _graph_smoke(device: torch.device, require_extensions: bool) -> dict:
    source = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    targets = torch.tensor([0, 1, 0], device=device)
    torch.zeros(2, device=device).scatter_add(0, targets, source).square().sum().backward()
    if not torch.equal(source.grad.cpu(), torch.tensor([8.0, 4.0, 8.0])):
        raise RuntimeError("Native Torch graph scatter produced an unexpected gradient")
    results = {"torch_native": {"available": True, "operation": "scatter_add and backward"}}
    for name, distribution in (
        ("torch_geometric", "torch-geometric"),
        ("torch_scatter", "torch-scatter"),
        ("torch_sparse", "torch-sparse"),
    ):
        version = _version(distribution)
        try:
            module = importlib.import_module(name)
            values = source.detach()
            if name == "torch_geometric":
                sums = module.utils.scatter(values, targets, dim_size=2, reduce="sum")
            elif name == "torch_scatter":
                sums = module.scatter_add(values, targets, dim_size=2)
            else:
                matrix = module.SparseTensor(
                    row=targets, col=torch.arange(3, device=device), value=values, sparse_sizes=(2, 3),
                )
                sums = matrix.matmul(torch.ones((3, 1), device=device)).reshape(-1)
            if not torch.equal(sums.cpu(), torch.tensor([4.0, 2.0])):
                raise RuntimeError(f"{distribution} returned unexpected values")
            results[name] = {"available": True, "version": version}
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
            results[name] = {"available": False, "version": version, "reason": str(exc)}
    if require_extensions:
        failed = [f"{name}: {result['reason']}" for name, result in results.items() if not result["available"]]
        if failed:
            raise RuntimeError("Graph extension smoke failed for the selected runtime: " + "; ".join(failed))
    return results


def diagnose(local_root: str | Path, device: str = "auto", *, require_extensions: bool = False) -> dict:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    try:
        affinity = psutil.Process().cpu_affinity()
    except (AttributeError, psutil.Error):
        affinity = None
    cpu_count = len(affinity) if affinity else (os.cpu_count() or 1)
    quota, quota_source = _cpu_quota()
    ram_available, ram_total, ram_source = _memory()
    shm_path = Path("/dev/shm")
    cuda_available = torch.cuda.is_available()
    if device == "auto":
        device = "cuda" if cuda_available else "cpu"
    selected = torch.device(device)
    if selected.type not in {"cuda", "cpu"}:
        raise ValueError("PRD runtime supports only cpu, cuda, or auto")
    if selected.type == "cuda":
        if not cuda_available:
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() returned false")
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        selected = torch.device("cuda", index)
        available_vram, total_vram = torch.cuda.mem_get_info(index)
        gpu = {
            "name": torch.cuda.get_device_name(index),
            "compute_capability": list(torch.cuda.get_device_capability(index)),
            "available_vram_bytes": int(available_vram),
            "total_vram_bytes": int(total_vram),
        }
    else:
        gpu = None
    cpu_model = next(
        (line.split(":", 1)[1].strip() for line in _read(Path("/proc/cpuinfo")).splitlines()
         if line.startswith("model name")),
        platform.processor() or platform.machine(),
    )
    return {
        "device": str(selected),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in (
            "torch", "torch-geometric", "torch-scatter", "torch-sparse",
            "numpy", "pyarrow", "scikit-learn", "PyYAML", "psutil",
        )},
        "cpu_model": cpu_model,
        "cpu_affinity": affinity,
        "cpu_affinity_source": "psutil" if affinity else "os.cpu_count fallback",
        "cpu_quota_cores": quota,
        "cpu_quota_source": quota_source or "affinity fallback",
        "effective_cores": min(float(cpu_count), quota) if quota is not None else float(cpu_count),
        "ram_available_bytes": ram_available,
        "ram_total_bytes": ram_total,
        "ram_source": ram_source,
        "shm_available_bytes": shutil.disk_usage(shm_path).free if shm_path.is_dir() else None,
        "open_file_limit": _file_limit(),
        "local_disk_path": str(local_root.resolve()),
        "local_disk_available_bytes": shutil.disk_usage(local_root).free,
        "torch_version": str(torch.__version__),
        "cuda_build_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_driver": _cuda_driver() if cuda_available else None,
        "gpu": gpu,
        "graph_extensions": _graph_smoke(selected, require_extensions),
    }


def probe_drive(root: str | Path) -> dict:
    """Write and read a unique probe through the experiment's output path."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    probe = root / (".fraudgt-probe-" + uuid.uuid4().hex)
    contents = os.urandom(64)
    try:
        with probe.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        if probe.read_bytes() != contents:
            raise OSError(f"Drive write/read verification failed at {root}")
    finally:
        probe.unlink(missing_ok=True)
    return {"path": str(root.resolve()), "write_read_ok": True}


def worker_candidates(diagnostics: dict, max_workers: int | None = None) -> list[int]:
    """Include the allowed maximum when it falls between powers of two."""
    maximum = max(0, math.floor(diagnostics["effective_cores"]) - 1)
    for field, per_worker in (
        ("ram_available_bytes", 768 * (1 << 20)),
        ("shm_available_bytes", 128 * (1 << 20)),
    ):
        available = diagnostics.get(field)
        if available is not None:
            maximum = min(maximum, int(available // per_worker))
    handles = diagnostics.get("open_file_limit")
    if handles is not None:
        maximum = min(maximum, max(0, (handles - 128) // 32))
    if max_workers is not None:
        maximum = min(maximum, max(0, max_workers))
    candidates = [0]
    power = 1
    while power < maximum:
        candidates.append(power)
        power *= 2
    if maximum:
        candidates.append(maximum)
    return candidates


def is_memory_error(exc: BaseException) -> bool:
    markers = (
        "out of memory", "not enough memory", "can't allocate memory", "cannot allocate memory",
        "defaultcpuallocator", "bad allocation", "bus error", "shared memory limit",
        "paging file is too small", "no space left on device",
    )
    return isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or (
        isinstance(exc, (OSError, RuntimeError)) and any(marker in str(exc).lower() for marker in markers)
    )


def _benchmark_candidate(benchmark, settings, warmup, measured, attempts) -> dict | None:
    try:
        result = benchmark(settings, warmup, measured)
    except (MemoryError, OSError, RuntimeError) as exc:
        if not is_memory_error(exc):
            raise
        attempts.append({"settings": asdict(settings), "status": "memory_error", "error": str(exc)})
        return None
    rates = [float(rate) for rate in result["throughput"]]
    if len(rates) != measured or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Each runtime candidate must return one finite positive rate per measured batch")
    attempt = {
        "settings": asdict(settings),
        "status": "measured",
        **result,
        "throughput": rates,
        "median_transactions_per_second": statistics.median(rates),
    }
    attempts.append(attempt)
    return attempt


def tune_runtime(
    diagnostics: dict,
    batch_size: int,
    benchmark: Callable[[RuntimeSettings, int, int], dict],
    *,
    max_workers: int | None = None,
    fixed_loader: RuntimeSettings | None = None,
    warmup: int = 3,
    measured: int = 10,
) -> tuple[RuntimeSettings, list[dict]]:
    """Choose settings from the callback's measured end-to-end throughput samples."""
    if batch_size < 1 or warmup < 0 or measured < 1:
        raise ValueError("batch_size and measured must be positive, and warmup cannot be negative")
    workers = [fixed_loader.workers] if fixed_loader else worker_candidates(diagnostics, max_workers)
    using_cuda = diagnostics["device"].startswith("cuda")
    pins = (False, True) if using_cuda else (False,)
    cores = max(1, math.floor(diagnostics["effective_cores"]))
    attempts: list[dict] = []
    microbatch = fixed_loader.microbatch_size if fixed_loader else batch_size
    while True:
        successes: list[tuple[RuntimeSettings, float, dict]] = []
        for worker_count in workers:
            for pinned in pins:
                settings = RuntimeSettings(
                    workers=worker_count, microbatch_size=microbatch, pin_memory=pinned,
                    non_blocking=pinned, prefetch_factor=2 if worker_count else None,
                    persistent_workers=bool(worker_count), torch_threads=max(1, cores - worker_count),
                    fixed_batching=fixed_loader is not None,
                )
                attempt = _benchmark_candidate(benchmark, settings, warmup, measured, attempts)
                if attempt is None and using_cuda:
                    torch.cuda.empty_cache()
                if attempt is None and worker_count:
                    settings = replace(settings, prefetch_factor=1, persistent_workers=False)
                    attempt = _benchmark_candidate(benchmark, settings, warmup, measured, attempts)
                if attempt is not None:
                    successes.append((settings, attempt["median_transactions_per_second"], attempt))
                elif using_cuda:
                    torch.cuda.empty_cache()
        if successes:
            fastest = max(rate for _, rate, _ in successes)
            eligible = (item for item in successes if item[1] >= fastest * 0.97)
            selected, _, _ = min(
                eligible, key=lambda item: (
                    item[0].workers,
                    item[2].get("peak_vram_bytes") or 0,
                    item[2].get("peak_ram_bytes") or 0,
                    item[0].pin_memory,
                    -item[1],
                ),
            )
            return selected, attempts
        if fixed_loader is not None:
            raise RuntimeError(
                f"Fixed loader settings exceeded available memory: {fixed_loader.workers} workers, "
                f"microbatch {fixed_loader.microbatch_size}. Last failure: {attempts[-1]['error']}",
            )
        if microbatch == 1:
            raise RuntimeError(
                "All runtime candidates exhausted available memory with a physical batch of one. "
                f"Last failure: {attempts[-1]['error']}",
            )
        microbatch = max(1, microbatch // 2)


def print_diagnostics(report: dict) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2))
