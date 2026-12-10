import importlib.metadata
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

import psutil
import torch

from .storage import read_json, write_json


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _quota():
    paths = [Path("/sys/fs/cgroup/cpu.max")]
    for line in _read("/proc/self/cgroup").splitlines():
        _, controllers, path = line.split(":", 2)
        if not controllers:
            paths.insert(0, Path("/sys/fs/cgroup") / path.lstrip("/") / "cpu.max")
        elif "cpu" in controllers.split(","):
            root = Path("/sys/fs/cgroup/cpu") / path.lstrip("/")
            quota, period = _read(root / "cpu.cfs_quota_us"), _read(root / "cpu.cfs_period_us")
            if quota and period and int(quota) > 0:
                return int(quota) / int(period), str(root)
    for path in paths:
        spec = _read(path).split()
        if len(spec) == 2:
            return (None if spec[0] == "max" else int(spec[0]) / int(spec[1])), str(path)
    return None, None


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def setup_colab_graph():
    """Install the PyG wheels for the active Colab torch/CUDA combination."""
    torch_version = re.match(r"(\d+\.\d+)", torch.__version__)[1]
    cuda_tag = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda.replace('.', '')}"
    subprocess.run([sys.executable, "-m", "pip", "install", "torch-geometric"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--only-binary=:all:", "torch-scatter",
         "torch-sparse", "-f", f"https://data.pyg.org/whl/torch-{torch_version}.0+{cuda_tag}.html"],
        check=True,
    )


def diagnostics(cache_dir, device="auto"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    affinity = process.cpu_affinity() if hasattr(process, "cpu_affinity") else None
    quota, quota_source = _quota()
    cores = len(affinity) if affinity else (os.cpu_count() or 1)
    effective = max(1, math.floor(min(cores, quota if quota is not None else cores)))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot initialize it")
    idx = torch.tensor([0, 0], device=selected)
    value = torch.ones(2, device=selected)
    if torch.zeros_like(value).index_add_(0, idx, value).tolist() != [2.0, 0.0]:
        raise RuntimeError("Graph reduction probe failed")
    packages = {name: _version(name) for name in (
        "torch", "torch-geometric", "torch-scatter", "torch-sparse", "numpy",
        "pandas", "pyarrow", "scikit-learn", "PyYAML", "psutil",
    )}
    graph_extension = None
    if packages["torch-scatter"] and packages["torch-sparse"]:
        from torch_scatter import scatter
        from torch_sparse import SparseTensor

        sparse = SparseTensor(row=idx, col=idx, value=value, sparse_sizes=(1, 1))
        graph_extension = scatter(value, idx).item() == sparse.sum().item() == 2
        if not graph_extension:
            raise RuntimeError("PyG extension probe failed")
    driver = None
    if shutil.which("nvidia-smi"):
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip() or None
    try:
        import resource

        file_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        file_limit = file_limit if file_limit > 0 else None
    except ImportError:
        file_limit = None
    cpu = next(
        (line.split(":", 1)[1].strip() for line in _read("/proc/cpuinfo").splitlines()
         if line.startswith("model name")), platform.processor() or platform.machine(),
    )
    result = {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpu_model": cpu,
        "cpu_affinity": affinity, "cpu_quota": quota, "cpu_quota_source": quota_source,
        "effective_cores": effective, "available_ram": psutil.virtual_memory().available,
        "shared_memory_free": shutil.disk_usage("/dev/shm").free if Path("/dev/shm").is_dir() else None,
        "local_disk_free": shutil.disk_usage(cache).free, "open_file_limit": file_limit,
        "cuda_available": torch.cuda.is_available(), "driver": driver, "torch_cuda": torch.version.cuda,
        "packages": packages, "device": str(selected), "graph_reduction_ok": True,
        "pyg_extension_probe": graph_extension,
        "pyg_setup_status": os.environ.get("FRAUDGT_PYG_SETUP_STATUS"),
    }
    if selected.type == "cuda":
        available, total = torch.cuda.mem_get_info(selected)
        result.update(accelerator=torch.cuda.get_device_name(selected),
                      vram_total=total, vram_available=available,
                      compute_capability=list(torch.cuda.get_device_capability(selected)))
    return selected, result


def verify_root(root, diagnosis):
    root.mkdir(parents=True, exist_ok=True)
    marker = root / f".write-test-{uuid.uuid4().hex}"
    try:
        marker.write_text(marker.name, encoding="utf-8")
        if marker.read_text(encoding="utf-8") != marker.name:
            raise OSError(f"Drive read-back mismatch at {root}")
    finally:
        marker.unlink(missing_ok=True)
    diagnosis["output_readback_ok"] = True
    environment = root / "environment.json"
    old = read_json(environment) if environment.exists() else {}
    diagnosis["previous_environment_changes"] = {
        key: {"previous": old[key], "current": diagnosis[key]}
        for key in ("python", "platform", "device", "driver", "torch_cuda", "packages")
        if key in old and old[key] != diagnosis[key]
    }
    write_json(environment, diagnosis)


@dataclass(frozen=True)
class LoaderSettings:
    workers: int
    microbatch: int
    pin_memory: bool = False
    prefetch: int = 0

    def smaller(self):
        if self.prefetch > 1:
            return replace(self, prefetch=1)
        if self.workers > 0:
            workers = self.workers // 2
            return replace(self, workers=workers, prefetch=int(workers > 0))
        if self.microbatch > 1:
            return replace(self, microbatch=max(1, self.microbatch // 2))
        raise RuntimeError("microbatch=1 exhausted available memory")


def is_oom(error):
    return isinstance(error, (torch.OutOfMemoryError, MemoryError)) or any(
        phrase in str(error).lower() for phrase in (
            "out of memory", "can't allocate memory", "cannot allocate memory",
            "bus error", "no space left on device", "defaultcpuallocator",
        )
    )


def worker_candidates(diag, requested):
    mib = 1024 * 1024
    limits = [requested, diag["effective_cores"], diag["available_ram"] // (768 * mib)]
    if diag["shared_memory_free"] is not None:
        limits.append(diag["shared_memory_free"] // (128 * mib))
    if diag["open_file_limit"] is not None:
        limits.append(max(0, (diag["open_file_limit"] - 128) // 32))
    maximum = min(limits)
    choices = [0]
    workers = 1
    while workers < maximum:
        choices.append(workers)
        workers *= 2
    if maximum > 0:
        choices.append(maximum)
    return choices


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_peaks(device):
    process = psutil.Process()
    mem = process.memory_info()
    ram = getattr(mem, "peak_wset", mem.rss)
    try:
        import resource

        factor = 1 if sys.platform == "darwin" else 1024
        ram = max(ram, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor)
    except ImportError:
        pass
    for child in process.children(recursive=True):
        try:
            ram += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return {"ram_bytes": ram, "vram_bytes": (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )}


def tune(profile, diag, device, *, microbatch, max_workers, enabled):
    results = []
    if not enabled:
        return LoaderSettings(0, microbatch), results
    while True:
        for workers in worker_candidates(diag, max_workers):
            for pinned in ((False, True) if device.type == "cuda" else (False,)):
                candidate = LoaderSettings(workers, microbatch, pinned, 2 if workers else 0)
                try:
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    elapsed, counts, startup = profile(candidate)
                    results.append({
                        **asdict(candidate), "worker_and_first_read_seconds": startup,
                        "median_tx_per_second": statistics.median(
                            count / max(seconds, 1e-9) for seconds, count in zip(elapsed, counts)
                        ), **memory_peaks(device),
                    })
                except (RuntimeError, MemoryError, OSError, ValueError) as error:
                    if not is_oom(error):
                        raise
                    results.append({**asdict(candidate), "error": str(error)})
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        successful = [row for row in results if "median_tx_per_second" in row]
        if successful:
            break
        if microbatch == 1:
            raise RuntimeError("Resource profiling failed with microbatch=1")
        microbatch = max(1, microbatch // 2)
    fastest = max(row["median_tx_per_second"] for row in successful)
    chosen = min(
        (row for row in successful if row["median_tx_per_second"] >= .97 * fastest),
        key=lambda row: (row["workers"], row["vram_bytes"], row["ram_bytes"], row["pin_memory"]),
    )
    return LoaderSettings(**{key: chosen[key] for key in ("workers", "microbatch", "pin_memory", "prefetch")}), results

