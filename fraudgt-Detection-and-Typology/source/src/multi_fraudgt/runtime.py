from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import importlib.metadata
import io
import math
import os
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset

from .model import MultiFraudGT, binary_loss
from .sampling import GraphSampler


def _cgroup(name):
    try:
        return Path("/sys/fs/cgroup", name).read_text().strip()
    except OSError:
        return None


def _space(path):
    return shutil.disk_usage(path).free if Path(path).exists() else None


def diagnostics(cache_dir, drive_root):
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = (_cgroup("cpu.max") or "max 100000").split()
    cpu_budget = min(cpu_count, float(quota[0]) / float(quota[1])) if quota[0] != "max" else cpu_count
    memory_cap = _cgroup("memory.max") or "max"
    memory_now = int(_cgroup("memory.current") or 0)
    available = psutil.virtual_memory().available
    if memory_cap != "max":
        available = min(available, max(0, int(memory_cap) - memory_now))
    packages = {}
    for name in ("torch", "torch-geometric", "pyg-lib", "torch-scatter", "torch-sparse",
                 "numpy", "pandas", "pyarrow", "psutil", "kagglehub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            devices.append(dict(index=index, name=torch.cuda.get_device_name(index),
                                capability=torch.cuda.get_device_capability(index), free=free, total=total))
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                torch_version=torch.__version__,
                torch_cuda_build=torch.version.cuda, cpu_affinity=cpu_count, cpu_budget=cpu_budget,
                cgroup_memory_limit=memory_cap, available_ram=available, shm_available=_space("/dev/shm"),
                cache_free=_space(cache_dir), drive_free=_space(drive_root), cuda=devices)


@dataclass(frozen=True)
class Runtime:
    device: str
    precision: str
    workers: int
    prefetch: int
    threads: int
    batch_size: int
    eval_batch_size: int
    backend: str
    execution_batch_size: int | None = None
    eval_execution_batch_size: int | None = None

    @property
    def train_size(self):
        return self.execution_batch_size or self.batch_size

    @property
    def inference_size(self):
        return self.eval_execution_batch_size or self.eval_batch_size

    @property
    def cuda(self):
        return self.device.startswith("cuda")

    def activate(self):
        torch.set_num_threads(self.threads)
        if self.cuda:
            torch.cuda.set_device(self.device)

    def autocast(self):
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)

    def transfer(self, batch):
        return batch.to(self.device, non_blocking=self.cuda)


def seed_for(seed, *parts):
    return int(np.random.SeedSequence([seed, *parts]).generate_state(1, dtype=np.uint64)[0] % np.uint64(2**63 - 1))


class _BatchDataset(Dataset):
    def __init__(self, snapshot, fanout, backend):
        self.snapshot = snapshot
        self.fanout = fanout
        self.backend = backend
        self.sampler = None

    def __getitem__(self, request):
        position, seed, *rounds = request
        if self.sampler is None:
            self.sampler = GraphSampler(self.snapshot, self.fanout, backend=self.backend)
        return self.sampler.sample(position, seed, sampling_round=rounds[0] if rounds else 0)


class _Requests:
    items: Iterable = ()

    def __iter__(self):
        return iter(self.items)


def _identity(value):
    return value


def _worker_init(_index):
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


class BatchStream:
    def __init__(self, snapshot, fanout, runtime):
        self.requests = _Requests()
        self.dataset = _BatchDataset(snapshot, fanout, runtime.backend)
        options = {}
        if runtime.workers:
            options.update(persistent_workers=True, prefetch_factor=runtime.prefetch, worker_init_fn=_worker_init)
        self.loader = DataLoader(self.dataset, batch_size=None, sampler=self.requests,
                                 generator=torch.Generator().manual_seed(0), collate_fn=_identity,
                                 num_workers=runtime.workers, pin_memory=runtime.cuda, **options)

    def __call__(self, requests):
        self.requests.items = requests
        yield from self.loader


def _rss():
    process = psutil.Process()
    total = process.memory_info().rss
    for child in process.children():
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def _probe(runtime, config, snapshot, positions, *, warmup, steps, ram_budget, vram_budget=None):
    runtime.activate()
    torch.manual_seed(config.seed)
    model = MultiFraudGT().to(runtime.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.precision == "fp16")
    stream = BatchStream(snapshot, config.fanout, runtime)
    sync = (lambda: torch.cuda.synchronize(runtime.device)) if runtime.cuda else (lambda: None)
    if runtime.cuda:
        torch.cuda.reset_peak_memory_stats(runtime.device)
    before_rss = max_rss = _rss()
    shm_start = shm_min = _space("/dev/shm")
    report = {}
    stride = max(config.batch_size, config.eval_batch_size)
    for training in (True, False):
        model.train(training)
        size = runtime.train_size if training else runtime.inference_size
        requests = [(positions[(i * stride + np.arange(min(size, len(positions)))) % len(positions)],
                     config.seed, int(training)) for i in range(warmup + steps)]
        loader = iter(stream(requests))
        durations, waits, graph_sizes, estimated_costs, target_total = [], [], [], [], 0
        for index, (target_rows, _, _) in enumerate(requests):
            start = perf_counter()
            batch = next(loader)
            edge_count = sum(edge_index.shape[1] for edge_index in batch.edge_index)
            graph_bytes = sum(tensor.numel() * tensor.element_size() for tensor in
                              (batch.x, batch.target_index, *batch.edge_index, *batch.edge_attr))
            # Bound activations before allocating them. FP32 sparse accumulation
            # and saved backward tensors are the largest per-edge allocations.
            estimated_bytes = edge_count * (12_288 if training else 2_048) + len(batch.x) * 4_096
            if estimated_bytes > (vram_budget if runtime.cuda else ram_budget):
                raise RuntimeError(f"Sampled graph exceeds estimated activation budget ({edge_count:,} edges)")
            batch = runtime.transfer(batch)
            wait = perf_counter() - start
            labels = torch.from_numpy(np.asarray(snapshot.data.binary[target_rows])).to(runtime.device)
            with torch.set_grad_enabled(training), runtime.autocast():
                _, z = model.encode_targets(batch)
                logits = model.detect(z)
                loss = binary_loss(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Benchmark produced a nonfinite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            sync()
            elapsed = perf_counter() - start
            if not training and runtime.precision != "fp32":
                with torch.no_grad():
                    _, fp32_z = model.encode_targets(batch)
                    fp32_score = model.detect(fp32_z).sigmoid()
                amp_score = logits.float().sigmoid()
                error = float((amp_score - fp32_score).abs().max())
                if error > 0.015 or not torch.equal(amp_score > config.binary_threshold,
                                                    fp32_score > config.binary_threshold):
                    raise RuntimeError(f"AMP score/gate comparison failed (max absolute error {error:.5g})")
                report["amp_max_score_error"] = max(error, report.get("amp_max_score_error", 0))
                sync()
            if index >= warmup:
                durations.append(elapsed)
                waits.append(wait)
                graph_sizes.append(graph_bytes)
                estimated_costs.append(estimated_bytes / len(target_rows))
                target_total += len(target_rows)
            max_rss = max(max_rss, _rss())
            if max_rss - before_rss > ram_budget:
                raise RuntimeError("Measured RAM does not leave 15% headroom")
            if shm_start is not None:
                shm_min = min(shm_min, _space("/dev/shm"))
        # Exhaust the stream so persistent prefetch is quiescent before reuse.
        next(loader, None)
        report["train" if training else "inference"] = dict(
            targets_per_second=target_total / sum(durations), p95_seconds=float(np.percentile(durations, 95)),
            mean_loader_wait_seconds=float(np.mean(waits)),
            p95_graph_bytes=float(np.percentile(graph_sizes, 95)),
            p95_estimated_activation_bytes_per_target=float(np.percentile(estimated_costs, 95)))
    archive = io.BytesIO()
    torch.save(model.state_dict(), archive)
    archive.seek(0)
    model.load_state_dict(torch.load(archive, map_location="cpu", weights_only=True))
    return dict(**report, peak_rss=max_rss, incremental_rss=max_rss - before_rss,
                peak_shm=shm_start - shm_min if shm_start is not None else None,
                peak_vram=torch.cuda.max_memory_reserved(runtime.device) if runtime.cuda else None)


def choose_runtime(config, data, environment, *, locked=None):
    snapshot = data.snapshot("train")
    sampler = GraphSampler(snapshot, config.fanout, backend=locked["backend"] if locked else config.sampling_backend)
    backend = sampler.backend
    count = max(1, math.floor(environment["cpu_budget"]))
    train_start, train_end = data.bounds["train"]
    rng = np.random.default_rng(config.seed)
    size = min(train_end - train_start, max(config.batch_size, config.eval_batch_size) * 25)
    positions = train_start + rng.choice(train_end - train_start, size=size, replace=False)
    device = config.device
    if device == "auto":
        device = "cuda:0" if environment["cuda"] else "cpu"
    if device == "cuda":
        device = "cuda:0"
    devices = [device] if device == "cpu" else [device, "cpu"]
    candidates, failures = [], []
    if sampler.fallback_reason:
        failures.append(dict(sampler_backend=backend, error=sampler.fallback_reason))
    if not environment["cuda"] and device != "cpu":
        failures.append(dict(device=device, error="CUDA is unavailable in this process"))
        devices = ["cpu"]
    fixed = locked is not None or config.profile == "reference"
    batch_ceiling = locked["batch_size"] if locked else config.batch_size
    eval_ceiling = locked["eval_batch_size"] if locked else config.eval_batch_size
    largest = min(train_end - train_start, max(batch_ceiling, eval_ceiling))
    sizes = sorted({min(largest, size) for size in (1, 8, 32, 128, 512, 1024, largest)})
    for device in devices:
        cuda = device.startswith("cuda")
        if cuda and int(device.split(":")[1]) >= len(environment["cuda"]):
            failures.append(dict(device=device, error="Requested GPU index is unavailable"))
            continue
        gpu = environment["cuda"][int(device.split(":")[1])] if cuda else None
        if not cuda or config.profile == "reference":
            precisions = ["fp32"]
        else:
            preferred = "bf16" if gpu["capability"][0] >= 8 else "fp16"
            precisions = [preferred, "fp32"] if config.precision == "auto" else list(dict.fromkeys([config.precision, "fp32"]))
        activation_budget = min(environment["available_ram"], gpu["free"]) * 0.85 if cuda else environment["available_ram"] * 0.85
        per_target = None
        for limit in sizes:
            train_size, eval_size = min(limit, batch_ceiling), min(limit, eval_ceiling)
            if per_target and (train_size * per_target[0] > activation_budget
                               or eval_size * per_target[1] > activation_budget):
                failures.append(dict(device=device, execution_batch=limit, error="Projected activation budget exceeded"))
                break
            before = len(candidates)
            for precision in precisions:
                logical_train = batch_ceiling if fixed else train_size
                logical_eval = eval_ceiling if fixed else eval_size
                runtime = Runtime(device, precision, 0, 1, min(8, count), logical_train, logical_eval, backend,
                                  train_size, eval_size)
                try:
                    measured = _probe(runtime, config, snapshot, positions,
                                      warmup=config.benchmark_warmup, steps=config.benchmark_steps,
                                      ram_budget=environment["available_ram"] * 0.85,
                                      vram_budget=gpu["free"] * 0.85 if cuda else None)
                    if cuda and measured["peak_vram"] > gpu["free"] * 0.85:
                        raise RuntimeError("Measured VRAM does not leave 15% headroom")
                    candidates.append((runtime, measured))
                except (RuntimeError, ValueError, IndexError, OSError) as error:
                    failures.append(dict(runtime=asdict(runtime), error=str(error)))
                finally:
                    if cuda:
                        torch.cuda.empty_cache()
            if len(candidates) > before:
                measured = candidates[-1][1]
                per_target = [measured[key]["p95_estimated_activation_bytes_per_target"]
                              for key in ("train", "inference")]
            elif before:
                break
        if candidates:
            break
    if not candidates:
        raise RuntimeError(f"No compatible runtime for the logical batch. Diagnostics: {failures}")
    preferred_candidates = [item for item in candidates if item[0].precision == config.precision]
    baseline, baseline_stats = max(preferred_candidates or candidates, key=lambda item: _throughput(item[1]))
    # Worker heaps are budgeted conservatively. The underlying graph arrays are memory mapped.
    max_workers = min(max(0, count - 1), 8)
    workers = [n for n in (1, 2, 4, 8) if n <= max_workers] if config.workers == "auto" else [config.workers]
    shm = environment["shm_available"]
    for worker_count in workers:
        if not worker_count:
            continue
        for prefetch in (1, 2):
            estimated_worker_memory = max(32 * 2**20, *(baseline_stats[key]["p95_graph_bytes"]
                                                       for key in ("train", "inference")))
            if worker_count * prefetch * estimated_worker_memory > environment["available_ram"] * 0.5:
                continue
            if shm is not None and worker_count * prefetch * estimated_worker_memory > shm * 0.7:
                continue
            runtime = replace(baseline, workers=worker_count, prefetch=prefetch,
                              threads=max(1, min(8, count - worker_count)))
            try:
                free = environment["cuda"][int(runtime.device.split(":")[1])]["free"] if runtime.cuda else None
                measured = _probe(runtime, config, snapshot, positions,
                                  warmup=config.benchmark_warmup, steps=config.benchmark_steps,
                                  ram_budget=environment["available_ram"] * 0.85,
                                  vram_budget=free * 0.85 if free is not None else None)
                if shm and measured["peak_shm"] > shm * 0.85:
                    raise RuntimeError("Measured worker shared memory exceeds budget")
                if free is not None and measured["peak_vram"] > free * 0.85:
                    raise RuntimeError("Measured worker VRAM exceeds budget")
                candidates.append((runtime, measured))
            except (RuntimeError, ValueError, IndexError, OSError, psutil.Error) as error:
                failures.append(dict(runtime=asdict(runtime), error=str(error)))
    pool = [item for item in candidates if item[0].precision == baseline.precision] if preferred_candidates else candidates
    eligible = pool if config.workers == "auto" else [item for item in pool if item[0].workers == config.workers]
    selected, stats = max(eligible or pool, key=lambda item: _throughput(item[1]))
    selected.activate()
    if not eligible:
        failures.append(dict(error="Manual worker count exceeded available resources or failed the probe",
                             requested_workers=config.workers))
    estimates = {
        "binary_training_budget_hours": selected.batch_size * config.binary_batches_per_epoch
        * config.binary_epochs / stats["train"]["targets_per_second"] / 3600,
        "binary_first_sweep_hours": (train_end - train_start) / stats["train"]["targets_per_second"] / 3600,
        "typology_training_budget_hours": data.split_manifest["splits"]["train"]["positive_count"]
        * config.typology_epochs / stats["train"]["targets_per_second"] / 3600,
        "final_evaluation_hours": sum(data.bounds[split][1] - data.bounds[split][0] for split in ("val", "test"))
        / stats["inference"]["targets_per_second"] / 3600,
    }
    return selected, dict(selected=asdict(selected), runtime_diagnostics=environment, estimates=estimates,
                          candidates=[dict(runtime=asdict(profile), **result) for profile, result in candidates],
                          failures=failures)


def _throughput(result):
    return math.sqrt(result["train"]["targets_per_second"] * result["inference"]["targets_per_second"])
