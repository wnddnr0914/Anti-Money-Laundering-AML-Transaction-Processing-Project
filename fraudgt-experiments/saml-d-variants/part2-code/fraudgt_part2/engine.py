from __future__ import annotations

import gc
import hashlib
import math
import random
import time
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import FraudGT
from .runtime import RuntimeSettings, is_memory_error, rss_bytes


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def capture_rng(device):
    return {
        "python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    cuda_state = state["cuda"]
    if device.type == "cuda" and cuda_state and len(cuda_state) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([tensor.cpu() for tensor in cuda_state])


def train_order(data, config, epoch):
    rows = data.indices("train")
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, epoch]))
    return rng.permutation(rows)[:config.train_batches * config.batch_size]


def step_due(completed_batch, loader_length, accumulation):
    """Apply the pinned loop's condition to its already-incremented counter."""
    return (completed_batch + 1) % accumulation == 0 or completed_batch + 1 == loader_length


def weighted_loss(logits, target, class_weights):
    weight = torch.where(target == 1, class_weights[1], class_weights[0])
    return F.binary_cross_entropy_with_logits(logits, target, weight=weight)


def new_optimizer(model, config):
    return torch.optim.AdamW(model.optimizer_groups(config.weight_decay), lr=config.learning_rate, foreach=False)


def new_scheduler(optimizer, config):
    def lr_factor(epoch):
        if epoch < config.warmup_epochs:
            return max(1e-6, epoch / max(1, config.warmup_epochs))
        progress = (epoch - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def _worker_threads(_worker):
    torch.set_num_threads(1)


class _SampleJobs(Dataset):
    def __init__(self, sampler, order, split, epoch, batch_size, microbatch, offset):
        self.sampler = sampler
        self.order = order[offset * batch_size:]
        self.split = split
        self.epoch = epoch
        self.batch_size = batch_size
        self.microbatch = min(microbatch, batch_size)
        self.pieces = math.ceil(batch_size / self.microbatch)

    def __len__(self):
        full, remainder = divmod(len(self.order), self.batch_size)
        return full * self.pieces + math.ceil(remainder / self.microbatch)

    def __getitem__(self, job):
        batch, piece = divmod(job, self.pieces)
        left = batch * self.batch_size + piece * self.microbatch
        right = min(left + self.microbatch, (batch + 1) * self.batch_size)
        rows = self.order[left:right]
        graph = self.sampler.batch(rows, split=self.split, epoch=self.epoch)
        return graph


def sample_loader(sampler, order, split, epoch, batch_size, settings, offset=0):
    jobs = _SampleJobs(sampler, order, split, epoch, batch_size, settings.microbatch_size, offset)
    options = {}
    if settings.workers:
        options.update(prefetch_factor=settings.prefetch_factor or 1,
                       persistent_workers=settings.persistent_workers, worker_init_fn=_worker_threads)
    # Worker startup uses this generator rather than the experiment's dropout RNG.
    loader = DataLoader(jobs, batch_size=None, num_workers=settings.workers,
                        pin_memory=settings.pin_memory, generator=torch.Generator().manual_seed(42), **options)
    return iter(loader)


def _graphs(loader, rows, data, settings, device):
    for start in range(0, len(rows), settings.microbatch_size):
        fragment = rows[start:start + settings.microbatch_size]
        graph = next(loader)
        if not np.array_equal(graph.query_id.cpu().numpy(), data.edge_id[fragment]):
            raise RuntimeError("The sampler changed the requested query IDs or their order")
        yield graph.to(device, non_blocking=settings.non_blocking), fragment


def _smaller(settings):
    if settings.workers and (settings.prefetch_factor or 1) > 1:
        return replace(settings, prefetch_factor=1)
    if settings.fixed_batching:
        raise RuntimeError(f"Fixed loader settings exceeded available memory: {settings.workers} workers, "
                           f"microbatch {settings.microbatch_size}")
    if settings.workers:
        workers = settings.workers // 2
        return replace(settings, workers=workers, prefetch_factor=1 if workers else None,
                       persistent_workers=settings.persistent_workers and workers > 0)
    if settings.microbatch_size > 1:
        return replace(settings, microbatch_size=max(1, settings.microbatch_size // 2))
    raise RuntimeError("A physical batch of one transaction exceeded available memory")


def _release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _gradients(model):
    return {name: param.grad.detach().to(device="cpu", copy=True)
            for name, param in model.named_parameters() if param.grad is not None}


def _restore_gradients(model, gradients):
    for name, param in model.named_parameters():
        param.grad = gradients[name].to(param.device, copy=True) if name in gradients else None


def _logical_train(model, loader, rows, data, settings, device, weights):
    for graph, fragment in _graphs(loader, rows, data, settings, device):
        target = torch.as_tensor(data.labels[fragment], device=device, dtype=torch.float32)
        loss = weighted_loss(model(graph), target, weights)
        (loss * (len(fragment) / len(rows))).backward()


@torch.inference_mode()
def _logical_eval(model, loader, rows, data, settings, device):
    return np.concatenate([model(graph).sigmoid().cpu().numpy()
                           for graph, _ in _graphs(loader, rows, data, settings, device)])


def evaluate_scores(model, sampler, data, rows, split, config, settings, device, on_settings):
    model.eval()
    scores = np.empty(len(rows), dtype=np.float32)
    loader = None
    started = time.monotonic()
    torch.set_num_threads(settings.torch_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch, start in enumerate(range(0, len(rows), config.batch_size)):
        fragment = rows[start:start + config.batch_size]
        while True:
            try:
                if loader is None:
                    loader = sample_loader(sampler, rows, split, 0, config.batch_size, settings, batch)
                scores[start:start + len(fragment)] = _logical_eval(model, loader, fragment, data, settings, device)
                break
            except (RuntimeError, MemoryError, OSError) as error:
                if not is_memory_error(error):
                    raise
            loader = None
            _release(device)
            settings = _smaller(settings)
            on_settings(settings)
    elapsed = time.monotonic() - started
    return scores, {
        "seconds": elapsed, "transactions_per_second": len(rows) / max(elapsed, 1e-9),
        "peak_ram_bytes": rss_bytes(),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }, settings


def profile_benchmark(data, sampler, config, variant, *, device, training):
    rows = data.indices("train")
    degrees = np.bincount(data.graph.dst[rows])
    dense = rows[np.argmax(degrees[data.graph.dst[rows]])]

    def benchmark(settings: RuntimeSettings, warmup, measured):
        seed_run(config.seed)
        torch.set_num_threads(settings.torch_threads)
        model = FraudGT(variant, **config.model_options()).to(device)
        model.train(training)
        optimizer = new_optimizer(model, config) if training else None
        order = generator_for_profile(rows, dense, config, warmup + measured)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        loader = sample_loader(sampler, order, "train", 0, config.batch_size, settings)
        startup = time.monotonic() - started
        rates = []
        ram = rss_bytes()
        for index, start in enumerate(range(0, len(order), config.batch_size)):
            selected = order[start:start + config.batch_size]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.monotonic()
            if training:
                optimizer.zero_grad(set_to_none=True)
                _logical_train(model, loader, selected, data, settings, device, config.class_weights)
                if index == 0 or step_due(index + 1, config.train_batches, config.accumulation):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
                    optimizer.step()
            else:
                _logical_eval(model, loader, selected, data, settings, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if index >= warmup:
                rates.append(len(selected) / max(time.monotonic() - started, 1e-9))
            ram = max(ram, rss_bytes())
        return {"throughput": rates, "startup_seconds": startup,
                "read_seconds": None, "peak_ram_bytes": ram,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}

    return benchmark


def generator_for_profile(rows, dense, config, count):
    # Candidate comparisons use identical samples, including early and busy accounts.
    profile_rng = np.random.default_rng(config.seed)
    size = min(config.batch_size, len(rows))
    order = np.concatenate([profile_rng.choice(rows, size, replace=False) for _ in range(count)])
    order[0] = rows[0]
    if len(order) > 1:
        order[1] = dense
    if size != config.batch_size:
        order = np.resize(order, count * config.batch_size)
    return order


def fit(model, sampler, data, config, settings, device, store, identity, validate, on_settings, on_epoch):
    optimizer = new_optimizer(model, config)
    scheduler = new_scheduler(optimizer, config)
    cursor = {"epoch": 0, "batch": 0, "step": 0, "phase": "train", "best_f1": None, "best_epoch": None,
              "early_stopped": False,
              "train_seconds": 0.0, "validation_seconds": 0.0, "train_n": 0, "batches_since_step": 0,
              "peak_ram_bytes": 0, "peak_vram_bytes": 0}
    saved = store.load("last", map_location="cpu")
    if saved:
        state, manifest = saved
        if state["identity"] != identity:
            raise ValueError("Checkpoint fingerprints do not match this run's inputs and settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        cursor.update(state["cursor"])
        if cursor["step"]:
            # LambdaLR also checks the current optimizer instance before the first epoch transition.
            optimizer._opt_called = True
        _restore_gradients(model, state["gradients"])
        restore_rng(state["rng"], device)
        print(f"Recovered {manifest['id']} at epoch {cursor['epoch'] + 1}, next logical batch {cursor['batch'] + 1}, step {cursor['step']}", flush=True)
    last_saved_at = time.monotonic()
    last_saved_step = cursor["step"]

    def save(kind, order=None):
        position = cursor["batch"] * config.batch_size
        state = {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "cursor": dict(cursor), "rng": capture_rng(device),
                 "gradients": _gradients(model), "sampler_cursor": cursor["batch"],
                 "order_fingerprint": _order_hash(order) if order is not None else None,
                 "next_edge_id": int(data.edge_id[order[position]]) if order is not None and position < len(order) else None,
                 "device": str(device), "runtime_settings": asdict(settings)}
        return store.save(kind, state, step=cursor["step"], epoch=cursor["epoch"])

    if saved is None:
        save("last", train_order(data, config, 0))
    torch.set_num_threads(settings.torch_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while cursor["epoch"] < config.epochs and not cursor["early_stopped"]:
        epoch = cursor["epoch"]
        completed_epoch = epoch + 1
        epoch_started = time.monotonic()
        order = train_order(data, config, epoch)
        if saved and state["order_fingerprint"] and _order_hash(order) != state["order_fingerprint"]:
            raise ValueError("Recovered training order does not match the checkpoint")
        saved = None
        batch_count = math.ceil(len(order) / config.batch_size)
        if cursor["phase"] == "train":
            model.train()
            torch.set_num_threads(settings.torch_threads)
            loader = None
            while cursor["batch"] < batch_count:
                batch = cursor["batch"]
                rows = order[batch * config.batch_size:(batch + 1) * config.batch_size]
                rollback = (_gradients(model), capture_rng(device))
                optimizer_rollback = None
                will_step = step_due(batch + 1, config.train_batches, config.accumulation)
                began = time.monotonic()
                try:
                    if loader is None:
                        loader = sample_loader(sampler, order, "train", epoch, config.batch_size, settings, batch)
                    _logical_train(model, loader, rows, data, settings, device, config.class_weights)
                    if will_step:
                        optimizer_rollback = ({key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()},
                                              _cpu_optimizer_state(optimizer))
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                except (RuntimeError, MemoryError, OSError) as error:
                    if not is_memory_error(error):
                        raise
                else:
                    cursor["batch"] += 1
                    cursor["batches_since_step"] += 1
                    cursor["train_n"] += len(rows)
                    cursor["train_seconds"] += time.monotonic() - began
                    # The wrapper advertises the configured limit, even if its source is shorter.
                    if will_step:
                        cursor["step"] += 1
                        cursor["batches_since_step"] = 0
                        if (cursor["step"] - last_saved_step >= config.checkpoint_steps or
                                time.monotonic() - last_saved_at >= config.checkpoint_seconds):
                            save("last", order)
                            last_saved_at, last_saved_step = time.monotonic(), cursor["step"]
                    continue
                loader = None
                _release(device)
                if optimizer_rollback is not None:
                    weights, optimizer_state = optimizer_rollback
                    model.load_state_dict(weights)
                    optimizer.state.clear()
                    optimizer.load_state_dict(optimizer_state)
                _restore_gradients(model, rollback[0])
                restore_rng(rollback[1], device)
                try:
                    settings = _smaller(settings)
                except RuntimeError:
                    save("last", order)
                    raise
                on_settings(settings)
            # The original loop clears an unstepped tail at the next epoch's start.
            optimizer.zero_grad(set_to_none=True)
            cursor["batches_since_step"] = 0
            cursor["peak_ram_bytes"] = max(cursor["peak_ram_bytes"], rss_bytes())
            if device.type == "cuda":
                cursor["peak_vram_bytes"] = max(cursor["peak_vram_bytes"], torch.cuda.max_memory_allocated(device))
            loader = None
            evaluate = completed_epoch == 1 or completed_epoch % config.eval_period == 0 or completed_epoch == config.epochs
            cursor["phase"] = "validate" if evaluate else "epoch_end"
        if cursor["phase"] == "validate":
            started = time.monotonic()
            f1 = validate(model)
            cursor["validation_seconds"] += time.monotonic() - started
            if f1 is not None:
                if cursor["best_f1"] is None or f1 > cursor["best_f1"]:
                    cursor["best_f1"], cursor["best_epoch"] = f1, completed_epoch
                    save("best", order)
                elif completed_epoch < config.epochs:
                    cursor["early_stopped"] = completed_epoch - cursor["best_epoch"] >= config.early_stopping_patience_epochs
        scheduler.step()
        cursor.update(epoch=completed_epoch, batch=0, phase="train")
        finished = cursor["early_stopped"] or completed_epoch == config.epochs
        if finished or completed_epoch % config.checkpoint_epochs == 0:
            next_order = None if finished else train_order(data, config, completed_epoch)
            save("last", next_order)
            last_saved_at, last_saved_step = time.monotonic(), cursor["step"]
        on_epoch(dict(cursor), time.monotonic() - epoch_started)
    if store.latest("final") is None:
        save("final")
    return cursor


def _order_hash(order):
    return hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()


def _cpu_optimizer_state(optimizer):
    state = optimizer.state_dict()
    return {"param_groups": deepcopy(state["param_groups"]), "state": {
        param: {key: value.detach().to("cpu", copy=True) if torch.is_tensor(value) else deepcopy(value)
                for key, value in values.items()}
        for param, values in state["state"].items()
    }}
