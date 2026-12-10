import bisect
import copy
import math
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .batch import collate_queries
from .data import load_transactions
from .evaluate import score_metrics
from .features import build_features
from .model import MultiFraudGT
from .runtime import is_oom, memory_peaks, synchronize, tune
from .sampler import CausalIndex
from .storage import write_json


class BatchMemoryExhausted(RuntimeError):
    def __init__(self, stage, batch, settings):
        self.stage = stage
        self.batch = batch
        super().__init__(f"{stage} batch {batch} exhausted available memory with "
                         f"workers={settings.workers}, microbatch={settings.microbatch}")


def _smaller_loader(settings, stage, batch):
    try:
        return settings.smaller()
    except RuntimeError as error:
        raise BatchMemoryExhausted(stage, batch, settings) from error


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, torch.tensor(keys.astype(np.int64)), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((algorithm, keys.cpu().numpy().astype(np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        for index, generator in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(generator.cpu(), index)


def weighted_bce(logits, labels):
    return F.binary_cross_entropy_with_logits(logits, labels, weight=1.0 + 5.0 * labels)


def upstream_should_step(logical_index, logical_count, accumulation):
    # The source increments it before using (it + 1) and backpropagates the unscaled loss.
    return (logical_index + 2) % accumulation == 0 or logical_index + 2 == logical_count


def optimizer_and_scheduler(model, config):
    opt = config["optim"]
    candidates = filter(lambda pair: pair[1].requires_grad, model.named_parameters())
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    groups = [
        {"params": [p for name, p in candidates if not any(key in name for key in no_decay)],
         "weight_decay": float(opt["weight_decay"])},
        # The original optimizer receives a one-pass filter from GraphGym.
        {"params": [p for name, p in candidates if any(key in name for key in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=float(opt["base_lr"]), foreach=False)
    warmup, epochs = opt["num_warmup_epochs"], opt["max_epoch"]

    def multiplier(epoch):
        if epoch < warmup:
            return max(1e-6, epoch / max(1, warmup))
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return max(0.0, (1.0 + math.cos(math.pi * progress)) * 0.5)

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _gradients(model):
    return {name: param.grad.detach().to("cpu", copy=True)
            for name, param in model.named_parameters() if param.grad is not None}


def _restore_gradients(model, gradients):
    for name, param in model.named_parameters():
        param.grad = gradients[name].to(param.device, copy=True) if name in gradients else None


def logical_batches(rows, size, limit=None):
    count = (len(rows) + size - 1) // size
    if limit is not None:
        count = min(count, limit)
    return [rows[index * size:(index + 1) * size] for index in range(count)]


def training_order(train_rows, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(train_rows)


def validation_order(val_rows, config):
    count = config["val"]["iter_per_epoch"] * config["train"]["batch_size"]
    return np.random.default_rng(config["seed"]).permutation(val_rows)[:count]


class BatchSource:
    def __init__(self, transactions, index, features, *, local, feature_options, seed, fanouts):
        self.loaded = (transactions, index, features)
        self.local = local
        self.feature_options = feature_options
        self.seed = seed
        self.fanouts = fanouts

    def __getstate__(self):
        return dict(self.__dict__, loaded=None)

    def collate(self, rows, split):
        if self.loaded is None:
            tx = load_transactions(self.local / "transactions").transactions
            index = CausalIndex.load(tx, self.local / "csr")
            features = build_features(tx, index, **self.feature_options)
            self.loaded = (tx, index, features)
        return collate_queries(
            *self.loaded, rows, split=split, seed=self.seed, fanouts=self.fanouts,
        )


class _PhysicalBatches:
    def __init__(self, logical, source, split, size):
        self.logical = logical
        self.source = source
        self.split = split
        self.size = size
        self.offsets = [0]
        for rows in logical:
            self.offsets.append(self.offsets[-1] + (len(rows) + size - 1) // size)

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        group = bisect.bisect_right(self.offsets, index) - 1
        offset = (index - self.offsets[group]) * self.size
        rows = self.logical[group][offset:offset + self.size]
        return rows, self.source.collate(rows, self.split)


class _Identity:
    def __call__(self, value):
        return value


def batch_iterator(logical, source, split, settings):
    batches = _PhysicalBatches(logical, source, split, settings.microbatch)
    loader = DataLoader(
        batches, batch_size=None, num_workers=settings.workers,
        prefetch_factor=settings.prefetch or None, persistent_workers=settings.workers > 0,
        pin_memory=settings.pin_memory, collate_fn=_Identity(),
        generator=torch.Generator().manual_seed(source.seed),
    )
    return iter(loader)


def _check_ids(batch, rows, source):
    expected = source.loaded[0].edge_id[rows]
    if not np.array_equal(batch.query_id.numpy(), expected):
        raise RuntimeError("Returned query IDs differ from the requested transaction IDs")


def _logical_forward(iterator, model, rows, labels, source, device, settings, *, train):
    remaining = len(rows)
    probability = []
    while remaining:
        physical_rows, batch = next(iterator)
        start = len(rows) - remaining
        stop = start + len(physical_rows)
        if not np.array_equal(physical_rows, rows[start:stop]):
            raise RuntimeError("Data loader returned transactions in the wrong order")
        _check_ids(batch, physical_rows, source)
        remaining -= len(physical_rows)
        graph = batch.to(device, non_blocking=settings.pin_memory)
        logits = model(graph)
        if train:
            y = torch.as_tensor(labels[physical_rows], dtype=torch.float32, device=device)
            (weighted_bce(logits, y) * (len(physical_rows) / len(rows))).backward()
        else:
            probability.append(logits.sigmoid().cpu().numpy())
        del graph, logits, batch
    if not train:
        return np.concatenate(probability)


def profile_settings(source, labels, train_rows, config, device, diagnosis, *, microbatch,
                     workers, enabled, phases):
    logical_size = config["train"]["batch_size"]
    rng = np.random.default_rng(config["seed"])
    history = source.loaded[0]
    crowded = np.bincount(history.src[train_rows], minlength=history.num_nodes)
    top = train_rows[np.argsort(-crowded[history.src[train_rows]], kind="stable")[:logical_size]]
    sample = [np.concatenate((
        train_rows[:max(1, logical_size // 8)],
        top[:max(1, logical_size // 4)],
        rng.choice(train_rows, min(logical_size, len(train_rows)), replace=False),
    ))[:logical_size] for _ in range(13)] if enabled else []

    def measure(settings, phase):
        train = phase == "train"
        seed_all(config["seed"])
        torch.set_num_threads(max(1, diagnosis["effective_cores"] - settings.workers))
        model = MultiFraudGT(source.loaded[2].edge_dim).to(device).train(train)
        optimizer, _ = optimizer_and_scheduler(model, config)
        startup = time.perf_counter()
        iterator = batch_iterator(sample, source, "train", settings)
        first = next(iterator)
        startup = time.perf_counter() - startup
        from itertools import chain

        iterator = chain((first,), iterator)
        elapsed = []
        with torch.set_grad_enabled(train):
            for step, rows in enumerate(sample):
                synchronize(device)
                started = time.perf_counter()
                _logical_forward(iterator, model, rows, labels, source, device, settings, train=train)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    model.zero_grad(set_to_none=True)
                synchronize(device)
                if step >= 3:
                    elapsed.append(time.perf_counter() - started)
        return elapsed, [len(rows) for rows in sample[3:]], startup

    result = {}
    for phase in phases:
        result[phase] = tune(
            lambda settings: measure(settings, phase), device, microbatch=microbatch,
            workers=workers, enabled=enabled,
        )
    seed_all(config["seed"])
    return result


@torch.inference_mode()
def predict(model, rows, source, labels, split, config, device, settings):
    model.eval()
    scores = []
    start = time.perf_counter()
    logical = logical_batches(rows, config["train"]["batch_size"])
    cursor = 0
    while cursor < len(logical):
        iterator = None
        try:
            iterator = batch_iterator(logical[cursor:], source, split, settings)
            for group in logical[cursor:]:
                scores.append(_logical_forward(
                    iterator, model, group, labels, source, device, settings, train=False,
                ))
                cursor += 1
        except (RuntimeError, MemoryError, OSError) as error:
            if not is_oom(error):
                raise
        else:
            continue
        finally:
            del iterator
        settings = _smaller_loader(settings, split, cursor)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{split} memory recovery at batch {cursor}: {asdict(settings)}", flush=True)
    synchronize(device)
    return np.concatenate(scores), time.perf_counter() - start, settings


def train_model(source, dataset, train_rows, val_rows, config, device, store, settings,
                infer_settings, runtime_path, resource_log, progress_path):
    model = MultiFraudGT(source.loaded[2].edge_dim).to(device)
    optimizer, scheduler = optimizer_and_scheduler(model, config)
    state, _ = store.latest("last", device="cpu")
    if state is None:
        state = {
            "epoch": 0, "next_batch": 0, "step": 0, "best_epoch": None, "val_f1": None,
            "best_id": None, "train_seconds": 0.0, "validation_seconds": 0.0,
            "checkpoint_seconds": 0.0, "transaction_count": 0, "epoch_times": [],
        }
    else:
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state.pop("scheduler"))
        if state["step"]:
            # LambdaLR's first-step warning guard is process-local in PyTorch.
            optimizer._opt_called = True
        _restore_gradients(model, state.pop("gradients"))
        restore_rng(state.pop("rng"), device)
        print(f"Resume at epoch {state['epoch'] + 1}, batch {state['next_batch']}, step {state['step']}",
              flush=True)
    epochs = config["optim"]["max_epoch"]
    train_cfg = config["train"]
    experiment = config["experiment"]
    last_save_step = state["step"]
    last_save_time = time.monotonic()

    def checkpoint(kind):
        nonlocal last_save_step, last_save_time
        started = time.perf_counter()
        payload = {
            **state, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "gradients": _gradients(model), "rng": rng_state(device),
            "parallel_device": str(device), "identity": store.identity,
        }
        metadata = store.save(kind, payload)
        state["checkpoint_seconds"] += time.perf_counter() - started
        if kind == "last":
            last_save_step, last_save_time = state["step"], time.monotonic()
        return metadata

    for epoch in range(state["epoch"], epochs):
        epoch_started = time.perf_counter()
        model.train()
        logical = logical_batches(
            training_order(train_rows, config["seed"], epoch),
            train_cfg["batch_size"], train_cfg["iter_per_epoch"],
        )
        if state["next_batch"] == 0:
            optimizer.zero_grad(set_to_none=True)
        cursor = state["next_batch"]
        resumed_after_training = cursor == len(logical)
        while cursor < len(logical):
            iterator = None
            retry = False
            try:
                try:
                    iterator = batch_iterator(logical[cursor:], source, "train", settings)
                except (RuntimeError, MemoryError, OSError) as error:
                    if not is_oom(error):
                        raise
                    retry = True
                for group in logical[cursor:] if not retry else ():
                    start = time.perf_counter()
                    before_rng = rng_state(device)
                    before_grads = _gradients(model)
                    before_update = None
                    do_step = upstream_should_step(cursor, len(logical), config["optim"]["batch_accumulation"])
                    try:
                        _logical_forward(iterator, model, group, dataset.labels, source,
                                         device, settings, train=True)
                        if do_step:
                            before_update = (
                                {name: value.detach().to("cpu", copy=True)
                                 for name, value in model.state_dict().items()},
                                _optimizer_snapshot(optimizer),
                            )
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), config["optim"]["clip_grad_norm_value"],
                            )
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            state["step"] += 1
                    except (RuntimeError, MemoryError, OSError) as error:
                        if not is_oom(error):
                            raise
                        retry = True
                    if retry:
                        if before_update is not None:
                            model.load_state_dict(before_update[0])
                            optimizer.load_state_dict(before_update[1])
                        _restore_gradients(model, before_grads)
                        restore_rng(before_rng, device)
                        break
                    cursor += 1
                    state["next_batch"] = cursor
                    state["transaction_count"] += len(group)
                    state["train_seconds"] += time.perf_counter() - start
                    if do_step and (
                        state["step"] - last_save_step >= experiment["checkpoint_steps"]
                        or time.monotonic() - last_save_time >= experiment["checkpoint_seconds"]
                    ):
                        checkpoint("last")
            finally:
                del iterator
            if retry:
                try:
                    settings = _smaller_loader(settings, "train", cursor)
                except BatchMemoryExhausted:
                    checkpoint("last")
                    write_json(progress_path, {
                        "status": "paused_out_of_memory", "epoch": epoch + 1,
                        "next_batch": cursor, "step": state["step"], "stage": "training",
                    })
                    raise
                torch.set_num_threads(max(1, resource_log["diagnostics"]["effective_cores"] - settings.workers))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"Training memory recovery at batch {cursor}: {asdict(settings)}", flush=True)
        epoch_number = epoch + 1
        validate = epoch_number in (1, epochs) or epoch_number % 10 == 0
        if validate and not resumed_after_training:
            checkpoint("last")
        scheduler.step()
        val_metrics = None
        if validate:
            try:
                scores, elapsed, infer_settings = predict(
                    model, val_rows, source, dataset.labels, "val", config, device, infer_settings,
                )
            except BatchMemoryExhausted as error:
                write_json(progress_path, {
                    "status": "paused_out_of_memory", "epoch": epoch_number,
                    "next_batch": cursor, "step": state["step"], "stage": "validation",
                    "next_validation_batch": error.batch,
                })
                raise
            state["validation_seconds"] += elapsed
            val_metrics = score_metrics(dataset.labels[val_rows], scores, experiment["threshold"])
            current = val_metrics["F1"]
            previous = state["val_f1"]
            if state["best_epoch"] is None or (current is not None and (previous is None or current > previous)):
                state["best_epoch"], state["val_f1"] = epoch_number, current
                state["best_id"] = checkpoint("best")["id"]
        state["epoch"] = epoch_number
        state["next_batch"] = 0
        state["epoch_times"].append(time.perf_counter() - epoch_started)
        if epoch_number in (1, epochs) or epoch_number % 10 == 0:
            checkpoint("last")
        resource_log["current_settings"] = {"train": asdict(settings), "inference": asdict(infer_settings)}
        resource_log["observed_peak"] = memory_peaks(device)
        write_json(runtime_path, resource_log)
        remaining = epochs - epoch_number
        progress = {
            "status": "training" if remaining else "trained", "epoch": epoch_number,
            "next_batch": 0, "step": state["step"], "lr": scheduler.get_last_lr()[0],
            "val_f1": None if val_metrics is None else val_metrics["F1"],
            "remaining_epoch_seconds_estimate": state["epoch_times"][0] * remaining,
            "best_epoch": state["best_epoch"],
        }
        write_json(progress_path, progress)
        print(progress, flush=True)
        if epoch_number - state["best_epoch"] >= 100:
            print(f"Early stopping at epoch {epoch_number} (best_epoch={state['best_epoch']})", flush=True)
            break
    if store.latest("final", load=False)[1] is None:
        checkpoint("final")
    return state, infer_settings


def _optimizer_snapshot(optimizer):
    result = optimizer.state_dict()
    result["state"] = {
        key: {field: value.detach().to("cpu", copy=True) if torch.is_tensor(value) else copy.deepcopy(value)
              for field, value in entry.items()}
        for key, entry in result["state"].items()
    }
    return result
