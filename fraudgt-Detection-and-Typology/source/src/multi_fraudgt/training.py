from dataclasses import asdict, dataclass
import hashlib
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .data import TYPE_NAMES
from .evaluation import binary_metrics, typology_metrics
from .model import MultiFraudGT, binary_loss
from .runtime import BatchStream, seed_for
from .storage import append_jsonl, read_json


@dataclass
class Cursor:
    epoch: int = 0
    batch: int = 0
    optimizer_steps: int = 0
    best_metric: float = -1.0
    patience: int = 0
    evaluated: bool = False
    loss_sum: float = 0.0
    targets: int = 0
    trained_targets: int = 0
    missing_targets: int = 0
    elapsed_seconds: float = 0.0
    completed_sweeps: int = 0
    next_sweep_batch: int = 0
    unique_train_targets: int = 0
    sampling_round: int = 0
    execution_batch_size: int = 0
    eval_execution_batch_size: int = 0


def training_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _rng_state(cuda):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if cuda else [])


def _restore_rng(state, cuda):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if cuda and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def cosine_schedule(optimizer, warmup, total):
    def scale(epoch):
        if epoch < warmup:
            return max(1e-6, epoch / max(1, warmup))
        progress = (epoch - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def binary_optimizer(model, config):
    parameters = list(model.encoder.named_parameters()) + list(model.binary_head.named_parameters())
    # Group all parameters explicitly. The upstream filter is consumed while
    # constructing the first group, which accidentally leaves out the biases.
    regular = [param for name, param in parameters if not name.endswith(".bias")]
    exempt = [param for name, param in parameters if name.endswith(".bias")]
    return torch.optim.AdamW([{"params": regular, "weight_decay": config.weight_decay},
                              {"params": exempt, "weight_decay": 0.0}], lr=config.learning_rate)


def step_boundary(batch, batch_count, accumulation, rule):
    """Return whether the optimizer updates after this one-based logical batch."""
    if rule == "official":
        return (batch + 1) % accumulation == 0 or batch + 1 == batch_count
    return batch % accumulation == 0 or batch == batch_count


class BinarySweep:
    """Deterministic train permutations that run independently of scheduler epochs."""

    def __init__(self, bounds, batch_size, seed):
        self.start, stop = bounds
        self.count = stop - self.start
        if self.count < 1:
            raise ValueError("Training requires at least one transaction")
        self.batch_size = batch_size
        self.seed = seed
        self.batches_per_sweep = math.ceil(self.count / self.batch_size)
        self.sweep = None
        self.order = None

    def batches(self, start, stop):
        for batch in range(start, stop):
            sweep, offset = divmod(batch, self.batches_per_sweep)
            if sweep != self.sweep:
                rng = np.random.default_rng(seed_for(self.seed, 1, sweep))
                self.order = self.start + rng.permutation(self.count)
                self.sweep = sweep
            first = offset * self.batch_size
            yield self.order[first:first + self.batch_size]

    def update_progress(self, cursor, completed_batches):
        cursor.completed_sweeps, cursor.next_sweep_batch = divmod(completed_batches, self.batches_per_sweep)
        cursor.unique_train_targets = self.count if cursor.completed_sweeps else cursor.next_sweep_batch * self.batch_size

    def presentation_count(self, completed_batches):
        sweeps, batches = divmod(completed_batches, self.batches_per_sweep)
        return sweeps * self.count + batches * self.batch_size


def _split_batches(positions, size):
    for index in range(0, len(positions), size):
        yield positions[index:index + size]


def _step_ranges(first, count, config, binary):
    for batch in range(first + 1, count + 1):
        # The official loop loses an accumulated tail when its arithmetic does
        # not step at the final batch. Flush it so every train target contributes.
        if not binary or batch == count or step_boundary(batch, count, config.accumulation, config.accumulation_rule):
            yield first, batch
            first = batch


def type_support(data):
    counts = np.asarray(data.split_manifest["splits"]["train"]["type_counts"], dtype=np.int64)
    observed = counts > 0
    if not observed.any():
        raise ValueError("No labelled typologies are present in train")
    weights = np.zeros(len(TYPE_NAMES), dtype=np.float32)
    weights[observed] = 1 / np.sqrt(counts[observed])
    weights[observed] /= weights[observed].mean()
    return observed, weights


def _module_hash(*modules):
    checksum = hashlib.sha256()
    for module in modules:
        for name, tensor in module.state_dict().items():
            checksum.update(name.encode())
            checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def _state(model, stage):
    if stage == "binary":
        return dict(encoder=model.encoder.state_dict(), binary_head=model.binary_head.state_dict())
    return dict(type_head=model.type_head.state_dict())


def load_modules(model, state):
    for name, params in state.items():
        getattr(model, name).load_state_dict(params)


def _freeze(model):
    for module in (model.encoder, model.binary_head):
        module.eval().requires_grad_(False)
        module.zero_grad(set_to_none=True)


@torch.no_grad()
def _validate(model, data, stream, runtime, config, stage, mask, size):
    start, stop = data.bounds["val"]
    true_binary = np.asarray(data.binary[start:stop])
    if not ((true_binary == 0).any() and (true_binary == 1).any()):
        raise ValueError(f"Validation needs positive and negative transactions (support: {int(true_binary.sum())}/{len(true_binary)})")
    positions = (np.arange(start, stop, dtype=np.int64) if stage == "binary"
                 else start + np.flatnonzero(true_binary == 1))
    requests = [(rows, config.seed, 0) for rows in _split_batches(positions, size)]
    outputs, actual_types = [], []
    model.eval()
    for (target_rows, _, _), batch in zip(requests, stream(requests), strict=True):
        with runtime.autocast():
            _, embeddings = model.encode_targets(runtime.transfer(batch))
            if stage == "binary":
                outputs.append(model.detect(embeddings).float().sigmoid().cpu().numpy())
            else:
                types = np.asarray(data.type_id[target_rows])
                logits = model.classify_type(embeddings).float()
                outputs.append(logits.masked_fill(~mask, -torch.inf).argmax(dim=1).cpu().numpy())
                actual_types.append(types)
    if stage == "binary":
        metrics = binary_metrics(true_binary, np.concatenate(outputs), config.binary_threshold)
        score = metrics["f1"]
    else:
        true = np.concatenate(actual_types)
        predicted = np.concatenate(outputs)
        metrics = typology_metrics(true, predicted, TYPE_NAMES)
        score = metrics["macro_f1_fixed"]
    return score, metrics


def _backward_group(
    model, data, runtime, config, stream, scaler, logical_batches, *, binary, epoch, first, size, mask, weights,
):
    requests = []
    for rows in logical_batches:
        requests.extend((part, config.seed, epoch) for part in _split_batches(rows, size))
    loaded = iter(stream(requests))
    loss_sum = targets = inserted = 0
    accumulation = len(logical_batches) if binary and config.accumulation_rule == "mean" else 1
    weight_tensor, weight_array = weights if weights is not None else (None, None)

    for index, rows in enumerate(logical_batches, start=first):
        torch.manual_seed(seed_for(config.seed, 12 if binary else 22, epoch, index))
        if binary:
            all_labels = np.asarray(data.binary[rows], dtype=np.float32)
            denominator = float(len(rows))
        else:
            all_labels = np.asarray(data.type_id[rows], dtype=np.int64)
            denominator = float(weight_array[all_labels].sum())
        for offset, part in enumerate(_split_batches(rows, size)):
            batch = next(loaded)
            labels = torch.from_numpy(all_labels[offset * size:offset * size + len(part)]).to(runtime.device)
            with runtime.autocast():
                if binary:
                    _, embeddings = model.encode_targets(runtime.transfer(batch))
                    micro_loss = binary_loss(model.detect(embeddings), labels)
                    loss = micro_loss * (len(part) / denominator)
                else:
                    with torch.no_grad():
                        _, embeddings = model.encode_targets(runtime.transfer(batch))
                    logits = model.classify_type(embeddings.detach()).float().masked_fill(~mask, -torch.inf)
                    loss = F.cross_entropy(logits, labels, weight=weight_tensor, reduction="sum") / denominator
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}, logical batch {index + 1}")
            scaler.scale(loss / accumulation).backward()
            loss_sum += float(loss.detach()) * len(rows)
            targets += len(part)
            inserted += batch.target_inserted
    next(loaded, None)
    return loss_sum, targets, inserted


def train_stage(stage, data, runtime, config, store, *, parent=None, interrupt_after_steps=None):
    completed = store.directory / "complete.json"
    if completed.exists():
        result = store.find("best")
        if result is None or result != read_json(completed):
            raise RuntimeError(f"Completed {stage} has no matching verified best checkpoint")
        return result

    training_seed(seed_for(config.seed, 4 if stage == "binary" else 5))
    model = MultiFraudGT().to(runtime.device)
    binary = stage == "binary"
    if binary:
        optimizer = binary_optimizer(model, config)
        scheduler = cosine_schedule(optimizer, config.warmup_epochs, config.binary_epochs)
        mask, weights, frozen = None, None, None
    else:
        load_modules(model, parent)
        _freeze(model)
        frozen = _module_hash(model.encoder, model.binary_head)
        mask_array, weight_array = type_support(data)
        mask = torch.from_numpy(mask_array).to(runtime.device)
        weights = (torch.from_numpy(weight_array).to(runtime.device), weight_array)
        optimizer = torch.optim.AdamW(model.type_head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = None
    initial_type = _module_hash(model.type_head)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.precision == "fp16")
    parameters = [param for group in optimizer.param_groups for param in group["params"]]
    execution_size = runtime.execution_batch_size or runtime.batch_size
    eval_size = runtime.eval_execution_batch_size or runtime.eval_batch_size
    cursor = Cursor(execution_batch_size=execution_size, eval_execution_batch_size=eval_size)
    verified = None

    def checkpoint(kind="last"):
        nonlocal verified
        result = store.save(dict(modules=_state(model, stage), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict() if scheduler else None,
                                 scaler=scaler.state_dict(), cursor=asdict(cursor),
                                 rng=_rng_state(runtime.cuda), runtime=asdict(runtime),
                                 initial_type=initial_type, frozen=frozen), kind=kind)
        if kind == "last":
            verified = result
            print(f"[{stage}] verified checkpoint epoch={cursor.epoch + 1} batch={cursor.batch} "
                  f"step={cursor.optimizer_steps} sha256={result['sha256'][:12]}", flush=True)
        return result

    try:
        saved, verified = store.load()
    except FileNotFoundError:
        checkpoint()
    else:
        load_modules(model, saved["modules"])
        cursor = Cursor(**saved["cursor"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler:
            scheduler.load_state_dict(saved["scheduler"])
        if scaler.is_enabled() and saved["runtime"]["precision"] == runtime.precision and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        _restore_rng(saved["rng"], runtime.cuda)
        initial_type = saved["initial_type"]
        cursor.execution_batch_size = min(cursor.execution_batch_size or execution_size, execution_size)
        cursor.eval_execution_batch_size = min(cursor.eval_execution_batch_size or eval_size, eval_size)
        if not binary and saved["frozen"] != frozen:
            raise RuntimeError("Frozen model differed after loading typology checkpoint")
        append_jsonl(store.root / "logs/events.jsonl", dict(event="resumed", stage=stage, cursor=asdict(cursor),
                                                          checkpoint=verified["sha256"], previous_runtime=saved["runtime"],
                                                          runtime=asdict(runtime)))
        print(f"[{stage}] resumed epoch={cursor.epoch + 1} batch={cursor.batch} step={cursor.optimizer_steps}", flush=True)

    train = BatchStream(data.snapshot("train"), config.fanout, runtime)
    val = None
    interval_start = perf_counter()
    last_step = cursor.optimizer_steps
    epochs = config.binary_epochs if binary else config.typology_epochs
    if binary:
        sweep = BinarySweep(data.bounds["train"], runtime.batch_size, config.seed)
    else:
        start, stop = data.bounds["train"]
        positive_positions = start + np.flatnonzero(data.binary[start:stop] == 1)
    try:
        while cursor.epoch < epochs and (binary or cursor.patience < config.typology_patience):
            epoch = cursor.epoch
            cursor.sampling_round = epoch
            current_lr = optimizer.param_groups[0]["lr"]
            if binary:
                model.train()
                count = config.binary_batches_per_epoch
            else:
                _freeze(model)
                model.type_head.train()
                rng = np.random.default_rng(seed_for(config.seed, 2, epoch))
                positions = rng.permutation(positive_positions)
                count = math.ceil(len(positions) / runtime.batch_size)
            for first, stop in _step_ranges(cursor.batch, count, config, binary):
                if binary:
                    logical_batches = list(sweep.batches(epoch * count + first, epoch * count + stop))
                else:
                    subset = positions[first * runtime.batch_size:stop * runtime.batch_size]
                    logical_batches = list(_split_batches(subset, runtime.batch_size))
                group_started = perf_counter()
                overflows = 0
                while True:
                    size = cursor.execution_batch_size
                    optimizer.zero_grad(set_to_none=True)
                    try:
                        loss_sum, targets, inserted = _backward_group(
                            model, data, runtime, config, train, scaler, logical_batches,
                            binary=binary, epoch=epoch, first=first, size=size, mask=mask, weights=weights,
                        )
                    except torch.OutOfMemoryError:
                        if not runtime.cuda or size <= 1:
                            raise
                    else:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip,
                                                       error_if_nonfinite=not scaler.is_enabled())
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= previous_scale:
                            optimizer.zero_grad(set_to_none=True)
                            break
                        overflows += 1
                        if overflows >= 8:
                            raise RuntimeError("AMP overflow repeated at the same optimizer boundary")
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    cursor.execution_batch_size = max(1, size // 2)
                    append_jsonl(store.root / "logs/events.jsonl", dict(
                        event="cuda_oom_retry", stage=stage, epoch=epoch + 1, logical_batch=first + 1,
                        previous_execution_batch_size=size, execution_batch_size=cursor.execution_batch_size,
                    ))
                cursor.batch = stop
                cursor.targets += targets
                cursor.trained_targets += targets
                cursor.loss_sum += loss_sum
                cursor.missing_targets += inserted
                cursor.optimizer_steps += 1
                if binary:
                    sweep.update_progress(cursor, epoch * count + stop)
                now = perf_counter()
                cursor.elapsed_seconds += now - group_started
                if (cursor.optimizer_steps - last_step >= config.checkpoint_steps
                        or now - interval_start >= config.checkpoint_seconds
                        or (interrupt_after_steps is not None and cursor.optimizer_steps >= interrupt_after_steps)):
                    checkpoint()
                    last_step = cursor.optimizer_steps
                    interval_start = perf_counter()
                    if interrupt_after_steps is not None and cursor.optimizer_steps >= interrupt_after_steps:
                        raise InterruptedError(f"Requested {stage} interruption after step {cursor.optimizer_steps}")
                if first // 64 != stop // 64:
                    remaining = (sweep.presentation_count((epoch + 1) * count) -
                                 sweep.presentation_count(epoch * count + stop) if binary else
                                 max(0, len(positions) - stop * runtime.batch_size))
                    print(f"[{stage}] epoch={epoch + 1}/{epochs} batch={stop}/{count} "
                          f"remaining_targets={remaining:,}", flush=True)
            can_select = not binary or cursor.completed_sweeps >= 1
            evaluate = (not binary or (epoch + 1) % config.binary_eval_period == 0
                        or (epoch + 1 == epochs and can_select and cursor.best_metric < 0))
            validation = None
            if evaluate and not cursor.evaluated:
                checkpoint()
                if val is None:
                    val = BatchStream(data.snapshot("val"), config.fanout, runtime)
                while True:
                    size = cursor.eval_execution_batch_size
                    try:
                        score, validation = _validate(model, data, val, runtime, config, stage, mask, size)
                    except torch.OutOfMemoryError:
                        if not runtime.cuda or size <= 1:
                            raise
                    else:
                        break
                    torch.cuda.empty_cache()
                    cursor.eval_execution_batch_size = max(1, size // 2)
                    append_jsonl(store.root / "logs/events.jsonl", dict(
                        event="cuda_validation_oom_retry", stage=stage, epoch=epoch + 1,
                        previous_execution_batch_size=size, execution_batch_size=cursor.eval_execution_batch_size,
                    ))
                cursor.evaluated = True
                if can_select:
                    if score > cursor.best_metric:
                        cursor.best_metric = score
                        cursor.patience = 0
                        known = store.find("best")
                        if known is None or store.load("best")[0]["cursor"]["best_metric"] < score:
                            checkpoint("best")
                    else:
                        cursor.patience += 1
            if scheduler and cursor.optimizer_steps > 0:
                scheduler.step()
            if not binary and (_module_hash(model.encoder, model.binary_head) != frozen or
                               any(p.grad is not None or p.requires_grad for module in (model.encoder, model.binary_head)
                                   for p in module.parameters())):
                raise RuntimeError("The encoder or detection head changed during typology training")
            record = dict(stage=stage, epoch=epoch + 1, optimizer_steps=cursor.optimizer_steps, lr=current_lr,
                          mean_loss=cursor.loss_sum / max(1, cursor.trained_targets), targets=cursor.targets,
                          supervised_targets=cursor.trained_targets, target_reinsertions=cursor.missing_targets,
                          targets_per_second=cursor.targets / max(1e-9, cursor.elapsed_seconds), validation=validation,
                          best_metric=cursor.best_metric, eligible_for_checkpoint_selection=can_select,
                          completed_sweeps=cursor.completed_sweeps if binary else epoch + 1,
                          unique_train_targets=cursor.unique_train_targets if binary else len(positive_positions),
                          logical_batch_size=runtime.batch_size, execution_batch_size=cursor.execution_batch_size,
                          eval_execution_batch_size=cursor.eval_execution_batch_size)
            append_jsonl(store.root / "logs/train_metrics.jsonl", record)
            cursor = Cursor(epoch=epoch + 1, optimizer_steps=cursor.optimizer_steps,
                            best_metric=cursor.best_metric, patience=cursor.patience,
                            completed_sweeps=cursor.completed_sweeps, next_sweep_batch=cursor.next_sweep_batch,
                            unique_train_targets=cursor.unique_train_targets, sampling_round=epoch + 1,
                            execution_batch_size=cursor.execution_batch_size,
                            eval_execution_batch_size=cursor.eval_execution_batch_size)
            checkpoint()
            last_step = cursor.optimizer_steps
            interval_start = perf_counter()
    except (OSError, RuntimeError, KeyboardInterrupt):
        if verified:
            print(f"[{stage}] last verified generation {verified['generation']} ({verified['sha256'][:12]})", flush=True)
        raise

    if binary and cursor.completed_sweeps < 1:
        raise RuntimeError(f"Binary training budget covered {cursor.unique_train_targets:,}/{sweep.count:,} "
                           "distinct train targets. A complete sweep is required to select a checkpoint.")
    if not binary and _module_hash(model.type_head) == initial_type:
        raise RuntimeError("Typology training did not update the type head")
    best = store.find("best")
    store.publish_complete(best)
    return best
