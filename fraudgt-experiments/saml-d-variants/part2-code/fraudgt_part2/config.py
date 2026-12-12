from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


UPSTREAM_COMMIT = "f88db9dc003a6f521a90631c4741541686043119"
DEFAULT_CONFIG = Path("configs/part2.yaml")
VARIANTS = {"B5": (False, False, False), "T": (False, False, True), "MVT": (True, True, True)}


def fingerprint(obj) -> str:
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentConfig:
    upstream_commit: str
    variants: tuple[str, ...]
    seed: int
    hidden_dim: int
    heads: int
    layers: int
    post_layers: int
    dropout: float
    attention_dropout: float
    time_dim: int
    fanouts: tuple[int, ...]
    batch_size: int
    accumulation: int
    train_batches: int
    val_batches: int
    epochs: int
    warmup_epochs: int
    eval_period: int
    early_stopping_patience_epochs: int
    learning_rate: float
    weight_decay: float
    clip_norm: float
    class_weights: tuple[float, float]
    threshold: float
    checkpoint_epochs: int
    checkpoint_steps: int
    checkpoint_seconds: int
    smoke: bool

    def identity(self):
        settings = asdict(self)
        settings.update({
            "precision": "FP32", "reverse_mp": True, "ports": True, "ego_id": True,
            "input_dropout": 0.0, "attention_mask": "Edge", "residual": "Fixed",
            "ffn": "Type", "gt_batch_norm": False, "gt_layer_norm": True,
            "optimizer": "AdamW", "scheduler": "cosine_with_warmup", "split": [70, 15, 15],
            "optimizer_groups": "upstream_one_pass_named_parameter_filter",
            "loss": "sample_weighted_bce_with_logits", "accumulation_rule": "upstream_it_plus_1",
        })
        return settings

    def model_options(self):
        return {name: getattr(self, name) for name in (
            "hidden_dim", "heads", "layers", "post_layers", "dropout", "attention_dropout", "time_dim",
        )}


def load_config(path: Path, *, smoke: bool):
    change_text = path.read_text(encoding="utf-8")
    changes = yaml.safe_load(change_text)
    upstream_text = (path.parent / changes["inherits"]).read_text(encoding="utf-8")
    upstream = yaml.safe_load(upstream_text)
    gt, train, val, optim = (upstream[key] for key in ("gt", "train", "val", "optim"))
    tiny = changes["smoke"] if smoke else {}
    config = ExperimentConfig(
        upstream_commit=changes["upstream_commit"], variants=tuple(changes["variants"]), seed=upstream["seed"],
        hidden_dim=gt["dim_hidden"], heads=gt["attn_heads"], layers=gt["layers"],
        post_layers=gt["layers_post_gt"], dropout=gt["dropout"], attention_dropout=gt["attn_dropout"],
        time_dim=changes["time_dim"], fanouts=tuple(tiny.get("fanouts", train["neighbor_sizes"])),
        batch_size=tiny.get("batch_size", train["batch_size"]), accumulation=optim["batch_accumulation"],
        train_batches=tiny.get("train_batches", train["iter_per_epoch"]),
        val_batches=tiny.get("val_batches", val["iter_per_epoch"]),
        epochs=tiny.get("epochs", optim["max_epoch"]),
        warmup_epochs=tiny.get("warmup_epochs", optim["num_warmup_epochs"]), eval_period=changes.get("eval_period", 10),
        early_stopping_patience_epochs=changes.get("early_stopping_patience_epochs", 100),
        learning_rate=optim["base_lr"], weight_decay=float(optim["weight_decay"]), clip_norm=1.0,
        class_weights=tuple(upstream["model"]["loss_fun_weight"]), threshold=changes["threshold"],
        checkpoint_epochs=changes["checkpoint"].get("period_epochs", 10),
        checkpoint_steps=changes["checkpoint"]["period_steps"],
        checkpoint_seconds=changes["checkpoint"]["period_seconds"], smoke=smoke,
    )
    if config.upstream_commit != UPSTREAM_COMMIT or config.variants != ("T", "MVT"):
        raise ValueError("Part 2 requires the pinned FraudGT commit and exactly the T and MVT variants")
    if config.seed != 42 or config.threshold != 0.5:
        raise ValueError("Part 2 fixes seed=42 and threshold=0.5")
    if min(config.batch_size, config.train_batches, config.val_batches, config.accumulation, config.epochs,
           config.eval_period, config.early_stopping_patience_epochs, config.checkpoint_epochs,
           config.checkpoint_steps, config.checkpoint_seconds) < 1:
        raise ValueError("Epochs, batch sizes, patience, and validation and checkpoint intervals must be positive")
    if len(config.fanouts) != 2 or min(config.fanouts) < 1 or config.time_dim < 2:
        raise ValueError("Two positive fanouts and a time dimension of at least two are required")
    return config, changes["runtime"], upstream_text, change_text
