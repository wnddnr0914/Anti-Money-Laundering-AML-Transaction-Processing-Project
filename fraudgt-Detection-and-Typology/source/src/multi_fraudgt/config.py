from dataclasses import asdict, dataclass
from pathlib import Path
import re

import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    source_timezone: str = "UTC"
    profile: str = "reference"
    sampling_backend: str = "auto"
    fanout: tuple[int, int] = (50, 50)
    batch_size: int = 2048
    eval_batch_size: int = 2048
    device: str = "auto"
    precision: str = "auto"
    workers: int | str = "auto"
    benchmark_warmup: int = 5
    benchmark_steps: int = 20
    binary_epochs: int = 500
    binary_batches_per_epoch: int = 256
    binary_eval_period: int = 4
    accumulation: int = 8
    accumulation_rule: str = "official"
    warmup_epochs: int = 5
    typology_epochs: int = 30
    typology_patience: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.00001
    gradient_clip: float = 1.0
    binary_threshold: float = 0.5
    checkpoint_steps: int = 500
    checkpoint_seconds: float = 600
    evaluation_shard_batches: int = 16

    def __post_init__(self):
        if self.profile not in {"reference", "adaptive"}:
            raise ValueError("profile must be reference or adaptive")
        if self.precision not in {"auto", "fp32", "bf16", "fp16"}:
            raise ValueError("precision must be auto, fp32, bf16 or fp16")
        if self.sampling_backend not in {"auto", "numpy"}:
            raise ValueError("Strict target-time sampling supports the NumPy backend")
        if not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be auto, cpu or cuda[:index]")
        if self.workers != "auto" and (type(self.workers) is not int or self.workers < 0):
            raise ValueError("workers must be auto or a nonnegative integer")
        if len(self.fanout) != 2 or any(type(size) is not int or size < 0 for size in self.fanout):
            raise ValueError("fanout must specify two nonnegative integers")
        if self.accumulation_rule not in {"official", "mean"}:
            raise ValueError("accumulation_rule must be official or mean")
        for name in ("batch_size", "eval_batch_size", "binary_epochs", "typology_epochs",
                     "binary_eval_period", "binary_batches_per_epoch", "accumulation",
                     "typology_patience", "checkpoint_steps", "checkpoint_seconds",
                     "benchmark_steps", "evaluation_shard_batches", "learning_rate", "gradient_clip"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.seed < 0 or self.warmup_epochs < 0 or self.benchmark_warmup < 0 or self.weight_decay < 0:
            raise ValueError("seed, warmup and weight decay must be nonnegative")
        if not 0 < self.binary_threshold < 1:
            raise ValueError("binary_threshold must be between zero and one")
        if self.profile == "reference" and self.precision not in {"fp32", "auto"}:
            raise ValueError("reference profile uses fp32")

    def as_dict(self):
        result = asdict(self)
        result["fanout"] = list(self.fanout)
        return result


def load_config(path: Path | None, defaults=None, **overrides) -> Config:
    values = dict(defaults or {})
    if path is not None:
        with path.open(encoding="utf-8") as stream:
            values.update(yaml.safe_load(stream) or {})
    values.update({key: value for key, value in overrides.items() if value is not None})
    if "fanout" in values:
        values["fanout"] = tuple(values["fanout"])
    return Config(**values)
