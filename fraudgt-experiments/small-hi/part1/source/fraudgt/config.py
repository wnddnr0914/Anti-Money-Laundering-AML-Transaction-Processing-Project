import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml


UPSTREAM = {
    "repository": "https://github.com/junhongmit/FraudGT",
    "commit": "f88db9dc003a6f521a90631c4741541686043119",
    "config_blob": "b67e771b06490e940c853dfa5304f3be98734a1d",
}
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "part1.yaml"


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = (_merge(result[key], value)
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else deepcopy(value))
    return result


def load_config(path, mode):
    path = Path(path)
    overlay_text = path.read_text(encoding="utf-8")
    overlay = yaml.safe_load(overlay_text)
    upstream_text = (path.parent / overlay["upstream"]).read_text(encoding="utf-8")
    resolved = _merge(yaml.safe_load(upstream_text), overlay["overrides"])
    if mode == "smoke":
        resolved = _merge(resolved, overlay["smoke_overrides"])
    resolved.update(experiment=overlay["experiment"], variants=overlay["variants"],
                    mode=mode, upstream=UPSTREAM)
    _validate(resolved)
    return resolved, upstream_text, overlay_text


def _validate(cfg):
    if cfg["seed"] != 42 or cfg["variants"] != {
        "M": {"motif": True, "vertex": False},
        "B5": {"motif": False, "vertex": False},
        "V": {"motif": False, "vertex": True},
    }:
        raise ValueError("Part 1 requires M, B5 and V with shared seed 42")
    exp = cfg["experiment"]
    if (
        exp["split_percent"] != [70, 15, 15] or exp["threshold"] != 0.5
        or exp["precision"] != "fp32" or exp["optimizer_groups"] != "upstream_iterator"
        or exp["accumulation_boundary"] != "upstream_one_based_plus_one"
    ):
        raise ValueError("The split, threshold, precision and optimizer policy are fixed")
    gt = cfg["gt"]
    if (
        tuple(gt[k] for k in ("layers", "dim_hidden", "attn_heads", "layers_post_gt")) != (2, 64, 8, 2)
        or gt["dropout"] != 0.2 or gt["attn_dropout"] != 0.3 or gt["input_dropout"] != 0
        or gt["batch_norm"] or not gt["layer_norm"] or gt["l2_norm"] or gt["act"] != "gelu"
        or gt["attn_mask"] != "Edge" or gt["residual"] != "Fixed" or gt["ffn"] != "Type"
        or not cfg["dataset"]["reverse_mp"] or not cfg["dataset"]["add_ports"]
        or not cfg["train"]["add_ego_id"] or cfg["model"]["loss_fun_weight"] != [1, 6]
    ):
        raise ValueError("The model is fixed to the Part 1 architecture")

