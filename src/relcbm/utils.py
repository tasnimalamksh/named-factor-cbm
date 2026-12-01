"""Shared utilities: config loading, seeding, JSON I/O, factor-layout bookkeeping."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- config
def _expand_env(value):
    """Expand ``${VAR:-default}`` patterns inside strings."""
    if not isinstance(value, str):
        return value

    def repl(m):
        var, default = m.group(1), m.group(2) or ""
        return os.environ.get(var, default)

    return re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", repl, value)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _walk_expand(obj):
    if isinstance(obj, dict):
        return {k: _walk_expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_expand(v) for v in obj]
    return _expand_env(obj)


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(path) -> dict:
    """Load a YAML config, resolving `_base_` inheritance and ${ENV:-default} strings."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = load_yaml(path)
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    return _walk_expand(cfg)


def resolve(p) -> Path:
    """Resolve a repo-relative path."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def out_root(kind: str) -> Path:
    """Root of an output tree (features | results | debug | paper), honouring RELCBM_* env vars."""
    return resolve(load_config("configs/default.yaml")["paths"][kind])


def feat_dir(cfg) -> Path:
    d = resolve(cfg["paths"]["features"]) / cfg["dataset"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def res_dir(cfg) -> Path:
    d = resolve(cfg["paths"]["results"]) / cfg["dataset"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def debug_dir(cfg) -> Path:
    d = resolve(cfg["paths"]["debug"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def base_parser(desc: str, dataset_required: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--dataset", required=dataset_required, choices=["stanford40", "voc2012"])
    ap.add_argument("--config", default=None, help="override config (default configs/<dataset>.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N items (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="recompute even if cached output exists")
    return ap


def cfg_from_args(args) -> dict:
    path = args.config or f"configs/{args.dataset}.yaml"
    return load_config(path)


# --------------------------------------------------------------------------- misc
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=NumpyEncoder)


def load_json(path):
    with open(path) as f:
        return json.load(f)


@contextmanager
def timed(name: str):
    t0 = time.time()
    print(f"[{name}] start", flush=True)
    yield
    print(f"[{name}] done in {time.time() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- vocab
class Vocab:
    """All named things derived from configs: classes, object categories, affordances,
    scene concepts and the 227-factor layout."""

    POSE_NAMES = [
        "arms_raised", "hand_near_face", "hands_together", "seated_posture", "legs_astride",
        "mid_stride", "upright_torso", "torso_lean", "crouched", "arm_extended_forward",
        "lying_horizontal",
    ]
    REL_NAMES = [
        "hand_contact", "bimanual_grip", "object_near_face", "person_on_top", "astride_object",
        "object_underfoot", "object_size_ratio", "relative_angle_up", "relative_angle_down",
        "relative_angle_left", "relative_angle_right", "person_object_iou", "no_object_detected",
    ]

    def __init__(self, cfg: dict):
        self.cfg = cfg
        fc = cfg["factors"]
        ob = load_yaml(resolve(fc["object_bank"]))
        sb = load_yaml(resolve(fc["scene_bank"]))
        tax = load_yaml(resolve(fc["taxonomy"]))
        self.categories = [c["name"] for c in ob["categories"]]
        self.category_phrases = [c["phrase"] for c in ob["categories"]]
        self.affordances = [a["name"] for a in ob["affordances"]]
        self.affordance_phrases = [a["phrase"] for a in ob["affordances"]]
        self.scene_concepts = list(sb["concepts"])
        self.scene_phrases = [sb.get("template", "{}").format(c) for c in self.scene_concepts]
        self.groups = tax["groups"]
        self.cat2group = {c: g for g, cs in self.groups.items() for c in cs}
        missing = [c for c in self.categories if c not in self.cat2group]
        assert not missing, f"categories missing from taxonomy: {missing}"
        assert self.affordances == list(self.groups), "affordance order must match taxonomy"

        self.classes = list(cfg["classes"].keys())
        self.class_objects = {k: (v or []) for k, v in cfg["classes"].items()}
        self.action_phrases = [cfg["action_phrases"][c] for c in self.classes]
        self.canonical = {c: (objs[0] if objs else None) for c, objs in self.class_objects.items()}
        self.class_group = {c: (self.cat2group[o] if o else None) for c, o in self.canonical.items()}
        self.object_dependent = [c for c in self.classes if self.canonical[c] is not None]

        # 227-factor layout
        self.obj_names = [f"obj:{c}" for c in self.categories] + [f"aff:{a}" for a in self.affordances]
        self.scene_names = [f"scene:{c}" for c in self.scene_concepts]
        self.factor_names = (
            [f"pose:{n}" for n in self.POSE_NAMES] + [f"rel:{n}" for n in self.REL_NAMES]
            + self.obj_names + self.scene_names
        )
        n_p, n_r, n_o, n_s = len(self.POSE_NAMES), len(self.REL_NAMES), len(self.obj_names), len(self.scene_names)
        self.slices = {
            "pose": slice(0, n_p),
            "rel": slice(n_p, n_p + n_r),
            "obj": slice(n_p + n_r, n_p + n_r + n_o),
            "scene": slice(n_p + n_r + n_o, n_p + n_r + n_o + n_s),
        }
        o0 = self.slices["obj"].start
        self.slices["obj_cat"] = slice(o0, o0 + len(self.categories))
        self.slices["obj_aff"] = slice(o0 + len(self.categories), o0 + n_o)
        self.n_factors = len(self.factor_names)

    @property
    def n_classes(self):
        return len(self.classes)

    def cat_factor_index(self, category: str) -> int:
        return self.slices["obj_cat"].start + self.categories.index(category)

    def classes_in_group(self, group: str):
        return [i for i, c in enumerate(self.classes) if self.class_group[c] == group]
