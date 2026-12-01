"""Named model variants (the experiment matrix) and a single factory."""
from __future__ import annotations

from .heads import BRANCHES, FlatLinear, FlatMLP, TwoBranchCBM, TypedCBM, n_params

T = dict(kind="typed", branches=BRANCHES, interaction=True, gate=True, mlp=True, scene_aug=True,
         factors="agnostic")

VARIANTS = {
    # main model and ablations
    "typed": dict(T),
    "typed_noint": dict(T, interaction=False),                   # bag-of-factors
    "typed_nogate": dict(T, gate=False),
    "typed_noaug": dict(T, scene_aug=False),
    "typed_noaug_nogate": dict(T, scene_aug=False, gate=False),
    "typed_linear": dict(T, mlp=False),                          # fully linearised branches
    "typed_noscene": dict(T, branches=["pose", "rel", "obj"]),  # scene-blind
    "typed_nopose": dict(T, branches=["rel", "obj", "scene"]),
    "typed_norel": dict(T, branches=["pose", "obj", "scene"]),
    "typed_noobj": dict(T, branches=["pose", "rel", "scene"]),
    "pose_only": dict(T, branches=["pose"], gate=False),
    "rel_only": dict(T, branches=["rel"], gate=False),
    "object_only": dict(T, branches=["obj"], gate=False),
    "typed_oracle": dict(T, factors="oracle"),                   # oracle (class-conditioned) detection
    # capacity-matched flat read-outs over the identical factors
    "flat_mlp": dict(kind="flat_mlp", scene_aug=True, factors="agnostic"),
    "flat_linear": dict(kind="flat_linear", scene_aug=True, factors="agnostic"),
    "flat_mlp_noaug": dict(kind="flat_mlp", scene_aug=False, factors="agnostic"),
    # previous-paper style plain two-branch CBM (person-crop concepts + full-image context)
    "prev_cbm": dict(kind="prev_cbm", scene_aug=True, factors="prev"),
}

MAIN = ["typed", "flat_mlp", "flat_linear"]
ABLATIONS = ["typed_noint", "typed_nogate", "typed_noaug", "typed_noaug_nogate", "typed_linear",
             "typed_noscene", "typed_nopose", "typed_norel", "typed_noobj", "pose_only", "rel_only",
             "object_only", "typed_oracle", "flat_mlp_noaug", "prev_cbm"]


def build(variant: str, vocab, mean, std, mcfg: dict, n_in: int | None = None, prev_split: int | None = None,
          match_params: int | None = None):
    v = VARIANTS[variant]
    C = vocab.n_classes
    if v["kind"] == "typed":
        return TypedCBM(vocab.slices, C, mean, std, branches=v["branches"], interaction=v["interaction"],
                        gate=v["gate"], mlp=v["mlp"], pose_hidden=mcfg["pose_hidden"],
                        rel_hidden=mcfg["rel_hidden"], rank=mcfg["interaction_rank"],
                        gate_hidden=mcfg["gate_hidden"], support_hidden=mcfg["support_hidden"])
    n_in = n_in or vocab.n_factors
    if v["kind"] == "flat_mlp":
        target = match_params or typed_param_count(vocab, mcfg)
        hidden = max(8, round((target - C) / (n_in + 1 + C)))
        return FlatMLP(n_in, C, mean, std, hidden)
    if v["kind"] == "flat_linear":
        return FlatLinear(n_in, C, mean, std)
    if v["kind"] == "prev_cbm":
        return TwoBranchCBM(n_in, prev_split, C, mean, std)
    raise ValueError(variant)


def typed_param_count(vocab, mcfg) -> int:
    import numpy as np

    m = build("typed", vocab, np.zeros(vocab.n_factors), np.ones(vocab.n_factors), mcfg)
    return n_params(m)
