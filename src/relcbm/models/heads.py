"""Concept-bottleneck heads. Every head sees ONLY named factor scores, never pixels.

* TypedCBM  - four typed branches + low-rank relation x affordance interaction + per-image
              scene gate + support-consistency auxiliary head.
                 l = g_pose(a_p) + g_rel(a_r) + g_obj(a_o) + g_int(a_r (x) a_aff) + gamma * g_scene(a_s)
* FlatMLP   - capacity-matched MLP over the identical 227 factors.
* FlatLinear- linear read-out over the identical 227 factors (faithful by construction).
* TwoBranchCBM - the previous paper's style of plain two-branch concept bottleneck
              (person-crop concepts + full-image context concepts), a baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

BRANCHES = ["pose", "rel", "obj", "scene"]


class Standardize(nn.Module):
    """Fixed column standardisation with TRAINING statistics (keeps linear heads linear).
    Standardised value 0 == training mean, which is how a factor is 'deleted'."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x):
        return (x - self.mean) / self.std


def _mlp(d_in, hidden, d_out, mlp: bool):
    if mlp and hidden:
        return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))
    return nn.Linear(d_in, d_out)


class TypedCBM(nn.Module):
    def __init__(self, slices: dict, n_classes: int, mean, std, branches=BRANCHES, interaction=True,
                 gate=True, mlp=True, pose_hidden=64, rel_hidden=64, rank=8, gate_hidden=24,
                 support_hidden=16):
        super().__init__()
        self.sl = {k: (v.start, v.stop) for k, v in slices.items()}
        self.branches = list(branches)
        self.std = Standardize(mean, std)
        dims = {b: self.sl[b][1] - self.sl[b][0] for b in BRANCHES}
        self.norm = nn.ModuleDict({b: nn.LayerNorm(dims[b]) for b in self.branches})
        hidden = {"pose": pose_hidden, "rel": rel_hidden, "obj": 0, "scene": 0}
        self.g = nn.ModuleDict({b: _mlp(dims[b], hidden[b], n_classes, mlp and b in ("pose", "rel"))
                                for b in self.branches})
        self.interaction = interaction and "rel" in self.branches and "obj" in self.branches
        if self.interaction:
            n_aff = self.sl["obj_aff"][1] - self.sl["obj_aff"][0]
            self.int_u = nn.Linear(dims["rel"], rank, bias=False)
            self.int_v = nn.Linear(n_aff, rank, bias=False)
            self.int_w = nn.Linear(rank, n_classes)
        self.use_gate = gate and "scene" in self.branches
        if self.use_gate:
            n_in = sum(dims[b] for b in self.branches)
            self.gate = nn.Sequential(nn.Linear(n_in, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
            nn.init.constant_(self.gate[-1].bias, 2.0)
        self.has_support = "pose" in self.branches and "rel" in self.branches
        if self.has_support:
            self.support = nn.Sequential(nn.Linear(dims["pose"] + dims["rel"] - 1, support_hidden), nn.GELU(),
                                         nn.Linear(support_hidden, 2))

    def _part(self, z, name):
        a, b = self.sl[name]
        return z[:, a:b]

    def forward(self, x):
        z = self.std(x)
        a = {b: self.norm[b](self._part(z, b)) for b in self.branches}
        out = {}
        logits = 0
        for b in self.branches:
            out[b] = self.g[b](a[b])
            if b != "scene":
                logits = logits + out[b]
        if self.interaction:
            o0 = self.sl["obj"][0]
            fa, fb = self.sl["obj_aff"][0] - o0, self.sl["obj_aff"][1] - o0
            aff = a["obj"][:, fa:fb]
            out["int"] = self.int_w(self.int_u(a["rel"]) * self.int_v(aff))
            logits = logits + out["int"]
        if "scene" in self.branches:
            if self.use_gate:
                gamma = torch.sigmoid(self.gate(torch.cat([a[b] for b in self.branches], 1)))
            else:
                gamma = torch.ones(x.shape[0], 1, device=x.device)
            out["gamma"] = gamma.squeeze(1)
            logits = logits + gamma * out["scene"]
        if self.has_support:
            # pose + relation factors minus the trivial `no_object_detected` bit
            sup_in = torch.cat([a["pose"], a["rel"][:, :-1]], 1).detach()
            out["support"] = self.support(sup_in)
        out["logits"] = logits
        return out


class FlatMLP(nn.Module):
    def __init__(self, n_in, n_classes, mean, std, hidden):
        super().__init__()
        self.std = Standardize(mean, std)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return {"logits": self.net(self.std(x))}


class FlatLinear(nn.Module):
    def __init__(self, n_in, n_classes, mean, std):
        super().__init__()
        self.std = Standardize(mean, std)
        self.net = nn.Linear(n_in, n_classes)

    def forward(self, x):
        return {"logits": self.net(self.std(x))}


class TwoBranchCBM(nn.Module):
    """Plain two-branch CBM: linear(person-crop concepts) + linear(full-image context concepts).
    `split` = number of leading columns that belong to the person-crop branch."""

    def __init__(self, n_in, split, n_classes, mean, std):
        super().__init__()
        self.split = split
        self.std = Standardize(mean, std)
        self.a = nn.Linear(split, n_classes)
        self.s = nn.Linear(n_in - split, n_classes)

    def forward(self, x):
        z = self.std(x)
        sc = self.s(z[:, self.split:])
        return {"logits": self.a(z[:, :self.split]) + sc, "scene": sc}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
