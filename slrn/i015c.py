"""I-015c: why the external S5 spinor tracker passes and M7 does not. One harness, eight switches.

Each switch takes either the value of the passing reference (AndrewPawlowski's PureSpinorS5 recipe,
see slrn/i015b.py for provenance) or the value M7 used (slrn/m7.py, slrn/m7_run.py, slrn/c3_fit.py).
Cells flip one switch at a time away from each anchor. Registration:
docs/plan/i015c-recipe-cross.md.

The reflection construction, the per-head learned start, the fixed-norm per-query readout, the
pair-token trick and the reference training loop follow the verbatim code in slrn/i015b.py;
everything else here is ours.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PERMS = np.array(list(permutations(range(5))))
INDEX = {tuple(p): i for i, p in enumerate(PERMS)}
SWAPS = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def transposition(i, j):
    p = np.arange(5)
    p[i], p[j] = j, i
    return p


ALPHABETS = {
    # reference: all 10 swaps, in its order
    "transp10": np.array([transposition(i, j) for i, j in SWAPS]),
    "full119": PERMS[1:],  # M7 "full": every non-identity permutation
    "adj4": np.array([transposition(i, i + 1) for i in range(4)]),  # M7 "gen": adjacent swaps
}

HIS = dict(
    alphabet="transp10", target="query5", scale=8.0, heads=8, construct="refl", start="learned",
    budget="h", optim="h",
)
M7 = dict(
    alphabet="full119", target="perm120", scale=4.0, heads=2, construct="exp_nearid",
    start="fixed", budget="m", optim="m",
)
FACTORS = tuple(HIS)
EVAL_LENGTHS = (32, 128, 512, 2048)
PASS_LENGTHS = (128, 512, 2048)


def cells():
    out = {"his": dict(HIS), "m7": dict(M7)}
    for f in FACTORS:
        out[f"his-{f}"] = {**HIS, f: M7[f]}
        out[f"m7-{f}"] = {**M7, f: HIS[f]}
    out["his-adj4"] = {**HIS, "alphabet": "adj4"}
    return out


# ---- data ---------------------------------------------------------------------------------------
def final_perm(toks, alphabet):
    """Apply the tokens left to right as perm[k] <- perm[sigma[k]] (the reference's swap of i, j).

    Token id len(alphabet) is padding (identity). Returns (B, 5) final permutations.
    """
    table = np.concatenate([alphabet, np.arange(5)[None]])
    perm = np.tile(np.arange(5), (len(toks), 1))
    rows = np.arange(len(toks))[:, None]
    for col in toks.T:
        perm = perm[rows, table[col]]
    return perm


def batch(rng, alphabet, n, l_min, l_max, target):
    k = len(alphabet)
    lens = rng.integers(l_min, l_max + 1, size=n)
    toks = rng.integers(k, size=(n, l_max))
    toks[np.arange(l_max)[None] >= lens[:, None]] = k
    perm = final_perm(toks, alphabet)
    q = rng.integers(5, size=n)
    if target == "query5":
        y = perm[np.arange(n), q]
    else:
        y = np.array([INDEX[tuple(p)] for p in perm])
    return toks, q, y


# ---- model --------------------------------------------------------------------------------------
class Tracker(nn.Module):
    def __init__(self, k, heads, construct, start, target, scale, dim=6, n_refl=4):
        super().__init__()
        self.k, self.heads, self.dim, self.n_refl = k, heads, dim, n_refl
        self.construct, self.target, self.scale = construct, target, scale
        if construct == "refl":
            self.u = nn.Parameter(torch.randn(k, heads, n_refl, dim))
        elif construct == "exp_nearid":
            a = torch.randn(k, heads, dim, dim, dtype=torch.float64)
            lo, hi = 0.0, 1.0
            for _ in range(25):  # M7: bisect the init scale to mean square (R - I) of 0.01
                mid = (lo + hi) / 2
                r = torch.linalg.matrix_exp(mid * (a - a.mT))
                if (r - torch.eye(dim, dtype=a.dtype)).square().mean() < 0.01:
                    lo = mid
                else:
                    hi = mid
            self.A = nn.Parameter((a * hi).float())
        else:
            raise ValueError(construct)
        width = heads * dim
        if start == "learned":
            self.h0 = nn.Parameter(torch.randn(heads, dim))  # reference: normalised per head
        elif start == "fixed":
            h0 = F.normalize(torch.randn(width), dim=0).view(heads, dim)  # M7
            self.register_buffer("h0", h0)
        else:
            raise ValueError(start)
        self.start = start
        if target == "query5":
            self.W = nn.Parameter(torch.randn(5, width, 5))
            self.b = nn.Parameter(torch.zeros(5, 5))
        elif target == "perm120":
            self.W = nn.Parameter(torch.randn(120, width))  # M7 CosineHead, no bias
        else:
            raise ValueError(target)

    def rotations(self):
        eye = torch.eye(self.dim, device=self.h0.device)
        if self.construct == "refl":
            r = eye.expand(self.k, self.heads, self.dim, self.dim)
            u = F.normalize(self.u, dim=-1)
            for i in range(self.n_refl):
                v = u[:, :, i, :]
                r = (eye - 2.0 * v.unsqueeze(-1) * v.unsqueeze(-2)) @ r
        else:
            r = torch.linalg.matrix_exp(self.A - self.A.mT)
        return torch.cat([r, eye.expand(1, self.heads, self.dim, self.dim)])

    def init_state(self):
        return F.normalize(self.h0, dim=-1) if self.start == "learned" else self.h0

    def readout(self, h, q):
        if self.target == "query5":
            w = F.normalize(self.W, dim=1) * self.scale
            return torch.einsum("bd,bdc->bc", h, w[q]) + self.b[q]
        return self.scale * F.linear(h, F.normalize(self.W, dim=-1))

    def forward(self, toks, q, pairs=True):
        r = self.rotations()
        b = len(toks)
        h = self.init_state().unsqueeze(0).expand(b, -1, -1).unsqueeze(-1)
        if pairs:
            if toks.size(1) % 2:
                toks = F.pad(toks, (0, 1), value=self.k)
            n = self.k + 1
            r2 = (r.unsqueeze(0) @ r.unsqueeze(1)).reshape(n * n, self.heads, self.dim, self.dim)
            for t in range(0, toks.size(1), 2):
                h = r2[toks[:, t] * n + toks[:, t + 1]] @ h
        else:
            for t in range(toks.size(1)):
                h = r[toks[:, t]] @ h
        h = h.squeeze(-1)
        return self.readout(h.reshape(b, -1), q), h


# ---- recipes ------------------------------------------------------------------------------------
WARM, WARM_CYCLES, LENGTHS, MAIN_CYCLES = (1, 2, 3, 4), 125, (8, 12, 16, 24, 32), 150  # data/c3.py
SCALE_UP = 47  # 14.0M / 0.3M sequences: the reference's budget over M7's


def train_his(model, cfg, device, seed, smoke):
    """Reference loop: fixed set of lengths 1-32, Adam 3e-2, cosine to 1e-4/epoch, batch 2048."""
    n_train, epochs = (200_000, 70) if cfg["budget"] == "h" else (150_000, 2)
    if smoke:
        n_train, epochs = 2_000, 2
    alphabet = ALPHABETS[cfg["alphabet"]]
    toks, q, y = batch(np.random.default_rng(1), alphabet, n_train, 1, 32, cfg["target"])
    toks, q, y = (torch.as_tensor(a, device=device) for a in (toks, q, y))
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    losses = []
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=device, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, n_train, 2048):
            idx = perm[i:i + 2048]
            loss = F.cross_entropy(model(toks[idx], q[idx])[0], y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        sched.step()
        losses.append(tot / nb)
    return losses, n_train * epochs


def train_m7(model, cfg, device, seed, smoke):
    """M7 loop: fresh batches of 240 at one length, warm-up 1-4 then 8-32, AdamW, clip 1."""
    up = SCALE_UP if cfg["budget"] == "h" else 1
    sched = list(WARM * (WARM_CYCLES * up) + LENGTHS * (MAIN_CYCLES * up))
    if smoke:
        sched = [1, 2, 8, 12]
    rng = np.random.default_rng(seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)
    total = len(sched)
    losses, tot, cnt = [], 0.0, 0
    for i, n in enumerate(sched):
        opt.param_groups[0]["lr"] = 0.001 + 0.0095 * (1 + math.cos(math.pi * i / (total - 1)))
        toks, q, y = (torch.as_tensor(a, device=device)
                      for a in batch(rng, ALPHABETS[cfg["alphabet"]], 240, n, n, cfg["target"]))
        loss = F.cross_entropy(model(toks, q)[0], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot, cnt = tot + loss.item(), cnt + 1
        if (i + 1) % max(1, total // 70) == 0 or i + 1 == total:
            losses.append(tot / cnt)
            tot, cnt = 0.0, 0
    return losses, 240 * total


@torch.no_grad()
def evaluate(model, cfg, device, smoke):
    model.eval()
    alphabet = ALPHABETS[cfg["alphabet"]]
    n_test = 200 if smoke else 10_000
    acc = {}
    for length in ((16, 32) if smoke else EVAL_LENGTHS):
        rng = np.random.default_rng(100 + length)
        toks, q, y = batch(rng, alphabet, n_test, length, length, cfg["target"])
        hit = 0
        for i in range(0, n_test, 2500):
            t, qq, yy = (torch.as_tensor(a[i:i + 2500], device=device) for a in (toks, q, y))
            hit += (model(t, qq, pairs=False)[0].argmax(-1) == yy).sum().item()
        acc[str(length)] = 100.0 * hit / n_test
    r = model.rotations()[:-1]
    orth = (r.mT @ r - torch.eye(model.dim, device=device)).abs().max().item()
    return acc, orth


def run_cell(name, cfg, seed, device, smoke):
    torch.manual_seed(seed)
    k = len(ALPHABETS[cfg["alphabet"]])
    model = Tracker(
        k, cfg["heads"], cfg["construct"], cfg["start"], cfg["target"], cfg["scale"]
    ).to(device)
    t0 = time.perf_counter()
    losses, seen = (train_his if cfg["optim"] == "h" else train_m7)(model, cfg, device, seed, smoke)
    train_s = time.perf_counter() - t0
    acc, orth = evaluate(model, cfg, device, smoke)
    lengths = ("32",) if smoke else tuple(str(n) for n in PASS_LENGTHS)
    return {
        "cell": name,
        "cfg": cfg,
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "sequences_seen": seen, "train_s": round(train_s, 1), "final_loss": losses[-1],
        "loss_curve": losses[:: max(1, len(losses) // 14)], "acc": acc, "orth_err": orth,
        "pass": all(acc[n] >= 99.0 for n in lengths),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    table = cells()
    if a.out.exists():
        raise FileExistsError(a.out)
    unknown = [c for c in a.cells if c not in table]
    if unknown:
        raise ValueError(f"unknown cells {unknown}")
    rows = []
    for c in a.cells:
        for s in a.seeds:
            rows.append(run_cell(c, table[c], s, a.device, a.smoke))
            keys = ("cell", "seed", "train_s", "final_loss", "acc", "pass")
            print(json.dumps({k: rows[-1][k] for k in keys}), flush=True)
    a.out.write_text(json.dumps({"schema": "slrn.i015c.v1", "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
