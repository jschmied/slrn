"""I-015b: which ingredient of the passing S5 spinor tracker matters? One-factor ablations.

Provenance: ``gen``, ``pack``, ``PureSpinorS5``, ``eval_s5``, the training loop and
``gen_s5_adversarial`` are copied verbatim (names kept) from AndrewPawlowski's answer to our spinor
challenge, https://gist.github.com/AndrewPawlowski/7f4e0c21f727e66e00394c17efd5977d (revision
72adab3134966b0619b6f805b9ea897e681289f3, files solve_s5_spinor.py and fuzz_verify.py), used with
the author's submission to the challenge (user go 2026-12-30). Only the ablation subclasses, CLI and
JSON report are ours. Registration: docs/plan/i015b-s5-ablation.md.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- verbatim from solve_s5_spinor.py ---------------------------------------------------------
SWAPS = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def gen(n, L_min, L_max, seed):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        perm = list(range(5))
        s = []
        for _ in range(r.randint(L_min, L_max)):
            k = r.randrange(len(SWAPS))
            i, j = SWAPS[k]
            perm[i], perm[j] = perm[j], perm[i]
            s.append(k)
        q = r.randrange(5)
        out.append((s, q, perm[q]))
    return out


def pack(data, max_len):
    n = len(data)
    toks = torch.full((n, max_len), 10, dtype=torch.long)
    qs = torch.empty(n, dtype=torch.long)
    ys = torch.empty(n, dtype=torch.long)
    for idx, (s, q, y) in enumerate(data):
        toks[idx, :len(s)] = torch.tensor(s, dtype=torch.long)
        qs[idx] = q
        ys[idx] = y
    return toks, qs, ys


class PureSpinorS5(nn.Module):
    def __init__(self, heads=8, dim=6, n_refl=4):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.n_refl = n_refl
        self.u = nn.Parameter(torch.randn(10, heads, n_refl, dim))
        self.h0 = nn.Parameter(torch.randn(heads, dim))
        self.W = nn.Parameter(torch.randn(5, heads * dim, 5))
        self.b = nn.Parameter(torch.zeros(5, 5))

    def token_rotations(self):
        eye = torch.eye(self.dim, device=self.u.device, dtype=self.u.dtype)
        R = eye.view(1, 1, self.dim, self.dim).expand(10, self.heads, self.dim, self.dim).clone()
        u_norm = F.normalize(self.u, dim=-1)
        for r in range(self.n_refl):
            v = u_norm[:, :, r, :]
            H = eye - 2.0 * v.unsqueeze(-1) * v.unsqueeze(-2)
            R = torch.matmul(H, R)
        pad = eye.view(1, 1, self.dim, self.dim).expand(1, self.heads, self.dim, self.dim)
        return torch.cat([R, pad], dim=0)

    def init_state(self):
        return F.normalize(self.h0, dim=-1)

    def readout(self, h_flat, q):
        W_eff = F.normalize(self.W, dim=1) * 8.0
        return torch.einsum('bd,bdc->bc', h_flat, W_eff[q]) + self.b[q]

    def forward_train(self, pairs, q):
        R_all = self.token_rotations()
        R2 = torch.matmul(R_all.unsqueeze(0), R_all.unsqueeze(1)).reshape(
            121, self.heads, self.dim, self.dim
        )
        B = pairs.size(0)
        h = self.init_state().unsqueeze(0).expand(B, -1, -1).unsqueeze(-1)
        for t in range(pairs.size(1)):
            h = torch.matmul(R2[pairs[:, t]], h)
        return self.readout(h.squeeze(-1).reshape(B, -1), q)

    @torch.no_grad()
    def forward_stepwise(self, toks, q):
        R_all = self.token_rotations()
        B, L = toks.shape
        h = self.init_state().unsqueeze(0).expand(B, -1, -1).unsqueeze(-1).clone()
        for t in range(L):
            h = torch.matmul(R_all[toks[:, t]], h)
        h_vec = h.squeeze(-1)
        return self.readout(h_vec.reshape(B, -1), q), h_vec


def eval_s5(model, test_sets, device):
    model.eval()
    R = model.token_rotations()[:10]
    eye = torch.eye(model.dim, device=device)
    orth_err = (torch.matmul(R.transpose(-1, -2), R) - eye).abs().max().item()
    det_err = (torch.linalg.det(R) - 1.0).abs().max().item()
    res = {}
    h0_norm = model.init_state().norm(dim=-1)
    for L, (toks, qs, ys) in test_sets.items():
        correct = 0
        max_drift = 0.0
        for i in range(0, toks.size(0), 2500):
            bt = toks[i:i + 2500].to(device)
            bq = qs[i:i + 2500].to(device)
            by = ys[i:i + 2500].to(device)
            logits, h = model.forward_stepwise(bt, bq)
            correct += (logits.argmax(dim=-1) == by).sum().item()
            drift = (h.norm(dim=-1) - h0_norm).abs().max().item()
            if drift > max_drift:
                max_drift = drift
        res[L] = (100.0 * correct / toks.size(0), max_drift)
    return res, orth_err, det_err


# ---- verbatim from fuzz_verify.py (cycles mode only) --------------------------------------
def gen_s5_cycles(n, L, seed):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        perm = list(range(5))
        s = []
        cyc = [r.randrange(10) for _ in range(r.randint(2, 5))]
        for t in range(L):
            k = cyc[t % len(cyc)]
            i, j = SWAPS[k]
            perm[i], perm[j] = perm[j], perm[i]
            s.append(k)
        q = r.randrange(5)
        out.append((s, q, perm[q]))
    return out


# ---- ours: one-factor ablations ---------------------------------------------------------------
class ExpSpinor(PureSpinorS5):
    """Rotation by matrix_exp of a learned skew matrix instead of a product of reflections.

    A ~ N(0, 1), so rotations start far from identity (M7 starts near identity; I-015c varies that).
    """

    def __init__(self, heads=8, dim=6, n_refl=4):
        super().__init__(heads, dim, n_refl)
        self.A = nn.Parameter(torch.randn(10, heads, dim, dim))
        del self.u
        self.register_parameter("u", None)

    def token_rotations(self):
        R = torch.linalg.matrix_exp(self.A - self.A.transpose(-1, -2))
        eye = torch.eye(self.dim, device=self.A.device, dtype=self.A.dtype)
        pad = eye.view(1, 1, self.dim, self.dim).expand(1, self.heads, self.dim, self.dim)
        return torch.cat([R, pad], dim=0)


class FreeReadout(PureSpinorS5):
    """Unnormalised readout weights (the reference fixes each row norm at 8)."""

    def readout(self, h_flat, q):
        return torch.einsum('bd,bdc->bc', h_flat, self.W[q]) + self.b[q]


ARMS = {
    "base": lambda: PureSpinorS5(heads=8, dim=6, n_refl=4),
    "exp": lambda: ExpSpinor(heads=8, dim=6),
    "dim5": lambda: PureSpinorS5(heads=8, dim=5, n_refl=4),
    "heads1": lambda: PureSpinorS5(heads=1, dim=6, n_refl=4),
    "free_readout": lambda: FreeReadout(heads=8, dim=6, n_refl=4),
}


def run(arm, seeds, epochs, device, smoke):
    n_train = 2_000 if smoke else 200_000
    n_test = 200 if smoke else 10_000
    lengths = (16, 32) if smoke else (128, 512, 2048)
    tr_toks, tr_qs, tr_ys = pack(gen(n_train, 1, 32, seed=1), 32)
    tr_pairs = (tr_toks[:, 0::2] * 11 + tr_toks[:, 1::2]).to(device)
    tr_qs_g = tr_qs.to(device)
    tr_ys_g = tr_ys.to(device)
    test_sets = {L: pack(gen(n_test, L, L, seed=100 + L), L) for L in lengths}
    fuzz_L = 64 if smoke else 2048
    fuzz = {"cycles": pack(gen_s5_cycles(n_test // 5, fuzz_L, seed=7000 + fuzz_L), fuzz_L)}
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = ARMS[arm]().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        n = tr_pairs.size(0)
        bs = 2048
        t0 = time.perf_counter()
        losses = []
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n, device=device)
            loss_sum = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                logits = model.forward_train(tr_pairs[idx], tr_qs_g[idx])
                loss = F.cross_entropy(logits, tr_ys_g[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += loss.item()
            sched.step()
            losses.append(loss_sum / max(1, (n + bs - 1) // bs))
        res, orth_err, det_err = eval_s5(model, test_sets, device)
        fres, _, _ = eval_s5(model, fuzz, device)
        rows.append({
            "arm": arm, "seed": seed, "params": n_params, "bytes": n_bytes, "epochs": epochs,
            "train_s": round(time.perf_counter() - t0, 1), "final_loss": losses[-1],
            "loss_at": {str(e): losses[e - 1] for e in (1, 5, 15, 40, epochs) if e <= epochs},
            "orth_err": orth_err, "det_err": det_err,
            "acc": {str(L): a for L, (a, _) in res.items()},
            "drift": {str(L): d for L, (_, d) in res.items()},
            "fuzz_cycles_acc": fres["cycles"][0],
            "pass": all(a >= 99.0 for a, _ in res.values()),
        })
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=tuple(ARMS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = run(a.arm, a.seeds, 2 if a.smoke else a.epochs, a.device, a.smoke)
    a.out.write_text(json.dumps({"schema": "slrn.i015b.v1", "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
