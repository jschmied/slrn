"""I-015b part 2: rerun the M7 S5 endpoint test with the passing tracker's rotation
parameterisation.

The rotation construction (each token = product of 4 learned reflections in R^6, per head, random
init) follows AndrewPawlowski's PureSpinorS5,
https://gist.github.com/AndrewPawlowski/7f4e0c21f727e66e00394c17efd5977d (revision
72adab3134966b0619b6f805b9ea897e681289f3, solve_s5_spinor.py), used with the author's submission to
our challenge (user go 2026-12-30). Data, training recipe, panels, scoring and the SO4 reference are
M7's, unchanged (slrn/m7.py, slrn/m7_run.py). Arms: PS6x2 keeps M7's 12-coordinate state (2 heads x
6); PS6x8 uses the reference's 48 coordinates (8 heads x 6). The cosine head is M7's (fixed-norm
rows, scale 4), as in the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from slrn import m7, m7_eval, m7_run
from slrn.c3 import CosineHead

SPINOR_ARMS = {"PS6x2": 2, "PS6x8": 8}
ARMS = ("SO4", *SPINOR_ARMS)
N_REFL = 4
DIM = 6


class SpinorTracker(m7.Tracker):
    def __init__(self, arm, book, seed):
        nn.Module.__init__(self)
        self.arm = arm
        self.d = DIM
        self.lanes = SPINOR_ARMS[arm]
        width = self.lanes * DIM
        self.head = CosineHead(width, 120, bias=False)
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.head.weight.uniform_(-(width**-0.5), width**-0.5, generator=rng)
        self.register_buffer("sign", torch.ones(len(book.ops) - 1, 1, DIM), persistent=False)
        self.register_buffer(
            "start", F.normalize(torch.randn(width, generator=rng), dim=0), persistent=False
        )
        raw = torch.randn(len(book.ops) - 1, self.lanes * N_REFL * DIM, generator=rng)
        self.raw = nn.Parameter(raw)

    def continuous(self, r):
        u = F.normalize(r.reshape(len(r), self.lanes, N_REFL, DIM), dim=-1)
        eye = torch.eye(DIM, device=r.device, dtype=r.dtype)
        rot = eye.expand(len(r), self.lanes, DIM, DIM)
        for i in range(N_REFL):
            v = u[:, :, i, :]
            rot = (eye - 2.0 * v.unsqueeze(-1) * v.unsqueeze(-2)) @ rot
        return [rot]


def score(arr, y, book):
    """m7_eval.score with the state-mean table sized to the state width (M7 hard-codes 12)."""
    width = arr["h"].shape[1]
    if width == 12:
        return m7_eval.score(arr, y, book)
    padded = dict(arr)
    h = arr["h"].astype(float)
    means = np.zeros((120, width))
    np.add.at(means, y, h)
    means /= np.bincount(y)[:, None]
    spread = float(np.mean(((h - means[y]) ** 2).sum(1)) ** 0.5)
    padded["h"] = np.zeros((len(h), 12))
    padded["h"][:, 0] = np.linalg.norm(h, axis=1)
    row, strict = m7_eval.score(padded, y, book)
    row["spread_rms"] = spread
    return row, strict


def tracker(arm, book, seed):
    return SpinorTracker(arm, book, seed) if arm in SPINOR_ARMS else m7.Tracker(arm, book, seed)


def state_bytes(arm):
    """True float32 state size; m7_run's report.json records M7's constant 48 for every arm."""
    return 4 * DIM * SPINOR_ARMS[arm] if arm in SPINOR_ARMS else 48


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=(*m7.ALPHABETS, "verify"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--rep", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--hash", help="report.json sha256 (verify)")
    a = ap.parse_args()
    m7_run.ARMS = ARMS
    m7_run.Tracker = tracker
    m7_run.score = score
    if a.task == "verify":
        if not a.hash:
            ap.error("--hash required")
        p, r = m7_run.verify(a.out, a.hash)
        sizes = {k: state_bytes(k) for k in r["arms"]}
        side = a.out / "state_bytes.json"
        if side.is_file() and json.loads(side.read_text()) != sizes:
            raise ValueError(f"{side} disagrees with the recomputed sizes {sizes}")
        print("verified", p["alphabet"], p["rep"], sizes)
        return
    m7_run.run(a.out, m7_run.protocol(a.task, a.rep, a.device))
    (a.out / "state_bytes.json").write_text(json.dumps({k: state_bytes(k) for k in ARMS}) + "\n")


if __name__ == "__main__":
    main()
