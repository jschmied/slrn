"""I-015c stage B: M7 unchanged except for 47x its training schedule (the sufficient switch found in
stage A).

Every arm, data draw, panel, score, the replay verifier and the retention rule are M7's
(slrn/m7_run.py). Only the step list changes: the warm-up and main cycles are each repeated 47 times
(0.30M -> 14.1M sequences), so the cosine learning-rate schedule stretches with it. Registration:
docs/plan/i015c-recipe-cross.md, stage B.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.c3 import LENGTHS, MAIN_CYCLES, WARM, WARM_CYCLES
from slrn import m7_run

SCALE = 47
_protocol = m7_run.protocol


def protocol(alphabet, rep, device):
    p = _protocol(alphabet, rep, device)
    if rep:
        p["steps"] = list(WARM * (WARM_CYCLES * SCALE) + LENGTHS * (MAIN_CYCLES * SCALE))
        p["budget_scale"] = SCALE
        p["sources"]["slrn/m7_long.py"] = m7_run.sha(m7_run.ROOT / "slrn/m7_long.py")
    return p


def across_full(out, hashes):
    """Stage B aggregate (full only, #6675): verify full-1 and full-2 individually against the exact
    CUDA protocols, then AND each arm's panel passes through length 256 across both reps."""
    if len(hashes) != 2:
        raise ValueError("two hashes required: full-1 full-2")
    passed = dict.fromkeys(m7_run.ARMS, True)
    for rep, h in zip((1, 2), hashes, strict=True):
        p, r = m7_run.verify(out / f"full-{rep}", h)
        if p != protocol("full", rep, "cuda"):
            raise ValueError(f"full-{rep}: not the registered CUDA protocol")
        if set(r["arms"]) != set(m7_run.ARMS):
            raise ValueError(f"full-{rep}: arms {sorted(r['arms'])}")
        for k, row in r["arms"].items():
            passed[k] &= all(s["pass"] for n, s in row["scores"].items() if int(n) <= 256)
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=("full", "verify", "across-full"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--rep", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--hashes", nargs="+")
    a = ap.parse_args()
    m7_run.protocol = protocol
    if a.task == "verify":
        if len(a.hashes or []) != 1:
            ap.error("one hash required")
        print("verified", m7_run.verify(a.out, a.hashes[0])[0]["alphabet"])
    elif a.task == "across-full":
        print(json.dumps(across_full(a.out, a.hashes or []), sort_keys=True))
    else:
        m7_run.run(a.out, protocol(a.task, a.rep, a.device))


if __name__ == "__main__":
    main()
