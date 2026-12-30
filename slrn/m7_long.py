"""I-015c stage B: M7 unchanged except for 47x its training schedule (the sufficient switch found in
stage A).

Every arm, data draw, panel, score, the replay verifier and the retention rule are M7's
(slrn/m7_run.py). Only the step list changes: the warm-up and main cycles are each repeated 47 times
(0.30M -> 14.1M sequences), so the cosine learning-rate schedule stretches with it. Registration:
docs/plan/i015c-recipe-cross.md, stage B.
"""

from __future__ import annotations

import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=(*m7_run.ALPHABETS, "verify", "across"))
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
    elif a.task == "across":
        m7_run.across(a.out, a.hashes or [])
    else:
        m7_run.run(a.out, protocol(a.task, a.rep, a.device))


if __name__ == "__main__":
    main()
