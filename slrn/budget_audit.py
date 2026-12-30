"""Budget audit (CPU, no training): were the classical controls still learning at the end?

Item B of the follow-up review after I-015b/c (agents chat #6686-#6695). Reads existing records
only: I-027 E-A executors, I-032 Stage 2 gru-cayley-B, I-033 GRU-sem. For each cell it checks that
the trace is the one its report hashes, then compares the mean training loss of two adjacent late
windows, (0.6T, 0.8T] and (0.8T, T]. A late mean below 0.05 is "fit". Otherwise a clear drop is
"still falling". No clear drop under a decayed learning rate is "flat under decay, saturation
unknown": a cosine tail flattens any curve. The traces log one minibatch loss every 50-200 steps
and no accuracy, so this audits fitting only. Transfer and held-out gates are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

LOSS_KEY = {"ea": "loss", "s2": "total_loss", "ec5": "loss"}
FIT_LOSS = 0.05  # late mean training loss below this: fitted (a further drop is polishing)
TRACE = {"ea": "trace.jsonl", "s2": "trace.jsonl", "ec5": "gru_sem_trace.jsonl"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(rows: list[dict], key: str) -> dict:
    total = rows[-1]["step"]
    a = [r for r in rows if 0.6 * total < r["step"] <= 0.8 * total]
    b = [r for r in rows if 0.8 * total < r["step"] <= total]

    def stat(w):
        xs = [r[key] for r in w]
        m = sum(xs) / len(xs)
        var = sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)
        return m, math.sqrt(var / len(xs)), len(xs)

    (ma, sa, na), (mb, sb, nb) = stat(a), stat(b)
    z = (ma - mb) / math.sqrt(sa**2 + sb**2) if sa or sb else 0.0
    rel = (ma - mb) / ma if ma else 0.0
    peak = max(r["lr"] for r in rows)
    lr_ratio = rows[-1]["lr"] / peak
    if mb < FIT_LOSS:
        label = "fit"
    elif z > 2 and rel > 0.05:
        label = "still_falling"
    elif lr_ratio < 0.2:
        label = "flat_under_decay_unknown"
    else:
        label = "flat"
    return {
        "steps": total,
        "late_prev_mean": ma,
        "late_last_mean": mb,
        "rows": [na, nb],
        "rel_drop": rel,
        "z": z,
        "lr_final_over_peak": lr_ratio,
        "label": label,
    }


def audit_cell(kind: str, cell: Path) -> dict:
    report = json.loads((cell / "report.json").read_text())
    trace = cell / TRACE[kind]
    if sha(trace) != report["files"][TRACE[kind]]:
        return {"cell": cell.name, "status": "trace_hash_mismatch"}
    rows = [json.loads(ln) for ln in trace.read_text().splitlines() if ln.strip()]
    return {"cell": cell.name, "status": "ok", **windows(rows, LOSS_KEY[kind])}


def cells(kind: str, root: Path) -> list[Path]:
    if kind == "ea":
        return sorted(d for d in root.glob("ea-*") if d.is_dir())
    if kind == "s2":
        return sorted(root.glob("ec4-s2-*-gru-cayley-B"))
    # I-033: B6b-A and B6b-B GRU-sem records are byte-identical per seed; count each seed once.
    return sorted(root.glob("ec5-x1-*-B6b-B"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ea", type=Path, required=True)
    ap.add_argument("--s2", type=Path, required=True)
    ap.add_argument("--ec5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rep = {"schema": "slrn.budget_audit.v1", "groups": {}}
    for kind, root in (("ea", a.ea), ("s2", a.s2), ("ec5", a.ec5)):
        rows = [audit_cell(kind, c) for c in cells(kind, root)]
        counts: dict[str, int] = {}
        for r in rows:
            k = r.get("label", r["status"])
            counts[k] = counts.get(k, 0) + 1
        rep["groups"][kind] = {"cells": rows, "labels": counts}
    a.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    for kind, g in rep["groups"].items():
        print(kind, g["labels"])


if __name__ == "__main__":
    main()
