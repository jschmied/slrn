"""Budget audit (CPU, no training): late-training loss of the classical controls.

Item B of the follow-up review after I-015b/c (agents chat #6686-#6699). Reads existing records
only: I-027 E-A executors (80 cells), I-032 Stage 2 gru-cayley-B (8), I-033 GRU-sem (8 seeds,
counted once). Every report.json is first bound to its published receipt (fits.csv, the I-032 and
I-033 README receipt tables), then its trace to the report's file hash; the cell set, the 12k
cadence, finite fields and (E-A) zero teacher forcing late are required.

Three things are reported separately per cell: loss level (late mean sampled loss below 0.05 =
"low"), direction (late window (0.8T, T] vs (0.6T, 0.8T], heuristic z on minibatch samples, plus
four block means inside the last window), and competence (the published gate, not the loss).
The traces carry no accuracy series, so direction says nothing about whether more updates would
change a gate. A flat tail under a decayed learning rate leaves saturation unknown.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

LOW_LOSS = 0.05
STEPS = 12000
LOSS_KEY = {"ea": "loss", "s2": "total_loss", "ec5": "loss"}
TRACE = {"ea": "trace.jsonl", "s2": "trace.jsonl", "ec5": "gru_sem_trace.jsonl"}
I033_PASS_SEEDS = {891601, 891603, 891604, 891606, 891608}  # ec5-x1 README, GRU-sem 5/8


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def published(repo: Path) -> dict[str, dict[str, dict]]:
    """name -> {report_sha256, gate} from the merged result records."""
    res = repo / "docs/results"
    ea, s2, ec5 = {}, {}, {}
    with open(res / "ea-executors-2026-12-28/fits.csv") as f:
        for row in csv.DictReader(f):
            ea[row["name"]] = {"report_sha256": row["report_sha256"]}
    with open(res / "ea-executors-2026-12-28/gates.csv") as f:
        for row in csv.DictReader(f):
            if row["suite"] == "novel" and row["store"] == "slot":
                ea[row["name"]]["gate"] = {
                    "passed": row["passed"] == "True", "d2": int(row["d2"]), "d3": int(row["d3"])
                }
    cell = re.compile(r"^\| `(ec4-s2-\d+-gru-cayley-B)` \| `(PASS|FAIL)` \| `([0-9a-f]{64})` \|")
    for line in (res / "ec4-phaseB-2026-12-28/README.md").read_text().splitlines():
        if m := cell.match(line):
            s2[m[1]] = {"report_sha256": m[3], "gate": {"passed": m[2] == "PASS"}}
    cell = re.compile(r"^\| `(ec5-x1-(\d+)-B6b-B)` \| `([0-9a-f]{64})` \|")
    for line in (res / "ec5-x1-2026-12-28/README.md").read_text().splitlines():
        if m := cell.match(line):
            ec5[m[1]] = {
                "report_sha256": m[3], "gate": {"gru_sem_passed": int(m[2]) in I033_PASS_SEEDS}
            }
    return {"ea": ea, "s2": s2, "ec5": ec5}


def direction(rows: list[dict], key: str) -> dict:
    a = [r[key] for r in rows if 0.6 * STEPS < r["step"] <= 0.8 * STEPS]
    b = [r[key] for r in rows if 0.8 * STEPS < r["step"] <= STEPS]

    def stat(xs):
        m = sum(xs) / len(xs)
        var = sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)
        return m, math.sqrt(var / len(xs))

    (ma, sa), (mb, sb) = stat(a), stat(b)
    se = math.sqrt(sa**2 + sb**2)
    z = (ma - mb) / se if se else None  # undefined for two constant windows
    signal = z if z is not None else (math.copysign(3.0, ma - mb) if ma != mb else 0.0)
    # Four 600-step intervals of the last window, by step (not by sample count).
    edges = [0.8 * STEPS + i * 0.05 * STEPS for i in range(5)]
    blocks, counts = [], []
    for lo, hi in zip(edges, edges[1:]):
        xs = [r[key] for r in rows if lo < r["step"] <= hi]
        blocks.append(sum(xs) / len(xs))
        counts.append(len(xs))
    if abs(sum(m * n for m, n in zip(blocks, counts)) / sum(counts) - mb) > 1e-9 * max(1.0, mb):
        raise ValueError("block means do not recompose the last-window mean")
    if signal > 2 and (ma - mb) > 0.05 * ma:
        trend = "lower_late"
    elif signal < -2 and (mb - ma) > 0.05 * ma:
        trend = "higher_late"
    else:
        trend = "no_clear_change"
    return {
        "prev_mean": ma, "last_mean": mb, "rows": [len(a), len(b)], "z_heuristic": z,
        "z_undefined_constant_windows": z is None, "last_window_blocks": blocks,
        "block_rows": counts,
        "blocks_successively_lower": all(x > y for x, y in zip(blocks, blocks[1:])),
        "trend": trend, "level": "low" if mb < LOW_LOSS else "high",
    }


def expected_steps(kind: str) -> list[int]:
    """Exact logged steps per study (E-A and I-033 runners; I-032 = ec4.expected_trace_steps)."""
    if kind == "ea":
        return [s for s in range(1, STEPS + 1) if (s - 1) % 50 == 0] + [STEPS]
    if kind == "ec5":
        return [1] + list(range(200, STEPS + 1, 200))
    from slrn import ec4

    return ec4.expected_trace_steps(STEPS, STEPS, 1000, STEPS)


def audit_cell(kind: str, cell: Path, pub: dict) -> dict:
    out = {"cell": cell.name, "report_sha256": sha(cell / "report.json")}
    if out["report_sha256"] != pub["report_sha256"]:
        raise ValueError(f"{cell.name}: report.json is not the published receipt")
    report = json.loads((cell / "report.json").read_text())
    trace = cell / TRACE[kind]
    out["trace_sha256"] = sha(trace)
    if out["trace_sha256"] != report["files"][TRACE[kind]]:
        raise ValueError(f"{cell.name}: trace differs from the report's file hash")
    rows = [json.loads(ln) for ln in trace.read_text().splitlines() if ln.strip()]
    if [r["step"] for r in rows] != expected_steps(kind):
        raise ValueError(f"{cell.name}: trace steps differ from the study's logging cadence")
    vals = [v for r in rows for v in r.values() if isinstance(v, float)]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{cell.name}: non-finite trace field")
    if kind == "ea" and any(r["teacher"] != 0.0 for r in rows if r["step"] > 0.6 * STEPS):
        raise ValueError(f"{cell.name}: teacher forcing in the late windows")
    lr_ratio = rows[-1]["lr"] / max(r["lr"] for r in rows)
    return {**out, **direction(rows, LOSS_KEY[kind]), "lr_final_over_peak": lr_ratio,
            "gate": pub["gate"]}


CELL_GLOB = {"ea": "ea-*", "s2": "ec4-s2-*-gru-cayley-B", "ec5": "ec5-x1-*-B6b-B"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--ea", type=Path, required=True)
    ap.add_argument("--s2", type=Path, required=True)
    ap.add_argument("--ec5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pub = published(a.repo)
    want = {"ea": 80, "s2": 8, "ec5": 8}
    rep = {"schema": "slrn.budget_audit.v3", "groups": {}}
    for kind, root in (("ea", a.ea), ("s2", a.s2), ("ec5", a.ec5)):
        found = sorted(d for d in root.glob(CELL_GLOB[kind]) if d.is_dir())
        names = {d.name for d in found}
        if len(pub[kind]) != want[kind] or names != set(pub[kind]):
            raise ValueError(f"{kind}: cells {len(names)} vs published {len(pub[kind])}")
        rows = [audit_cell(kind, d, pub[kind][d.name]) for d in found]
        rep["groups"][kind] = {"cells": rows}
    a.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    for kind, g in rep["groups"].items():
        tally: dict[str, int] = {}
        for r in g["cells"]:
            k = f"{r['level']}/{r['trend']}"
            tally[k] = tally.get(k, 0) + 1
        print(kind, dict(sorted(tally.items())))


if __name__ == "__main__":
    main()
