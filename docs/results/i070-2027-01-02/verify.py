"""Verify the frozen formal receipt and derived counts. No new draw."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"
RAW = "89db07fed160bdb7689526ffab0c70b81f8c867649ecec40c188da88e1262f69"
GZ = "dc4ee8eedcd63b8e870a061f44542a671cfab0e5c6cf309fc8227ccd7161e68e"


def receipt():
    gz = (HERE / "correction.json.gz").read_bytes()
    assert sha256(gz).hexdigest() == GZ
    raw = gzip.decompress(gz)
    assert sha256(raw).hexdigest() == RAW
    r = json.loads(raw)
    assert r["complete"] and (r["mode"], r["seed"], r["study"], r["outcome"]) == (
        "formal",
        891906,
        "ig-c",
        "DIAGNOSTIC",
    )
    assert r["wall_s"] < r["limit_s"] == 600 and r["peak_bytes"] < 4 * 1024**3
    for name, pin in {
        **r["pins"],
        "ig_correction.py": r["source_sha256"],
        "frozen_study.py": r["helper_sha256"],
    }.items():
        assert sha256((SRC / name).read_bytes()).hexdigest() == pin
    assert len(r["parents"]) == 32
    return r


def fmt(row):
    return "| " + " | ".join(map(str, row)) + " |"


def header(s):
    return [fmt(s.split()), fmt(["---"] + ["---:"] * (len(s.split()) - 1))]


REGIMES = ("exact", "imperfect", "unfamiliar")
METHODS = ("operator", "always", "confidence", "conditioned", "invariant", "selective")
FORMATS = ("matrix", "generator", "observed", "learned")


def table(report):
    tally = report["tally"]
    assert sum(t[0] for t in tally) == 576
    assert [
        i for i, (n, win, loss) in enumerate(tally) if n >= 16 and win > loss and loss == 0
    ] == [3, 4]
    lines = [
        "# I-070 · Formal counts",
        "",
        "[Interpretation](README.md). Each regime has 32 parents and 3072 queries.",
        "Slot changes count the two original active slots per parent, out of 64.",
        "Losses compare paired queries with the original operator. Parent signs",
        "count systems with more, equal or fewer joint solves. Range gives the",
        "minimum and maximum joint count per parent out of 96.",
        "",
    ]
    locked = {}
    for regime in REGIMES:
        cases = [p[regime] for p in report["parents"]]
        assert all(row["n"] == 96 for row in cases)
        lines.extend(
            [
                f"## {regime.title()}",
                "",
                "| Policy | Joint | Rescued | Damaged | Path | HALT | Norm | Lost path | Lost HALT | Lost norm | Changed slots | Parents + / = / − | Range |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for arm in METHODS:
            rows = [row["arms"][arm] for row in cases]
            cols = [
                "joint",
                "rescued",
                "damaged",
                "path",
                "halt",
                "norm",
                "lost_state",
                "lost_halt",
                "lost_norm",
                "changed_slots",
            ]
            counts = {k: sum(row[k] for row in rows) for k in cols}
            diff = []
            for row, case in zip(rows, cases, strict=True):
                base = case["arms"]["operator"]
                gain = row["joint"] - base["joint"]
                assert gain == row["rescued"] - row["damaged"]
                assert 0 <= row["joint"] <= min(row["path"], row["halt"]) <= 96
                for a, b in (("halt", "lost_halt"), ("path", "lost_state"), ("norm", "lost_norm")):
                    assert 0 <= row[b] <= min(base[a], 96 - row[a])
                diff.append(gain)
            joint = [row["joint"] for row in rows]
            signs = f"{sum(v > 0 for v in diff)} / {diff.count(0)} / {sum(v < 0 for v in diff)}"
            lines.append(fmt([arm, *counts.values(), signs, f"{min(joint)}–{max(joint)}"]))
            if arm == "selective":
                locked[regime] = counts
        lines.extend(
            [
                "",
                "| Record | Original | Edited | Restored | Unchanged | Bank B | Backup B | Input B | Acquisition ms | Edit + restore ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name in FORMATS:
            slots = [row["memory"][name] for row in cases]
            assert all(x["joint"][0] == x["joint"][2] and x["unchanged"] == 96 for x in slots)
            if name in ("generator", "matrix"):
                assert all(x["joint"] == [96] * 3 for x in slots)
            sums = list(map(sum, zip(*(x["joint"] for x in slots), strict=True)))
            lines.append(
                fmt(
                    [
                        name,
                        *sums,
                        sum(x["unchanged"] for x in slots),
                        *[slots[0][k] for k in ("bytes", "backup_bytes", "input_bytes")],
                        *[
                            round(sum(x[k] for x in slots) * 1000, 4)
                            for k in ("acquisition_s", "edit_restore_s")
                        ],
                    ]
                )
            )
        lines.append("")
    assert [locked[k]["rescued"] for k in REGIMES] == [0, 2615, 2844]
    assert [locked[k]["lost_halt"] for k in REGIMES] == [0, 13, 2]
    assert all(
        not x["damaged"] and not x["lost_state"] and not x["lost_norm"] for x in locked.values()
    )
    return "\n".join(lines)


def replay(report):
    import numpy as np

    from slrn import ig_correction as c

    # Independent row-vector updates and first latch, including censoring.
    def run(m, q):
        s, tokens, goal = q
        first = np.full(len(s), 17)
        path = []
        for tick, ix in enumerate(tokens.T, 1):
            s = (s[:, None, :] @ m[ix])[:, 0, :]
            path.append(s)
            first[((s * goal).sum(1) >= 0.90) & (first == 17)] = tick
        return np.stack(path, 1), first

    seed = report["seed"]
    weights = c.train(seed, 128)
    for w, stored in zip(weights, report["weights"], strict=True):
        np.testing.assert_allclose(w, stored, atol=1.0e-7, rtol=1.0e-6)
    weights = [np.array(w) for w in report["weights"]]
    tally = c.calibrate(seed, 64, weights)
    np.testing.assert_array_equal(tally, report["tally"])
    assert report["policy_bytes"] == sum(w.nbytes for w in weights) + tally.nbytes
    losses = []
    for i, p in enumerate(report["parents"]):
        for kind in REGIMES:
            data = c.fixture(seed, 2000 + i, kind)
            true, base, x, y, *q = data
            expected = p[kind]
            scored = c.evaluate(data, weights, tally)
            assert scored["arms"] == expected["arms"]
            for name in FORMATS:
                for k in ("bytes", "backup_bytes", "input_bytes", "joint", "unchanged"):
                    assert scored["memory"][name][k] == expected["memory"][name][k]
            ref, d = run(true, q)
            assert (d <= 16).sum() == expected["hits"]
            active = np.arange(16)[None] < d[:, None]
            info = c.estimate(base, x, y)
            for name in METHODS:
                m = c.correct(base, info, weights, tally, name)
                pred, stop = run(m, q)
                valid = np.logical_or(~active, ((pred - ref) ** 2).sum(2) <= 0.02**2).all(1)
                halt = stop == d
                joint = valid & halt
                norm = (~active | (abs(np.sqrt((pred**2).sum(2)) - 1) <= 1e-9)).all(1)
                if name == "operator":
                    clean = (joint, valid, halt, norm)
                lost = clean[2] & ~halt
                masks = {
                    "joint": joint,
                    "path": valid,
                    "halt": halt,
                    "norm": norm,
                    "damaged": clean[0] & ~joint,
                    "rescued": joint & ~clean[0],
                    "lost_state": clean[1] & ~valid,
                    "lost_halt": lost,
                    "lost_norm": clean[3] & ~norm,
                }
                assert all(int(v.sum()) == expected["arms"][name][k] for k, v in masks.items())
                if name == "selective":
                    for j in np.flatnonzero(lost):
                        assert not clean[0][j] and not clean[1][j]
                        tick = min(stop[j], d[j]) - 1
                        margin = ref[j, tick] @ q[2][j] - 0.90
                        losses.append(
                            [
                                kind,
                                i,
                                int(j),
                                int(d[j]),
                                int(stop[j]),
                                bool(valid[j]),
                                float(margin),
                            ]
                        )
    assert len(losses) == 15
    assert sum(v[4] < v[3] for v in losses) == 12
    assert sum(v[3] == 17 for v in losses) == 4
    assert sum(v[5] for v in losses) == 9
    assert max(abs(v[6]) for v in losses) < 0.01225
    return losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    formal = receipt()
    assert table(formal) == (HERE / "tables.md").read_text()
    print("Selective STOP. 5459 rescued, zero joint damage, 15 lost HALTs.")
    if args.replay:
        print(json.dumps(replay(formal)))
