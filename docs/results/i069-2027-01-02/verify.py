"""Verify the frozen formal receipt and derived counts. No new draw."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"
RAW = "45562b5dd4972b63514c673716de76e4a4ce6f36ee8329b37bd7239f25b66b82"
GZ = "a0b92cca6cc6b9865d7b1686f21c186d7310aadbc6e234fcb5d1ba45a572268a"


def receipt():
    gz = (HERE / "factor.json.gz").read_bytes()
    assert sha256(gz).hexdigest() == GZ
    raw = gzip.decompress(gz)
    assert sha256(raw).hexdigest() == RAW
    r = json.loads(raw)
    assert r["complete"] and (r["mode"], r["seed"], r["study"], r["outcome"]) == (
        "formal",
        891903,
        "ig-4f",
        "DIAGNOSTIC",
    )
    assert r["wall_s"] < r["limit_s"] == 600 and r["peak_bytes"] < 4 * 1024**3
    for name, pin in {
        **r["pins"],
        "ig_factor.py": r["source_sha256"],
        "frozen_study.py": r["helper_sha256"],
    }.items():
        assert sha256((SRC / name).read_bytes()).hexdigest() == pin
    assert len(r["parents"]) == 16
    return r


def fmt(row):
    return "| " + " | ".join(map(str, row)) + " |"


def header(s):
    return [fmt(s.split()), fmt(["---"] + ["---:"] * (len(s.split()) - 1))]


SIZES = ("32", "64", "128")
METHODS = [
    "affine",
    "degree6",
    "degree10",
    "cheb10",
    "sparse10",
    "kernel",
    "classical",
    "neural",
    "cubic",
    "joint",
    "geometric",
    "family",
    "inverse",
]
PROBES = ["train", "inside", "outside", "refit", "edit", "untouched"]
WORDS = ["prefix", "independent_prefix", "edit_prefix"]
CONTROL = ("family", "inverse")


def vector(row):
    return [row[k]["within"] for k in PROBES] + [v for k in WORDS for v in row[k]]


def sums(rows):
    return list(map(sum, zip(*(vector(row) for row in rows), strict=True)))


def score(rows, n):
    counts = sums(rows)
    assert len(rows) == 16
    ns = [sum(row[k]["n"] for row in rows) for k in PROBES]
    assert ns == [int(n) * 32, 4096, 4096, 4096, 2026, 2048]
    for row in rows:
        assert row["support_bytes"] == int(n) * 32
        assert row["bytes"] == row["shared_bytes"] + 2 * row["edit_bytes"]
        for k in PROBES:
            item = row[k]
            assert 0 <= item["within"] <= item["covered"] == item["n"]
        for k in WORDS:
            curve = row[k]
            assert (
                len(curve) == 6
                and 32 >= curve[0] >= curve[-1] >= 0
                and sorted(curve, reverse=True) == curve
            )
    results = counts[:6] + counts[11::6]
    assert len(results) == 9
    passes = all(
        20 * hit >= 19 * den for hit, den in zip(results[1:], ns[1:] + [512] * 3, strict=True)
    )
    return results, passes


def table(r):
    assert list(r["caps"]) == [1, 4, 8, 16, 32, 64]
    parents = r["parents"]
    assert all(set(p) == set(SIZES) and all(set(p[n]) == set(METHODS) for n in p) for p in parents)
    lines = [
        "# I-069 · Formal evidence by support size",
        "",
        "[Decision and interpretation](README.md). Counts use .020 observed error.",
        "Train denominator is 32 times pairs per operation. Inside, outside and refit",
        "each use 4096 probes. Changed uses 2026 and untouched 2048. Each word test",
        "uses 512 starts. Family and inverse are privileged throughout. Qualifying",
        "requires all eight nontraining tests to reach 95%.",
        "",
    ]
    for n in SIZES:
        bank = {a: [p[n][a] for p in parents] for a in METHODS}
        lines.extend(
            [
                f"## {n} pairs per operation",
                "",
                *header(
                    "Arm Train Inside Outside Refit Changed Untouched Orig64 Refit64 Edit64 ≥95%"
                ),
            ]
        )
        for a, m in bank.items():
            results, passed = score(m, n)
            assert passed == (a in CONTROL)
            if a == "inverse":
                assert results[1:] == [4096, 4096, 4096, 2026, 2048, 512, 512, 512]
            lines.append(fmt([a, *results, "yes" if passed else "no"]))
        lines += [
            "",
            "### All-prefix survivors",
            "",
            "Each triple gives original / independent refit / edited.",
            "",
            *header("Arm 1 4 8 16 32 64"),
        ]
        for a, m in bank.items():
            totals = sums(m)
            lines.append(fmt([a, *[" / ".join(map(str, totals[i::6])) for i in range(6, 12)]]))
        lines += [
            "",
            "### Paired differences",
            "",
            "Outside and original 64-step counts minus degree ten at the same support.",
            "Each entry gives parents ahead / tied / behind, then the worst and best differences.",
            "The final columns are absolute worst-parent counts out of 256 and 32.",
            "",
            *header("Arm Outside Orig64 Worst-outside Worst-64"),
        ]
        for a, m in bank.items():

            def pair(ix, m=m, ref=bank["degree10"]):
                ds = [vector(x)[ix] - vector(y)[ix] for x, y in zip(m, ref, strict=True)]
                return f"{sum(d > 0 for d in ds)} / {ds.count(0)} / {sum(d < 0 for d in ds)}, {min(ds)} to {max(ds)}"

            lines.append(
                fmt(
                    [
                        a,
                        pair(2),
                        pair(11),
                        min(x["outside"]["within"] for x in m),
                        min(x["prefix"][-1] for x in m),
                    ]
                )
            )
        lines += [
            "",
            "### Cost and fit diagnostics",
            "",
            "Bytes per bank, shared chart and replacement slot. CPU milliseconds",
            "summed over all parents. Evaluation includes scoring. Convergence flags",
            "are reported only for blind iterative fits. Evaluations use the solver's",
            "own count. Max condition is for the affine design in chart coordinates.",
            "Round trip gives the maximum absolute inverse error on the inside probes.",
            "",
            *header(
                "Arm Bank Shared Slot Fit Refit Edit Evaluate Conv. Eval-count Condition Round-trip"
            ),
        ]
        for a, m in bank.items():
            opt = [x["optimizer"] for x in m]
            flags = [v for x in opt for v in x.get("converged", [])]
            neval = sum(sum(x.get("evaluations", [])) for x in opt)
            if flags:
                assert len(flags) == 48
            times = [
                round(1000 * sum(x[k] for x in m), 3)
                for k in ("fit_s", "refit_s", "edit_s", "evaluation_s")
            ]
            diag = ["—", "—"]
            if "condition" in m[0]:
                diag = [
                    f"{max(max(x['condition']) for x in m):.3g}",
                    f"{max(x['inverse_error'] for x in m):.3g}",
                ]
            lines.append(
                fmt(
                    [
                        a,
                        *[m[0][k] for k in ("bytes", "shared_bytes", "edit_bytes")],
                        *times,
                        f"{sum(flags)}/48" if flags else "—",
                        neval or "—",
                        *diag,
                    ]
                )
            )
        lines.append("")
    return "\n".join(lines)


def differences(r, local):
    changes = []
    for i, (p, q) in enumerate(zip(r["parents"], local["parents"], strict=True)):
        for n in SIZES:
            for a in METHODS:
                x, y = vector(p[n][a]), vector(q[n][a])
                changes.extend(
                    [i, n, a, j, u, v] for j, (u, v) in enumerate(zip(x, y, strict=True)) if u != v
                )
    return changes


def supplement(r):
    body = gzip.decompress((HERE / "sensitivity.json.gz").read_bytes())
    assert (
        sha256(body).hexdigest()
        == "14a50248415199083cc3a2101232aa065611aeaf36925d40c1ce47fa34744c4e"
    )
    local = json.loads(body)
    assert len(local["parents"]) == 16 and len(local["diffs"]) == 173
    for i, n, a, j, u, v in local["diffs"]:
        assert u != v and u == vector(r["parents"][i][n][a])[j]
    for arm in ("classical", "neural", "cubic"):
        for key in ("3x80", "3x240", "9x80", "9x240"):
            rows = [p[arm][key] for p in local["parents"]]
            assert all(len(row["attempts"]) == int(key[0]) for row in rows)
            cols = [
                "train",
                "inside",
                "outside",
                "refit_probe",
                "change",
                "other",
                "long",
                "refit",
                "edited",
            ]
            counts = [sum(row[k] for row in rows) for k in cols]
            if arm == "cubic" and key.startswith("9"):
                assert counts == [1024, 4096, 4096, 4096, 2026, 2048, 512, 512, 512]
            print(arm, key, counts, sum(z[2] for row in rows for z in row["attempts"]))
    return local


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    formal = receipt()
    assert table(formal) == (HERE / "tables.md").read_text()
    aux = supplement(formal)
    print("0/11 blind arms qualified at any support. Both privileged controls passed.")
    if args.replay:
        from slrn import ig_factor as f

        rerun = {"seed": formal["seed"], "mode": "formal"}
        assert f.work(rerun, lambda: None)
        table(rerun)
        delta = differences(formal, rerun)
        print(
            "Different counts vs formal",
            len(delta),
            "Same differences as audit",
            delta == aux["diffs"],
        )
