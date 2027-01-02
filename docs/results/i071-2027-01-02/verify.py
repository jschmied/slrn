"""Audit only the archived observations. Recompute all gates and paired intervals."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"
GZ = "01e1905a32ebbaaf5b1807d0035831cbae2f05ed3660adc26d4131940c05d9e8"
RAW = "e03da17b372d75a7ddcb30edd8a7a5024045cf59af97211c5f2be74f0559bd81"
FACTORS = ["classical", "neural", "cubic", "joint", "geometric"]
ARMS = (
    FACTORS
    + [x + "-3" for x in FACTORS]
    + ["degree6", "degree10", "cheb10", "affine", "kernel", "sparse10", "inverse", "family"]
)
SIZES = ["32", "64", "128"]
PROBES = ["inside", "outside", "refit", "edit", "untouched"]
CURVES = ["prefix", "independent_prefix", "edit_prefix"]


def receipt():
    gz = (HERE / "restarts.json.gz").read_bytes()
    assert sha256(gz).hexdigest() == GZ
    raw = gzip.decompress(gz)
    assert sha256(raw).hexdigest() == RAW
    r = json.loads(raw)
    assert r["complete"] and (r["mode"], r["seed"], r["study"], r["outcome"]) == (
        "formal",
        891907,
        "ig-restarts",
        "DIAGNOSTIC",
    )
    assert r["analysis_stream"] == [891907, 9071] and r["views"] == ["original"]
    assert r["caps"] == [1, 4, 8, 16, 32, 64]
    assert 0 < r["wall_s"] < r["limit_s"] == 600 and 0 < r["peak_bytes"] < 4 * 1024**3
    for name, pin in {
        **r["pins"],
        "ig_restarts.py": r["source_sha256"],
        "frozen_study.py": r["helper_sha256"],
    }.items():
        assert sha256((SRC / name).read_bytes()).hexdigest() == pin
    assert len(r["parents"]) == 64
    return r


def table(title, cols):
    names = cols.split()
    return [
        "## " + title,
        "",
        "| " + " | ".join(names) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(names) - 1)) + " |",
    ]


def add(t, *values):
    t.append("| " + " | ".join(map(str, values)) + " |")


def audit(r):
    a = r["analysis"]
    assert a["gates"] == PROBES + CURVES
    weights = np.random.default_rng(r["analysis_stream"]).multinomial(64, [1 / 64] * 64, size=10000)
    rates = {}
    draws = {}
    pairs = set()
    scores = table(
        "Pooled counts",
        "Pairs Arm Train Inside Outside Refit Changed Untouched Original64 Refit64 Edit64 Pass Failures",
    )
    worst = table(
        "Lowest parent rates in percent",
        "Pairs Arm Inside Outside Refit Changed Untouched Original64 Refit64 Edit64",
    )
    curves = table(
        "All-prefix survivors out of 2048 at ticks 1, 4, 8, 16, 32, 64",
        "Pairs Arm Original Refit Edit",
    )
    costs = table(
        "CPU seconds across 64 parents and bytes per system",
        "Pairs Arm Fit/rebuild Refit Edit Evaluate Input Shared Bank Backup",
    )
    opt = table(
        "Solver totals over 576 attempts per row",
        "Pairs Arm Evaluations Iterations Unconverged Selected-unconverged Solver-s Nested-s",
    )
    contrasts = table(
        "Percentage point differences and paired 95% limits",
        "First Second Inside Outside Refit Changed Untouched Original64 Refit64 Edit64",
    )
    for p in r["parents"]:
        bank = p["original"]
        assert set(bank) == set(SIZES)
        changed = bank["32"]["inverse"]["edit"][1]
        assert 0 < changed <= 128
        for n in SIZES:
            assert set(bank[n]) == set(ARMS)
            for x in bank[n].values():
                for k, d in zip(
                    ["train"] + PROBES, [2 * int(n), 256, 256, 256, changed, 128], strict=True
                ):
                    h, total = x[k]
                    assert 0 <= h <= total == d
                for c in CURVES:
                    v = x[c]
                    assert len(v) == 6 and 32 >= v[0] >= v[-1] >= 0 and sorted(v, reverse=True) == v
                assert x["support_bytes"] == 32 * int(n)
            for arm in FACTORS:
                x, y = bank[n][arm], bank[n][arm + "-3"]
                trials = x["optimizer"]["attempts"]
                assert len(trials) == 9
                for loss, fe, it, status, success, seconds in trials:
                    assert (
                        np.isfinite(loss)
                        and fe > 0
                        and 0 <= it <= 80
                        and (status == 0) == success
                        and seconds >= 0
                    )
                for row, stride in ((x, 1), (y, 3)):
                    assert row["optimizer"]["selected"] == min(
                        range(0, 9, stride), key=lambda j: trials[j][0]
                    )
                assert sum(t[-1] for t in trials[::3]) == y["solver_s"]
    for n in SIZES:
        for arm in ARMS:
            key = f"original/{n}/{arm}"
            rows = [p["original"][n][arm] for p in r["parents"]]
            h = np.array([[x[k][0] for k in PROBES] + [x[c][-1] for c in CURVES] for x in rows])
            d = np.array([[x[k][1] for k in PROBES] + [32] * 3 for x in rows])
            hits, den = h.sum(0), d.sum(0)
            rates[key] = hits / den
            draws[key] = (weights @ h) / (weights @ d)
            failed = np.where(np.min(h / d, axis=1) < 0.95)[0].tolist()
            passed = bool(min(rates[key]) >= 0.95)
            assert a["scores"][key] == {
                "hits": hits.tolist(),
                "n": den.tolist(),
                "passed": passed,
                "failed_parents": failed,
                "worst_rate": (h / d).min(0).tolist(),
                "eligible": arm not in ("inverse", "family") and not arm.endswith("-3"),
            }
            if arm == "inverse":
                assert np.array_equal(h, d)
            train = np.sum([x["train"] for x in rows], axis=0)
            add(
                scores,
                n,
                arm,
                f"{train[0]}/{train[1]}",
                *hits,
                "yes" if passed else "no",
                len(failed),
            )
            add(worst, n, arm, *(f"{v * 100:.3f}" for v in (h / d).min(0)))
            add(
                curves,
                n,
                arm,
                *(", ".join(map(str, np.sum([x[c] for x in rows], axis=0))) for c in CURVES),
            )
            times = [
                "rebuild_s" if arm.endswith("-3") else "fit_s",
                "refit_s",
                "edit_s",
                "evaluation_s",
            ]
            sizes = ["support_bytes", "shared_bytes", "bytes", "edit_bytes"]
            assert all(len({x[k] for x in rows}) == 1 for k in sizes)
            add(
                costs,
                n,
                arm,
                *(f"{sum(x[k] for x in rows):.5f}" for k in times),
                *(rows[0][k] for k in sizes),
            )
            if arm in FACTORS:
                runs = [x["optimizer"] for x in rows]
                ts = [t for run in runs for t in run["attempts"]]
                add(
                    opt,
                    n,
                    arm,
                    sum(t[1] for t in ts),
                    sum(t[2] for t in ts),
                    sum(not t[4] for t in ts),
                    sum(not run["attempts"][run["selected"]][4] for run in runs),
                    f"{sum(t[-1] for t in ts):.4f}",
                    f"{sum(t[-1] for t in ts[::3]):.4f}",
                )
                pairs.add((key, key + "-3"))
                for ref in {n, "128"}:
                    for alt in ["degree10", "cheb10"]:
                        pairs.add((key, f"original/{ref}/{alt}"))
    assert set(rates) == set(a["scores"])
    assert a["primary"] == {"original": a["scores"]["original/32/cubic"]["passed"]}
    assert set(a["paired"]) == {x + " vs " + y for x, y in pairs}
    for x, y in sorted(pairs):
        q = np.percentile(draws[x] - draws[y], [2.5, 97.5], axis=0, method="linear")
        delta = np.vstack([rates[x] - rates[y], q]).T
        np.testing.assert_allclose(delta, a["paired"][x + " vs " + y], atol=1e-12, rtol=0)
        add(
            contrasts,
            x[9:],
            y[9:],
            *(f"{m * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]" for m, lo, hi in delta),
        )
    intro = [
        "# I-071 · All matched restart results",
        "",
        "Each row uses 64 parents. Probe denominators are 16384 inside, outside and refit, 8140 changed and 8192 untouched. Long tests use 2048 starts apiece. A failed parent misses at least one 95% gate. The decision uses pooled counts. See [interpretation and protocol](README.md) and [receipt](restarts.json.gz) for zero-based failed parent lists and individual attempts.",
        "",
        "The -3 rows charge reconstruction only in the first time column. Nested solver time is included in nine-start discovery. Input bytes apply once each to acquisition and refit, half again to replacement. Bank includes shared bytes. Backup is one additional slot. Paired differences subtract the second rate from the first using 10,000 shared parent resamples. Limits are descriptive and unadjusted.",
    ]
    return (
        "\n\n".join(
            "\n".join(section) for section in [intro, scores, worst, curves, costs, opt, contrasts]
        )
        + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate tables.md")
    args = parser.parse_args()
    output = audit(receipt())
    target = HERE / "tables.md"
    if args.write:
        target.write_text(output)
    assert target.read_text() == output
    print("I-071 verified. 64 systems, 54 rows, 65 paired intervals per gate.")
