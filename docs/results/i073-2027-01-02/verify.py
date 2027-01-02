"""Audit the two disposable receipts from I-073 without fitting a model."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"
RAW = {
    3: ("panel", "01ffa2de641750117fe7dbd8d62906101133148ed178c0033de5cdeec5a74ef3"),
    6: ("wide", "26255f49e97e07c39964537636e696c6ec1a0081b32de8acad86e733fde607cf"),
}
PROBES = ["inside", "outside", "refit", "edit", "untouched"]
CURVES = ["prefix", "independent_prefix", "edit_prefix"]


def total(pairs):
    return [sum(col) for col in zip(*pairs, strict=True)]


def verify(size):
    name, pin = RAW[size]
    raw = gzip.decompress((HERE / f"{name}.json.gz").read_bytes())
    assert sha256(raw).hexdigest() == pin
    d = json.loads(raw)
    assert d["complete"] and d["study"] == "ig-chart-fit"
    assert (d["mode"], d["outcome"], d["seed"], d["size"]) == ("smoke", "SMOKE", 891823, size)
    assert d["systems"] == 8 and [p["index"] for p in d["parents"]] == list(range(8))
    assert d["wall_s"] < d["limit_s"] == 20 * size and d["peak_bytes"] < 4 * 1024**3
    assert max(d["gradient_errors"].values()) < 1.0e-8
    for file, h in {
        **d["pins"],
        "ig_chart_fit.py": d["source_sha256"],
        "frozen_study.py": d["helper_sha256"],
    }.items():
        assert sha256((SRC / file).read_bytes()).hexdigest() == h
    assert d["gates"] == PROBES + CURVES and d["caps"] == [1, 4, 8, 16, 32, 64]
    converged = 0
    starts = set()
    for view in ("original", "twisted"):
        for arm in ("blind", "supervised", "family", "inverse"):
            rows = [p[view][arm] for p in d["parents"]]
            gates = []
            for row in rows:
                assert max(row["roundtrip"]) < 1.0e-8
                assert row["label_bytes"] == (1024 if arm == "supervised" else 0)
                gates.append([row[k] for k in PROBES] + [[row[k][-1], 32] for k in CURVES])
                if arm in ("blind", "supervised"):
                    opt = row["optimizer"]
                    starts.add(opt["starts_sha256"])
                    trials = opt["attempts"]
                    assert len(trials) == 9 and all(0 <= t[2] <= 80 for t in trials)
                    best = min(range(9), key=lambda j: trials[j][0])
                    assert best == opt["selected"] and trials[best][2:5] == [80, 1, False]
                    converged += sum(t[4] for t in trials)
            hits, den = zip(*(total(col) for col in zip(*gates, strict=True)), strict=True)
            failed = [i for i, g in enumerate(gates) if any(20 * h < 19 * n for h, n in g)]
            passed = all(20 * h >= 19 * n for h, n in zip(hits, den, strict=True))
            s = d["scores"][f"{view}/{arm}"]
            assert s["hits"] == list(hits) and s["n"] == list(den)
            assert s["failed_parents"] == failed and s["passed"] == passed
            assert s["train"] == total([row["train"] for row in rows])
            assert s["curves"] == {k: total([row[k] for row in rows]) for k in CURVES}
            if arm in ("family", "inverse"):
                assert hits == den
            else:
                assert len(failed) == 8 and not passed
            if arm == "supervised":
                for metric in ("support", "inside", "outside"):
                    assert s["latent"][metric] == [
                        sum(row["latent"][metric][field] for row in rows)
                        for field in ("within", "n")
                    ]
            print(
                name, view, arm, s["train"][0], hits[1], hits[5], s.get("latent", {}).get("support")
            )
    assert len(starts) == 1 and converged == (2 if size == 3 else 0)
    return [p["geometry"] for p in d["parents"]]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert verify(3) == verify(6)
    print("I-073 verified. Eight paired disposable systems at both sizes.")
