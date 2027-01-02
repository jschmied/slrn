"""Audit IG-2V. Optional paired replay of the archived panel, with no ledger writes."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"
CAPS = (4, 8, 16, 32, 64)
LIVE = ("indexed-full", "indexed", "ig", "gru", "mlp", "loop", "ssm", "bilinear")
RAW = "7f733e27357859c0cb5425bf0bf3b83e4eef57571baa2d921bbdea997e834cf0"
GZ = "9649d9ff8d7497631ee77a6bc1180a3c98ab1c55865cd40ffb408c6b999a858a"


def receipt():
    gz = (HERE / "visible.json.gz").read_bytes()
    assert sha256(gz).hexdigest() == GZ
    raw = gzip.decompress(gz)
    assert sha256(raw).hexdigest() == RAW
    r = json.loads(raw)
    assert r["complete"] and (r["mode"], r["seed"], r["study"], r["outcome"]) == (
        "formal",
        891904,
        "ig-2v",
        "DIAGNOSTIC",
    )
    assert r["wall_s"] < r["limit_s"] == 600 and r["peak_bytes"] < 4 * 1024**3
    for name, pin in {
        **r["pins"],
        "ig_visible.py": r["source_sha256"],
        "frozen_study.py": r["helper_sha256"],
    }.items():
        assert sha256((SRC / name).read_bytes()).hexdigest() == pin
    assert (
        sha256(
            gzip.decompress((HERE.parent / "i065-2027-01-02/blind.json.gz").read_bytes())
        ).hexdigest()
        == r["receipt"]
    )
    return r


def check(r):
    parents = r["parents"]
    assert len(parents) == 32
    names = set(parents[0]["arms"])
    assert len(names) == 62
    for i, p in enumerate(parents):
        assert (p["i"], p["draws"], set(p["arms"])) == (i, 256, names)
        for name, arm in p["arms"].items():
            hits = joint = 0
            for cap in CAPS:
                c = arm["caps"][str(cap)]
                ref = p["arms"]["indexed-full"]["caps"][str(cap)]
                hits += c["bin"]
                joint += c["bin_joint"]
                assert ref["joint"] == p["kept"] == c["total"] == c["accepted"]
                assert hits == ref["hit"] == c["hit"] == p["kept"] - c["censored"]
                assert joint + c["censored_joint"] == c["joint"]
                assert c["first"] + c["early"] + c["late"] == p["kept"]
                assert (
                    c["useful"]
                    <= c["bin_joint"]
                    <= min(c["bin_state"], c["bin_route"], c["bin_first"])
                    <= c["bin"]
                )
                assert c["wrong_stable"] <= c["stable"] <= c["live"]
                if "-shock" in name and cap > 4:
                    clean = p["arms"][name.split("-shock")[0]]["caps"]
                    assert c["recovered_path"] <= c["recovered"] <= c["eligible"]
                    assert c["eligible"] == clean[str(cap)]["joint"] - clean["4"]["bin_joint"]

    def totals(name, key, caps=CAPS):
        return [sum(p["arms"][name]["caps"][str(c)][key] for p in parents) for c in caps]

    assert totals("ig", "bin") == [2401, 150, 140, 98, 58]
    for name in sorted(names):
        print(
            name,
            totals(name, "bin_joint"),
            "joint",
            totals(name, "joint"),
            "false stops",
            totals(name, "false_stop"),
        )
        if "-shock" in name:
            print(
                "  eligible, terminal, path",
                *[totals(name, k, CAPS[1:]) for k in ("eligible", "recovered", "recovered_path")],
            )


def replay(r):
    import numpy as np
    import torch

    from slrn import ig_visible as v

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    score = v.score
    masks = []

    def audit(out, truth, clean=None):
        rows, solved = score(out, truth, clean)
        state, route, halt, reject = [a.numpy() for a in out]
        d = truth["depth"]
        steps = np.arange(1, 65)
        valid = np.isfinite(state).all(-1) & np.isfinite(route).all(-1) & np.isfinite(halt)
        first = np.where((halt >= 0) & valid, steps, 65).min(1)
        good = (
            np.sum((state.astype(float) - truth["states"][:, 1:]) ** 2, axis=-1) <= 0.02**2
        ) & valid
        right = (route.argmax(-1) == truth["actions"]) & valid
        late = (d > 4) & (d <= 64)
        item = {}
        for cap in CAPS:
            end = np.minimum(d, cap)
            active = steps <= end[:, None]
            stop = np.minimum(d, cap + 1) == np.minimum(first, cap + 1)
            path = np.all(~active | good, 1)
            routes = np.all(~active | right, 1)
            joint = (reject < 0) & stop & path & routes
            assert np.array_equal(joint, solved[cap])
            row = rows[str(cap)]
            for k, flag in (("joint", joint), ("route", routes), ("state", path), ("first", stop)):
                assert int(flag.sum()) == row[k]
            if clean is not None and cap > 4:
                eligible = clean[cap] & (d > 4)
                recovered = (
                    eligible & stop & routes & (reject < 0) & good[np.arange(len(d)), end - 1]
                )
                strict = recovered & np.all(~active | (steps < 8) | good, 1)
                assert recovered.sum() == row["recovered"] and strict.sum() == row["recovered_path"]
                if cap == 64:
                    item["split"] = [
                        int(x.sum())
                        for x in (
                            eligible & late,
                            recovered & late,
                            eligible & ~late,
                            recovered & ~late,
                        )
                    ]
        item["later"] = late & joint
        item["bad_before_latch"] = int(((~valid) & active & (steps <= first[:, None])).any(1).sum())
        masks.append(item)
        return rows, solved

    replayed = {"seed": r["seed"], "mode": "formal"}
    with patch.object(v, "score", audit):
        assert v.work(replayed, lambda: None)
    assert r["inventory"] == replayed["inventory"]
    differences = []
    extra = []
    it = iter(masks)
    for p, want in zip(replayed["parents"], r["parents"], strict=True):
        a = {name: next(it) for name in p["arms"]}
        assert p["kept"] == want["kept"] and set(p["arms"]) == set(want["arms"])
        for name, row in p["arms"].items():
            for cap, stats in row["caps"].items():
                target = want["arms"][name]["caps"][cap]
                assert stats.keys() == target.keys()
                differences.extend(
                    [p["i"], name, cap, k, val, target[k]]
                    for k, val in stats.items()
                    if val != target[k]
                )
        paired = {}
        for name in LIVE[2:]:
            live = a[name]["later"]
            fixed = a[name + "-identity"]["later"]
            paired[name] = [int((live & ~fixed).sum()), int((~live & fixed).sum())]
        extra.append(
            {
                "paired": paired,
                "recovery": {n: v["split"] for n, v in a.items() if "split" in v},
                "invalid": {n: a[n]["bad_before_latch"] for n in LIVE},
            }
        )
    assert next(it, None) is None
    return {"parents": extra, "differences": differences}


def cap_tables(report):
    parents = report["parents"]

    def fmt(items):
        return "| " + " | ".join(map(str, items)) + " |"

    lines = [
        "# I-068 · Formal cap tables",
        "",
        "[Interpretation and definitions](README.md). Each row uses all 4,184 queries.",
        "Joint includes correct censoring. Correct states and routes use the true active transitions.",
        "Ticks count model work until its first predicted stop. Full forced cost is 4,184 times the cap.",
        "Useful counts are within the newly reachable hit bin. The first bin has no previous cap.",
        "Nonfinite counts reference-active queries even after the predicted stop.",
        "",
        "## Four-tick inventory",
        "",
        "Writer and query MACs use the I-065 dense convention. These are reference",
        "counts for the original architecture. A long rollout amortizes setup differently.",
        "",
        "| Arm | Parameters | Writer MACs | Query MACs | Bank B | State B |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["inventory"].items():
        lines.append(
            fmt(
                [
                    name,
                    *[
                        row[k]
                        for k in ("total", "writer_macs", "query_macs", "bank_bytes", "state_bytes")
                    ],
                ]
            )
        )
    for cap in CAPS:
        lines.extend(
            [
                "",
                f"## Cap {cap}",
                "",
                "| Arm | Joint | Terminal | Early | Late | False stops / censored | States / routes / transitions | Ticks | Useful / bin | Nonfinite |",
                "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |",
            ]
        )
        for name in sorted(parents[0]["arms"]):
            if "-shock" in name:
                continue
            rows = [p["arms"][name]["caps"][str(cap)] for p in parents]
            c = {k: sum(r[k] for r in rows) for k in rows[0]}
            lines.append(
                fmt(
                    [
                        name,
                        c["joint"],
                        c["terminal"],
                        c["early"],
                        c["late"],
                        f"{c['false_stop']} / {c['censored']}",
                        f"{c['correct_states']} / {c['correct_routes']} / {c['transitions']}",
                        c["actual_ticks"],
                        f"{c['useful']} / {c['bin']}",
                        c["nonfinite"],
                    ]
                )
            )
    return "\n".join(lines) + "\n"


def paired_audit(r):
    body = gzip.decompress((HERE / "paired.json.gz").read_bytes())
    assert (
        sha256(body).hexdigest()
        == "9b7fd8779c3762020a8d6d36eae07edb5284258134a57591d40bd2b77fd0cb32"
    )
    extra = json.loads(body)
    assert len(extra["differences"]) == 1173
    for i, name, cap, k, value, target in extra["differences"]:
        assert k not in ("bin_joint", "eligible", "recovered", "recovered_path")
        assert value != target == r["parents"][i]["arms"][name]["caps"][cap][k]
    for p, local in zip(r["parents"], extra["parents"], strict=True):

        def late(name, p=p):
            return sum(p["arms"][name]["caps"][str(c)]["bin_joint"] for c in CAPS[1:])

        for name, (win, loss) in local["paired"].items():
            assert win - loss == late(name) - late(name + "-identity")
        for arm, (hit, good, censor, other) in local["recovery"].items():
            name = arm.split("-shock")[0]
            c = p["arms"][arm]["caps"]["64"]
            assert hit == late(name) and censor == p["arms"][name]["caps"]["64"]["censored_joint"]
            assert good <= hit and other <= censor and good + other == c["recovered"]
            assert c["recovered_path"] == 0
    for k in ("paired", "recovery"):
        for arm in extra["parents"][0][k]:
            print(k, arm, list(map(sum, zip(*(a[k][arm] for a in extra["parents"]), strict=True))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = receipt()
    check(report)
    assert cap_tables(report) == (HERE / "caps.md").read_text()
    paired_audit(report)
    if args.replay:
        local = replay(report)
        ds = local["differences"]
        print("Local scalar differences vs formal", len(ds))
        important = [
            x for x in ds if x[3] in ("bin_joint", "eligible", "recovered", "recovered_path")
        ]
        assert not important, important[:10]
        print(
            "Local paired masks match archived replay",
            local["parents"]
            == json.loads(gzip.decompress((HERE / "paired.json.gz").read_bytes()))["parents"],
        )
