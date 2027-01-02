"""Reconstruct B development with the independent I-058 numerical primitives."""

import gzip
import json
import runpy
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = runpy.run_path(str(HERE.parent / "i058-2027-01-02" / "verify.py"))
check = REF["check"]
BASE = ("structured", "separate", "blocked", "kernel", "retrieval")
JOINT = ("joint", "joint0")
CONTROLS = BASE + ("structured0", "separate0", "blocked0", "selector")
ALL = JOINT + CONTROLS


def score(model, rows, sensor, record):
    enc, step, dec = model
    inv = REF["chart"](sensor)[0]
    x = rows["train"][2][:, :-1].reshape(-1, 2)
    norm = lambda x: np.sqrt((x * x).sum(1))
    scale = np.sqrt(np.mean(norm(x - x.mean(0)) ** 2))
    order = np.ones(128, bool)
    solved = True
    for k, (s, a, v) in rows.items():
        if k in ("train", "val"):
            continue
        start = s[:, 0]
        first = dec(enc(v[:, 0]))
        end = list(REF["trajectory"](model, a, v))[-1]
        recovered = inv(end)
        e = norm(end - v[:, -1]) / scale
        hits = lambda e, t: int(np.sum(e <= t))
        counts = {
            "initial": hits(norm(first - v[:, 0]) / scale, 0.005),
            "roundtrip": hits(norm(inv(first) - start), 0.005),
            "endpoint": hits(e, REF["DEPTH"].get(a.shape[1], 0.01)),
            "radius": hits(abs(norm(start) - norm(recovered)), 0.01),
        }
        if k in ("ab", "ba"):
            dots = lambda p: (p * np.roll(p, 1, axis=0)).sum(1)
            counts["dot"] = hits(abs(dots(recovered) - dots(start)), 0.01)
            alt = rows[k[::-1]][2][:, -1]
            order &= (e <= 0.01) & (
                (norm(v[:, -1] - alt) <= 0.02 * scale) | (e * scale < norm(end - alt))
            )
        solved &= min(counts.values()) >= 122
        counts["last_restart"] = hits(
            norm(dec(step(enc(v[:, -2]), a[:, -1])) - v[:, -1]) / scale, 0.005
        )
        check(counts == record["hits"][k], k, counts, record["hits"][k])
    solved &= bool(order.sum() >= 122)
    check(order.sum() == record["order"] and solved == record["solved"], "gate")
    return solved


def audit(w):
    rows = REF["panels"](w, None)
    _, u, v = rows["train"]
    _, a, b = rows["val"]
    oracle, _, op = REF["flow"](w["sensor"], u, v, "oracle")
    np.testing.assert_allclose(op, w["oracle"]["operator"], atol=1e-11, rtol=0)
    check(score(oracle, rows, w["sensor"], w["oracle"]), "oracle")
    fits = w["fits"]
    models = {}
    loss = {}
    picks = {}
    cost = {}
    for k in (*BASE, "joint"):
        check(len(fits[k]) == 4, k)
        for i, f in enumerate(fits[k]):
            key = f"{k}.{i}"
            if k in ("kernel", "retrieval"):
                tune = ([1e-11, 1e-8, 1e-5, 1e-3] if k == "kernel" else [1, 3, 7, 15])[i]
                check(tune == f["tune"], k)
                m = REF["direct"](u, v, k, tune)
            else:
                p = f["parameters"]
                m, c, op = REF["flow"](p, u, v, k)
                np.testing.assert_allclose(c, f["final_ss"], atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose(op, f["operator"], atol=1e-11, rtol=0)
                check(f["nfev"] <= 100 and np.all(abs(np.array(p)) <= [1.2, 0.8, 0.8]), k)
                if k == "blocked":
                    check(
                        all(
                            f[x] == fits["separate"][i][x]
                            for x in (
                                "parameters",
                                "validation",
                                "operator",
                                "status",
                                "nfev",
                                "final_ss",
                            )
                        ),
                        "drift",
                    )
                    np.testing.assert_allclose(
                        REF["flow"](p, u, v, "joint")[1], f["forward_ss"], rtol=1e-9, atol=1e-10
                    )
            val = [
                np.mean((o - b[:, j + 1]) ** 2) for j, o in enumerate(REF["trajectory"](m, a, b))
            ]
            np.testing.assert_allclose(
                val,
                f["validation"],
                atol=2e-8 if k == "kernel" else 1e-11,
                rtol=1e-3 if k == "kernel" else 1e-8,
            )
            # Preserve original floating point order for ties at roundoff.
            loss[key] = sum(f["validation"])
            models[key] = m
        picks[k] = min([f"{k}.{i}" for i in range(4)], key=loss.get)
        if k not in ("kernel", "retrieval"):
            picks[k + "0"] = k + ".0"
    picks["selector"] = min([picks[k] for k in BASE], key=loss.get)
    check(picks == w["picks"] and set(picks.values()) == set(w["scores"]), "selection")
    solved = {k: score(models[k], rows, w["sensor"], r) for k, r in w["scores"].items()}
    for k, key in picks.items():
        search = BASE if k == "selector" else (key.split(".")[0],)
        cost[k] = (
            sum(
                f["fit_ns"] + f["val_ns"]
                for name in search
                for f in fits[name][: 1 if k.endswith("0") else 4]
            )
            + w["scores"][key]["infer_ns"]
        )
    check(cost == w["cost_ns"], "cost")
    return {k: int(solved[key]) for k, key in picks.items()}


def main():
    raw = gzip.decompress((HERE / "dev.json.gz").read_bytes())
    check(
        sha256(raw).hexdigest()
        == "f1fe9f5baa33af8d22c280276c10551932e929e21377b243448a32f53feb8e6a",
        "hash",
    )
    d = json.loads(raw)
    check(
        d["complete"]
        and d["mode"] == "development"
        and [b["seed"] for b in d["blocks"]] == d["seeds"] == [891876, 891878, 891879, 891880],
        "blocks",
    )
    total = Counter()
    counts = {k: [] for k in ALL}
    seen = set()
    for block in d["blocks"]:
        cases = block["worlds"]
        check([w["index"] for w in cases] == list(range(32)), "size")
        check(
            sorted(Counter(tuple(np.sign(w["sensor"][1:])) for w in cases).values()) == [8] * 4,
            "signs",
        )
        answers = []
        for w in cases:
            check(w["subseed"] not in seen, "reuse")
            seen.add(w["subseed"])
            answers.append(audit(w))
            total.update(w["cost_ns"])
        for k in ALL:
            counts[k].append(sum(a[k] for a in answers))
        print(
            block["seed"],
            "rescued",
            [i for i, a in enumerate(answers) if a["structured"] > a["structured0"]],
        )
    rank = lambda k: (-sum(counts[k]), total[k])
    joint, best = min(JOINT, key=rank), min(CONTROLS, key=rank)
    diff = sum(counts[joint]) - sum(counts[best])
    check(
        d["decision"]
        == {
            "joint": joint,
            "comparator": best,
            "counts": counts,
            "total_ns": dict(total),
            "extra": diff,
            "gain_pp": 100 * diff / 128,
            "disposition": "STOP" if diff < 7 else "REVIEW",
        },
        "decision",
    )
    print(counts, joint, best, diff, d["decision"]["disposition"])


if __name__ == "__main__":
    main()
