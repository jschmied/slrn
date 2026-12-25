"""Print per-cell results and optionally replay sealed endpoints and the trace fits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data.priority_a import LAWS
from slrn.priority_a import advance, readout
from slrn.priority_a_run import plan, score, streams, verify
from slrn.priority_a_trace import run as trace_run
from slrn.track_b_run import load, sha


def replay_extra(root, p, extra):
    w, _, cal, tests, sig = streams(p)
    for method in ["robust"] if p["law"] == "S5" else ["robust", "full"]:
        k = f"{p['law']}-{p['rep']}-{method}"
        r = extra[k]
        f = root / "extra" / (k + ".npz")
        if sha(f) != r["fit"] or sig != r["data"]:
            raise ValueError(k)
        z = load(f)
        t, h = z["table"], z["start"]
        head = readout(advance(t, h, cal[0]), cal[1], len(w.labels))
        np.testing.assert_allclose(head, z["head"], atol=1e-10)
        for key, m in score(t, h, z["head"], tests).items():
            saved = r["panels"][key].copy()
            np.testing.assert_allclose(saved.pop("drift"), m.pop("drift"), atol=1e-9)
            if saved != m:
                raise ValueError((k, key))


def summary(root, replay):
    extra = json.loads((root / "extra/extra.json").read_text())
    trace = json.loads((root / "trace/trace.json").read_text())
    hashes = dict(
        line.split()
        for line in (root / "results.log").read_text().splitlines()
        if not line.startswith("seconds")
    )
    print(
        "law rep method strict_pct final_length_pct hits_pct params state_B model_B fit_ms train_ms eval_ms"
    )

    def show(law, rep, k, r):
        rows = r["panels"]
        total = sum(v["n"] for v in rows.values())
        last = [v for n, v in rows.items() if n.split("-")[0] == ("2048" if law != "M7" else "512")]
        costs = r.get("base_costs", {})
        print(
            law,
            rep,
            k,
            round(200 * sum(v["strict"] for v in rows.values()) / total, 4),
            round(200 * sum(v["strict"] for v in last) / sum(v["n"] for v in last), 4),
            round(100 * sum(v["hits"] for v in rows.values()) / total, 4),
            r.get("params", costs.get("parameters")),
            r.get("state_bytes", costs.get("state_bytes")),
            r.get(
                "model_bytes",
                costs.get("cached_operator_bytes", 0) + costs.get("shared_head_bytes", 0) + 48,
            ),
            *[round(r.get(v, 0) * 1000, 4) for v in ("discovery_s", "training_s", "eval_s")],
        )

    for law in LAWS:
        for i in (1, 2, 3):
            key = f"{law}-{i}"
            path = root / "results" / key
            if replay:
                p, r = verify(path, hashes[key])
                if p != plan(law, i, False):
                    raise ValueError(key)
                replay_extra(root, p, extra)
            else:
                r = json.loads((path / "report.json").read_text())
            for k, v in r["rows"].items():
                show(law, i, k, v)
            for k, v in extra.items():
                if k.startswith(key + "-"):
                    show(law, i, k.split("-")[-1], v)
    if replay:
        with TemporaryDirectory() as d:
            out = Path(d) / "trace"
            trace_run(root / "m7b", out)
            check = json.loads((out / "trace.json").read_text())
            if set(check) != set(trace):
                raise ValueError("trace coverage")
            for k, v in check.items():
                if any(v[f] != trace[k][f] for f in ("panels", "checkpoint", "data")):
                    raise ValueError(k)
    for k, v in trace.items():
        show("M7", int(k[0]), k, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    summary(args.root, args.replay)
