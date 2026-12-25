"""CPU replay of the four sealed E1a-3 SO4x3 fits from the floor sweep."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.dihedral import ORDERS
from data.e1_floor import twins

from .e1 import build
from .e1_factorial import EVENTS, VIEWS, replay
from .e1_floor_run import pins
from .e1_run import digest, dump

REPORTS = {
    ("D4", 841301): "a6a243cbbc9a54f9daf3160f84059e4989afcc25772d52c0e96a6efbc9f9d939",
    ("D4", 841302): "961f3299e4d423065befb94cafcfb35bfaa95da18eac0ea0a9ce6860f3ba7d64",
    ("S3", 841301): "41937bb8de8cc83a8109c108df36e213c0bb7b986e187bffebfaf27693fb7fe6",
    ("S3", 841302): "818e5f64a2de5baafbf3c649c3254e7fd602caee5a60c73b0343170cf1131668",
}
REFERENCES = {"auto": 0, "true_time": 1, "true_key": 5, "indexed": 21}


def source():
    return {
        **pins(),
        **{
            f"slrn/{name}.py": digest(Path(__file__).with_name(name + ".py"))
            for name in ("e1_factorial", "e1_factorial_run", "m8b")
        },
    }


def load_fit(root, law, seed):
    fit = root / f"floor-{law}-SO4x3-{seed}"
    if digest(fit / "report.json") != REPORTS[law, seed]:
        raise ValueError(f"unrecognized report {fit.name}")
    report = json.loads((fit / "report.json").read_text())
    for name in ("plan.json", "final.pt"):
        if digest(fit / name) != report["files"][name]:
            raise ValueError(f"wrong {name}")
    plan = json.loads((fit / "plan.json").read_text())
    if (plan["mode"], plan["law"], plan["seed"], plan["updates"]) != ("floor", law, seed, 12000):
        raise ValueError("unexpected training plan")
    current = source()
    for name, expected in plan["source"].items():
        if name != "slrn/e1_floor_run.py" and current[name] != expected:
            raise ValueError(f"training source drift in {name}")
    model = build("SO4x3", 2 * ORDERS[law])
    model.load_state_dict(torch.load(fit / "final.pt", map_location="cpu", weights_only=True))
    return model.eval(), report


def paired(ok):
    a, b = np.split(ok, 2, axis=-1)
    return a & b


def summarize(a):
    ok = a["ok"]
    both = paired(ok)
    rows = []
    for j, view in enumerate(VIEWS):
        counts = {k: int(a[k][j].sum()) for k in ("ok", "route_ok", "branch_ok", "stop_ok")}
        counts.update(
            both=int(both[j].sum()),
            early=int((a["step"][j] < a["lengths"]).sum()),
            late=int((a["step"][j] > a["lengths"]).sum()),
        )
        for key in ("kind", "probe_kind"):
            counts[key] = np.bincount(a[key][j, ~ok[j]], minlength=len(EVENTS) + 1).tolist()
        rows.append(counts)
    # Every edge on the factorial, including m8b vs slot. Orient by VIEWS index.
    edges = []
    for x, v in enumerate(VIEWS):
        for y, w in enumerate(VIEWS[x + 1 :], x + 1):
            if sum(p != q for p, q in zip(v, w, strict=True)) == 1:
                edges.append(
                    [x, y, int((~both[x] & both[y]).sum()), int((both[x] & ~both[y]).sum())]
                )
    return {"n": ok.shape[1], "counts": rows, "pair_edges": edges}


def compare(a, ref):
    errors = {}
    for name, j in REFERENCES.items():
        for suffix, values in (("", a["ok"][j]), ("_both", paired(a["ok"][j]))):
            key = name + suffix
            errors[key] = int(values.sum()) - round(ref["scores"][key] * len(values))
    for key, values in (
        ("first_step_stop", a["step"][0] == 1),
        ("exact_stop", a["stop_ok"][0]),
        ("route_all", a["route_ok"][0]),
    ):
        errors[key] = int(values.sum()) - round(ref[key] * len(values))
    return {k: v for k, v in errors.items() if v}


def run(root, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "source": source(),
        "views": VIEWS,
        "events": ["none", *EVENTS],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "fits": {},
    }
    panels = {}
    for (law, seed), seal in REPORTS.items():
        model, report = load_fit(root, law, seed)
        plan["fits"][f"{law}-{seed}"] = {
            "report.json": seal,
            **{name: report["files"][name] for name in ("plan.json", "final.pt")},
        }
        for k, d, novel in product((8, 12, 16), (2, 3), (False, True)):
            kind = "fork2" if d == 2 else "middle3"
            [(idx, ref)] = [
                (i, p)
                for i, p in report["panels"].items()
                if (p["k"], p["kind"], p["novel"]) == (k, kind, novel)
            ]
            batch = twins([seed, 33, k, d], law, k, d, novel)
            a = replay(model, batch, law)
            name = f"{law}-{seed}-{idx}.npz"
            np.savez_compressed(out / name, **a)
            panels[name] = {
                "law": law,
                "seed": seed,
                "k": k,
                "kind": kind,
                "novel": novel,
                "reference_deltas": compare(a, ref),
                **summarize(a),
            }
        print(law, seed, len(panels), round(perf_counter() - started, 2), flush=True)
    if plan["source"] != source():
        raise ValueError("source changed")
    dump(out / "plan.json", plan)
    result = {
        "files": {f.name: digest(f) for f in out.iterdir()},
        "panels": panels,
        "seconds": perf_counter() - started,
    }
    dump(out / "report.json", result)
    print("report", digest(out / "report.json"))
    print(
        "reference deltas",
        {k: p["reference_deltas"] for k, p in panels.items() if p["reference_deltas"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)
