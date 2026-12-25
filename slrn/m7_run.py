"""One sealed M7 alphabet/seed with independent CPU replay."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c3 import LENGTHS, LONG, MAIN_CYCLES, WARM, WARM_CYCLES
from slrn.c3_fit import learning_rate, optimizer, update
from slrn.iterations_run import ROOT, configure
from slrn.m7 import ALPHABETS, ARMS, Book, Tracker, exact
from slrn.m7_eval import paired, relations, rollout, score
from slrn.track_b_run import fingerprint, load, sha, state, sync, write

FILES = (
    "data/c3.py",
    "slrn/c3_fit.py",
    "slrn/c3.py",
    "slrn/iterations_run.py",
    "slrn/track_b_run.py",
    "slrn/m7.py",
    "slrn/m7_eval.py",
    "slrn/m7_run.py",
)


def protocol(alphabet, rep, device):
    if alphabet not in ALPHABETS or rep not in (0, 1, 2) or device not in ("cuda", "cpu"):
        raise ValueError("config")
    ns = LENGTHS + LONG if rep else (12, 16)
    return {
        "alphabet": alphabet,
        "rep": rep,
        "device": device,
        "seed": 871000 + rep * 100,
        "lengths": [n for n in ns if n >= 12 or alphabet == "full"],
        "steps": list(WARM * WARM_CYCLES + LENGTHS * MAIN_CYCLES if rep else (1, 4, 8, 12)),
        "batch": 240 if rep else 24,
        "strata": 16 if rep else 1,
        "draws": 10000 if rep else 100,
        "sources": {f: sha(ROOT / f) for f in FILES},
    }


def data(p):
    seed = p["seed"]
    b = Book(p["alphabet"], seed)
    rng = np.random.default_rng(seed + 1)
    train = [b.train(rng, n, p["batch"]) for n in p["steps"]]
    from slrn.m7 import P

    panels = {}
    for n in p["lengths"]:
        rng = np.random.default_rng(seed + 1000 + n)
        seen = {v.tobytes() for w, _ in train if w.shape[1] == n for v in w}
        for _ in range(100):
            x, y = b.panel(rng, n, p["strata"])
            keys = {v.tobytes() for v in x}
            if len(keys) == len(x) and keys.isdisjoint(seen):
                break
        else:
            raise ValueError("overlap")
        pos = np.tile(np.arange(5), (len(x), 1))
        for letter in x.T:
            pos = P[b.ops[letter, None], pos]
        np.testing.assert_array_equal(pos, P[b.decode[y]])
        panels[str(n)] = x, y
    sig = fingerprint(
        {
            str(i) + k: v
            for i, xy in enumerate(train + list(panels.values()))
            for k, v in zip("xy", xy, strict=True)
        }
    )
    return b, train, panels, sig


def fit(net, train, device):
    opt = optimizer(net)
    trace = []
    sync(device)
    t0 = perf_counter()
    for i, (x, y) in enumerate(train):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        trace.append(
            update(net, opt, torch.as_tensor(x, device=device), torch.as_tensor(y, device=device))
        )
    trace = torch.stack(trace).cpu().numpy()
    if not np.isfinite(trace).all():
        raise ValueError("training diverged")
    return trace, perf_counter() - t0


def evaluate(net, b, x, tables):
    batches = [
        rollout(net, b, w, tables) for w in torch.as_tensor(x, device=net.raw.device).split(240)
    ]
    return {k: np.concatenate([z[k] for z in batches]) for k in batches[0]}


def run(out, p):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("use external path")
    device = p["device"]
    configure(device)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", p)
    b, train, panels, sig = data(p)
    result = {
        "plan": sha(out / "plan.json"),
        "data": sig,
        "controls": exact(),
        "arms": {},
        "files": {},
    }
    ref = {}
    for arm in ARMS:
        net = Tracker(arm, b, p["seed"] + 2).to(device)
        trace, elapsed = fit(net, train, device)
        net.eval().requires_grad_(False)
        net.tables()
        sync(device)
        start = perf_counter()
        for _ in range(20):
            tables = net.tables()
        sync(device)
        build = (perf_counter() - start) / 20
        arrays = dict(
            state(net), trace=trace, **{f"table{i}": t.cpu().numpy() for i, t in enumerate(tables)}
        )
        row = {
            "training_s": elapsed,
            "table_build_s": build,
            "parameters": sum(t.numel() for t in net.parameters()),
            "relations": relations(b, tables),
            "table_bytes": sum(t.numel() * 4 for t in tables),
            "privileged": arm in ("O4", "O5", "SO4bit", "HH4"),
            "state_bytes": 48,
            "cached_flops": 2 * sum(t[0].numel() for t in tables),
            "scores": {},
        }
        for n, (x, y) in panels.items():
            arr = evaluate(net, b, x, tables)
            arrays.update({n + "_" + k: v for k, v in arr.items()})
            s, a = score(arr, y, b)
            if arm == "SO4":
                ref[n] = a
            s["vs_SO4"] = paired(a, ref[n], p["seed"] + int(n), p["draws"])
            row["scores"][n] = s
        path = out / (arm + ".npz")
        np.savez(path, **arrays)
        result["files"][path.name] = sha(path)
        result["arms"][arm] = row
        print(arm, [(n, s["accuracy"], s["strict"]) for n, s in row["scores"].items()], flush=True)
    write(out / "report.json", result)
    print(sha(out / "report.json"))


def verify(out, expected):
    configure("cpu")
    f = out / "report.json"
    if sha(f) != expected:
        raise ValueError("hash")
    r = json.loads(f.read_text())
    plan = out / "plan.json"
    p = json.loads(plan.read_text())
    if sha(plan) != r["plan"] or p != protocol(p["alphabet"], p["rep"], p["device"]):
        raise ValueError("plan")
    b, _, panels, sig = data(p)
    if sig != r["data"] or set(r["arms"]) != set(ARMS):
        raise ValueError("data")
    for k, row in exact().items():
        if r["controls"][k]["orbit_hits"] != 120 or r["controls"][k]["product_max"] > 1e-12:
            raise ValueError(k)
    ref = {}
    for arm in ARMS:
        row = r["arms"][arm]
        path = out / (arm + ".npz")
        if sha(path) != r["files"][path.name]:
            raise ValueError(path)
        z = load(path)
        if z["trace"].shape != (len(p["steps"]), 2) or not np.isfinite(z["trace"]).all():
            raise ValueError("trace")
        net = Tracker(arm, b, p["seed"] + 2).eval().requires_grad_(False)
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
        tables = []
        for i, t in enumerate(net.tables()):
            u = torch.from_numpy(z[f"table{i}"])
            torch.testing.assert_close(t, u, atol=2e-5, rtol=2e-5)
            if not torch.equal(u[0], t[0]):
                raise ValueError("no-op")
            tables.append(u)
        for actual, record in zip(relations(b, tables), row["relations"], strict=True):
            for k, v in actual.items():
                np.testing.assert_allclose(v, record[k], rtol=1e-6, atol=1e-10)
        if set(row["scores"]) != set(panels):
            raise ValueError("coverage")
        for n, (x, y) in panels.items():
            # Check every saved readout and a fixed subset of serial trajectories on CPU.
            arr = {k[len(n) + 1 :]: v for k, v in z.items() if k.startswith(n + "_")}
            np.testing.assert_allclose(
                net.head(torch.from_numpy(arr["h"])).numpy(), arr["logits"], atol=5e-6
            )
            ids = np.random.default_rng(int(n)).choice(len(x), 32, replace=False)
            replay = evaluate(net, b, x[ids], tables)
            for k, v in replay.items():
                np.testing.assert_allclose(
                    v, arr[k][ids], atol=1e-9 if k == "transpose64" else 3e-4, rtol=1e-4
                )
            s, a = score(arr, y, b)
            if arm == "SO4":
                ref[n] = a
            s["vs_SO4"] = paired(a, ref[n], p["seed"] + int(n), p["draws"])
            if s != row["scores"][n]:
                raise ValueError((arm, n))
    return p, r


def across(out, hashes):
    passed = {a: dict.fromkeys(ARMS, True) for a in ALPHABETS}
    for (a, i), h in zip([(a, i) for a in ALPHABETS for i in (1, 2)], hashes, strict=True):
        p, r = verify(out / f"{a}-{i}", h)
        if p != protocol(a, i, "cuda"):
            raise ValueError("screen only")
        for k, row in r["arms"].items():
            passed[a][k] &= all(s["pass"] for n, s in row["scores"].items() if int(n) <= 256)
    print(json.dumps(passed, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=(*ALPHABETS, "verify", "across"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--rep", type=int, choices=(1, 2), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hashes", nargs="+")
    a = parser.parse_args()
    if a.task == "verify":
        if len(a.hashes or []) != 1:
            parser.error("one hash required")
        print("verified", verify(a.out, a.hashes[0])[0]["alphabet"])
    elif a.task == "across":
        across(a.out, a.hashes or [])
    else:
        run(a.out, protocol(a.task, a.rep, a.device))


if __name__ == "__main__":
    main()
