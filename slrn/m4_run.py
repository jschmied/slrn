"""One exploratory M4 cell per frozen group fit and a four-cell recount."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from data.m4 import CELLS, CENTERS, book, product, sample
from slrn.iterations_run import configure
from slrn.lanes import restore
from slrn.lanes_run import protocol
from slrn.m4 import ARMS, REGIMES, Controller, answer_loss, inputs, profile, supervised
from slrn.m4_eval import evaluate, paired, summarize
from slrn.track_b_run import load, sha, write

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "D4-1": "68fe88f5b6962e83d64b94d071a96702e53a9e1d75356dc16eadce8ed79bf13c",
    "D4-2": "34a2ae04a6ce0d7d2b50e73dda21632b31aa63c31b4115de4c7e8b518a3fc2e0",
    "S3-1": "04c6555141149fdda3c6077ccdbfec5f95eb02dedf1dadf921657d017dfb3d87",
    "S3-2": "1f210651baab81c1b84f4748ceee42fa2e9a6aff50e5937a401cec684cd47b35",
}


def sources():
    return {
        f: sha(ROOT / f)
        for f in (
            "data/m4.py",
            "data/dihedral.py",
            "slrn/m4.py",
            "slrn/m4_eval.py",
            "slrn/m4_run.py",
            "slrn/lanes.py",
            "slrn/lanes_run.py",
            "slrn/c3.py",
            "slrn/iterations_run.py",
            "slrn/track_b_run.py",
        )
    }


def settings(mode, law, rep):
    base = protocol(mode, law, rep)
    smoke = mode == "smoke"
    return {
        "mode": mode,
        "law": law,
        "rep": rep,
        "seed": base["seed"],
        "device": base["device"],
        "updates": 3 if smoke else 1000,
        "train_pairs": 8 if smoke else 64,
        "test_pairs": 12 if smoke else 1024,
        "lr": 0.01,
        "exploratory": True,
        "source": sources(),
    }


def fingerprint(h, panel):
    for x in vars(panel).values():
        h.update(x.tobytes())


def fit(plan, base, task, lane, table, out):
    device = plan["device"]
    seed = plan["seed"] + 10000 * len(CENTERS[task])
    nets = {
        regime + "_" + arm: Controller(task, arm, seed).to(device)
        for regime in REGIMES
        for arm in ARMS
    }
    opts = {
        k: torch.optim.Adam(net.parameters(), lr=plan["lr"], foreach=False)
        for k, net in nets.items()
    }
    h = hashlib.sha256()
    costs = {}

    def step(name):
        net = nets[name]
        opts[name].zero_grad(set_to_none=True)
        scores = net(x)
        if name.startswith("answer_"):
            loss = answer_loss(lane, table, x, scores, torch.as_tensor(panel.answer, device=device))
        else:
            loss = supervised(scores, torch.as_tensor(panel.clean, device=device))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opts[name].step()
        return torch.stack((loss.detach(), norm))

    progress = []
    for i in range(plan["updates"]):
        panel = sample(base, task, "train", plan["train_pairs"], [seed, 1, i])
        fingerprint(h, panel)
        x = inputs(panel, device)
        stats = []
        for name, net in nets.items():
            if i == 0:
                costs[name] = profile(net, lane, table, x)
                with FlopCounterMode(display=False) as counter:
                    result = step(name)
                costs[name]["train_batch_flops"] = counter.get_total_flops()
            else:
                result = step(name)
            stats.append(result)
        progress.append(torch.stack(stats))
    history = torch.stack(progress).cpu().numpy()
    if not np.isfinite(history).all():
        raise ValueError("nonfinite training")
    weights = {
        name + "_" + k: v.cpu().numpy()
        for name, net in nets.items()
        for k, v in net.state_dict().items()
    }
    np.savez(out / (task + "-fit.npz"), history=history, names=np.array(list(nets)), **weights)
    return nets, {
        "seed": seed,
        "costs": costs,
        "stream": h.hexdigest(),
        "last_loss": {k: float(v) for k, v in zip(nets, history[-1, :, 0], strict=True)},
    }


def panel_for(base, plan, task, cell):
    seed = plan["seed"] + 10000 * len(CENTERS[task])
    # Reuse base draws for jitter and gap experiments.
    return sample(base, task, cell, plan["test_pairs"], [seed, 2])


def run(out, mode, law, rep, weights):
    plan = settings(mode, law, rep)
    base = protocol(mode, law, rep)
    device = plan["device"]
    digest = sha(weights)
    if mode == "screen" and digest != FROZEN[f"{law}-{rep}"]:
        raise ValueError("wrong frozen weights")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source")
    configure(device)

    def timed(fn):
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        result = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        return result, perf_counter() - start

    lane = restore("SO4x3", base, load(weights), device)
    if sha(weights) != digest:
        raise ValueError("weights changed")
    table = lane.transitions()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plan)
    report = {
        "weights": digest,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "tasks": {},
    }
    for task in CENTERS:
        (nets, result), seconds = timed(lambda task=task: fit(plan, base, task, lane, table, out))
        result.update(fit_s=seconds, cells={})
        for cell in CELLS:
            if cell == "train":
                continue
            panel = panel_for(base, plan, task, cell)
            h = hashlib.sha256()
            fingerprint(h, panel)
            metrics, raw = evaluate(task, lane, table, panel, nets, timed, result["seed"])
            metrics["stream"] = h.hexdigest()
            tokens, labels = book(base)
            canonical = np.argsort(tokens)[panel.token]
            for oracle in ("clean", "observed"):
                truth = labels[product(law, task, getattr(panel, oracle), canonical)]
                metrics[oracle + "_label_accuracy"] = float((truth == panel.answer).mean())
                metrics[oracle + "_lane_agreement"] = float((truth == raw[oracle + "_pred"]).mean())
            if metrics["clean_label_accuracy"] != 1.0:
                raise ValueError("label oracle")
            result["cells"][cell] = metrics
            np.savez_compressed(out / f"{task}-{cell}.npz", **raw)
        report["tasks"][task] = result
        print(task, seconds, result["cells"]["interpolation"]["paired"], flush=True)
    if sources() != plan["source"]:
        raise ValueError("source changed")
    report["files"] = {f.name: sha(f) for f in out.iterdir()}
    write(out / "report.json", report)
    print("report", sha(out / "report.json"))


def verify(out, expected):
    if sha(out / "report.json") != expected:
        raise ValueError("report hash")
    report = json.loads((out / "report.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    mode, law, rep = (plan[k] for k in ("mode", "law", "rep"))
    if plan != settings(mode, law, rep):
        raise ValueError("plan")
    if mode == "screen" and report["weights"] != FROZEN[f"{law}-{rep}"]:
        raise ValueError("table")
    base = protocol(mode, law, rep)
    files = {"plan.json"} | {
        f"{task}-{c}.npz" for task in CENTERS for c in ("fit", *list(CELLS)[1:])
    }
    if report["files"] != {f: sha(out / f) for f in files}:
        raise ValueError("files")
    for task in CENTERS:
        result = report["tasks"][task]
        for cell in list(CELLS)[1:]:
            p = panel_for(base, plan, task, cell)
            h = hashlib.sha256()
            fingerprint(h, p)
            rec = result["cells"][cell]
            if h.hexdigest() != rec["stream"]:
                raise ValueError("panel")
            raw = load(out / f"{task}-{cell}.npz")
            pairs = {}
            tokens, labels = book(base)
            canonical = np.argsort(tokens)[p.token]
            for oracle in ("clean", "observed"):
                truth = labels[product(law, task, getattr(p, oracle), canonical)]
                if rec[oracle + "_label_accuracy"] != float((truth == p.answer).mean()) or rec[
                    oracle + "_lane_agreement"
                ] != float((truth == raw[oracle + "_pred"]).mean()):
                    raise ValueError("oracle agreement")
            for name in (
                "clean",
                "observed",
                *(r + "_" + a for r in REGIMES for a in (*ARMS, "oracle")),
            ):
                choices, pred = raw[name + "_action"], raw[name + "_pred"]
                if (
                    choices.shape != p.clean.shape
                    or pred.shape != p.answer.shape
                    or choices.max() > len(CENTERS[task])
                    or pred.max() >= base["classes"]
                ):
                    raise ValueError("invalid predictions")
                if name.endswith("_oracle") and not np.array_equal(pred, raw["clean_pred"]):
                    raise ValueError("matched oracle")
                if name in ("observed", "clean") or name.endswith("_oracle"):
                    truth = p.observed if name == "observed" else p.clean
                    if not np.array_equal(choices, truth):
                        raise ValueError("oracle")
                metrics, pairs[name] = summarize(p, choices, pred, len(CENTERS[task]))
                if any(rec["rows"][name][k] != v for k, v in metrics.items()):
                    raise ValueError("metric")
            for r in REGIMES:
                for a in ARMS:
                    if a == "event":
                        continue
                    ci = paired(
                        pairs[r + "_event"],
                        pairs[r + "_" + a],
                        plan["seed"] + 10000 * len(CENTERS[task]),
                    )
                    if ci != rec["paired"][r][a]:
                        raise ValueError("interval")
    return plan, report


def across(root, hashes):
    passed = True
    if len(hashes) != 4:
        raise ValueError("four hashes in D4-1 D4-2 S3-1 S3-2 order")
    for key, digest in zip(FROZEN, hashes, strict=True):
        plan, report = verify(root / key, digest)
        if plan["mode"] != "screen" or f"{plan['law']}-{plan['rep']}" != key:
            raise ValueError("cell")
        for r in REGIMES:
            ci = report["tasks"]["B"]["cells"]["interpolation"]["paired"][r]["fourier"]
            print(key, r, ci)
            passed &= ci["low"] > 0
    print("exploratory functional advantage" if passed else "no promotion")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("screen", "smoke", "verify", "across"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--law", choices=("D4", "S3"))
    parser.add_argument("--rep", type=int, choices=(1, 2))
    parser.add_argument("--hashes", nargs="+")
    a = parser.parse_args()
    if a.mode == "across":
        across(a.out, a.hashes or [])
    elif a.mode == "verify":
        if not a.hashes or len(a.hashes) != 1:
            parser.error("need one report hash")
        print(verify(a.out, a.hashes[0])[0]["mode"], "verified")
    else:
        if not a.weights or not a.law:
            parser.error("need weights and law")
        run(a.out, a.mode, a.law, a.rep, a.weights)


if __name__ == "__main__":
    main()
