"""Recount raw controller decisions and pairwise rescues, without rerunning training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1_run import digest
from .routing import Trace
from .routing_eval import SUBSETS, metrics, panels
from .routing_fit import labels
from .routing_run import plan_for, selection, verify


def pairs(ok):
    first, second = np.split(ok, 2)
    return first & second


def recount(out, plan, report):
    summary = {}
    for name, b, paired in panels(plan["seed"], plan["law"], plan["stage"], plan["smoke"]):
        y = labels(b, plan["law"], "cpu")
        panel = report["results"][name]
        summary[name] = {}
        with np.load(out / f"{name}.npz", allow_pickle=False) as a:
            for k, value in vars(b).items():
                np.testing.assert_array_equal(a[k], value)
            for mem in ("slot",) if name.startswith("val-") else ("slot", "m8b"):
                data = panel["stores"][mem]
                tr = Trace(*(torch.from_numpy(a[f"{mem}_{key}"]) for key in Trace._fields))
                result, decisions = metrics(tr, b, y, paired)
                if any(data["base"][k] != v for k, v in result.items()):
                    raise ValueError(f"{name}/{mem} score mismatch")
                np.testing.assert_array_equal(decisions, a[f"{mem}_base_decisions"])
                if not paired:
                    continue
                base = pairs(decisions[:, 0] == b.answer)
                tags = ["base"]
                if not name.startswith("val-"):
                    tags += ["analytic"]
                    if not plan["single"]:
                        tags += ["+".join(s) for s in SUBSETS if s]
                rows = {}
                for tag in tags:
                    pred, step, miss, route, stop, joint = a[f"{mem}_{tag}_decisions"].T
                    ok = pred == b.answer
                    np.testing.assert_array_equal(stop, (step == b.lengths) & (miss == 0))
                    np.testing.assert_array_equal(joint, ok & (stop == 1) & (route == 1))
                    hit = pairs(ok)
                    for key, v in (
                        ("both", hit),
                        ("pair_route", pairs(route)),
                        ("pair_joint", pairs(joint)),
                    ):
                        if int(v.sum()) != data[tag][key]:
                            raise ValueError(f"{name}/{mem}/{tag}/{key} mismatch")
                    rows[tag] = [int(hit.sum()), int((hit & ~base).sum()), int((base & ~hit).sum())]
                summary[name][mem] = rows
    return summary


def audit(root, device, smoke):
    gate = selection(root, device, smoke)
    matched = {}
    results = {}
    for file in sorted(root.glob("*/plan.json")):
        out = file.parent
        p = json.loads(file.read_text())
        if out.name != p["name"] or any(x in out.name for x in ("/", "..")):
            raise ValueError("unexpected path")
        spec = {
            k: p[k]
            for k in (
                "name",
                "stage",
                "seed",
                "family",
                "law",
                "regime",
                "single",
                "schedule",
                "pretrain",
                "supervision",
            )
        }
        report = verify(out, plan_for(spec, device, smoke))
        stage = p["stage"]
        if stage == "confirm" and [p["family"], p["regime"]] not in gate["promoted"]:
            raise ValueError("unpromoted confirmation")
        if stage == "long" and [p["family"], p["regime"]] not in gate["long"]:
            raise ValueError("incorrect long control")
        pair = (stage, p["seed"])
        if stage in ("order", "transfer", "long"):
            x = report["word_control"] if stage == "transfer" else report["stream"]
            if matched.setdefault(pair, x["multiset"]) != x["multiset"]:
                raise ValueError("different training samples")
        results[out.name] = {
            "report": digest(out / "report.json"),
            "pairs": recount(out, p, report),
        }
    return {"gate": gate, "cells": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.root, args.device, args.smoke), sort_keys=True, allow_nan=False))
