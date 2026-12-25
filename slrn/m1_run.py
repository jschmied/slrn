"""One exploratory paired-stream writer arm per invocation."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data.dihedral import ORDERS

from .e1_eval import tensors
from .e1_floor_run import run
from .e1_run import SEEDS, digest
from .iterations_run import ROOT, configure
from .m1 import RATES, RULES, E1Bank, RecordBank, gate_rows
from .m1_records import records
from .selective import Selective
from .selective_fit import inputs


@dataclass
class Variant:
    rule: str
    rate: str | None

    def __post_init__(self):
        if (self.rule == "add") != (self.rate is None):
            raise ValueError("specify --rate for Delta or two only")

    def config(self):
        names = ("m1", "m1_records", "m1_run")
        return {
            "rule": self.rule,
            "rate": self.rate,
            "source": {n: digest(Path(__file__).with_name(n + ".py")) for n in names},
        }

    def record(self, seed):
        return (
            Selective("SO4x3", seed)
            if self.rule == "add"
            else RecordBank(seed, self.rule, self.rate)
        )

    def build(self, classes):
        return E1Bank(classes, self.rule, self.rate)

    @torch.no_grad()
    def observe(self, model, batch, device):
        x, _ = tensors(batch, device)
        k, v = x.split([48, 105], -1)
        return gate_rows(model, k, torch.cat((v, model.encode(v)), -1), v[:, :, 96:104].argmax(-1))

    @torch.no_grad()
    def observe_records(self, model, p, device):
        if self.rule == "add":
            return {}
        k, v, *_ = inputs(p, device)
        return gate_rows(model, model.addresses()[k], model.value.tanh()[v] / 4, v)


def summarize(out):
    """Count and mean by zero-based position, panel and type of previous match."""
    for path in sorted(out.glob("*.npz")):
        if not (path.name.startswith("panel-") or path.name.endswith("-obs.npz")):
            continue
        with np.load(path) as a:
            for field in a.files:
                if not field.endswith("gates"):
                    continue
                prefix = field[:-5]
                gates = a[field]
                for kind in ("repeat_code", "repeat_payload"):
                    mask = a[prefix + kind]
                    for i, col in enumerate(gates.T):
                        for repeat in (False, True):
                            selected = col[mask[:, i] == repeat]
                            yield {
                                "file": path.name,
                                "panel": prefix.rstrip("."),
                                "kind": kind,
                                "position": i,
                                "repeat": repeat,
                                "n": len(selected),
                                "mean": float(selected.mean()) if len(selected) else None,
                            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "e1", "summary"))
    p.add_argument("out", type=Path)
    p.add_argument("--rule", choices=("add", *RULES), default="add")
    p.add_argument("--rate", choices=RATES)
    p.add_argument("--rep", type=int, choices=(1, 2))
    p.add_argument("--law", choices=ORDERS, default="D4")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    if a.task == "summary":
        for row in summarize(a.out):
            print(json.dumps(row, allow_nan=False))
        return
    if a.out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    configure(a.device)
    v = Variant(a.rule, a.rate)
    if a.task == "record":
        print(records(a.out, a.rep, a.device, v))
    else:
        print(
            run(
                a.out,
                "floor",
                "SO4x3",
                a.law,
                SEEDS[a.rep - 1] if a.rep else 841103,
                a.device,
                smoke=a.rep is None,
                ablation=v if a.rule != "add" else None,
            )
        )


if __name__ == "__main__":
    main()
