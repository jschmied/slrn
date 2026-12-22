"""One shared feature cache and original receipts for each head."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..bench import require
from ..direct_panel.capture import collect, metadata
from ..lm_ranks.capture import store
from ..lm_read.model import encode
from ..site_scale.capture import at_head, read, replay, training
from ..stage1 import Progress
from . import protocol as plan
from .signals import alignment


@dataclass
class Panel:
    model: torch.nn.Module
    sets: dict
    values: torch.Tensor
    out: Path
    log: Progress
    site: Path
    banks: dict
    questions: dict
    shared: dict
    train_meta: dict
    verified: dict
    files: list
    dev_passes: int = 0
    train_passes: int = 0

    def score(self, name, key, b=None, x=None):
        data, _ = self.log.measure(
            "score",
            collect,
            self.model,
            self.questions["dev"],
            "H",
            b,
            x,
            self.values,
            self.sets["dev"],
            key,
            fit=name,
            condition=key,
        )
        self.dev_passes += 1
        return data

    def train_score(self, name, b, x):
        data, _ = self.log.measure(
            "train_score",
            training,
            self.model,
            self.questions["train"],
            "H",
            b,
            x,
            self.values,
            self.train_meta,
            cell=name,
        )
        self.train_passes += 1
        return data

    def archive(self, name, arrays):
        self.files.append(name + ".npz")
        return store(self.out / self.files[-1], arrays)

    def verify_dd(self, arm, b, signals):
        name = arm + "-H2"
        dev = read(self.site / (name + ".npz"))
        train = read(self.site / (name + "-train.npz"))
        check = {"index": self.shared["index"]}
        for k in (str(plan.STEPS[-1]), *plan.CONTROLS):
            x = signals["dev"]["D"][k if k in plan.CONTROLS else "original"]
            check.update(self.score(arm + "-DD", k, b, x))
        self.verified[arm + "-DD"] = replay(check, dev)
        actual = self.train_score(arm + "-DD", b, signals["train"]["D"]["original"])
        self.verified[arm + "-DD-train"] = replay(actual, train)
        return dev, train

    def reset(self, name, b, signals):
        zero = self.score(name, "zero", b, signals["dev"]["R"]["zero"])
        self.verified[name + "-zero"] = replay(
            {"off/" + k.split("/")[1]: v for k, v in zero.items()}, self.shared
        )

    def scoring(self, name, reads, data):
        def evaluate(key, bridge):
            side = key if key in plan.CONTROLS else "original"
            data.update(self.score(name, key, bridge, reads[side]))

        return evaluate

    def endpoint(self, name, b, signals, data):
        side = name[-1]
        evaluate = self.scoring(name, signals["dev"][side], data)
        for key in (str(plan.STEPS[-1]), *plan.CONTROLS):
            evaluate(key, b)
        compact = self.train_score(name, b, signals["train"][side]["original"])
        return self.archive(name, data), self.archive(name + "-train", compact)


def prepare(model, sets, writers, values, address, out, log, panel, site):
    banks, questions, geometry = {}, {}, {}
    for k in ("calibration", "train", "dev"):
        banks[k], _ = log.measure(
            "cache", encode, model, address, sets[k], writers[k], k == "dev", log, split=k
        )
        questions[k], _ = log.measure("prefix", at_head, model, banks[k].questions, split=k)
        if k != "train":
            geometry[k] = alignment(banks[k], sets[k])
    shared = read(panel / "dev.npz")
    train_meta = read(site / "train.npz")
    ctx = Panel(model, sets, values, out, log, site, banks, questions, shared, train_meta, {}, [])
    dev = metadata(sets["dev"], values) | ctx.score("shared", "off")
    train = metadata(sets["train"], values)
    require(dev.keys() == shared.keys() and train.keys() == train_meta.keys(), "metadata fields")
    ctx.verified["dev"] = replay(dev, shared)
    ctx.verified["train"] = replay(train, train_meta)
    return ctx, geometry
