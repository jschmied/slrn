"""Reproduce the 61 reference scores and save only new conditions."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..bench import require
from ..direct_panel.capture import collect, metadata
from ..lm_ranks.capture import store
from ..site_scale.capture import read, replay
from ..stage1 import Progress
from .protocol import CELLS, CONTROLS


def rename(raw, label):
    return {label + "/" + k.split("/")[1]: v for k, v in raw.items()}


def parent(site, source, arm):
    return {
        cell: read(
            site / (arm + "-H2.npz") if cell == "DD" else source / (arm + "-" + cell + ".npz")
        )
        for cell in CELLS[:-1]
    }


@dataclass
class Panel:
    model: torch.nn.Module
    questions: list
    cases: list
    values: torch.Tensor
    out: Path
    log: Progress
    shared: dict
    verified: dict
    files: list
    passes: int = 0

    def score(self, name, key, b=None, x=None):
        # Rebound uses the exact same reassigned labels as re-encoded wrong.
        side = {"rebound": "wrong"}.get(key, key)
        raw, _ = self.log.measure(
            "score",
            collect,
            self.model,
            self.questions,
            "H",
            b,
            x,
            self.values,
            self.cases,
            side,
            cell=name,
            condition=key,
        )
        self.passes += 1
        return rename(raw, key)

    def verify_shared(self):
        actual = metadata(self.cases, self.values) | self.score("shared", "off")
        require(actual.keys() == self.shared.keys(), "metadata fields")
        self.verified["dev"] = replay(actual, self.shared)

    def verify(self, arm, bridges, reads, archived):
        for cell in CELLS:
            name = arm + "-" + cell
            b = bridges[cell]
            side = reads[cell[1]]
            if cell[1] == "R":
                zero = self.score(name, "zero", b, side["zero"])
                self.verified[name + "-zero"] = replay(rename(zero, "off"), self.shared)
            data = {"index": self.shared["index"]}
            if cell == "DRM":
                data.update(self.score(name, "matched", b, side["original"]))
                ref = archived["DR"]
            else:
                data.update(self.score(name, "236", b, side["original"]))
                for k in CONTROLS:
                    data.update(self.score(name, k, b, side[k]))
                ref = archived[cell]
            self.verified[name] = replay(data, ref)

    def archive(self, name, raw):
        self.files.append(name + ".npz")
        return store(self.out / self.files[-1], {"index": self.shared["index"], **raw})

    def evaluate(self, arm, bridges, reads, extra):
        new = {}
        for cell in CELLS:
            name = arm + "-" + cell
            b = bridges[cell]
            data = {}
            for key, x in extra[cell[1]].items():
                data.update(self.score(name, key, b, x))
            if cell == "DRM":
                for k in CONTROLS:
                    data.update(self.score(name, k, b, reads["R"][k]))
            new[cell] = self.archive(name, data)
        return new
