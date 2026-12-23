"""Bind stage decisions to closed files. No pickle or implicit object arrays."""

import json
from time import monotonic

import numpy as np

from ..bench import require
from ..stage0 import sha
from ..stage2_joint_readout.seals import atomic, verify


class Archive:
    def __init__(self, out, log, deadline, files):
        self.out, self.log, self.deadline, self.files = out, log, deadline, files

    def begin(self, name):
        require(monotonic() < self.deadline, "worker deadline")
        self.log.event(name, "start")

    def save(self, name, **data):
        path = self.out / (name + ".npz")
        if "forced" in data:
            data["restricted_hit"] = data["forced"] == data["gold"]
        with path.open("xb") as f:
            np.savez(f, **data)
        self.files[path.name] = sha(path)
        self.log.event(name, "saved", sha256=self.files[path.name])

    def read(self, name):
        path = self.out / (name + ".npz")
        require(sha(path) == self.files[path.name], "artifact drift")
        with np.load(path, allow_pickle=False) as data:
            return dict(data)

    def seal(self, name, result):
        verify(self.out, self.files)
        path = self.out / (name + ".json")
        self.files[path.name] = atomic(path, {"result": result, "inputs": self.files.copy()})
        self.log.event(name, "sealed", sha256=self.files[path.name])
        return json.loads(path.read_text())["result"]
