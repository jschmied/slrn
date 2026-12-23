"""Seal both independent text decisions before touching any donor."""

import numpy as np
import torch

from ..bench import require
from ..stage2_override_routing.inference import donors, finish, hashes, prefix, splice
from ..stage2_slot_patch.inference import same, sha_tensor
from .inputs import PANELS, SLOT
from .metrics import record, recount


class Panel:
    def __init__(self, model, p, store, name):
        self.model = model
        self.store = store
        self.name = name
        self.rows = p[name]
        self.choices = p["choices"]
        self.prior = [r["prior"] for r in self.rows] if name == "real" else None
        self.targets = [[r["targets"][u] for r in self.rows] for u in range(2)]
        self.trace = []

    def ids(self, q, arm, u=None):
        data = [r["queries"][q][arm] for r in self.rows]
        return data if u is None else [x[u] for x in data]

    def write(self, arm, q, y, u=None):
        key = f"{self.name}-{arm}-{q}" + ("" if u is None else f"-{u}")
        gold = self.targets[u] if arm in ("T", "direct", "matched", "unrelated") else self.prior
        self.store.save(key, **record(y, self.choices, gold))

    def text(self):
        self.store.begin(self.name + "-text")
        for q in range(2):
            for arm in ("Q", "N"):
                h, pos = prefix(self.model, self.ids(q, arm), SLOT if arm == "N" else None)
                self.write(arm, q, finish(self.model, h, pos))
            for u in range(2):
                h, pos = prefix(self.model, self.ids(q, "T", u), SLOT)
                self.write("T", q, finish(self.model, h, pos), u)

    def inject(self, q, u, arm, ids, short):
        h, pos = prefix(self.model, ids)
        if arm == "matched":
            t, _ = prefix(self.model, self.ids(q, "T", u))
            saved = self.store.read(f"{self.name}-T-{q}-{u}")
            require(
                same(t[:, :SLOT], h[:, :SLOT])
                and np.array_equal(hashes(finish(self.model, t, pos)), saved["sha"]),
                "matched source replay",
            )
            value = t[:, SLOT].clone()
        else:
            value = short
        before = sha_tensor(value)
        patched = splice(h, value, SLOT, self.trace)
        self.trace[-1].update(arm=arm, question=q, update=u)
        self.write(arm, q, finish(self.model, patched, pos), u)
        require(
            sha_tensor(value) == before and sha_tensor(h) == self.trace[-1]["before"],
            "source mutation",
        )

    def intervene(self):
        self.store.begin(self.name + "-intervention")
        v, _ = donors(self.model, [d for r in self.rows for d in r["donors"]])
        original = sha_tensor(v)
        self.store.save(self.name + "-donors", vectors=v.float().cpu().numpy())
        for q in range(2):
            for key, arms in (("N", ("direct", "matched")), ("wrongN", ("unrelated",))):
                ids = self.ids(q, key)
                h, pos = prefix(self.model, ids, SLOT)
                n = finish(self.model, h, pos)
                if key == "N":
                    require(
                        np.array_equal(hashes(n), self.store.read(f"{self.name}-N-{q}")["sha"]),
                        "N replay",
                    )
                else:
                    self.write(key, q, n)
                self_h = splice(h, h[:, SLOT], SLOT, self.trace)
                self.trace[-1].update(arm=key + "-identity", question=q)
                require(same(n, finish(self.model, self_h, pos)), "N self-patch")
                del self_h, h, pos
                for arm in arms:
                    for u in range(2):
                        self.inject(q, u, arm, ids, v[u::2])
                        # Fresh embeddings and all 28 blocks, with no input from a prior pass.
                        clear = finish(self.model, *prefix(self.model, ids))
                        require(same(clear, n), "clear changed logits")
                        self.write(arm + "-clear", q, clear, u)
        for q in range(2):
            self.write("finalQ", q, finish(self.model, *prefix(self.model, self.ids(q, "Q"))))
        require(original == sha_tensor(v), "donor mutation")
        self.store.seal(
            self.name + "-splices",
            {"trace": self.trace, "donors": original, "identity": True, "clear": True},
        )


@torch.no_grad()
def run(model, p, store):
    for name in PANELS:
        Panel(model, p, store, name).text()
    decisions = store.seal("text", {k: recount(p, k, store) for k in PANELS})
    results = {}
    for name in PANELS:
        allowed = not decisions[name]["gate"]["failed"]
        if allowed:
            Panel(model, p, store, name).intervene()
        result = recount(p, name, store, allowed)
        require(recount(p, name, store) == decisions[name], "changed text decision")
        results[name] = store.seal(name + "-report", result)
    return {
        "screen": "A2",
        "panels": results,
        "interpretation": {k: v["interpretation"] for k, v in results.items()},
    }
