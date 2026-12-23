"""Run the text barrier, simultaneous two-slot interventions and exact replays."""

import hashlib

import numpy as np
import torch

from ..bench import require
from ..stage2_explicit_override.metrics import record
from ..stage2_override_routing.inference import finish, hashes, prefix
from ..stage2_slot_patch.inference import same, sha_tensor
from .inputs import SLOTS, batch_id
from .metrics import ARMS, recount


def patch(h, values):
    def outside(x):
        return torch.cat((x[:, :50], x[:, 51:60], x[:, 61:]), dim=1)

    require(
        values.shape == h[:, SLOTS].shape
        and h.dtype == values.dtype == torch.bfloat16
        and torch.isfinite(values).all(),
        "invalid pair of vectors",
    )
    before = sha_tensor(h)
    v = [sha_tensor(values[:, j]) for j in range(2)]
    y = h.clone()
    y[:, SLOTS] = values
    inserted = [sha_tensor(y[:, s]) for s in SLOTS]
    off_before, off_after = sha_tensor(outside(h)), sha_tensor(outside(y))
    require(
        same(values, y[:, SLOTS])
        and inserted == v
        and off_before == off_after
        and before == sha_tensor(h),
        "two-slot patch drift",
    )
    return y, {
        "before": before,
        "after": sha_tensor(y),
        "sources": v,
        "inserted": inserted,
        "off_before": off_before,
        "off_after": off_after,
    }


class Experiment:
    def __init__(self, model, panel, store):
        self.model = model
        self.p = panel
        self.store = store
        self.prefixes = {}
        self.trace = {}

    def rows(self, i):
        return self.p["batches"][batch_id(i)]

    def write(self, name, y, i=None):
        gold = None if i is None else [r["target"] for r in self.rows(i)]
        self.store.save(name, **record(y, self.p["choices"], gold))

    def checked(self, i, key, index=None):
        rows = [r[key] if index is None else r[key][index] for r in self.rows(i)]
        # Each fixed-width suffix substitution must leave the entire causal prefix intact.
        h, pos = prefix(self.model, rows, 50)
        other, _ = prefix(self.model, rows, 60)
        require(same(h, other), "prefix replay drift")
        name = key if index is None else key + str(index)
        pair = name + "-" + batch_id(i & 14)
        pin = sha_tensor(h[:, :61])
        require(self.prefixes.setdefault(pair, pin) == pin, "query affected record prefix")
        return h, pos

    def baseline(self, i, key):
        h, pos = self.checked(i, key)
        self.write(key + "-" + batch_id(i), finish(self.model, h, pos), i if key == "T" else None)

    def verify_neutral(self, name, y):
        require(np.array_equal(hashes(y), self.store.read(name)["sha"]), "neutral logit drift")

    def identity(self, i, key):
        name = key + "-" + batch_id(i)
        h, pos = self.checked(i, key)
        patched, trace = patch(h, h[:, SLOTS])
        require(same(h, patched), "self-patch drift")
        self.verify_neutral(name, finish(self.model, patched, pos))
        self.trace[name] = trace
        del h, patched, pos
        self.verify_neutral(
            name, finish(self.model, *prefix(self.model, [r[key] for r in self.rows(i)]))
        )

    def inject(self, i, arm, short):
        repeated = arm == "repeated"
        key = "repeatN" if repeated else "N"
        n = i & 3 if repeated else i & 11
        h, pos = self.checked(n, key)
        if arm == "matched":
            slots = []
            for j, s in enumerate(SLOTS):
                source, _ = self.checked(i, "matched", j)
                require(same(source[:, :s], h[:, :s]), "changed prefix of isolated source")
                slots.append(source[:, s].clone())
            values = torch.stack(slots, dim=1)
        else:
            # Only order and assignment determine the physical vector sequence.
            values = short.flip(1) if (i >> 3) ^ ((i >> 2) & 1) else short
        name = arm + "-" + batch_id(i)
        y, trace = patch(h, values)
        self.write(name, finish(self.model, y, pos), i)
        require(
            sha_tensor(h) == trace["before"]
            and [sha_tensor(values[:, j]) for j in range(2)] == trace["sources"],
            "source mutation",
        )
        self.trace[name] = trace

    def clear(self, i, arm):
        repeated = arm == "repeated"
        key = "repeatN" if repeated else "N"
        n = i & 3 if repeated else i & 11
        y = finish(self.model, *prefix(self.model, [r[key] for r in self.rows(n)]))
        self.verify_neutral(key + "-" + batch_id(n), y)
        self.write("clear-" + arm + "-" + batch_id(i), y)

    def intervene(self):
        self.store.begin("controls")
        for i in range(4):
            self.baseline(i, "repeatN")
        for i in range(16):
            if not i & 4:
                self.identity(i, "N")
            if i < 4:
                self.identity(i, "repeatN")
        self.store.begin("donors")
        bank = []
        for j in range(2):
            h, _ = prefix(self.model, [p["donors"][j] for p in self.p["pairs"]])
            bank.append(h[:, 8].clone())
        short = torch.stack(bank, dim=1)
        original = sha_tensor(short)
        self.store.save("donors", bits=short.view(torch.int16).cpu().numpy())
        for arm in ARMS:
            self.store.begin(arm)
            for i in range(16):
                self.inject(i, arm, short)
                self.clear(i, arm)
        require(sha_tensor(short) == original, "donor mutation")
        self.store.begin("replay")
        for i in range(16):
            h, pos = self.checked(i, "T")
            self.write("replay-" + batch_id(i), finish(self.model, h, pos), i)
        seal = self.store.seal(
            "splices", {"trace": self.trace, "donors": original, "prefixes": self.prefixes}
        )
        verify_splices(self.store, seal)


def verify_splices(store, seal):
    def digest(bits):
        return hashlib.sha256(bits.tobytes()).hexdigest()

    bits = store.read("donors")["bits"]
    require(digest(bits) == seal["donors"], "donor receipt")
    pins = [digest(bits[:, j]) for j in range(2)]
    trace = seal["trace"]
    require(len(trace) == 60, "missing patch")
    for name, t in trace.items():
        require(
            t["sources"] == t["inserted"] and t["off_before"] == t["off_after"], "splice receipt"
        )
        arm, key = name.split("-")
        if arm in ("N", "repeatN"):
            require(t["before"] == t["after"], "identity receipt")
            continue
        base = ("repeatN-00" if arm == "repeated" else "N-" + key[0] + "0") + key[2:]
        require(t["before"] == trace[base]["before"], "receiver mismatch")
        if arm != "matched":
            require(t["sources"] == (pins if key[0] == key[1] else pins[::-1]), "donor order")


@torch.no_grad()
def run(model, p, store):
    ex = Experiment(model, p, store)
    store.begin("text")
    for i in range(16):
        if not i & 4:
            ex.baseline(i, "N")
    for i in range(16):
        ex.baseline(i, "T")
    store.seal("text-prefixes", {"prefixes": ex.prefixes.copy()})
    text = store.seal("text", recount(p, store))
    allowed = text["gate"]["qualified"]
    if allowed:
        ex.intervene()
    store.begin("recount")
    result = recount(p, store, allowed)
    require(all(result[k] == text[k] for k in ("gate", "T", "N")), "changed text decision")
    return {
        "screen": "A3",
        "interpretation": result["interpretation"],
        "binding": store.seal("binding", result),
    }
