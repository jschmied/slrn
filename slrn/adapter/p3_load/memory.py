"""Variable-length frozen caches. Keep scorer metadata outside the read path."""

from dataclasses import dataclass

import torch

from ..bench import require
from ..lm_read.model import Bank
from ..p3_kv.reads import address
from ..s1_data import BATCH, batches
from ..s1_model import cache, norm
from ..selection.probes import oracle, swap, unit
from ..stable_address.inputs import WriteInput, encode
from .inputs import rng_for


def isolated(model, projection, writers, n):
    # The pinned encoder processes 16 isolated stems per item. Wider histories
    # only change how many independent chunks we concatenate.
    chunks = [
        WriteInput(w.start, w.sequences[i : i + 16]) for w in writers for i in range(0, n, 16)
    ]
    keys = torch.cat([encode(model, projection, g) for g in batches(chunks)])
    repeat = encode(model, projection, chunks[:BATCH][::-1])
    require(torch.equal(keys[:BATCH].flip(0), repeat), "address order drift")
    require((keys.norm(dim=-1) - 1).abs().max().item() <= 1e-5, "key normalization")
    return keys.reshape(len(writers), n, -1)


def features(model, projection, cases, writers, log):
    n = len(writers[0].sequences)
    require(
        len(cases) == len(writers) and all(len(w.sequences) == n for w in writers), "writer layout"
    )
    keys = isolated(model, projection, writers, n)
    questions, query, values = [], [], {}
    for i, group in enumerate(batches(cases)):
        batch = cache(model, group, True)
        q = batch.questions
        questions.append(q)
        query.append(norm(model)(q.delimiters().flatten(0, 1)).reshape(len(group), 8, -1))
        for k, v in batch.writes.items():
            values.setdefault(k, []).append(v[:, 0].contiguous())
        log.event("features", "progress", facts=n, batches=i + 1)
    q = unit(torch.cat(query), projection["query_mean"], projection["query"])
    require((q.norm(dim=-1) - 1).abs().max().item() <= 1e-5, "query normalization")
    values = {k: torch.cat(v) for k, v in values.items()}
    e = torch.tensor([c.history.queries[c.row.change] for c in cases], device=q.device)
    before = torch.arange(n, device=q.device)[None, :] < e[:, None]
    require(torch.equal(values["original"][before], values["edited"][before]), "noncausal write")
    return Bank(questions, keys, q, values)


@dataclass(frozen=True)
class Policy:
    name: str
    slots: int
    bf16: bool
    cap: int | None

    def indices(self, n, ids, device):
        require(0 < self.slots <= n, "retention layout")
        if self.name.startswith("sample"):
            # First k items of a uniform permutation form a uniform k-subset.
            rows = [
                sorted(rng_for("reservoir", n, int(i)).sample(range(n), self.slots)) for i in ids
            ]
            return torch.tensor(rows, device=device)
        return torch.arange(n - self.slots, n, device=device).expand(len(ids), -1)

    def store(self, x, index):
        rows = oracle(x, index).contiguous()
        return rows.bfloat16() if self.bf16 else rows

    def payload(self, k, v):
        require(
            k.dtype == v.dtype == (torch.bfloat16 if self.bf16 else torch.float32)
            and k.shape[:2] == v.shape[:2]
            and k.size(1) == self.slots,
            "payload layout",
        )
        size = k[0].nbytes + v[0].nbytes
        require(self.cap is None or size <= self.cap, "KV cap exceeded")
        return size


def policies(n, small=False):
    if small:
        require(n in (96, 128), "small cap scope")
        return [
            Policy(kind + str(slots) + "x", slots, slots == 64, 32768)
            for slots in (32, 64)
            for kind in ("last", "sample")
        ]
    full = Policy("all32", n, False, 65536 if n <= 64 else None)
    half = Policy("all16", n, True, 65536)
    capped = [Policy(kind + "64", 64, False, 65536) for kind in ("last", "sample")]
    return [full, half] + (capped if n > 64 else [])


def search(k, q, beta):
    keys = k.float()
    return {"own": address(keys, q, beta), "donor": address(swap(keys), q, beta)}


def describe(index, weights, target):
    # Read-only diagnostics after retrieval. Map indices back to the full history.
    selected = index.gather(1, weights["hard"])
    match = index[:, None, :] == target[..., None]
    retained = match.any(-1)
    mass = (weights["soft"] * match).sum(-1)
    return {"selected": selected, "retained": retained, "mass": mass}


def matrix(state, small=False):
    t = state.bfloat16() if small else state
    require(
        t.dtype == (torch.bfloat16 if small else torch.float32)
        and t[0].nbytes <= (32768 if small else 65536),
        "ridge cap exceeded",
    )
    return t
