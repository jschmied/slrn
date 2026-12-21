"""Verify the frozen write-order output and isolate every pre-value stem."""

import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from ..bench import QUESTION, Renderer, require, stem
from ..interference.inputs import sources
from ..s1_data import BATCH, batches
from ..s1_model import blocks, gather, norm, padded, tap
from ..selection.probes import unit
from ..stage0 import sha
from ..write_order.inputs import PRIOR

ORDER = "26a03bb57ac826282e27db198f0e96d4dc4e208e7d59d572aad75ec4a94e7578"


def admit_order(root, interference_files):
    path = root / "report.json"
    require(not (root / "interrupted.json").exists(), "interrupted write-order panel")
    require(sha(path) == ORDER, "wrong write-order digest")
    r = json.loads(path.read_text())
    for name, digest in {
        **r["files"],
        "completed.json": r["completed_sha256"],
        "plan.json": r["plan_sha256"],
    }.items():
        require(sha(root / name) == digest, f"write-order artifact mismatch {name}")
    plan = json.loads((root / "plan.json").read_text())
    require(
        plan["source"] == sources("addressing", "selection", "interference", "write_order")
        and plan["interference_files"] == interference_files
        and plan["interference_sha256"] == r["interference_sha256"] == PRIOR
        and r["interference_reproduced"]
        and r["frozen"]
        and r["clean"]
        and r["interpretation"] == "neither",
        "write-order source or input drift",
    )
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        return dict(archive), r["files"]


@dataclass(frozen=True)
class WriteInput:
    start: int
    sequences: tuple[tuple[int, ...], ...]


def from_prefix(prefix, writes, gap_length, cues, wrapper):
    # The writer sees every record in chronology. It gets no target indices.
    require(len(writes) == len(cues) == len(set(cues)) == 16, "ambiguous stems")
    sequences = []
    for end, cue in zip(writes, cues, strict=True):
        tokens = prefix[end - len(cue) : end]
        require(cue and len(cue) <= end < len(prefix) and tokens == cue, "pre-value stem drift")
        sequences.append(wrapper + tokens)
    return WriteInput(len(prefix) + gap_length, tuple(sequences))


def prepare(tok, cases):
    renderer = Renderer(tok)
    wrapper = renderer.encode(QUESTION + renderer.tail)
    require(len(wrapper) == 15, "wrapper drift")
    plan = []
    for c in cases:
        row = c.row
        cues = tuple(renderer.encode(stem(*key)) for key in c.history.keys)
        args = (row.writes, len(row.gap), cues, wrapper)
        original = from_prefix(row.original, *args)
        require(
            original == from_prefix(row.edited, *args) == from_prefix(c.wrong(), *args),
            "assignment changed writer inputs",
        )
        plan.append(original)
    # Alignment check only, after building the complete label-independent plan.
    for entry, c in zip(plan, cases, strict=True):
        require(
            tuple(entry.sequences[i] for i in c.history.queries) == c.row.suffixes,
            "isolated suffix alignment",
        )

    def count(group):
        return sum(len(seq) for item in group for seq in item.sequences)

    meta = {
        "sha256": sha256(repr(plan).encode()).hexdigest(),
        "positions": count(plan),
        "audit_positions": count(plan[:BATCH]),
        "padded": sum(
            BATCH * 16 * max(len(seq) for item in group for seq in item.sequences)
            for group in batches(plan)
        ),
    }
    return plan, meta


def encode(model, projection, group):
    base = model.model
    seq = [s for item in group for s in item.sequences]
    ids = padded(seq, model.device)
    starts = torch.tensor(
        [item.start for item in group for _ in item.sequences], device=model.device
    )
    positions = starts[:, None] + torch.arange(ids.size(1), device=model.device)
    ends = torch.tensor([len(s) - 1 for s in seq], device=model.device)
    h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), positions)
    rows = norm(model)(gather(h, ends))
    return unit(rows, projection["query_mean"], projection["query"]).reshape(len(group), 16, -1)


@torch.no_grad()
def addresses(model, projection, plan):
    keys = torch.cat([encode(model, projection, group) for group in batches(plan)])
    perm = list(reversed(range(BATCH)))
    repeat = encode(model, projection, [plan[i] for i in perm])
    require(torch.equal(keys[perm], repeat), "isolated address predecessor drift")
    require(
        keys.dtype == torch.float32 and (keys.norm(dim=-1) - 1).abs().max() <= 1e-5,
        "non-unit stem address",
    )
    return keys
