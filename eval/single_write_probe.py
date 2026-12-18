"""Reproduce the 11/12 A-K single-write measurements on CPU, without screening data."""

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

import torch

from slrn import gain
from slrn.checkpoint import _check_read_gains
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import QUERY, WRITE, ToyModel
from slrn.train import prepare

RECEIPTS = Path(__file__).resolve().parents[1] / "docs/results/ak-read-gain-v1-2026-12-18/runs.csv"
ARMS = ("D0", "A0", "D1")
AGES = (128, 144, 160, 176, 192, 208, 224, 255)
KEYS = tuple(1 + 541 * i for i in range(8))
VALUES = tuple(3 + 31 * i for i in range(8))


def load_model(arm, path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"{arm} checkpoint SHA-256 mismatch")
        f.seek(0)
        saved = torch.load(f, map_location="cpu", weights_only=True)
    if saved["identity"] != ("A-K", arm, "P1") or saved["state"] != {
        "task": "A-K",
        "seed": 12,
        "updates": 977,
    }:
        raise ValueError(f"wrong checkpoint for {arm}")
    model = ToyModel(arm, "A-K", "P1").eval()
    settings = gain.settings(arm)
    gain.install(model, settings)
    _check_read_gains(saved, model)
    model.load_state_dict(saved["model"], strict=True)
    gain.check(model, settings)
    model.head = torch.nn.Identity()  # No classification or scoring.
    return model


def _cos(x, y):
    x, y = x.double(), y.double()
    norms = x.norm(dim=-1) * y.norm(dim=-1)
    if not (norms > 0).all() or not norms.isfinite().all():
        raise ValueError("undefined cosine")
    return (x * y).sum(-1) / norms


def _undo_phase(state, phase):
    c, s = phase.cos()[..., None], phase.sin()[..., None]
    left, right = state.double().unbind(-1)
    return torch.stack([c * left + s * right, c * right - s * left], -1).float()


def _probe_block(block, trace, age, embedding):
    """Reconstruct reads offline. No modified read enters the next block."""
    memory = block.memory
    features = trace.features
    query = features.queries[:, age]
    ell = features.ell[:, age]
    if (
        ell.count_nonzero()
        or features.lag[:, age].count_nonzero()
        or not torch.equal(features.values[:, 0], embedding)
        or not torch.equal(query, features.keys[:, 0])
    ):
        raise ValueError("expected a tied query with no age features")

    normalized = rmsnorm_fixed(query)
    a = memory._key_factor(normalized)
    b = memory.U_v2(memory.U_v1(rmsnorm_fixed(embedding))).tanh()
    gate = memory.W_gate(torch.cat([normalized, ell], -1)).softmax(-1)
    state = trace.states[:, age]
    theta = memory.theta.double()[None, :]
    decay = memory.a.double()[None, :] ** age
    aligned = _undo_phase(state, age * theta).flatten(1)
    ideal = (trace.writes[:, 0].double() * decay[..., None, None]).flatten(1)
    relative = (aligned.double() - ideal).norm(dim=1) / ideal.norm(dim=1)
    if not (relative < 3e-5).all():
        raise ValueError("single-write state disagrees with analytic decay and rotation")

    match = state.flatten(1) * a
    modes = {"native": match}
    if memory.variant == "A0":
        bias = (a.square().unflatten(1, (16, 16)) * decay.float()[..., None] / 32).flatten(1)
        modes["sign"] = match * a.sign()
        modes["remove_bias"] = match - bias
        modes["remove_bias_sign"] = (match - bias) * a.sign()
    elif memory.variant == "D1":
        modes["fixed_192"] = _undo_phase(state, 192 * theta).flatten(1) * a
        modes["oracle_age"] = aligned * a

    local_sq = trace.local[:, age].double().square().sum(1)
    for mode, vector in modes.items():
        weighted = (vector.unflatten(1, (16, 16)) * gate[..., None]).flatten(1)
        read = memory.W_read_b(memory.W_read_a(weighted)) * block.read_gain
        if mode == "native" and not torch.equal(read, trace.reads[:, age]):
            raise ValueError("reconstructed native read differs from trace")
        read = read.double()
        stats = torch.stack(
            [_cos(vector, b), _cos(read, embedding), read.square().sum(1), local_sq], -1
        )
        yield mode, stats, read


def _summarize(arm, block, mode, age, stats, reads):
    pre, post, read_sq, local_sq = stats.T
    # Compare each value across distinct keys at the same age, after
    # removing the value-independent mean read for each (age, key).
    vectors = reads.reshape(-1, len(KEYS), len(VALUES), reads.size(-1))
    centered = vectors - vectors.mean(2, keepdim=True)
    i, j = torch.triu_indices(len(KEYS), len(KEYS), offset=1)
    shared = _cos(centered[:, i], centered[:, j])
    return {
        "arm": arm,
        "block": block,
        "mode": mode,
        "age": age,
        "n": len(pre),
        "match_value_cos": float(pre.mean()),
        "read_embedding_cos": float(post.mean()),
        "read_local_rms": math.sqrt(float(read_sq.sum() / local_sq.sum())),
        "cross_key_cos": float(shared.mean()),
    }


@torch.inference_mode()
def measure(model, ages=AGES):
    """Batch all eight values together for each fixed age and key."""
    batches = {}
    values = torch.tensor(VALUES)
    embedding = model.value(values)
    for age in ages:
        for key in KEYS:
            kind, keys, payload, lag = torch.zeros((4, len(VALUES), 256), dtype=torch.long)
            kind[:, 0], kind[:, age] = WRITE, QUERY
            keys[:, 0] = keys[:, age] = key
            payload[:, 0] = values
            traces = []
            model(kind, keys, payload, lag, traces=traces)
            for number, (block, trace) in enumerate(zip(model.blocks, traces, strict=True), 1):
                for mode, stats, read in _probe_block(block, trace, age, embedding):
                    batches.setdefault((number, mode), []).append((stats, read))

    rows = []
    size = len(KEYS) * len(VALUES)
    for (number, mode), batch in batches.items():
        stats, reads = (torch.cat(parts) for parts in zip(*batch, strict=True))
        rows.append(_summarize(model.variant, number, mode, "all", stats, reads))
        for index, age in enumerate(ages):
            take = slice(index * size, (index + 1) * size)
            rows.append(_summarize(model.variant, number, mode, age, stats[take], reads[take]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(f"--{arm.lower()}", type=Path, required=True, help=f"{arm} checkpoint")
    paths = vars(parser.parse_args())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare(11, "cpu")
    with RECEIPTS.open(newline="") as f:
        digests = {row["arm"]: row["checkpoint_sha256"] for row in csv.DictReader(f)}
    rows = []
    for arm in ARMS:
        model = load_model(arm, paths[arm.lower()], digests[arm])
        rows.extend(measure(model))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
