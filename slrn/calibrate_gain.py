"""Freeze the A-K v1 gains. Run from a clean source revision, without screening."""

import argparse
import math
import platform
import struct
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from data.synthetic import QUERY, WRITE, generate_ak

from .model import ToyModel
from .train import prepare, revision, write_json

VERSION = "ak-read-gain-v1"
SEEDS = range(13_000_000, 13_000_064)
FIELDS = ("kind", "key", "value", "lag")
INIT_SEED = 11


def calibration_inputs():
    histories = []
    digest = sha256()
    for seed in SEEDS:
        public = generate_ak(1, seed=seed, lag_bin="far", full_load=True).public()
        kind = public["kind"]
        q = (kind == QUERY).nonzero().item()
        w = (kind == WRITE).nonzero().item()
        if kind.shape != (512,) or not 128 <= q - w <= 255:
            raise ValueError(f"invalid calibration history at seed {seed}")
        for key in FIELDS:
            digest.update(public[key].numpy().astype("<i8", copy=False).tobytes(order="C"))
        histories.append(public)
    return [
        {k: torch.stack([x[k] for x in histories[i : i + 8]]) for k in FIELDS}
        for i in range(0, 64, 8)
    ], digest.hexdigest()


def positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid calibration norm or gain")
    return value


def fp32_bits(value):
    return struct.pack(">f", value).hex()


def _model(variant):
    prepare(INIT_SEED, "cpu")
    model = ToyModel(variant, "A-K", "P1").eval()
    # Only the two block traces are used. Skip the prediction head entirely.
    model.head = torch.nn.Identity()
    return model


def _ratios(model, batches):
    total = [[0.0, 0.0] for _ in model.blocks]
    for public in batches:
        traces = []
        model(**public, traces=traces)
        mask = public["kind"] == QUERY
        for sums, trace in zip(total, traces, strict=True):
            for i, t in enumerate((trace.reads, trace.local)):
                squared = t[mask].double().square()
                norm2 = squared.sum(-1)
                if not (torch.isfinite(norm2) & (norm2 > 0)).all():
                    raise ValueError("invalid calibration query norm")
                sums[i] += squared.sum().item()
    return [positive(math.sqrt(positive(r) / positive(x))) for r, x in total]


@torch.inference_mode()
def calibrate(commit):
    if torch.__version__.split("+")[0] != "2.15.0":
        raise RuntimeError("requires PyTorch 2.15.0")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    with torch.device("cpu"), torch.autocast("cpu", enabled=False):
        batches, digest = calibration_inputs()
        reference = _ratios(_model("M0"), batches)
        model = _model("D0")
        sequential, gains = [], []
        for i, block in enumerate(model.blocks):
            if block.read_gain.item() != 1.0 or block.read_gain.dtype != torch.float32:
                raise ValueError("expected unit FP32 read gain")
            ratio = _ratios(model, batches)[i]
            sequential.append(ratio)
            gain = positive(torch.tensor(reference[i] / ratio, dtype=torch.float32).item())
            gains.append(gain)
            block.read_gain.fill_(gain)
        achieved = _ratios(model, batches)
        for actual, expected in zip(achieved, reference, strict=True):
            if abs(actual - expected) > 2e-5 * expected + 1e-8:
                raise ValueError("calibration replay outside frozen tolerance")
    return {
        "version": VERSION,
        "revision": commit,
        "reference_revision": "802468a",
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "dtype": "float32",
            "sum_dtype": "float64",
        },
        "init_seed": INIT_SEED,
        "seeds": list(SEEDS),
        "input_sha256": digest,
        "m0": reference,
        "d0_sequential": sequential,
        "d0_replay": achieved,
        "gains": gains,
        "fp32_bits": [fp32_bits(g) for g in gains],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    commit, dirty = revision()
    if not commit or dirty or args.output.exists():
        parser.error("requires a clean git revision and a new output file")
    record = calibrate(commit)
    if revision() != (commit, False):
        raise RuntimeError("source changed during calibration")
    write_json(args.output, record)


if __name__ == "__main__":
    main()
