"""Opt-in A-K read measurements and paired far A1 comparison."""

import json
import math
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data.synthetic import LAG_BINS, QUERY, WRITE


@dataclass
class _Power:
    queries: int = 0
    read: float = 0.0
    local: float = 0.0


class GainDiagnostics:
    """Pool squared coordinates over all intact query rows in each cell."""

    def __init__(self):
        self.power = defaultdict(_Power)
        self.sequences = 0
        self.intact = self.target_only = 0.0

    def observe(self, name, samples, kind, traces):
        query = kind == QUERY
        cells = [(name, x.split, x.n_writes) for x in samples]
        rows = query.nonzero()[:, 0].tolist()
        for block, trace in enumerate(traces, 1):
            if torch.count_nonzero(trace.reads[~query]):
                raise ValueError(f"nonzero off-query read in block {block}")
            # Keep rows separate until assigned to cells. Batches can span loads.
            sums = torch.stack(
                [x[query].double().square().sum(-1) for x in (trace.reads, trace.local)], -1
            )
            for row, (read, local) in zip(rows, sums.tolist(), strict=True):
                power = self.power[*cells[row], block]
                power.queries += 1
                power.read += read
                power.local += local

    def first_query(self, intact, target_only):
        self.sequences += 1
        self.intact += intact
        self.target_only += target_only
        return {
            "target_only_nll": target_only,
            "intact_minus_target_only_nll": intact - target_only,
        }

    def report(self):
        ratios = []
        for (name, split, n, block), power in sorted(self.power.items()):
            if not math.isfinite(power.read + power.local) or power.local == 0:
                raise FloatingPointError("invalid read/local RMS")
            ratios.append(
                {
                    "name": name,
                    "split": split,
                    "n": n,
                    "block": block,
                    "queries": power.queries,
                    "ratio": math.sqrt(power.read / power.local),
                }
            )
        intervention = None
        if self.sequences:
            intervention = {
                "name": "A1",
                "split": "far",
                "n": 16,
                "sequences": self.sequences,
                "intact_nll": self.intact / self.sequences,
                "target_only_nll": self.target_only / self.sequences,
                "intact_minus_target_only_nll": (self.intact - self.target_only) / self.sequences,
            }
        return {
            "read_local_rms": ratios,
            "nonquery_reads_zero": True if ratios else None,
            "target_only": intervention,
        }


@contextmanager
def target_only_writes(model, kind, samples):
    """Filter only Block.forward's memory-write mask, after public feature construction."""
    keep = torch.zeros_like(kind, dtype=torch.bool)
    rows = torch.arange(len(samples), device=kind.device)
    positions = [x.queries[0].write_position for x in samples]
    if not (kind[rows, positions] == WRITE).all():
        raise ValueError("first query does not reference a write")
    keep[rows, positions] = True

    def restrict(_block, args):
        x, features, write, *rest = args
        return x, features, write & keep, *rest

    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.register_forward_pre_hook(restrict))
        yield


def _histories(path):
    histories = {}
    lo, hi = LAG_BINS["far"]
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row["name"], row["split"], row["n"]) != ("A1", "far", 16):
                continue
            case = row.get("case_id")
            if not isinstance(case, str) or not case or case in histories:
                raise ValueError("invalid or duplicate A1 case_id")
            q, hits, lags = row.get("queries"), row.get("correct"), row.get("lags")
            if not (
                type(q) is int
                and q == 8
                and type(hits) is int
                and 0 <= hits <= q
                and isinstance(lags, list)
                and len(lags) == q
                and all(type(d) is int and lo <= d <= hi for d in lags)
            ):
                raise ValueError(f"invalid A1 counts or lags for {case}")
            metadata = row.get("query_metadata")
            identity = None
            if metadata is not None:
                if not isinstance(metadata, list) or not all(
                    isinstance(item, dict)
                    and {"position", "write_position", "target"} <= item.keys()
                    for item in metadata
                ):
                    raise ValueError(f"invalid A1 query metadata for {case}")
                if [item.get("lag") for item in metadata] != lags:
                    raise ValueError(f"inconsistent A1 query lags for {case}")
                fields = (
                    "position",
                    "write_position",
                    "target",
                    "load_at_query",
                    "intervening_writes",
                )
                identity = [tuple(item.get(k) for k in fields) for item in metadata]
            histories[case] = (lags, identity, hits)
    if not histories:
        raise ValueError("missing far A1 N=16 histories")
    return histories


def paired_gain(scaled_path: Path, unscaled_path: Path) -> dict:
    """Scaled minus unscaled D0 accuracy in pp, resampling paired histories."""
    scaled, unscaled = _histories(scaled_path), _histories(unscaled_path)
    if scaled.keys() != unscaled.keys():
        raise ValueError("unmatched A1 case IDs")
    differences = []
    for case, (lags, identity, hits) in scaled.items():
        other_lags, other_identity, other_hits = unscaled[case]
        if (lags, identity) != (other_lags, other_identity):
            raise ValueError(f"unmatched A1 queries or lags for {case}")
        differences.append(100 * (hits - other_hits) / len(lags))

    delta = np.asarray(differences)
    rng = np.random.default_rng(11)
    draws = np.empty(10_000)
    for start in range(0, len(draws), 100):
        indices = rng.integers(len(delta), size=(100, len(delta)))
        draws[start : start + 100] = delta[indices].mean(axis=1)
    estimate = float(delta.mean())
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {
        "name": "A1",
        "split": "far",
        "n": 16,
        "sequences": len(delta),
        "difference_pp": estimate,
        "ci95_pp": interval,
        "bootstrap_seed": 11,
        "draws": len(draws),
        "clear_improvement": estimate > 0 and interval[0] > 0,
    }
