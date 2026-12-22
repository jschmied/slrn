"""Unscored global calibration. No questions or labels enter the maps."""

import numpy as np
import torch

from ..bench import require
from ..stage2_single_fact.audit import decode


def statistics(a, i):
    require(a.shape == i.shape and a.ndim == 3 and a.shape[1] == 16, "calibration layout")
    result = {}
    for k, bank in (("A", a), ("I", i)):
        x = decode(bank).reshape(-1, bank.shape[-1]).astype(np.float64)
        mu = x.mean(axis=0)
        sd = x.std(axis=0, ddof=0)
        require(
            np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all(),
            "invalid calibration moments",
        )
        result["mean_" + k] = mu
        result["sd_" + k] = sd
    return result


def transform(raw, stats, arm):
    require(arm in ("M", "S"), "unknown correction")
    require(
        all(
            v.shape == (raw.shape[-1],) and v.dtype == np.float64 and np.isfinite(v).all()
            for v in stats.values()
        )
        and (stats["sd_A"] > 0).all()
        and (stats["sd_I"] > 0).all(),
        "invalid constants",
    )
    x = decode(raw).astype(np.float64) - stats["mean_I"]
    if arm == "S":
        x *= stats["sd_A"] / stats["sd_I"]
    value = torch.from_numpy((x + stats["mean_A"]).astype(np.float32)).bfloat16().contiguous()
    require(torch.isfinite(value).all(), "invalid corrected bank")
    return value
