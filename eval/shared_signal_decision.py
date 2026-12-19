"""Standard-library-only verification of the shared-matrix signal receipts."""

import json
import math
import re

CELLS = tuple(f"{split}/{n}" for split in ("near", "far") for n in (1, 4, 16))
COUNT = 128
ARMS = ("S32", "M0")


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate(name, signal):
    if (
        signal["name"] != name
        or signal["rows_file"] != "signal.jsonl"
        or signal["rows"] != COUNT * len(CELLS)
        or not _digest(signal["rows_sha256"])
        or set(signal["cells"]) != set(CELLS)
    ):
        raise ValueError("invalid signal receipt")
    for cell, stats in signal["cells"].items():
        hits, full, rank = stats["strict_hits"], stats["full_hits"], stats["mean_rank"]
        if (
            stats["histories"] != COUNT
            or not _digest(stats["input_sha256"])
            or any(type(n) is not int or not 0 <= n <= COUNT for n in (hits, full))
            or type(rank) not in (int, float)
            or not 1 <= rank <= 256
            or type(stats["rank_sum"]) is not int
            or rank * COUNT != stats["rank_sum"]
            or not 2 * COUNT - hits <= rank * COUNT <= hits + 256 * (COUNT - hits)
        ):
            raise ValueError("invalid signal cell counts or rank")
        if len(stats["blocks"]) != 2:
            raise ValueError("expected two block summaries")
        for block in stats["blocks"]:
            for key in ("read_rms_median", "local_rms_median"):
                v = block[key]
                if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
                    raise ValueError("invalid RMS median")
                if name == "M0" and cell == "far/1" and v == 0:
                    raise ValueError("zero M0 far/1 RMS median")


def decide(signals):
    """Stop on a valid threshold miss. Invalid evidence raises before any decision."""
    if set(signals) != set(ARMS):
        raise ValueError("expected S32 and M0 signals")
    for name in ARMS:
        _validate(name, signals[name])
    json.dumps(signals, allow_nan=False)
    candidate, reference = (signals[name]["cells"] for name in ARMS)
    if any(candidate[c]["input_sha256"] != reference[c]["input_sha256"] for c in CELLS):
        raise ValueError("unmatched signal histories")

    s, m = candidate["far/1"], reference["far/1"]
    flags = {
        "S32_direct": s["strict_hits"] >= 32,
        "M0_direct": m["strict_hits"] >= 32,
        "mean_rank": s["mean_rank"] <= m["mean_rank"] + 2,
        "full_hits": s["full_hits"] >= m["full_hits"] - 8,
    }
    return {
        "stop": not all(flags.values()),
        "checks": flags,
        "mean_rank_difference": s["mean_rank"] - m["mean_rank"],
        "full_hit_difference": s["full_hits"] - m["full_hits"],
    }
