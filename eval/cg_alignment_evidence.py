"""Recheck the frozen width files against the read-path rows and v2 state records."""

import json
from pathlib import Path

import numpy as np
import torch

from slrn import at_shift

from . import cg_width as width

REPORT = "fe6692f051b2fbc16b42d4d43a2d2f1d9c702c037090afdfe3f50d7e786d1021"
_ALIGNMENT = "Trace alignment with the residual stream and head before widening"


def _check_scores(folder, arm, receipt, rows):
    stages = width.replay.MATRIX if arm == "M0" else width.replay.CG
    shape = [len(rows), 2, 2, len(stages), 256]
    name = f"{arm}.f64"
    if (
        receipt["file"] != name
        or receipt["shape"] != shape
        or receipt["dtype"] != "<f8"
        or receipt["modes"] != ["intact", "target_only"]
        or receipt["stages"] != list(stages)
    ):
        raise ValueError(f"unexpected width score layout for {arm}")
    raw = width.decoder._verified(folder / name, receipt["sha256"])
    if len(raw) != np.prod(shape) * 8:
        raise ValueError(f"wrong width score length for {arm}")
    scores = np.frombuffer(raw, dtype="<f8").reshape(shape)
    # Replay the verified bytes in batches, preserving the original FP64 block average.
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        values = torch.from_numpy(scores[start : start + 16].astype(np.float64))
        if not torch.isfinite(values).all() or values.abs().max() > 1 + 1e-10:
            raise ValueError(f"invalid width cosine for {arm}")
        targets = torch.tensor([row["target"] for row in batch], device="cpu")
        views = width.replay._views(values[:, 0], values[:, 1], stages, targets)
        for row, expected in zip(batch, views, strict=True):
            # The original join omits first-loss attribution for single writes.
            if row["cell"].endswith("/1"):
                for view in expected.values():
                    view["first_loss"] = None
            if row["views"] != expected:
                raise ValueError(f"width rank, gap or first loss mismatch for {arm}")


def verify(folder: Path, references, records) -> dict:
    """Verify all six width files and return the pinned report for the alignment driver."""
    report = json.loads(width.decoder._verified(folder / "report.json", REPORT))
    if (
        report["environment"] != at_shift.environment()
        or report["numpy"] != np.__version__
        or report["decoder_sha256"] != width.evidence.REPORT
        or report["read_path_sha256"] != width.decoder.REPORT
        or report["signal_sha256"] != width.decoder.previous.source.REPORT
        or report["training_positions"] != 0
        or report["template_lag"] != 192
        or set(report["arms"]) != set(width.ARMS)
    ):
        raise ValueError("unexpected width host, evidence or protocol")

    summaries = {}
    count = len(width.decision._CELLS) * width.decision._COUNT
    for arm in width.ARMS:
        entry = report["arms"][arm]
        if entry["state_sha256"] != records[arm]["state_sha256"]:
            raise ValueError(f"width state mismatch for {arm}")
        rows = width.evidence._rows(folder, entry, f"{arm}.jsonl", count)
        modes = ("native",) if arm == "M0" else ("native", "S")
        for row, ref in zip(rows, references[arm], strict=True):
            hits = {k: ref["scores"][k]["correct"] for k in modes}
            fields = ("case_id", "target", "cell", "lag")
            if row["head"] != hits or any(row[k] != ref[k] for k in fields):
                raise ValueError(f"width history or head mismatch for {arm}")
        summary = width.decision.summarize(arm, rows)
        _check_scores(folder, arm, entry["scores"], rows)
        if summary != entry["summary"]:
            raise ValueError(f"width summary mismatch for {arm}")
        summaries[arm] = summary

    outcome = width.decision.decide(summaries)
    if outcome != report["decision"] or outcome["decision"] != _ALIGNMENT:
        raise ValueError("expected the width alignment decision")
    return report
