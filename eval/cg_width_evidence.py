"""Verify the frozen decoder evidence before the width diagnostic."""

import json
from pathlib import Path

import numpy as np

from slrn import at_shift

from . import cg_decoder as decoder

REPORT = "f1c8f95a69ad9e391e2558bd77d8fa1ea4136d71b6df2bac9c310c30db4745df"
_CLOSED = "Keep fits closed. Investigate the indicated mechanism on frozen states"


def _rows(folder, entry, name, count):
    receipt = entry["receipt"]
    if receipt["file"] != name or receipt["rows"] != count:
        raise ValueError(f"unexpected decoder receipt for {name}")
    lines = decoder._verified(folder / name, receipt["sha256"]).splitlines()
    if len(lines) != count:
        raise ValueError(f"wrong decoder row count for {name}")
    return [json.loads(line) for line in lines]


def _geometry(folder, stages):
    keys = decoder.geometry.key_pairs()
    primary = {}
    for stage in ("initial", "245"):
        for arm in decoder.PRIMARY:
            blocks = stages[stage][arm]
            if len(blocks) != 2:
                raise ValueError(f"expected two decoder blocks for {arm} at {stage}")
            for i, block in enumerate(blocks):
                for lag in decoder.geometry.LAGS:
                    entry = block["lags"][str(lag)]
                    name = f"{arm}-{stage}-b{i}-lag{lag}.jsonl"
                    rows = _rows(folder, entry, name, 32)
                    if [row["keys"] for row in rows] != keys:
                        raise ValueError(f"wrong decoder key order in {name}")
                    result = decoder.decision.classify([row["accuracy"] for row in rows])
                    if result != entry["summary"]:
                        raise ValueError(f"decoder geometry summary mismatch in {name}")
                    if (stage, i, lag) == ("245", 0, 192):
                        primary[arm] = result
    return primary


def verify(folder: Path, references) -> dict:
    """Bind all 34 decoder files to the report and ordered read-path rows from _prior."""
    report = json.loads(decoder._verified(folder / "report.json", REPORT))
    if (
        report["environment"] != at_shift.environment()
        or report["numpy"] != np.__version__
        or report["read_path_sha256"] != decoder.REPORT
        or report["signal_sha256"] != decoder.previous.source.REPORT
        or report["training_positions"] != 0
    ):
        raise ValueError("unexpected decoder host or prior evidence")

    primary = _geometry(folder, report["geometry"])
    summaries = {}
    fields = ("case_id", "cell", "lag", "query", "target_write", "target", "blocks")
    for arm in decoder.PRIMARY:
        entry = report["functional"][arm]
        rows = _rows(folder, entry, f"{arm}-245.jsonl", 768)
        for row, prior in zip(rows, references[arm], strict=True):
            if any(row[k] != prior[k] for k in fields) or any(
                row["scores"][k] != prior["scores"][k] for k in ("native", "S")
            ):
                raise ValueError(f"unmatched decoder and read-path rows for {arm}")
        summaries[arm] = decoder.decision.summarize(rows)
        if summaries[arm] != entry["summary"]:
            raise ValueError(f"decoder functional summary mismatch for {arm}")

    outcome = decoder.decision.decide(primary, summaries)
    if outcome != report["decision"] or outcome["decision"] != _CLOSED:
        raise ValueError("expected the closed decoder decision")
    return report
