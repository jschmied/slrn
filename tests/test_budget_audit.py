import json
import math

import pytest

from slrn import budget_audit as ba


def rows(f, lr_end=0.001):
    out = []
    for s in [x for x in range(1, 12001) if (x - 1) % 50 == 0] + [12000]:
        lr = lr_end + (0.02 - lr_end) * 0.5 * (1 + math.cos(math.pi * s / 12000))
        noise = 0.01 * ((s // 50) % 3 - 1)
        out.append({"step": s, "loss": f(s) + noise, "lr": lr, "teacher": 0.0})
    return out


def test_direction_is_separate_from_level():
    d = ba.direction(rows(lambda s: 2.0 - s / 12000), "loss")
    assert (d["level"], d["trend"]) == ("high", "lower_late")
    assert d["block_rows"] == [12, 12, 12, 13]
    assert ba.direction(rows(lambda s: 1.5), "loss")["trend"] == "no_clear_change"
    assert ba.direction(rows(lambda s: 0.01 + s / 2e5), "loss")["trend"] == "higher_late"
    assert ba.direction(rows(lambda s: 0.02), "loss")["level"] == "low"
    step = [{"step": s, "loss": 2.0 if s <= 9600 else 1.0} for s in range(50, 12001, 50)]
    d = ba.direction(step, "loss")  # constant windows, falling 2 -> 1
    assert d["z_heuristic"] is None and d["z_undefined_constant_windows"]
    assert d["trend"] == "lower_late"


def test_report_must_be_the_published_receipt(tmp_path):
    cell = tmp_path / "ea-D4-891103-gru-B"
    cell.mkdir()
    trace = "".join(json.dumps(r) + "\n" for r in rows(lambda s: 1.0)[-2:])
    (cell / "trace.jsonl").write_text(trace)
    files = {"trace.jsonl": ba.sha(cell / "trace.jsonl")}
    (cell / "report.json").write_text(json.dumps({"files": files}))
    pub = ba.published(ba.Path("."))
    assert len(pub["ea"]) == 80 and len(pub["s2"]) == 8 and len(pub["ec5"]) == 8
    with pytest.raises(ValueError, match="published"):
        ba.audit_cell("ea", cell, pub["ea"][cell.name])
