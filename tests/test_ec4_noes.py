import json

import pytest

from slrn import ec4_noes


def test_plan_disables_early_stop_and_rejects_other_cells():
    p = ec4_noes.cell_plan(891502, "B6r-B", "x12k", "cpu", smoke=False)
    assert p["early_stop_enabled"] is False and p["run_steps"] == 12000
    assert ec4_noes.cell_plan(891502, "B6r-B", "s3k", "cpu", smoke=False)["run_steps"] == 3000
    with pytest.raises(ValueError):
        ec4_noes.cell_plan(891501, "B6r-B", "s3k", "cpu", smoke=False)
    assert len(ec4_noes.CELLS) == 8


def test_smoke_run_and_verify(tmp_path):
    ec4_noes.run(tmp_path, "s3k", "cpu", smoke=True)
    rep = ec4_noes.verify(tmp_path, "s3k", "cpu", smoke=True, orig_root=None)
    assert rep["cells"][0]["steps_completed"] > 0
    json.dumps(rep)


def test_run_rejects_reused_root(tmp_path):
    (tmp_path / "leftover").mkdir()
    with pytest.raises(FileExistsError):
        ec4_noes.run(tmp_path, "s3k", "cpu", smoke=True)


def _orig(tmp_path, steps, stop=1000, reason="early_stopped_plateau_1k"):
    d = tmp_path / "orig"
    d.mkdir()
    plan = {"seed": 891502, "arm": "B0-B", "early_stop_enabled": True, "early_stop_step": stop,
            "run_steps": 3000, "schedule_steps": 12000}
    import hashlib

    trace = "".join(json.dumps({"step": s, "x": s}) + "\n" for s in steps)
    report = {"stop_reason": reason, "steps_completed": stop, "plan": plan,
              "files": {"trace.jsonl": hashlib.sha256(trace.encode()).hexdigest()}}
    (d / "plan.json").write_text(json.dumps(plan))
    (d / "report.json").write_text(json.dumps(report))
    (d / "trace.jsonl").write_text(trace)
    return d


def test_prefix_parity_claims_only_complete_evidence(tmp_path):
    from slrn import ec4

    want = ec4.expected_trace_steps(1000, 3000, 1000, 12000)
    orig = _orig(tmp_path, want)
    new = tmp_path / "new.jsonl"
    rows = want + [1051, 1101]
    new.write_text("".join(json.dumps({"step": s, "x": s}) + "\n" for s in rows))
    ok = ec4_noes._prefix_parity(new, orig, 891502, "B0-B", True)
    assert ok["status"] == "identical" and ok["orig_rows"] == 40
    assert ec4_noes._prefix_parity(new, orig, 891502, "B0-B", False)["status"] == "incomplete"
    assert ec4_noes._prefix_parity(new, orig, 891503, "B0-B", True)["status"] == "incomplete"
    for keep in (0, 1, 39):
        short = tmp_path / f"short{keep}.jsonl"
        short.write_text("".join(json.dumps({"step": s, "x": s}) + "\n" for s in want[:keep]))
        assert ec4_noes._prefix_parity(short, orig, 891502, "B0-B", True)["status"] == "incomplete"
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps({"step": s, "x": s + (s == 501)}) + "\n" for s in rows))
    assert ec4_noes._prefix_parity(bad, orig, 891502, "B0-B", True)["status"] == "mismatch"


def test_prefix_parity_requires_bound_original_trace_and_plan(tmp_path):
    from slrn import ec4

    want = ec4.expected_trace_steps(1000, 3000, 1000, 12000)
    orig = _orig(tmp_path, want)
    new = tmp_path / "new.jsonl"
    new.write_text("".join(json.dumps({"step": s, "x": s + (s == 501)}) + "\n" for s in want))
    assert ec4_noes._prefix_parity(new, orig, 891502, "B0-B", True)["status"] == "mismatch"
    (orig / "trace.jsonl").write_text(new.read_text())  # stale hash: must not flip to identical
    assert ec4_noes._prefix_parity(new, orig, 891502, "B0-B", True)["status"] == "incomplete"
    (orig / "plan.json").unlink()
    assert ec4_noes._prefix_parity(new, orig, 891502, "B0-B", True)["status"] == "incomplete"
