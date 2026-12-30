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
