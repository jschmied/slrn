import copy
import json

import numpy as np
import pytest
import torch

from slrn import rdj1b as j
from slrn import rdj1b_compare as comp
from slrn import rdj1b_fit as fit
from slrn import rdj1b_net as net
from slrn import rdj1b_program as program
from slrn import rdj1b_score as score


@pytest.fixture(scope="module")
def cell():
    torch.set_num_threads(1)
    return j.a.world.generate(j.SMOKE_SEED, 0)["rotation"]


def test_grids_and_pairing():
    assert len(net.LEARNED + net.STATIC) == 11 and len(net.BASES + net.LEARNED) == 15
    assert len(fit.NAMES) == len(set(fit.NAMES)) == 59
    assert all(v["matched"] for v in net.plan().values())
    assert score.interface()["eligible"] is False
    for w in (2, 4, 8):
        for i in range(4):
            seed = fit.seed_for(j.SMOKE_SEED, 256, w, i)
            a, b = [net.initialize(k, w, i, seed) for k in net.ENC]
            assert all(
                torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
            )
    for n in (4, 6, 10):
        for expand in (True, False):
            assert len(set(program.grammar(n, expand))) == 512
    assert program.grammar(10, False) == j.a.fit.grammar(False)


def test_one_complete_cell(cell):
    rows, unit = j.packets(cell, "256", False)
    before = rows.copy()
    checks = []

    def validate(api):
        checks.append(1)
        return score.validation(cell, unit, api)

    trials = fit.grid(rows, j.SMOKE_SEED, True, validate)
    assert np.array_equal(rows, before)
    assert len(checks) == sum(row["status"] == "ok" for v in trials.values() for row in v.values())
    for name, d in trials.items():
        assert len(d) == 4
        for i, row in d.items():
            if row["status"] == "ByteBudget":
                assert int(row["reason"]) > 16384
                continue
            assert row["status"] == "ok"
            assert row["state_bytes"] in (8, 16, 32, 64)
            assert row["bytes"] <= 16384
            blob = score.checked(row)
            spec, m = program.unpack(blob)
            assert program.dump(spec, m) == blob
            assert spec[-1] == int(i)
            if name == net.PRIMARY:
                assert not any(key.startswith(("net.", "head.")) for key in m)
                assert m["indices"].dtype == np.uint8
                same = program.unpack(score.checked(trials[net.GENERIC][i]))[1]
                for key in m:
                    if key.startswith(("enc.", "dec.")):
                        assert np.array_equal(m[key], same[key])
    for name in (net.PRIMARY, net.REFERENCE, net.GENERIC, "gru.8.joint"):
        row = trials[name]["3"]
        res = score.assess(cell, unit, row, False)
        assert len(res["panels"]) == 16 and res["frame_control"]["positive_max"] <= 1e-5
        assert res["panels"]["fresh/1"]["state_bytes"] == row["state_bytes"]
        with pytest.raises(ValueError, match="changed"):
            score.checked({**row, "sha256": "0"})
    assert trials["gru.8.joint"]["3"]["state_bytes"] == 64
    with pytest.raises(ValueError, match="snippets"):
        net.normalized(cell.rows)


def test_preflight_guards(tmp_path, monkeypatch):
    assert (j.SMOKE_SEED, j.FORMAL_SEED) == (891823, 891847)
    out = tmp_path / "unused"
    with pytest.raises(ValueError, match="smoke required"):
        j.run(out)
    with pytest.raises(ValueError, match="split drift"):
        j.replay(j.SMOKE_SEED, "wrong")
    with pytest.raises(ValueError, match="smoke arguments"):
        j.run(out, True, exposure_log=out)
    assert not out.exists()

    def abort(*_):
        raise ValueError("fixture failure")

    monkeypatch.setattr(j, "screen", abort)
    with pytest.raises(ValueError, match="fixture failure"):
        j.run(out, True)
    assert json.loads(out.read_bytes())["outcome"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="invalid smoke"):
        j.smoke_check(out, j.pins())
    with pytest.raises(ValueError, match="Stage B freeze"):
        j.close(tmp_path / "comparison", tmp_path / "missing-a", out)
    with pytest.raises(ValueError, match="new output"):
        j.run(out, True)


def test_freeze_check(tmp_path):
    path = tmp_path / "receipt"
    data = {b: {"trials": {"blind": "frozen"}, "scores": {}} for b in j.BUDGETS}
    side = j.sibling(path)
    j.fs.save(side, data)
    record = {"frozen_sha256": j.fs.sha(side)}
    data["256"]["scores"]["held"] = 0.3
    j.fs.save(side, data)
    assert j.verified_stage_b(path, record) == data
    data["1024"]["trials"]["x"] = 1
    j.fs.save(side, data)
    with pytest.raises(ValueError, match="freeze drift"):
        j.verified_stage_b(path, record)


def test_transfer_and_failure_accounting(cell, monkeypatch):
    rows, _ = j.packets(cell, "256", False)
    monkeypatch.setattr(fit, "SECONDS", 0)
    trial = fit.group(rows, "e1", 2, 0, net.HEADS, 2, True, None)
    assert all(row["status"] == "TimeoutError" for row in trial.values())
    logs = {
        name: {
            str(i): {"status": "ok", "dev": i + 1, "fit_s": i + 1, "bytes": 100} for i in range(4)
        }
        for name in fit.NAMES
    }
    logs[net.PRIMARY]["2"]["dev"] = 0
    for v in logs["raw.8.sparse"].values():
        v["dev"] = None
    logs["raw.8.sparse"]["0"] = fit.failure(TimeoutError(), 1)
    chosen, req = fit.choose({"one": logs, "two": copy.deepcopy(logs)})
    assert chosen["raw.8.sparse"] == 1
    assert chosen[net.PRIMARY] == 2 and chosen[net.GENERIC] == 0
    assert req[net.GENERIC] == req[net.REFERENCE] == [0, 2]


def test_gate_vetoes():
    def row(error, cost):
        return {
            "total_s": {"64": cost},
            "state_bytes": 8,
            "bytes": 100,
            "quality": {
                "pass": True,
                "panels": {"fresh/64": {"p95": error, "n": 128, "covered": 128}},
            },
        }

    logs = {
        "primary": row(0.01, 1),
        "e1": row(0.02, 1),
        "generic": row(0.009, 2),
        "external": row(0.02, 2),
    }
    assert comp.gates(logs)["pass_all"]
    for k in ("e1", "external", "generic"):
        z = copy.deepcopy(logs)
        z[k]["quality"]["panels"]["fresh/64"]["p95"] = None
        assert not comp.gates(z)["pass_all"]
    logs["primary"]["quality"]["panels"]["fresh/64"]["covered"] = 126
    assert not comp.gates(logs)["representation"]
    logs["generic"]["total_s"]["64"] = 1.99
    assert not comp.gates(logs)["runtime"]
    del logs["primary"]
    assert not comp.gates(logs)["pass_all"]
