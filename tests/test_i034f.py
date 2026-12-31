"""I-034f. Only the smoke panel may be constructed here."""

import copy
import json

import numpy as np
import pytest
import torch

from slrn import i034f as f


@pytest.fixture(scope="module")
def panel():
    return f.e.build_panel(f.SMOKE_SEED, smoke=True)


@pytest.fixture(scope="module")
def model():
    return f.e.i034c.create_model(f.SMOKE_SEED, "11", "cpu").eval()


def test_mask_is_query_only_and_batch_major():
    block = np.array([[True, False], [False, True]])
    mask = f.head_mask(block, (0, 3)).reshape(2, 4, 3, 3)
    assert not mask[:, :, 1:].any() and not mask[:, :, :, 0].any()
    assert not mask[:, 1:3].any()
    for i in (0, 3):
        assert np.array_equal(mask[:, i, 0, 1:], block)
    jobs = dict(f.schedules())
    assert len(jobs) == 19
    assert jobs["L1_keep1"] == ((0, 2, 3), ())
    assert jobs["L2_block2"] == ((), (2,))


def test_capture_and_injection(panel, model):
    inputs, _, slots = f.batch(panel, "M0", True)
    block = np.stack([f.e.option_block("target_query", row) for row in slots])
    h = []
    hook = model.layers[1]["ln2"].register_forward_pre_hook(
        lambda m, args: h.append(args[0][:, 0].detach().numpy().copy())
    )
    with torch.no_grad():
        ref = model(*(torch.as_tensor(a) for a in inputs)).numpy()
    hook.remove()
    plain = f.replay(model, inputs)
    assert np.allclose(plain["states"][1], h[0], atol=1e-6, rtol=0)
    assert np.allclose(plain["z"], ref, atol=1e-6, rtol=0)
    for name in ("L1", "L2", "L2_block2", "L1_keep3"):
        schedule = dict(f.schedules())[name]
        observed = []

        def check(module, args, kwargs, output, observed=observed):
            observed.append(kwargs["attn_mask"])

        hooks = [
            layer["attn"].register_forward_hook(check, with_kwargs=True) for layer in model.layers
        ]
        z = f.replay(model, inputs, block, schedule)["z"]
        for hook in hooks:
            hook.remove()
        for heads, mask in zip(schedule, observed, strict=True):
            if heads:
                assert torch.equal(mask, f.head_mask(block, heads))
            else:
                assert mask is None
        assert not np.array_equal(z, ref)
    assert np.array_equal(f.replay(model, inputs)["z"], plain["z"])


def test_smoke_battery(panel, model):
    cell = f.evaluate(model, panel)
    json.dumps(cell, allow_nan=False)
    assert cell["parity_max"] < 1e-6
    for v in cell["views"].values():
        assert v["screen"]["hypothesis"] == f.UNRESOLVED
        assert set(v["B1c"]) == set(f.POINTS)
        assert len(v["B1d"]["pairs"]) == 4
        for cond in ("W3", "W0"):
            assert len(v[cond]["contrasts"]) in (38, 40)
            assert v[cond]["contrasts"]["words_both"]["label"] == f.UNRESOLVED
    for role in cell["B1e"]["M0|common"].values():
        assert np.allclose(role["line_total"], np.array(role["line"]) * 7)
    assert len(cell["views"]["20"]["B1f"]["W3"]["per_pair"]) == 4


def test_replay_drift_rejected(panel, model, monkeypatch):
    inputs, _, _ = f.batch(panel, "M7")
    real = f.e.replay

    def changed(*args, **kwargs):
        z, att, states = real(*args, **kwargs)
        return z + 0.01, att, states

    monkeypatch.setattr(f.e, "replay", changed)
    with pytest.raises(ValueError, match="unmasked parity"):
        f.replay(model, inputs)


def test_fingerprints(panel):
    fps = f.panel_fingerprints(panel, set())
    assert fps and fps == sorted(set(fps))
    with pytest.raises(ValueError, match="historical"):
        f.panel_fingerprints(panel, {fps[0]})
    with pytest.raises(ValueError, match="shared"):
        f.panel_fingerprints({"contexts": panel["contexts"] * 2}, set())


def test_probes_exclude_both_sides_all_orders():
    y = np.arange(32) % 8
    x = np.repeat(np.eye(8)[y, None, :], 8, axis=1)
    assert f.probe(x, x, y)["accuracy"] == 1
    assert f.probe(x, np.roll(x, 1, axis=-1), y)["accuracy"] == 0
    # A memorizer cannot learn the singleton's class from its other seven rows.
    assert f.probe(x[:8], x[:8], y[:8])["unseen_target_pairs"] == list(range(8))
    assert f.probe(x[:8], x[:8], y[:8])["accuracy"] == 0


def test_copy_pair_weighting_and_abstention(monkeypatch):
    class Side:
        target = 2
        observations = ((0, (1, 2), 1), (1, (2, 3), 1), (0, (4, 2), 2))

    monkeypatch.setattr(
        f.e.probe, "_anchors", lambda ep: {0: (1, None), 1: (3, None), 2: (2, None)}
    )
    assert f.endpoints(Side()) == {"word": {1}, "anchor": {1, 3}, "either": {1, 3}, "overlap": {1}}
    p = {"contexts": [{"sides": [Side(), Side()]} for _ in range(3)]}
    preds = np.array([[[1, 8], [2, 8]], [[4, 4], [4, 4]], [[8, 8], [8, 2]]])
    r = f.copy_summary(p, np.eye(9)[preds])
    assert r["either"]["n"] == 2
    assert r["either"]["excess"] == pytest.approx(0.5 - 2 / 7)
    assert r["pairs"][0][1]["abstain"] == 2
    assert r["pairs"][0][0]["either"]["hits"] == 1


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], f.UNRESOLVED),
        ([0.0] * 15, f.UNRESOLVED),
        ([0.0] * 16, "EQUIVALENT"),
        ([0.20] * 20, "ABOVE"),
        ([-0.4] * 20, f.UNRESOLVED),
        ([-0.75, 0.75] * 16, f.UNRESOLVED),
        ([0.15] * 16, f.UNRESOLVED),
    ],
)
def test_copy_gate(values, expected):
    assert f.copy_interval(values)["label"] == expected


def test_interaction():
    red = {
        f"x|{k}": {"both_per_pair": v}
        for k, v in zip(
            ("None", "words_both", "fill", "joint"), ([0, 1], [1, 1], [0.5, 0], [1, 1]), strict=True
        )
    }
    assert f.interaction(red, "x") == {"per_pair": [-0.5, 1.0], "delta": 0.5}


def view_fixture():
    def contrast(gain):
        return {
            "rescues": gain,
            "harms": 0,
            "delta": gain,
            "label": "ASSOCIATED" if gain >= 8 else "MIXED",
        }

    def group(w3):
        return {
            "both": 0 if w3 else 32,
            "contrasts": {
                f"{kind}_{name}": contrast(32 if w3 and kind == "words" and 1 in layers[1] else 0)
                for name, layers in f.schedules()
                for kind in ("control", "words")
            },
        }

    return {
        "W3": group(True),
        "W0": group(False),
        "B1c": {
            p: {"W0_W0": {"accuracy": 1.0}, "W3_W3": {"accuracy": float(p == "block1")}}
            for p in f.POINTS
        },
        "B1d": {"either": {"label": "ABOVE"}},
    }


def test_only_calibrated_layer2_with_quiet_controls():
    v = view_fixture()
    assert f.hypothesis(v)["hypothesis"] == "SPARSEMAX"
    v["B1d"]["either"]["label"] = "EQUIVALENT"
    assert f.hypothesis(v)["hypothesis"] == "GATE_65"
    v["B1d"]["either"]["label"] = f.UNRESOLVED
    assert f.hypothesis(v)["hypothesis"] == f.UNRESOLVED
    for key in ("words_L1", "control_L2", "control_L2_keep1", "words_L2_keep1"):
        v = view_fixture()
        v["W3"]["contrasts"][key] = v["W3"]["contrasts"]["words_L2"]
        assert f.hypothesis(v)["hypothesis"] == f.UNRESOLVED
    for key in ("block1", "attention2", "block2"):
        v = view_fixture()
        v["B1c"][key]["W0_W0"]["accuracy"] = 0.6
        assert f.hypothesis(v)["hypothesis"] == f.UNRESOLVED


def test_consensus_primary_only():
    screen = f.hypothesis(view_fixture())
    cell = {
        "views": {k: {"screen": dict(screen), "B1f": {"W3": {"delta": 0}}} for k in ("13", "20")}
    }
    cells = {f"{sd}/100000": copy.deepcopy(cell) for sd in f.e.SEEDS}
    cells["891691/1"] = {}
    assert f.decide(cells) == "SPARSEMAX"
    v = cells["891692/100000"]["views"]["20"]
    v["B1f"]["W3"]["delta"] = -8
    assert f.decide(cells) == f.UNRESOLVED
    v["B1f"]["W3"]["delta"] = 0
    v["screen"]["hypothesis"] = "GATE_65"
    assert f.decide(cells) == f.UNRESOLVED


def test_pin_history_and_shape(tmp_path, monkeypatch):
    file = tmp_path / "fps.json"
    monkeypatch.setattr(f, "E_FINGERPRINTS", file)
    monkeypatch.setattr(f.e, "pinned_fingerprints", lambda: {"older"})
    fps = [f"{i:064x}" for i in range(864)]
    obj = {
        "seed": f.e.PANEL_SEED,
        "source": "slrn/i034e.py@e1523c3 build_panel+visible_fp",
        "fingerprints": fps,
    }
    file.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="digest"):
        f.historical_inputs()
    monkeypatch.setattr(f, "E_SHA", f.e._sha(file))
    assert f.historical_inputs() == set(fps) | {"older"}
    fps[-1] = fps[0]
    file.write_text(json.dumps(obj))
    monkeypatch.setattr(f, "E_SHA", f.e._sha(file))
    with pytest.raises(ValueError, match="invalid I-034e"):
        f.historical_inputs()


def test_exposure_lock_reservation_and_existing_output(tmp_path):
    log, out = tmp_path / "ledger", tmp_path / "study"
    log.write_text(f"{f.PANEL_SEED}1 RESERVED\n{f.SMOKE_SEED} RESERVED\n")
    with pytest.raises(ValueError, match="not reserved"):
        f.reserve_output(out, log)
    assert not out.exists()
    log.write_text(f"{f.PANEL_SEED} RESERVED")
    out.write_text("existing")
    with pytest.raises(FileExistsError):
        f.reserve_output(out, log)
    assert out.read_text() == "existing" and "DRAWN" not in log.read_text()


def fake_inputs(tmp_path, monkeypatch, model):
    path = tmp_path / "fixture.pt"
    torch.save(model.state_dict(), path)
    digest = f.e._sha(path)
    monkeypatch.setattr(
        f.e,
        "pinned_paths",
        lambda: {(sd, st): (path, digest) for sd in f.e.SEEDS for st in f.e.STEPS},
    )
    monkeypatch.setattr(f, "historical_inputs", set)
    return path


def test_preflight_then_durable_failure_no_retry(tmp_path, monkeypatch, model):
    path = fake_inputs(tmp_path, monkeypatch, model)
    log = tmp_path / "ledger"
    log.write_text(f"{f.PANEL_SEED} RESERVED\n")
    out = tmp_path / "out"

    def fail(seed, *, smoke):
        assert not smoke and seed == f.PANEL_SEED
        assert out.exists() and log.read_text().count("DRAWN") == 1
        raise RuntimeError("interrupted")

    monkeypatch.setattr(f.e, "build_panel", fail)
    data = path.read_bytes()
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed checkpoint"):
        f.run(out, exposure_log=log)
    assert not out.exists() and "DRAWN" not in log.read_text()
    path.write_bytes(data)
    with pytest.raises(RuntimeError, match="interrupted"):
        f.run(out, exposure_log=log)
    with pytest.raises(ValueError, match="already drawn"):
        f.run(tmp_path / "retry", exposure_log=log)
    assert not (tmp_path / "retry").exists()


def test_smoke_run_all_cells_no_decision(tmp_path, monkeypatch, model, panel):
    fake_inputs(tmp_path, monkeypatch, model)

    def builder(seed, *, smoke):
        assert smoke and seed == f.SMOKE_SEED
        return panel

    monkeypatch.setattr(f.e, "build_panel", builder)
    monkeypatch.setattr(f, "evaluate", lambda model, panel: {"parity_max": 0.0})
    out = tmp_path / "report"
    r = f.run(out, smoke=True)
    assert json.loads(out.read_text()) == r
    assert r["complete"] and r["mode"] == "smoke"
    assert len(r["cells"]) == 24 and r["hypothesis"] == f.UNRESOLVED
    with pytest.raises(ValueError, match="fresh output"):
        f.run(out, smoke=True)


def test_invalid_report_preserves_last_good_cell(tmp_path):
    out = tmp_path / "report"
    f.write_report(out, {"complete": False, "cells": {"a": 1}})
    with pytest.raises(ValueError):
        f.write_report(out, {"complete": True, "cells": {"b": float("nan")}})
    assert json.loads(out.read_text()) == {"complete": False, "cells": {"a": 1}}


@pytest.mark.skipif(
    not f.e.RUN.exists() or not f.E_FINGERPRINTS.exists(),
    reason="GB10 historical inputs and checkpoints required",
)
def test_real_checkpoint_smoke_only(panel):
    history = f.historical_inputs()
    assert f.panel_fingerprints(panel, history)
    paths = f.e.pinned_paths()
    for sd in f.e.SEEDS:
        model = f.e.load_model(paths[sd, f.e.PRIMARY][0])
        assert f.evaluate(model, panel)["parity_max"] < f.e.PARITY_TOL
