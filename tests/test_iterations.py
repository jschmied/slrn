import math

import numpy as np
import pytest
import torch

from data.iterations import ALLOCATION, TOKENS, codebook, panel, streams
from eval.iterations import bootstrap, gate, panel_metrics
from slrn.dihedral import restricted
from slrn.iterations import ARMS, LEARNED, Iteration, initial, paired_features
from slrn.iterations_fit import inputs, predict, project, restore, work_audit
from slrn.iterations_run import (
    arrays,
    choose,
    configure,
    digest,
    manifest,
    pin,
    protocol,
    read,
    run,
    sha,
    verify,
    write,
)


@pytest.fixture(scope="module")
def fixture():
    configure("cpu")
    plan = protocol("smoke")
    return plan, streams(plan), initial(plan["seed"])


def test_batches_and_coverage(fixture):
    plan, data, _ = fixture
    assert manifest(data) == manifest(streams(plan))
    assert len(data[2]) == 21
    for p in data[1]:
        assert p["k"].sum() == 288
        for d, count in enumerate(ALLOCATION):
            assert np.bincount(p["k"][p["depth"] == d], minlength=3).tolist() == list(count)
    assert np.array(manifest(data)["u4_full_stream_tokens"])[2:, :6].sum() == 0
    for name, p in data[2].items():
        d, kind = name.split("-")
        path = p["path"]
        assert np.all(path[:, int(d) :] == path[:, int(d), None])
        if kind != "ordinary":
            l, r = np.split(p["target"], 2)
            assert np.all((l == r) == (kind == "irrelevant"))
            assert np.array_equal(*np.split(path, 2))


def test_duplicate_banks():
    seen = set()
    book = codebook(834100)
    panel(np.random.default_rng(42), book, seen, [2, 1])
    with pytest.raises(ValueError, match="duplicate"):
        panel(np.random.default_rng(42), book, seen, [1, 0])


def exact(book):
    # A rotation of the xy plane and a half-turn about the x axis.
    coords = torch.zeros(8, 4)
    for i in range(8):
        theta = math.pi * (i // 2) / 4
        if i % 2:
            coords[i, 1] = -math.pi * math.sin(theta)
            coords[i, 2] = math.pi * math.cos(theta)
        else:
            coords[i, 0] = 2 * theta
    orbit = restricted(coords) @ torch.tensor([0.3, 0.6, 0.4, 0.0])
    v = orbit.repeat(1, 4)
    return {
        "value": v[np.argsort(book["start"])].atanh(),
        "head": v[np.argsort(book["label"])],
        "raw": coords[TOKENS[np.argsort(book["token"])]][None, :, None, :].repeat(1, 1, 4, 1),
    }


@pytest.mark.parametrize("arm", ["S", LEARNED])
@torch.no_grad()
def test_constructed_actions_and_stops(fixture, arm):
    plan, (book, _, panels), _ = fixture
    weights = exact(book)
    if arm == LEARNED:
        weights["address"] = torch.eye(16, 32)
    model = Iteration(arm, weights)
    out, _ = predict(model, panels, plan)
    for name, p in panels.items():
        d = int(name.split("-")[0])
        z = out[f"{name}.{d}"]
        np.testing.assert_array_equal(z.argmax(1), p["target"])
        np.testing.assert_allclose(z, out[name + ".8"], atol=2e-5)
        if arm == LEARNED:
            a = out[name + ".cursor"]
            np.testing.assert_allclose(a[:, :, 16], 1, atol=1e-6)
            np.testing.assert_array_equal(a[:, :, :16].argmax(2), p["path"][:, 1:])
            assert a[:, :, 17].max() < 1e-5


@pytest.mark.parametrize("arm", ARMS)
def test_batch_order_and_snapshot(fixture, arm):
    _, (_, _, panels), starts = fixture
    model = Iteration(arm, starts[arm])
    x = inputs(panels["4-last"], "cpu")
    snap = model.prepare(*x, model.tables())
    saved = [None if v is None else v.detach().clone() for v in snap]
    k = 2 if arm == "F" else 4
    z = model.read(snap, k)
    z.sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(snap, saved, strict=True) if a is not None)
    alone = model(x[0][0:1].flip(1), x[1][0:1], x[2][0:1], k)
    torch.testing.assert_close(alone, z[:1], rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(model.read(snap, k), z, atol=0, rtol=0)


def test_graph_link_exchange():
    # Selected paths 0-1-2-3 and 4-5-6-7. Keys 2 and 6 agree, 3 and 7 differ.
    s = torch.tensor([[1, 2, 3, 8, 5, 6, 7, 9, 8, 9, 11, 12, 0, 14, 15, 4]])
    twin = s.clone()
    twin[:, [1, 5]] = s[:, [5, 1]]
    t = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 5, 6, 6, 1, 2, 3, 1, 2, 3]])
    assert torch.equal(t.gather(1, s), t.gather(1, twin))

    def selected(links):
        return paired_features(links, t, torch.tensor([0]), torch.eye(7)).reshape(4, 7).argmax(1)

    assert selected(s).tolist() == [1, 2, 3, 4]
    assert selected(twin).tolist() == [1, 2, 3, 5]


def test_common_starts_and_graph_factorization(fixture):
    _, (_, _, panels), starts = fixture
    x = inputs(panels["4-order"], "cpu")

    def out(a, k):
        return Iteration(a, starts[a])(*x, k)

    torch.testing.assert_close(out("U2", 4), out("G", 4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out("U2", 2), out("F", 2), atol=1e-5, rtol=1e-5)
    assert torch.equal(starts["U4"]["raw"][:2], starts["U2"]["raw"])
    assert torch.equal(starts["S"]["raw"], starts[LEARNED]["raw"])


def test_ties_and_thresholds():
    z = np.eye(8, dtype=np.float32)[:4]
    z[1, 2] = 1
    m, h, _ = panel_metrics(z, np.arange(4), True)
    assert m["ties"] == 1 and h.tolist() == [True, False]
    metrics = {
        "S": {"3-order.3": {"accuracy": 0.95}, "7-last.7": {"accuracy": 0}},
        "G": {"2-last.4": {"accuracy": 0}},
    }
    assert gate(metrics, 10)["functional_pass"] and not gate(metrics, 10)["g_qualified"]
    assert not gate(metrics, 11)["functional_pass"]
    metrics["S"]["3-order.3"]["accuracy"] = 0.94999
    assert not gate(metrics, 0)["functional_pass"]
    assert bootstrap(h, h, 77, 102)["lo_pp"] == 0


def test_work_and_cutoff():
    work = work_audit(ARMS)
    for arm in set(ARMS) - {LEARNED}:
        assert work[arm]["read_flops_8_examples"] == 58368
    assert sum(v["train_calls_per_batch"] for v in work.values()) * 1250 == 2160000
    stats = {a: {"total_s": 1.0, "fit_s": 0.5, "samples": [0.01] * 10} for a in ARMS}
    bound = 120 - 6 * 0.01 * 1238
    assert project(stats, bound, 12)["include_f"]
    assert not project(stats, bound + 0.001, 12)["include_f"]
    stats["U2"]["samples"][0] = float("nan")
    with pytest.raises(ValueError, match="samples"):
        project(stats, bound, 12)


def test_probe_binding():
    stats = {a: {"total_s": 1.0, "fit_s": 0.5, "samples": [0.01] * 10} for a in ARMS}
    p = protocol("probe")
    receipt = {
        "plan": {
            "hardware": "NVIDIA GB10",
            "protocol": p,
            "source": pin(),
            "probe": None,
            "protocol_sha256": digest(p),
            "arms": list(ARMS),
        },
        "projection": project(stats, 60.0, 12),
        "measurements": {"stats": stats, "through_recount_s": 60.0},
    }
    receipt["report"] = {
        "files": {k + ".json": digest(v) for k, v in receipt.items()},
        "mode": "probe",
        "verdict": "timing_only",
    }
    sha256 = digest(receipt["report"])
    assert "F" not in choose(protocol("screen"), receipt, sha256)
    receipt["projection"]["include_f"] = True
    with pytest.raises(ValueError, match="seal"):
        choose(protocol("screen"), receipt, sha256)
    with pytest.raises(ValueError, match="required"):
        choose(protocol("screen"), None, None)


def test_seals_and_cpu_replay(tmp_path, fixture):
    out = tmp_path / "smoke"
    with pytest.raises(ValueError, match="source mismatch"):
        run(out, "smoke", "bad")
    report = run(out, "smoke", pin())
    assert verify(out, report)["verdict"] == "smoke_only"
    plan, (_, _, panels), _ = fixture
    for arm in ARMS:
        model = restore(arm, arrays(out / f"{arm}-final.npz"), "cpu")
        saved = arrays(out / f"{arm}-test.npz")
        replay, _ = predict(model, panels, plan)
        assert replay.keys() == saved.keys()
        for key in replay:
            np.testing.assert_array_equal(replay[key], saved[key])
    with pytest.raises(FileExistsError):
        run(out, "smoke", pin())
    scores = read(out / "scores.json")
    scores["gates"]["regressions"] += 1
    write(out / "scores.json", scores)
    with pytest.raises(ValueError, match="seal"):
        verify(out, report)
    changed = read(out / "report.json")
    changed["files"]["scores.json"] = sha(out / "scores.json")
    write(out / "report.json", changed)
    with pytest.raises(ValueError, match="recount"):
        verify(out, sha(out / "report.json"))


def test_fixture_only_probe_to_screen(tmp_path, monkeypatch):
    from slrn import iterations_run as runner

    def fixture_protocol(mode):
        return {**protocol("smoke"), "mode": mode, "seed": 834101 if mode == "probe" else 834102}

    monkeypatch.setattr(runner, "protocol", fixture_protocol)
    probe = tmp_path / "probe-fixture"
    screen = tmp_path / "screen-fixture"
    with pytest.raises(ValueError, match="required"):
        run(screen, "screen", pin())
    probe_sha = run(probe, "probe", pin())
    with pytest.raises(ValueError, match="seal"):
        run(screen, "screen", pin(), probe, "bad")
    digest_screen = run(screen, "screen", pin(), probe, probe_sha)
    assert verify(screen, digest_screen, probe_sha)["mode"] == "screen"
    with pytest.raises(ValueError, match="required"):
        verify(screen, digest_screen, "bad")
    stored = read(screen / "plan.json")
    assert ("F" in stored["arms"]) == read(probe / "projection.json")["include_f"]
    assert stored["probe"]["report"] == read(probe / "report.json")
    predictions = runner.replay(screen, digest_screen)["diagnostic_only"]
    assert all(v["max_abs_logit"] == 0 for v in predictions.values())
