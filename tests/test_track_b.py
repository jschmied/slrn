"""Disposable CPU fixtures only. No scored stage-1 stream or accelerator."""

import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from data import track_b as data
from data.oracles import dictionary_oracle
from data.synthetic import QUERY, WRITE
from eval import track_b as scoring
from slrn import track_b_run as runner
from slrn.track_b import Reader


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    prior = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(65)
        yield
    torch.use_deterministic_algorithms(prior)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision(precision)


def test_bank_replay_and_edits():
    a = data.generate(13, 80)
    b = data.generate(14, 32)
    assert data.audit_splits(a, b) == 80 + 4 * 32
    assert runner.fingerprint(a) == runner.fingerprint(data.generate(13, 80))
    with pytest.raises(ValueError, match="repeated bank"):
        data.audit_splits(b, b)
    # Check every possible direct request with the existing A-K oracle.
    for i, bank in enumerate(data.facts(b)):
        events = {
            "kind": torch.tensor([WRITE] * 24 + [QUERY] * 24),
            "key": torch.tensor(b["order"][i].tolist() + list(range(24))),
            "value": torch.tensor(b["values"][i].tolist() + [0] * 24),
            "lag": torch.zeros(48, dtype=torch.long),
        }
        np.testing.assert_array_equal(dictionary_oracle(events)[24:], bank)
    base = data.labels(b)
    twins = data.edits(b)
    for twin in twins.values():
        np.testing.assert_array_equal(twin["prompts"], b["prompts"])
        assert ((twin["values"] != b["values"]).sum(1) == 1).all()
    assert (data.labels(twins["first"])["y"] != base["y"]).all()
    orig = base["targets"][:, 3]
    assert (data.labels(twins["second"])["targets"][:, 3] != orig).all()
    np.testing.assert_array_equal(data.labels(twins["unused"])["targets"][:, 3], orig)
    b["slots"][0] = 0
    with pytest.raises(ValueError, match="invalid bank"):
        data.audit(b)


def test_memory_gradients_and_query_isolation():
    model = Reader()
    assert sum(p.numel() for p in model.parameters()) == 6376
    runner.parity(model, "cpu")
    b = scoring.tensors(data.generate(17, 12), "cpu")
    memory = model.store(b["order"], b["values"])
    assert memory.shape == (12, 32, 16) and memory.dtype == torch.float32
    torch.testing.assert_close(memory, model.store(b["order"].flip(1), b["values"].flip(1)))
    calls = []

    def record(module, args, output):
        calls.append(tuple(output.shape))

    model.input.register_forward_hook(record)

    def forward(cut):
        return model(memory, b["prompts"], b["slots"], b["second"], cut=cut)

    original = forward(False)
    control = forward(True)
    assert calls == [(12, 4, 32), (12, 32)] * 2
    torch.testing.assert_close(original[:, :3], control[:, :3])
    assert not torch.equal(original[:, 3], control[:, 3])
    for key in ("slots", "prompts"):
        b[key] = b[key].roll(1, 1)
    torch.testing.assert_close(original, forward(False))
    b["prompts"][b["slots"] != 3] = 0
    torch.testing.assert_close(original[:, 3], forward(False)[:, 3])
    for cut in (False, True):
        model.zero_grad()
        memory = model.store(b["order"], b["values"])
        forward(cut).square().sum().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in model.parameters()
        )


def test_overfit_disposable_cpu_bank():
    model = Reader()
    a = data.generate(21, 8)
    d = scoring.tensors(a, "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    gold = torch.tensor(data.labels(a)["targets"])
    for _ in range(100):
        optimizer.zero_grad()
        logits = model(
            model.store(d["order"], d["values"]), d["prompts"], d["slots"], d["second"], cut=False
        )
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), gold.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert (logits.argmax(-1) == gold).all()


@pytest.mark.parametrize("cut", [False, True])
def test_counterfactual_path_and_recount(cut):
    test = data.generate(83, 128)
    model = Reader().eval()
    raw = scoring.replay(model, test, cut, 81)
    m = scoring.summarize(test, raw, cut)
    assert m["groups"]["fixed"]["n"] + m["groups"]["nonfixed"]["n"] == 128
    assert m["base"] == m["gap"]
    assert m["edits"]["first_changed"]["n"] < 128
    assert m["stability"]["1"]["flips"] == 0
    h = scoring.tensors(test, "cpu")
    key = torch.tensor(data.canonical(test)[:, 3])
    bank = model.store(h["order"], h["values"])
    twin = model.store(h["order"], torch.tensor(data.edits(test)["first"]["values"]))
    h0, _, original = model.first(bank, key)
    _, _, alternate = model.first(twin, key)
    # Original residual, original bank, twin address. Neither a full state nor bank swap.
    q = model.address(h0 if cut else alternate, h["second"])
    expected = model.decode(model.step(original, model.read(bank, q)))
    torch.testing.assert_close(torch.from_numpy(raw["swap"]), expected)
    if cut:
        assert m["edits"]["forward"]["hits"] == m["edits"]["reverse"]["hits"] == 0
        raw["swap"][0, 0] += 1
        with pytest.raises(ValueError, match="cut isolation"):
            scoring.summarize(test, raw, True)
    else:
        assert not np.array_equal(raw["swap"], raw["same"])
        assert m["align1"] == m["used_align1"]
    raw["gap"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="gap"):
        scoring.summarize(test, raw, cut)


def test_decision_controls_and_denominators():
    assert not scoring.hit(np.zeros((1, 8)), np.array([0])).any()
    assert (
        scoring.ratio(np.array([True, False, True]), np.array([False, True, True]))["rate"] == 0.5
    )
    i = scoring.paired_interval(np.ones(9, dtype=np.int8), 1)
    assert i == {"delta": 1, "lo": 1, "hi": 1}
    t = data.generate(80, 48)
    sample = scoring.summarize(t, scoring.replay(Reader(), t, False, 13), False)
    for mode in ("zero", "shuffle"):
        for score in sample[mode].values():
            score["accuracy"] = 0.15
    for score in sample["base"].values():
        score["accuracy"] = 1
    sample["cut"]["two"]["accuracy"] = 0.8
    for name in ("first_changed", "forward", "reverse"):
        sample["edits"][name]["rate"] = 0.75
    sample["edits"]["unused_flip"]["rate"] = 0.05
    metrics = {"B0": sample, "B0-cut": deepcopy(sample)}
    assert scoring.decide(metrics, i)["verdict"] == "screen_pass"
    assert scoring.decide(metrics, dict(i, lo=0))["verdict"] == "screen_miss"
    sample["edits"]["reverse"]["rate"] = 0.69
    assert scoring.decide(metrics, i)["verdict"] == "screen_miss"
    metrics["B0-cut"]["shuffle"]["xor"]["accuracy"] = 0.151
    assert scoring.decide(metrics, i)["verdict"] == "invalid"


def test_runner_smoke_and_seals(tmp_path):
    p = tmp_path / "smoke"
    with pytest.raises(ValueError, match="source mismatch"):
        runner.run(p, "smoke", "bad")
    digest = runner.run(p, "smoke", runner.pin())
    assert runner.verify(p, digest)["verdict"] == "diagnostic_only"
    with pytest.raises(FileExistsError):
        runner.run(p, "smoke", runner.pin())
    with pytest.raises(ValueError, match="unsealed"):
        runner.verify(p, "0" * 64)
    with (p / "B0-replay.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="sealed file mismatch"):
        runner.verify(p, digest)


def test_preseal_mutation_stops(tmp_path, monkeypatch):
    p = tmp_path / "altered"
    original = runner.disk_scores

    def tamper(out, plan):
        with (out / "B0-weights.npz").open("ab") as f:
            f.write(b"changed")
        return original(out, plan)

    monkeypatch.setattr(runner, "disk_scores", tamper)
    with pytest.raises(ValueError, match="artifact drift"):
        runner.run(p, "smoke", runner.pin())
    assert not (p / "report.json").exists()
    assert "artifact drift" in json.loads((p / "interrupted.json").read_text())["error"]


def test_registered_replication_streams():
    original = runner.protocol("screen")
    for replica, base in ((None, 508200), (1, 508300), (2, 508400)):
        p = runner.protocol("screen", replica)
        assert p == dict(
            original,
            replication=replica,
            seeds={
                "init": base,
                "train": base + 1,
                "test": base + 2,
                "noise": base + 3,
                "draws": base + 4,
            },
        )
    for mode, replica in (
        ("probe", 1),
        ("smoke", 2),
        ("screen", 0),
        ("screen", 3),
        ("screen", True),
    ):
        with pytest.raises(ValueError, match="unregistered"):
            runner.protocol(mode, replica)


@pytest.mark.parametrize("replica", [1, 2])
def test_replication_cli_and_initials(tmp_path, monkeypatch, replica):
    # Exercise run/verify on disposable CPU streams with no scored examples.
    import sys

    registered = runner.protocol

    def tiny(mode, replication=None):
        p = registered(mode, replication)
        assert mode == "screen"
        p.update(device="cpu", batch=8, count=64, steps=4)
        p["seeds"] = {k: v - 500000 for k, v in p["seeds"].items()}
        return p

    monkeypatch.setattr(runner, "protocol", tiny)
    out = tmp_path / "pair"
    args = ["track_b_run", "screen", "--out", str(out), "--replication", str(replica)]
    monkeypatch.setattr(sys, "argv", args + ["--source-sha256", runner.pin()])
    runner.main()
    report = json.loads((out / "report.json").read_text())
    manifest = json.loads((out / "plan.json").read_text())
    assert report["replication"] == manifest["protocol"]["replication"] == replica
    assert manifest["protocol"] == tiny("screen", replica)
    for arm in runner.ARMS:
        name = f"{arm}-initial.npz"
        assert report["files"][name] == runner.sha(out / name)
        assert (
            runner.fingerprint(runner.state(runner.restore(out / name, "cpu")))
            == manifest["initial"]
        )
    digest = runner.sha(out / "report.json")
    assert runner.verify(out, digest) == report
    args[1] = "verify"
    monkeypatch.setattr(sys, "argv", args + ["--report-sha256", digest])
    runner.main()
    with pytest.raises(ValueError, match="unexpected replication"):
        runner.verify(out, digest, replication=3 - replica)

    # Re-sealing a changed start still fails the paired tensor check.
    name = "B0-cut-initial.npz"
    weights = runner.load(out / name)
    weights["symbol"][0, 0] += 1
    np.savez(out / name, **weights)
    with pytest.raises(ValueError, match="sealed file mismatch"):
        runner.verify(out, digest)
    report["files"][name] = runner.sha(out / name)
    runner.write(out / "report.json", report)
    with pytest.raises(ValueError, match="initial weights differ"):
        runner.verify(out, runner.sha(out / "report.json"))
