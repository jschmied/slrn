"""Frozen diagnostics on hand-built histories and simulated dispatch only."""

import json
from types import SimpleNamespace

import pytest
import torch

from data.manifests import Case
from data.synthetic import TIME, _events
from eval import at_h2t_endpoint as endpoint
from slrn import at_h2t_frozen as parent
from slrn import at_h2t_frozen_run as worker
from slrn.at_h2t import SEED, H2TModel
from slrn.train import file_hash


def _case(i, n, lag=160):
    t = 399 + i % 8
    others = [d for d in (128, 160, 192, 224) if d != lag]
    candidates = (lag, *others[: min(n, 3) - 1])
    other = (9,) if n == 4 else ()
    values = (255, 255 if i == 0 else i % 31, 12, 14)
    writes = {t - d: (TIME, values[j]) for j, d in enumerate((*candidates, *other))}
    sample = _events(512, writes, {t: t - lag}, "seen", candidates, other)
    return Case(f"{n}/{lag}/{i}", sample, source="seen", phase="screen")


@pytest.mark.parametrize(
    "family,perm,n", [("D0-L", "P1", 1), ("D1-L", "P1", 2), ("D1-L", "P2", 4), ("M0", "P1", 4)]
)
def test_endpoint(tmp_path, family, perm, n):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = H2TModel(family, perm).eval()
    cases = [_case(i, n) for i in range(2)]
    before = worker._state(model)
    path = tmp_path / "rows.jsonl"
    record = worker._measure(model, {(n, 160): cases}, path, lambda: None)
    assert record["state_sha256"] == before == worker._state(model)
    assert record["swap_collisions"] == record["candidate_collisions"] == int(n > 1)
    assert all(p.grad is None for p in model.parameters())
    result = json.loads(path.read_text())
    gradients = result["gradients"]
    expected = sum(float(p.detach().double().square().sum()) for p in model.parameters())
    assert sum(group["weight_l2"] ** 2 for group in gradients.values()) == pytest.approx(
        expected, rel=1e-5
    )
    assert gradients["head"]["grad_l2"] > 0
    for j in (0, 1):
        for layer in (
            ("key", "value", "W_out")
            if family == "M0"
            else ("key", "value", "W_gate", "W_read_a", "W_read_b")
        ):
            assert gradients[f"blocks.{j}.memory.{layer}"]["grad_l2"] > 0
    first, second = result["rows"]
    assert len(second["original"]) == len(second["edited"]) == 2
    assert second["pair_shift"] is not None
    if n > 1:
        assert first["collision"] and first["pair_shift"] is None
        assert first["read_delta_rms"] == [0, 0]
    if family == "M0":
        assert second["logit_delta_max"] < 1e-4
    else:
        assert second["logit_delta_max"] > 0
    # Compare against a separate original-only forward and pre-clip backward.
    samples = [c.sample for c in cases]
    fields = {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}
    logits = model(**fields)[0][[0, 1], [399, 400]]
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([255, 255]))
    loss.backward()
    assert result["nll"] == pytest.approx(float(loss.detach()))
    assert gradients["value"]["grad_l2"] == pytest.approx(float(model.value.weight.grad.norm()))


def test_margin():
    s = endpoint._scores(torch.tensor([4.0, 1.0, 3.0]), torch.tensor([2.0, 6.0, 1.0]), 0, 1)
    assert s["original_margin"] == 1 and s["original_margin_change"] == -5
    assert s["replacement_margin"] == -3 and s["replacement_margin_change"] == 7
    assert s["pair_shift"] == 7


def test_grid():
    cases = [_case(i, n, lag) for n, lag in parent.CELLS for i in range(32)]
    assert len(worker._grid(cases)) == 12
    with pytest.raises(ValueError, match="subset"):
        worker._grid(cases[:-1] + cases[:1])


def test_no_mutation(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1)

    def mutate(*args):
        with torch.no_grad():
            model.bias.add_(1)
        return {"rows": []}

    monkeypatch.setattr(worker, "batch", mutate)
    with pytest.raises(ValueError, match="state changed"):
        worker._measure(model, {(1, 128): [None]}, tmp_path / "raw", lambda: None)


def test_parent(tmp_path):
    ticket = {"charged_train_positions": 0}
    (tmp_path / "attempt.json").write_text(json.dumps(ticket))
    report = {
        "attempt": ticket,
        "passed": True,
        "cumulative_positions": 76_439_552,
        "matrix_report_sha256": parent.REPORT_SHA256,
        "updates": 0,
        "charged_train_positions": 0,
        "forward_positions": 1572864,
        "backward_sequences": 1536,
        "models": {},
    }

    def write(name, offset):
        path = tmp_path / f"{name}.jsonl"
        with path.open("w") as out:
            for n, d in parent.CELLS:
                for i in range(4):
                    rows = [
                        {
                            "case_id": f"{n}/{d}/{i}/{j + offset}",
                            "partner_lag": None if n == 1 else (160 if d == 128 else 128),
                            "collision": False,
                            "candidate_collision": False,
                            "original": [{}, {}],
                            "edited": [{}, {}],
                        }
                        for j in range(8)
                    ]
                    out.write(
                        json.dumps(
                            {"load": n, "lag": d, "rows": rows, "gradients": {"head": 1}, "nll": 4}
                        )
                        + "\n"
                    )
        report["models"][name] = {
            "sha256": file_hash(path),
            "histories": 384,
            "candidate_collisions": 0,
            "swap_collisions": 0,
        }

    for name in parent.MODELS:
        write(name, 0)
    parent.verify(tmp_path, report, ticket)
    with pytest.raises(ValueError, match="incomplete"):
        parent.verify(tmp_path, dict(report, updates=1), ticket)
    write("M0", 1)
    with pytest.raises(ValueError, match="unmatched"):
        parent.verify(tmp_path, report, ticket)
    (tmp_path / "M0.jsonl").write_text("")
    with pytest.raises(ValueError, match="mismatch"):
        parent.verify(tmp_path, report, ticket)


def test_guard(tmp_path, monkeypatch):
    matrix = tmp_path / "matrix"
    matrix.mkdir()
    args = SimpleNamespace(
        matrix_root=matrix, root=tmp_path / "out", dispatcher_id="test", remaining_seconds=120
    )
    with pytest.raises(TimeoutError):
        parent.dispatch(args)
    assert not args.root.exists()
    args.remaining_seconds = 999
    args.root = matrix / "out"
    with pytest.raises(ValueError, match="outside"):
        parent.dispatch(args)
    args.root = tmp_path / "out"

    class Hung:
        exitcode = None
        alive = True

        def start(self):
            pass

        def join(self, timeout):
            pass

        def is_alive(self):
            return self.alive

        def kill(self):
            self.alive = False

    child = Hung()
    monkeypatch.setattr(
        parent.multiprocessing,
        "get_context",
        lambda mode: SimpleNamespace(Process=lambda **kw: child),
    )
    with pytest.raises(TimeoutError, match="deadline"):
        parent.dispatch(args)
    assert not child.alive
    assert (args.root / "interrupted.json").exists() and not (args.root / "report.json").exists()
    assert json.loads((args.root / "attempt.json").read_text())["limit_s"] == 225
    with pytest.raises(FileExistsError):
        parent.dispatch(args)
