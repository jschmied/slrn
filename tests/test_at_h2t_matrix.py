"""One tiny hand-built matrix with simulated CUDA, fit and device preflight."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from data import at_h2t, at_shift, synthetic
from eval import at_h2t_screen, at_shift_screen
from slrn import at_h2t_matrix as parent
from slrn import at_h2t_run as worker
from slrn.train import file_hash


def _draw(n, *, seed, split, target_offset):
    assert split in ("near", "seen")
    others = [d for d in synthetic.OFFSETS[split] if d != target_offset]
    candidates = [target_offset, *others[: min(n, 3) - 1]]
    ages = list(range(256, 256 + n - len(candidates)))
    writes = {384 - d: (synthetic.TIME, 255 - i) for i, d in enumerate(candidates)}
    writes.update({384 - d: (synthetic.TIME, 19) for d in ages})
    return synthetic._events(512, writes, {384: 384 - target_offset}, split, candidates, ages)


class Probe(torch.nn.Module):
    def __init__(self, name, counts, mode):
        super().__init__()
        self.name, self.counts, self.mode = name, counts, mode
        self.bias = torch.nn.Parameter(torch.zeros(256))

    def forward(self, kind, key, value, lag, *, memory_off):
        assert not self.training and not torch.is_grad_enabled()
        self.counts[self.name, memory_off] += len(kind)
        rows, t = (kind == synthetic.QUERY).nonzero(as_tuple=True)
        age = lag[rows, t]
        targets = value[rows, t - age]
        isolated = (age >= 128) & (memory_off or self.name == "T1")
        winners = targets.masked_fill(isolated, 77)
        if self.mode == "validation" and self.name == "T0":
            winners.fill_(99)
        logits = self.bias.expand(*kind.shape, -1).clone()
        logits[rows, t, winners] = 8.0
        if self.mode == "leak" and memory_off:
            logits[rows, t, 100] = targets.float() * 0.001
        return logits, ()


@pytest.fixture
def job(monkeypatch, tmp_path):
    root = tmp_path / "job"
    receipt = tmp_path / "receipt"
    rows = [
        {
            "variant": v,
            "permutation": p,
            "training": {"positions_per_s": 40017.92},
            "eval_forward": {"sequences_per_s": 1000},
        }
        for v, p in worker.MODELS.values()
    ]
    receipt.write_text(json.dumps({"commit": parent.BASE, "passed": True, "rows": rows}))
    monkeypatch.setattr(parent, "PREFLIGHT", file_hash(receipt))
    args = SimpleNamespace(
        root=root, preflight=receipt, remaining_seconds=5000, dispatcher_id="test"
    )
    return args


def test_forecast_and_entry(job):
    costs = parent.forecast(job.preflight)
    assert list(costs) == list(worker.MODELS)
    assert parent.required(costs) == pytest.approx(1.25 * (1000 + 44 + 55 + 6 * 220 + 143 + 142))
    assert parent.PRIOR + 10 * parent.POSITIONS == 76_439_552
    for limit in (float("nan"), float("inf"), 0, 3400):
        job.remaining_seconds = limit
        with pytest.raises((ValueError, TimeoutError)):
            parent.dispatch(job)
    job.preflight.write_text("{}")
    with pytest.raises(ValueError, match="preflight"):
        parent.dispatch(job)
    assert not job.root.exists()


def test_kill_stalled_worker(job, monkeypatch):
    class Hung:
        exitcode = None

        def start(self):
            pass

        def join(self, timeout):
            assert 0 <= timeout <= 4169

        def is_alive(self):
            return self.exitcode is None

        def kill(self):
            self.exitcode = -9

    hung = Hung()
    context = SimpleNamespace(Process=lambda **kwargs: hung)
    monkeypatch.setattr(parent.multiprocessing, "get_context", lambda _: context)
    with pytest.raises(TimeoutError):
        parent.dispatch(job)
    assert hung.exitcode == -9
    assert (job.root / "interrupted.json").exists() and not (job.root / "report.json").exists()
    with pytest.raises(FileExistsError):
        parent.dispatch(job)


@pytest.mark.parametrize(
    "mode", ["validation", "controls", "complete", "leak", "digest", "missing"]
)
def test_worker(job, mode, monkeypatch):
    def audit(check, *, retain):
        recipes = []
        for name, (_, cells) in at_shift._STREAMS.items():
            recipe = at_h2t._recipe(name)
            recipe.update(count=4 * len(cells), per_cell=4)
            recipes.append(recipe)
        result = at_h2t._audit(recipes, set(), check, retain, draw=_draw)
        if mode == "digest":
            result["digests"]["seen"] = "1" * 64
        return result

    fits = []
    counts = Counter()

    def fit(model, cases, path, binding, check):
        assert (job.root / "streams.json").exists()
        assert len(cases) == 64
        if model.name not in ("T0", "T1"):
            assert (job.root / "lock.json").exists()
        fits.append(model.name)
        (path / "checkpoint.pt").write_bytes(b"fixture")
        (path / "training.json").write_text("{}")
        return {
            "binding": binding,
            "updates": 977,
            "positions": 4001792,
            "cursor": 7816,
            "checkpoint_sha256": file_hash(path / "checkpoint.pt"),
        }

    def fresh(identity):
        name = next(k for k, v in worker.MODELS.items() if v == identity)
        return Probe(name, counts, mode)

    monkeypatch.setattr(worker.at_shift, "source", lambda: "b" * 40)
    monkeypatch.setattr(worker, "prepare", lambda *a: None)
    monkeypatch.setattr(at_h2t, "audit_streams", audit)
    monkeypatch.setattr(worker.at_h2t_training, "fit", fit)
    monkeypatch.setattr(worker.at_h2t_probe, "parity", lambda *a: {"max_abs": 0.0})
    monkeypatch.setattr(worker.at_h2t_probe, "fresh", fresh)
    monkeypatch.setattr(
        worker.at_h2t_probe, "peaks", lambda: {"allocated_bytes": 10, "reserved_bytes": 12}
    )
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA GB10")
    monkeypatch.setattr(at_shift_screen, "_PER_OFFSET", 1)
    monkeypatch.setattr(at_shift_screen, "_DRAWS", 32)
    monkeypatch.setattr(at_h2t_screen, "BATCH", 7)
    monkeypatch.setitem(worker.at_shift.CONFIG, "min_correct", 4)
    monkeypatch.setattr(parent, "HISTORIES", 88)
    # 40 all-zero originals miss the exact pooled upper limit. Keep that
    # failure for the controls-stop test and simulate a pass for later stages.
    if mode != "controls":
        monkeypatch.setattr(at_shift_screen, "_upper95", lambda *a: 0.0)
    if mode == "missing":
        original = worker._verify_files

        def remove(root, report, check):
            (root / "T1" / "screen.jsonl").write_text("")
            original(root, report, check)

        monkeypatch.setattr(worker, "_verify_files", remove)
    root = job.root
    root.mkdir()
    attempt = {"costs": parent.forecast(job.preflight)}
    if mode in ("leak", "digest", "missing"):
        match = {
            "leak": "A0-off target leakage",
            "digest": "seen digest mismatch",
            "missing": "evidence mismatch",
        }
        with pytest.raises(ValueError, match=match[mode]):
            worker.run(root, worker.time.monotonic() + 4170, attempt)
        assert not (root / "candidate.json").exists()
        return
    worker.run(root, worker.time.monotonic() + 4170, attempt)
    result = json.loads((root / "candidate.json").read_text())
    parent.verify(result, attempt)
    assert result["stop"] == mode and result["passed"] == (mode == "complete")
    if mode == "validation":
        assert not (root / "T0" / "screen.jsonl").exists()
    if mode != "complete":
        assert fits == ["T0", "T1"] and not (root / "lock.json").exists()
        return
    assert fits == list(worker.MODELS)
    assert counts["T0", False] == 4 * 44 and counts["T1", False] == 4 * 55
    for name in fits[2:]:
        assert counts[name, False] == 4 * 44 and counts[name, True] == 4 * 28
    summary = json.loads((root / "summary.json").read_text())
    assert summary["primary"]["pooled"]["value"] == 0.0
    assert summary["primary"]["inconclusive"]
    assert summary["bootstrap"]["groups"] == 88
    result["models"].pop("D0-L")
    with pytest.raises(ValueError, match="incorrect model"):
        parent.verify(result, attempt)


def test_real_hybrid_edit_and_replay_on_cpu():
    from slrn.at_h2t import H2TModel

    fields = _draw(4, seed=13, split="seen", target_offset=160)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(13)
        model = H2TModel("D1-L", "P2").eval()
        scores, edited = at_h2t_screen._scores(model, "D1-L-P2", "seen", [(fields,)], lambda: None)
    assert not torch.equal(scores["D1-L-P2"], scores["D1-L-P2-off"])
    assert torch.equal(edited[0], scores["D1-L-P2-off"][0])
    assert fields.value[224] == 255
