"""Small CPU fixtures. No fitted weights or optimizer steps."""

from hashlib import sha256

import pytest
import torch

from data.manifests import iter_cases
from data.synthetic import WRITE
from eval import cg_t0_cross as metrics
from slrn import cg_t0_cross as job
from slrn.attention import rope
from slrn.model import ToyModel


def test_causal_gqa_and_ties():
    q = torch.ones(1, 4, 1)
    keys = torch.tensor([[[[2.0], [1.0], [9.0]], [[1.0], [1.0], [9.0]]]])
    mask = torch.tensor([[True, True, False]])
    assert metrics._ranks(q, keys, mask, torch.tensor([0])).tolist() == [[1, 1, 2, 2]]
    assert metrics._ranks(q, keys, mask, torch.tensor([1])).tolist() == [[2, 2, 2, 2]]


@torch.inference_mode()
def test_matches_full_qk_and_unhooked_predictions():
    cases = [
        f
        for f in iter_cases("A-K", seed=52, phase="validation", count=1)
        if f.sample.n_writes in metrics.FOCUS
    ]
    model = ToyModel("T0").eval()
    records = list(metrics.score(model, cases, lambda: None))
    full = []

    def capture(_, args, output):
        q, k, _ = output.view(len(cases), 512, 8, 64).transpose(1, 2).split((4, 2, 2), 1)
        pos = torch.arange(512).expand(len(cases), -1)
        full.append((rope(q, pos), rope(k, pos)))

    hooks = []
    for block in model.blocks:
        assert not block.attention.qkv._forward_hooks
        hooks.append(block.attention.qkv.register_forward_hook(capture))
    inputs = {
        k: torch.stack([f.sample.public()[k] for f in cases]) for k in cases[0].sample.public()
    }
    logits, _ = model(**inputs)
    for hook in hooks:
        hook.remove()
    it = iter(records)
    for i, f in enumerate(cases):
        s = f.sample
        for query in s.queries:
            row = next(it)
            t = query.position
            pred = logits[i, t].argmax().item()
            assert row["prediction"] == pred
            mask = s.kind[:t] == WRITE
            values = s.value[:t][mask].tolist()
            assert row["any_write"] == (pred in values)
            assert row["unique"] == (values.count(row["target"]) == 1)
            ranks = []
            for q, k in full:
                for h in range(4):
                    scores = k[i, h // 2, :t] @ q[i, h, t]
                    ranks.append(int((scores[mask] >= scores[query.write_position]).sum()))
            assert row["ranks"] == ranks
    assert next(it, None) is None


@pytest.mark.parametrize("seed", [11, 52])
def test_pinned_load(tmp_path, monkeypatch, seed):
    _, steps, variant = job.CHECKPOINTS[seed]
    model = ToyModel("T0")
    path = tmp_path / "test.pt"
    payload = {
        "version": "v0.11",
        "identity": ("A-K", variant, "P1"),
        "cursor": steps * 8,
        "state": {"task": "A-K", "seed": seed, "updates": steps},
        "positions": steps * 4096,
        "model": model.state_dict(),
    }
    torch.save(payload, path)
    with pytest.raises(ValueError, match="unrecognized"):
        job.load(path, seed)
    monkeypatch.setitem(
        job.CHECKPOINTS, seed, (sha256(path.read_bytes()).hexdigest(), steps, variant)
    )
    loaded = job.load(path, seed)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert all(
        torch.equal(x, y) for x, y in zip(loaded.parameters(), model.parameters(), strict=True)
    )
    monkeypatch.setitem(
        job.CHECKPOINTS, seed, (sha256(path.read_bytes()).hexdigest(), steps + 1, variant)
    )
    with pytest.raises(ValueError, match="identity"):
        job.load(path, seed)


def test_failed_second_diagonal_stops_cross(tmp_path, monkeypatch):
    visits = []
    monkeypatch.setattr(job, "validation", lambda seed, check: [])

    def score(model, cases, check):
        visits.append(model)
        return []

    def summary(rows, seed):
        if seed == 52:
            raise ValueError("diagonal mismatch")
        return {}

    monkeypatch.setattr(metrics, "score", score)
    monkeypatch.setattr(metrics, "summarize", summary)
    with pytest.raises(ValueError, match="diagonal"):
        job.evaluate(tmp_path, {11: 11, 52: 51}, lambda: None)
    assert visits == [11, 51]


def test_counts_and_rank_histograms(monkeypatch):
    monkeypatch.setattr(metrics, "FOCUS", (2,))
    monkeypatch.setattr(metrics, "LOADS", (2,))
    rows = [
        {
            "cell": f"{split}/2",
            "case_id": str(i),
            "position": t,
            "prediction": t,
            "target": 0,
            "any_write": True,
            "unique": t == 0,
            "ranks": [1, 2] * 4,
            "visible": 2,
            "nll": 1.0,
        }
        for split in ("near", "far")
        for i in range(1000)
        for t in (0, 1)
    ]
    cell = metrics.summarize(rows)["near/2"]
    assert cell["any_write"] == 2000 and cell["unique_correct"] == 1000
    assert cell["heads"][0]["rank_hist"] == [1000, 0]
    assert cell["heads"][1]["top1_correct"] == 0
    with pytest.raises(ValueError, match="diagonal"):
        metrics.summarize(rows, 52)
    with pytest.raises(ValueError, match="size"):
        metrics.summarize(rows[:-1])


def test_allocation():
    with pytest.raises(ValueError, match="allocation"):
        job.main(
            [
                "--pilot",
                "a",
                "--controls",
                "b",
                "--root",
                "c",
                "--dispatcher-id",
                "test",
                "--remaining-seconds",
                "nan",
            ]
        )
