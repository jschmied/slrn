"""Synthetic tests only. No formal generation or external weights."""

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn import r018 as runner
from slrn import r018_data as d
from slrn import r018_fit as f
from slrn import r018_model as m
from slrn import r018_score as sc


@pytest.fixture
def lm():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(24)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=48,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=28,
                attn_implementation="sdpa",
            )
        )
        .eval()
        .bfloat16()
        .requires_grad_(False)
    )
    yield model
    torch.set_num_threads(old)


def test_fixture():
    assert sum(map(len, d.inventory().values())) == 120
    assert len({d.seed(d.SMOKE, j) for j in range(1, 11)}) == 10


def test_lock(tmp_path):
    p = tmp_path / "ledger"
    p.write_text("1200 RESERVED\n1201 RESERVED\n")
    with pytest.raises(ValueError):
        runner.reservations(p, [120])
    h = runner.reservations(p, [1201])
    for step in (1, 2):

        def expose(step=step):
            runner.fs.start(
                tmp_path / str(step),
                False,
                p,
                study="fake",
                source=__file__,
                smoke_seed=3,
                formal_seed=1200,
            )

        if step == 1:
            expose()
        else:
            with pytest.raises(ValueError):
                expose()
    assert h == runner.reservations(p, [1201])
    with pytest.raises(ValueError):
        runner.reservations(p, [1200])


def test_budget():
    assert runner.microbatch(40e9) == 64
    assert runner.microbatch(23e9) == 32
    with pytest.raises(ValueError):
        runner.microbatch(1e9)
    assert runner.forecast(100, {"train": 100, "L": 200}, 1e9, 1e9)["fits"]
    assert not runner.forecast(100, {"train": 100, "L": 7100}, 1e9, 1e9)["fits"]
    assert not runner.forecast(100, {"fit": 200}, 1e9, 25e9)["fits"]


def test_paths(lm):
    x, k, _ = m.cache(lm, torch.randint(0, 128, (4, 67)).tolist(), 22)
    result = m.audit(lm, x, torch.randn(4, 32), k)
    assert result["gradient"] <= 0.01 and result["logits"] <= 0.05
    assert not torch.isfinite(
        m.direction(torch.zeros(1, 8), torch.ones(1, 8), torch.ones(1, 8), 4)
    ).all()


def test_lora(lm, tmp_path):
    a = m.Arm("L", 32, 1, 2)
    b = m.Arm("B", 32, 1, 2)
    assert torch.equal(a.bridge.down.weight, b.bridge.down.weight[:128])
    x, k, ix = m.cache(lm, [[3] * 67] * 4, 22)
    x, k = x[ix], k[ix]
    z = a.bridge(torch.randn(4, 32), torch.randn(4, 32))
    y = m.receive(lm, a, x, z, k)[1]
    assert torch.equal(y, m.receive(lm, b, x, z, k)[1])
    y.square().sum().backward()
    assert all(t[1].weight.grad.norm() > 0 for t in a.low.values())
    assert all(p.grad is None for p in lm.parameters())
    assert not any(mod._forward_hooks for mod in lm.modules())
    opt = torch.optim.AdamW(a.parameters())
    opt.step()
    assert not torch.equal(m.receive(lm, a, x, z, k)[1], y)
    assert torch.equal(m.receive(lm, b, x, z, k)[1], y)


def test_scoring(lm):
    lm._ties = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        x = torch.randn(6, 32).bfloat16()
        t, y = m.project(lm, x)
        assert torch.equal(y, t.float() @ lm.lm_head.weight.float().T)
        assert lm._ties[1] == 6
    for v in ([1.0, 1.0], [float("inf"), 2.0]):
        with pytest.raises(ValueError):
            f.top(torch.tensor([v]))


def test_branch():
    g = list(range(160))
    row = {
        "gold": g,
        "pred": g,
        "wrong": np.roll(np.arange(160).reshape(-1, 4), -1, axis=1).ravel().tolist(),
        "valid": True,
    }
    fits = {"B": row, "C": row}
    c = {"passed": False, "text_gain": False}
    result = {"integrity": True, "decisions": {"C": c, "L": c.copy()}}
    assert sc.decide(result, fits, False) == "RUN_L"
    fits["L"] = row
    assert sc.decide(result, fits, False) == "CLOSE_BOTH"
    c["passed"] = True
    assert sc.decide(result, fits, False) == "C_DELIVERS"
    result["integrity"] = False
    with pytest.raises(ValueError):
        sc.decide(result, fits, False)


def test_panel():
    send = [{"gold": j + 10, "code": 20 + j, "label": str(j)} for j in range(4)]
    q = [
        {"id": i, "gold": 10 + i + t * 4, "perm": 10 + (i ^ 1) + t * 4}
        for a in range(2)
        for _ in range(4)
        for i in [2 * a, 2 * a + 1]
        for t in range(2)
    ]

    def row(seq):
        return {"pred": seq, "digest": list(map(str, seq))}

    good = row([x["gold"] for x in q])
    other = row([x["perm"] for x in q])
    zero = row([0] * 32)
    common = {
        "data": {
            "H1": row([10, 11, 12, 13]),
            "GOLD": good,
            "N": zero,
            "ORACLE": good,
            "CHAIN": good,
        },
        "invalid": [False] * 32,
    }
    arms = {}
    for name in "BC":
        data = {
            "main": good if name == "C" else zero,
            "wrong": other if name == "C" else zero,
            "null": zero,
            "absent": zero,
            "perm": other,
            "head": zero,
            "cue": zero,
        }
        if name == "C":
            data.update(
                dict.fromkeys(
                    ["closed", "11", "19", "28", "type", "untyped", "all", "swap11", "swap19"], zero
                )
            )
        arms[name] = {
            "data": data,
            "checks": [x["id"] for x in q],
            "code": {"main": row([1] * 4), "wrong": row([1] * 4)},
            "retention": np.zeros((4, 32, 4)),
        }

    def score():
        return sc.controls(
            {"query": q, "send": send},
            common,
            arms,
            np.zeros((100, 1), int),
            np.zeros((100, 4, 32), int),
        )

    result = score()
    assert result["integrity"] and result["decisions"]["C"]["checks"]["category"]
    arms["C"]["checks"][0] = 100
    with pytest.raises(ValueError, match="reuse"):
        score()
    arms["C"]["checks"][0] = 0
    other["digest"][0] = "bad"
    with pytest.raises(ValueError, match="reorder"):
        score()


def test_retention():
    x = np.zeros((4, 32, 4))
    indices = np.zeros((10, 4, 32), int)
    assert sc.retention(x, indices)["passed"]
    x[:, :, 0] = 0.021
    assert not sc.retention(x, indices)["passed"]


def test_integrated_host():
    info = {"host": 0}
    runner.host_sample(info, ["Rss: 22000000 kB", "Pss: 2500000 kB"], 22719717376)
    assert info["rss_peak"] > runner.HOST
    assert info["host"] == 2560000000
    assert runner.memory_fits(info["host"], 18990759936)
    assert runner.memory_fits(16_000_000_000, 32_000_000_000)
    assert not runner.memory_fits(16_000_000_001, 1)
    assert not runner.memory_fits(1, 32_000_000_001)
    runner.host_sample(info, ["Rss: 22000000 kB", "Pss: 17500000 kB"], 22719717376)
    assert not runner.memory_fits(info["host"], 18990759936)
    with pytest.raises(KeyError):
        runner.host_sample(info, ["Rss: 1024 kB"], 1024)
