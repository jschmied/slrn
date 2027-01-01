"""Synthetic tests only. No formal generation or external weights."""

from contextlib import nullcontext
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn import r018 as runner
from slrn import r018_data as d
from slrn import r018_fit as f
from slrn import r018_model as m
from slrn import r018_resume as rr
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


def make_panel(banks=1):
    send = [{"gold": j + 10, "code": 20 + j, "label": str(j)} for j in range(4 * banks)]
    q = [
        {"id": i, "gold": 10 + i + t * 4, "perm": 10 + (i ^ 1) + t * 4}
        for a in range(2 * banks)
        for _ in range(4)
        for i in [2 * a, 2 * a + 1]
        for t in range(2)
    ]

    def row(seq):
        return {"pred": seq, "digest": list(map(str, seq))}

    good = row([x["gold"] for x in q])
    other = row([x["perm"] for x in q])
    zero = row([0] * len(q))
    common = {
        "data": {
            "H1": row([x["gold"] for x in send]),
            "GOLD": good,
            "N": zero,
            "ORACLE": good,
            "CHAIN": good,
        },
        "invalid": [False] * len(q),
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
            "code": {"main": row([1] * len(send)), "wrong": row([1] * len(send))},
            "retention": np.zeros((4, 32, 4)).tolist(),
        }

    return {"query": q, "send": send}, common, arms


def test_panel():
    panel, common, arms = make_panel()
    other = arms["C"]["data"]["wrong"]

    def score():
        return sc.controls(
            panel,
            common,
            arms,
            np.zeros((100, 1), int),
            np.zeros((100, 4, 32), int),
        )

    result = score()
    assert result["integrity"] and result["decisions"]["C"]["checks"]["category"]
    null = arms["B"]["data"]["null"] = {"pred": [10, 14, 10, 14] + [0] * 28, "digest": ["x"] * 32}
    metrics = score()["metrics"]["B/null"]
    assert metrics["endpoints"] == 1
    assert metrics["joint"]["wins"] == metrics["both_endpoints_correct"] == 0
    for field in ("digest", "pred"):
        null[field][0] = 99
        with pytest.raises(ValueError, match="null reorder"):
            score()
        null[field][0] = null[field][2]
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


@pytest.mark.parametrize("needs_l", [False, True])
def test_resume(tmp_path, monkeypatch, needs_l):
    """Real file checks, score, branch, parity and recount with synthetic data and fake GPU."""
    fs, r = runner.fs, runner.r
    report = tmp_path / "formal.json"
    root = runner.folder(report)
    root.mkdir()
    ledger = tmp_path / "ledger"
    ledger.write_text(f"{d.TRAIN} RESERVED\n{d.EVAL} RESERVED\n")
    reserved = runner.reservations(ledger, [d.TRAIN, d.EVAL])
    old_source = runner.sources() | rr.PREVIOUS
    del old_source["r018_resume.py"]
    for phase, seed, stamp in rr.DRAWS:
        path = root / f"{phase}-exposure.json"
        fs.save(
            path,
            {
                "study": "R-018 " + phase,
                "seed": seed,
                "mode": "formal",
                "source_sha256": old_source["r018.py"],
                "helper_sha256": old_source["guard"],
            },
        )
        with ledger.open("a") as log:
            print(
                f"- 2027-01-01 {stamp} {seed} DRAWN once by R-018 {phase} "
                f"(0c8ce11e01f49c4b) -> {path}",
                file=log,
            )
    original_rows = ledger.read_text()
    panel, common, arms = make_panel(30)
    arms["B"]["data"]["null"] = {"pred": [10, 14, 10, 14] * 240, "digest": ["x"] * 960}
    trace = {"flops": 10}
    gold = list(range(160))
    fit = {
        "order": [1],
        "curve": [{"wall": 1, "step": i} for i in range(125)],
        "trace": trace,
        "validation_trace": trace,
        "pred": gold,
        "gold": gold,
        "wrong": np.roll(np.arange(160).reshape(-1, 4), -1, axis=1).ravel().tolist(),
        "valid": True,
    }
    (root / "progress.jsonl").touch()
    fs.save(root / "train.json", {"train": ["train"], "valid": ["valid"], "seeds": [2, 3, 4, 5]})
    fs.save(root / "audit.json", {})
    fs.save(root / "eval.json", panel)
    fs.save(root / "text.json", common)
    fs.save(
        root / "shared.json", {"trace": trace, "ridge": [[1, x] for x in runner.p.RIDGE_LAMBDAS]}
    )
    monkeypatch.setattr(runner, "N", 10)
    np.savez(
        root / "resamples.npz", banks=np.zeros((10, 30), int), books=np.zeros((10, 4, 32), int)
    )
    for k in "BC":
        path = root / f"{k}-bridge.safetensors"
        path.touch()
        fs.save(root / f"{k}-fit.json", dict(fit, hashes={"bridge": fs.sha(path)}))
        fs.save(root / f"{k}-eval.json", arms[k])
    if needs_l:
        # Force a valid C miss while keeping the same control data.
        arms["C"]["data"].update(arms["B"]["data"])
        fs.save(root / "C-eval.json", arms["C"])
    fs.save(root / "seal.json", {k: fs.sha(root / (k + ".json")) for k in rr.SEALED})
    for n in d.BOOKS:
        (tmp_path / f"pg{n}.txt").touch()
    weights = tmp_path / "weights"
    weights.touch()
    libs = {"torch": "2.15.0+cu132"}
    info = {
        "source": old_source,
        "stage": "evaluate-C",
        "complete": False,
        "smoke": False,
        "decision": "UNRESOLVED",
        "libraries": libs,
        "python": runner.platform.python_version(),
        "inventory": runner.inventory(),
        "smoke_hash": "fake",
        "smoke_elapsed": 10,
        "elapsed": 20,
        "micro": 64,
        "host": 100,
        "device": 100,
        "state": r.STATES["1.5"],
        "buffers": "buffers",
        "recon": {},
        "reservations": reserved,
        "book_hashes": {str(n): fs.sha(weights) for n in d.BOOKS},
        "costs": runner.costs(root, "BC", False),
        "tokenizer": r.PINS["1.5"]["files"]["tokenizer.json"]["sha256"],
    }
    runner.sync_files(report, info)
    manifest = tmp_path / rr.MANIFEST
    manifest.write_text(
        "".join(
            f"{fs.sha(x)}  {x.relative_to(tmp_path)}\n" for x in [report, *sorted(root.iterdir())]
        )
    )
    monkeypatch.setattr(rr, "PIN", fs.sha(manifest))
    args = SimpleNamespace(
        resume_from_evidence=report,
        smoke=False,
        exposure_log=ledger,
        snapshot=tmp_path,
        books=tmp_path,
        diag_report=weights,
        recon_weights=weights,
    )
    monkeypatch.setattr(r, "libraries", lambda: libs)
    saved_manifest = manifest.read_bytes()
    manifest.write_bytes(saved_manifest + b"\n")
    with pytest.raises(ValueError, match="prefix manifest"):
        runner.run(args)
    manifest.write_bytes(saved_manifest)
    wrong = original_rows.replace("train-exposure.json", "other.json")
    for invalid in [wrong, original_rows * 2, original_rows.replace("RESERVED", "CANCELLED")]:
        ledger.write_text(invalid)
        with pytest.raises(ValueError, match="DRAWN"):
            runner.run(args)
    ledger.write_text(original_rows)
    (root / "progress.jsonl").write_text("extra")
    with pytest.raises(ValueError, match="prefix file"):
        runner.run(args)
    (root / "progress.jsonl").write_text("")
    monkeypatch.setattr(
        runner, "open", lambda *_: StringIO("Rss: 100 kB\nPss: 90 kB"), raising=False
    )
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(check_output=lambda *a, **kw: ""))
    device = Mock()
    device.cuda.get_device_name.return_value = "NVIDIA GB10"
    device.cuda.mem_get_info.return_value = (40e9, 40e9)
    device.cuda.memory_reserved.return_value = 0
    device.cuda.max_memory_reserved.return_value = 100
    device.cuda.max_memory_allocated.return_value = 100
    device.zeros = torch.zeros
    monkeypatch.setattr(runner, "torch", device)
    monkeypatch.setattr(runner, "signal", Mock())
    forbidden = Mock(side_effect=AssertionError("unexpected draw, search or text evaluation"))
    for obj, method in [
        (fs, "start"),
        (d, "prepare"),
        (d, "training"),
        (d, "evaluation"),
        (d, "rng"),
        (runner.ev, "text"),
        (f, "ridge"),
    ]:
        monkeypatch.setattr(obj, method, forbidden)
    monkeypatch.setattr(r, "load_diag_decision", lambda *_: {"p_branch": "P1"})
    monkeypatch.setattr(r, "small_snapshot", lambda *_: nullcontext(tmp_path))
    monkeypatch.setattr(r, "Qwen2TokenizerFast", Mock())
    monkeypatch.setattr(d.i, "Renderer", Mock())
    monkeypatch.setattr(d, "token", lambda *_: 1)
    monkeypatch.setattr(r, "stage", Mock(return_value=(Mock(), None)))
    monkeypatch.setattr(r, "load_pinned_recon", lambda *a, **kw: (torch.nn.Identity(), {}))
    monkeypatch.setattr(r, "fingerprint", lambda *_: (0, info["state"]))
    monkeypatch.setattr(runner, "digest_buffers", lambda *_: info["buffers"])
    for key in ["DIAG_REPORT_SHA", "STEP2_RES_RECON_SHA"]:
        monkeypatch.setattr(runner.p, key, fs.sha(weights))
    monkeypatch.setattr(f, "Clock", lambda *_: nullcontext(SimpleNamespace(cost={"wall": 1})))
    monkeypatch.setattr(
        f,
        "prepare",
        lambda lm, recon, rows, *a: {
            "rows": rows,
            "taps": [torch.ones(1)],
            "target": torch.ones(1),
        },
    )
    monkeypatch.setattr(m.bridge, "encode_dual_init_fp64", lambda *_: 0)
    monkeypatch.setattr(m.bridge, "fit_centered_ridge_fp64", lambda u, t, lam: lam)
    out = tmp_path / "resume.json"
    target = runner.folder(out)
    calls = []

    def fit_l(lm, name, tr, va, seeds, init, micro, dest, smoke, guard):
        assert name == "L" and init == 10 and seeds == [2, 3, 4, 5] and dest == target
        assert tr["rows"] == ["train"] and va["rows"] == ["valid"]
        assert runner.read(dest / "branch.json")["decision"] == "RUN_L"
        assert not (dest / "scores.json").exists()
        calls.append(name)
        hashes = {}
        for key in ("bridge", "low"):
            path = dest / f"L-{key}.safetensors"
            path.touch()
            hashes[key] = fs.sha(path)
        return dict(fit, hashes=hashes)

    def evaluate_l(lm, recon, arm, ev, word, micro, text, guard):
        assert arm == "L" and ev == panel and text == common
        calls.append("eval")
        return arms["B"]

    monkeypatch.setattr(f, "fit", fit_l)
    monkeypatch.setattr(f, "restore", lambda lm, name, *a: name)
    monkeypatch.setattr(runner.ev, "evaluate", evaluate_l)
    runner.run(args)
    assert runner.recount(out)["decision"] == ("CLOSE_BOTH" if needs_l else "C_DELIVERS")
    assert calls == (["L", "eval"] if needs_l else [])
    assert r.stage.call_count == int(needs_l)
    assert ledger.read_text() == original_rows and rr.verify(root, runner.sources()) == info
    with pytest.raises(ValueError, match="new output"):
        runner.run(args)
    (target / "progress.jsonl").write_text("extra")
    with pytest.raises(ValueError, match="prefix file"):
        runner.recount(out)
