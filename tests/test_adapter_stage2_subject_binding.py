"""Exercise A3 with synthetic states, no model files or GPU."""

import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import sha, verify
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_override_routing.archive import Archive
from slrn.adapter.stage2_subject_binding import audit, inputs, metrics, runner
from slrn.adapter.stage2_subject_binding import experiment as ex


def test_gates_and_exact_boundaries():
    mask = np.arange(36) < 27
    assert not metrics.gate(mask)["qualified"]
    mask[[26, 27]] = [False, True]
    assert metrics.gate(mask)["qualified"]
    mask[0] = False
    assert not metrics.gate(mask)["qualified"]
    assert metrics.verdict(30, 21, 6) == "PASS"
    assert metrics.verdict(30, 21, 7) == "MISS"
    assert metrics.verdict(30, 20, 0) == "MISS"
    assert metrics.verdict(27, 19, 5) == "PASS"
    assert metrics.verdict(27, 19, 6) == "MISS"


def panel():
    pairs = []
    batches = {inputs.batch_id(b): [] for b in range(16)}
    for i in range(36):
        ids = [i + 1, 3 * (i // 3) + (i + 1) % 3 + 1]
        pairs.append({"cities": ids, "donors": [[0] * 8 + [v] for v in ids]})
        for key, rows in batches.items():
            o, b, h, k = map(int, key)
            n = [0] * (76 + h)
            n[48], n[58] = 40 + o, 41 - o
            n[67 + h] = 40 + k
            repeat = n.copy()
            repeat[48] = repeat[58] = 42
            src = [n.copy(), n.copy()]
            t = n.copy()
            for j, s in enumerate([50, 60]):
                src[j][s] = t[s] = ids[b ^ o ^ j]
            rows.append(
                {
                    "T": t,
                    "N": n,
                    "repeatN": repeat,
                    "matched": src,
                    "target": ids[k ^ b],
                    "rival": ids[1 ^ k ^ b],
                }
            )
    return {"choices": list(range(1, 37)), "pairs": pairs, "batches": batches}


def synthetic(root, monkeypatch, mode="pass"):
    def prefix(model, ids, slot=None):
        h = torch.tensor(ids, dtype=torch.bfloat16)
        # Second channel distinguishes short donors from text and matched sources.
        marker = torch.zeros_like(h)
        if h.shape[1] == 9:
            assert json.loads((root / "text.json").read_text())["result"]["gate"]["qualified"]
            marker[:, 8] = 1
        return torch.stack([h, marker], dim=2), None

    def finish(model, h, pos):
        x = h[:, :, 0].long()
        ans = torch.where(x[:, 48] == x[:, -9], x[:, 50], x[:, 60])
        if mode == "stop":
            ans = x[:, 50]
        if mode == "miss":
            ans = torch.where(h[:, 50, 1] > 0, x[:, 60], ans)
        if mode == "subset":
            ans[0] = x[0, 50]
        return torch.nn.functional.one_hot(ans, 64).float()

    monkeypatch.setattr(ex, "prefix", prefix)
    monkeypatch.setattr(ex, "finish", finish)
    return Archive(root, Progress(root), monotonic() + 600, {})


@pytest.mark.parametrize(
    "mode,verdict",
    [("pass", "PASS"), ("subset", "PASS"), ("stop", "INCONCLUSIVE"), ("miss", "MISS")],
)
def test_paths(tmp_path, monkeypatch, mode, verdict):
    start = monotonic()
    p = panel()
    store = synthetic(tmp_path, monkeypatch, mode)
    store.files["manifest.json"] = atomic(tmp_path / "manifest.json", p)
    pin = atomic(tmp_path / "plan.json", {"test": True})
    (tmp_path / "worker-stack.log").touch()
    r = ex.run(None, p, store)
    audit.check_decision(store)
    result = r["binding"]
    text = json.loads((tmp_path / "text.json").read_text())
    assert result["gate"] == text["result"]["gate"]
    assert r["interpretation"] == result["interpretation"] == verdict
    assert result["N"]["rows"] == 288
    if mode == "stop":
        assert not result["latent_run"] and result["gate"]["count"] == 0
        assert result["T"]["all"]["query_pairs"]["first"] == 288
        assert result["T"]["E"]["rate"] is None
        assert not any(
            (tmp_path / f).exists() for f in ("donors.npz", "repeatN-0000.npz", "splices.json")
        )
    else:
        n = 35 if mode == "subset" else 36
        assert result["gate"]["count"] == n
        assert result["verified_clears"] == 1728 and result["verified_replays"] == 576
        assert result["repeatN"]["rows"] == 144
        assert result["repeated"]["all"]["hits"] == 288
        assert result["repeated"]["all"]["contrasts"]["joint"]["changed"] == 0
        assert result["matched"]["E"]["strict"] == n
        d = result["direct"]["E"]
        if mode == "miss":
            assert d["query_pairs"]["last"] == 288 and d["hits"] == 288 and d["strict"] == 0
            assert result["disagreements"]["E"]["matched_only"] == 288
        else:
            assert d["hits"] == 16 * n and d["strict"] == n and d["reverse"] == 0
            for name, v in d["contrasts"].items():
                assert v["both_correct"] == v["total"] == 8 * n
                assert v["changed"] == (0 if name == "order" else 8 * n)
            assert result["direct"]["all"]["strict"] == n
            assert result["direct"]["all"]["rows"] == 576
        assert result["T"]["all"]["slots"]["order"][0]["neither"] == 0
        assert metrics.recount(p, store, True) == result
    atomic(tmp_path / "result.json", {**r, "files": store.files, "plan_sha256": pin})
    runner.finish(tmp_path, start, 0)
    assert receipt(tmp_path, sha(tmp_path / "report.json"))[0]["binding"] == result


@pytest.mark.parametrize("fault", ["clear", "leak", "source", "donor"])
def test_corruptions(tmp_path, monkeypatch, fault):
    p = panel()
    store = synthetic(tmp_path, monkeypatch)
    original = ex.Experiment.inject
    clean = ex.finish

    def inject(self, i, arm, short):
        if fault == "donor":
            short = short.flip(1)
        if fault == "leak" and arm == "repeated" and i == 0:

            def leaked(*args):
                y = clean(*args)
                y[0, 63] = -1
                return y

            monkeypatch.setattr(ex, "finish", leaked)
        original(self, i, arm, short)
        monkeypatch.setattr(ex, "finish", clean)
        if fault == "clear":

            def stale(*args):
                y = clean(*args)
                y[:, 63] = -1
                return y

            monkeypatch.setattr(ex, "finish", stale)

    monkeypatch.setattr(ex.Experiment, "inject", inject)
    if fault == "source":
        p["batches"]["0000"][0]["matched"][1][50] = 1
    msg = {
        "clear": "neutral logit",
        "source": "isolated source",
        "donor": "donor order",
        "leak": "repeated-name leak",
    }
    with pytest.raises(ValueError, match=msg[fault]):
        ex.run(None, p, store)
    assert (tmp_path / "text.json").exists() and not (tmp_path / "binding.json").exists()


def test_registration_and_source():
    assert runner.LIMIT == 600 and inputs.SLOTS == (50, 60)
    runner.admit(runner.digest(runner.sources()))
    with pytest.raises(ValueError, match="drift"):
        runner.admit("unexpected")


def test_pinned_offline_schedule(tmp_path):
    folder = os.environ.get("SLRN_A3_TOKENIZER")
    if folder is None:
        pytest.skip("set SLRN_A3_TOKENIZER to the pinned 1.5B tokenizer directory")
    folder = Path(folder)
    verify(folder, "1.5", weights=False)
    tok = runner.Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
    p = inputs.build(tok)
    assert runner.digest(p) == runner.DATA
    path = tmp_path / "manifest.json"
    atomic(path, p)
    loaded = json.loads(path.read_text())
    inputs.audit_inputs(tok, loaded)
    assert loaded == p
    loaded["batches"]["0000"][0]["edges"]["joint"] = 0
    with pytest.raises(ValueError, match="counterfactual mismatch"):
        inputs.audit_inputs(tok, loaded)
