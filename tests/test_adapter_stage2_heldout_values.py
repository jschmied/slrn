"""Synthetic CPU unit tests for Stage 2 V1 held-out value-word check."""

import json
from random import Random
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_stage2_independent_writer import synthetic as iw_synthetic
from test_adapter_stage2_writer_position import TOKENS, harness

from slrn.adapter.bench import _draw
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_heldout_values import (
    experiment,
    fit,
    inference,
    inputs,
    metrics,
    protocol,
    runner,
)


def test_word_split_and_history_balancing():
    v_seen, v_unseen = inputs.word_split(150)
    assert len(v_seen) == 384 and len(v_unseen) == 128
    assert set(v_seen).isdisjoint(v_unseen) and len(set(v_seen) | set(v_unseen)) == 512

    seen_set, unseen_set = set(v_seen), set(v_unseen)
    for i in range(16):
        h = _draw(16, i, "train", Random(f"slrn-s2/151/train/{i}"))
        h_open = inputs.open_history(h, i, v_seen)
        assert h_open.keys == h.keys and h_open.queries == h.queries
        assert all(lbl in seen_set for lbl in h_open.labels)
        assert h_open.new in seen_set and h_open.new != h_open.labels[h_open.queries[h_open.change]]

        h_dev = inputs.balanced_dev_history(h, i, v_seen, v_unseen)
        assert h_dev.keys == h.keys and h_dev.queries == h.queries
        flags = [h_dev.labels[s] in unseen_set for s in h_dev.queries]
        assert sum(flags) == 4
        for q in range(4):
            q_flags = [h_dev.labels[s] in unseen_set for s in h_dev.queries if s // 4 == q]
            assert sorted(q_flags) == [False, True]


def test_zero_extra_backbone_passes_for_stock_and_bulk_parity():
    model, head, probes, _ = harness()
    group, meta = iw_synthetic()
    calls = []
    handle = model.model.embed_tokens.register_forward_pre_hook(
        lambda m, args: calls.append(list(args[0].shape))
    )
    try:
        tb, stats = inference.cache_train_batch(model, head, probes, group, group, meta, meta)
    finally:
        handle.remove()
    # Expect exactly: 2 key calls (isolated forward + reverse order canary), 1 question suffix call,
    # 1 flattened OPEN value call, 1 flattened CLOSED value call -> 5 calls total, ZERO extra for STOCK!
    assert len(calls) == 5
    assert calls[-2][0] == 256 and calls[-1][0] == 256
    assert tb.common_open.shape == (16, 8, head.value.out_features)
    assert tb.stock_open_raw.shape == (16, 16, head.value.out_features)
    assert stats["total"] == 128

    mean_o, mean_c, sigs_o, sigs_c = inference.center_stock_train([tb])
    assert mean_o.shape == mean_c.shape == (head.value.out_features,)
    assert torch.allclose(mean_o, mean_c)
    assert sigs_o[0].shape == sigs_c[0].shape == (16, 8, head.value.out_features)

    x = inference.encode_layer14_values(model, meta)
    bank_bulk = inference.project_common(x, head, probes["COMMON"]["v_mean"])
    parity = inference.check_bulk_parity(model, head, probes["COMMON"]["v_mean"], meta, bank_bulk)
    assert parity["rows"] == 256 and (parity["bitwise"] or parity["max_rel_l2"] <= 1e-5)


def test_full_synthetic_experiment_rehearsal(tmp_path):
    model, head, probes, _ = harness()
    group, meta = iw_synthetic()
    seen_tokens = list(TOKENS[:12])
    unseen_tokens = list(TOKENS[12:])
    dev_meta = []
    for x in meta:
        # Mark exactly 1 unseen and 1 seen per physical quarter (2 queries per quarter).
        targets = x["16"]["target"]
        seen_in_q = set()
        unseen_flags = []
        for s in targets:
            q = s // 4
            if q not in seen_in_q:
                seen_in_q.add(q)
                unseen_flags.append(True)
            else:
                unseen_flags.append(False)
        dev_meta.append({**x, "unseen": unseen_flags})

    manifest = {
        "v_seen_tokens": seen_tokens,
        "v_unseen_tokens": unseen_tokens,
        "split_audit": {"open": {}, "closed": {}},
        "word_lengths": {"seen_mean_chars": 5.0, "unseen_mean_chars": 5.0},
        "open_train_unique_labels": len(seen_tokens),
        "train_open": meta,
        "train_closed": meta,
        "dev": dev_meta,
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "plan.json").write_text(json.dumps({"ok": True}))
    panels = {"train_open": group, "train_closed": group, "dev": group}
    log = Progress(tmp_path)

    result = experiment.run(
        model,
        head,
        probes,
        panels,
        manifest,
        tmp_path,
        log,
        monotonic() + 300,
        {"cpu_s": 0.0},
        steps=4,
        draws=500,
    )
    assert result["status"] == "stop_for_review"
    assert result["updates"] == 16 and result["teacher_calls"] == 0
    assert result["predictions"] == 4 * 2 * 128
    assert all(result["controls"]["zero_bypass"].values())
    assert (tmp_path / "train-seal.json").exists()
    assert (tmp_path / "fit-seal.json").exists()
    assert (tmp_path / "stock-means.json").exists()
    assert (tmp_path / "dev-controls.json").exists()
    for arm in protocol.ARMS:
        assert (tmp_path / f"{arm}.safetensors").exists()
        assert (tmp_path / f"{arm}.jsonl").exists()
        assert result["fits"][arm]["steps"] == 4


def _make_dev_arrays(n, open_u, closed_u, open_s, closed_s, *, stock_u=0.8, shuf=0.0, exact=True):
    rng = np.random.default_rng(7)
    seen_tokens = np.arange(100, 484, dtype=np.int64)
    unseen_tokens = np.arange(500, 628, dtype=np.int64)
    target = np.tile(np.array([0, 1, 4, 5, 8, 9, 12, 13], dtype=np.int64), (n, 1))
    unseen = np.tile(np.array([False, True, False, True, False, True, False, True]), (n, 1))
    y = np.where(
        unseen,
        rng.choice(unseen_tokens, size=(n, 8)),
        rng.choice(seen_tokens, size=(n, 8)),
    )
    sel = target.copy()
    if not exact:
        sel[0, 0] = (sel[0, 0] + 1) % 16

    def preds(rate_s, rate_u, attr_seen=True):
        p = np.empty_like(y)
        for i in range(n):
            for j in range(8):
                ok = rng.random() < (rate_u if unseen[i, j] else rate_s)
                if ok:
                    p[i, j] = y[i, j]
                else:
                    p[i, j] = seen_tokens[0] if attr_seen else 999
        return p

    a = {
        "y": y,
        "target": target,
        "selected": sel,
        "ties": np.zeros_like(target, dtype=bool),
        "unseen": unseen,
    }
    configs = {
        "COMMON-OPEN": (open_s, open_u),
        "COMMON-CLOSED": (closed_s, closed_u),
        "STOCK-OPEN": (open_s, stock_u),
        "STOCK-CLOSED": (closed_s, closed_u),
    }
    for arm, (rs, ru) in configs.items():
        a[f"{arm}/clean/top"] = preds(rs, ru)
        a[f"{arm}/clean/ce"] = rng.random((n, 8))
        a[f"{arm}/clean/relative"] = np.full((n, 8), 0.5346)
        a[f"{arm}/shuffled/top"] = preds(shuf, shuf)
        a[f"{arm}/shuffled/ce"] = rng.random((n, 8)) + 5.0
    return a, seen_tokens.tolist(), unseen_tokens.tolist()


def test_recount_verdicts_bootstrap_and_diagnostics():
    # 1. PASS + exact bootstrap quantile agreement + stock leakage flag
    a, seen_tok, unseen_tok = _make_dev_arrays(64, 0.85, 0.88, 0.88, 0.88, stock_u=0.10)
    res = metrics.recount(
        a, seen_tok, unseen_tok, train_exact=True, bypass_exact=True, bulk_parity_exact=True, draws=2000
    )
    assert res["decision"]["verdict"] == "PASS"
    assert res["decision"]["descriptive_stock_leakage_flag"] is True
    assert res["arms"]["COMMON-OPEN"]["attraction_unseen"]["seen_fraction"] == pytest.approx(1.0)

    # Verify bootstrap lower bound matches direct NumPy resampling
    ids = np.random.default_rng(154).integers(0, 64, size=(2000, 64), dtype=np.int32)
    unseen = a["unseen"]
    hits_o = (a["COMMON-OPEN/clean/top"] == a["y"]).astype(float) * 100.0
    hits_c = (a["COMMON-CLOSED/clean/top"] == a["y"]).astype(float) * 100.0
    per_bg_o = np.where(unseen, hits_o, 0.0).sum(1) / 4.0
    per_bg_d = np.where(unseen, hits_o - hits_c, 0.0).sum(1) / 4.0
    assert res["decision"]["primary"]["open_unseen_acc"]["lower"] == pytest.approx(
        np.quantile(per_bg_o[ids].mean(1), 0.025)
    )
    assert res["decision"]["primary"]["delta_unseen_pp"]["lower"] == pytest.approx(
        np.quantile(per_bg_d[ids].mean(1), 0.025)
    )

    # 2. PARTIAL
    a_part, st, ut = _make_dev_arrays(64, 0.50, 0.85, 0.85, 0.85)
    r_part = metrics.recount(
        a_part, st, ut, train_exact=True, bypass_exact=True, bulk_parity_exact=True, draws=1000
    )
    assert r_part["decision"]["verdict"] == "PARTIAL"

    # 3. FAIL -> exact required next_action wording (no automatic pivot)
    a_fail, st, ut = _make_dev_arrays(64, 0.05, 0.85, 0.85, 0.85)
    r_fail = metrics.recount(
        a_fail, st, ut, train_exact=True, bypass_exact=True, bulk_parity_exact=True, draws=1000
    )
    assert r_fail["decision"]["verdict"] == "FAIL"
    assert r_fail["decision"]["next_action"] == "stop scaling the L linear readout and report"

    # 4. Inconclusive on any failed precondition
    for kwargs in (
        {"train_exact": False, "bypass_exact": True, "bulk_parity_exact": True},
        {"train_exact": True, "bypass_exact": False, "bulk_parity_exact": True},
        {"train_exact": True, "bypass_exact": True, "bulk_parity_exact": False},
    ):
        r_inc = metrics.recount(a, seen_tok, unseen_tok, draws=500, **kwargs)
        assert r_inc["decision"]["verdict"] == "inconclusive"

    a_bad_shuf, st, ut = _make_dev_arrays(64, 0.85, 0.88, 0.88, 0.88, shuf=0.10)
    r_shuf = metrics.recount(
        a_bad_shuf, st, ut, train_exact=True, bypass_exact=True, bulk_parity_exact=True, draws=500
    )
    assert r_shuf["decision"]["verdict"] == "inconclusive"
    assert "shuffled_collapsed" in r_shuf["decision"]["failed_preconditions"]

    a_bad_closed, st, ut = _make_dev_arrays(64, 0.85, 0.50, 0.88, 0.88)
    r_closed = metrics.recount(
        a_bad_closed, st, ut, train_exact=True, bypass_exact=True, bulk_parity_exact=True, draws=500
    )
    assert r_closed["decision"]["verdict"] == "inconclusive"
    assert "closed_competent" in r_closed["decision"]["failed_preconditions"]


def test_registration_digest_and_interruption(tmp_path):
    doc = protocol.ROOT.parents[1] / "docs/adapter-stage2-heldout-values.md"
    assert sha(doc) == protocol.PLAN
    out = runner.interruption(tmp_path, monotonic() + 500, 1, RuntimeError("boom"))
    assert out["verdict"] == "inconclusive" and (tmp_path / "interrupted.json").exists()
    with pytest.raises(ValueError):
        protocol.admit_weighted_readout(tmp_path)
