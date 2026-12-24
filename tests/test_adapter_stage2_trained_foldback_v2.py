"""CPU unit, planted-control, and end-to-end tests for Exit 2b scaled dual-tap trained foldback bridge."""

import ast
import json
import os
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.stage0 import Qwen2TokenizerFast, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_composition.experiment import fingerprint
from slrn.adapter.stage2_fresh.inputs import digest
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_latent_foldback.inputs import (
    COMPLEMENTARY_PAIRINGS,
    _cyclic_shift_plus1,
)
from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
from slrn.adapter.stage2_native_recon.inputs import train_words as step2_train_words
from slrn.adapter.stage2_semantic_slot.inputs import POOLS, draw as step1_draw
from slrn.adapter.stage2_trained_foldback import metrics as tfb1_metrics
from slrn.adapter.stage2_trained_foldback.inputs import build_word_splits
from slrn.adapter.stage2_trained_foldback_v2 import (
    bridge as br,
    experiment as ex,
    inference as inf,
    inputs,
    metrics,
    protocol,
    runner,
)


def tiny_qwen(seed=41, num_layers=4, hidden_size=16, vocab_size=400):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        attn_implementation="sdpa",
    )
    return Qwen2ForCausalLM(config).bfloat16().eval().requires_grad_(False)


def tiny_recon(dim=16, rank=4):
    torch.manual_seed(9)
    mod = ResidualRecon(dim, rank=rank, mu=torch.zeros(dim), device=torch.device("cpu"))
    mod.eval().requires_grad_(False)
    return mod


class _MiniDecodeTok:
    def __init__(self, tok_to_word):
        self.tok_to_word = dict(tok_to_word)

    def decode(self, ids):
        (tid,) = ids
        return " " + self.tok_to_word.get(int(tid), f"tok{tid}")


def _dummy_diag_decision(p_branch="P0"):
    p_val = 7.5 if p_branch == "P1" else 1.2
    return {
        "diag_report_sha256": "0" * 64,
        "rule": f"records['100'].contrast_pp.P >= {protocol.P1_THRESHOLD_PP} -> P1 else P0",
        "p_branch": p_branch,
        "p_primary_100": p_val,
        "record_100_contrast_pp": {"P": p_val, "W": 10.0, "interaction": 0.5},
        "record_280_contrast_pp": {"P": p_val, "W": 10.0, "interaction": 0.5},
        "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
    }


def compact_exit2b_panel(p_branch="P0"):
    """Compact Exit 2b panel preserving exact 30 eval banks/960 H2 rows + dual-tap train/val/semantic prompts."""
    eval_nouns = [w for cat in protocol.CATEGORIES for w in POOLS[cat]]
    tokens = {w: i + 1 for i, w in enumerate(eval_nouns)}
    for idx, cat in enumerate(protocol.CATEGORIES):
        tokens[cat] = 121 + idx
    for idx, let in enumerate(protocol.LETTERS):
        tokens[let] = 126 + idx
    tokens["unknown"] = 125

    train_words = [f"tr{i}" for i in range(16)]
    val_words = [f"va{i}" for i in range(8)]
    for i, w in enumerate(train_words):
        tokens[w] = 140 + i
    for i, w in enumerate(val_words):
        tokens[w] = 170 + i

    h1_slots = [5, 7, 9, 11]
    h2_slot = 6
    short_slot = 4

    def mk_h1(tag, slot_toks, q_tok):
        return [
            200, 201, 202, 203, tag, slot_toks[0], 210, slot_toks[1],
            210, slot_toks[2], 210, slot_toks[3], 211, 215, q_tok, 219,
        ]

    short_donors = {}
    target_prefixes = {}

    def reg_donor(num, w):
        key = f"{num}:{w}"
        if key not in short_donors:
            short_donors[key] = {"number": num, "word": w, "token": tokens[w], "ids": [230, 231, 232, 233, tokens[w]]}
        return key

    def mk_split(wlist, n_arr, h1_off, h2_off, is_val=False):
        ctxs = []
        h2_neut = {}
        sem_neut = {}
        sem_prompts = {}
        n_b = len(wlist) // 4
        for arr in range(n_arr):
            rng = Random((2700 if is_val else 2800) + arr)
            perm = list(wlist)
            rng.shuffle(perm)
            for b in range(n_b):
                bw = perm[b * 4 : (b + 1) * 4]
                h1_num = h1_off + b
                h2_num = h2_off + b
                opts = inputs.p1_options_for_bank(arr, b) if p_branch == "P1" else list(protocol.PLACEHOLDER_OPTIONS)
                h2_rec_key = f"{h2_num}:{' '.join(opts)}"
                if h2_rec_key not in h2_neut:
                    opt_tag = 350 + (abs(hash(tuple(opts))) % 40)
                    h2_neut[h2_rec_key] = [300, 301, 302, 303, 304, 310 + b, 125, opt_tag, 321, 322]
                sem_rec_key = str(h2_num)
                if sem_rec_key not in sem_neut:
                    sem_neut[sem_rec_key] = [300, 301, 302, 303, 304, 310 + b, 125, 390, 391, 392, 393]
                dkeys = [reg_donor(h1_num, w) for w in bw]
                base_idx = len(ctxs)
                for q, w in enumerate(bw):
                    tp_key = f"{h2_num}:{w}"
                    if tp_key not in target_prefixes:
                        target_prefixes[tp_key] = [300, 301, 302, 303, 304, 310 + b, tokens[w]]
                    sem_key = f"{h2_num}:{w}"
                    if sem_key not in sem_prompts:
                        sem_prompts[sem_key] = [300, 301, 302, 303, 304, 310 + b, tokens[w], 390, 391, 392, 393]
                    row = {
                        "ctx_idx": base_idx + q,
                        "arrangement": arr,
                        "bank_idx": b,
                        "slot_q": q,
                        "h1_number": h1_num,
                        "h2_number": h2_num,
                        "h2_rec_key": h2_rec_key,
                        "sem_rec_key": sem_rec_key,
                        "sem_key": sem_key,
                        "options": opts,
                        "word": w,
                        "gold": tokens[w],
                        "neutral_h1": mk_h1(240 + b, [125] * 4, tokens[protocol.LETTERS[q]]),
                        "donor_keys": dkeys,
                        "target_prefix_key": tp_key,
                    }
                    if is_val:
                        row["deranged_ctx_idx"] = base_idx + ((q + 1) % 4)
                        row["deranged_word"] = bw[(q + 1) % 4]
                    ctxs.append(row)
        return ctxs, h2_neut, sem_neut, sem_prompts

    train_ctx, train_h2_neut, train_sem_neut, train_sem_prompts = mk_split(train_words, 2, 760, 200, is_val=False)
    val_ctx, val_h2_neut, val_sem_neut, val_sem_prompts = mk_split(val_words, 2, 840, 280, is_val=True)

    # Exact 30 eval banks / 120 H1 / 960 H2 rows
    pair_list = []
    pair_groups = {}
    for p, (pair, options) in enumerate(step1_draw()):
        key = tuple(sorted((pair[0][0], pair[1][0])))
        entry = {
            "pair_idx": p,
            "options": list(options),
            "members": [
                {"role": 0, "word": pair[0][1], "label": pair[0][0], "token": tokens[pair[0][1]], "step1_donor": p * 16},
                {"role": 1, "word": pair[1][1], "label": pair[1][0], "token": tokens[pair[1][1]], "step1_donor": p * 16 + 2},
            ],
        }
        pair_list.append(entry)
        pair_groups.setdefault(key, []).append(entry)

    rng_b = Random(protocol.BANK_SEED)
    banks = []
    h1_rows = []
    donor_to_h1 = {}
    pair_to_bank = {}
    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng_b.shuffle(ga)
        rng_b.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bid = len(banks)
            num = protocol.EVAL_BANK_OFFSET + bid
            entries = [
                {**pa["members"][0], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pa["members"][1], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pb["members"][0], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
                {**pb["members"][1], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
            ]
            rng_b.shuffle(entries)
            words = [e["word"] for e in entries]
            labels = [e["label"] for e in entries]
            perm_words = _cyclic_shift_plus1(words)
            perm_labels = _cyclic_shift_plus1(labels)
            dkeys = [reg_donor(num, e["word"]) for e in entries]
            pdkeys = _cyclic_shift_plus1(dkeys)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
            b_tag = 250 + bid
            pair_to_bank[pa["pair_idx"]] = (bid, 0)
            pair_to_bank[pb["pair_idx"]] = (bid, 1)
            banks.append(
                {
                    "bank_id": bid,
                    "number": num,
                    "pair_indices": [pa["pair_idx"], pb["pair_idx"]],
                    "words": words,
                    "labels": labels,
                    "perm_words": perm_words,
                    "perm_labels": perm_labels,
                    "donor_keys": dkeys,
                    "perm_donor_keys": pdkeys,
                    "opp_slots": opp_slots,
                    "noq_neutral": mk_h1(b_tag, [125] * 4, 125),
                }
            )
            w_toks = [tokens[w] for w in words]
            for q, e in enumerate(entries):
                hid = bid * 4 + q
                donor_to_h1[e["step1_donor"]] = hid
                h1_rows.append(
                    {
                        "h1_id": hid,
                        "bank_id": bid,
                        "number": num,
                        "slot_q": q,
                        "opp_slot": opp_slots[q],
                        "opp_h1_id": bid * 4 + opp_slots[q],
                        "pair_idx": e["pair_idx"],
                        "word": e["word"],
                        "label": e["label"],
                        "gold": e["token"],
                        "perm_word": perm_words[q],
                        "perm_label": perm_labels[q],
                        "perm_gold": tokens[perm_words[q]],
                        "true": mk_h1(b_tag, w_toks, tokens[protocol.LETTERS[q]]),
                        "neutral": mk_h1(b_tag, [125] * 4, tokens[protocol.LETTERS[q]]),
                        "slot_positions": h1_slots,
                        "donor_keys": dkeys,
                        "perm_donor_keys": pdkeys,
                    }
                )

    h2_rows = []
    for p, pinfo in enumerate(pair_list):
        opts = list(pinfo["options"])
        bid, pib = pair_to_bank[p]
        for rot in range(4):
            for role, m in enumerate(pinfo["members"]):
                hid = donor_to_h1[m["step1_donor"]]
                h1 = h1_rows[hid]
                for j, task in enumerate(("copy", "category")):
                    idx = len(h2_rows)
                    pref = [300, 301, 302, 303, 304, 330 + p]
                    suf = [320, 321 + rot, 325 + j]
                    h2_rows.append(
                        {
                            "row_idx": idx,
                            "pair_idx": p,
                            "h2_number": 100 + p,
                            "bank_id": bid,
                            "pair_in_bank": pib,
                            "rotation": rot,
                            "order": " ".join(opts),
                            "options": list(opts),
                            "position": opts.index(m["label"]),
                            "perm_position": opts.index(h1["perm_label"]),
                            "task": task,
                            "h1_id": hid,
                            "opp_h1_id": h1["opp_h1_id"],
                            "opponent_row": idx ^ 2,
                            "word": m["word"],
                            "label": m["label"],
                            "gold": m["token"] if task == "copy" else tokens[m["label"]],
                            "perm_word": h1["perm_word"],
                            "perm_label": h1["perm_label"],
                            "perm_gold": tokens[h1["perm_word"]] if task == "copy" else tokens[h1["perm_label"]],
                            "true": pref + [m["token"]] + suf,
                            "neutral": pref + [125] + suf,
                        }
                    )
            opts = opts[1:] + opts[:1]

    spans = {
        "h1_width": 16,
        "h1_slots": h1_slots,
        "h2_len": 10,
        "h2_slot": h2_slot,
        "sem_len": 11,
        "short_slot": short_slot,
    }
    tok_to_word = {v: k for k, v in tokens.items()}
    panel = {
        "p_branch": p_branch,
        "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
        "tokens": tokens,
        "candidates": {
            "copy": [tokens[w] for w in eval_nouns],
            "category": [tokens[c] for c in protocol.CATEGORIES],
            "val_copy": [tokens[w] for w in val_words],
        },
        "spans": spans,
        "train_words": train_words,
        "val_words": val_words,
        "short_donors": short_donors,
        "target_prefixes": target_prefixes,
        "train_h2_neutral": train_h2_neut,
        "val_h2_neutral": val_h2_neut,
        "train_sem_neutral": train_sem_neut,
        "val_sem_neutral": val_sem_neut,
        "train_sem_prompts": train_sem_prompts,
        "val_sem_prompts": val_sem_prompts,
        "train_contexts": train_ctx,
        "val_contexts": val_ctx,
        "banks": banks,
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
    }
    return panel, _MiniDecodeTok(tok_to_word)


def test_no_subprocess_or_network_imports():
    forbidden = {"subprocess", "urllib", "requests", "socket", "http", "httpx"}
    pkg_dir = Path(protocol.__file__).parent
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file}: {node.module}"


def test_protocol_pins_exclusions_p1_quartets_and_param_count():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-trained-foldback-v2.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")

    eval_nouns = [w for cat in protocol.CATEGORIES for w in POOLS[cat]]
    _, val_words = build_word_splits()
    assert digest(val_words) == protocol.VAL_WORDS_SHA
    assert len(protocol.P1_DISTRACTORS) == 12
    assert set(protocol.P1_DISTRACTORS).isdisjoint(eval_nouns)
    assert set(protocol.P1_DISTRACTORS).isdisjoint(val_words)
    assert set(protocol.P1_DISTRACTORS).isdisjoint(protocol.CATEGORIES)
    assert set(protocol.P1_DISTRACTORS).isdisjoint(protocol.PLACEHOLDER_OPTIONS)

    excl = inputs.build_exclusion_set(eval_nouns, val_words)
    for irregular in ("geese", "wolves", "busses", "taxies", "men", "feet", "lives", "worse", "worst", "rang", "rung", "wound"):
        assert irregular in excl
    assert set(step2_train_words()).issubset(excl)
    assert set(protocol.P1_DISTRACTORS).issubset(excl)
    assert set(protocol.CATEGORIES).issubset(excl)

    # P1 quartet schedule covers all 12 distinct (quartet, rotation) states across banks
    seen_opts = {tuple(inputs.p1_options_for_bank(a, b)) for a in range(2) for b in range(12)}
    assert len(seen_opts) == 12

    assert br.DualTapFoldbackBridge(1536, rank=protocol.BRIDGE_RANK).param_count() == protocol.BRIDGE_PARAMS_1536
    assert protocol.DIAG_REPORT_SHA == "df724793bf9fdfaa74250635fec488596cb843fe256fc4bb421afee4f401d41b"
    assert metrics.draws(30, 200000).shape == (200000, 30)


def test_diag_decision_verifies_sha_before_reading_p(tmp_path):
    """Per #5042/#5043: independently supplied SHA MUST be checked BEFORE parsing P, and only record 100 selects."""
    rep_p0 = tmp_path / "diag_p0.json"
    rep_p0.write_text(json.dumps({
        "records": {
            "100": {"contrast_pp": {"P": 4.99, "W": 12.0, "interaction": 1.0}},
            "280": {"contrast_pp": {"P": 25.0, "W": 5.0, "interaction": 2.0}},
        }
    }))
    sha_p0 = sha(rep_p0)
    d0 = inputs.load_diag_decision(rep_p0, sha_p0)
    assert d0["p_branch"] == "P0"
    assert d0["val_receiver_changed_from_tfb1"] is False
    assert d0["p_primary_100"] == pytest.approx(4.99)

    rep_p1 = tmp_path / "diag_p1.json"
    rep_p1.write_text(json.dumps({
        "records": {
            "100": {"contrast_pp": {"P": 5.0, "W": 8.0, "interaction": -0.5}},
            "280": {"contrast_pp": {"P": -10.0, "W": 8.0, "interaction": 0.0}},
        }
    }))
    sha_p1 = sha(rep_p1)
    d1 = inputs.load_diag_decision(rep_p1, sha_p1)
    assert d1["p_branch"] == "P1"
    assert d1["val_receiver_changed_from_tfb1"] is True

    # Planted edit to P with old verified SHA MUST fail closed before reading P!
    rep_p0.write_text(json.dumps({
        "records": {
            "100": {"contrast_pp": {"P": 99.0, "W": 12.0, "interaction": 1.0}},
            "280": {"contrast_pp": {"P": 25.0, "W": 5.0, "interaction": 2.0}},
        }
    }))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        inputs.load_diag_decision(rep_p0, sha_p0)

    # Non-finite P (bool or NaN) MUST fail closed even with matching SHA!
    rep_bad = tmp_path / "diag_bad.json"
    rep_bad.write_text(json.dumps({"records": {"100": {"contrast_pp": {"P": True}}}}))
    with pytest.raises(ValueError, match="nonfinite"):
        inputs.load_diag_decision(rep_bad, sha(rep_bad))


def test_centered_ridge_fp64_unpenalized_intercept_and_fp32_kl():
    """Verify exact FP64 dual-tap init LN, centered FP64 ridge (unpenalized intercept), and FP32 KL."""
    torch.manual_seed(17)
    h_e_bf16 = torch.randn(96, 32, dtype=torch.bfloat16)
    h_l_bf16 = torch.randn(96, 32, dtype=torch.bfloat16)
    u0_fp64 = br.encode_dual_init_fp64(h_e_bf16, h_l_bf16, eps=1e-5)
    assert u0_fp64.dtype == torch.float64 and u0_fp64.shape == (96, 64)

    def _manual_ln64(x):
        x64 = x.to(torch.float64)
        mu = x64.mean(dim=-1, keepdim=True)
        var = ((x64 - mu) ** 2).mean(dim=-1, keepdim=True)
        return (x64 - mu) / torch.sqrt(var + 1e-5)

    ref_u0 = torch.cat([_manual_ln64(h_e_bf16), _manual_ln64(h_l_bf16)], dim=-1)
    assert torch.allclose(u0_fp64, ref_u0, atol=1e-12, rtol=1e-12)
    b_tmp = br.DualTapFoldbackBridge(32, rank=4).eval()
    u0_fp32_prom = b_tmp.encode_dual(h_e_bf16, h_l_bf16).to(torch.float64)
    assert not torch.equal(u0_fp64, u0_fp32_prom)

    torch.manual_seed(7)
    u = torch.randn(128, 32, dtype=torch.float64) + 2.5
    true_w = torch.randn(16, 32, dtype=torch.float64)
    true_b = torch.full((16,), 42.0, dtype=torch.float64)
    y = u @ true_w.T + true_b

    w_lin, b_out = br.fit_centered_ridge_fp64(u, y, lam=1e-6)
    pred = u.float() @ w_lin.T + b_out
    assert torch.allclose(pred, y.float(), atol=1e-4)

    # Large lambda shrinks slope toward 0 while intercept stays anchored at mean(y) = unpenalized!
    w_big, b_big = br.fit_centered_ridge_fp64(u, y, lam=1e12)
    assert w_big.abs().max().item() < 1e-6
    assert torch.allclose(b_big, y.mean(dim=0).float(), atol=1e-3)

    # Ridge candidate tie-break toward larger lambda
    cands = [{"lambda": lam, "val_copy_ce": 1.5 if lam in (30.0, 300.0) else 2.0} for lam in protocol.RIDGE_LAMBDAS]
    assert metrics.check_ridge_init({"selected_lambda": 300.0, "candidates": cands})["passed"] is True
    assert metrics.check_ridge_init({"selected_lambda": 30.0, "candidates": cands})["passed"] is False

    # FP32 teacher->student KL is 0 at equality, > 0 under perturbation, and leaves frozen model grad-free
    model = tiny_qwen(seed=11, num_layers=4, hidden_size=16, vocab_size=400)
    h_t = torch.randn(4, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        logits_t = model.lm_head(h_t)
    l_eq, l_cos_eq, l_kl_eq = inf.compute_sem_distill_loss(model, h_t, logits_t, h_t, temperature=2.0)
    assert abs(l_cos_eq.item()) < 1e-5
    assert abs(l_kl_eq.item()) < 1e-5

    h_s = (h_t.float() + 0.5 * torch.randn_like(h_t.float())).requires_grad_(True)
    logits_s = model.lm_head(h_s.to(torch.bfloat16))
    l_diff, l_cos_d, l_kl_d = inf.compute_sem_distill_loss(model, h_s, logits_s, h_t, temperature=2.0)
    assert l_cos_d.item() > 0.0 and l_kl_d.item() > 0.0
    l_diff.backward()
    assert h_s.grad is not None and bool(torch.isfinite(h_s.grad).all())
    assert all(p.grad is None for p in model.parameters())

    assert metrics.category_supervision_mode(0) == "ridge_only_no_distillation"
    assert metrics.category_supervision_mode(3) == "indirect_semantic_distillation"


def test_terminal_val_miss_and_inconclusive_on_val_wrong_q_reorder(tmp_path):
    """Verify P1 terminal val_miss seals all pre-eval artifacts (incl. ridge_init + h2-sem) with ZERO eval files,
    and failed val_wrong_q reorder returns inconclusive (not val_miss) with ZERO eval files (#5041)."""
    model = tiny_qwen(seed=43, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_exit2b_panel(p_branch="P1")
    diag_dec = _dummy_diag_decision("P1")
    initial_fp = fingerprint(model, {}, {})
    out = tmp_path / "run_val_miss_p1"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    res = ex.run(
        model,
        tok,
        panel,
        recon,
        out,
        log,
        monotonic() + 120.0,
        files,
        diag_decision=diag_dec,
        initial_fp=initial_fp,
        epochs=2,
        rank=4,
        n_draws=500,
    )
    assert res["interpretation"] == "val_miss"
    assert res["eval_executed"] is False
    assert res["p_branch"] == "P1"
    assert res["val_receiver_changed_from_tfb1"] is True
    assert res["integrity_checks"]["h1_self_patch"]["passed"] is True
    assert res["integrity_checks"]["h2_self_patch"]["passed"] is True
    assert res["integrity_checks"]["h2_sem_self_patch"]["passed"] is True
    assert res["integrity_checks"]["ridge_init"]["passed"] is True
    assert res["integrity_checks"]["adapter_reload_verified"]["passed"] is True
    assert res["integrity_checks"]["val_wrong_q_reorder"]["passed"] is True
    assert (out / "ridge_init.json").is_file()
    assert len(json.loads((out / "ridge_init.json").read_text())["candidates"]) == 6
    val_eps = json.loads((out / "val_epochs.json").read_text())["epochs"]
    assert [e["epoch"] for e in val_eps] == [0, 1, 2]
    assert (out / "h2-sem-self-patch.json").is_file()
    assert not (out / "text-h1.npz").exists()
    assert not (out / "arm-TRAINED-FOLD-26-28.npz").exists()
    assert fingerprint(model, {}, {}) == initial_fp

    # Planted val_wrong_q reorder failure -> inconclusive (NOT val_miss!)
    vc_d = dict(np.load(out / "val_copy.npz"))
    vc_m = json.loads((out / "val_copy.json").read_text())
    vw_d = dict(np.load(out / "val_wrong_q.npz"))
    vw_m = json.loads((out / "val_wrong_q.json").read_text())
    vw_m["reordered_logits_equal"] = False
    inc_res = metrics.recount_val_only(
        panel,
        vc_d,
        vc_m,
        vw_d,
        vw_m,
        json.loads((out / "h1-self-patch.json").read_text()),
        json.loads((out / "h2-self-patch.json").read_text()),
        json.loads((out / "h2-sem-self-patch.json").read_text()),
        json.loads((out / "ridge_init.json").read_text()),
        json.loads((out / "val_report.json").read_text()),
        diag_dec,
    )
    assert inc_res["interpretation"] == "inconclusive"
    assert inc_res["eval_executed"] is False
    assert "val_wrong_q_reorder" in inc_res["failed_integrity"]

    res.update(plan_sha256=files.pop("plan.json"), files=files)
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()


def test_planted_controls_reload_lm_head_full_eval_and_epoch0_winner(tmp_path, monkeypatch):
    """Planted controls: tampered reload, lm_head forbidden on dual-tap H1, full eval P0/P1, Epoch-0 ridge-only tag."""
    model = tiny_qwen(seed=47, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_exit2b_panel(p_branch="P0")

    # 1. Tampered adapter.safetensors fails closed
    b_mod = br.DualTapFoldbackBridge(16, rank=4)
    sd = {k: v.detach().clone() for k, v in b_mod.state_dict().items()}
    p = tmp_path / "adapter.safetensors"
    s_sha = br.save_bridge_atomic(p, sd)
    br.load_bridge_verified(p, 16, 4, torch.device("cpu"), expected_state=sd, expected_sha=s_sha)
    bad_sd = {k: v.clone() for k, v in sd.items()}
    bad_sd["lin.weight"] = bad_sd["lin.weight"] + 0.5
    with pytest.raises(ValueError, match="byte mismatch"):
        br.load_bridge_verified(p, 16, 4, torch.device("cpu"), expected_state=bad_sd, expected_sha=s_sha)

    # 2. lm_head forbidden during dual-tap LATENT-H1 extraction
    def forbid(*a, **kw):
        raise RuntimeError("lm_head forbidden")

    monkeypatch.setattr(model.lm_head, "forward", forbid)
    donors = torch.randn((4, 4, 16), dtype=torch.bfloat16)
    taps = inf.extract_hop1_taps(
        model,
        [r["neutral_h1"] for r in panel["val_contexts"][:4]],
        taps=(3, 4),
        in_depth=2,
        donor_slots=donors,
        slot_positions=panel["spans"]["h1_slots"],
        return_logits=False,
    )
    assert taps["taps"][3].shape == (4, 16) and taps["taps"][4].shape == (4, 16)
    monkeypatch.undo()

    # 3. Full eval rehearsal (Epoch 0 winner -> ridge_only_no_distillation!)
    monkeypatch.setattr(tfb1_metrics, "VAL_COPY_FLOOR", 0.0)
    monkeypatch.setattr(tfb1_metrics, "VAL_WRONG_Q_MAX", 1.01)
    out_ep0 = tmp_path / "run_ep0"
    out_ep0.mkdir()
    log_ep0 = Progress(out_ep0)
    files_ep0 = {"plan.json": atomic(out_ep0 / "plan.json", {"test": True})}
    res_ep0 = ex.run(
        model,
        tok,
        panel,
        recon,
        out_ep0,
        log_ep0,
        monotonic() + 120.0,
        files_ep0,
        diag_decision=_dummy_diag_decision("P0"),
        epochs=0,
        rank=4,
        n_draws=500,
    )
    assert res_ep0["eval_executed"] is True
    assert res_ep0["validation"]["selected_epoch"] == 0
    assert res_ep0["category_supervision_mode"] == "ridge_only_no_distillation"
    assert res_ep0["distillation_applied"] is False
    assert res_ep0["integrity_checks"]["null_h1"]["passed"] is True
    assert json.loads((out_ep0 / "arm-NULL-H1.json").read_text())["opposing_pairs_checked"] == 480
    assert res_ep0["integrity_checks"]["wrong_q_reorder"]["passed"] is True
    assert res_ep0["integrity_checks"]["reuse_8_rows_verified"]["passed"] is True
    assert (out_ep0 / "arm-TRAINED-FOLD-26-28.npz").is_file()
    assert (out_ep0 / "arm-PERM-H1.npz").is_file()

    # 3b. Verify actual u0 passed by ex.run() to fit_centered_ridge_fp64 is true FP64 (not FP32-promoted)
    captured_u0 = []
    orig_fit_ridge = ex.fit_centered_ridge_fp64

    def spy_fit_ridge(u_tr, y_tr, lam):
        if not captured_u0:
            captured_u0.append(u_tr.detach().clone())
        return orig_fit_ridge(u_tr, y_tr, lam)

    monkeypatch.setattr(ex, "fit_centered_ridge_fp64", spy_fit_ridge)
    out_u0 = tmp_path / "run_u0_fp64"
    out_u0.mkdir()
    files_u0 = {"plan.json": atomic(out_u0 / "plan.json", {"test": True})}
    ex.run(
        model, tok, panel, recon, out_u0, Progress(out_u0), monotonic() + 120.0, files_u0,
        diag_decision=_dummy_diag_decision("P0"), epochs=0, rank=4, n_draws=500,
    )
    assert len(captured_u0) == 1 and captured_u0[0].dtype == torch.float64
    monkeypatch.setattr(ex, "fit_centered_ridge_fp64", orig_fit_ridge)

    # 3c. REAL perturbed-logit self-patch mismatch through ex.run() + runner.finish() -> sealed inconclusive!
    out_sem_bad = tmp_path / "run_sem_sp_fail"
    out_sem_bad.mkdir()
    files_sb = {"plan.json": atomic(out_sem_bad / "plan.json", {"test": True})}
    orig_enc_h2 = inf.encode_h2_batch
    sem_len = panel["spans"]["sem_len"]

    def perturb_sem_logits(m, id_rows, *, depth):
        out_enc = orig_enc_h2(m, id_rows, depth=depth)
        if len(id_rows[0]) == sem_len:
            out_enc = {**out_enc, "logits": out_enc["logits"] + 1.0}
        return out_enc

    monkeypatch.setattr(inf, "encode_h2_batch", perturb_sem_logits)
    res_sb = ex.run(
        model, tok, panel, recon, out_sem_bad, Progress(out_sem_bad), monotonic() + 120.0, files_sb,
        diag_decision=_dummy_diag_decision("P0"), epochs=0, rank=4, n_draws=500,
    )
    monkeypatch.setattr(inf, "encode_h2_batch", orig_enc_h2)
    assert res_sb["interpretation"] == "inconclusive"
    assert res_sb["eval_executed"] is False
    assert res_sb["failed_integrity"] == ["h2_sem_self_patch"]
    assert not (out_sem_bad / "text-h1.npz").exists()
    assert not (out_sem_bad / "interrupted.json").exists()
    res_sb.update(plan_sha256=files_sb.pop("plan.json"), files=files_sb)
    (out_sem_bad / "worker-stack.log").write_text("")
    atomic(out_sem_bad / "result.json", res_sb)
    runner.finish(out_sem_bad, monotonic() - 1.0, 0)
    rep_sb = json.loads((out_sem_bad / "report.json").read_text())
    assert rep_sb["interpretation"] == "inconclusive"
    assert rep_sb["failed_integrity"] == ["h2_sem_self_patch"]
    assert rep_sb["eval_executed"] is False

    # 3d. REAL reload CE drift through ex.run() + runner.finish() -> sealed inconclusive (ZERO eval forwards)!
    out_rel_bad = tmp_path / "run_reload_ce_fail"
    out_rel_bad.mkdir()
    files_rb = {"plan.json": atomic(out_rel_bad / "plan.json", {"test": True})}
    orig_eval_val = ex._eval_val_contexts
    orig_run_h2 = inf.run_h2_patch
    val_calls = {"n": 0}

    def drift_on_reload(*a, **kw):
        val_calls["n"] += 1
        # Calls 1..6 are the 6 ridge lambdas; call 7 is the reloaded val_copy pass (epochs=0)!
        if val_calls["n"] == len(protocol.RIDGE_LAMBDAS) + 1:
            def perturb_patch(m, rec_h, vecs, *, slot, depth):
                y, info = orig_run_h2(m, rec_h, vecs, slot=slot, depth=depth)
                y_bad = y.clone()
                y_bad[:, 0] = y_bad[:, 0] + 5.0
                return y_bad, info
            monkeypatch.setattr(inf, "run_h2_patch", perturb_patch)
            try:
                return orig_eval_val(*a, **kw)
            finally:
                monkeypatch.setattr(inf, "run_h2_patch", orig_run_h2)
        return orig_eval_val(*a, **kw)

    monkeypatch.setattr(ex, "_eval_val_contexts", drift_on_reload)
    res_rb = ex.run(
        model, tok, panel, recon, out_rel_bad, Progress(out_rel_bad), monotonic() + 120.0, files_rb,
        diag_decision=_dummy_diag_decision("P0"), epochs=0, rank=4, n_draws=500,
    )
    monkeypatch.setattr(ex, "_eval_val_contexts", orig_eval_val)
    assert res_rb["interpretation"] == "inconclusive"
    assert res_rb["eval_executed"] is False
    assert "adapter_reload_verified" in res_rb["failed_integrity"]
    assert not (out_rel_bad / "text-h1.npz").exists()
    res_rb.update(plan_sha256=files_rb.pop("plan.json"), files=files_rb)
    (out_rel_bad / "worker-stack.log").write_text("")
    atomic(out_rel_bad / "result.json", res_rb)
    runner.finish(out_rel_bad, monotonic() - 1.0, 0)
    rep_rb = json.loads((out_rel_bad / "report.json").read_text())
    assert rep_rb["interpretation"] == "inconclusive"
    assert "adapter_reload_verified" in rep_rb["failed_integrity"]
    assert rep_rb["eval_executed"] is False

    # 3e. Full eval rehearsal under P1 with epochs=1 verifies P1 receiver disclosure & distinct (rec, opts) keys
    panel_p1, tok_p1 = compact_exit2b_panel(p_branch="P1")
    assert len(panel_p1["train_h2_neutral"]) > len(panel["train_h2_neutral"])
    assert len(panel_p1["val_h2_neutral"]) > len(panel["val_h2_neutral"])
    out_p1 = tmp_path / "run_p1_eval"
    out_p1.mkdir()
    files_p1 = {"plan.json": atomic(out_p1 / "plan.json", {"test": True})}
    res_p1 = ex.run(
        model, tok_p1, panel_p1, recon, out_p1, Progress(out_p1), monotonic() + 120.0, files_p1,
        diag_decision=_dummy_diag_decision("P1"), epochs=1, rank=4, n_draws=500,
    )
    assert res_p1["eval_executed"] is True
    assert res_p1["p_branch"] == "P1"
    assert res_p1["val_receiver_changed_from_tfb1"] is True
    assert res_p1["integrity_checks"]["val_wrong_q_reorder"]["passed"] is True
    assert res_p1["integrity_checks"]["null_h1"]["passed"] is True

    # 4. Expired deadline fails closed with NO fallback
    out_to = tmp_path / "run_timeout"
    out_to.mkdir()
    log_to = Progress(out_to)
    files_to = {"plan.json": atomic(out_to / "plan.json", {"test": True})}
    with pytest.raises(ValueError, match="deadline"):
        ex.run(
            model,
            tok,
            panel,
            recon,
            out_to,
            log_to,
            monotonic() - 1.0,
            files_to,
            diag_decision=_dummy_diag_decision("P0"),
            epochs=1,
            rank=4,
            n_draws=500,
        )
    assert not (out_to / "report.json").exists()


def test_planted_recon_mutation_and_pre_eval_seal_tampers_fail_before_eval(tmp_path, monkeypatch):
    """Live RES-RECON mutation, val_copy.npz tamper, or ridge_init.json tamper MUST fail with ZERO eval forwards."""
    model = tiny_qwen(seed=53, num_layers=4, hidden_size=16, vocab_size=400)
    panel, tok = compact_exit2b_panel(p_branch="P0")
    monkeypatch.setattr(tfb1_metrics, "VAL_COPY_FLOOR", 0.0)
    monkeypatch.setattr(tfb1_metrics, "VAL_WRONG_Q_MAX", 1.01)
    orig_atomic = ex.atomic

    # Case A: live RES-RECON mutation
    recon_a = tiny_recon(dim=16, rank=4)
    out_a = tmp_path / "run_recon_mut"
    out_a.mkdir()
    files_a = {"plan.json": atomic(out_a / "plan.json", {"test": True})}

    def mutate_recon(path, obj):
        res = orig_atomic(path, obj)
        if Path(path).name == "val_report.json":
            with torch.no_grad():
                recon_a.b.add_(0.5)
        return res

    monkeypatch.setattr(ex, "atomic", mutate_recon)
    with pytest.raises(ValueError, match="RES-RECON live state drift"):
        ex.run(
            model, tok, panel, recon_a, out_a, Progress(out_a), monotonic() + 120.0, files_a,
            diag_decision=_dummy_diag_decision("P0"), epochs=1, rank=4, n_draws=500,
        )
    assert not (out_a / "text-h1.npz").exists()
    monkeypatch.setattr(ex, "atomic", orig_atomic)

    # Case B: sealed ridge_init.json altered before eval
    recon_b = tiny_recon(dim=16, rank=4)
    out_b = tmp_path / "run_ridge_tamper"
    out_b.mkdir()
    files_b = {"plan.json": atomic(out_b / "plan.json", {"test": True})}

    def tamper_ridge(path, obj):
        res = orig_atomic(path, obj)
        if Path(path).name == "val_report.json":
            with (out_b / "ridge_init.json").open("ab") as f:
                f.write(b" ")
        return res

    monkeypatch.setattr(ex, "atomic", tamper_ridge)
    with pytest.raises(ValueError):
        ex.run(
            model, tok, panel, recon_b, out_b, Progress(out_b), monotonic() + 120.0, files_b,
            diag_decision=_dummy_diag_decision("P0"), epochs=1, rank=4, n_draws=500,
        )
    assert not (out_b / "text-h1.npz").exists()
    monkeypatch.setattr(ex, "atomic", orig_atomic)

    # Case C: sealed val_copy.npz altered before eval
    recon_c = tiny_recon(dim=16, rank=4)
    out_c = tmp_path / "run_val_tamper"
    out_c.mkdir()
    files_c = {"plan.json": atomic(out_c / "plan.json", {"test": True})}

    def tamper_val(path, obj):
        res = orig_atomic(path, obj)
        if Path(path).name == "val_report.json":
            with (out_c / "val_copy.npz").open("ab") as f:
                f.write(b"\x00")
        return res

    monkeypatch.setattr(ex, "atomic", tamper_val)
    with pytest.raises(ValueError):
        ex.run(
            model, tok, panel, recon_c, out_c, Progress(out_c), monotonic() + 120.0, files_c,
            diag_decision=_dummy_diag_decision("P0"), epochs=1, rank=4, n_draws=500,
        )
    assert not (out_c / "text-h1.npz").exists()


def test_log_measure_forwards_p_branch_and_mismatched_branch_fails_closed(tmp_path):
    """Regression for #5090/#5092/#5093: build has no P0 default, log.measure uses partial, run checks branch."""
    import inspect
    from functools import partial

    assert inspect.signature(inputs.build).parameters["p_branch"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        inputs.build(object())

    seen = {}

    def stub_build(tok, *, p_branch, strict_pins=True):
        seen["p_branch"] = p_branch
        seen["strict_pins"] = strict_pins
        return {"p_branch": p_branch}

    log = Progress(tmp_path)
    # Without partial, Progress.measure swallows kwargs as log fields and fails on required p_branch!
    with pytest.raises(TypeError):
        log.measure("inputs_bad", stub_build, object(), p_branch="P1", strict_pins=True)

    panel_out, _ = log.measure(
        "inputs",
        partial(stub_build, object(), p_branch="P1", strict_pins=True),
        p_branch="P1",
    )
    assert seen == {"p_branch": "P1", "strict_pins": True}
    assert panel_out["p_branch"] == "P1"

    model = tiny_qwen(seed=41, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel_p0, tok_p0 = compact_exit2b_panel(p_branch="P0")
    out = tmp_path / "mismatch_branch"
    out.mkdir()
    with pytest.raises(ValueError, match="panel vs diag p_branch drift"):
        ex.run(
            model,
            tok_p0,
            panel_p0,
            recon,
            out,
            Progress(out),
            monotonic() + 60.0,
            {},
            diag_decision=_dummy_diag_decision("P1"),
            epochs=0,
            rank=4,
            n_draws=100,
        )


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build_p0_and_p1():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    for branch, exp_tr, exp_va in (("P0", 80, 20), ("P1", 480, 40)):
        panel = inputs.build(tok, p_branch=branch, strict_pins=True)
        d1 = digest(panel)
        assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
        assert panel["audit"]["n_eligible_tokenizer_words"] == protocol.EXPECTED_ELIGIBLE
        assert panel["audit"]["train_words_sha256"] == protocol.TRAIN_4000_SHA
        assert len(panel["train_contexts"]) == protocol.N_TRAIN_CONTEXTS
        assert len(panel["val_contexts"]) == protocol.N_VAL_CONTEXTS
        assert len(panel["train_h2_neutral"]) == exp_tr
        assert len(panel["val_h2_neutral"]) == exp_va
        assert len(panel["train_sem_prompts"]) == protocol.EXPECTED_TRAIN_SEM_KEYS
        assert len(panel["val_sem_prompts"]) == protocol.EXPECTED_VAL_SEM_KEYS
        assert panel["spans"]["sem_len"] == protocol.SEM_LEN
        assert panel["spans"]["h2_slot"] == protocol.H2_SLOT
