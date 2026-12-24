"""CPU unit and integration tests for Step 4c single-turn frozen K/V word-slot transplant."""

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
from slrn.adapter.stage2_fresh.inputs import digest
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_kv_transplant import (
    experiment as ex,
    inference as inf,
    inputs,
    metrics,
    protocol,
    runner,
)
from slrn.adapter.stage2_latent_foldback.inputs import (
    COMPLEMENTARY_PAIRINGS,
    _cyclic_shift_plus1,
)
from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
from slrn.adapter.stage2_semantic_slot.inputs import POOLS, draw as step1_draw


def tiny_qwen(seed=31, num_layers=4, hidden_size=16, vocab_size=400):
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
    torch.manual_seed(7)
    mod = ResidualRecon(dim, rank=rank, mu=torch.zeros(dim), device=torch.device("cpu"))
    mod.eval().requires_grad_(False)
    return mod


class _MiniDecodeTok:
    def __init__(self, tok_to_word):
        self.tok_to_word = dict(tok_to_word)

    def decode(self, ids):
        (tid,) = ids
        return " " + self.tok_to_word.get(int(tid), f"tok{tid}")


def compact_transplant_panel():
    """Compact Step 4c panel preserving exact 30 banks, 120 H1, 960 H2 rows, cross-pair PERM-H1, and 3 offsets."""
    eval_nouns = [w for cat in protocol.CATEGORIES for w in POOLS[cat]]
    eval_tokens = {w: i + 1 for i, w in enumerate(eval_nouns)}
    for idx, cat in enumerate(protocol.CATEGORIES):
        eval_tokens[cat] = 121 + idx
    for idx, let in enumerate(protocol.LETTERS):
        eval_tokens[let] = 126 + idx
    eval_tokens["unknown"] = 125

    pair_list = []
    pair_groups = {}
    for p, (pair, options) in enumerate(step1_draw()):
        key = tuple(sorted((pair[0][0], pair[1][0])))
        entry = {
            "pair_idx": p,
            "options": list(options),
            "members": [
                {
                    "role": 0,
                    "word": pair[0][1],
                    "label": pair[0][0],
                    "token": eval_tokens[pair[0][1]],
                    "step1_donor": p * 16,
                },
                {
                    "role": 1,
                    "word": pair[1][1],
                    "label": pair[1][0],
                    "token": eval_tokens[pair[1][1]],
                    "step1_donor": p * 16 + 2,
                },
            ],
        }
        pair_list.append(entry)
        pair_groups.setdefault(key, []).append(entry)

    rng = Random(protocol.BANK_SEED)
    short_donors = {}
    banks = []
    h1_rows = []
    donor_to_h1 = {}
    pair_to_bank = {}

    # Compact H1 width = 20 (colon=19, mhat=20), H2 slot = 8 (prefix44->8, prefix45->9, suffix->6)
    # -> offset_native=0, offset_latent=19-8=11, offset_text=20-8=12!
    h1_slots = [5, 7, 9, 11]

    def mk_h1(b_tag, slot_toks, q_tok):
        return [
            200, 201, 202, 203, b_tag,
            slot_toks[0], 210, slot_toks[1], 210, slot_toks[2], 210, slot_toks[3], 211,
            215, q_tok, 219, 220, 221, 222, 223,
        ]

    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng.shuffle(ga)
        rng.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bid = len(banks)
            num = protocol.EVAL_BANK_OFFSET + bid
            entries = [
                {**pa["members"][0], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pa["members"][1], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pb["members"][0], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
                {**pb["members"][1], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
            ]
            rng.shuffle(entries)
            words = [e["word"] for e in entries]
            labels = [e["label"] for e in entries]
            perm_words = _cyclic_shift_plus1(words)
            perm_labels = _cyclic_shift_plus1(labels)
            donor_keys = []
            for e in entries:
                dk = f"{num}:{e['word']}"
                if dk not in short_donors:
                    short_donors[dk] = {
                        "number": num,
                        "word": e["word"],
                        "token": e["token"],
                        "ids": [300, 301, 302, 303, 240 + bid, e["token"]],
                    }
                donor_keys.append(dk)
            perm_donor_keys = _cyclic_shift_plus1(donor_keys)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
            w_toks = [eval_tokens[w] for w in words]
            pw_toks = [eval_tokens[w] for w in perm_words]
            b_tag = 240 + bid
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
                    "donor_keys": donor_keys,
                    "perm_donor_keys": perm_donor_keys,
                    "opp_slots": opp_slots,
                    "noq_true": mk_h1(b_tag, w_toks, 125),
                    "noq_neutral": mk_h1(b_tag, [125] * 4, 125),
                    "slot_positions": h1_slots,
                }
            )
            for q, e in enumerate(entries):
                hid = bid * 4 + q
                opp_hid = bid * 4 + opp_slots[q]
                q_tok = eval_tokens[protocol.LETTERS[q]]
                donor_to_h1[e["step1_donor"]] = hid
                h1_rows.append(
                    {
                        "h1_id": hid,
                        "bank_id": bid,
                        "number": num,
                        "slot_q": q,
                        "opp_slot": opp_slots[q],
                        "opp_h1_id": opp_hid,
                        "pair_idx": e["pair_idx"],
                        "pair_in_bank": e["pair_in_bank"],
                        "h2_number": 100 + e["pair_idx"],
                        "step1_donor": e["step1_donor"],
                        "word": e["word"],
                        "label": e["label"],
                        "gold": e["token"],
                        "perm_word": perm_words[q],
                        "perm_label": perm_labels[q],
                        "perm_gold": eval_tokens[perm_words[q]],
                        "true": mk_h1(b_tag, w_toks, q_tok),
                        "neutral": mk_h1(b_tag, [125] * 4, q_tok),
                        "perm_true": mk_h1(b_tag, pw_toks, q_tok),
                        "slot_positions": h1_slots,
                        "donor_keys": donor_keys,
                        "perm_donor_keys": perm_donor_keys,
                        "h2_neutral45": [310, 311, 312, 313, 314, 315, 316, 320 + e["pair_idx"], 125],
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
                    n45 = list(h1["h2_neutral45"])
                    suf = [380, 381 + rot, eval_tokens[opts[0]], eval_tokens[opts[1]], 390 + j, 395]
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
                            "word_token": m["token"],
                            "label": m["label"],
                            "provenance": "unseen",
                            "gold": m["token"] if task == "copy" else eval_tokens[m["label"]],
                            "perm_word": h1["perm_word"],
                            "perm_word_token": eval_tokens[h1["perm_word"]],
                            "perm_label": h1["perm_label"],
                            "perm_gold": (
                                eval_tokens[h1["perm_word"]]
                                if task == "copy"
                                else eval_tokens[h1["perm_label"]]
                            ),
                            "neutral45": n45,
                            "suffix22": suf,
                            "true": n45[:8] + [m["token"]] + suf,
                            "neutral": n45 + suf,
                        }
                    )
            opts = opts[1:] + opts[:1]

    spans = {
        "h1_width": 20,
        "h1_slots": h1_slots,
        "h1_colon_pos": 19,
        "h1_mhat_pos": 20,
        "h2_len": 15,
        "h2_slot": 8,
        "h2_prefix_len": 9,
        "h2_suffix_len": 6,
        "short_slot": 5,
        "offset_native": 0,
        "offset_latent": 11,
        "offset_text": 12,
    }
    tok_to_word = {t: w for w, t in eval_tokens.items()}
    panel = {
        "eval_tokens": eval_tokens,
        "candidates": {
            "copy": [eval_tokens[w] for w in eval_nouns],
            "category": [eval_tokens[c] for c in protocol.CATEGORIES],
        },
        "spans": spans,
        "short_donors": short_donors,
        "banks": banks,
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
        "audit": {"n_banks": 30, "n_h1": 120, "n_h2_rows": 960, "spans": spans},
    }
    return panel, _MiniDecodeTok(tok_to_word)


def _synth_h1_scores(rows, candidates, *, gold_key="gold", wrong_ids=()):
    wrong = set(wrong_ids)
    g = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    c = np.asarray(candidates, dtype=np.int64)
    z = np.full((len(rows), len(c)), -5.0, dtype=np.float32)
    top = g.copy()
    forced = g.copy()
    other = np.full(len(rows), -5.0, dtype=np.float32)
    other_id = np.where(g != c[0], c[0], c[1])
    for i, tok in enumerate(g):
        pos = int(np.where(c == tok)[0][0])
        alt_pos = 1 if pos == 0 else 0
        alt_tok = int(c[alt_pos])
        if i in wrong:
            z[i, pos] = -2.0
            z[i, alt_pos] = 5.0
            top[i] = alt_tok
            forced[i] = alt_tok
            other[i] = 5.0
            other_id[i] = alt_tok
        else:
            z[i, pos] = 5.0
            other_id[i] = alt_tok
    lse = np.log(np.exp(z).sum(axis=1)).astype(np.float32)
    good_z = z[np.arange(len(rows)), np.array([int(np.where(c == t)[0][0]) for t in g])]
    return {
        "gold": g,
        "candidate": z,
        "top": top,
        "top_logit": np.full(len(rows), 5.0, dtype=np.float32),
        "other": other,
        "other_id": other_id,
        "ties": np.ones(len(rows), dtype=np.int64),
        "lse": lse,
        "nll": (lse - good_z).astype(np.float32),
        "forced": forced,
        "forced_ties": np.ones(len(rows), dtype=np.int64),
        "margin": (good_z - other).astype(np.float32),
        "forced_margin": (good_z - other).astype(np.float32),
    }


def _synth_h2_from_preds(panel, top_tokens, *, gold_key="gold", chain_invalid=None):
    rows = panel["h2_rows"]
    g = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    top = np.asarray(top_tokens, dtype=np.int64)
    out = {
        "gold": g,
        "top": top.copy(),
        "top_logit": np.full(len(rows), 5.0, dtype=np.float32),
        "other": np.empty(len(rows), dtype=np.float32),
        "other_id": np.empty(len(rows), dtype=np.int64),
        "ties": np.ones(len(rows), dtype=np.int64),
        "lse": np.empty(len(rows), dtype=np.float32),
        "nll": np.empty(len(rows), dtype=np.float32),
        "forced": top.copy(),
        "forced_ties": np.ones(len(rows), dtype=np.int64),
        "margin": np.empty(len(rows), dtype=np.float32),
        "forced_margin": np.empty(len(rows), dtype=np.float32),
    }
    for j, task in enumerate(("copy", "category")):
        c = np.asarray(panel["candidates"][task], dtype=np.int64)
        z = np.full((len(rows) // 2, len(c)), -5.0, dtype=np.float32)
        gt = g[j::2]
        tt = top[j::2]
        for k in range(len(gt)):
            t_pos = int(np.where(c == tt[k])[0][0])
            g_pos = int(np.where(c == gt[k])[0][0])
            z[k, t_pos] = 5.0
            if t_pos == g_pos:
                alt_pos = 1 if g_pos == 0 else 0
                out["other"][j + 2 * k] = -5.0
                out["other_id"][j + 2 * k] = int(c[alt_pos])
            else:
                out["other"][j + 2 * k] = 5.0
                out["other_id"][j + 2 * k] = int(tt[k])
        lse = np.log(np.exp(z).sum(axis=1)).astype(np.float32)
        good_z = z[np.arange(len(gt)), np.array([int(np.where(c == t)[0][0]) for t in gt])]
        out[f"{task}_logits"] = z
        out["lse"][j::2] = lse
        out["nll"][j::2] = (lse - good_z).astype(np.float32)
        out["margin"][j::2] = (good_z - out["other"][j::2]).astype(np.float32)
        out["forced_margin"][j::2] = out["margin"][j::2].copy()
    if chain_invalid is not None:
        out["chain_invalid"] = np.asarray(chain_invalid, dtype=bool)
    return out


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


def test_protocol_pins_admit_and_bootstrap_draws():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-kv-transplant.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")
    assert metrics.draws(30, 200000).shape == (200000, 30)


def test_perm_h1_freezes_original_receiver_across_624_cross_pair_rows():
    """Verify #4898 pt 2: 78/120 moved nouns (624/960 rows) cross pairs while keeping original receivers & orders."""
    panel, _ = compact_transplant_panel()
    word_to_pair = {r["word"]: r["pair_idx"] for r in panel["h1_rows"]}
    cross_pair_h1 = sum(
        1 for r in panel["h1_rows"] if word_to_pair[r["perm_word"]] != r["pair_idx"]
    )
    cross_pair_h2 = sum(
        1 for r in panel["h2_rows"] if word_to_pair[r["perm_word"]] != r["pair_idx"]
    )
    assert cross_pair_h1 == 78
    assert cross_pair_h2 == 624
    # Recomputed perm_position differs from original position on all 480 category rows!
    cat_changed = sum(
        1 for r in panel["h2_rows"] if r["task"] == "category" and r["perm_position"] != r["position"]
    )
    assert cat_changed == 480


def test_asymmetric_h1_miss_wrong_q_text_mask_and_verdict_rules():
    """Verify #4900 pt 4: WRONG-Q-TEXT joins by opp_h1_id (not h1_id!), PASS_LATENT stands if TEXT misses, TEXT-COLON cannot rescue."""
    panel, _ = compact_transplant_panel()
    index30 = metrics.draws(30, 500)

    # Asymmetric single H1 miss on h1_id=0 (its opponent opp_h1_id != 0 is a HIT!).
    opp0 = panel["h1_rows"][0]["opp_h1_id"]
    assert opp0 != 0
    h1_scores = _synth_h1_scores(panel["h1_rows"], panel["candidates"]["copy"], wrong_ids={0})
    perm_h1_scores = _synth_h1_scores(
        panel["h1_rows"], panel["candidates"]["copy"], gold_key="perm_gold", wrong_ids={1}
    )

    exp_mask_h1 = np.asarray([r["h1_id"] == 0 for r in panel["h2_rows"]], dtype=bool)
    exp_mask_opp = np.asarray([r["opp_h1_id"] == 0 for r in panel["h2_rows"]], dtype=bool)
    exp_mask_perm = np.asarray([r["h1_id"] == 1 for r in panel["h2_rows"]], dtype=bool)
    assert not np.array_equal(exp_mask_h1, exp_mask_opp)

    gold_preds = [r["gold"] for r in panel["h2_rows"]]
    opp_preds = [panel["h2_rows"][r["opponent_row"]]["gold"] for r in panel["h2_rows"]]
    perm_preds = [r["perm_gold"] for r in panel["h2_rows"]]
    null_preds = [
        panel["candidates"]["copy"][0] if r["task"] == "copy" else panel["candidates"]["category"][0]
        for r in panel["h2_rows"]
    ]

    def _mk_data(lat_ok=True, txt_ok=True, tcol_ok=True):
        lat_p = gold_preds if lat_ok else opp_preds
        lat_wq_p = opp_preds if lat_ok else gold_preds
        txt_p = gold_preds if txt_ok else opp_preds
        txt_wq_p = opp_preds if txt_ok else gold_preds
        tcol_p = gold_preds if tcol_ok else opp_preds
        tcol_wq_p = opp_preds if tcol_ok else gold_preds
        return {
            "TEXT-H1": h1_scores,
            "PERM-TEXT-H1": perm_h1_scores,
            "KV-SELF-NATIVE": _synth_h2_from_preds(panel, gold_preds, chain_invalid=exp_mask_h1),
            "KV-SELF-OFFSET-21": _synth_h2_from_preds(panel, gold_preds, chain_invalid=exp_mask_h1),
            "KV-SELF-OFFSET-22": _synth_h2_from_preds(panel, gold_preds, chain_invalid=exp_mask_h1),
            "KV-TRANSPLANT-LATENT": _synth_h2_from_preds(panel, lat_p),
            "WRONG-Q-LATENT": _synth_h2_from_preds(panel, lat_wq_p),
            "PERM-H1-LATENT": _synth_h2_from_preds(panel, perm_preds if lat_ok else null_preds, gold_key="perm_gold"),
            "KV-NULL-LATENT": _synth_h2_from_preds(panel, null_preds),
            "KV-TRANSPLANT-TEXT-COLON": _synth_h2_from_preds(panel, tcol_p),
            "WRONG-Q-TEXT-COLON": _synth_h2_from_preds(panel, tcol_wq_p),
            "PERM-H1-TEXT-COLON": _synth_h2_from_preds(panel, perm_preds if tcol_ok else null_preds, gold_key="perm_gold"),
            "KV-NULL-TEXT-COLON": _synth_h2_from_preds(panel, null_preds),
            "KV-TRANSPLANT-TEXT": _synth_h2_from_preds(panel, txt_p, chain_invalid=exp_mask_h1),
            "WRONG-Q-TEXT": _synth_h2_from_preds(panel, txt_wq_p, chain_invalid=exp_mask_opp),
            "PERM-H1-TEXT": _synth_h2_from_preds(panel, perm_preds if txt_ok else null_preds, gold_key="perm_gold", chain_invalid=exp_mask_perm),
            "KV-NULL-TEXT": _synth_h2_from_preds(panel, null_preds),
        }

    meta = {
        a: {
            "provenance_verified": True,
            "slot_hash_verified": True,
            "noun_id_excluded": True,
            "opposing_logits_equal": True,
            "reordered_logits_equal": True,
        }
        for a in protocol.ALL_ARMS
    }
    replay_ok = {k: {"passed": True} for k in ("offset_0", "offset_21", "offset_22")}
    sp_ok = {"passed": True}
    pref_ok = {"passed": True}

    # 1. PASS_LATENT stands even if KV-TRANSPLANT-TEXT misses!
    r_lat_only = metrics.recount_full(
        panel, _mk_data(lat_ok=True, txt_ok=False, tcol_ok=False), meta, replay_ok, sp_ok, pref_ok, index30
    )
    assert r_lat_only["interpretation"] == "PASS_LATENT"
    assert r_lat_only["exit2_trigger_fired"] is False
    # Verify forced counts are masked on KV-SELF-NATIVE (1 H1 miss -> 4 copy + 4 category rows invalidated).
    assert r_lat_only["positive_controls"]["KV-SELF-NATIVE"]["copy"]["forced"]["hits"] == 476
    assert r_lat_only["positive_controls"]["KV-SELF-NATIVE"]["category"]["forced"]["hits"] == 476

    # 2. TEXT_ONLY_EXIT2_TRIGGER when TEXT passes and LATENT misses (even if descriptive TEXT-COLON passes!).
    r_trig = metrics.recount_full(
        panel, _mk_data(lat_ok=False, txt_ok=True, tcol_ok=True), meta, replay_ok, sp_ok, pref_ok, index30
    )
    assert r_trig["interpretation"] == "TEXT_ONLY_EXIT2_TRIGGER"
    assert r_trig["exit2_trigger_fired"] is True
    assert r_trig["diagnostic_text_colon"]["passed"] is True

    # 3. FAIL_BOTH_CARRIERS when both LATENT and TEXT miss (descriptive TEXT-COLON cannot rescue!).
    r_fail = metrics.recount_full(
        panel, _mk_data(lat_ok=False, txt_ok=False, tcol_ok=True), meta, replay_ok, sp_ok, pref_ok, index30
    )
    assert r_fail["interpretation"] == "FAIL_BOTH_CARRIERS"
    assert r_fail["exit2_trigger_fired"] is False

    # 4. Asymmetric WRONG-Q-TEXT mask check: using h1_id instead of opp_h1_id MUST fail closed!
    bad_wq_mask = _mk_data(lat_ok=True, txt_ok=True)
    bad_wq_mask["WRONG-Q-TEXT"]["chain_invalid"] = exp_mask_h1.copy()
    with pytest.raises(ValueError, match="chain_invalid mask mismatch"):
        metrics.recount_full(panel, bad_wq_mask, meta, replay_ok, sp_ok, pref_ok, index30)

    # 5. Adding unexpected chain_invalid to unmasked LATENT or TEXT-COLON MUST fail closed!
    bad_lat_mask = _mk_data(lat_ok=True, txt_ok=True)
    bad_lat_mask["KV-TRANSPLANT-LATENT"]["chain_invalid"] = exp_mask_h1.copy()
    with pytest.raises(ValueError, match="unexpected chain_invalid"):
        metrics.recount_full(panel, bad_lat_mask, meta, replay_ok, sp_ok, pref_ok, index30)


def test_end_to_end_rehearsal_and_replay_fail_closed(tmp_path, monkeypatch):
    model = tiny_qwen(seed=73, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_transplant_panel()
    out = tmp_path / "run_4c"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    res = ex.run(model, tok, panel, recon, out, log, monotonic() + 120.0, files, n_draws=500)
    # Random tiny_qwen fails text ceilings -> inconclusive, while ALL integrity/replay/provenance/null/reorder checks PASS!
    assert res["interpretation"] == "inconclusive"
    s1 = res["stage1_checks"]
    assert s1["replay_all"]["passed"] is True
    assert s1["replay_offset_0"]["native_split_vs_restored_exact"] is True
    assert s1["replay_offset_21"]["native_split_vs_restored_exact"] is True
    assert s1["replay_offset_22"]["native_split_vs_restored_exact"] is True
    assert s1["h1_self_patch"]["passed"] is True
    assert s1["prefix45_only_slot44_varies"]["passed"] is True
    assert s1["noncarrier_and_slot_provenance"]["passed"] is True
    assert s1["kv_null_latent"]["passed"] is True
    assert s1["kv_null_text_colon"]["passed"] is True
    assert s1["kv_null_text"]["passed"] is True
    assert s1["wrong_q_reorder_latent"]["passed"] is True
    assert s1["wrong_q_reorder_text_colon"]["passed"] is True
    assert s1["wrong_q_reorder_text"]["passed"] is True
    assert (out / "perm-text-h1.npz").is_file()
    assert (out / "donor-sources.json").is_file()
    ds = json.loads((out / "donor-sources.json").read_text())
    assert ds["LATENT"]["source_seq_len"] == panel["spans"]["h1_colon_pos"] + 1
    assert ds["TEXT"]["source_seq_len"] == panel["spans"]["h1_mhat_pos"] + 1
    assert len(ds["LATENT"]["hashes"]) == 120 and len(ds["LATENT_NULL"]["hashes"]) == 30

    # Verify runner.finish seals completed.json & report.json cleanly.
    res.update(plan_sha256=files.pop("plan.json"), files=files)
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()

    # Verify replay gate fails closed on offset 21 while writing replay.json!
    out2 = tmp_path / "run_fail_closed"
    out2.mkdir()
    log2 = Progress(out2)
    files2 = {"plan.json": atomic(out2 / "plan.json", {"test": True})}
    orig_rep = inf.check_kv_replay_identities

    def bad_replay(m, rows, plen, *, rope_offset, **kw):
        d = orig_rep(m, rows, plen, rope_offset=rope_offset, **kw)
        if rope_offset == panel["spans"]["offset_latent"]:
            d["passed"] = False
        return d

    monkeypatch.setattr(inf, "check_kv_replay_identities", bad_replay)
    with pytest.raises(ValueError, match="kv replay gate failed"):
        ex.run(model, tok, panel, recon, out2, log2, monotonic() + 120.0, files2, n_draws=500)
    assert (out2 / "replay.json").is_file()
    assert not (out2 / "arm-KV-SELF-NATIVE.npz").exists()


def test_latent_h1_never_calls_lm_head_and_gate1_offset_perturbation(monkeypatch):
    """Prove LATENT-H1 extraction never calls lm_head and Gate 1 catches -1 position shift on offset 21."""
    model = tiny_qwen(seed=79, num_layers=4, hidden_size=16, vocab_size=400)
    panel, _ = compact_transplant_panel()
    sp = panel["spans"]
    in_depth = 2

    def forbid_lm_head(*args, **kwargs):
        raise RuntimeError("lm_head forbidden on LATENT-H1")

    monkeypatch.setattr(model.lm_head, "forward", forbid_lm_head)
    donors = torch.randn((8, 4, 16), dtype=torch.bfloat16)
    kv_lat = inf.extract_prefix_kv(
        model,
        [r["neutral"] for r in panel["h1_rows"][:8]],
        rope_offset=0,
        in_depth=in_depth,
        donor_slots=donors,
        slot_positions=sp["h1_slots"],
        return_logits=False,
    )
    slot = inf.slice_slot_kv(kv_lat, sp["h1_colon_pos"])
    assert len(inf.carrier_hashes(slot)) == 8
    monkeypatch.undo()

    full16 = [r["true"] for r in panel["h2_rows"][:16]]
    ok = inf.check_kv_replay_identities(model, full16, sp["h2_prefix_len"], rope_offset=sp["offset_latent"])
    assert ok["passed"] is True and ok["native_split_vs_restored_max_diff"] == 0.0

    orig_suf = inf.run_suffix_with_kv

    def shifted_suf(m, pk, pv, srows, *, rope_offset, **kw):
        return orig_suf(m, pk, pv, srows, rope_offset=rope_offset - 1, **kw)

    monkeypatch.setattr(inf, "run_suffix_with_kv", shifted_suf)
    bad = inf.check_kv_replay_identities(model, full16, sp["h2_prefix_len"], rope_offset=sp["offset_latent"])
    assert bad["native_kv_exact"] is True
    assert bad["native_logits_exact"] is False
    assert bad["native_receipt_exact"] is False
    assert bad["passed"] is False


def test_planted_slice_slot_shift_fails_before_scoring(tmp_path, monkeypatch):
    """Regression for #4923: a planted 1-column shift in slice_slot_kv (65->64 / 19->18) fails before scoring."""
    model = tiny_qwen(seed=83, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_transplant_panel()
    out = tmp_path / "run_shifted_slice"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    orig_slice = inf.slice_slot_kv
    calls = {"n": 0}

    def shifted_first_slice(kv, slot_idx):
        calls["n"] += 1
        if calls["n"] == 1:
            return orig_slice(kv, slot_idx - 1)
        return orig_slice(kv, slot_idx)

    monkeypatch.setattr(inf, "slice_slot_kv", shifted_first_slice)
    with pytest.raises(ValueError, match="slot-44 donor carrier hash mismatch"):
        ex.run(model, tok, panel, recon, out, log, monotonic() + 120.0, files, n_draws=500)
    assert not (out / "arm-KV-TRANSPLANT-LATENT.npz").exists()


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    panel = inputs.build(tok)
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    sp = panel["spans"]
    assert sp["h1_width"] == 66
    assert sp["h1_slots"] == [36, 41, 46, 51]
    assert sp["h1_colon_pos"] == 65
    assert sp["h1_mhat_pos"] == 66
    assert sp["h2_len"] == 67
    assert sp["h2_slot"] == 44
    assert sp["h2_prefix_len"] == 45
    assert sp["h2_suffix_len"] == 22
    assert sp["offset_native"] == 0
    assert sp["offset_latent"] == 21
    assert sp["offset_text"] == 22
