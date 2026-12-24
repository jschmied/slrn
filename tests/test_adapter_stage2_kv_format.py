"""CPU unit and integration tests for Step 4b-F two-turn text-only format check."""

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
from slrn.adapter.stage2_kv_format import (
    experiment as ex,
    inference as inf,
    inputs,
    metrics,
    protocol,
    runner,
)
from slrn.adapter.stage2_latent_foldback.inputs import COMPLEMENTARY_PAIRINGS
from slrn.adapter.stage2_semantic_slot.inputs import POOLS, draw as step1_draw


def tiny_qwen(seed=26, num_layers=4, hidden_size=16, vocab_size=400):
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


class _MiniDecodeTok:
    def __init__(self, tok_to_word):
        self.tok_to_word = dict(tok_to_word)

    def decode(self, ids):
        (tid,) = ids
        return " " + self.tok_to_word.get(int(tid), f"tok{tid}")


def compact_format_panel():
    """Compact Step 4b-F panel preserving exact 30 banks, 15 clusters, 120 copy, 480 category rows."""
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
    raw_banks = []
    pair_to_bank = {}
    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng.shuffle(ga)
        rng.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bid = len(raw_banks)
            entries = [
                {**pa["members"][0], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pa["members"][1], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pb["members"][0], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
                {**pb["members"][1], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
            ]
            rng.shuffle(entries)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
            pair_to_bank[pa["pair_idx"]] = (bid, 0)
            pair_to_bank[pb["pair_idx"]] = (bid, 1)
            raw_banks.append(
                {
                    "bank_id": bid,
                    "cluster_id": bid // 2,
                    "decoy_bank_id": bid ^ 1,
                    "number": protocol.EVAL_BANK_OFFSET + bid,
                    "pair_indices": [pa["pair_idx"], pb["pair_idx"]],
                    "entries": entries,
                    "words": [e["word"] for e in entries],
                    "labels": [e["label"] for e in entries],
                    "opp_slots": opp_slots,
                }
            )

    sys_ids = [200, 201, 202, 203]
    suffix_ids = [220, 221, 222, 223, 224, 225]
    delim_id = 219
    h1_slots = [5, 7, 9, 11]
    copy_t2 = [350, 351, 352, 353, 354]  # width 5 (distinct from category width 7!)

    def mk_t1(num_tag, slot_toks, q_tok):
        return (
            sys_ids
            + [num_tag, slot_toks[0], 210, slot_toks[1], 210, slot_toks[2], 210, slot_toks[3], 211]
            + [215, q_tok, delim_id]
            + suffix_ids
        )

    banks = []
    h1_rows = []
    copy_rows = []
    donor_to_h1 = {}
    for rb in raw_banks:
        bid = rb["bank_id"]
        num = rb["number"]
        w_toks = [eval_tokens[w] for w in rb["words"]]
        b_tag = 240 + bid
        banks.append(
            {
                "bank_id": bid,
                "cluster_id": rb["cluster_id"],
                "decoy_bank_id": rb["decoy_bank_id"],
                "number": num,
                "pair_indices": rb["pair_indices"],
                "words": rb["words"],
                "labels": rb["labels"],
                "opp_slots": rb["opp_slots"],
                "noq_true": mk_t1(b_tag, w_toks, 125),
                "noq_neutral": mk_t1(b_tag, [125] * 4, 125),
            }
        )
        for q, e in enumerate(rb["entries"]):
            hid = bid * 4 + q
            opp_hid = bid * 4 + rb["opp_slots"][q]
            q_tok = eval_tokens[protocol.LETTERS[q]]
            donor_to_h1[e["step1_donor"]] = hid
            h1_rows.append(
                {
                    "h1_id": hid,
                    "bank_id": bid,
                    "cluster_id": rb["cluster_id"],
                    "number": num,
                    "slot_q": q,
                    "opp_slot": rb["opp_slots"][q],
                    "opp_h1_id": opp_hid,
                    "pair_idx": e["pair_idx"],
                    "role": e["role"],
                    "step1_donor": e["step1_donor"],
                    "word": e["word"],
                    "label": e["label"],
                    "gold": e["token"],
                    "true": mk_t1(b_tag, w_toks, q_tok),
                    "slot_positions": h1_slots,
                    "query_pos": 14,
                }
            )
            copy_rows.append(
                {
                    "row_idx": hid,
                    "h1_id": hid,
                    "opp_h1_id": opp_hid,
                    "bank_id": bid,
                    "cluster_id": rb["cluster_id"],
                    "pair_idx": e["pair_idx"],
                    "role": e["role"],
                    "word": e["word"],
                    "label": e["label"],
                    "position": "N/A",
                    "gold": e["token"],
                    "turn2": copy_t2,
                }
            )

    cat_rows = []
    for p, pinfo in enumerate(pair_list):
        opts = list(pinfo["options"])
        bid, _ = pair_to_bank[p]
        for rot in range(4):
            for role, m in enumerate(pinfo["members"]):
                hid = donor_to_h1[m["step1_donor"]]
                h1 = h1_rows[hid]
                idx = len(cat_rows)
                cat_rows.append(
                    {
                        "row_idx": idx,
                        "pair_idx": p,
                        "rotation": rot,
                        "role": role,
                        "bank_id": bid,
                        "cluster_id": bid // 2,
                        "h1_id": hid,
                        "opp_h1_id": h1["opp_h1_id"],
                        "opponent_row": idx ^ 1,
                        "order": " ".join(opts),
                        "options": list(opts),
                        "position": opts.index(m["label"]),
                        "word": m["word"],
                        "label": m["label"],
                        "gold": eval_tokens[m["label"]],
                        "turn2": [360, 361 + rot, 365, 366, 367, 368, 369],  # width 7
                    }
                )
            opts = opts[1:] + opts[:1]

    spans = {
        "h1_width": 22,
        "sys": [0, 4],
        "delim": 15,
        "suffix": [16, 22],
        "colon": 21,
        "slot_positions": h1_slots,
        "query_pos": 14,
        "m_hat_pos": 22,
        "turn2_start_text": 23,
        "copy_turn2_width": 5,
        "category_turn2_width": 7,
    }
    tok_to_word = {t: w for w, t in eval_tokens.items()}
    panel = {
        "eval_tokens": eval_tokens,
        "sys_ids": sys_ids,
        "candidates": {
            "copy": [eval_tokens[w] for w in eval_nouns],
            "category": [eval_tokens[c] for c in protocol.CATEGORIES],
        },
        "spans": spans,
        "banks": banks,
        "h1_rows": h1_rows,
        "copy_rows": copy_rows,
        "cat_rows": cat_rows,
        "audit": {
            "n_eval_nouns": 120,
            "n_banks": 30,
            "n_clusters": 15,
            "n_h1": 120,
            "n_copy_rows": 120,
            "n_category_rows": 480,
            "per_cluster_copy": 8,
            "per_cluster_category": 32,
            "per_cluster_quartets": 16,
            "single_token_verified": True,
            "spans": spans,
            "step1_data_sha256": protocol.STEP1_DATA,
            "banks_sha256": digest(banks),
        },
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


def test_protocol_pins_admit_and_bootstrap_draws():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-kv-format.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")
    assert metrics.draws(15, 200000).shape == (200000, 15)


def test_explicit_opp_h1_id_differs_from_xor1_and_cluster_counts():
    panel, _ = compact_format_panel()
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    # Confirm #4856 catch: h1_id ^ 1 would select the WRONG opponent on 76/120 rows!
    wrong_if_xor = sum(1 for r in panel["copy_rows"] if r["opp_h1_id"] != (r["h1_id"] ^ 1))
    assert wrong_if_xor == 76
    for c_id in range(15):
        assert sum(1 for r in panel["copy_rows"] if r["cluster_id"] == c_id) == 8
        assert sum(1 for r in panel["cat_rows"] if r["cluster_id"] == c_id) == 32


def test_h1_miss_invalidates_1_copy_and_4_category_rows():
    panel, _ = compact_format_panel()
    interval = metrics.intervals(metrics.draws(15, 500))

    def _perfect_scores(rows, candidates):
        g = np.asarray([r["gold"] for r in rows], dtype=np.int64)
        c = np.asarray(candidates, dtype=np.int64)
        z = np.full((len(rows), len(c)), -5.0, dtype=np.float32)
        for i, tok in enumerate(g):
            z[i, np.where(c == tok)[0][0]] = 5.0
        other_id = np.where(g != c[0], c[0], c[1])
        other = np.full(len(rows), -5.0, dtype=np.float32)
        lse = np.logaddexp(5.0, np.log(len(c) - 1) - 5.0).astype(np.float32)
        return {
            "gold": g,
            "candidate": z,
            "top": g.copy(),
            "top_logit": np.full(len(rows), 5.0, dtype=np.float32),
            "other": other,
            "other_id": other_id,
            "ties": np.ones(len(rows), dtype=np.int64),
            "lse": np.full(len(rows), lse, dtype=np.float32),
            "nll": np.full(len(rows), lse - 5.0, dtype=np.float32),
            "forced": g.copy(),
            "forced_ties": np.ones(len(rows), dtype=np.int64),
            "margin": np.full(len(rows), 10.0, dtype=np.float32),
            "forced_margin": np.full(len(rows), 10.0, dtype=np.float32),
        }

    cp = _perfect_scores(panel["copy_rows"], panel["candidates"]["copy"])
    ct = _perfect_scores(panel["cat_rows"], panel["candidates"]["category"])
    # Invalidate exactly one H1 selection (h1_id=0 -> 1 copy row, 4 category rows, 4 quartets, 1 pair)!
    cp["chain_invalid"] = np.asarray([r["h1_id"] == 0 for r in panel["copy_rows"]], dtype=bool)
    ct["chain_invalid"] = np.asarray([r["h1_id"] == 0 for r in panel["cat_rows"]], dtype=bool)
    s, _ = metrics.summarize_ceiling(panel, cp, ct, interval, allow_chain_invalid=True)
    assert s["copy"]["hits"] == 119 and s["copy"]["total"] == 120
    assert s["copy"]["forced"]["hits"] == 119 and s["copy"]["forced"]["total"] == 120
    assert s["copy"]["position"] == "N/A"
    assert s["category"]["hits"] == 476 and s["category"]["total"] == 480
    assert s["category"]["forced"]["hits"] == 476 and s["category"]["forced"]["total"] == 480
    assert s["all_four"]["hits"] == 236 and s["all_four"]["total"] == 240
    assert s["both_endpoints_correct"]["hits"] == 59 and s["both_endpoints_correct"]["total"] == 60
    assert set(s["category"]["by_position"]) == {"0", "1", "2", "3"}


def test_recount_full_enforces_chain_invalid_masks_and_reproduces_4864_flip():
    """Reproduce #4864 flip with pinned 200k draws and verify fail-closed enforcement on all 4 masks."""
    panel, _ = compact_format_panel()
    index15 = metrics.draws(15, 200000)

    def _scores(rows, candidates, wrong_indices=()):
        wrong = set(wrong_indices)
        g = np.asarray([r["gold"] for r in rows], dtype=np.int64)
        c = np.asarray(candidates, dtype=np.int64)
        z = np.full((len(rows), len(c)), -5.0, dtype=np.float32)
        top = g.copy()
        forced = g.copy()
        other = np.full(len(rows), -5.0, dtype=np.float32)
        other_id = np.where(g != c[0], c[0], c[1])
        top_logit = np.full(len(rows), 5.0, dtype=np.float32)
        margin = np.full(len(rows), 10.0, dtype=np.float32)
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
                top_logit[i] = 5.0
                margin[i] = -7.0
            else:
                z[i, pos] = 5.0
                other_id[i] = alt_tok
        lse = np.log(np.exp(z).sum(axis=1)).astype(np.float32)
        good_z = z[np.arange(len(rows)), np.array([int(np.where(c == t)[0][0]) for t in g])]
        return {
            "gold": g,
            "candidate": z,
            "top": top,
            "top_logit": top_logit,
            "other": other,
            "other_id": other_id,
            "ties": np.ones(len(rows), dtype=np.int64),
            "lse": lse,
            "nll": (lse - good_z).astype(np.float32),
            "forced": forced,
            "forced_ties": np.ones(len(rows), dtype=np.int64),
            "margin": margin,
            "forced_margin": margin.copy(),
        }

    # Exact #4864 flip scenario: H1 miss on h1_id=0; copy errors on opp_h1_id(0) + one complete pair in clusters 1..8.
    h1_scores = _scores(panel["h1_rows"], panel["candidates"]["copy"], wrong_indices={0})
    opp0 = panel["copy_rows"][0]["opp_h1_id"]
    copy_wrong = {opp0}
    for c_id in range(1, 9):
        first_in_c = next(r for r in panel["copy_rows"] if r["cluster_id"] == c_id)
        copy_wrong.add(first_in_c["row_idx"])
        copy_wrong.add(first_in_c["opp_h1_id"])
    assert len(copy_wrong) == 17  # 1 opponent in cluster 0 + 16 rows in clusters 1..8

    exp_cp_inv = np.asarray([r["h1_id"] == 0 for r in panel["copy_rows"]], dtype=bool)
    exp_ct_inv = np.asarray([r["h1_id"] == 0 for r in panel["cat_rows"]], dtype=bool)

    def _null_scores(rows, candidates):
        # Identical constant predictions across all rows -> opposing top/logits equal & 0/240 all_four.
        c = np.asarray(candidates, dtype=np.int64)
        g = np.asarray([r["gold"] for r in rows], dtype=np.int64)
        const_tok = int(c[0])
        z = np.full((len(rows), len(c)), -5.0, dtype=np.float32)
        z[:, 0] = 5.0
        lse = np.log(np.exp(z).sum(axis=1)).astype(np.float32)
        good_z = np.where(g == const_tok, 5.0, -5.0).astype(np.float32)
        other = np.where(g == const_tok, -5.0, 5.0).astype(np.float32)
        other_id = np.where(g == const_tok, int(c[1]), const_tok)
        return {
            "gold": g,
            "candidate": z,
            "top": np.full(len(rows), const_tok, dtype=np.int64),
            "top_logit": np.full(len(rows), 5.0, dtype=np.float32),
            "other": other,
            "other_id": other_id,
            "ties": np.ones(len(rows), dtype=np.int64),
            "lse": lse,
            "nll": (lse - good_z).astype(np.float32),
            "forced": np.full(len(rows), const_tok, dtype=np.int64),
            "forced_ties": np.ones(len(rows), dtype=np.int64),
            "margin": (good_z - other).astype(np.float32),
            "forced_margin": (good_z - other).astype(np.float32),
        }

    def _build_data():
        cp2 = _scores(panel["copy_rows"], panel["candidates"]["copy"], wrong_indices=copy_wrong)
        ct2 = _scores(panel["cat_rows"], panel["candidates"]["category"])
        cp2["chain_invalid"] = exp_cp_inv.copy()
        ct2["chain_invalid"] = exp_ct_inv.copy()
        cpm = {k: v.copy() for k, v in cp2.items()}
        ctm = {k: v.copy() for k, v in ct2.items()}
        return {
            "TEXT-H1": h1_scores,
            "TEXT-CHAIN-2TURN-copy": cp2,
            "TEXT-CHAIN-2TURN-category": ct2,
            "TEXT-CHAIN-MASKED-1B-copy": cpm,
            "TEXT-CHAIN-MASKED-1B-category": ctm,
            "TEXT-NULL-CHECK-copy": _null_scores(panel["copy_rows"], panel["candidates"]["copy"]),
            "TEXT-NULL-CHECK-category": _null_scores(
                panel["cat_rows"], panel["candidates"]["category"]
            ),
        }

    meta = {
        "TEXT-H1": {"name": "TEXT-H1"},
        "TEXT-CHAIN-2TURN-copy": {"provenance_verified": True},
        "TEXT-CHAIN-2TURN-category": {"provenance_verified": True},
        "TEXT-CHAIN-MASKED-1B-copy": {"provenance_verified": True},
        "TEXT-CHAIN-MASKED-1B-category": {"provenance_verified": True},
        "TEXT-NULL-CHECK-copy": {"provenance_verified": True, "opposing_logits_equal": True},
        "TEXT-NULL-CHECK-category": {"provenance_verified": True, "opposing_logits_equal": True},
    }
    replay_ok = {"copy": {"passed": True}, "category": {"passed": True}}

    res = metrics.recount_full(panel, _build_data(), meta, replay_ok, index15)
    assert res["text_chain_2turn"]["copy"]["hits"] == 102
    assert res["text_chain_2turn"]["copy"]["forced"]["hits"] == 102
    assert res["text_chain_2turn"]["category"]["hits"] == 476
    assert res["text_chain_2turn"]["category"]["forced"]["hits"] == 476
    assert abs(res["text_chain_2turn"]["copy"]["lb"] - (11.75 / 15.0)) < 1e-6  # 78.3333%
    assert res["interpretation"] == "FAIL_FORMAT"

    # Dropping OR zeroing ANY of the 4 chain_invalid masks MUST fail closed!
    for arm in (
        "TEXT-CHAIN-2TURN-copy",
        "TEXT-CHAIN-2TURN-category",
        "TEXT-CHAIN-MASKED-1B-copy",
        "TEXT-CHAIN-MASKED-1B-category",
    ):
        d_drop = _build_data()
        del d_drop[arm]["chain_invalid"]
        with pytest.raises(ValueError, match="missing required chain_invalid"):
            metrics.recount_full(panel, d_drop, meta, replay_ok, index15)

        d_zero = _build_data()
        d_zero[arm]["chain_invalid"] = np.zeros_like(d_zero[arm]["chain_invalid"])
        with pytest.raises(ValueError, match="chain_invalid mask mismatch"):
            metrics.recount_full(panel, d_zero, meta, replay_ok, index15)


def test_gate1_native_split_vs_restored_exact_and_non_gating_monolithic(monkeypatch):
    """Gate 1 (#4871) fails closed on cache/logit/receipt mismatch, while monolithic diff is logged non-gating."""
    model = tiny_qwen(seed=61, num_layers=4, hidden_size=16, vocab_size=400)
    panel, _ = compact_format_panel()
    sp = panel["spans"]
    p_len = sp["h1_width"] + 1
    keep = [*range(sp["sys"][1]), sp["colon"], sp["h1_width"]]
    copy_full = [
        panel["h1_rows"][r["h1_id"]]["true"] + [panel["h1_rows"][r["h1_id"]]["gold"]] + r["turn2"]
        for r in panel["copy_rows"][:16]
    ]

    ok = inf.check_kv_replay_identities(model, copy_full, p_len, keep)
    assert ok["passed"] is True
    assert ok["native_split_vs_restored_exact"] is True
    assert ok["native_kv_exact"] is True
    assert ok["native_logits_exact"] is True
    assert ok["native_receipt_exact"] is True
    assert ok["native_split_vs_restored_max_diff"] == 0.0
    assert isinstance(ok["full_vs_kv_argmax_disagreements"], int)

    # Monolithic direct mismatch is logged non-gating (copy width 23 BF16 SDPA case from kvf1).
    orig_direct = inf.run_direct_full_forward

    def shifted_direct(m, rows, **kw):
        z = orig_direct(m, rows, **kw).clone()
        z[0] = -z[0]
        z[1] = -z[1]
        z[2, 0] += 0.638671875
        return z

    monkeypatch.setattr(inf, "run_direct_full_forward", shifted_direct)
    non_gating = inf.check_kv_replay_identities(model, copy_full, p_len, keep)
    assert non_gating["passed"] is True
    assert non_gating["native_split_vs_restored_exact"] is True
    assert non_gating["full_vs_kv_exact"] is False
    assert non_gating["full_vs_kv_max_diff"] > 0.5
    assert non_gating["full_vs_kv_argmax_disagreements"] >= 2
    monkeypatch.setattr(inf, "run_direct_full_forward", orig_direct)

    # Perturbing restored K/V fails Gate 1 closed!
    orig_extract = inf.extract_prefix_kv

    def bad_extract(m, rows, **kw):
        kv = orig_extract(m, rows, **kw)
        kv["k"][0] = kv["k"][0].clone()
        kv["k"][0][0, 0, 0, 0] += 1.0
        return kv

    monkeypatch.setattr(inf, "extract_prefix_kv", bad_extract)
    failed_kv = inf.check_kv_replay_identities(model, copy_full, p_len, keep)
    assert failed_kv["native_kv_exact"] is False
    assert failed_kv["native_split_vs_restored_exact"] is False
    assert failed_kv["passed"] is False
    monkeypatch.setattr(inf, "extract_prefix_kv", orig_extract)

    # Shifting restored positions by -1 breaks both logits and receipt hashes and fails Gate 1 closed!
    orig_t2 = inf.run_turn2_with_kv

    def shifted_t2(m, pk, pv, t2_rows, *, turn2_start_pos, **kw):
        return orig_t2(m, pk, pv, t2_rows, turn2_start_pos=turn2_start_pos - 1, **kw)

    monkeypatch.setattr(inf, "run_turn2_with_kv", shifted_t2)
    failed_pos = inf.check_kv_replay_identities(model, copy_full, p_len, keep)
    assert failed_pos["native_kv_exact"] is True
    assert failed_pos["native_logits_exact"] is False
    assert failed_pos["native_receipt_exact"] is False
    assert failed_pos["native_split_vs_restored_exact"] is False
    assert failed_pos["passed"] is False


def test_exhaustive_ordered_decision_table():
    ok_int = {"a": {"passed": True}}
    bad_int = {"a": {"passed": False}}
    ok = {"passed": True}
    bad = {"passed": False}

    # Integrity failure always yields inconclusive even if text fails.
    assert metrics.decide(bad_int, bad, bad, bad)["interpretation"] == "inconclusive"
    assert metrics.decide(ok_int, ok, ok, ok)["interpretation"] == "PASS_BOTH"
    assert metrics.decide(ok_int, ok, ok, bad)["interpretation"] == "PASS_2TURN_ONLY"
    assert metrics.decide(ok_int, bad, ok, ok)["interpretation"] == "FAIL_FORMAT"
    assert metrics.decide(ok_int, ok, bad, ok)["interpretation"] == "FAIL_FORMAT"


def test_end_to_end_rehearsal_and_replay_fail_closed(tmp_path, monkeypatch):
    model = tiny_qwen(seed=51, num_layers=4, hidden_size=16, vocab_size=400)
    panel, tok = compact_format_panel()
    out = tmp_path / "run_4bf"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    res = ex.run(model, tok, panel, out, log, monotonic() + 120.0, files, n_draws=500)
    assert res["interpretation"] == "FAIL_FORMAT"
    assert res["integrity_checks"]["replay_copy"]["passed"] is True
    assert res["integrity_checks"]["replay_category"]["passed"] is True
    assert res["integrity_checks"]["noncarrier_kv_provenance"]["passed"] is True
    assert res["integrity_checks"]["text_null_0_of_240"]["passed"] is True
    assert res["text_null"]["all_four"]["hits"] == 0
    assert res["text_null"]["both_endpoints_correct"]["hits"] == 0
    assert res["text_chain_2turn"]["copy"]["position"] == "N/A"
    assert set(res["text_chain_2turn"]["category"]["by_position"]) == {"0", "1", "2", "3"}

    # Verify runner.finish seals completed.json & report.json cleanly.
    res.update(plan_sha256=files.pop("plan.json"), files=files)
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()

    # Verify replay gate fails closed immediately while still writing replay.json!
    out2 = tmp_path / "run_fail_closed"
    out2.mkdir()
    log2 = Progress(out2)
    files2 = {"plan.json": atomic(out2 / "plan.json", {"test": True})}
    orig_rep = inf.check_kv_replay_identities

    def bad_replay(*args, **kwargs):
        d = orig_rep(*args, **kwargs)
        d["passed"] = False
        return d

    monkeypatch.setattr(inf, "check_kv_replay_identities", bad_replay)
    with pytest.raises(ValueError, match="kv replay gate failed"):
        ex.run(model, tok, panel, out2, log2, monotonic() + 120.0, files2, n_draws=500)
    assert (out2 / "replay.json").is_file()
    assert not (out2 / "arm-TEXT-CHAIN-2TURN-copy.npz").exists()


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    panel = inputs.build(tok)
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    sp = panel["spans"]
    assert sp["sys"] == [0, 52]
    assert sp["h1_width"] == 94
    assert sp["slot_positions"] == [64, 69, 74, 79]
    assert sp["query_pos"] == 85
    assert sp["colon"] == 93
    assert sp["m_hat_pos"] == 94
    assert sp["turn2_start_text"] == 95
    assert sp["copy_turn2_width"] == 23
    assert sp["category_turn2_width"] == 36
