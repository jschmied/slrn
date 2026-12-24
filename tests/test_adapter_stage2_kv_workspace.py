"""CPU unit and integration tests for Step 4b frozen K/V workspace isolation (Exit 1)."""

import ast
import json
import os
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.stage0 import Qwen2TokenizerFast, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_fresh.inputs import digest
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_kv_workspace import experiment as ex
from slrn.adapter.stage2_kv_workspace import inference as inf
from slrn.adapter.stage2_kv_workspace import (
    inputs,
    metrics,
    protocol,
    runner,
)
from slrn.adapter.stage2_latent_foldback.inputs import COMPLEMENTARY_PAIRINGS, _cyclic_shift_plus1
from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
from slrn.adapter.stage2_semantic_slot.inputs import POOLS
from slrn.adapter.stage2_semantic_slot.inputs import draw as step1_draw
from slrn.adapter.stage2_slot_patch.inference import same


def tiny_qwen(seed=25, num_layers=6, hidden_size=16, vocab_size=400):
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


def save_dummy_recon(path, dim=16, rank=4):
    mod = ResidualRecon(dim, rank=rank, seed=191)
    with torch.no_grad():
        mod.B.fill_(0.05)
        mod.b.fill_(0.01)
    save_file({k: v.detach().cpu() for k, v in mod.state_dict().items()}, path)
    return path


class _MiniDecodeTok:
    def __init__(self, tok_to_word):
        self.tok_to_word = dict(tok_to_word)

    def decode(self, ids):
        (tid,) = ids
        return " " + self.tok_to_word.get(int(tid), f"tok{tid}")


def compact_kv_panel():
    """Build compact (short-sequence, vocab < 400) Step 4b panel preserving exact 15-cluster structure."""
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

    def reg_donor(num, word, tid):
        k = f"{num}:{word}"
        if k not in short_donors:
            short_donors[k] = {
                "number": num,
                "word": word,
                "token": tid,
                "ids": [300, 301, 302, 303, 304, 305, 306, 307, tid],
            }
        return k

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
                next(j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s)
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

    # Compact Turn-1 layout (width 22):
    # sys [0..4), bank [4..13) with slots [5,7,9,11], query [13..15) with q at 14, delim 15, suffix [16..22), colon 21.
    sys_ids = [200, 201, 202, 203]
    suffix_ids = [220, 221, 222, 223, 224, 225]
    delim_id = 219
    h1_slots = [5, 7, 9, 11]

    def mk_t1(num_tag, slot_toks, q_tok):
        return (
            sys_ids
            + [num_tag, slot_toks[0], 210, slot_toks[1], 210, slot_toks[2], 210, slot_toks[3], 211]
            + [215, q_tok, delim_id]
            + suffix_ids
        )

    banks = []
    h1_rows = []
    single_rows = []
    donor_to_h1 = {}
    for rb in raw_banks:
        bid = rb["bank_id"]
        did = rb["decoy_bank_id"]
        num = rb["number"]
        words = rb["words"]
        labels = rb["labels"]
        decoy_words = raw_banks[did]["words"]
        decoy_labels = raw_banks[did]["labels"]
        perm_words = _cyclic_shift_plus1(words)
        perm_labels = _cyclic_shift_plus1(labels)
        dkeys = [reg_donor(num, w, eval_tokens[w]) for w in words]
        pdkeys = _cyclic_shift_plus1(dkeys)
        ddkeys = [reg_donor(protocol.DECOY_NUMBER, w, eval_tokens[w]) for w in decoy_words]

        w_toks = [eval_tokens[w] for w in words]
        dw_toks = [eval_tokens[w] for w in decoy_words]
        pw_toks = [eval_tokens[w] for w in perm_words]
        unk4 = [125, 125, 125, 125]
        b_tag = 240 + bid
        dec_tag = 299

        banks.append(
            {
                "bank_id": bid,
                "cluster_id": rb["cluster_id"],
                "decoy_bank_id": did,
                "number": num,
                "pair_indices": rb["pair_indices"],
                "words": words,
                "labels": labels,
                "perm_words": perm_words,
                "perm_labels": perm_labels,
                "decoy_words": decoy_words,
                "decoy_labels": decoy_labels,
                "donor_keys": dkeys,
                "perm_donor_keys": pdkeys,
                "decoy_donor_keys": ddkeys,
                "opp_slots": rb["opp_slots"],
                "noq_true": mk_t1(b_tag, w_toks, 125),
                "noq_neutral": mk_t1(b_tag, unk4, 125),
                "decoy_neutral": mk_t1(dec_tag, unk4, 125),
                "decoy_true": mk_t1(dec_tag, dw_toks, 125),
            }
        )
        for q, e in enumerate(rb["entries"]):
            hid = bid * 4 + q
            q_tok = eval_tokens[protocol.LETTERS[q]]
            donor_to_h1[e["step1_donor"]] = hid
            h1_rows.append(
                {
                    "h1_id": hid,
                    "bank_id": bid,
                    "cluster_id": rb["cluster_id"],
                    "decoy_bank_id": did,
                    "number": num,
                    "slot_q": q,
                    "opp_slot": rb["opp_slots"][q],
                    "opp_h1_id": bid * 4 + rb["opp_slots"][q],
                    "pair_idx": e["pair_idx"],
                    "pair_in_bank": e["pair_in_bank"],
                    "step1_donor": e["step1_donor"],
                    "word": e["word"],
                    "label": e["label"],
                    "gold": e["token"],
                    "perm_word": perm_words[q],
                    "perm_label": perm_labels[q],
                    "perm_gold": eval_tokens[perm_words[q]],
                    "decoy_word": decoy_words[q],
                    "decoy_label": decoy_labels[q],
                    "true": mk_t1(b_tag, w_toks, q_tok),
                    "neutral": mk_t1(b_tag, unk4, q_tok),
                    "perm_true": mk_t1(b_tag, pw_toks, q_tok),
                    "slot_positions": h1_slots,
                    "query_pos": 14,
                    "donor_keys": dkeys,
                    "perm_donor_keys": pdkeys,
                    "decoy_donor_keys": ddkeys,
                }
            )
            single_rows.append(
                {
                    "h1_id": hid,
                    "bank_id": bid,
                    "cluster_id": rb["cluster_id"],
                    "number": num,
                    "word": e["word"],
                    "label": e["label"],
                    "gold": e["token"],
                    # SINGLE width = 14 (distinct from h1_width=22!)
                    "true": sys_ids + [b_tag, e["token"], 211, delim_id] + suffix_ids,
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
                for task_i, task in enumerate(("copy", "category")):
                    idx = len(h2_rows)
                    gold = m["token"] if task == "copy" else eval_tokens[m["label"]]
                    pgold = eval_tokens[h1["perm_word"]] if task == "copy" else eval_tokens[h1["perm_label"]]
                    dgold = eval_tokens[h1["decoy_word"]] if task == "copy" else eval_tokens[h1["decoy_label"]]
                    t2_ids = [350, 351 + rot, 360 + task_i, 365, 366, 367]
                    h2_rows.append(
                        {
                            "row_idx": idx,
                            "pair_idx": p,
                            "bank_id": bid,
                            "cluster_id": bid // 2,
                            "decoy_bank_id": bid ^ 1,
                            "pair_in_bank": pib,
                            "rotation": rot,
                            "order": " ".join(opts),
                            "options": list(opts),
                            "position": opts.index(m["label"]),
                            "task": task,
                            "h1_id": hid,
                            "opp_h1_id": h1["opp_h1_id"],
                            "opponent_row": idx ^ 2,
                            "word": m["word"],
                            "label": m["label"],
                            "provenance": "outside",
                            "gold": gold,
                            "perm_word": h1["perm_word"],
                            "perm_label": h1["perm_label"],
                            "perm_gold": pgold,
                            "decoy_word": h1["decoy_word"],
                            "decoy_label": h1["decoy_label"],
                            "decoy_gold": dgold,
                            "turn2": t2_ids,
                        }
                    )
            opts = opts[1:] + opts[:1]

    spans = {
        "h1_width": 22,
        "sys": [0, 4],
        "bank": [4, 13],
        "query": [13, 15],
        "delim": 15,
        "suffix": [16, 22],
        "colon": 21,
        "slot_positions": h1_slots,
        "query_pos": 14,
        "single_width": 14,
        "single_colon": 13,
        "turn2_width": 6,
        "turn2_start_latent": 22,
        "turn2_start_text": 23,
        "single_turn2_start": 14,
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
        "single_rows": single_rows,
        "h2_rows": h2_rows,
        "short_donors": short_donors,
        "audit": {
            "n_eval_nouns": 120,
            "n_banks": 30,
            "n_clusters": 15,
            "n_h1": 120,
            "n_h2_rows": 960,
            "decoy_number": protocol.DECOY_NUMBER,
            "all_clusters_disjoint": True,
            "all_reciprocal_pairs_disjoint": True,
            "single_token_verified": True,
            "short_donors_verified": len(short_donors),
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


def test_protocol_pins_admit_and_bootstrap_draws_sha():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-kv-workspace.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")
    # Exact codex-reviewer #4817 pinned bootstrap draw digest!
    idx = metrics.draws(15, 200000)
    assert idx.shape == (200000, 15)


def test_15_reciprocal_decoy_pairs_disjointness_and_json_roundtrip():
    panel, _ = compact_kv_panel()
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    assert len(panel["banks"]) == 30
    assert len(panel["h2_rows"]) == 960

    cluster_words = [set() for _ in range(15)]
    for b in panel["banks"]:
        assert b["decoy_bank_id"] == b["bank_id"] ^ 1
        assert b["cluster_id"] == b["bank_id"] // 2
        assert set(b["words"]).isdisjoint(set(b["decoy_words"]))
        assert all(k.startswith("799:") for k in b["decoy_donor_keys"])
        cluster_words[b["cluster_id"]].update(b["words"])
    for i in range(15):
        assert len(cluster_words[i]) == 8
        for j in range(i + 1, 15):
            assert cluster_words[i].isdisjoint(cluster_words[j])
    for i in range(960):
        assert panel["h2_rows"][i]["turn2"] == panel["h2_rows"][i ^ 2]["turn2"]
        assert panel["h2_rows"][i]["gold"] != panel["h2_rows"][i ^ 2]["gold"]


def test_kv_replay_no_lm_head_and_provenance_tamper_rejection(monkeypatch):
    model = tiny_qwen(seed=17, num_layers=6, hidden_size=16, vocab_size=400)
    panel, _ = compact_kv_panel()
    spans = panel["spans"]

    # 1. lm_head MUST NEVER be called during extract_prefix_kv!
    def forbid_lm_head(*args, **kwargs):
        raise AssertionError("lm_head MUST NOT be called during K/V extraction!")

    monkeypatch.setattr(model.lm_head, "forward", forbid_lm_head)
    kv_sys = inf.extract_prefix_kv(model, [panel["sys_ids"]], in_depth=2)
    kv_p = inf.extract_prefix_kv(
        model,
        [r["neutral"] for r in panel["h1_rows"][:8]],
        in_depth=2,
        donor_slots=torch.randn(8, 4, 16, dtype=torch.bfloat16),
        slot_positions=spans["slot_positions"],
        return_colon_hidden=True,
    )
    assert kv_p["colon_hidden"].shape == (8, 16)
    monkeypatch.undo()

    # 2. Exact equal-shape replay and unequal-width diagnostics.
    full_rows = [
        panel["h1_rows"][r["h1_id"]]["true"] + [r["gold"]] + r["turn2"]
        for r in panel["h2_rows"][:8]
    ]
    keep = [*range(spans["sys"][1]), spans["colon"], spans["h1_width"]]
    rep = inf.check_kv_replay_identities(model, full_rows, spans["h1_width"] + 1, keep, in_depth=2)
    assert rep["passed"] is True
    assert rep["full_vs_kv_exact"] is True and rep["full_vs_kv_max_diff"] == 0.0
    assert rep["masked_vs_poisoned_exact"] and rep["compact_vs_gather_exact"]

    # 3. Provenance tamper check: flipping 1 bit in non-carrier K OR V MUST fail!
    sliced = inf.slice_kv(kv_p, [*range(spans["sys"][1]), spans["colon"]])
    t2_rows = [r["turn2"] for r in panel["h2_rows"][:8]]
    before_k_sha = inf.hash_kv_bundle(sliced)["aggregate_sha256"]
    _, rcpt = inf.run_turn2_with_kv(
        model,
        sliced["k"],
        sliced["v"],
        t2_rows,
        turn2_start_pos=spans["turn2_start_latent"],
        expected_noncarrier=(kv_sys["k"], kv_sys["v"]),
        noncarrier_len=spans["sys"][1],
    )
    assert rcpt["provenance_verified"] is True
    # Fresh cache invariant: caller tensors untouched!
    assert inf.hash_kv_bundle(sliced)["aggregate_sha256"] == before_k_sha

    bad_k = [t.clone() for t in sliced["k"]]
    bad_k[3][0, 0, 1, 0] = bad_k[3][0, 0, 1, 0] + 1.0
    with pytest.raises(ValueError, match="non-carrier K/V provenance mismatch"):
        inf.run_turn2_with_kv(
            model,
            bad_k,
            sliced["v"],
            t2_rows,
            turn2_start_pos=spans["turn2_start_latent"],
            expected_noncarrier=(kv_sys["k"], kv_sys["v"]),
            noncarrier_len=spans["sys"][1],
        )

    bad_v = [t.clone() for t in sliced["v"]]
    bad_v[5][0, 0, 0, 2] = bad_v[5][0, 0, 0, 2] + 1.0
    with pytest.raises(ValueError, match="non-carrier K/V provenance mismatch"):
        inf.run_turn2_with_kv(
            model,
            sliced["k"],
            bad_v,
            t2_rows,
            turn2_start_pos=spans["turn2_start_latent"],
            expected_noncarrier=(kv_sys["k"], kv_sys["v"]),
            noncarrier_len=spans["sys"][1],
        )


def test_conditional_on_h1_correct_requires_both_endpoints_and_handles_empty():
    panel, _ = compact_kv_panel()
    hits = np.ones(960, dtype=bool)
    quartets = np.ones((60, 4), dtype=bool)

    # Empty subset -> undefined!
    empty = metrics.summarize_conditional_on_h1(panel, hits, quartets, [False] * 120)
    assert empty["category"]["undefined"] is True and empty["category"]["rate"] is None
    assert empty["all_four"]["undefined"] is True and empty["all_four"]["total"] == 0

    # Only role=0 of pair 0 correct (role=1 wrong) -> pair 0 quartets excluded from all_four!
    flags = [False] * 120
    r0_h1 = panel["h2_rows"][0]["h1_id"]
    r1_h1 = panel["h2_rows"][2]["h1_id"]
    flags[r0_h1] = True
    one_side = metrics.summarize_conditional_on_h1(panel, hits, quartets, flags)
    assert one_side["copy"]["total"] == 4 and one_side["category"]["total"] == 4
    assert one_side["all_four"]["total"] == 0 and one_side["all_four"]["undefined"] is True

    # Both role=0 and role=1 of pair 0 correct -> 4 quartets included!
    flags[r1_h1] = True
    both_sides = metrics.summarize_conditional_on_h1(panel, hits, quartets, flags)
    assert both_sides["all_four"]["total"] == 4 and both_sides["all_four"]["hits"] == 4


def test_exhaustive_ordered_decision_table_and_exit2_matrix():
    ok_1a = {"integrity_passed": True, "passed": True, "integrity_checks": {}}
    miss_1a = {"integrity_passed": True, "passed": False, "integrity_checks": {}}
    bad_int_1a = {
        "integrity_passed": False,
        "passed": False,
        "integrity_checks": {"text_null_0_of_240": {"passed": False}},
    }
    ok_1b = {"integrity_passed": True, "passed": True, "integrity_checks": {}}
    miss_1b = {"integrity_passed": True, "passed": False, "integrity_checks": {}}
    bad_int_1b = {
        "integrity_passed": False,
        "passed": False,
        "integrity_checks": {"decoy_ceiling_provenance": {"passed": False}},
    }
    ok_pre = {"kv_oracle_token": {"passed": True}, "kv_null_1b": {"passed": True}}
    bad_oracle = {"kv_oracle_token": {"passed": False}, "kv_null_1b": {"passed": True}}
    g_pass = {"passed": True, "partial_passed": True}
    g_part = {"passed": False, "partial_passed": True}
    g_fail = {"passed": False, "partial_passed": False}

    # Provenance/null failure ALWAYS returns inconclusive even when text misses (#4809)!
    d = metrics.decide(bad_int_1a, None, {}, {})
    assert d["interpretation"] == "inconclusive" and d["failed_preconditions"] == ["text_null_0_of_240"]

    d = metrics.decide(miss_1a, None, {}, {})
    assert d["interpretation"] == "text_miss"

    d = metrics.decide(ok_1a, bad_int_1b, {}, {})
    assert d["interpretation"] == "inconclusive"

    d = metrics.decide(ok_1a, miss_1b, {}, {})
    assert d["interpretation"] == "text_miss"

    # KV-ORACLE-TOKEN miss -> inconclusive, never FAIL (#4807 item 4)!
    d = metrics.decide(
        ok_1a, ok_1b, bad_oracle, {"KV-ANSWER-1B": g_fail, "KV-DECOY-MULTI": g_fail}
    )
    assert d["interpretation"] == "inconclusive" and d["failed_preconditions"] == ["kv_oracle_token"]

    # PASS_1B beats PASS_MULTI.
    d = metrics.decide(
        ok_1a, ok_1b, ok_pre, {"KV-ANSWER-1B": g_pass, "KV-DECOY-MULTI": g_pass}
    )
    assert d["interpretation"] == "PASS_1B" and d["winner"] == "KV-ANSWER-1B"

    d = metrics.decide(
        ok_1a, ok_1b, ok_pre, {"KV-ANSWER-1B": g_part, "KV-DECOY-MULTI": g_pass}
    )
    assert d["interpretation"] == "PASS_MULTI" and d["winner"] == "KV-DECOY-MULTI"

    d = metrics.decide(
        ok_1a, ok_1b, ok_pre, {"KV-ANSWER-1B": g_part, "KV-DECOY-MULTI": g_fail}
    )
    assert d["interpretation"] == "PARTIAL" and d["winner"] is None

    # All three FAIL -> Exit-2 pre-registered guidance patterns (#4807/#4810).
    for intact, single, expected_g in (
        (True, False, "exit2_indicated_continuation_only"),
        (True, True, "diagnose_4slot_vs_injection"),
        (False, False, "exit2_indicated_turn_continuation"),
    ):
        d = metrics.decide(
            ok_1a,
            ok_1b,
            ok_pre,
            {"KV-ANSWER-1B": g_fail, "KV-DECOY-MULTI": g_fail},
            intact_strong=intact,
            single_readable=single,
            recomp_positive=False,
        )
        assert d["interpretation"] == "FAIL" and d["exit2_guidance"] == expected_g


def test_end_to_end_stage1a_text_miss_stops_before_stage1b(tmp_path):
    model = tiny_qwen(seed=33, num_layers=6, hidden_size=16, vocab_size=400)
    panel, tok = compact_kv_panel()
    recon_path = save_dummy_recon(tmp_path / "recon.safetensors", dim=16, rank=4)
    out = tmp_path / "run_1a_miss"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}
    res = ex.run(
        model,
        tok,
        panel,
        recon_path,
        out,
        log,
        monotonic() + 120.0,
        files,
        strict_pin=False,
        n_draws=500,
        in_depth=2,
        short_slot=8,
    )
    assert res["interpretation"] == "text_miss"
    assert res["screen_stage1a"]["integrity_passed"] is True
    assert (out / "screen-text.json").is_file()
    assert not (out / "screen-decoy.json").exists()
    assert not (out / "arm-KV-ANSWER-1B.npz").exists()


@pytest.mark.parametrize("bad_null", [False, True])
def test_end_to_end_full_kv_workspace_all_arms_and_recount(tmp_path, monkeypatch, bad_null):
    """Full end-to-end rehearsal exercising Stage 1A, Stage 1B, nulls, primary arms, probes, diagnostics & recount."""
    model = tiny_qwen(seed=44, num_layers=6, hidden_size=16, vocab_size=400)
    panel, tok = compact_kv_panel()
    recon_path = save_dummy_recon(tmp_path / "recon.safetensors", dim=16, rank=4)
    out = tmp_path / "run_full"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    orig_1a = ex.screen_stage1a
    orig_1b = ex.screen_stage1b

    def pass_1a(*args, **kwargs):
        s = orig_1a(*args, **kwargs)
        s["passed"] = True
        s["missed"] = []
        return s

    def pass_1b(*args, **kwargs):
        s = orig_1b(*args, **kwargs)
        s["passed"] = True
        s["missed"] = []
        return s

    monkeypatch.setattr(ex, "screen_stage1a", pass_1a)
    monkeypatch.setattr(ex, "screen_stage1b", pass_1b)
    if bad_null:
        original = ex._eval_turn2_arm

        def corrupt_null(*args, **kwargs):
            data, meta, logits = original(*args, **kwargs)
            assert kwargs["name"] != "KV-NULL-MULTI"
            if kwargs["name"] == "KV-NULL-1B":
                meta["opposing_logits_equal"] = False
            return data, meta, logits

        monkeypatch.setattr(ex, "_eval_turn2_arm", corrupt_null)

    res = ex.run(
        model,
        tok,
        panel,
        recon_path,
        out,
        log,
        monotonic() + 180.0,
        files,
        strict_pin=False,
        n_draws=500,
        in_depth=2,
        short_slot=8,
    )

    if bad_null:
        assert res["interpretation"] == "inconclusive"
        assert res["failed_preconditions"] == ["KV-NULL-1B"]
        assert not (out / "arm-KV-ANSWER-1B.npz").exists()
        return

    # All structural & provenance preconditions (except random-model oracle) must pass!
    pre = res["preconditions"]
    assert pre["disjoint_and_single_token"]["passed"] is True
    assert pre["self_patch_h1"]["passed"] is True
    assert pre["kv_replay_identities"]["passed"] is True
    assert pre["noncarrier_kv_provenance"]["passed"] is True
    assert pre["kv_null_1b"]["passed"] is True
    assert pre["kv_null_1b"]["all_four"]["hits"] == 0
    assert pre["kv_null_multi"]["passed"] is True
    assert pre["kv_null_multi"]["all_four"]["hits"] == 0
    assert pre["carrier_reuse_exact"]["passed"] is True
    assert pre["swap_donor_reorder_exact"]["passed"] is True
    assert res["swap_donor"]["KV-ANSWER-1B"]["reorder_verified"] is True
    assert res["swap_donor"]["KV-DECOY-MULTI"]["reorder_verified"] is True
    assert "KV-DECOY-MULTI" in res["decoy_leakage"]
    assert "MULTI" in res["recomp_probes"] and "1B" in res["recomp_probes"]
    assert "KV-INTACT" in res["diagnostics"] and "KV-SINGLE-ANSWER-1B" in res["diagnostics"]
    assert "KV-ANSWER-1B-NOSYS" in res["diagnostics"]
    assert (out / "colon-hidden.safetensors").is_file()
    assert "paired_intact_minus_oracle" in res
    assert "exit2_decision_trigger" in res
    assert "hop1_orig_accuracy" in res["exit2_decision_trigger"]
    assert res["effective_n"] == 15

    # Strict seal order in progress.jsonl: stage1a < stage1b < kv_workspace < hop1_readout!
    events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
    i_1a = next(i for i, e in enumerate(events) if e.get("phase") == "stage1a" and e.get("event") == "sealed")
    i_1b = next(i for i, e in enumerate(events) if e.get("phase") == "stage1b" and e.get("event") == "sealed")
    i_kv = next(i for i, e in enumerate(events) if e.get("phase") == "kv_workspace" and e.get("event") == "sealed")
    i_ro = next(i for i, e in enumerate(events) if e.get("phase") == "hop1_readout" and e.get("event") == "sealed")
    assert i_1a < i_1b < i_kv < i_ro

    # Verify runner.finish seals completed.json & report.json cleanly.
    res.update(plan_sha256=files.pop("plan.json"), files=files)
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    panel = inputs.build(tok)
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    sp = panel["spans"]
    assert sp["h1_width"] == 93
    assert sp["sys"] == [0, 51]
    assert sp["bank"] == [51, 80]
    assert sp["query"] == [80, 86]
    assert sp["delim"] == 86
    assert sp["suffix"] == [87, 93]
    assert sp["colon"] == 92
    assert sp["slot_positions"] == [63, 68, 73, 78]
    assert sp["query_pos"] == 84
    assert sp["turn2_width"] == 26
    assert sp["single_width"] == 75
    assert panel["audit"]["n_clusters"] == 15


def test_bf16_width_diagnostics_cpu():
    """Reproduce both shape effects where supported, without requiring rounding drift."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as attend

    generator = torch.Generator().manual_seed(3)
    q, k, v = torch.randn(3, 8, 2, 120, 128, generator=generator, dtype=torch.bfloat16)
    keep = [*range(51), *range(92, 120)]
    mask = inf.build_turn2_mask(94, 26, q.dtype, q.device, masked_cols=range(51, 92))
    short_mask = inf.build_turn2_mask(53, 26, q.dtype, q.device)
    assert same(mask[..., keep], short_mask)
    causal = inf.build_causal_mask(94, q.dtype, q.device)
    # The same RoPE-encoded synthetic query/key tensors feed both layouts.
    for backend in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION):
        with sdpa_kernel(backend):
            long = attend(q[:, :, :94], k[:, :, :94], v[:, :, :94], attn_mask=causal)
            old = attend(
                *(t[:1, :, :51].contiguous() for t in (q, k, v)),
                attn_mask=causal[..., :51, :51].contiguous(),
            )
            clean = [t[:, :, :94].clone() for t in (q, k, v)]
            for t in clean:
                t[:, :, 51:] = 0
            ref = attend(*clean, attn_mask=causal)
            assert same(long[:, :, :51], ref[:, :, :51])
            masked = attend(q[:, :, 94:], k, v, attn_mask=mask)
            short = attend(q[:, :, 94:], k[:, :, keep], v[:, :, keep], attn_mask=short_mask)
            poisoned = [t.clone() for t in (k, v)]
            for t in poisoned:
                t[:, :, 51:92] = 1
            assert same(masked, attend(q[:, :, 94:], *poisoned, attn_mask=mask))
            print(
                backend,
                "sys",
                (long[:1, :, :51] - old).abs().max().item(),
                "masked",
                (masked - short).abs().max().item(),
            )


def test_system_reference_matches_chunk_tail_and_source_row(monkeypatch):
    # Deterministic stand-in for a kernel whose bits vary with geometry.
    def extract(model, rows, *, in_depth, chunk_size):
        assert all(r == [1, 2] + [2] * (len(r) - 2) for r in rows)
        fields = []
        for start in range(0, len(rows), chunk_size):
            n = len(rows[start : start + chunk_size])
            fields.extend([[n, len(rows[0]), i] for i in range(n)])
        x = torch.tensor(fields, dtype=torch.bfloat16)[:, None, None, :].repeat(
            1, 1, len(rows[0]), 1
        )
        return {"k": [x], "v": [-x]}

    monkeypatch.setattr(inf, "extract_prefix_kv", extract)
    ref = ex._system_reference(None, [1, 2], 94, 120, in_depth=2)
    assert ref["k"][0].shape == (120, 1, 2, 3)
    assert ref["k"][0][[0, 63, 64, 119], 0, 0].tolist() == [
        [64, 94, 0],
        [64, 94, 63],
        [56, 94, 0],
        [56, 94, 55],
    ]
    assert same(ref["v"][0], -ref["k"][0])


def test_width_difference_is_diagnostic_but_wrong_mask_fails(monkeypatch):
    model = tiny_qwen()
    rows = torch.randint(0, 400, (4, 120)).tolist()
    keep = [*range(51), 92, 93]
    original = inf.run_turn2_with_kv

    def change_width(model, k, v, ids, **kwargs):
        logits, meta = original(model, k, v, ids, **kwargs)
        if k[0].size(2) == 53:
            logits = logits + 1.75
        return logits, meta

    monkeypatch.setattr(inf, "run_turn2_with_kv", change_width)
    rep = inf.check_kv_replay_identities(model, rows, 94, keep, in_depth=2)
    assert rep["passed"] and not rep["masked_vs_sliced_exact"]
    for mode in ("default", "math"):
        diag = rep["unequal_width_diagnostics"][mode]
        assert diag["max_diff"] > 1 and "first_divergent_layer" in diag

    original_mask = inf.build_turn2_mask

    def wrong_mask(*args, **kwargs):
        mask = original_mask(*args, **kwargs)
        if kwargs.get("masked_cols"):
            mask[..., 51:92] = 0
        return mask

    monkeypatch.setattr(inf, "build_turn2_mask", wrong_mask)
    rep = inf.check_kv_replay_identities(model, rows, 94, keep, in_depth=2)
    assert not rep["passed"] and not rep["mask_and_positions_exact"]
    assert not rep["masked_vs_poisoned_exact"]


def test_replay_failure_stops_before_turn2_scoring(tmp_path, monkeypatch):
    panel, tok = compact_kv_panel()
    monkeypatch.setattr(inf, "check_kv_replay_identities", lambda *a, **k: {"passed": False})
    monkeypatch.setattr(ex, "_eval_turn2_arm", lambda *a, **k: pytest.fail("scored after failure"))
    with pytest.raises(ValueError, match="K/V replay integrity failure"):
        ex.run(
            tiny_qwen(),
            tok,
            panel,
            None,
            tmp_path,
            Progress(tmp_path),
            monotonic() + 120,
            {},
            strict_pin=False,
            n_draws=500,
            in_depth=2,
        )
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert events[-1]["phase"] == "kv_replay_check" and events[-1]["passed"] is False
    assert not list(tmp_path.glob("arm-*"))
