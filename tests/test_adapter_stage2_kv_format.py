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
    assert s["copy"]["position"] == "N/A"
    assert s["category"]["hits"] == 476 and s["category"]["total"] == 480
    assert s["all_four"]["hits"] == 236 and s["all_four"]["total"] == 240
    assert s["both_endpoints_correct"]["hits"] == 59 and s["both_endpoints_correct"]["total"] == 60
    assert set(s["category"]["by_position"]) == {"0", "1", "2", "3"}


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
