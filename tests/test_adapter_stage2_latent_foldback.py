"""CPU unit and integration tests for Step 4a late-to-early latent foldback."""

import ast
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.bench import WORDS
from slrn.adapter.stage0 import Qwen2TokenizerFast, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_fresh.inputs import digest
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_latent_foldback import (
    experiment as ex,
    inference as inf,
    inputs,
    metrics,
    protocol,
    ridge,
    runner,
)
from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
from slrn.adapter.stage2_native_recon.inputs import train_words as step2_train_words
from slrn.adapter.stage2_semantic_slot.inputs import POOLS, draw as step1_draw


def tiny_qwen(seed=24, num_layers=14, hidden_size=16, vocab_size=1200):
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


class _CompactTokenizer:
    """Deterministic tokenizer satisfying all Renderer & Qwen2 chat-template invariants (<1200 vocab)."""

    def __init__(self, tok_to_word):
        self.tok_to_word = dict(tok_to_word)
        self._vocab = {" " + w: t for t, w in tok_to_word.items()}
        self._next = max(tok_to_word) + 1
        for w in WORDS:
            self._id(" " + w)

    def _id(self, piece):
        if piece not in self._vocab:
            self._vocab[piece] = self._next
            self._next += 1
        return self._vocab[piece]

    def decode(self, ids):
        (tid,) = ids
        w = self.tok_to_word.get(int(tid), f"tok{tid}")
        return " " + w

    def apply_chat_template(self, messages, tokenize=False, continue_final_message=True):
        parts = []
        for i, m in enumerate(messages):
            tail = "" if i == len(messages) - 1 else "<|im_end|>\n"
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}{tail}")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False, truncation=False):
        from slrn.adapter.bench import FILLER

        if text in FILLER:
            return [self._id(f"F:{text}:{i}") for i in range(4)]
        out = []
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("<|im_start|>", i):
                out.append(self._id("<|im_start|>"))
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                out.append(self._id("<|im_end|>"))
                i += len("<|im_end|>")
            elif text[i] == " ":
                j = i + 1
                if j < n and text[j].isalpha():
                    while j < n and text[j].isalpha():
                        j += 1
                    out.append(self._id(text[i:j]))
                    i = j
                else:
                    out.append(self._id(" "))
                    i += 1
            elif text[i].isdigit():
                out.append(self._id(text[i]))
                i += 1
            elif text[i].isalpha():
                j = i + 1
                while j < n and text[j].isalpha():
                    j += 1
                out.append(self._id(text[i:j]))
                i = j
            else:
                out.append(self._id(text[i]))
                i += 1
        return out


def compact_foldback_panel(n_train_per_fold=8):
    """Build a compact (short-sequence, vocab < 400) panel preserving exact Step 4a structure."""
    eval_nouns = [w for cat in protocol.CATEGORIES for w in POOLS[cat]]
    eval_tokens = {w: i + 1 for i, w in enumerate(eval_nouns)}
    for idx, cat in enumerate(protocol.CATEGORIES):
        eval_tokens[cat] = 121 + idx
    eval_tokens["unknown"] = 125

    t_words = step2_train_words()[: 4 * n_train_per_fold]
    train_tokens = {w: 130 + i for i, w in enumerate(t_words)}

    # Build 60 Step-1 pairs directly from step1_draw().
    pair_list = []
    pair_groups = {}
    for p, (pair, options) in enumerate(step1_draw()):
        key = tuple(sorted((pair[0][0], pair[1][0])))
        entry = {
            "pair_idx": p,
            "h2_number": 100 + p,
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

    from random import Random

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

    banks = []
    h1_rows = []
    single_rows = []
    donor_to_h1 = {}
    pair_to_bank = {}
    h1_slots = [2, 4, 6, 8]
    h2_slot = 4

    for key_a, key_b in inputs.COMPLEMENTARY_PAIRINGS:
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
            perm_words = inputs._cyclic_shift_plus1(words)
            perm_labels = inputs._cyclic_shift_plus1(labels)
            dkeys = [reg_donor(num, e["word"], e["token"]) for e in entries]
            pdkeys = inputs._cyclic_shift_plus1(dkeys)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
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
                }
            )
            for q, e in enumerate(entries):
                hid = bid * 4 + q
                t_seq = [310, 311, eval_tokens[words[0]], 312, eval_tokens[words[1]], 312, eval_tokens[words[2]], 312, eval_tokens[words[3]], 313, 320 + q, 314]
                n_seq = [310, 311, 125, 312, 125, 312, 125, 312, 125, 313, 320 + q, 314]
                pt_seq = [310, 311, eval_tokens[perm_words[0]], 312, eval_tokens[perm_words[1]], 312, eval_tokens[perm_words[2]], 312, eval_tokens[perm_words[3]], 313, 320 + q, 314]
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
                        "pair_in_bank": e["pair_in_bank"],
                        "step1_donor": e["step1_donor"],
                        "word": e["word"],
                        "label": e["label"],
                        "gold": e["token"],
                        "perm_word": perm_words[q],
                        "perm_label": perm_labels[q],
                        "perm_gold": eval_tokens[perm_words[q]],
                        "true": t_seq,
                        "neutral": n_seq,
                        "perm_true": pt_seq,
                        "slot_positions": h1_slots,
                        "donor_keys": dkeys,
                        "perm_donor_keys": pdkeys,
                    }
                )
                single_rows.append(
                    {
                        "h1_id": hid,
                        "bank_id": bid,
                        "number": num,
                        "word": e["word"],
                        "label": e["label"],
                        "gold": e["token"],
                        "true": [330, 331, e["token"], 332, 333],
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
                    t_ids = [340, 341, 342, 343, m["token"], 344 + rot, 350 + task_i, 355]
                    n_ids = [340, 341, 342, 343, 125, 344 + rot, 350 + task_i, 355]
                    gold = m["token"] if task == "copy" else eval_tokens[m["label"]]
                    pgold = eval_tokens[h1["perm_word"]] if task == "copy" else eval_tokens[h1["perm_label"]]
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
                            "true": t_ids,
                            "neutral": n_ids,
                        }
                    )
            opts = opts[1:] + opts[:1]

    # 4 disjoint train folds (small for fast CPU rehearsal).
    train_folds = [t_words[f * n_train_per_fold : (f + 1) * n_train_per_fold] for f in range(4)]
    train_examples = []
    for f, fwords in enumerate(train_folds):
        for r_idx in range(4):
            h1_num = protocol.TRAIN_BANK_NUMBERS[r_idx]
            for b in range(0, len(fwords), 4):
                bwords = fwords[b : b + 4]
                bwords = bwords[r_idx:] + bwords[:r_idx]
                dkeys = [reg_donor(h1_num, w, train_tokens[w]) for w in bwords]
                for q, w in enumerate(bwords):
                    tid = train_tokens[w]
                    train_examples.append(
                        {
                            "example_id": len(train_examples),
                            "fold": f,
                            "word": w,
                            "token": tid,
                            "h1_number": h1_num,
                            "h2_number": protocol.TRAIN_H2_NUMBERS[q],
                            "slot_q": q,
                            "bank_words": bwords,
                            "donor_keys": dkeys,
                            "h1_neutral": [310, 311, 125, 312, 125, 312, 125, 312, 125, 313, 320 + q, 314],
                            "target_prefix": [340, 341, 342, 343, tid, 344],
                        }
                    )

    tok_to_word = {t: w for w, t in eval_tokens.items()}
    tok_to_word.update({t: w for w, t in train_tokens.items()})
    panel = {
        "eval_tokens": eval_tokens,
        "train_tokens": train_tokens,
        "candidates": {
            "copy": [eval_tokens[w] for w in eval_nouns],
            "category": [eval_tokens[c] for c in protocol.CATEGORIES],
        },
        "banks": banks,
        "h1_rows": h1_rows,
        "single_rows": single_rows,
        "h2_rows": h2_rows,
        "train_folds": train_folds,
        "train_examples": train_examples,
        "short_donors": short_donors,
        "audit": {
            "n_eval_nouns": 120,
            "n_train_nouns": len(t_words),
            "n_banks": 30,
            "n_h1": 120,
            "n_h2_rows": 960,
            "n_train_examples": len(train_examples),
            "n_train_folds": 4,
            "overlap": 0,
            "token_overlap": 0,
            "single_token_verified": True,
            "short_donors_verified": len(short_donors),
            "h1_width": 12,
            "h1_slot_positions": h1_slots,
            "single_width": 5,
            "h2_width": 8,
            "h2_slot": h2_slot,
            "prefix_len": 6,
            "step1_data_sha256": protocol.STEP1_DATA,
            "train_words_sha256": protocol.N_TRAIN_WORDS_SHA,
            "banks_sha256": digest(banks),
            "train_folds_sha256": digest(train_folds),
        },
    }
    return panel, _CompactTokenizer(tok_to_word), h2_slot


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


def test_protocol_pins_and_admit():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-latent-foldback.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")


def test_panel_structure_disjointness_and_json_sort_keys():
    panel, _, _ = compact_foldback_panel()
    # Must roundtrip cleanly through sort_keys JSON and digest() (no int/str mixed keys).
    d1 = digest(panel)
    loaded = json.loads(json.dumps(panel, sort_keys=True))
    assert digest(loaded) == d1
    assert len(panel["banks"]) == 30
    assert len(panel["h1_rows"]) == 120
    assert len(panel["h2_rows"]) == 960

    # Every bank has 4 unique words and all 4 categories; PERM-H1 rotates j -> (j+1)%4.
    seen_eval = set()
    for b in panel["banks"]:
        assert len(set(b["words"])) == 4
        assert set(b["labels"]) == set(protocol.CATEGORIES)
        assert b["perm_words"] == [b["words"][(j + 1) % 4] for j in range(4)]
        assert b["perm_labels"] == [b["labels"][(j + 1) % 4] for j in range(4)]
        seen_eval.update(b["words"])
    assert len(seen_eval) == 120

    # Zero train/eval overlap; train banks never cross folds.
    fold_sets = [set(f) for f in panel["train_folds"]]
    for i in range(4):
        assert fold_sets[i].isdisjoint(seen_eval)
        for j in range(i + 1, 4):
            assert fold_sets[i].isdisjoint(fold_sets[j])
    for ex_row in panel["train_examples"]:
        assert set(ex_row["bank_words"]) <= fold_sets[ex_row["fold"]]


def test_norm_matching_stats_and_zero_nonfinite_rejection():
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.normal(scale=10.0, size=(64, 32)).astype(np.float32)).bfloat16()
    y = torch.from_numpy(rng.normal(scale=2.0, size=(64, 32)).astype(np.float32)).bfloat16()
    stats = ridge.compute_norm_stats(x, y)
    y_norms = np.linalg.norm(y.float().numpy(), axis=1)
    assert np.isclose(stats["target_norm_mean"], y_norms.mean(), rtol=1e-4)
    assert stats["norm_ratio"] > 3.0
    assert len(stats["top5_outlier_dims_input"]) == 5
    assert len(stats["top5_outlier_dims_target"]) == 5

    matched, meta = ridge.apply_norm_match(x, stats["target_norm_mean"])
    assert meta["valid"] is True
    assert matched.dtype == torch.bfloat16
    m_norms = torch.linalg.vector_norm(matched.float(), dim=-1).numpy()
    assert np.allclose(m_norms, stats["target_norm_mean"], rtol=2e-2)

    # Zero vector and nonfinite vector must be rejected!
    bad_zero = x.clone()
    bad_zero[0].zero_()
    with pytest.raises(ValueError, match="zero or nonfinite"):
        ridge.apply_norm_match(bad_zero, stats["target_norm_mean"])
    bad_nan = x.clone()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        ridge.apply_norm_match(bad_nan, stats["target_norm_mean"])
    with pytest.raises(ValueError, match="invalid target_norm_mean"):
        ridge.apply_norm_match(x, 0.0)


def test_ridge_svd_exactness_4fold_cv_and_overfit_trigger(tmp_path):
    rng = np.random.default_rng(123)
    # Underdetermined n = 64 < d = 96!
    n, d = 64, 96
    x = rng.normal(size=(n, d))
    w_true = rng.normal(scale=0.1, size=(d, d))
    y = 1.5 + x @ w_true + rng.normal(scale=0.05, size=(n, d))
    folds = np.repeat(np.arange(4), n // 4)

    # Verify thin SVD ridge equals direct normal-equation solve to FP64 precision.
    xc = x - x.mean(0, keepdims=True)
    yc = y - y.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    for lam in (1e-1, 10.0, 100.0):
        w_svd, eff_r = ridge._svd_solve_weights(u, s, vt, u.T @ yc, lam)
        w_direct = np.linalg.solve(xc.T @ xc + lam * np.eye(d), xc.T @ yc)
        assert np.allclose(w_svd, w_direct, atol=1e-10, rtol=1e-10)
        assert 0.0 < eff_r < n

    # Clean low-rank signal: ridge generalizes cleanly (ridge_overfit = False).
    u_sig = rng.normal(size=(n, 6))
    a_in = rng.normal(size=(6, d))
    a_out = rng.normal(size=(6, d))
    x_sig = torch.from_numpy((2.0 + u_sig @ a_in + rng.normal(scale=0.05, size=(n, d))).astype(np.float32)).bfloat16()
    y_sig = torch.from_numpy((-1.0 + u_sig @ a_out + rng.normal(scale=0.05, size=(n, d))).astype(np.float32)).bfloat16()
    weights, summary = ridge.fit_ridge_cv(x_sig, y_sig, folds)
    assert summary["underdetermined_n_lt_d"] is True
    assert summary["oof_centered_cos"] > 0.90
    assert summary["ridge_overfit"] is False
    assert summary["eligible"] is True
    assert 0.0 < summary["effective_rank_at_lambda_star"] < n

    # Roundtrip save/load .safetensors + apply_ridge.
    w_path = tmp_path / "ridge.safetensors"
    w_sha = ridge.save_ridge_weights(w_path, weights)
    loaded_w, loaded_sha = ridge.load_ridge_weights(w_path, expected_sha=w_sha)
    assert loaded_sha == w_sha
    pred = ridge.apply_ridge(x_sig, loaded_w)
    assert pred.dtype == torch.bfloat16 and pred.shape == (n, d)

    # Pure noise: must trigger ridge_overfit = True!
    x_noise = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32)).bfloat16()
    y_noise = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32)).bfloat16()
    _, noise_sum = ridge.fit_ridge_cv(x_noise, y_noise, folds)
    assert noise_sum["ridge_overfit"] is True
    assert noise_sum["eligible"] is False


def test_hop1_foldback_never_calls_lm_head_and_self_patch(monkeypatch):
    model = tiny_qwen(seed=11, num_layers=14, hidden_size=16, vocab_size=1200)
    panel, _, h2_slot = compact_foldback_panel(n_train_per_fold=4)
    h1_slots = panel["audit"]["h1_slot_positions"]

    def forbid_lm_head(*args, **kwargs):
        raise AssertionError("lm_head MUST NOT be called during Hop 1 foldback extraction!")

    monkeypatch.setattr(model.lm_head, "forward", forbid_lm_head)
    donor_slots = torch.randn(8, 4, 16, dtype=torch.bfloat16)
    out = inf.extract_hop1_taps(
        model,
        [r["neutral"] for r in panel["h1_rows"][:8]],
        taps=(8, 10, 14),
        in_depth=4,
        donor_slots=donor_slots,
        slot_positions=h1_slots,
        return_logits=False,
    )
    assert set(out["taps"]) == {8, 10, 14}
    assert "logits" not in out
    monkeypatch.undo()

    # Bit-exact Hop-1 4-slot and Hop-2 slot-44 self-patch identities.
    enc_h1 = inf.encode_h2_batch(model, [r["neutral"] for r in panel["h1_rows"][:8]], depth=4)
    sp1 = inf.check_h1_self_patch(model, enc_h1["h"], enc_h1["logits"], h1_slots, depth=4)
    assert sp1["passed"] is True

    enc_h2 = inf.encode_h2_batch(model, [r["neutral"] for r in panel["h2_rows"][:8]], depth=4)
    sp2 = inf.check_h2_self_patch(model, enc_h2["h"], enc_h2["logits"], slot=h2_slot, depth=4)
    assert sp2["passed"] is True

    # Offline descriptive logit-lens readout.
    cat_tokens = [panel["eval_tokens"][c] for c in protocol.CATEGORIES]
    vecs = torch.randn(120, 16, dtype=torch.bfloat16)
    targets = torch.randn(120, 16, dtype=torch.bfloat16)
    ll = inf.logit_lens_readout(model, vecs, panel["h1_rows"], cat_tokens, targets, torch.zeros(16))
    assert ll["n"] == 120
    assert 0.0 <= ll["top1_noun_rate"] <= 1.0
    assert "centered_cos" in ll["eval_geometry_vs_h2_t"]
    assert "raw_cos" in ll["eval_geometry_vs_h2_t"]


def test_exhaustive_ordered_decision_table():
    ok_screen = {"passed": True}
    bad_screen = {"passed": False}
    ok_pre = {"a": {"passed": True}, "b": {"passed": True}}
    bad_pre = {"a": {"passed": True}, "b": {"passed": False}}
    pass_gate = {"passed": True, "partial_passed": True}
    part_gate = {"passed": False, "partial_passed": True}
    fail_gate = {"passed": False, "partial_passed": False}

    # 1. Stage 1 text_miss beats everything.
    d = metrics.decide(bad_screen, bad_pre, [], {}, ridge_overfit=False)
    assert d["interpretation"] == "text_miss" and d["winner"] is None

    # 2. Broken shared precondition always returns inconclusive.
    d = metrics.decide(
        ok_screen,
        bad_pre,
        ["FOLD-DIRECT-28", "FOLD-RIDGE-28"],
        {"FOLD-DIRECT-28": pass_gate, "FOLD-RIDGE-28": pass_gate},
        ridge_overfit=False,
    )
    assert d["interpretation"] == "inconclusive" and d["failed_preconditions"] == ["b"]

    # 3. Overfit ridge ineligible does NOT block an excellent FOLD-DIRECT-28!
    d = metrics.decide(
        ok_screen,
        ok_pre,
        ["FOLD-DIRECT-28"],
        {"FOLD-DIRECT-28": pass_gate},
        ridge_overfit=True,
    )
    assert d["interpretation"] == "PASS_DIRECT"
    assert d["winner"] == "FOLD-DIRECT-28"
    assert d["ridge_overfit"] is True

    # 4. PASS_DIRECT takes precedence over PASS_RECON when both pass.
    d = metrics.decide(
        ok_screen,
        ok_pre,
        ["FOLD-DIRECT-28", "FOLD-RIDGE-28"],
        {"FOLD-DIRECT-28": pass_gate, "FOLD-RIDGE-28": pass_gate},
        ridge_overfit=False,
    )
    assert d["interpretation"] == "PASS_DIRECT" and d["winner"] == "FOLD-DIRECT-28"

    # 5. PASS_RECON when direct misses and eligible ridge passes.
    d = metrics.decide(
        ok_screen,
        ok_pre,
        ["FOLD-DIRECT-28", "FOLD-RIDGE-28"],
        {"FOLD-DIRECT-28": part_gate, "FOLD-RIDGE-28": pass_gate},
        ridge_overfit=False,
    )
    assert d["interpretation"] == "PASS_RECON" and d["winner"] == "FOLD-RIDGE-28"

    # 6. PARTIAL when neither passes and an eligible arm clears both 40% lower-bound cutoffs.
    d = metrics.decide(
        ok_screen,
        ok_pre,
        ["FOLD-DIRECT-28"],
        {"FOLD-DIRECT-28": part_gate},
        ridge_overfit=True,
    )
    assert d["interpretation"] == "PARTIAL" and d["winner"] is None and d["ridge_overfit"] is True

    # 7. FAIL when no eligible arm reaches PARTIAL.
    d = metrics.decide(
        ok_screen,
        ok_pre,
        ["FOLD-DIRECT-28", "FOLD-RIDGE-28"],
        {"FOLD-DIRECT-28": fail_gate, "FOLD-RIDGE-28": fail_gate},
        ridge_overfit=False,
    )
    assert d["interpretation"] == "FAIL" and d["winner"] is None


def test_end_to_end_text_miss_stops_before_fit_and_patch(tmp_path):
    model = tiny_qwen(seed=31, num_layers=14, hidden_size=16, vocab_size=1200)
    panel, tok, h2_slot = compact_foldback_panel(n_train_per_fold=4)
    recon_path = save_dummy_recon(tmp_path / "recon.safetensors", dim=16, rank=4)
    out = tmp_path / "run_text_miss"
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
        in_depth=4,
        primary_tap=14,
        desc_taps=(8, 10, 12),
        h2_slot=h2_slot,
        short_slot=8,
    )
    assert res["interpretation"] == "text_miss"
    assert (out / "screen.json").is_file()
    assert not (out / "ridge-seal.json").exists()
    assert not list(out.glob("arm-*.npz"))


def test_end_to_end_overfit_ridge_unrun_and_full_recount(tmp_path, monkeypatch):
    """Run full pipeline past Stage 1 (mocked Stage 1 gate only) and verify overfit ridge stays unrun."""
    model = tiny_qwen(seed=42, num_layers=14, hidden_size=16, vocab_size=1200)
    panel, tok, h2_slot = compact_foldback_panel(n_train_per_fold=4)
    recon_path = save_dummy_recon(tmp_path / "recon.safetensors", dim=16, rank=4)
    out = tmp_path / "run_full"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    # Force Stage 1 screen passed while keeping real model execution for all Stage 2/3 code.
    orig_screen = ex.screen_text

    def forced_pass_screen(*args, **kwargs):
        s = orig_screen(*args, **kwargs)
        s["passed"] = True
        s["missed"] = []
        return s

    monkeypatch.setattr(ex, "screen_text", forced_pass_screen)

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
        in_depth=4,
        primary_tap=14,
        desc_taps=(8, 10, 12),
        h2_slot=h2_slot,
        short_slot=8,
    )
    # Random tiny_qwen has uncorrelated layers -> ridge_overfit should be True and FOLD-RIDGE-28 unrun!
    assert (out / "screen.json").is_file()
    assert (out / "ridge-seal.json").is_file()
    assert (out / "logit-lens.json").is_file()
    assert res["preconditions"]["self_patch_h1"]["passed"] is True
    assert res["preconditions"]["self_patch_h2"]["passed"] is True
    assert res["preconditions"]["vector_reuse_exact"]["passed"] is True
    assert res["preconditions"]["wrong_q_reorder_exact"]["passed"] is True
    assert res["preconditions"]["overfit_ridge_unrun"]["passed"] is True
    assert res["wrong_q"]["FOLD-DIRECT-28"]["reorder_verified"] is True

    # Verify strict pre-patch seal ordering in progress.jsonl!
    events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
    screen_idx = next(i for i, e in enumerate(events) if e.get("phase") == "stage1" and e.get("event") == "sealed")
    ridge_idx = next(i for i, e in enumerate(events) if e.get("phase") == "ridge" and e.get("event") == "sealed")
    patch_idx = next(i for i, e in enumerate(events) if e.get("phase") == "h2_patch" and e.get("event") == "saved")
    assert screen_idx < ridge_idx < patch_idx

    if res["ridge_overfit"]:
        assert "FOLD-RIDGE-28" not in res["executed_primary_arms"]
        assert not (out / "arm-FOLD-RIDGE-28.npz").exists()
        assert res["eligible_arms"] == ["FOLD-DIRECT-28"]
    else:
        assert "FOLD-RIDGE-28" in res["executed_primary_arms"]
        assert (out / "arm-FOLD-RIDGE-28.npz").is_file()

    # Verify runner.finish seals completed.json & report.json cleanly.
    res.update(
        plan_sha256=files.pop("plan.json"),
        files=files,
    )
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()


def test_end_to_end_eligible_ridge_executed_and_recounted(tmp_path, monkeypatch):
    """Exercise the ridge_overfit=False path end-to-end (both primary arms + WRONG-Q + PERM-H1)."""
    model = tiny_qwen(seed=43, num_layers=14, hidden_size=16, vocab_size=1200)
    panel, tok, h2_slot = compact_foldback_panel(n_train_per_fold=4)
    recon_path = save_dummy_recon(tmp_path / "recon.safetensors", dim=16, rank=4)
    out = tmp_path / "run_eligible"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    orig_screen = ex.screen_text

    def forced_pass_screen(*args, **kwargs):
        s = orig_screen(*args, **kwargs)
        s["passed"] = True
        s["missed"] = []
        return s

    orig_fit = ex.fit_ridge_cv

    def forced_non_overfit_fit(*args, **kwargs):
        w, s = orig_fit(*args, **kwargs)
        s["ridge_overfit"] = False
        s["eligible"] = True
        return w, s

    monkeypatch.setattr(ex, "screen_text", forced_pass_screen)
    monkeypatch.setattr(ex, "fit_ridge_cv", forced_non_overfit_fit)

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
        in_depth=4,
        primary_tap=14,
        desc_taps=(8, 10, 12),
        h2_slot=h2_slot,
        short_slot=8,
    )
    assert res["ridge_overfit"] is False
    assert res["eligible_arms"] == ["FOLD-DIRECT-28", "FOLD-RIDGE-28"]
    assert res["executed_primary_arms"] == ["FOLD-DIRECT-28", "FOLD-RIDGE-28"]
    assert (out / "arm-FOLD-RIDGE-28.npz").is_file()
    assert (out / "arm-WRONGQ-FOLD-RIDGE-28.npz").is_file()
    assert (out / "arm-PERM-FOLD-RIDGE-28.npz").is_file()
    assert res["wrong_q"]["FOLD-DIRECT-28"]["reorder_verified"] is True
    assert res["wrong_q"]["FOLD-RIDGE-28"]["reorder_verified"] is True
    assert res["preconditions"]["wrong_q_reorder_exact"]["passed"] is True
    assert res["preconditions"]["vector_reuse_exact"]["passed"] is True
    assert "FOLD-RIDGE-28" in res["logit_lens"]
    assert "FOLD-RIDGE-28_minus_FOLD-DIRECT-28" in res["arm_contrasts"]


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    panel = inputs.build(tok)
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    assert panel["audit"]["n_banks"] == 30
    assert panel["audit"]["n_h1"] == 120
    assert panel["audit"]["n_h2_rows"] == 960
    assert panel["audit"]["n_train_examples"] == 1024
    assert panel["audit"]["overlap"] == 0
    assert panel["audit"]["token_overlap"] == 0
