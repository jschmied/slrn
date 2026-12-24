"""CPU unit, planted-control, and end-to-end tests for Exit 2 trained foldback bridge."""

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
from slrn.adapter.stage2_semantic_slot.inputs import POOLS, draw as step1_draw
from slrn.adapter.stage2_trained_foldback import (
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


def compact_exit2_panel():
    """Compact Exit 2 panel preserving exact 30 eval banks/960 H2 rows + compact train/val LATENT-H1/H2 contexts."""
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
        return [200, 201, 202, 203, tag, slot_toks[0], 210, slot_toks[1], 210, slot_toks[2], 210, slot_toks[3], 211, 215, q_tok, 219]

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
        n_b = len(wlist) // 4
        for b in range(n_b):
            h2_num = h2_off + b
            h2_neut[str(h2_num)] = [300, 301, 302, 303, 304, 310 + b, 125, 320, 321, 322]
        for arr in range(n_arr):
            rng = Random((2700 if is_val else 2600) + arr)
            perm = list(wlist)
            rng.shuffle(perm)
            for b in range(n_b):
                bw = perm[b * 4 : (b + 1) * 4]
                h1_num = h1_off + b
                h2_num = h2_off + b
                dkeys = [reg_donor(h1_num, w) for w in bw]
                base_idx = len(ctxs)
                for q, w in enumerate(bw):
                    tp_key = f"{h2_num}:{w}"
                    if tp_key not in target_prefixes:
                        target_prefixes[tp_key] = [300, 301, 302, 303, 304, 310 + b, tokens[w]]
                    row = {
                        "ctx_idx": base_idx + q,
                        "arrangement": arr,
                        "bank_idx": b,
                        "slot_q": q,
                        "h1_number": h1_num,
                        "h2_number": h2_num,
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
        return ctxs, h2_neut

    train_ctx, train_h2_neut = mk_split(train_words, 2, 760, 200, is_val=False)
    val_ctx, val_h2_neut = mk_split(val_words, 2, 840, 280, is_val=True)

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

    spans = {"h1_width": 16, "h1_slots": h1_slots, "h2_len": 10, "h2_slot": h2_slot, "short_slot": short_slot}
    tok_to_word = {v: k for k, v in tokens.items()}
    panel = {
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


def test_protocol_pins_admit_word_splits_and_param_count():
    plan_path = protocol.ROOT.parents[1] / "docs/adapter-stage2-trained-foldback.md"
    assert sha(plan_path) == protocol.PLAN
    pin = digest(protocol.sources())
    assert protocol.admit(pin) == protocol.sources()
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")

    tr, va = inputs.build_word_splits()
    assert len(tr) == 320 and len(va) == 80
    assert digest(tr) == protocol.TRAIN_WORDS_SHA
    assert digest(va) == protocol.VAL_WORDS_SHA
    assert br.FoldbackBridge(1536, rank=protocol.BRIDGE_RANK).param_count() == protocol.BRIDGE_PARAMS_1536
    assert metrics.draws(30, 200000).shape == (200000, 30)


def test_terminal_val_miss_stops_with_zero_eval_forwards_and_non_eval_self_patch(tmp_path):
    """Verify #4906/#4929: terminal val_miss seals non-eval self-patch receipts & creates ZERO eval files."""
    model = tiny_qwen(seed=43, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_exit2_panel()
    initial_fp = fingerprint(model, {}, {})
    out = tmp_path / "run_val_miss"
    out.mkdir()
    log = Progress(out)
    files = {"plan.json": atomic(out / "plan.json", {"test": True})}

    res = ex.run(
        model, tok, panel, recon, out, log, monotonic() + 120.0, files,
        initial_fp=initial_fp, epochs=2, rank=4, n_draws=500,
    )
    assert res["interpretation"] == "val_miss"
    assert res["eval_executed"] is False
    assert res["integrity_checks"]["h1_self_patch"]["passed"] is True
    assert res["integrity_checks"]["h2_self_patch"]["passed"] is True
    assert res["integrity_checks"]["adapter_reload_verified"]["passed"] is True
    assert res["integrity_checks"]["val_wrong_q_reorder"]["passed"] is True
    assert (out / "adapter.safetensors").is_file()
    assert (out / "val_epochs.json").is_file()
    assert (out / "val_report.json").is_file()
    assert (out / "val_copy.npz").is_file()
    assert (out / "val_wrong_q.npz").is_file()
    # ZERO eval forwards -> no eval receipts exist!
    assert not (out / "text-h1.npz").exists()
    assert not (out / "arm-TRAINED-FOLD-28.npz").exists()
    assert fingerprint(model, {}, {}) == initial_fp

    res.update(plan_sha256=files.pop("plan.json"), files=files)
    (out / "worker-stack.log").write_text("")
    atomic(out / "result.json", res)
    runner.finish(out, monotonic() - 1.0, 0)
    assert (out / "completed.json").is_file()
    assert (out / "report.json").is_file()


def test_planted_controls_reload_mismatch_lm_head_and_full_eval_verdicts(tmp_path, monkeypatch):
    """Planted controls: tampered adapter reload fails closed, lm_head forbidden on LATENT-H1, all 5 verdicts verified."""
    model = tiny_qwen(seed=47, num_layers=4, hidden_size=16, vocab_size=400)
    recon = tiny_recon(dim=16, rank=4)
    panel, tok = compact_exit2_panel()

    # 1. Planted tampered adapter.safetensors MUST fail load_bridge_verified!
    b_mod = br.FoldbackBridge(16, rank=4)
    sd = {k: v.detach().clone() for k, v in b_mod.state_dict().items()}
    p = tmp_path / "adapter.safetensors"
    s_sha = br.save_bridge_atomic(p, sd)
    br.load_bridge_verified(p, 16, 4, torch.device("cpu"), expected_state=sd, expected_sha=s_sha)
    bad_sd = {k: v.clone() for k, v in sd.items()}
    bad_sd["b_out"] = bad_sd["b_out"] + 0.5
    with pytest.raises(ValueError, match="byte mismatch"):
        br.load_bridge_verified(p, 16, 4, torch.device("cpu"), expected_state=bad_sd, expected_sha=s_sha)

    # 2. Planted lm_head forbidden during LATENT-H1 extraction!
    def forbid(*a, **kw):
        raise RuntimeError("lm_head forbidden")

    monkeypatch.setattr(model.lm_head, "forward", forbid)
    donors = torch.randn((4, 4, 16), dtype=torch.bfloat16)
    taps = inf.extract_hop1_taps(
        model,
        [r["neutral_h1"] for r in panel["val_contexts"][:4]],
        taps=(4,),
        in_depth=2,
        donor_slots=donors,
        slot_positions=panel["spans"]["h1_slots"],
        return_logits=False,
    )
    assert taps["taps"][4].shape == (4, 16)
    monkeypatch.undo()

    # 3. Exhaustive 5-way verdict + Step 4a GOLD-H2 gain screen check via decide_full!
    ok_i = {"a": {"passed": True}}
    bad_i = {"a": {"passed": False}}
    v_ok = {"integrity_passed": True, "gate_passed": True}
    v_miss = {"integrity_passed": True, "gate_passed": False}
    assert metrics.decide_full(bad_i, v_ok, {"pass_all": True, "partial_all": True})["interpretation"] == "inconclusive"
    assert metrics.decide_full(ok_i, v_miss, {"pass_all": True, "partial_all": True})["interpretation"] == "val_miss"
    assert metrics.decide_full(ok_i, v_ok, {"pass_all": True, "partial_all": True})["interpretation"] == "PASS"
    assert metrics.decide_full(ok_i, v_ok, {"pass_all": False, "partial_all": True})["interpretation"] == "PARTIAL"
    assert metrics.decide_full(ok_i, v_ok, {"pass_all": False, "partial_all": False})["interpretation"] == "FAIL"

    # 4. Full eval execution path rehearsal (by temporarily lowering VAL_COPY_FLOOR to 0.0 to exercise Phase 3!).
    monkeypatch.setattr(metrics, "VAL_COPY_FLOOR", 0.0)
    monkeypatch.setattr(metrics, "VAL_WRONG_Q_MAX", 1.01)
    out_ev = tmp_path / "run_full_eval"
    out_ev.mkdir()
    log_ev = Progress(out_ev)
    files_ev = {"plan.json": atomic(out_ev / "plan.json", {"test": True})}
    res_ev = ex.run(
        model, tok, panel, recon, out_ev, log_ev, monotonic() + 120.0, files_ev,
        epochs=1, rank=4, n_draws=500,
    )
    assert res_ev["eval_executed"] is True
    assert res_ev["integrity_checks"]["null_h1"]["passed"] is True
    assert res_ev["integrity_checks"]["wrong_q_reorder"]["passed"] is True
    assert res_ev["integrity_checks"]["reuse_8_rows_verified"]["passed"] is True
    assert (out_ev / "arm-TRAINED-FOLD-28.npz").is_file()
    assert (out_ev / "arm-PERM-H1.npz").is_file()
    assert res_ev["validation"]["fit"]["precision"] == "bfloat16"

    # 5. Planted expired deadline MUST fail closed with NO best-so-far fallback!
    out_to = tmp_path / "run_timeout"
    out_to.mkdir()
    log_to = Progress(out_to)
    files_to = {"plan.json": atomic(out_to / "plan.json", {"test": True})}
    with pytest.raises(ValueError, match="deadline"):
        ex.run(model, tok, panel, recon, out_to, log_to, monotonic() - 1.0, files_to, epochs=2, rank=4, n_draws=500)
    assert not (out_to / "report.json").exists()


def test_planted_recon_mutation_and_val_seal_tamper_fail_before_eval(tmp_path, monkeypatch):
    """Regression for #4944/#4945: live RES-RECON mutation or val_copy.npz tamper MUST fail with ZERO eval forwards."""
    model = tiny_qwen(seed=53, num_layers=4, hidden_size=16, vocab_size=400)
    panel, tok = compact_exit2_panel()
    monkeypatch.setattr(metrics, "VAL_COPY_FLOOR", 0.0)
    monkeypatch.setattr(metrics, "VAL_WRONG_Q_MAX", 1.01)

    # Case A: live RES-RECON parameter mutated right after val_report.json is written!
    recon_a = tiny_recon(dim=16, rank=4)
    out_a = tmp_path / "run_recon_mut"
    out_a.mkdir()
    log_a = Progress(out_a)
    files_a = {"plan.json": atomic(out_a / "plan.json", {"test": True})}
    orig_atomic = ex.atomic

    def mutate_recon_on_val_report(path, obj):
        res = orig_atomic(path, obj)
        if Path(path).name == "val_report.json":
            with torch.no_grad():
                recon_a.b.add_(0.5)
        return res

    monkeypatch.setattr(ex, "atomic", mutate_recon_on_val_report)
    with pytest.raises(ValueError, match="RES-RECON live state drift"):
        ex.run(model, tok, panel, recon_a, out_a, log_a, monotonic() + 120.0, files_a, epochs=1, rank=4, n_draws=500)
    assert not (out_a / "text-h1.npz").exists()
    assert not (out_a / "arm-GOLD-H2.npz").exists()
    monkeypatch.setattr(ex, "atomic", orig_atomic)

    # Case B: sealed val_copy.npz altered by 1 byte right after val_report.json is written!
    recon_b = tiny_recon(dim=16, rank=4)
    out_b = tmp_path / "run_val_tamper"
    out_b.mkdir()
    log_b = Progress(out_b)
    files_b = {"plan.json": atomic(out_b / "plan.json", {"test": True})}

    def tamper_val_copy_on_val_report(path, obj):
        res = orig_atomic(path, obj)
        if Path(path).name == "val_report.json":
            with (out_b / "val_copy.npz").open("ab") as f:
                f.write(b"\x00")
        return res

    monkeypatch.setattr(ex, "atomic", tamper_val_copy_on_val_report)
    with pytest.raises(ValueError):
        ex.run(model, tok, panel, recon_b, out_b, log_b, monotonic() + 120.0, files_b, epochs=1, rank=4, n_draws=500)
    assert not (out_b / "text-h1.npz").exists()
    assert not (out_b / "arm-GOLD-H2.npz").exists()


@pytest.mark.skipif(not os.environ.get("SLRN_TOKENIZER"), reason="real Qwen2 tokenizer opt-in")
def test_real_tokenizer_full_build():
    tok = Qwen2TokenizerFast.from_pretrained(os.environ["SLRN_TOKENIZER"], local_files_only=True)
    panel = inputs.build(tok)
    d1 = digest(panel)
    assert digest(json.loads(json.dumps(panel, sort_keys=True))) == d1
    assert len(panel["train_contexts"]) == 2560
    assert len(panel["val_contexts"]) == 160
    assert len(panel["h2_rows"]) == 960
    sp = panel["spans"]
    assert sp["h1_width"] == 66
    assert sp["h1_slots"] == [36, 41, 46, 51]
    assert sp["h2_len"] == 67
    assert sp["h2_slot"] == 44
    assert sp["short_slot"] == 8
