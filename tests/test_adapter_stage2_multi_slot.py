"""CPU unit and integration tests for Step 3c multi-slot copy, permutation, substitution and semantics."""

import ast
import json
import os
from collections import Counter
from pathlib import Path
from time import monotonic

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.bench import FILLER, WORDS
from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import Qwen2TokenizerFast, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_fresh.inputs import digest
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_multi_slot import (
    experiment as ex,
    inference as inf,
    inputs,
    metrics,
    protocol,
    runner,
)
from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
from slrn.adapter.stage2_slot_patch.inference import same


def tiny_qwen(seed=23):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=300,
        hidden_size=16,
        num_hidden_layers=28,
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


class _OfflineTokenizer:
    """Deterministic offline tokenizer satisfying Renderer & Qwen2 chat-template invariants."""

    def __init__(self):
        self._vocab = {" unknown": 9788}
        self._next = 10000
        specials = (
            list(WORDS)
            + [w for g in protocol.PRIMARY_POOLS.values() for w in g]
            + [w for g in protocol.NEW_POOLS.values() for w in g]
            + list(protocol.PRIMARY_CATEGORIES)
            + list(protocol.NEW_CATEGORIES)
            + list(protocol.LETTERS)
            + ["yes", "no"]
        )
        for word in specials:
            self._id(" " + word)

    def _id(self, piece):
        if piece not in self._vocab:
            self._vocab[piece] = self._next
            self._next += 1
        return self._vocab[piece]

    def apply_chat_template(self, messages, tokenize=False, continue_final_message=True):
        assert not tokenize and continue_final_message
        parts = []
        for i, m in enumerate(messages):
            tail = "" if i == len(messages) - 1 else "<|im_end|>\n"
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}{tail}")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False, truncation=False):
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
                if j < n and text[j].isdigit():
                    out.append(self._id(" "))
                    i += 1
                elif j < n and text[j].isalpha():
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


def compact_panel():
    """Remap full offline-built panel into short (<24-token) sequences and compact IDs (<300) for fast CPU tests."""
    full = inputs.build(_OfflineTokenizer())
    ans_toks = sorted(set(full["tokens"].values()))
    remap = {t: i + 1 for i, t in enumerate(ans_toks)}
    unk_id = remap[full["tokens"]["unknown"]]
    task_tok = {"copy": 250, "category": 251, "find_by_category": 252, "same_category": 253}

    batches = []
    for b in full["batches"]:
        k = b["k"]
        spos = [2 + 2 * i for i in range(k)]
        rows = []
        for r in b["rows"]:
            slot_vals = [remap[r["true"][p]] for p in r["slot_positions"]]
            t_seq = [240, 241]
            n_seq = [240, 241]
            for v in slot_vals:
                t_seq.extend([v, 242])
                n_seq.extend([unk_id, 242])
            tail = [task_tok[r["task"]], (r["slot_q"] or 0) + 260, 243]
            t_seq.extend(tail)
            n_seq.extend(tail)
            rows.append(
                {
                    **r,
                    "gold": remap[r["gold"]],
                    "true": t_seq,
                    "neutral": n_seq,
                    "slot_positions": spos,
                }
            )
        batches.append({**b, "width": len(rows[0]["true"]), "slot_positions": spos, "rows": rows})

    return {
        "tokens": {k: remap[v] for k, v in full["tokens"].items()},
        "candidates": {k: [remap[v] for v in vs] for k, vs in full["candidates"].items()},
        "short_donors": {
            k: {**v, "token": remap[v["token"]], "ids": [244] * 8 + [remap[v["token"]]]}
            for k, v in full["short_donors"].items()
        },
        "batches": batches,
        "audit": full["audit"],
    }


def test_disjoint_schedule_clopper_pearson_and_build_roundtrip():
    # Exact Clopper-Pearson one-sided 97.5% upper bound check!
    assert metrics.clopper_pearson_upper(0, 72) < 0.05
    assert 0.0499 < metrics.clopper_pearson_upper(0, 72) < 0.0500
    assert metrics.clopper_pearson_upper(1, 72) > 0.05
    assert metrics.clopper_pearson_upper(0, 48) > 0.07

    clusters = inputs.draw_schedule()
    assert len(clusters["k4"]) == 72 and len(clusters["k2"]) == 24 and len(clusters["k8"]) == 24 and len(clusters["new4"]) == 32
    # Orthogonal 4x4 on first 48 K=4 semantic banks and 32 Block D banks.
    star_rot = Counter((cl["s_star"], cl["rot"]) for cl in clusters["k4"][:48])
    other_rot = Counter((cl["s_other"], cl["rot"]) for cl in clusters["k4"][:48])
    assert len(star_rot) == 16 and set(star_rot.values()) == {3}
    assert len(other_rot) == 16 and set(other_rot.values()) == {3}

    # Full offline build() + digest() + sort_keys roundtrip.
    panel = inputs.build(_OfflineTokenizer())
    pin = digest(panel)
    assert isinstance(pin, str) and len(pin) == 64
    assert json.loads(json.dumps(panel, sort_keys=True)) == panel == inputs.build(_OfflineTokenizer())
    assert panel["audit"]["total_rows"] == 2672
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad")


def test_real_tokenizer_opt_in():
    tok_path = os.environ.get("SLRN_TOKENIZER")
    if not tok_path:
        pytest.skip("set SLRN_TOKENIZER to pinned Qwen2.5 tokenizer directory to run")
    tok = Qwen2TokenizerFast.from_pretrained(tok_path, local_files_only=True)
    panel = inputs.build(tok)
    assert len(digest(panel)) == 64
    assert json.loads(json.dumps(panel, sort_keys=True)) == panel
    assert panel["audit"]["total_rows"] == 2672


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


def test_multi_slot_patch_identity_and_recon_pin(tmp_path):
    model = tiny_qwen(seed=29)
    p = compact_panel()
    recon_file = save_dummy_recon(tmp_path / "RES-RECON.safetensors", dim=16, rank=4)
    with pytest.raises(ValueError, match="weight pin drift"):
        inf.load_pinned_recon(recon_file, model, strict_pin=True)
    mod, meta = inf.load_pinned_recon(recon_file, model, strict_pin=False)
    assert meta["rank"] == 4 and meta["dim"] == 16 and not any(x.requires_grad for x in mod.parameters())

    for target_k in (2, 4, 8):
        batch = next(b for b in p["batches"] if b["block"] == "primary" and b["k"] == target_k and b["task"] == "copy")
        rows = batch["rows"][:4]
        spos = batch["slot_positions"]
        n_enc = inf.encode_batch(model, [r["neutral"] for r in rows])
        t_enc = inf.encode_batch(model, [r["true"] for r in rows])
        assert inf.check_self_patch_identity(model, n_enc["h"], n_enc["logits"], spos)["passed"] is True
        pos_idx = torch.as_tensor(spos, dtype=torch.long)
        y_diff, _ = inf.run_multi_slot_patch(model, n_enc["h"], t_enc["h"][:, pos_idx, :], spos)
        assert not same(y_diff, n_enc["logits"])


def test_decision_table_winner_rule_clopper_pearson_and_conditional_semantics():
    p = compact_panel()
    idx72 = metrics.draws(72, 500)

    def make_arm(copy_rate=1.0, perm_rate=1.0, sem_rate=0.5, flip_banks=0):
        out = {}
        for batch in p["batches"]:
            rows = batch["rows"]
            cand = p["candidates"][batch["cand_key"]]
            logits = torch.full((len(rows), 300), -5.0, dtype=torch.float32)
            for i, r in enumerate(rows):
                c = r["cluster"]
                if r["task"] == "copy" and r["block"] == "primary":
                    n_c = protocol.CLUSTER_COUNTS[f"k{r['k']}"]
                    rate = perm_rate if r["stage"] == "perm" else copy_rate
                    hit = c < int(round(rate * n_c))
                    if r["stage"] == "edit" and r["role"] == "collateral" and r["slot_q"] == (0 if c % 4 != 0 else 1) and c < flip_banks:
                        hit = not hit
                else:
                    n_c = protocol.CLUSTER_COUNTS["new4" if r["block"] == "new_k4" else ("k4_sem" if r["k"] == 4 else f"k{r['k']}")]
                    hit = c < int(round(sem_rate * n_c))
                pred = r["gold"] if hit else next(tok for tok in cand if tok != r["gold"])
                logits[i, pred] = 5.0
            out[batch["id"]] = inf.score_batch(batch, logits, cand)
        return out

    t_good = make_arm(1.0, 1.0, sem_rate=0.5, flip_banks=0)
    n_zero = make_arm(0.0, 0.0, sem_rate=0.0, flip_banks=0)

    # 1. Text miss stops.
    scr_bad = metrics.screen_text(p, {"T": make_arm(0.5, 1.0), "N": n_zero}, idx72)
    assert not scr_bad["passed"] and metrics.decide(scr_bad, {}, {})["interpretation"] == "text_miss"

    # 2. Both arms pass with 0/72 flips -> winner defaults to 0-param RES-DIRECT (tied).
    scr = metrics.screen_text(p, {"T": t_good, "N": n_zero}, idx72)
    assert scr["passed"] is True
    data_pass = {
        "T": t_good,
        "N": n_zero,
        "ORACLE-U": make_arm(1.0, 1.0, sem_rate=0.5),
        "RES-DIRECT": make_arm(1.0, 1.0, sem_rate=0.5, flip_banks=0),
        "RES-RECON-FROZEN": make_arm(1.0, 1.0, sem_rate=0.5, flip_banks=0),
        "WRONG-RES-DIRECT": make_arm(0.0, 0.0, sem_rate=0.0),
        "WRONG-RES-RECON-FROZEN": make_arm(0.0, 0.0, sem_rate=0.0),
    }
    good_recon = {"pin_verified": True, "sha256": protocol.STEP2_RES_RECON_SHA}
    good_sp = {"all_passed": True, "batches_checked": len(p["batches"])}
    res = metrics.recount_full(p, data_pass, idx72, screen=scr, recon_meta=good_recon, self_patch_identity=good_sp)
    assert res["interpretation"] == "PASS" and res["winner"] == "RES-DIRECT"
    assert res["primary_gates"]["RES-DIRECT"]["collateral"]["bank_any_flip"]["flips"] == 0
    assert res["primary_gates"]["RES-DIRECT"]["collateral"]["bank_any_flip"]["exact_upper_975"] < 0.05
    # Verify frozen T-correct conditional semantic retention!
    cat_sem = res["descriptive_semantics"]["k4_category"]
    assert cat_sem["t_coverage"]["t_hits"] == 48 and cat_sem["arms"]["RES-DIRECT"]["on_t_hits"]["rate"] == 1.0

    # 3. RES-RECON-FROZEN beats RES-DIRECT strictly with 0 flips -> winner = RES-RECON-FROZEN!
    data_recon_wins = {**data_pass, "RES-DIRECT": make_arm(0.90, 0.90, sem_rate=0.5, flip_banks=0)}
    res_rw = metrics.recount_full(p, data_recon_wins, idx72, screen=scr, recon_meta=good_recon, self_patch_identity=good_sp)
    assert res_rw["interpretation"] == "PASS" and res_rw["winner"] == "RES-RECON-FROZEN"

    # 4. Even 1/72 bank flip fails exact < 5% Clopper-Pearson upper bound (7.49% >= 5%) -> PARTIAL!
    data_one_flip = {
        **data_pass,
        "RES-DIRECT": make_arm(1.0, 1.0, flip_banks=1),
        "RES-RECON-FROZEN": make_arm(1.0, 1.0, flip_banks=1),
    }
    res_p = metrics.recount_full(p, data_one_flip, idx72, screen=scr, recon_meta=good_recon, self_patch_identity=good_sp)
    assert res_p["interpretation"] == "PARTIAL"
    assert res_p["primary_gates"]["RES-DIRECT"]["collateral"]["passed"] is False


def test_end_to_end_rehearsal_both_paths(tmp_path, monkeypatch):
    model = tiny_qwen(seed=37)
    p = compact_panel()
    recon_file = save_dummy_recon(tmp_path / "RES-RECON.safetensors", dim=16, rank=4)

    # Path 1: natural text_miss stops before patching.
    out_m = tmp_path / "run_miss"
    out_m.mkdir()
    files_m = {"plan.json": atomic(out_m / "plan.json", {"test": True})}
    start = monotonic()
    res_m = ex.run(model, p, recon_file, out_m, Progress(out_m), start + 600, files_m, strict_pin=False, n_draws=200)
    assert res_m["interpretation"] == "text_miss" and not list(out_m.glob("patch-*"))

    # Path 2: forced text gate pass exercises full 43-batch patching + recount + finish().
    out_f = tmp_path / "run_full"
    out_f.mkdir()
    files_f = {"plan.json": atomic(out_f / "plan.json", {"test": True})}
    orig_screen = metrics.screen_text

    def forced_screen(panel, text_data, index72):
        s = orig_screen(panel, text_data, index72)
        s["passed"] = True
        s["missed"] = []
        return s

    monkeypatch.setattr(ex, "screen_text", forced_screen)
    res_f = ex.run(model, p, recon_file, out_f, Progress(out_f), start + 600, files_f, strict_pin=False, n_draws=200)
    assert len(list(out_f.glob("patch-*.npz"))) == len(p["batches"])
    assert res_f["preconditions"]["self_patch_identity"]["passed"] is True
    assert "k4_category" in res_f["descriptive_semantics"]
    res_f.update(files=files_f, plan_sha256=files_f.pop("plan.json"))
    atomic(out_f / "result.json", res_f)
    (out_f / "worker-stack.log").touch()
    runner.finish(out_f, start, 0)
    rep, _ = receipt(out_f, sha(out_f / "report.json"))
    assert rep["interpretation"] == res_f["interpretation"]
