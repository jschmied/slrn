"""CPU unit and integration tests for Step 2 native activation reconstruction."""

import ast
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_native_recon import (
    adapters,
    experiment as ex,
    fit,
    inference as inf,
    inputs,
    metrics,
    protocol,
    runner,
)
from slrn.adapter.stage2_semantic_slot.inputs import POOLS
from slrn.adapter.stage2_slot_patch.inference import same


def tiny_qwen(seed=7):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=512,
        hidden_size=16,
        num_hidden_layers=28,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        attn_implementation="sdpa",
    )
    return Qwen2ForCausalLM(config).bfloat16().eval().requires_grad_(False)


def synthetic_panel():
    rows = []
    donors = {}
    eval_short_donors = {}
    for i in range(960):
        noun = i // 16 * 2 + (i % 4) // 2 + 1  # 1..120
        cat = 121 + (noun - 1) % 4  # 121..124
        donor = i // 16 * 16 + (i % 4) // 2 * 2
        x = [5] * 44 + [noun] + [6] * 20 + [i % 2 + 7, 9]
        rows.append(
            {
                "word": f"eval_{noun}",
                "true": x,
                "neutral": x[:44] + [0] + x[45:],
                "gold": cat if i % 2 else noun,
                "donor": donor,
                "opponent": i ^ 2,
                "label": str(cat),
                "rotation": i % 16 // 4,
                "position": i % 16 // 4,
                "order": str(i % 16 // 4),
                "provenance": "outside",
            }
        )
        if i == donor:
            c_prefix = [3] * 44 + [noun]
            donors[str(i)] = {"C": c_prefix + x[45:], "D": [4] * 8 + x}
            eval_short_donors[str(i)] = {
                "word": f"eval_{noun}",
                "number": 100 + i // 16,
                "token": noun,
                "short": [2] * 8 + [noun],
                "c_prefix": c_prefix,
            }
    eval_panel = {
        "rows": rows,
        "choices": list(range(1, 125)),
        "donors": donors,
        "batch_starts": list(range(0, 960, 64)),
    }
    train_neutral_prompts = [[5] * 44 + [0] + [6] * 20 + [7, 9 + k] for k in range(4)]
    train_pairs = []
    for k in range(64):
        tok_id = 200 + k
        num_idx = k % 4
        train_pairs.append(
            {
                "word": f"train_{k}",
                "number": 200 + num_idx,
                "neutral_index": num_idx,
                "gold": tok_id,
                "short": [2] * 8 + [tok_id],
                "prefix": [5] * 44 + [tok_id, 6],
            }
        )
    return {
        "eval": eval_panel,
        "eval_short_donors": eval_short_donors,
        "train_words": [f"train_{k}" for k in range(64)],
        "train_tokens": {f"train_{k}": 200 + k for k in range(64)},
        "train_neutral_prompts": train_neutral_prompts,
        "train_pairs": train_pairs,
        "audit": {
            "n_train": 256,
            "n_eval": 120,
            "overlap": 0,
            "token_overlap": 0,
            "short_slot": 8,
            "short_len": 9,
            "prefix_len": 46,
            "all_short_verified": True,
            "train_words_sha256": protocol.N_TRAIN_WORDS_SHA,
        },
    }


def test_disjoint_train_words_and_admit():
    words = inputs.train_words()
    eval_nouns = {w for group in POOLS.values() for w in group}
    reserved = eval_nouns | set(POOLS) | {"unknown"}
    assert len(words) == 256
    assert len(set(words)) == 256
    assert set(words).isdisjoint(reserved)
    with pytest.raises(ValueError, match="registration or source drift"):
        protocol.admit("bad-pin")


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


def test_lora_zero_init_param_counts_and_gradients():
    # Check exact Qwen2.5-1.5B parameter counts.
    res_15b = adapters.ResidualRecon(1536, rank=64, seed=191)
    kv_10_15b = adapters.KVRecon(18, 256, rank=10, seed=191)
    kv_14_15b = adapters.KVRecon(14, 256, rank=10, seed=191)
    assert adapters.param_count(res_15b) == 198144
    assert adapters.param_count(kv_10_15b) == 193536
    assert adapters.param_count(kv_14_15b) == 150528

    # Check exact step-0 zero-init and step-1/step-2 nonzero gradients.
    torch.manual_seed(11)
    x_res = torch.randn(16, 32)
    y_res = torch.randn(16, 32)
    mod_res = adapters.ResidualRecon(32, rank=8, seed=191, mu=x_res.mean(0))
    adapters.verify_zero_init(mod_res, x_res)
    opt = fit._optimizer(mod_res)
    loss1 = adapters.recon_loss(mod_res(x_res), y_res)
    loss1.backward()
    assert mod_res.B.grad.norm().item() > 0
    assert mod_res.b.grad.norm().item() > 0
    assert mod_res.A.grad.norm().item() == 0.0
    opt.step()
    opt.zero_grad()
    loss2 = adapters.recon_loss(mod_res(x_res), y_res)
    loss2.backward()
    assert mod_res.A.grad.norm().item() > 0

    x_kv = torch.randn(16, 4, 16)
    y_kv = torch.randn(16, 4, 16)
    mod_kv = adapters.KVRecon(4, 8, rank=4, seed=191, mu=x_kv.mean(0))
    adapters.verify_zero_init(mod_kv, x_kv)
    opt_kv = fit._optimizer(mod_kv)
    adapters.recon_loss(mod_kv(x_kv), y_kv).backward()
    assert mod_kv.B.grad.norm().item() > 0 and mod_kv.b.grad.norm().item() > 0
    opt_kv.step()
    opt_kv.zero_grad()
    adapters.recon_loss(mod_kv(x_kv), y_kv).backward()
    assert mod_kv.A.grad.norm().item() > 0


def test_kv_and_residual_self_patch_identity_and_causality():
    model = tiny_qwen(seed=13)
    p = synthetic_panel()
    group = p["eval"]["rows"][:8]
    n_enc = inf.encode_receiver_batch(model, [r["neutral"] for r in group])
    t_enc = inf.encode_receiver_batch(model, [r["true"] for r in group])
    ce_bridge = adapters.fresh_ce_baseline(model).eval().requires_grad_(False)

    # 1. Exact bit-for-bit self-patch replay across all 5 checks (res10, res14, kv10, kv14, ce_zero).
    checks = inf.check_self_patch_identity(model, n_enc, ce_bridge)
    assert checks["all_passed"]

    # 2. Replacing with a DIFFERENT donor's K/V DOES change logits, and leaves hooks clean.
    y_diff, _ = inf.run_kv_patch(model, n_enc["states"][10], t_enc["kv"], 10)
    assert not same(y_diff, n_enc["logits"])

    # 3. Replacing with a DIFFERENT donor's residual DOES change logits.
    y_res_diff, _ = inf.run_residual_patch(
        model, n_enc["states"][10], t_enc["states"][10][:, 44], 10
    )
    assert not same(y_res_diff, n_enc["logits"])

    # 4. Short donor extraction matches expected shapes (depths 10 & 14, 18 KV layers, head_dim CE).
    short_ids = [[2] * 8 + [k] for k in range(1, 9)]
    ext = inf.extract_slot_states(model, short_ids, 8, capture_ce=True)
    assert ext["res"][10].shape == (8, 16)
    assert ext["res"][14].shape == (8, 16)
    assert ext["kv"].shape == (8, 18, 16)  # 2 * kv_dim = 2 * 8 = 16
    assert ext["ce_raw"].shape == (8, 8)  # head_dim = 16 // 2 = 8


def test_decision_table_exhaustive():
    idx = metrics.draws(500)
    p = synthetic_panel()["eval"]

    def make_arm(cat_rate, copy_rate):
        """Construct synthetic logit arrays achieving exact per-pair cat_rate and copy_rate."""
        logits = torch.full((960, 512), -5.0, dtype=torch.float32)
        n_cat_pairs = int(round(cat_rate * 60))
        n_copy_pairs = int(round(copy_rate * 60))
        for i, row in enumerate(p["rows"]):
            pair_idx = i // 16
            is_cat = bool(i % 2)
            hit = (pair_idx < n_cat_pairs) if is_cat else (pair_idx < n_copy_pairs)
            target = row["gold"] if hit else (121 if (is_cat and row["gold"] != 121) else 122 if is_cat else 1 if row["gold"] != 1 else 2)
            logits[i, target] = 5.0
        parts = [inf.score_logits(p, s, logits[s : s + 64]) for s in p["batch_starts"]]
        return ex.combine(parts)

    def make_neutral():
        logits = torch.full((960, 512), -5.0, dtype=torch.float32)
        logits[:, 0] = 5.0
        parts = [inf.score_logits(p, s, logits[s : s + 64]) for s in p["batch_starts"]]
        return ex.combine(parts)

    def build_dataset(overrides):
        base = {
            "T": make_arm(1.0, 1.0),
            "N": make_neutral(),
            "ORACLE-U": make_arm(0.95, 0.95),
            "KV-ORACLE-U": make_arm(0.90, 0.90),
            "RES-DIRECT-44": make_arm(0.85, 0.85),
            "CE-BASELINE": make_arm(0.05, 0.05),
            "RES-DIRECT": make_arm(0.10, 0.10),
            "RES-RECON": make_arm(0.10, 0.10),
            "KV-DIRECT-ROPE": make_arm(0.10, 0.10),
            "KV-RECON": make_arm(0.10, 0.10),
        }
        for w in protocol.WRONG_ARMS:
            base[w] = make_arm(0.0, 0.0)
        for d14 in protocol.DEPTH14_ARMS:
            base[d14] = make_arm(0.50, 0.50)
        base.update(overrides)
        return base

    good_audit = synthetic_panel()["audit"]
    good_sp = {"all_passed": True, "batches_checked": 15}

    # 1. PASS: KV-RECON achieves 95% cat/copy/all_four vs CE 5%, ORACLE-U 95%.
    res_pass = metrics.recount(
        p, build_dataset({"KV-RECON": make_arm(0.95, 0.95)}), idx, audit=good_audit, self_patch_identity=good_sp
    )
    assert res_pass["interpretation"] == "PASS"
    assert res_pass["passing_arms"] == ["KV-RECON"]
    assert list(res_pass["depth_10"]["KV-RECON"].keys()) == ["category", "copy", "all_four"]

    # 2. PARTIAL: RES-RECON hits 60% all_four (below 70% PASS, above 40% floor and >0 pp over CE 5%).
    res_partial = metrics.recount(
        p, build_dataset({"RES-RECON": make_arm(0.60, 0.60)}), idx, audit=good_audit, self_patch_identity=good_sp
    )
    assert res_partial["interpretation"] == "PARTIAL"
    assert res_partial["partial_arms"] == ["RES-RECON"]

    # 3. NO_CE_ADVANTAGE: RES-RECON hits 60%, CE-BASELINE also hits 60%.
    res_no_ce = metrics.recount(
        p,
        build_dataset({"RES-RECON": make_arm(0.60, 0.60), "CE-BASELINE": make_arm(0.60, 0.60)}),
        idx,
        audit=good_audit,
        self_patch_identity=good_sp,
    )
    assert res_no_ce["interpretation"] == "NO_CE_ADVANTAGE"

    # 4. FAIL: All primary arms at 10%.
    res_fail = metrics.recount(
        p, build_dataset({}), idx, audit=good_audit, self_patch_identity=good_sp
    )
    assert res_fail["interpretation"] == "FAIL"

    # 5. inconclusive: wrong-donor swap control fails (>= 5%).
    res_wrong = metrics.recount(
        p,
        build_dataset({"KV-RECON": make_arm(0.95, 0.95), "WRONG-KV-RECON": make_arm(0.10, 0.10)}),
        idx,
        audit=good_audit,
        self_patch_identity=good_sp,
    )
    assert res_wrong["interpretation"] == "inconclusive"
    assert "wrong_donor_collapse" in res_wrong["failed_preconditions"]

    # 6. inconclusive: self-patch identity failed.
    res_sp = metrics.recount(
        p,
        build_dataset({"KV-RECON": make_arm(0.95, 0.95)}),
        idx,
        audit=good_audit,
        self_patch_identity={"all_passed": False},
    )
    assert res_sp["interpretation"] == "inconclusive"
    assert "self_patch_identity" in res_sp["failed_preconditions"]


def test_end_to_end_rehearsal_and_finish(tmp_path):
    model = tiny_qwen(seed=19)
    p = synthetic_panel()
    files = {"plan.json": atomic(tmp_path / "plan.json", {"test": True})}
    start = monotonic()
    result = ex.run(
        model,
        p,
        tmp_path,
        Progress(tmp_path),
        start + 600,
        files,
        steps=4,
        batch_size=16,
        res_rank=4,
        kv_rank=4,
        n_draws=200,
    )
    assert result["interpretation"] in {"inconclusive", "PASS", "PARTIAL", "NO_CE_ADVANTAGE", "FAIL"}
    assert result["preconditions"]["self_patch_identity"]["passed"] is True
    assert set(result["fits"]) == {
        "RES-RECON",
        "KV-RECON",
        "RES-RECON-14",
        "KV-RECON-14",
        "CE-BASELINE",
    }
    assert result["fits"]["RES-RECON"]["uses_lm_head_ce"] is False
    assert result["fits"]["KV-RECON"]["uses_lm_head_ce"] is False
    assert result["fits"]["CE-BASELINE"]["uses_lm_head_ce"] is True
    assert set(result["fidelity"]) == {
        "RES-DIRECT",
        "RES-DIRECT-44",
        "RES-RECON",
        "KV-DIRECT-ROPE",
        "KV-RECON",
        "RES-DIRECT-14",
        "RES-DIRECT-44-14",
        "RES-RECON-14",
        "KV-DIRECT-ROPE-14",
        "KV-RECON-14",
    }

    # Verify finish() + receipt() round-trip.
    result.update(files=files, plan_sha256=files.pop("plan.json"))
    atomic(tmp_path / "result.json", result)
    (tmp_path / "worker-stack.log").touch()
    runner.finish(tmp_path, start, 0)
    report, _ = receipt(tmp_path, sha(tmp_path / "report.json"))
    assert report["interpretation"] == result["interpretation"]

    # Tampering with saved batch receipt must fail reload verification.
    bad_meta = tmp_path / "batch-0.json"
    d = json.loads(bad_meta.read_text())
    d["self_patch"]["all_passed"] = False
    bad_meta.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="batch receipt"):
        ex.collect(tmp_path, p["eval"])
