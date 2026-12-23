"""Two-phase Step 4a execution: pre-patch text/chain seal first, then norm/ridge fit, foldback patching & recount."""

import json
from functools import partial
from time import monotonic

import numpy as np
import torch

from ..bench import Renderer, require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same, sha_tensor
from . import inference as inf
from .inputs import render_literal_h2_prompt
from .metrics import decide, draws, recount_full, screen_text
from .protocol import (
    ALL_TAPS,
    BATCH_SIZE,
    CATEGORIES,
    DESC_TAPS,
    H2_SLOT,
    IN_DEPTH,
    LAMBDA_GRID,
    N_BANKS,
    N_H1,
    PRIMARY_TAP,
    SHORT_SLOT,
)
from .ridge import (
    apply_norm_match,
    apply_ridge,
    compute_norm_stats,
    fit_ridge_cv,
    load_ridge_weights,
    save_ridge_weights,
)


def _combine(parts):
    require(len(parts) > 0 and all(p.keys() == parts[0].keys() for p in parts), "combine drift")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def collect_stage1(out):
    """Reload Stage 1 scored arrays strictly from disk."""
    h1_data, h1_meta = read(out, "text-h1")
    gold_raw, gold_meta = read(out, "gold-h2")
    chain_data, chain_meta = read(out, "text-chain")
    require(
        h1_meta.get("name") == "TEXT-H1"
        and gold_meta.get("name") == "GOLD-H2"
        and chain_meta.get("name") == "TEXT-CHAIN",
        "Stage 1 receipt drift",
    )
    gold_h2 = {k.split("/", 1)[1]: v for k, v in gold_raw.items() if k.startswith("T/")}
    neut_h2 = {k.split("/", 1)[1]: v for k, v in gold_raw.items() if k.startswith("N/")}
    return {
        "TEXT-H1": h1_data,
        "GOLD-H2": gold_h2,
        "N": neut_h2,
        "TEXT-CHAIN": chain_data,
        "meta": {"h1": h1_meta, "gold_h2": gold_meta, "text_chain": chain_meta},
    }


def collect_arms(out, arm_names):
    """Reload executed Hop-2 arm archives strictly from disk."""
    data = {}
    meta = {}
    for name in arm_names:
        d, m = read(out, f"arm-{name}")
        require(m.get("name") == name, f"arm receipt drift {name}")
        data[name] = d
        meta[name] = m
    return data, meta


def _build_text_chain(model, tok, panel, text_h1_scores, gold_h2_scores, *, in_depth):
    """Construct actual decoded two-hop TEXT-CHAIN scores with zero gold substitution or dropped rows."""
    r = Renderer(tok)
    h1_rows = panel["h1_rows"]
    h2_rows = panel["h2_rows"]
    cands = panel["candidates"]

    chain = {k: v.copy() for k, v in gold_h2_scores.items()}
    chain_invalid = np.zeros(len(h2_rows), dtype=bool)
    h1_hits = 0
    h1_misses = []
    boundary_failures = 0

    # Group non-exact H1 predictions by tokenized prompt length so we run zero-padding forward passes.
    pending_by_len = {}
    for h1_id, h1 in enumerate(h1_rows):
        pred_tok = int(text_h1_scores["top"][h1_id])
        decoded = tok.decode([pred_tok])
        if pred_tok == h1["gold"]:
            require(decoded == " " + h1["word"], f"TEXT-H1 decode mismatch for {h1['word']!r}")
            h1_hits += 1
            continue

        w_hat = decoded[1:] if decoded.startswith(" ") else decoded
        affected = [row for row in h2_rows if row["h1_id"] == h1_id]
        require(len(affected) == 8, "expected 8 H2 rows per H1 selection")
        valid_rows = 0
        for row in affected:
            try:
                _, ids = render_literal_h2_prompt(
                    r, row["h2_number"], w_hat, row["options"], row["task"]
                )
            except Exception:
                chain_invalid[row["row_idx"]] = True
                chain["top"][row["row_idx"]] = -1
                chain["forced"][row["row_idx"]] = -1
                boundary_failures += 1
                continue
            pending_by_len.setdefault(len(ids), []).append((row, ids))
            valid_rows += 1
        h1_misses.append(
            {
                "h1_id": h1_id,
                "word": h1["word"],
                "gold_token": h1["gold"],
                "pred_token": pred_tok,
                "decoded_text": decoded,
                "inserted_word": w_hat,
                "h2_rows_re_evaluated": valid_rows,
            }
        )

    # Evaluate any non-exact TEXT-CHAIN H2 prompts grouped by exact token length and task.
    for length, items in sorted(pending_by_len.items()):
        for task in ("copy", "category"):
            task_items = [(row, ids) for row, ids in items if row["task"] == task]
            if not task_items:
                continue
            for start in range(0, len(task_items), BATCH_SIZE):
                chunk = task_items[start : start + BATCH_SIZE]
                rows_c = [x[0] for x in chunk]
                ids_c = [x[1] for x in chunk]
                enc = inf.encode_h2_batch(model, ids_c, depth=in_depth)
                gold_c = [row["gold"] for row in rows_c]
                part = inf.scores(enc["logits"], [cands[task]] * len(rows_c), gold_c)
                cand_logits = part.pop("candidate")
                for local_i, row in enumerate(rows_c):
                    ridx = row["row_idx"]
                    chain[f"{task}_logits"][ridx // 2] = cand_logits[local_i]
                    for k, v in part.items():
                        chain[k][ridx] = v[local_i]

    chain["chain_invalid"] = chain_invalid
    audit = {
        "h1_exact_hits": h1_hits,
        "h1_total": len(h1_rows),
        "h1_misses": h1_misses,
        "boundary_failures": boundary_failures,
    }
    return chain, audit


def run(
    model,
    tok,
    panel,
    recon_path,
    out,
    log,
    deadline,
    files,
    *,
    strict_pin=True,
    n_draws=200000,
    in_depth=IN_DEPTH,
    primary_tap=PRIMARY_TAP,
    desc_taps=DESC_TAPS,
    h2_slot=H2_SLOT,
    short_slot=SHORT_SLOT,
    lambdas=LAMBDA_GRID,
):
    device = model.device
    all_taps = tuple(sorted({*desc_taps, primary_tap}))
    index30 = draws(N_BANKS, n_draws)

    # =========================================================================
    # STAGE 1: Pre-patch text & actual decoded TEXT-CHAIN screen (sealed first!)
    # =========================================================================
    require(monotonic() < deadline, "stage1 deadline")
    h1_true_ids = [r["true"] for r in panel["h1_rows"]]
    h1_out, sec_h1 = log.measure(
        "text_h1",
        partial(
            inf.extract_hop1_taps,
            model,
            h1_true_ids,
            taps=(primary_tap,),
            in_depth=in_depth,
            return_logits=True,
        ),
    )
    text_h1_scores = inf.score_h1_rows(
        panel["h1_rows"], h1_out["logits"], panel["candidates"]["copy"]
    )
    store(out, "text-h1.npz", text_h1_scores)
    files["text-h1.npz"] = sha(out / "text-h1.npz")
    files["text-h1.json"] = atomic(
        out / "text-h1.json",
        {
            "name": "TEXT-H1",
            "count": len(panel["h1_rows"]),
            "logits_sha": sha_tensor(h1_out["logits"]),
            "seconds": sec_h1,
        },
    )

    h2_rows = panel["h2_rows"]
    gold_parts = []
    neut_parts = []
    h2_batch_meta = []
    for start in range(0, len(h2_rows), BATCH_SIZE):
        require(monotonic() < deadline, f"gold_h2 deadline {start}")
        chunk = h2_rows[start : start + BATCH_SIZE]
        t_enc, sec_t = log.measure(
            "gold_h2_T",
            partial(inf.encode_h2_batch, model, [r["true"] for r in chunk], depth=in_depth),
            start=start,
        )
        n_enc, sec_n = log.measure(
            "gold_h2_N",
            partial(inf.encode_h2_batch, model, [r["neutral"] for r in chunk], depth=in_depth),
            start=start,
        )
        gold_parts.append(inf.score_h2_rows(chunk, t_enc["logits"], panel["candidates"]))
        neut_parts.append(inf.score_h2_rows(chunk, n_enc["logits"], panel["candidates"]))
        h2_batch_meta.append(
            {
                "start": start,
                "count": len(chunk),
                "t_ids_sha": t_enc["ids_sha"],
                "n_ids_sha": n_enc["ids_sha"],
                "t_logits_sha": t_enc["logits_sha"],
                "n_logits_sha": n_enc["logits_sha"],
                "seconds": sec_t + sec_n,
            }
        )

    gold_h2_scores = _combine(gold_parts)
    neut_h2_scores = _combine(neut_parts)
    gold_archive = {f"T/{k}": v for k, v in gold_h2_scores.items()}
    gold_archive.update({f"N/{k}": v for k, v in neut_h2_scores.items()})
    store(out, "gold-h2.npz", gold_archive)
    files["gold-h2.npz"] = sha(out / "gold-h2.npz")
    files["gold-h2.json"] = atomic(
        out / "gold-h2.json",
        {"name": "GOLD-H2", "batches": h2_batch_meta},
    )

    text_chain_scores, chain_audit = _build_text_chain(
        model, tok, panel, text_h1_scores, gold_h2_scores, in_depth=in_depth
    )
    store(out, "text-chain.npz", text_chain_scores)
    files["text-chain.npz"] = sha(out / "text-chain.npz")
    files["text-chain.json"] = atomic(
        out / "text-chain.json",
        {"name": "TEXT-CHAIN", "audit": chain_audit},
    )

    verify(out, files)
    stage1_reloaded = collect_stage1(out)
    screen = screen_text(
        panel,
        stage1_reloaded["TEXT-H1"],
        stage1_reloaded["GOLD-H2"],
        stage1_reloaded["N"],
        stage1_reloaded["TEXT-CHAIN"],
        index30,
    )
    files["screen.json"] = atomic(
        out / "screen.json",
        {"files": files.copy(), "screen": screen, "text_chain_audit": chain_audit},
    )
    log.event(
        "stage1",
        "sealed",
        sha256=files["screen.json"],
        passed=screen["passed"],
        missed=screen["missed"],
    )

    if not screen["passed"]:
        verify(out, files)
        return dict(
            **decide(screen, {}, [], {}, ridge_overfit=False),
            executed_primary_arms=[],
            screen=screen,
            preconditions={},
            oracle_u={},
            primary_outcomes={},
            primary_gates={},
            wrong_q={},
            perm_h1={},
            paired_vs_text_chain={},
            paired_vs_oracle_u={},
            arm_contrasts={},
            diagnostics={},
            ridge_seal={},
            logit_lens={},
            recon_meta={},
            self_patch_identity={},
        )

    # =========================================================================
    # STAGE 2 & 2b: Pinned Step 2 adapter, N_train norm/ridge fit & OOF seal
    # =========================================================================
    recon_mod, recon_meta = inf.load_pinned_recon(recon_path, model, strict_pin=strict_pin)
    recon_meta["pin_verified"] = True

    donor_keys = sorted(panel["short_donors"])
    donor_to_idx = {k: i for i, k in enumerate(donor_keys)}
    donor_ids = [panel["short_donors"][k]["ids"] for k in donor_keys]
    raw_donors, sec_d = log.measure(
        "extract_short_donors",
        partial(inf.extract_short_donors, model, donor_ids, depth=in_depth, slot=short_slot),
    )
    with torch.no_grad():
        recon_donors = recon_mod(raw_donors).bfloat16().contiguous()
    log.event("extract_short_donors", "done", count=len(donor_keys), seconds=sec_d)

    # Verify bit-exact Hop-1 4-slot N-into-N self-patch identity.
    h1_slots = panel["audit"]["h1_slot_positions"]
    h1_sp_batches = []
    h1_neutral_ids = [r["neutral"] for r in panel["h1_rows"]]
    for start in range(0, len(h1_neutral_ids), BATCH_SIZE):
        chunk_ids = h1_neutral_ids[start : start + BATCH_SIZE]
        enc = inf.encode_h2_batch(model, chunk_ids, depth=in_depth)
        sp = inf.check_h1_self_patch(model, enc["h"], enc["logits"], h1_slots, depth=in_depth)
        h1_sp_batches.append({"start": start, **sp})
    h1_sp_summary = {
        "all_passed": all(x["passed"] for x in h1_sp_batches),
        "batches_checked": len(h1_sp_batches),
        "batches": h1_sp_batches,
    }
    files["h1-self-patch.json"] = atomic(out / "h1-self-patch.json", h1_sp_summary)

    # Extract N_train LATENT-H1 taps (return_logits=False: zero lm_head!) and Hop-2 T targets.
    require(monotonic() < deadline, "train_extract deadline")
    train_ex = panel["train_examples"]
    train_slot_idx = torch.as_tensor(
        [[donor_to_idx[dk] for dk in ex["donor_keys"]] for ex in train_ex],
        dtype=torch.long,
        device=device,
    )
    train_donor_slots = recon_donors[train_slot_idx]
    train_h1_out, sec_tr_h1 = log.measure(
        "train_latent_h1",
        partial(
            inf.extract_hop1_taps,
            model,
            [ex["h1_neutral"] for ex in train_ex],
            taps=all_taps,
            in_depth=in_depth,
            donor_slots=train_donor_slots,
            slot_positions=h1_slots,
            return_logits=False,
        ),
    )
    train_targets, sec_tr_tg = log.measure(
        "train_targets",
        partial(
            inf.extract_target_prefixes,
            model,
            [ex["target_prefix"] for ex in train_ex],
            depth=in_depth,
            slot=h2_slot,
        ),
    )
    log.event(
        "train_extract",
        "done",
        count=len(train_ex),
        seconds_h1=sec_tr_h1,
        seconds_target=sec_tr_tg,
    )

    # Locked train-only target norm scalar + outlier dims at primary_tap vs block 10.
    norm_stats = compute_norm_stats(train_h1_out["taps"][primary_tap], train_targets)
    target_norm_mean = norm_stats["target_norm_mean"]

    # Closed-form CPU FP64 4-fold OOF ridge CV for primary_tap and descriptive taps.
    fold_ids = [ex["fold"] for ex in train_ex]
    ridge_weights = {}
    ridge_summaries = {}
    ridge_weight_shas = {}
    for tap in all_taps:
        require(monotonic() < deadline, f"ridge_cv deadline tap={tap}")
        (w_dict, r_sum), sec_r = log.measure(
            f"ridge_cv_tap{tap}",
            partial(
                fit_ridge_cv,
                train_h1_out["taps"][tap],
                train_targets,
                fold_ids,
                lambdas=lambdas,
            ),
        )
        fname = f"fold-ridge-{tap}.safetensors"
        w_sha = save_ridge_weights(out / fname, w_dict)
        files[fname] = w_sha
        reloaded_w, _ = load_ridge_weights(out / fname, expected_sha=w_sha)
        ridge_weights[tap] = reloaded_w
        ridge_weight_shas[str(tap)] = w_sha
        r_sum["tap"] = int(tap)
        r_sum["weights_file"] = fname
        r_sum["weights_sha256"] = w_sha
        r_sum["fit_seconds"] = sec_r
        ridge_summaries[tap] = r_sum

    primary_ridge_summary = ridge_summaries[primary_tap]
    primary_overfit = bool(primary_ridge_summary["ridge_overfit"])
    eligible_arms = ["FOLD-DIRECT-28"] if primary_overfit else ["FOLD-DIRECT-28", "FOLD-RIDGE-28"]

    # =========================================================================
    # Extract eval Hop-1 states (120 selections, return_logits=False: zero lm_head!)
    # =========================================================================
    require(monotonic() < deadline, "eval_h1 deadline")
    eval_slot_idx = torch.as_tensor(
        [[donor_to_idx[dk] for dk in r["donor_keys"]] for r in panel["h1_rows"]],
        dtype=torch.long,
        device=device,
    )
    eval_perm_slot_idx = torch.as_tensor(
        [[donor_to_idx[dk] for dk in r["perm_donor_keys"]] for r in panel["h1_rows"]],
        dtype=torch.long,
        device=device,
    )
    lat_h1_orig = inf.extract_hop1_taps(
        model,
        h1_neutral_ids,
        taps=all_taps,
        in_depth=in_depth,
        donor_slots=recon_donors[eval_slot_idx],
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"]
    lat_h1_perm = inf.extract_hop1_taps(
        model,
        h1_neutral_ids,
        taps=(primary_tap,),
        in_depth=in_depth,
        donor_slots=recon_donors[eval_perm_slot_idx],
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"]
    text_h1_orig_tap = inf.extract_hop1_taps(
        model,
        h1_true_ids,
        taps=(primary_tap,),
        in_depth=in_depth,
        return_logits=False,
    )["taps"][primary_tap]
    text_h1_perm_tap = inf.extract_hop1_taps(
        model,
        [r["perm_true"] for r in panel["h1_rows"]],
        taps=(primary_tap,),
        in_depth=in_depth,
        return_logits=False,
    )["taps"][primary_tap]
    single_tap = inf.extract_hop1_taps(
        model,
        [r["true"] for r in panel["single_rows"]],
        taps=(primary_tap,),
        in_depth=in_depth,
        return_logits=False,
    )["taps"][primary_tap]

    # Build folded (120, d) BF16 vector tables using locked target_norm_mean / frozen ridge maps.
    norm_checks = {}

    def _norm_arm(name, raw_vecs):
        matched, nmeta = apply_norm_match(raw_vecs, target_norm_mean)
        norm_checks[name] = nmeta
        return matched

    direct_28 = _norm_arm("FOLD-DIRECT-28", lat_h1_orig[primary_tap])
    perm_direct_28 = _norm_arm("PERM-FOLD-DIRECT-28", lat_h1_perm[primary_tap])
    texth1_direct_28 = _norm_arm("TEXTH1-FOLD-DIRECT-28", text_h1_orig_tap)
    perm_texth1_direct_28 = _norm_arm("PERM-TEXTH1-FOLD-DIRECT-28", text_h1_perm_tap)
    single_direct_28 = _norm_arm("SINGLE-FOLD-DIRECT-28", single_tap)

    arm_specs = {
        "FOLD-DIRECT-28": {
            "vecs": direct_28,
            "idx_key": "h1_id",
            "gold_key": "gold",
            "wrong_q_of": None,
        },
        "WRONGQ-FOLD-DIRECT-28": {
            "vecs": direct_28,
            "idx_key": "opp_h1_id",
            "gold_key": "gold",
            "wrong_q_of": "FOLD-DIRECT-28",
        },
        "PERM-FOLD-DIRECT-28": {
            "vecs": perm_direct_28,
            "idx_key": "h1_id",
            "gold_key": "perm_gold",
            "wrong_q_of": None,
        },
    }

    ridge_28_vecs = None
    if not primary_overfit:
        w28 = ridge_weights[primary_tap]
        ridge_28_vecs = apply_ridge(lat_h1_orig[primary_tap], w28)
        perm_ridge_28 = apply_ridge(lat_h1_perm[primary_tap], w28)
        arm_specs["FOLD-RIDGE-28"] = {
            "vecs": ridge_28_vecs,
            "idx_key": "h1_id",
            "gold_key": "gold",
            "wrong_q_of": None,
        }
        arm_specs["WRONGQ-FOLD-RIDGE-28"] = {
            "vecs": ridge_28_vecs,
            "idx_key": "opp_h1_id",
            "gold_key": "gold",
            "wrong_q_of": "FOLD-RIDGE-28",
        }
        arm_specs["PERM-FOLD-RIDGE-28"] = {
            "vecs": perm_ridge_28,
            "idx_key": "h1_id",
            "gold_key": "perm_gold",
            "wrong_q_of": None,
        }

    # Strictly descriptive diagnostics (exact same frozen scalar / weights, zero refitting).
    arm_specs["FOLD-DIRECT-28-RAW"] = {
        "vecs": lat_h1_orig[primary_tap].contiguous(),
        "idx_key": "h1_id",
        "gold_key": "gold",
        "wrong_q_of": None,
    }
    arm_specs["TEXTH1-FOLD-DIRECT-28"] = {
        "vecs": texth1_direct_28,
        "idx_key": "h1_id",
        "gold_key": "gold",
        "wrong_q_of": None,
    }
    arm_specs["PERM-TEXTH1-FOLD-DIRECT-28"] = {
        "vecs": perm_texth1_direct_28,
        "idx_key": "h1_id",
        "gold_key": "perm_gold",
        "wrong_q_of": None,
    }
    arm_specs["SINGLE-FOLD-DIRECT-28"] = {
        "vecs": single_direct_28,
        "idx_key": "h1_id",
        "gold_key": "gold",
        "wrong_q_of": None,
    }
    if not primary_overfit:
        w28 = ridge_weights[primary_tap]
        arm_specs["TEXTH1-FOLD-RIDGE-28"] = {
            "vecs": apply_ridge(text_h1_orig_tap, w28),
            "idx_key": "h1_id",
            "gold_key": "gold",
            "wrong_q_of": None,
        }
        arm_specs["PERM-TEXTH1-FOLD-RIDGE-28"] = {
            "vecs": apply_ridge(text_h1_perm_tap, w28),
            "idx_key": "h1_id",
            "gold_key": "perm_gold",
            "wrong_q_of": None,
        }
        arm_specs["SINGLE-FOLD-RIDGE-28"] = {
            "vecs": apply_ridge(single_tap, w28),
            "idx_key": "h1_id",
            "gold_key": "gold",
            "wrong_q_of": None,
        }

    for tap in desc_taps:
        arm_specs[f"FOLD-DIRECT-{tap}"] = {
            "vecs": _norm_arm(f"FOLD-DIRECT-{tap}", lat_h1_orig[tap]),
            "idx_key": "h1_id",
            "gold_key": "gold",
            "wrong_q_of": None,
        }
        if not ridge_summaries[tap]["ridge_overfit"]:
            arm_specs[f"FOLD-RIDGE-{tap}"] = {
                "vecs": apply_ridge(lat_h1_orig[tap], ridge_weights[tap]),
                "idx_key": "h1_id",
                "gold_key": "gold",
                "wrong_q_of": None,
            }

    ridge_seal = {
        "primary_tap": int(primary_tap),
        "desc_taps": [int(t) for t in desc_taps],
        "norm_stats": norm_stats,
        "norm_match_valid": all(v["valid"] for v in norm_checks.values()),
        "norm_checks": norm_checks,
        "primary": primary_ridge_summary,
        "eligible_arms": eligible_arms,
        "ridge_overfit_unrun": primary_overfit,
        "descriptive": {str(t): ridge_summaries[t] for t in desc_taps},
        "weights_sha256": ridge_weight_shas,
    }
    files["ridge-seal.json"] = atomic(out / "ridge-seal.json", ridge_seal)
    log.event(
        "ridge",
        "sealed",
        sha256=files["ridge-seal.json"],
        target_norm_mean=target_norm_mean,
        norm_ratio=norm_stats["norm_ratio"],
        selected_lambda=primary_ridge_summary["selected_lambda"],
        effective_rank=primary_ridge_summary["effective_rank_at_lambda_star"],
        oof_centered_cos=primary_ridge_summary["oof_centered_cos"],
        ridge_overfit=primary_overfit,
    )

    # Pre-hash all 120 folded vectors per arm for byte-exact reuse verification.
    vec_hashes = {name: inf.hash_vectors(spec["vecs"]) for name, spec in arm_specs.items()}

    # =========================================================================
    # STAGE 3: Single-pass Hop-2 batch patching across ORACLE-U and all arms
    # =========================================================================
    arm_names_ordered = ["ORACLE-U", *arm_specs.keys()]
    arm_parts = {name: [] for name in arm_names_ordered}
    arm_reuse_ok = {name: True for name in arm_specs}
    arm_wq_tensor_exact = {
        name: True for name, spec in arm_specs.items() if spec["wrong_q_of"] is not None
    }
    h2_sp_batches = []
    eval_h2_t_targets = [None] * N_H1

    for b_idx, start in enumerate(range(0, len(h2_rows), BATCH_SIZE)):
        require(monotonic() < deadline, f"h2_patch deadline {start}")
        chunk = h2_rows[start : start + BATCH_SIZE]
        prior = h2_batch_meta[b_idx]
        t_enc = inf.encode_h2_batch(model, [r["true"] for r in chunk], depth=in_depth)
        n_enc = inf.encode_h2_batch(model, [r["neutral"] for r in chunk], depth=in_depth)
        require(
            t_enc["logits_sha"] == prior["t_logits_sha"]
            and n_enc["logits_sha"] == prior["n_logits_sha"],
            f"H2 text replay drift start={start}",
        )
        sp2 = inf.check_h2_self_patch(
            model, n_enc["h"], n_enc["logits"], slot=h2_slot, depth=in_depth
        )
        h2_sp_batches.append({"start": start, **sp2})

        # Capture the 120 unique Hop-2 T block-10 slot-44 target vectors (verify consistency).
        t_slot = t_enc["h"][:, h2_slot].detach().clone()
        for local_i, row in enumerate(chunk):
            hid = row["h1_id"]
            if eval_h2_t_targets[hid] is None:
                eval_h2_t_targets[hid] = t_slot[local_i].detach().cpu()

        # ORACLE-U
        oracle_logits, _ = inf.run_h2_patch(
            model, n_enc["h"], t_slot, slot=h2_slot, depth=in_depth
        )
        arm_parts["ORACLE-U"].append(
            inf.score_h2_rows(chunk, oracle_logits, panel["candidates"], gold_key="gold")
        )

        # All folded arms (run base arms first so WRONG-Q can assert tensor-exact equality!).
        batch_logits_cache = {}
        opp_local = torch.arange(len(chunk), dtype=torch.long, device=device) ^ 2
        for name, spec in arm_specs.items():
            idxs = [r[spec["idx_key"]] for r in chunk]
            vecs = spec["vecs"][idxs].to(device=device)
            expected_hashes = vec_hashes[name]["per_vector_sha256"]
            for local_i, hid in enumerate(idxs):
                if sha_tensor(vecs[local_i]) != expected_hashes[hid]:
                    arm_reuse_ok[name] = False
            logits, _ = inf.run_h2_patch(model, n_enc["h"], vecs, slot=h2_slot, depth=in_depth)
            batch_logits_cache[name] = logits
            if spec["wrong_q_of"] is not None:
                base_logits = batch_logits_cache[spec["wrong_q_of"]]
                if not same(logits, base_logits[opp_local]):
                    arm_wq_tensor_exact[name] = False
            arm_parts[name].append(
                inf.score_h2_rows(
                    chunk, logits, panel["candidates"], gold_key=spec["gold_key"]
                )
            )

    h2_sp_summary = {
        "all_passed": all(x["passed"] for x in h2_sp_batches),
        "batches_checked": len(h2_sp_batches),
        "batches": h2_sp_batches,
    }
    self_patch = {"h1": h1_sp_summary, "h2": h2_sp_summary}

    # Save every arm's combined 960-row archive and metadata receipt.
    for name in arm_names_ordered:
        combined = _combine(arm_parts[name])
        stem = f"arm-{name}"
        store(out, stem + ".npz", combined)
        files[stem + ".npz"] = sha(out / (stem + ".npz"))
        meta = {"name": name, "rows": len(h2_rows)}
        if name in arm_specs:
            meta["vector_reuse"] = {
                "verified": bool(arm_reuse_ok[name]),
                "unique_vectors": vec_hashes[name]["count"],
                "tensor_sha256": vec_hashes[name]["tensor_sha256"],
            }
            if name in arm_wq_tensor_exact:
                meta["wrong_q_tensor_exact"] = bool(arm_wq_tensor_exact[name])
        files[stem + ".json"] = atomic(out / (stem + ".json"), meta)
    log.event("h2_patch", "saved", arms=len(arm_names_ordered))

    # =========================================================================
    # Strictly offline descriptive logit-lens readout & N_eval geometry
    # =========================================================================
    require(all(t is not None for t in eval_h2_t_targets), "missing eval H2 T targets")
    eval_targets_bf16 = torch.stack(eval_h2_t_targets, dim=0)
    cat_tokens = [panel["eval_tokens"][c] for c in CATEGORIES]
    mu_target_28 = ridge_weights[primary_tap]["mu_target"]

    logit_lens = {
        f"raw_lat_h1_{primary_tap}": inf.logit_lens_readout(
            model,
            lat_h1_orig[primary_tap],
            panel["h1_rows"],
            cat_tokens,
            eval_targets_bf16,
            mu_target_28,
        ),
        "FOLD-DIRECT-28": inf.logit_lens_readout(
            model,
            direct_28,
            panel["h1_rows"],
            cat_tokens,
            eval_targets_bf16,
            mu_target_28,
        ),
    }
    if not primary_overfit and ridge_28_vecs is not None:
        logit_lens["FOLD-RIDGE-28"] = inf.logit_lens_readout(
            model,
            ridge_28_vecs,
            panel["h1_rows"],
            cat_tokens,
            eval_targets_bf16,
            mu_target_28,
        )
    for tap in desc_taps:
        logit_lens[f"raw_lat_h1_{tap}"] = inf.logit_lens_readout(
            model,
            lat_h1_orig[tap],
            panel["h1_rows"],
            cat_tokens,
            eval_targets_bf16,
            mu_target_28,
        )
        logit_lens[f"FOLD-DIRECT-{tap}"] = inf.logit_lens_readout(
            model,
            arm_specs[f"FOLD-DIRECT-{tap}"]["vecs"],
            panel["h1_rows"],
            cat_tokens,
            eval_targets_bf16,
            mu_target_28,
        )
    files["logit-lens.json"] = atomic(out / "logit-lens.json", logit_lens)

    # =========================================================================
    # Full seal verification & reload-from-disk recount repeatability
    # =========================================================================
    verify(out, files)
    saved_screen = json.loads((out / "screen.json").read_text())
    verify(out, saved_screen["files"])
    require(saved_screen["screen"] == screen, "screen replay drift")

    s1_reload = collect_stage1(out)
    arms_reload, meta_reload = collect_arms(out, arm_names_ordered)
    result = recount_full(
        panel,
        s1_reload,
        arms_reload,
        meta_reload,
        index30,
        screen=screen,
        recon_meta=recon_meta,
        ridge_seal=ridge_seal,
        self_patch=self_patch,
        logit_lens=logit_lens,
        strict_pin=strict_pin,
    )
    s1_reload2 = collect_stage1(out)
    arms_reload2, meta_reload2 = collect_arms(out, arm_names_ordered)
    require(
        result
        == recount_full(
            panel,
            s1_reload2,
            arms_reload2,
            meta_reload2,
            index30,
            screen=screen,
            recon_meta=recon_meta,
            ridge_seal=ridge_seal,
            self_patch=self_patch,
            logit_lens=logit_lens,
            strict_pin=strict_pin,
        ),
        "recount repeatability drift",
    )
    return result
