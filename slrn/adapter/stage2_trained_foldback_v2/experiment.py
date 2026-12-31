"""Exit 2b execution: dual-tap centered ridge init, semantic self-distillation, verified reload, disk gate, and eval."""

import json
import math
from functools import partial
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from ..bench import Renderer, require
from ..stage0 import sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_latent_foldback.inputs import render_literal_h2_prompt
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same, sha_tensor
from ..stage2_trained_foldback.experiment import (
    _assemble_slots,
    _combine,
    _eval_h2_folded_arm,
    _lr_multiplier,
    _save_arm,
    _snapshot_module_state,
    _verify_recon_unchanged,
)
from . import inference as inf
from .bridge import (
    DualTapFoldbackBridge,
    encode_dual_init_fp64,
    fit_centered_ridge_fp64,
    load_bridge_verified,
    save_bridge_atomic,
)
from .metrics import (
    category_supervision_mode,
    check_ridge_init,
    check_val_recount,
    draws,
    recount_full,
    recount_pre_train_inconclusive,
    recount_val_only,
)
from .protocol import (
    BATCH_SIZE,
    BETAS,
    BRIDGE_DROPOUT,
    BRIDGE_RANK,
    DISTILL_TEMP,
    EPOCH_SHUF_SEED_BASE,
    EPOCHS,
    EVAL_ARMS,
    GRAD_CLIP,
    IN_DEPTH,
    LAMBDA_CE,
    LAMBDA_MSE,
    LAMBDA_SEM,
    LR,
    N_BANKS,
    RIDGE_LAMBDAS,
    TAP_EARLY,
    TAP_LATE,
    TRAIN_OPT_SEED,
    WARMUP_FRAC,
    WEIGHT_DECAY,
)


def collect_eval(out):
    h1_data, h1_meta = read(out, "text-h1")
    data = {"TEXT-H1": h1_data}
    meta = {"TEXT-H1": h1_meta}
    for name in EVAL_ARMS:
        d, m = read(out, f"arm-{name}")
        require(m.get("name") == name, f"eval arm receipt drift {name}")
        data[name] = d
        meta[name] = m
    return data, meta


@torch.no_grad()
def _eval_val_contexts(
    model,
    bridge,
    val_ctx,
    h26_val,
    h28_val,
    h2_neut_map,
    *,
    slot,
    depth,
    cands,
    derange=False,
    orig_logits=None,
):
    """Evaluate dual-tap bridge in eval() mode on all validation contexts (or within-bank derangement)."""
    require(not bridge.training, "bridge must be in eval() mode during validation")
    device = model.device
    preds_bf16 = bridge(
        h26_val.to(device=device), h28_val.to(device=device)
    ).to(dtype=torch.bfloat16).contiguous()
    require(bool(torch.isfinite(preds_bf16).all()), "nonfinite val bridge output")
    parts = []
    all_logits = []
    for start in range(0, len(val_ctx), BATCH_SIZE):
        chunk = val_ctx[start : start + BATCH_SIZE]
        if derange:
            for r in chunk:
                require(
                    r["h2_rec_key"] == val_ctx[r["deranged_ctx_idx"]]["h2_rec_key"],
                    f"val derangement receiver mismatch ctx={r['ctx_idx']}",
                )
        rec_h = torch.stack([h2_neut_map[r["h2_rec_key"]] for r in chunk], dim=0).to(device=device)
        idx = torch.as_tensor(
            [r["deranged_ctx_idx"] if derange else r["ctx_idx"] for r in chunk],
            dtype=torch.long,
            device=device,
        )
        vecs = preds_bf16.index_select(0, idx)
        logits, _ = inf.run_h2_patch(model, rec_h, vecs, slot=slot, depth=depth)
        parts.append(inf.score_val_copy_rows(chunk, logits, cands))
        all_logits.append(logits.detach().cpu())

    combined = _combine(parts)
    full_logits = torch.cat(all_logits, dim=0)
    meta = {"rows": len(val_ctx), "deranged": bool(derange), "logits_sha": sha_tensor(full_logits)}
    if derange and orig_logits is not None:
        der_idx = [r["deranged_ctx_idx"] for r in val_ctx]
        meta["reordered_logits_equal"] = all(
            same(full_logits[i], orig_logits[d]) for i, d in enumerate(der_idx)
        )
    return combined, meta, full_logits, preds_bf16


@torch.no_grad()
def _eval_val_sem_kl(model, preds_bf16, val_ctx, sem_neut_map, val_sem_teacher_t, *, slot, depth):
    """Diagnostic-only validation semantic KL + cosine (never used for selection or gating)."""
    device = model.device
    kls = []
    coss = []
    for start in range(0, len(val_ctx), BATCH_SIZE):
        chunk = val_ctx[start : start + BATCH_SIZE]
        rec_h = torch.stack([sem_neut_map[r["sem_rec_key"]] for r in chunk], dim=0).to(device=device)
        pred_chunk = preds_bf16[start : start + BATCH_SIZE].to(device=device, dtype=torch.float32)
        h_s, logits_s = inf.run_h2_patch_differentiable_postnorm(
            model, rec_h, pred_chunk, slot=slot, depth=depth
        )
        h_t = val_sem_teacher_t[start : start + BATCH_SIZE]
        _, l_cos, l_kl = inf.compute_sem_distill_loss(
            model, h_s, logits_s, h_t, temperature=DISTILL_TEMP
        )
        kls.append(float(l_kl.item()) * len(chunk))
        coss.append(float(l_cos.item()) * len(chunk))
    n = max(1, len(val_ctx))
    return {"val_sem_kl": float(sum(kls) / n), "val_sem_cos": float(sum(coss) / n)}


def _encode_neutral_map(model, key_to_ids, *, depth, slot, source_name):
    """Encode a dict of neutral receivers at depth, run self-patch check, and return (h_map, receipt)."""
    keys = sorted(key_to_ids)
    h_map = {}
    batches = []
    for start in range(0, len(keys), BATCH_SIZE):
        k_chunk = keys[start : start + BATCH_SIZE]
        enc = inf.encode_h2_batch(model, [key_to_ids[k] for k in k_chunk], depth=depth)
        sp_info = inf.check_h2_self_patch_receipt(model, enc["h"], enc["logits"], slot=slot, depth=depth)
        batches.append({"start": start, "count": len(k_chunk), **sp_info})
        for i, k in enumerate(k_chunk):
            h_map[k] = enc["h"][i].detach().clone()
    receipt = {
        "passed": all(b["passed"] for b in batches),
        "source": source_name,
        "receivers": len(keys),
        "batches": batches,
    }
    return h_map, receipt


def run(
    model,
    tok,
    panel,
    recon,
    out,
    log,
    deadline,
    files,
    *,
    diag_decision,
    initial_fp=None,
    recon_path=None,
    expected_recon_sha=None,
    epochs=EPOCHS,
    rank=BRIDGE_RANK,
    dropout=BRIDGE_DROPOUT,
    n_draws=200000,
    eval_text_chain_fn=None,
    reselection=None,
):
    require(
        panel["p_branch"] == diag_decision["p_branch"],
        f"panel vs diag p_branch drift: {panel['p_branch']} != {diag_decision['p_branch']}",
    )
    sp = panel["spans"]
    h1_slots = sp["h1_slots"]
    h2_slot = sp["h2_slot"]
    short_slot = sp["short_slot"]
    n_layers = len(model.model.layers)
    in_depth = IN_DEPTH if n_layers > IN_DEPTH else max(1, n_layers // 2)
    tap_late = TAP_LATE if n_layers >= TAP_LATE else n_layers
    tap_early = TAP_EARLY if n_layers >= TAP_LATE else max(1, tap_late - 1)
    dim = int(model.config.hidden_size)
    device = model.device

    if initial_fp is None:
        initial_fp = fingerprint(model, {}, {})
    recon_snap = _snapshot_module_state(recon)
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="initial"
    )

    # 1. Non-eval self-patch receipts BEFORE val_miss gate (#4929): H1, H2 copy, and H2 semantic!
    require(monotonic() < deadline, "self_patch deadline")
    val_h1_neutral = [r["neutral_h1"] for r in panel["val_contexts"]]
    h1_sp_batches = []
    for start in range(0, len(val_h1_neutral), BATCH_SIZE):
        chunk = val_h1_neutral[start : start + BATCH_SIZE]
        enc = inf.encode_h2_batch(model, chunk, depth=in_depth)
        h1_sp_batches.append(
            {"start": start, **inf.check_h1_self_patch_receipt(model, enc["h"], enc["logits"], h1_slots, depth=in_depth)}
        )
    h1_self_patch = {"passed": all(x["passed"] for x in h1_sp_batches), "source": "val_contexts", "batches": h1_sp_batches}
    files["h1-self-patch.json"] = atomic(out / "h1-self-patch.json", h1_self_patch)

    val_h2_neut_map, h2_self_patch = _encode_neutral_map(
        model, panel["val_h2_neutral"], depth=in_depth, slot=h2_slot, source_name="val_h2_neutral"
    )
    require(h2_self_patch["receivers"] == len(panel["val_h2_neutral"]), "h2_self_patch receiver count drift")
    files["h2-self-patch.json"] = atomic(out / "h2-self-patch.json", h2_self_patch)

    val_sem_neut_map, h2_sem_self_patch = _encode_neutral_map(
        model, panel["val_sem_neutral"], depth=in_depth, slot=h2_slot, source_name="val_sem_neutral"
    )
    require(h2_sem_self_patch["receivers"] == len(panel["val_sem_neutral"]), "h2_sem_self_patch receiver count drift")
    files["h2-sem-self-patch.json"] = atomic(out / "h2-sem-self-patch.json", h2_sem_self_patch)
    log.event(
        "self_patch",
        "done",
        p_branch=panel["p_branch"],
        h2_val_receivers=h2_self_patch["receivers"],
        h2_sem_val_receivers=h2_sem_self_patch["receivers"],
    )

    if not (h1_self_patch["passed"] and h2_self_patch["passed"] and h2_sem_self_patch["passed"]):
        _verify_recon_unchanged(
            recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="pre_train_inconclusive"
        )
        require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone drift on self-patch failure")
        verify(out, files)
        res_inc = recount_pre_train_inconclusive(panel, h1_self_patch, h2_self_patch, h2_sem_self_patch, diag_decision)
        log.event("self_patch", "failed", failed_integrity=res_inc["failed_integrity"])
        return res_inc

    # 2. Extract short donors (via frozen RES-RECON), dual-tap LATENT-H1 [h_26, h_28] (ZERO lm_head!),
    # target prefixes h_10*, neutral train H2/semantic prefixes, and frozen semantic teacher states.
    require(monotonic() < deadline, "extraction deadline")
    split_donor_keys = sorted(
        {k for r in panel["train_contexts"] + panel["val_contexts"] for k in r["donor_keys"]}
    )
    raw_split_donors, sec_sd = log.measure(
        "split_short_donors",
        partial(
            inf.extract_short_donors,
            model,
            [panel["short_donors"][k]["ids"] for k in split_donor_keys],
            depth=in_depth,
            slot=short_slot,
        ),
    )
    with torch.no_grad():
        recon_split_donors = recon(raw_split_donors).bfloat16().contiguous()
    split_donor_map = {k: recon_split_donors[i] for i, k in enumerate(split_donor_keys)}
    log.event("split_short_donors", "done", count=len(split_donor_keys), seconds=sec_sd)

    train_donors = _assemble_slots(panel["train_contexts"], split_donor_map, "donor_keys")
    tr_taps, sec_tr_h1 = log.measure(
        "train_latent_h1",
        partial(
            inf.extract_hop1_taps,
            model,
            [r["neutral_h1"] for r in panel["train_contexts"]],
            taps=(tap_early, tap_late),
            in_depth=in_depth,
            donor_slots=train_donors,
            slot_positions=h1_slots,
            return_logits=False,
        ),
    )
    h26_train_t = tr_taps["taps"][tap_early].detach().cpu().contiguous()
    h28_train_t = tr_taps["taps"][tap_late].detach().cpu().contiguous()
    log.event("train_latent_h1", "done", shape=list(h28_train_t.shape), seconds=sec_tr_h1)

    val_donors = _assemble_slots(panel["val_contexts"], split_donor_map, "donor_keys")
    va_taps = inf.extract_hop1_taps(
        model,
        [r["neutral_h1"] for r in panel["val_contexts"]],
        taps=(tap_early, tap_late),
        in_depth=in_depth,
        donor_slots=val_donors,
        slot_positions=h1_slots,
        return_logits=False,
    )
    h26_val_t = va_taps["taps"][tap_early].detach().cpu().contiguous()
    h28_val_t = va_taps["taps"][tap_late].detach().cpu().contiguous()

    # Non-gating offline logit-lens top-1 diagnostic on pre-extracted block-28 states.
    offline_ll = {
        "train": inf.offline_logit_lens_top1(model, h28_train_t, [r["gold"] for r in panel["train_contexts"]]),
        "val": inf.offline_logit_lens_top1(model, h28_val_t, [r["gold"] for r in panel["val_contexts"]]),
    }

    tp_keys = sorted(panel["target_prefixes"])
    tp_vecs = inf.extract_target_prefixes(
        model, [panel["target_prefixes"][k] for k in tp_keys], depth=in_depth, slot=h2_slot
    ).detach().cpu()
    tp_map = {k: tp_vecs[i] for i, k in enumerate(tp_keys)}
    h10_train_t = torch.stack([tp_map[r["target_prefix_key"]] for r in panel["train_contexts"]], dim=0).contiguous()
    h10_val_t = torch.stack([tp_map[r["target_prefix_key"]] for r in panel["val_contexts"]], dim=0).contiguous()

    train_h2_rec_keys = sorted(panel["train_h2_neutral"])
    train_h2_neut_t = inf.encode_h2_prefix_h10(
        model, [panel["train_h2_neutral"][k] for k in train_h2_rec_keys], depth=in_depth
    ).detach().cpu()
    train_rec_to_idx = {k: i for i, k in enumerate(train_h2_rec_keys)}
    train_h2_idx = torch.as_tensor(
        [train_rec_to_idx[r["h2_rec_key"]] for r in panel["train_contexts"]], dtype=torch.long
    )

    train_sem_rec_keys = sorted(panel["train_sem_neutral"])
    train_sem_neut_t = inf.encode_h2_prefix_h10(
        model, [panel["train_sem_neutral"][k] for k in train_sem_rec_keys], depth=in_depth
    ).detach().cpu()
    train_sem_rec_to_idx = {k: i for i, k in enumerate(train_sem_rec_keys)}
    train_sem_rec_idx = torch.as_tensor(
        [train_sem_rec_to_idx[r["sem_rec_key"]] for r in panel["train_contexts"]], dtype=torch.long
    )

    # Extract frozen teacher post-norm final 'Answer:' states for unique (h2_number, word) keys.
    tr_sem_keys = sorted(panel["train_sem_prompts"])
    tr_sem_vecs, sec_sem_t = log.measure(
        "train_sem_teacher",
        partial(inf.extract_sem_teacher_states, model, [panel["train_sem_prompts"][k] for k in tr_sem_keys]),
    )
    tr_sem_key_to_idx = {k: i for i, k in enumerate(tr_sem_keys)}
    train_sem_teacher_idx = torch.as_tensor(
        [tr_sem_key_to_idx[r["sem_key"]] for r in panel["train_contexts"]], dtype=torch.long
    )
    log.event("train_sem_teacher", "done", unique_keys=len(tr_sem_keys), seconds=sec_sem_t)

    va_sem_keys = sorted(panel["val_sem_prompts"])
    va_sem_vecs = inf.extract_sem_teacher_states(model, [panel["val_sem_prompts"][k] for k in va_sem_keys])
    va_sem_map = {k: va_sem_vecs[i] for i, k in enumerate(va_sem_keys)}
    val_sem_teacher_t = torch.stack([va_sem_map[r["sem_key"]] for r in panel["val_contexts"]], dim=0).contiguous()

    train_gold_t = torch.as_tensor([r["gold"] for r in panel["train_contexts"]], dtype=torch.long)
    mu_np = h10_train_t.to(torch.float64).mean(dim=0).numpy()

    h26_train_dev = h26_train_t.to(device=device)
    h28_train_dev = h28_train_t.to(device=device)
    h10_train_dev = h10_train_t.to(device=device)
    train_h2_neut_dev = train_h2_neut_t.to(device=device)
    train_h2_idx_dev = train_h2_idx.to(device=device)
    train_sem_neut_dev = train_sem_neut_t.to(device=device)
    train_sem_rec_idx_dev = train_sem_rec_idx.to(device=device)
    tr_sem_vecs_dev = tr_sem_vecs.to(device=device)
    train_sem_teacher_idx_dev = train_sem_teacher_idx.to(device=device)
    train_gold_dev = train_gold_t.to(device=device)

    # 3. Epoch-0 centered train-only FP64 ridge warm start (unpenalized intercept, eval() mode, all 6 lambdas).
    require(monotonic() < deadline, "ridge init deadline")
    torch.manual_seed(TRAIN_OPT_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TRAIN_OPT_SEED)
    bridge = DualTapFoldbackBridge(dim, rank=rank, dropout=dropout).to(device=device)
    bridge.eval()
    u0_train = encode_dual_init_fp64(h26_train_t, h28_train_t, eps=bridge.ln_early.eps)

    ridge_candidates = []
    best_lam = None
    best_ridge_ce = float("inf")
    best_ridge_weights = None
    best_ridge_eval = None

    for lam in RIDGE_LAMBDAS:
        require(monotonic() < deadline, f"deadline during ridge lam={lam}")
        w_lin, b_out = fit_centered_ridge_fp64(u0_train, h10_train_t, lam)
        bridge.set_ridge_weights(w_lin, b_out)
        bridge.eval()
        val_sc, _, _, val_preds = _eval_val_contexts(
            model,
            bridge,
            panel["val_contexts"],
            h26_val_t,
            h28_val_t,
            val_h2_neut_map,
            slot=h2_slot,
            depth=in_depth,
            cands=panel["candidates"]["val_copy"],
            derange=False,
        )
        val_ce = float(np.mean(val_sc["nll"].astype(np.float64)))
        require(math.isfinite(val_ce), f"nonfinite ridge val_copy_ce lam={lam}")
        val_hits = int((val_sc["top"] == val_sc["gold"]).sum())
        val_sem_diag = _eval_val_sem_kl(
            model, val_preds, panel["val_contexts"], val_sem_neut_map, val_sem_teacher_t, slot=h2_slot, depth=in_depth
        )
        with torch.no_grad():
            tr_preds_bf16 = bridge(h26_train_dev, h28_train_dev).to(dtype=torch.bfloat16).detach().cpu()
        tr_geom = inf.fit_geometry(tr_preds_bf16.to(torch.float64).numpy(), h10_train_t.to(torch.float64).numpy(), mu_np)
        va_geom = inf.fit_geometry(val_preds.detach().cpu().to(torch.float64).numpy(), h10_val_t.to(torch.float64).numpy(), mu_np)
        entry = {
            "lambda": float(lam),
            "val_copy_ce": val_ce,
            "val_copy_hits": val_hits,
            "val_copy_total": len(panel["val_contexts"]),
            "val_copy_acc": float(val_hits / len(panel["val_contexts"])),
            "val_sem_kl": val_sem_diag["val_sem_kl"],
            "val_sem_cos": val_sem_diag["val_sem_cos"],
            "train_ccos": tr_geom["ccos"],
            "val_ccos": va_geom["ccos"],
            "val_rel_l2": va_geom["rel_l2"],
            "val_norm_ratio": va_geom["norm_ratio"],
        }
        ridge_candidates.append(entry)
        # Lowest val_copy_ce; tie-break toward larger lambda!
        if val_ce < best_ridge_ce or (val_ce == best_ridge_ce and (best_lam is None or float(lam) > best_lam)):
            best_ridge_ce = val_ce
            best_lam = float(lam)
            best_ridge_weights = (w_lin.clone(), b_out.clone())
            best_ridge_eval = entry

    ridge_init = {
        "centered": True,
        "unpenalized_intercept": True,
        "precision": "float64",
        "selection_criterion": "lowest_val_copy_ce_tie_larger_lambda",
        "selected_lambda": best_lam,
        "selected_val_copy_ce": best_ridge_ce,
        "candidates": ridge_candidates,
    }
    require(check_ridge_init(ridge_init)["passed"], "ridge_init self-check failed")
    files["ridge_init.json"] = atomic(out / "ridge_init.json", ridge_init)
    log.event("ridge_init", "done", selected_lambda=best_lam, val_copy_ce=best_ridge_ce, val_copy_hits=best_ridge_eval["val_copy_hits"])

    # Load selected ridge initialization and record Epoch 0 as the first candidate checkpoint!
    bridge.set_ridge_weights(*best_ridge_weights)
    bridge.eval()
    train_log_path = out / "train_log.jsonl"
    rec_ep0 = {
        "epoch": 0,
        "selected_lambda": best_lam,
        "train_loss": None,
        "train_cos": None,
        "train_mse": None,
        "train_ce": None,
        "train_sem_cos": None,
        "train_sem_kl": None,
        "val_copy_ce": best_ridge_eval["val_copy_ce"],
        "val_copy_hits": best_ridge_eval["val_copy_hits"],
        "val_copy_total": best_ridge_eval["val_copy_total"],
        "val_sem_kl": best_ridge_eval["val_sem_kl"],
        "val_sem_cos": best_ridge_eval["val_sem_cos"],
        "val_ccos": best_ridge_eval["val_ccos"],
        "val_rel_l2": best_ridge_eval["val_rel_l2"],
        "val_norm_ratio": best_ridge_eval["val_norm_ratio"],
    }
    val_epochs = [rec_ep0]
    if reselection is not None:
        reselection.save(0, bridge)
    with train_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec_ep0, sort_keys=True) + "\n")

    best_val_ce = best_ridge_eval["val_copy_ce"]
    best_epoch = 0
    best_state = {k: v.detach().cpu().to(torch.float32).clone() for k, v in bridge.state_dict().items()}
    best_sha = save_bridge_atomic(out / "adapter.safetensors", best_state)
    best_val_sem = {"val_sem_kl": best_ridge_eval["val_sem_kl"], "val_sem_cos": best_ridge_eval["val_sem_cos"]}

    # 4. Train Epochs 1..epochs with AdamW + cosine decay + joint copy CE & FP32 semantic self-distillation.
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=BETAS)
    n_train = len(panel["train_contexts"])
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(round(WARMUP_FRAC * total_steps))
    global_step = 0

    for epoch in range(1, epochs + 1):
        require(monotonic() < deadline, f"deadline before epoch {epoch}")
        bridge.train()
        ep_gen = torch.Generator(device="cpu").manual_seed(EPOCH_SHUF_SEED_BASE + epoch)
        perm = torch.randperm(n_train, generator=ep_gen)
        ep_losses, ep_cos, ep_mse, ep_ce, ep_sem_cos, ep_sem_kl = [], [], [], [], [], []

        for start in range(0, n_train, BATCH_SIZE):
            require(monotonic() < deadline, f"deadline during epoch {epoch} step {global_step}")
            lr_now = LR * _lr_multiplier(global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            b_idx = perm[start : start + BATCH_SIZE].to(device=device)
            x26 = h26_train_dev.index_select(0, b_idx)
            x28 = h28_train_dev.index_select(0, b_idx)
            y_targ = h10_train_dev.index_select(0, b_idx).float()
            rec_copy_h = train_h2_neut_dev.index_select(0, train_h2_idx_dev.index_select(0, b_idx))
            rec_sem_h = train_sem_neut_dev.index_select(0, train_sem_rec_idx_dev.index_select(0, b_idx))
            h_sem_t = tr_sem_vecs_dev.index_select(0, train_sem_teacher_idx_dev.index_select(0, b_idx))
            g_ids = train_gold_dev.index_select(0, b_idx)

            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                pred = bridge(x26, x28)
                l_cos = (1.0 - F.cosine_similarity(pred, y_targ, dim=-1)).mean()
                t_sq = (y_targ.pow(2).sum(dim=-1)).clamp_min(1e-12)
                l_mse = ((pred - y_targ).pow(2).sum(dim=-1) / t_sq).mean()
                logits_copy = inf.run_h2_patch_differentiable(
                    model, rec_copy_h, pred, slot=h2_slot, depth=in_depth
                )
                l_ce = F.cross_entropy(logits_copy, g_ids)
                h_sem_s, logits_sem_s = inf.run_h2_patch_differentiable_postnorm(
                    model, rec_sem_h, pred, slot=h2_slot, depth=in_depth
                )
                l_sem, l_sem_c, l_sem_k = inf.compute_sem_distill_loss(
                    model, h_sem_s, logits_sem_s, h_sem_t, temperature=DISTILL_TEMP
                )
                loss = l_cos + LAMBDA_MSE * l_mse + LAMBDA_CE * l_ce + LAMBDA_SEM * l_sem
                require(bool(torch.isfinite(loss)), f"nonfinite training loss epoch={epoch}")
                loss.backward()

            require(all(p.grad is None for p in model.parameters()), "frozen backbone received grad")
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), GRAD_CLIP)
            optimizer.step()
            global_step += 1

            ep_losses.append(float(loss.item()))
            ep_cos.append(float(l_cos.item()))
            ep_mse.append(float(l_mse.item()))
            ep_ce.append(float(l_ce.item()))
            ep_sem_cos.append(float(l_sem_c.item()))
            ep_sem_kl.append(float(l_sem_k.item()))

        bridge.eval()
        val_sc, _, _, val_preds = _eval_val_contexts(
            model,
            bridge,
            panel["val_contexts"],
            h26_val_t,
            h28_val_t,
            val_h2_neut_map,
            slot=h2_slot,
            depth=in_depth,
            cands=panel["candidates"]["val_copy"],
            derange=False,
        )
        val_ce = float(np.mean(val_sc["nll"].astype(np.float64)))
        require(math.isfinite(val_ce), f"nonfinite val_copy_ce epoch={epoch}")
        val_hits = int((val_sc["top"] == val_sc["gold"]).sum())
        val_sem_diag = _eval_val_sem_kl(
            model, val_preds, panel["val_contexts"], val_sem_neut_map, val_sem_teacher_t, slot=h2_slot, depth=in_depth
        )
        val_geom = inf.fit_geometry(
            val_preds.detach().cpu().to(torch.float64).numpy(),
            h10_val_t.to(torch.float64).numpy(),
            mu_np,
        )
        rec_ep = {
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)),
            "train_cos": float(np.mean(ep_cos)),
            "train_mse": float(np.mean(ep_mse)),
            "train_ce": float(np.mean(ep_ce)),
            "train_sem_cos": float(np.mean(ep_sem_cos)),
            "train_sem_kl": float(np.mean(ep_sem_kl)),
            "val_copy_ce": val_ce,
            "val_copy_hits": val_hits,
            "val_copy_total": len(panel["val_contexts"]),
            "val_sem_kl": val_sem_diag["val_sem_kl"],
            "val_sem_cos": val_sem_diag["val_sem_cos"],
            "val_ccos": val_geom["ccos"],
            "val_rel_l2": val_geom["rel_l2"],
            "val_norm_ratio": val_geom["norm_ratio"],
        }
        val_epochs.append(rec_ep)
        if reselection is not None:
            reselection.save(epoch, bridge)
        with train_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec_ep, sort_keys=True) + "\n")

        # Strict `<`: earliest epoch (including Epoch 0!) wins on exact tie!
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().to(torch.float32).clone() for k, v in bridge.state_dict().items()}
            best_sha = save_bridge_atomic(out / "adapter.safetensors", best_state)
            best_val_sem = val_sem_diag

    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone mutated during training")
    if reselection is not None:
        best_epoch, best_state = reselection.select(
            model, recon, panel["selection"], panel["short_donors"], sp, best_epoch
        )
        best_val_sem = val_epochs[best_epoch]
        best_val_ce = best_val_sem["val_copy_ce"]
        best_sha = save_bridge_atomic(out / "adapter.safetensors", best_state)
    files["train_log.jsonl"] = sha(train_log_path)
    files["val_epochs.json"] = atomic(
        out / "val_epochs.json",
        {
            "epochs": val_epochs,
            "selected_epoch": best_epoch,
            "best_val_copy_ce": best_val_ce,
            "category_supervision_mode": category_supervision_mode(best_epoch),
        },
    )
    files["adapter.safetensors"] = best_sha

    # 5. Reload sealed adapter.safetensors, verify bytewise equality & chosen-checkpoint validation receipts.
    bridge_reloaded, disk_sha = load_bridge_verified(
        out / "adapter.safetensors",
        dim,
        rank,
        device,
        dropout=dropout,
        expected_state=best_state,
        expected_sha=best_sha,
    )
    val_copy_data, val_copy_meta, val_copy_logits, val_preds_rel = _eval_val_contexts(
        model,
        bridge_reloaded,
        panel["val_contexts"],
        h26_val_t,
        h28_val_t,
        val_h2_neut_map,
        slot=h2_slot,
        depth=in_depth,
        cands=panel["candidates"]["val_copy"],
        derange=False,
    )
    reloaded_ce = float(np.mean(val_copy_data["nll"].astype(np.float64)))
    reload_ce_ok = bool(math.isfinite(reloaded_ce) and abs(reloaded_ce - best_val_ce) == 0.0)

    val_wq_data, val_wq_meta, _, _ = _eval_val_contexts(
        model,
        bridge_reloaded,
        panel["val_contexts"],
        h26_val_t,
        h28_val_t,
        val_h2_neut_map,
        slot=h2_slot,
        depth=in_depth,
        cands=panel["candidates"]["val_copy"],
        derange=True,
        orig_logits=val_copy_logits,
    )
    _save_arm(out, files, "val_copy", val_copy_data, val_copy_meta)
    _save_arm(out, files, "val_wrong_q", val_wq_data, val_wq_meta)

    with torch.no_grad():
        train_preds_rel = (
            bridge_reloaded(h26_train_dev, h28_train_dev).to(dtype=torch.bfloat16).detach().cpu().to(torch.float64).numpy()
        )
    train_geom = inf.fit_geometry(train_preds_rel, h10_train_t.to(torch.float64).numpy(), mu_np)
    val_geom_rel = inf.fit_geometry(
        val_preds_rel.detach().cpu().to(torch.float64).numpy(),
        h10_val_t.to(torch.float64).numpy(),
        mu_np,
    )
    val_rec = check_val_recount(panel, val_copy_data, val_copy_meta, val_wq_data, val_wq_meta)
    val_report = {
        "selected_epoch": best_epoch,
        "selected_lambda": best_lam,
        "category_supervision_mode": category_supervision_mode(best_epoch),
        "distillation_applied": bool(best_epoch >= 1),
        "best_val_copy_ce": best_val_ce,
        "reloaded_val_copy_ce": reloaded_ce,
        "adapter_sha256": disk_sha,
        "param_count": bridge_reloaded.param_count(),
        "reload_verified": reload_ce_ok,
        "val_sem_kl": best_val_sem["val_sem_kl"],
        "val_sem_cos": best_val_sem["val_sem_cos"],
        "offline_logit_lens": offline_ll,
        "fit": {
            "precision": "bfloat16",
            "train": train_geom,
            "val": val_geom_rel,
            "ccos_gap": float(train_geom["ccos"] - val_geom_rel["ccos"]),
        },
        "validation_recount": val_rec,
    }
    files["val_report.json"] = atomic(out / "val_report.json", val_report)
    log.event(
        "validation",
        "done",
        selected_epoch=best_epoch,
        selected_lambda=best_lam,
        val_copy_hits=val_rec["copy"]["hits"],
        val_wrong_q_old_gold=val_rec["wrong_q"]["old_gold"]["hits"],
        val_copy_ce=reloaded_ce,
        gate_passed=val_rec["gate_passed"],
    )

    # Pre-eval integrity boundary (#4944/#4945/#5041): verify live RES-RECON + file SHA, backbone state,
    # ALL pre-eval seals (including ridge_init.json), and reload validation receipts from disk BEFORE any eval forward!
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="pre_eval"
    )
    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone drift before eval")
    verify(out, files)
    vc_d, vc_m = read(out, "val_copy")
    vw_d, vw_m = read(out, "val_wrong_q")
    ridge_disk = json.loads((out / "ridge_init.json").read_text(encoding="utf-8"))
    val_rec_disk = check_val_recount(panel, vc_d, vc_m, vw_d, vw_m)
    require(val_rec_disk == val_rec, "disk validation recount drift before eval")

    pre_eval_int_ok = (
        h1_self_patch["passed"]
        and h2_self_patch["passed"]
        and h2_sem_self_patch["passed"]
        and check_ridge_init(ridge_disk)["passed"]
        and bool(val_report.get("reload_verified", False))
        and val_rec_disk["integrity_passed"]
    )
    if not pre_eval_int_ok or not val_rec_disk["gate_passed"]:
        res = recount_val_only(
            panel,
            vc_d,
            vc_m,
            vw_d,
            vw_m,
            h1_self_patch,
            h2_self_patch,
            h2_sem_self_patch,
            ridge_disk,
            val_report,
            diag_decision,
        )
        require(
            res
            == recount_val_only(
                panel,
                vc_d,
                vc_m,
                vw_d,
                vw_m,
                h1_self_patch,
                h2_self_patch,
                h2_sem_self_patch,
                ridge_disk,
                val_report,
                diag_decision,
            ),
            "val_only recount repeatability drift",
        )
        return res

    # 6. Single sealed Step-4a eval pass on untouched 120-noun eval panel!
    require(monotonic() < deadline, "eval start deadline")
    index30 = draws(N_BANKS, n_draws)

    h1_out = inf.extract_hop1_taps(
        model, [r["true"] for r in panel["h1_rows"]], taps=(tap_late,), in_depth=in_depth, return_logits=True
    )
    h1_scores = inf.score_h1_rows(panel["h1_rows"], h1_out["logits"], panel["candidates"]["copy"])
    _save_arm(
        out,
        files,
        "text-h1",
        h1_scores,
        {"name": "TEXT-H1", "count": len(panel["h1_rows"]), "logits_sha": sha_tensor(h1_out["logits"])},
    )

    gold_parts, neut_parts, oracle_parts = [], [], []
    for start in range(0, len(panel["h2_rows"]), BATCH_SIZE):
        require(monotonic() < deadline, f"deadline during Stage-1 refs start={start}")
        chunk = panel["h2_rows"][start : start + BATCH_SIZE]
        enc_t = inf.encode_h2_batch(model, [r["true"] for r in chunk], depth=in_depth)
        enc_n = inf.encode_h2_batch(model, [r["neutral"] for r in chunk], depth=in_depth)
        o_logits, _ = inf.run_h2_patch(
            model, enc_n["h"], enc_t["h"][:, h2_slot].detach().clone(), slot=h2_slot, depth=in_depth
        )
        gold_parts.append(inf.score_h2_rows(chunk, enc_t["logits"], panel["candidates"]))
        neut_parts.append(inf.score_h2_rows(chunk, enc_n["logits"], panel["candidates"]))
        oracle_parts.append(inf.score_h2_rows(chunk, o_logits, panel["candidates"]))

    gold_data = _combine(gold_parts)
    neut_data = _combine(neut_parts)
    oracle_data = _combine(oracle_parts)
    _save_arm(out, files, "arm-GOLD-H2", gold_data, {"name": "GOLD-H2", "rows": len(panel["h2_rows"])})
    _save_arm(out, files, "arm-N", neut_data, {"name": "N", "rows": len(panel["h2_rows"])})
    _save_arm(out, files, "arm-ORACLE-U", oracle_data, {"name": "ORACLE-U", "rows": len(panel["h2_rows"])})

    h1_pred = [int(h1_scores["top"][i]) for i in range(len(panel["h1_rows"]))]
    h1_miss_ids = {i for i, r in enumerate(panel["h1_rows"]) if h1_pred[i] != r["gold"]}
    chain_invalid = np.asarray([r["h1_id"] in h1_miss_ids for r in panel["h2_rows"]], dtype=bool)
    if eval_text_chain_fn is not None:
        chain_data = eval_text_chain_fn(model, tok, panel, h1_scores, gold_data, chain_invalid)
    else:
        chain_data = {k: v.copy() for k, v in gold_data.items()}
        r_ren = Renderer(tok) if hasattr(tok, "apply_chat_template") else None
        for i, h1 in enumerate(panel["h1_rows"]):
            if i not in h1_miss_ids:
                require(tok.decode([h1_pred[i]]) == " " + h1["word"], f"TEXT-H1 decode mismatch {h1['word']!r}")
        if h1_miss_ids and r_ren is not None:
            miss_rows = [r for r in panel["h2_rows"] if r["h1_id"] in h1_miss_ids]
            for r_m in miss_rows:
                m_str = tok.decode([h1_pred[r_m["h1_id"]]]).lstrip(" ")
                _, ids_m = render_literal_h2_prompt(r_ren, r_m["h2_number"], m_str, r_m["options"], r_m["task"])
                enc_m = inf.encode_h2_batch(model, [ids_m], depth=in_depth)
                sc_m = inf.score_val_copy_rows([r_m], enc_m["logits"], panel["candidates"][r_m["task"]])
                row_i = r_m["row_idx"]
                chain_data[f"{r_m['task']}_logits"][row_i // 2] = sc_m["candidate"][0]
                for k_f in (
                    "top",
                    "top_logit",
                    "other",
                    "other_id",
                    "ties",
                    "lse",
                    "nll",
                    "forced",
                    "forced_ties",
                    "margin",
                    "forced_margin",
                ):
                    chain_data[k_f][row_i] = sc_m[k_f][0]
        chain_data["chain_invalid"] = chain_invalid
    _save_arm(
        out,
        files,
        "arm-TEXT-CHAIN",
        chain_data,
        {"name": "TEXT-CHAIN", "rows": len(panel["h2_rows"]), "h1_misses": len(h1_miss_ids)},
    )

    # Eval short donors (via pinned RES-RECON) & dual-tap LATENT-H1 [h_26, h_28] (ZERO lm_head!).
    eval_donor_keys = sorted({k for b in panel["banks"] for k in b["donor_keys"]})
    raw_eval_donors = inf.extract_short_donors(
        model, [panel["short_donors"][k]["ids"] for k in eval_donor_keys], depth=in_depth, slot=short_slot
    )
    with torch.no_grad():
        recon_eval_donors = recon(raw_eval_donors).bfloat16().contiguous()
    eval_donor_map = {k: recon_eval_donors[i] for i, k in enumerate(eval_donor_keys)}

    eval_taps = inf.extract_hop1_taps(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        taps=(tap_early, tap_late),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["h1_rows"], eval_donor_map, "donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"]
    null_taps = inf.extract_hop1_taps(
        model,
        [b["noq_neutral"] for b in panel["banks"]],
        taps=(tap_early, tap_late),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["banks"], eval_donor_map, "donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"]
    perm_taps = inf.extract_hop1_taps(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        taps=(tap_early, tap_late),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["h1_rows"], eval_donor_map, "perm_donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"]

    with torch.no_grad():
        fold_main = bridge_reloaded(eval_taps[tap_early], eval_taps[tap_late]).to(dtype=torch.bfloat16).contiguous()
        fold_null = bridge_reloaded(null_taps[tap_early], null_taps[tap_late]).to(dtype=torch.bfloat16).contiguous()
        fold_perm = bridge_reloaded(perm_taps[tap_early], perm_taps[tap_late]).to(dtype=torch.bfloat16).contiguous()

    h_main = inf.hash_vectors(fold_main)["per_vector_sha256"]
    h_null = inf.hash_vectors(fold_null)["per_vector_sha256"]
    h_perm = inf.hash_vectors(fold_perm)["per_vector_sha256"]

    opp_pairs = [(r["row_idx"], r["opponent_row"]) for r in panel["h2_rows"] if r["row_idx"] < r["opponent_row"]]
    require(len(opp_pairs) == 480, "expected 480 opposing Hop-2 pairs")

    d_fold, m_fold, l_fold = _eval_h2_folded_arm(
        model,
        panel["h2_rows"],
        panel["candidates"],
        fold_main,
        h_main,
        name="TRAINED-FOLD-26-28",
        idx_key="h1_id",
        slot=h2_slot,
        depth=in_depth,
        deadline=deadline,
    )
    _save_arm(out, files, "arm-TRAINED-FOLD-26-28", d_fold, m_fold)

    d_null, m_null, _ = _eval_h2_folded_arm(
        model,
        panel["h2_rows"],
        panel["candidates"],
        fold_null,
        h_null,
        name="NULL-H1",
        idx_key="bank_id",
        slot=h2_slot,
        depth=in_depth,
        check_opposing_pairs=opp_pairs,
        deadline=deadline,
    )
    _save_arm(out, files, "arm-NULL-H1", d_null, m_null)

    d_wq, m_wq, _ = _eval_h2_folded_arm(
        model,
        panel["h2_rows"],
        panel["candidates"],
        fold_main,
        h_main,
        name="WRONG-Q",
        idx_key="opp_h1_id",
        slot=h2_slot,
        depth=in_depth,
        compare_orig_logits=l_fold,
        deadline=deadline,
    )
    _save_arm(out, files, "arm-WRONG-Q", d_wq, m_wq)

    d_perm, m_perm, _ = _eval_h2_folded_arm(
        model,
        panel["h2_rows"],
        panel["candidates"],
        fold_perm,
        h_perm,
        name="PERM-H1",
        idx_key="h1_id",
        gold_key="perm_gold",
        slot=h2_slot,
        depth=in_depth,
        deadline=deadline,
    )
    _save_arm(out, files, "arm-PERM-H1", d_perm, m_perm)
    if reselection is not None:
        reselection.controls(model, panel, eval_taps, fold_main, deadline)

    # Post-eval live RES-RECON + file hash + full seal verification & disk recount repeatability.
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="post_eval"
    )
    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone drift after eval")
    verify(out, files)
    vc_d, vc_m = read(out, "val_copy")
    vw_d, vw_m = read(out, "val_wrong_q")
    ev_d, ev_m = collect_eval(out)
    result = recount_full(
        panel,
        vc_d,
        vc_m,
        vw_d,
        vw_m,
        ev_d,
        ev_m,
        h1_self_patch,
        h2_self_patch,
        h2_sem_self_patch,
        ridge_disk,
        val_report,
        diag_decision,
        index30,
    )
    ev_d2, ev_m2 = collect_eval(out)
    require(
        result
        == recount_full(
            panel,
            vc_d,
            vc_m,
            vw_d,
            vw_m,
            ev_d2,
            ev_m2,
            h1_self_patch,
            h2_self_patch,
            h2_sem_self_patch,
            ridge_disk,
            val_report,
            diag_decision,
            index30,
        ),
        "recount repeatability drift",
    )
    log.event(
        "stage2_trained_foldback_v2",
        "done",
        interpretation=result["interpretation"],
        p_branch=panel["p_branch"],
        supervision=result["category_supervision_mode"],
        fold_cat=result["trained_fold_26_28"]["arm"]["category"]["hits"],
        fold_copy=result["trained_fold_26_28"]["arm"]["copy"]["hits"],
        fold_all4=result["trained_fold_26_28"]["arm"]["all_four"]["hits"],
    )
    return result
