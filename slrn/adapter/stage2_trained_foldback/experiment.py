"""Exit 2 execution: frozen LATENT-H1 training, verified reload, terminal val_miss gate, and sealed Step 4a eval."""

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
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_latent_foldback.inputs import render_literal_h2_prompt
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same, sha_tensor
from . import inference as inf
from .bridge import FoldbackBridge, load_bridge_verified, save_bridge_atomic
from .metrics import check_val_recount, draws, recount_full, recount_val_only
from .protocol import (
    BATCH_SIZE,
    BETAS,
    BRIDGE_RANK,
    EPOCHS,
    EVAL_ARMS,
    GRAD_CLIP,
    H2_SLOT,
    IN_DEPTH,
    LAMBDA_CE,
    LAMBDA_MSE,
    LR,
    N_BANKS,
    OUT_TAP,
    SHORT_SLOT,
    TRAIN_OPT_SEED,
    WARMUP_FRAC,
    WEIGHT_DECAY,
)


def _combine(parts):
    require(len(parts) > 0 and all(p.keys() == parts[0].keys() for p in parts), "combine drift")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _assemble_slots(rows, donor_map, key_field):
    return torch.stack(
        [torch.stack([donor_map[k] for k in r[key_field]], dim=0) for r in rows], dim=0
    )


def _lr_multiplier(step, total_steps, warmup_steps):
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, float(step - warmup_steps) / float(denom))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _eval_val_contexts(model, bridge, val_ctx, h28_val, h2_neut_map, *, slot, depth, cands, derange=False, orig_logits=None):
    """Evaluate bridge on all validation contexts (or fixed within-bank derangement q -> (q+1)%4)."""
    device = model.device
    preds_bf16 = bridge(h28_val.to(device=device)).to(dtype=torch.bfloat16).contiguous()
    require(bool(torch.isfinite(preds_bf16).all()), "nonfinite val bridge output")
    parts = []
    all_logits = []
    for start in range(0, len(val_ctx), BATCH_SIZE):
        chunk = val_ctx[start : start + BATCH_SIZE]
        rec_h = torch.stack([h2_neut_map[str(r["h2_number"])] for r in chunk], dim=0).to(device=device)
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


def _save_arm(out, files, stem, data, meta):
    store(out, stem + ".npz", data)
    files[stem + ".npz"] = sha(out / (stem + ".npz"))
    files[stem + ".json"] = atomic(out / (stem + ".json"), meta)


def _eval_h2_folded_arm(
    model,
    h2_rows,
    candidates,
    folded_vecs_bf16,
    vec_hashes,
    *,
    name,
    idx_key,
    gold_key="gold",
    slot=H2_SLOT,
    depth=IN_DEPTH,
    check_opposing_pairs=None,
    compare_orig_logits=None,
    deadline=None,
):
    """Run all 960 Hop-2 rows by patching folded vectors into neutral N block-10 slot 44 with reuse receipts."""
    parts = []
    batch_receipts = []
    all_logits = []
    reuse_ok = True
    device = model.device
    v_dev = folded_vecs_bf16.to(device=device, dtype=torch.bfloat16)

    for start in range(0, len(h2_rows), BATCH_SIZE):
        if deadline is not None:
            require(monotonic() < deadline, f"deadline during {name} start={start}")
        chunk = h2_rows[start : start + BATCH_SIZE]
        enc = inf.encode_h2_batch(model, [r["neutral"] for r in chunk], depth=depth)
        idxs = [r[idx_key] for r in chunk]
        vecs = v_dev.index_select(0, torch.as_tensor(idxs, dtype=torch.long, device=device))
        for j, i_val in enumerate(idxs):
            if sha_tensor(vecs[j]) != vec_hashes[i_val]:
                reuse_ok = False
                require(False, f"folded vector reuse hash mismatch in {name} row={start + j}")
        logits, pinfo = inf.run_h2_patch(model, enc["h"], vecs, slot=slot, depth=depth)
        parts.append(inf.score_h2_rows(chunk, logits, candidates, gold_key=gold_key))
        batch_receipts.append({"start": start, **pinfo})
        all_logits.append(logits.detach().cpu())

    combined = _combine(parts)
    full_logits = torch.cat(all_logits, dim=0)
    meta = {
        "name": name,
        "rows": len(h2_rows),
        "idx_key": idx_key,
        "reuse_verified": bool(reuse_ok),
        "logits_sha": sha_tensor(full_logits),
        "batches": batch_receipts,
    }
    if check_opposing_pairs is not None:
        meta["opposing_logits_equal"] = all(same(full_logits[a], full_logits[b]) for a, b in check_opposing_pairs)
        meta["opposing_pairs_checked"] = len(check_opposing_pairs)
    if compare_orig_logits is not None:
        opp_idx = [r["opponent_row"] for r in h2_rows]
        meta["reordered_logits_equal"] = all(
            same(full_logits[i], compare_orig_logits[o]) for i, o in enumerate(opp_idx)
        )
    return combined, meta, full_logits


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


def _snapshot_module_state(mod):
    """Snapshot all live parameters and buffers of a frozen module on CPU (#4944/#4945)."""
    return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}


def _verify_recon_unchanged(recon, recon_snap, *, recon_path=None, expected_recon_sha=None, stage=""):
    """Verify bytewise equality of all live RES-RECON parameters/buffers and optional file SHA256 (#4944/#4945)."""
    live = recon.state_dict()
    require(set(live.keys()) == set(recon_snap.keys()), f"RES-RECON state keys drift ({stage})")
    for k, ref in recon_snap.items():
        require(same(live[k].detach().cpu(), ref), f"RES-RECON live state drift on {k} ({stage})")
    if recon_path is not None and expected_recon_sha is not None:
        require(sha(recon_path) == expected_recon_sha, f"RES-RECON file sha drift ({stage})")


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
    initial_fp=None,
    recon_path=None,
    expected_recon_sha=None,
    epochs=EPOCHS,
    rank=BRIDGE_RANK,
    n_draws=200000,
    eval_text_chain_fn=None,
):
    sp = panel["spans"]
    h1_slots = sp["h1_slots"]
    h2_slot = sp["h2_slot"]
    short_slot = sp["short_slot"]
    n_layers = len(model.model.layers)
    in_depth = IN_DEPTH if n_layers > IN_DEPTH else max(1, n_layers // 2)
    out_tap = OUT_TAP if n_layers >= OUT_TAP else n_layers
    dim = int(model.config.hidden_size)
    device = model.device

    if initial_fp is None:
        initial_fp = fingerprint(model, {}, {})
    recon_snap = _snapshot_module_state(recon)
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="initial"
    )

    # 1. Non-eval self-patch receipts BEFORE val_miss gate (#4929)!
    require(monotonic() < deadline, "self_patch deadline")
    val_h1_neutral = [r["neutral_h1"] for r in panel["val_contexts"]]
    h1_sp_batches = []
    for start in range(0, len(val_h1_neutral), BATCH_SIZE):
        chunk = val_h1_neutral[start : start + BATCH_SIZE]
        enc = inf.encode_h2_batch(model, chunk, depth=in_depth)
        h1_sp_batches.append({"start": start, **inf.check_h1_self_patch(model, enc["h"], enc["logits"], h1_slots, depth=in_depth)})
    h1_self_patch = {"passed": all(x["passed"] for x in h1_sp_batches), "source": "val_contexts", "batches": h1_sp_batches}
    files["h1-self-patch.json"] = atomic(out / "h1-self-patch.json", h1_self_patch)

    val_h2_rec_keys = sorted(panel["val_h2_neutral"])
    enc_val_h2 = inf.encode_h2_batch(model, [panel["val_h2_neutral"][k] for k in val_h2_rec_keys], depth=in_depth)
    h2_self_patch = {
        **inf.check_h2_self_patch(model, enc_val_h2["h"], enc_val_h2["logits"], slot=h2_slot, depth=in_depth),
        "source": "val_h2_neutral",
        "records": len(val_h2_rec_keys),
    }
    files["h2-self-patch.json"] = atomic(out / "h2-self-patch.json", h2_self_patch)
    val_h2_neut_map = {k: enc_val_h2["h"][i].detach().clone() for i, k in enumerate(val_h2_rec_keys)}

    # 2. Extract train & val short donors (via frozen RES-RECON), LATENT-H1 h_28, target h_10*, and neutral H2 h_10.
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

    # Extract LATENT-H1 h_28 for train (2,560) and val (160) with ZERO lm_head calls!
    train_donors = _assemble_slots(panel["train_contexts"], split_donor_map, "donor_keys")
    h28_train, sec_tr_h1 = log.measure(
        "train_latent_h1",
        partial(
            inf.extract_hop1_taps,
            model,
            [r["neutral_h1"] for r in panel["train_contexts"]],
            taps=(out_tap,),
            in_depth=in_depth,
            donor_slots=train_donors,
            slot_positions=h1_slots,
            return_logits=False,
        ),
    )
    h28_train_t = h28_train["taps"][out_tap].detach().cpu().contiguous()
    log.event("train_latent_h1", "done", shape=list(h28_train_t.shape), seconds=sec_tr_h1)

    val_donors = _assemble_slots(panel["val_contexts"], split_donor_map, "donor_keys")
    h28_val = inf.extract_hop1_taps(
        model,
        [r["neutral_h1"] for r in panel["val_contexts"]],
        taps=(out_tap,),
        in_depth=in_depth,
        donor_slots=val_donors,
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"][out_tap].detach().cpu().contiguous()

    # Deduplicate target_prefixes strictly across identical (h2_number, word) strings (#4909).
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
        [train_rec_to_idx[str(r["h2_number"])] for r in panel["train_contexts"]], dtype=torch.long
    )
    train_gold_t = torch.as_tensor([r["gold"] for r in panel["train_contexts"]], dtype=torch.long)

    # 3. Train FoldbackBridge (rank-64 bottleneck MLP, exact loss, 30 epochs, val-CE-only selection).
    require(monotonic() < deadline, "training start deadline")
    torch.manual_seed(TRAIN_OPT_SEED)
    mu_target = h10_train_t.float().mean(dim=0)
    bridge = FoldbackBridge(dim, rank=rank, mu_target=mu_target).to(device=device)
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=BETAS)

    n_train = len(panel["train_contexts"])
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(round(WARMUP_FRAC * total_steps))
    shuf_gen = torch.Generator().manual_seed(TRAIN_OPT_SEED)

    train_log_path = out / "train_log.jsonl"
    val_epochs = []
    best_val_ce = float("inf")
    best_epoch = None
    best_state = None
    best_sha = None
    global_step = 0

    h28_train_dev = h28_train_t.to(device=device)
    h10_train_dev = h10_train_t.to(device=device)
    train_h2_neut_dev = train_h2_neut_t.to(device=device)
    train_h2_idx_dev = train_h2_idx.to(device=device)
    train_gold_dev = train_gold_t.to(device=device)
    mu_np = mu_target.cpu().numpy().astype(np.float64)

    for epoch in range(1, epochs + 1):
        require(monotonic() < deadline, f"deadline before epoch {epoch}")
        bridge.train()
        perm = torch.randperm(n_train, generator=shuf_gen)
        ep_losses = []
        ep_cos = []
        ep_mse = []
        ep_ce = []

        for start in range(0, n_train, BATCH_SIZE):
            require(monotonic() < deadline, f"deadline during epoch {epoch} step {global_step}")
            lr_now = LR * _lr_multiplier(global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            b_idx = perm[start : start + BATCH_SIZE].to(device=device)
            x_in = h28_train_dev.index_select(0, b_idx)
            y_targ = h10_train_dev.index_select(0, b_idx).float()
            rec_h = train_h2_neut_dev.index_select(0, train_h2_idx_dev.index_select(0, b_idx))
            g_ids = train_gold_dev.index_select(0, b_idx)

            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                pred = bridge(x_in)
                l_cos = (1.0 - F.cosine_similarity(pred, y_targ, dim=-1)).mean()
                t_sq = (y_targ.pow(2).sum(dim=-1)).clamp_min(1e-12)
                l_mse = ((pred - y_targ).pow(2).sum(dim=-1) / t_sq).mean()
                logits = inf.run_h2_patch_differentiable(model, rec_h, pred, slot=h2_slot, depth=in_depth)
                l_ce = F.cross_entropy(logits, g_ids)
                loss = l_cos + LAMBDA_MSE * l_mse + LAMBDA_CE * l_ce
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

        # Per-epoch validation strictly on 160 injector-unseen validation contexts!
        bridge.eval()
        val_sc, _, _, val_preds = _eval_val_contexts(
            model,
            bridge,
            panel["val_contexts"],
            h28_val,
            val_h2_neut_map,
            slot=h2_slot,
            depth=in_depth,
            cands=panel["candidates"]["val_copy"],
            derange=False,
        )
        val_ce = float(np.mean(val_sc["nll"].astype(np.float64)))
        require(math.isfinite(val_ce), f"nonfinite val_copy_ce epoch={epoch}")
        val_hits = int((val_sc["top"] == val_sc["gold"]).sum())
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
            "val_copy_ce": val_ce,
            "val_copy_hits": val_hits,
            "val_copy_total": len(panel["val_contexts"]),
            "val_ccos": val_geom["ccos"],
            "val_rel_l2": val_geom["rel_l2"],
            "val_norm_ratio": val_geom["norm_ratio"],
        }
        val_epochs.append(rec_ep)
        with train_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec_ep, sort_keys=True) + "\n")

        # Strict `<`: earliest epoch wins on exact tie (#4906/#4907)!
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().to(torch.float32).clone() for k, v in bridge.state_dict().items()}
            best_sha = save_bridge_atomic(out / "adapter.safetensors", best_state)

    require(best_state is not None and best_sha is not None, "no valid checkpoint selected")
    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone mutated during training")
    files["train_log.jsonl"] = sha(train_log_path)
    files["val_epochs.json"] = atomic(out / "val_epochs.json", {"epochs": val_epochs, "selected_epoch": best_epoch, "best_val_copy_ce": best_val_ce})
    files["adapter.safetensors"] = best_sha

    # 4. Reload sealed adapter.safetensors and verify bytewise match + chosen-checkpoint validation receipts!
    bridge_reloaded, disk_sha = load_bridge_verified(
        out / "adapter.safetensors",
        dim,
        rank,
        device,
        expected_state=best_state,
        expected_sha=best_sha,
    )
    val_copy_data, val_copy_meta, val_copy_logits, val_preds_rel = _eval_val_contexts(
        model,
        bridge_reloaded,
        panel["val_contexts"],
        h28_val,
        val_h2_neut_map,
        slot=h2_slot,
        depth=in_depth,
        cands=panel["candidates"]["val_copy"],
        derange=False,
    )
    reloaded_ce = float(np.mean(val_copy_data["nll"].astype(np.float64)))
    require(abs(reloaded_ce - best_val_ce) == 0.0, f"reloaded val CE drift {reloaded_ce} vs {best_val_ce}")

    val_wq_data, val_wq_meta, _, _ = _eval_val_contexts(
        model,
        bridge_reloaded,
        panel["val_contexts"],
        h28_val,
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
            bridge_reloaded(h28_train_dev).to(dtype=torch.bfloat16).detach().cpu().to(torch.float64).numpy()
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
        "best_val_copy_ce": best_val_ce,
        "reloaded_val_copy_ce": reloaded_ce,
        "adapter_sha256": disk_sha,
        "param_count": bridge_reloaded.param_count(),
        "reload_verified": True,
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
        val_copy_hits=val_rec["copy"]["hits"],
        val_wrong_q_old_gold=val_rec["wrong_q"]["old_gold"]["hits"],
        val_copy_ce=reloaded_ce,
        gate_passed=val_rec["gate_passed"],
    )

    # Pre-eval boundary (#4944/#4945): verify live RES-RECON + file hash, verify ALL seals,
    # and reload BOTH validation receipts from disk to recompute the gate BEFORE any eval forward!
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="pre_eval"
    )
    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone drift before eval")
    verify(out, files)
    vc_d, vc_m = read(out, "val_copy")
    vw_d, vw_m = read(out, "val_wrong_q")
    val_rec_disk = check_val_recount(panel, vc_d, vc_m, vw_d, vw_m)
    require(val_rec_disk == val_rec, "disk validation recount drift before eval")

    # Terminal val_miss gate: STOP with ZERO eval forwards if disk-recounted validation fails (#4906/#4907)!
    if not val_rec_disk["gate_passed"]:
        res = recount_val_only(panel, vc_d, vc_m, vw_d, vw_m, h1_self_patch, h2_self_patch, val_report)
        require(
            res == recount_val_only(panel, vc_d, vc_m, vw_d, vw_m, h1_self_patch, h2_self_patch, val_report),
            "val_only recount repeatability drift",
        )
        return res

    # 5. Single sealed eval pass on Step 4a untouched 120-noun eval panel!
    require(monotonic() < deadline, "eval start deadline")
    index30 = draws(N_BANKS, n_draws)

    # 5a. TEXT-H1 (120 rows).
    h1_out = inf.extract_hop1_taps(
        model, [r["true"] for r in panel["h1_rows"]], taps=(out_tap,), in_depth=in_depth, return_logits=True
    )
    h1_scores = inf.score_h1_rows(panel["h1_rows"], h1_out["logits"], panel["candidates"]["copy"])
    _save_arm(
        out,
        files,
        "text-h1",
        h1_scores,
        {"name": "TEXT-H1", "count": len(panel["h1_rows"]), "logits_sha": sha_tensor(h1_out["logits"])},
    )

    # 5b. GOLD-H2, N, and ORACLE-U (960 rows each).
    gold_parts, neut_parts, oracle_parts = [], [], []
    for start in range(0, len(panel["h2_rows"]), BATCH_SIZE):
        require(monotonic() < deadline, f"deadline during Stage-1 refs start={start}")
        chunk = panel["h2_rows"][start : start + BATCH_SIZE]
        enc_t = inf.encode_h2_batch(model, [r["true"] for r in chunk], depth=in_depth)
        enc_n = inf.encode_h2_batch(model, [r["neutral"] for r in chunk], depth=in_depth)
        o_logits, _ = inf.run_h2_patch(model, enc_n["h"], enc_t["h"][:, h2_slot].detach().clone(), slot=h2_slot, depth=in_depth)
        gold_parts.append(inf.score_h2_rows(chunk, enc_t["logits"], panel["candidates"]))
        neut_parts.append(inf.score_h2_rows(chunk, enc_n["logits"], panel["candidates"]))
        oracle_parts.append(inf.score_h2_rows(chunk, o_logits, panel["candidates"]))

    gold_data = _combine(gold_parts)
    neut_data = _combine(neut_parts)
    oracle_data = _combine(oracle_parts)
    _save_arm(out, files, "arm-GOLD-H2", gold_data, {"name": "GOLD-H2", "rows": len(panel["h2_rows"])})
    _save_arm(out, files, "arm-N", neut_data, {"name": "N", "rows": len(panel["h2_rows"])})
    _save_arm(out, files, "arm-ORACLE-U", oracle_data, {"name": "ORACLE-U", "rows": len(panel["h2_rows"])})

    # 5c. TEXT-CHAIN (actual decoded m_hat inserted into Step-1 H2 prompt, strict #4864 chain_invalid!).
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
            miss_prompts = []
            for r in miss_rows:
                m_str = tok.decode([h1_pred[r["h1_id"]]]).lstrip(" ")
                _, ids = render_literal_h2_prompt(r_ren, r["h2_number"], m_str, r["options"], r["task"])
                miss_prompts.append(ids)
            for idx_m, (r_m, ids_m) in enumerate(zip(miss_rows, miss_prompts, strict=True)):
                enc_m = inf.encode_h2_batch(model, [ids_m], depth=in_depth)
                sc_m = inf.score_val_copy_rows([r_m], enc_m["logits"], panel["candidates"][r_m["task"]])
                row_i = r_m["row_idx"]
                chain_data[f"{r_m['task']}_logits"][row_i // 2] = sc_m["candidate"][0]
                for k_f in ("top", "top_logit", "other", "other_id", "ties", "lse", "nll", "forced", "forced_ties", "margin", "forced_margin"):
                    chain_data[k_f][row_i] = sc_m[k_f][0]
        chain_data["chain_invalid"] = chain_invalid
    _save_arm(out, files, "arm-TEXT-CHAIN", chain_data, {"name": "TEXT-CHAIN", "rows": len(panel["h2_rows"]), "h1_misses": len(h1_miss_ids)})

    # 5d. Eval short donors (via pinned RES-RECON) & LATENT-H1 h_28 for primary, NULL-H1, PERM-H1 (ZERO lm_head!).
    eval_donor_keys = sorted({k for b in panel["banks"] for k in b["donor_keys"]})
    raw_eval_donors = inf.extract_short_donors(
        model, [panel["short_donors"][k]["ids"] for k in eval_donor_keys], depth=in_depth, slot=short_slot
    )
    with torch.no_grad():
        recon_eval_donors = recon(raw_eval_donors).bfloat16().contiguous()
    eval_donor_map = {k: recon_eval_donors[i] for i, k in enumerate(eval_donor_keys)}

    eval_h28 = inf.extract_hop1_taps(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        taps=(out_tap,),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["h1_rows"], eval_donor_map, "donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"][out_tap]
    null_h28 = inf.extract_hop1_taps(
        model,
        [b["noq_neutral"] for b in panel["banks"]],
        taps=(out_tap,),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["banks"], eval_donor_map, "donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"][out_tap]
    perm_h28 = inf.extract_hop1_taps(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        taps=(out_tap,),
        in_depth=in_depth,
        donor_slots=_assemble_slots(panel["h1_rows"], eval_donor_map, "perm_donor_keys"),
        slot_positions=h1_slots,
        return_logits=False,
    )["taps"][out_tap]

    with torch.no_grad():
        fold_main = bridge_reloaded(eval_h28).to(dtype=torch.bfloat16).contiguous()
        fold_null = bridge_reloaded(null_h28).to(dtype=torch.bfloat16).contiguous()
        fold_perm = bridge_reloaded(perm_h28).to(dtype=torch.bfloat16).contiguous()

    h_main = inf.hash_vectors(fold_main)["per_vector_sha256"]
    h_null = inf.hash_vectors(fold_null)["per_vector_sha256"]
    h_perm = inf.hash_vectors(fold_perm)["per_vector_sha256"]

    opp_pairs = [(r["row_idx"], r["opponent_row"]) for r in panel["h2_rows"] if r["row_idx"] < r["opponent_row"]]
    require(len(opp_pairs) == 480, "expected 480 opposing Hop-2 pairs")

    d_fold, m_fold, l_fold = _eval_h2_folded_arm(
        model, panel["h2_rows"], panel["candidates"], fold_main, h_main,
        name="TRAINED-FOLD-28", idx_key="h1_id", slot=h2_slot, depth=in_depth, deadline=deadline,
    )
    _save_arm(out, files, "arm-TRAINED-FOLD-28", d_fold, m_fold)

    d_null, m_null, _ = _eval_h2_folded_arm(
        model, panel["h2_rows"], panel["candidates"], fold_null, h_null,
        name="NULL-H1", idx_key="bank_id", slot=h2_slot, depth=in_depth, check_opposing_pairs=opp_pairs, deadline=deadline,
    )
    _save_arm(out, files, "arm-NULL-H1", d_null, m_null)

    d_wq, m_wq, _ = _eval_h2_folded_arm(
        model, panel["h2_rows"], panel["candidates"], fold_main, h_main,
        name="WRONG-Q", idx_key="opp_h1_id", slot=h2_slot, depth=in_depth, compare_orig_logits=l_fold, deadline=deadline,
    )
    _save_arm(out, files, "arm-WRONG-Q", d_wq, m_wq)

    d_perm, m_perm, _ = _eval_h2_folded_arm(
        model, panel["h2_rows"], panel["candidates"], fold_perm, h_perm,
        name="PERM-H1", idx_key="h1_id", gold_key="perm_gold", slot=h2_slot, depth=in_depth, deadline=deadline,
    )
    _save_arm(out, files, "arm-PERM-H1", d_perm, m_perm)

    # Post-eval live RES-RECON + file hash + full seal verification & reload-from-disk recount repeatability.
    _verify_recon_unchanged(
        recon, recon_snap, recon_path=recon_path, expected_recon_sha=expected_recon_sha, stage="post_eval"
    )
    require(fingerprint(model, {}, {}) == initial_fp, "frozen backbone drift after eval")
    verify(out, files)
    vc_d, vc_m = read(out, "val_copy")
    vw_d, vw_m = read(out, "val_wrong_q")
    ev_d, ev_m = collect_eval(out)
    result = recount_full(
        panel, vc_d, vc_m, vw_d, vw_m, ev_d, ev_m, h1_self_patch, h2_self_patch, val_report, index30
    )
    ev_d2, ev_m2 = collect_eval(out)
    require(
        result
        == recount_full(
            panel, vc_d, vc_m, vw_d, vw_m, ev_d2, ev_m2, h1_self_patch, h2_self_patch, val_report, index30
        ),
        "recount repeatability drift",
    )
    log.event(
        "stage2_trained_foldback",
        "done",
        interpretation=result["interpretation"],
        fold_cat=result["trained_fold_28"]["arm"]["category"]["hits"],
        fold_copy=result["trained_fold_28"]["arm"]["copy"]["hits"],
        fold_all4=result["trained_fold_28"]["arm"]["all_four"]["hits"],
    )
    return result
