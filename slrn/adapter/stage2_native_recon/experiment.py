"""End-to-end Step 2 execution: train feature extraction, fitting, eval scoring and recount."""

import json
from functools import partial
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_semantic_slot.inference import indices
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same
from ..stage2_task_search.experiment import combine
from . import inference as inf
from .adapters import KVRecon, ResidualRecon
from .fit import fit_ce_baseline, fit_recon
from .metrics import draws, recount
from .protocol import (
    ALL_ARMS,
    BATCH,
    DEPTHS,
    FIT_SEED,
    KV_RANK,
    PRIMARY_ARMS,
    PRIMARY_DEPTH,
    RES_RANK,
    SECONDARY_DEPTH,
    SHORT_SLOT,
    SLOT,
    STEPS,
)


def _fp64_mean(x):
    return x.double().mean(dim=0).float()


def collect(out, eval_panel):
    """Reload every arm's scored arrays and self-patch receipts strictly from disk."""
    parts = {arm: [] for arm in ALL_ARMS}
    sp_batches = {}
    for start in eval_panel["batch_starts"]:
        data, meta = read(out, f"batch-{start}")
        require(meta.get("start") == start and meta["self_patch"]["all_passed"], "batch receipt")
        sp_batches[str(start)] = meta["self_patch"]
        seen_arms = {k.split("/")[0] for k in data if "/" in k}
        require(seen_arms == set(ALL_ARMS), f"batch-{start} arm coverage")
        for arm in ALL_ARMS:
            parts[arm].append(
                {k.split("/")[1]: v for k, v in data.items() if k.startswith(arm + "/")}
            )
    self_patch_summary = {
        "all_passed": all(v["all_passed"] for v in sp_batches.values()),
        "batches_checked": len(sp_batches),
        "checks": {
            k: all(v[k] for v in sp_batches.values())
            for k in ("res_10", "res_14", "kv_10", "kv_14", "ce_zero")
        },
    }
    return {arm: combine(seq) for arm, seq in parts.items()}, self_patch_summary


def run(
    model,
    panel,
    out,
    log,
    deadline,
    files,
    *,
    steps=STEPS,
    batch_size=BATCH,
    res_rank=RES_RANK,
    kv_rank=KV_RANK,
    n_draws=200000,
):
    eval_panel = panel["eval"]
    train_pairs = panel["train_pairs"]
    device = model.device
    num_layers = len(model.model.layers)
    hidden_size = int(model.config.hidden_size)
    kv_dim = int(model.model.layers[PRIMARY_DEPTH].self_attn.k_proj.out_features)

    # 1. Extract training features for N_train (1,024 pairs) + 4 neutral copy receivers.
    require(monotonic() < deadline, "train extract deadline")
    train_short_ids = [p["short"] for p in train_pairs]
    train_prefix_ids = [p["prefix"] for p in train_pairs]

    short_tr, sec = log.measure(
        "train_short",
        partial(
            inf.extract_slot_states,
            model,
            train_short_ids,
            SHORT_SLOT,
            depths=DEPTHS,
            kv_from=PRIMARY_DEPTH,
            capture_ce=True,
        ),
    )
    log.event("train_short", "done", count=len(train_short_ids), seconds=sec)

    target_tr, sec = log.measure(
        "train_target",
        partial(
            inf.extract_slot_states,
            model,
            train_prefix_ids,
            SLOT,
            depths=DEPTHS,
            kv_from=PRIMARY_DEPTH,
            capture_ce=False,
        ),
    )
    log.event("train_target", "done", count=len(train_prefix_ids), seconds=sec)

    with torch.no_grad():
        n_ids = torch.as_tensor(panel["train_neutral_prompts"], dtype=torch.long, device=device)
        n_pos = torch.arange(n_ids.size(1), device=device, dtype=torch.long).expand(len(n_ids), -1)
        base = model.model
        h26_neutrals = blocks(base, base.layers[: num_layers - 2], base.embed_tokens(n_ids), n_pos)
        require(
            h26_neutrals.dtype == torch.bfloat16 and torch.isfinite(h26_neutrals).all(),
            "invalid train neutral h26",
        )

    # Compute strictly train-local FP64 means.
    mu_res10 = _fp64_mean(short_tr["res"][PRIMARY_DEPTH])
    mu_res14 = _fp64_mean(short_tr["res"][SECONDARY_DEPTH])
    mu_kv10 = _fp64_mean(short_tr["kv"])
    kv_offset = SECONDARY_DEPTH - PRIMARY_DEPTH
    mu_kv14 = _fp64_mean(short_tr["kv"][:, kv_offset:, :])
    mu_ce = _fp64_mean(short_tr["ce_raw"])

    ce_signals_tr = (short_tr["ce_raw"] - mu_ce).bfloat16().contiguous().float()
    neutral_indices_tr = torch.as_tensor(
        [p["neutral_index"] for p in train_pairs], dtype=torch.long, device=device
    )
    golds_tr = torch.as_tensor([p["gold"] for p in train_pairs], dtype=torch.long, device=device)

    # 2. Fit the 4 activation-reconstruction adapters (zero CE) + CE-BASELINE.
    fits = {}
    res_recon_10 = ResidualRecon(hidden_size, rank=res_rank, seed=FIT_SEED, mu=mu_res10, device=device)
    res_recon_10, fits["RES-RECON"] = fit_recon(
        "RES-RECON",
        res_recon_10,
        short_tr["res"][PRIMARY_DEPTH],
        target_tr["res"][PRIMARY_DEPTH],
        out,
        deadline,
        steps=steps,
        batch_size=batch_size,
    )
    log.event("fit", "done", arm="RES-RECON", final_loss=fits["RES-RECON"]["final_loss"])

    kv_recon_10 = KVRecon(
        num_layers - PRIMARY_DEPTH, kv_dim, rank=kv_rank, seed=FIT_SEED, mu=mu_kv10, device=device
    )
    kv_recon_10, fits["KV-RECON"] = fit_recon(
        "KV-RECON",
        kv_recon_10,
        short_tr["kv"],
        target_tr["kv"],
        out,
        deadline,
        steps=steps,
        batch_size=batch_size,
    )
    log.event("fit", "done", arm="KV-RECON", final_loss=fits["KV-RECON"]["final_loss"])

    res_recon_14 = ResidualRecon(hidden_size, rank=res_rank, seed=FIT_SEED, mu=mu_res14, device=device)
    res_recon_14, fits["RES-RECON-14"] = fit_recon(
        "RES-RECON-14",
        res_recon_14,
        short_tr["res"][SECONDARY_DEPTH],
        target_tr["res"][SECONDARY_DEPTH],
        out,
        deadline,
        steps=steps,
        batch_size=batch_size,
    )
    log.event("fit", "done", arm="RES-RECON-14", final_loss=fits["RES-RECON-14"]["final_loss"])

    kv_recon_14 = KVRecon(
        num_layers - SECONDARY_DEPTH,
        kv_dim,
        rank=kv_rank,
        seed=FIT_SEED,
        mu=mu_kv14,
        device=device,
    )
    kv_recon_14, fits["KV-RECON-14"] = fit_recon(
        "KV-RECON-14",
        kv_recon_14,
        short_tr["kv"][:, kv_offset:, :],
        target_tr["kv"][:, kv_offset:, :],
        out,
        deadline,
        steps=steps,
        batch_size=batch_size,
    )
    log.event("fit", "done", arm="KV-RECON-14", final_loss=fits["KV-RECON-14"]["final_loss"])

    ce_bridge, fits["CE-BASELINE"] = fit_ce_baseline(
        model,
        h26_neutrals,
        neutral_indices_tr,
        ce_signals_tr,
        golds_tr,
        out,
        deadline,
        steps=steps,
        batch_size=batch_size,
    )
    log.event("fit", "done", arm="CE-BASELINE", final_loss=fits["CE-BASELINE"]["final_loss"])

    for arm_name in fits:
        for ext in (".jsonl", ".safetensors"):
            key = arm_name + ext
            files[key] = sha(out / key)
    files["fit-seal.json"] = atomic(out / "fit-seal.json", {"fits": fits})
    verify(out, files)

    del short_tr, target_tr, h26_neutrals, ce_signals_tr, neutral_indices_tr, golds_tr

    # 3. Extract all 120 unique N_eval donors (short index-8 and Step-1 C index-44) once.
    donor_keys = sorted(int(k) for k in panel["eval_short_donors"])
    donor_to_idx = {d: i for i, d in enumerate(donor_keys)}
    eval_short_ids = [panel["eval_short_donors"][str(d)]["short"] for d in donor_keys]
    eval_c_ids = [panel["eval_short_donors"][str(d)]["c_prefix"] for d in donor_keys]

    short_ev, sec = log.measure(
        "eval_donors_short",
        partial(
            inf.extract_slot_states,
            model,
            eval_short_ids,
            SHORT_SLOT,
            depths=DEPTHS,
            kv_from=PRIMARY_DEPTH,
            capture_ce=True,
        ),
    )
    log.event("eval_donors_short", "done", count=len(donor_keys), seconds=sec)

    c_ev, sec = log.measure(
        "eval_donors_c44",
        partial(
            inf.extract_slot_states,
            model,
            eval_c_ids,
            SLOT,
            depths=DEPTHS,
            kv_from=PRIMARY_DEPTH,
            capture_ce=False,
        ),
    )
    log.event("eval_donors_c44", "done", count=len(donor_keys), seconds=sec)

    with torch.no_grad():
        ev_res10_direct = short_ev["res"][PRIMARY_DEPTH]
        ev_res14_direct = short_ev["res"][SECONDARY_DEPTH]
        ev_res10_c44 = c_ev["res"][PRIMARY_DEPTH]
        ev_res14_c44 = c_ev["res"][SECONDARY_DEPTH]
        ev_res10_recon = res_recon_10(ev_res10_direct).bfloat16().contiguous()
        ev_res14_recon = res_recon_14(ev_res14_direct).bfloat16().contiguous()
        ev_kv10_direct = short_ev["kv"]
        ev_kv14_direct = short_ev["kv"][:, kv_offset:, :].contiguous()
        ev_kv10_recon = kv_recon_10(ev_kv10_direct).bfloat16().contiguous()
        ev_kv14_recon = kv_recon_14(ev_kv14_direct).bfloat16().contiguous()
        ev_ce_sig = (short_ev["ce_raw"] - mu_ce).bfloat16().contiguous().float()

    # Track T slot-44 states across all 120 eval donors for descriptive activation fidelity.
    t_res10_by_donor = {}
    t_res14_by_donor = {}
    t_kv10_by_donor = {}
    t_kv14_by_donor = {}

    # 4. Score all 15 eval batches (960 rows).
    all_self_patch = {}
    rows = eval_panel["rows"]
    for start in eval_panel["batch_starts"]:
        require(monotonic() < deadline, f"eval deadline batch {start}")
        group = rows[start : start + 64]
        donor_ids, opp_ids = indices(start)
        opp_donor_ids = np.array([rows[o]["donor"] for o in opp_ids], dtype=np.int64)
        own_idx = torch.as_tensor(
            [donor_to_idx[int(d)] for d in donor_ids], dtype=torch.long, device=device
        )
        wrong_idx = torch.as_tensor(
            [donor_to_idx[int(d)] for d in opp_donor_ids], dtype=torch.long, device=device
        )
        require(not torch.equal(own_idx, wrong_idx), "wrong donor equals own donor")

        t_enc, sec_t = log.measure(
            "eval_text_T",
            partial(inf.encode_receiver_batch, model, [r["true"] for r in group]),
            start=start,
        )
        n_enc, sec_n = log.measure(
            "eval_text_N",
            partial(inf.encode_receiver_batch, model, [r["neutral"] for r in group]),
            start=start,
        )
        # Causal prefix & neutral invariants.
        for d in (10, 14, 26):
            require(
                same(t_enc["states"][d][:, :SLOT], n_enc["states"][d][:, :SLOT]),
                f"prefix mismatch d={d}",
            )
        opp_rel = opp_ids - start
        require(same(n_enc["logits"], n_enc["logits"][opp_rel]), "neutral logits drift")

        # Record T slot-44 ground-truth activations for unique donors in this batch.
        for local_i, global_i in enumerate(range(start, start + 64)):
            if global_i in donor_to_idx and global_i not in t_res10_by_donor:
                t_res10_by_donor[global_i] = t_enc["states"][10][local_i, SLOT].detach().clone()
                t_res14_by_donor[global_i] = t_enc["states"][14][local_i, SLOT].detach().clone()
                t_kv10_by_donor[global_i] = t_enc["kv"][local_i].detach().clone()
                t_kv14_by_donor[global_i] = t_enc["kv"][local_i, kv_offset:].detach().clone()

        # Bit-exact self-patch identity checks on every batch.
        sp = inf.check_self_patch_identity(model, n_enc, ce_bridge)
        all_self_patch[str(start)] = sp

        donor_rel = donor_ids - start
        n10 = n_enc["states"][10]
        n14 = n_enc["states"][14]
        n26 = n_enc["states"][26]

        arm_logits = {
            "T": t_enc["logits"],
            "N": n_enc["logits"],
        }
        # Depth 10 reference + primary arms.
        arm_logits["ORACLE-U"], _ = inf.run_residual_patch(
            model, n10, t_enc["states"][10][donor_rel, SLOT], 10
        )
        arm_logits["KV-ORACLE-U"], _ = inf.run_kv_patch(model, n10, t_enc["kv"][donor_rel], 10)
        arm_logits["RES-DIRECT"], _ = inf.run_residual_patch(
            model, n10, ev_res10_direct[own_idx], 10
        )
        arm_logits["RES-DIRECT-44"], _ = inf.run_residual_patch(
            model, n10, ev_res10_c44[own_idx], 10
        )
        arm_logits["RES-RECON"], _ = inf.run_residual_patch(
            model, n10, ev_res10_recon[own_idx], 10
        )
        arm_logits["KV-DIRECT-ROPE"], _ = inf.run_kv_patch(
            model, n10, ev_kv10_direct[own_idx], 10
        )
        arm_logits["KV-RECON"], _ = inf.run_kv_patch(model, n10, ev_kv10_recon[own_idx], 10)
        arm_logits["CE-BASELINE"] = inf.run_ce_baseline(model, n26, ce_bridge, ev_ce_sig[own_idx])

        # Wrong-donor swap controls for the 4 primary native arms.
        arm_logits["WRONG-RES-DIRECT"], _ = inf.run_residual_patch(
            model, n10, ev_res10_direct[wrong_idx], 10
        )
        arm_logits["WRONG-RES-RECON"], _ = inf.run_residual_patch(
            model, n10, ev_res10_recon[wrong_idx], 10
        )
        arm_logits["WRONG-KV-DIRECT-ROPE"], _ = inf.run_kv_patch(
            model, n10, ev_kv10_direct[wrong_idx], 10
        )
        arm_logits["WRONG-KV-RECON"], _ = inf.run_kv_patch(
            model, n10, ev_kv10_recon[wrong_idx], 10
        )

        # Secondary depth L = 14 (strictly descriptive).
        arm_logits["ORACLE-U-14"], _ = inf.run_residual_patch(
            model, n14, t_enc["states"][14][donor_rel, SLOT], 14
        )
        arm_logits["KV-ORACLE-U-14"], _ = inf.run_kv_patch(
            model, n14, t_enc["kv"][donor_rel, kv_offset:].contiguous(), 14
        )
        arm_logits["RES-DIRECT-14"], _ = inf.run_residual_patch(
            model, n14, ev_res14_direct[own_idx], 14
        )
        arm_logits["RES-DIRECT-44-14"], _ = inf.run_residual_patch(
            model, n14, ev_res14_c44[own_idx], 14
        )
        arm_logits["RES-RECON-14"], _ = inf.run_residual_patch(
            model, n14, ev_res14_recon[own_idx], 14
        )
        arm_logits["KV-DIRECT-ROPE-14"], _ = inf.run_kv_patch(
            model, n14, ev_kv14_direct[own_idx], 14
        )
        arm_logits["KV-RECON-14"], _ = inf.run_kv_patch(model, n14, ev_kv14_recon[own_idx], 14)

        require(set(arm_logits) == set(ALL_ARMS), "missing batch arm logits")
        batch_data = {}
        for arm in ALL_ARMS:
            scored = inf.score_logits(eval_panel, start, arm_logits[arm])
            batch_data.update({f"{arm}/{k}": v for k, v in scored.items()})

        stem = f"batch-{start}"
        npz_key = stem + ".npz"
        store(out, npz_key, batch_data)
        files[npz_key] = sha(out / npz_key)
        meta = {
            "start": start,
            "t_ids_sha": t_enc["ids_sha"],
            "n_ids_sha": n_enc["ids_sha"],
            "t_logits_sha": t_enc["logits_sha"],
            "n_logits_sha": n_enc["logits_sha"],
            "self_patch": sp,
        }
        files[stem + ".json"] = atomic(out / (stem + ".json"), meta)
        log.event("eval_batch", "saved", start=start, seconds=sec_t + sec_n, sha256=files[npz_key])

    # 5. Compute and archive activation fidelity vs T slot 44 across all 120 eval donors.
    require(len(t_res10_by_donor) == len(donor_keys), "incomplete donor fidelity coverage")
    t_res10 = torch.stack([t_res10_by_donor[d] for d in donor_keys], dim=0)
    t_res14 = torch.stack([t_res14_by_donor[d] for d in donor_keys], dim=0)
    t_kv10 = torch.stack([t_kv10_by_donor[d] for d in donor_keys], dim=0)
    t_kv14 = torch.stack([t_kv14_by_donor[d] for d in donor_keys], dim=0)

    fidelity_specs = {
        "RES-DIRECT": (ev_res10_direct, t_res10),
        "RES-DIRECT-44": (ev_res10_c44, t_res10),
        "RES-RECON": (ev_res10_recon, t_res10),
        "KV-DIRECT-ROPE": (ev_kv10_direct, t_kv10),
        "KV-RECON": (ev_kv10_recon, t_kv10),
        "RES-DIRECT-14": (ev_res14_direct, t_res14),
        "RES-DIRECT-44-14": (ev_res14_c44, t_res14),
        "RES-RECON-14": (ev_res14_recon, t_res14),
        "KV-DIRECT-ROPE-14": (ev_kv14_direct, t_kv14),
        "KV-RECON-14": (ev_kv14_recon, t_kv14),
    }
    fidelity_summary = {}
    fidelity_arrays = {"donors": np.asarray(donor_keys, dtype=np.int64)}
    for name, (pred, target) in fidelity_specs.items():
        summary, cos_arr, rel_arr = inf.fidelity_summary(pred, target)
        fidelity_summary[name] = summary
        fidelity_arrays[f"{name}/cos"] = cos_arr
        fidelity_arrays[f"{name}/rel_l2"] = rel_arr

    store(out, "fidelity.npz", fidelity_arrays)
    files["fidelity.npz"] = sha(out / "fidelity.npz")
    files["fidelity.json"] = atomic(out / "fidelity.json", fidelity_summary)

    # 6. Independent reload-from-disk recount and repeatability check.
    verify(out, files)
    index = draws(n_draws)
    reloaded, self_patch_summary = collect(out, eval_panel)
    reloaded_fidelity = json.loads((out / "fidelity.json").read_text())
    require(reloaded_fidelity == fidelity_summary, "fidelity reload drift")
    result = recount(
        eval_panel,
        reloaded,
        index,
        audit=panel["audit"],
        self_patch_identity=self_patch_summary,
        fidelity=reloaded_fidelity,
    )
    reloaded2, sp2 = collect(out, eval_panel)
    require(
        sp2 == self_patch_summary
        and result
        == recount(
            eval_panel,
            reloaded2,
            index,
            audit=panel["audit"],
            self_patch_identity=sp2,
            fidelity=reloaded_fidelity,
        ),
        "recount repeatability drift",
    )
    result["fits"] = fits
    return result
