"""Two-phase Step 3c execution: pre-patch T/N copy screen seal first, then multi-slot patching & recount."""

import json
from functools import partial
from time import monotonic

import torch

from ..bench import require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_slot_patch.experiment import read
from . import inference as inf
from .metrics import decide, draws, recount_full, screen_text
from .protocol import ALL_ARMS, CLUSTER_COUNTS, DEPTH, PATCH_ARMS


def collect(out, panel, patched):
    """Reload scored arrays and self-patch receipts strictly from disk."""
    arms = ALL_ARMS if patched else ("T", "N")
    out_data = {arm: {} for arm in arms}
    sp_batches = {}
    for batch in panel["batches"]:
        bid = batch["id"]
        t_data, t_meta = read(out, f"text-{bid}")
        require(t_meta.get("id") == bid, f"text receipt {bid}")
        for arm in ("T", "N"):
            out_data[arm][bid] = {
                k.split("/", 1)[1]: v for k, v in t_data.items() if k.startswith(arm + "/")
            }
        if patched:
            p_data, p_meta = read(out, f"patch-{bid}")
            require(
                p_meta.get("id") == bid
                and p_meta["t_logits_sha"] == t_meta["t_logits_sha"]
                and p_meta["n_logits_sha"] == t_meta["n_logits_sha"]
                and p_meta["self_patch"]["passed"] is True,
                f"patch receipt {bid}",
            )
            sp_batches[bid] = p_meta["self_patch"]
            for arm in PATCH_ARMS:
                out_data[arm][bid] = {
                    k.split("/", 1)[1]: v for k, v in p_data.items() if k.startswith(arm + "/")
                }
    sp_summary = (
        {
            "all_passed": all(v["passed"] for v in sp_batches.values()),
            "batches_checked": len(sp_batches),
        }
        if patched
        else None
    )
    return out_data, sp_summary


def run(
    model,
    panel,
    recon_path,
    out,
    log,
    deadline,
    files,
    *,
    strict_pin=True,
    n_draws=200000,
):
    device = model.device
    index72 = draws(CLUSTER_COUNTS["k4"], n_draws)

    # Phase 1: Text screen (T & N) across all batches — sealed BEFORE any patching!
    for batch in panel["batches"]:
        require(monotonic() < deadline, f"text deadline {batch['id']}")
        bid = batch["id"]
        cand = panel["candidates"][batch["cand_key"]]
        rows = batch["rows"]
        t_enc, sec_t = log.measure(
            "text_T", partial(inf.encode_batch, model, [r["true"] for r in rows]), batch=bid
        )
        n_enc, sec_n = log.measure(
            "text_N", partial(inf.encode_batch, model, [r["neutral"] for r in rows]), batch=bid
        )
        t_scores = inf.score_batch(batch, t_enc["logits"], cand)
        n_scores = inf.score_batch(batch, n_enc["logits"], cand)
        data = {f"T/{k}": v for k, v in t_scores.items()}
        data.update({f"N/{k}": v for k, v in n_scores.items()})
        stem = f"text-{bid}"
        store(out, stem + ".npz", data)
        files[stem + ".npz"] = sha(out / (stem + ".npz"))
        meta = {
            "id": bid,
            "block": batch["block"],
            "k": batch["k"],
            "task": batch["task"],
            "t_ids_sha": t_enc["ids_sha"],
            "n_ids_sha": n_enc["ids_sha"],
            "t_logits_sha": t_enc["logits_sha"],
            "n_logits_sha": n_enc["logits_sha"],
        }
        files[stem + ".json"] = atomic(out / (stem + ".json"), meta)
        log.event("text", "saved", batch=bid, seconds=sec_t + sec_n, sha256=files[stem + ".npz"])

    verify(out, files)
    text_reloaded, _ = collect(out, panel, patched=False)
    screen = screen_text(panel, text_reloaded, index72)
    files["screen.json"] = atomic(out / "screen.json", {"files": files.copy(), "screen": screen})
    log.event("text", "sealed", sha256=files["screen.json"], passed=screen["passed"], missed=screen["missed"])

    if not screen["passed"]:
        verify(out, files)
        return dict(
            **decide(screen, {}, {}),
            screen=screen,
            preconditions={},
            primary_gates={},
            k4_copy={},
            k2_copy={},
            k8_copy={},
            descriptive_semantics={},
            differences={},
        )

    # Phase 2: Load pinned Step 2 RES-RECON weights, extract short donors, and run multi-slot patching.
    recon_mod, recon_meta = inf.load_pinned_recon(recon_path, model, strict_pin=strict_pin)
    recon_meta["pin_verified"] = True

    donor_keys = sorted(panel["short_donors"])
    donor_to_idx = {k: i for i, k in enumerate(donor_keys)}
    donor_ids = [panel["short_donors"][k]["ids"] for k in donor_keys]
    raw_donors, sec = log.measure(
        "extract_donors", partial(inf.extract_short_donors, model, donor_ids)
    )
    with torch.no_grad():
        recon_donors = recon_mod(raw_donors).bfloat16().contiguous()
    log.event("extract_donors", "done", count=len(donor_keys), seconds=sec)

    for batch in panel["batches"]:
        require(monotonic() < deadline, f"patch deadline {batch['id']}")
        bid = batch["id"]
        cand = panel["candidates"][batch["cand_key"]]
        rows = batch["rows"]
        spos = batch["slot_positions"]
        _, prior_meta = read(out, f"text-{bid}")

        t_enc = inf.encode_batch(model, [r["true"] for r in rows])
        n_enc = inf.encode_batch(model, [r["neutral"] for r in rows])
        require(
            t_enc["logits_sha"] == prior_meta["t_logits_sha"]
            and n_enc["logits_sha"] == prior_meta["n_logits_sha"],
            f"text replay drift {bid}",
        )

        sp = inf.check_self_patch_identity(model, n_enc["h"], n_enc["logits"], spos, depth=DEPTH)

        pos_idx = torch.as_tensor(spos, dtype=torch.long, device=device)
        oracle_slots = t_enc["h"][:, pos_idx, :].detach().clone()

        own_idx = torch.as_tensor(
            [[donor_to_idx[dk] for dk in r["donor_keys"]] for r in rows],
            dtype=torch.long,
            device=device,
        )
        wrong_idx = torch.as_tensor(
            [[donor_to_idx[wk] for wk in r["wrong_keys"]] for r in rows],
            dtype=torch.long,
            device=device,
        )

        arm_logits = {}
        arm_logits["ORACLE-U"], _ = inf.run_multi_slot_patch(model, n_enc["h"], oracle_slots, spos)
        arm_logits["RES-DIRECT"], _ = inf.run_multi_slot_patch(
            model, n_enc["h"], raw_donors[own_idx], spos
        )
        arm_logits["RES-RECON-FROZEN"], _ = inf.run_multi_slot_patch(
            model, n_enc["h"], recon_donors[own_idx], spos
        )
        arm_logits["WRONG-RES-DIRECT"], _ = inf.run_multi_slot_patch(
            model, n_enc["h"], raw_donors[wrong_idx], spos
        )
        arm_logits["WRONG-RES-RECON-FROZEN"], _ = inf.run_multi_slot_patch(
            model, n_enc["h"], recon_donors[wrong_idx], spos
        )

        patch_data = {}
        for arm in PATCH_ARMS:
            scored = inf.score_batch(batch, arm_logits[arm], cand)
            patch_data.update({f"{arm}/{k}": v for k, v in scored.items()})

        stem = f"patch-{bid}"
        store(out, stem + ".npz", patch_data)
        files[stem + ".npz"] = sha(out / (stem + ".npz"))
        p_meta = {
            "id": bid,
            "t_logits_sha": t_enc["logits_sha"],
            "n_logits_sha": n_enc["logits_sha"],
            "self_patch": sp,
        }
        files[stem + ".json"] = atomic(out / (stem + ".json"), p_meta)
        log.event("patch", "saved", batch=bid, sha256=files[stem + ".npz"])

    verify(out, files)
    saved_screen = json.loads((out / "screen.json").read_text())
    verify(out, saved_screen["files"])
    require(saved_screen["screen"] == screen, "screen replay drift")

    reloaded, sp_summary = collect(out, panel, patched=True)
    result = recount_full(
        panel,
        reloaded,
        index72,
        screen=screen,
        recon_meta=recon_meta,
        self_patch_identity=sp_summary,
    )
    reloaded2, sp2 = collect(out, panel, patched=True)
    require(
        sp2 == sp_summary
        and result
        == recount_full(
            panel,
            reloaded2,
            index72,
            screen=screen,
            recon_meta=recon_meta,
            self_patch_identity=sp2,
        ),
        "recount repeatability drift",
    )
    return result
