"""Staged Step 4b execution: Stage 1A pure-text seal, Stage 1B decoy seal, pre-scoring nulls, and K/V workspace."""

import json
from functools import partial
from time import monotonic

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..bench import require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_latent_foldback.inference import encode_h2_batch
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same, sha_tensor
from . import inference as inf
from .metrics import (
    check_structural_null,
    decide,
    draws,
    intervals,
    recount_full,
    screen_stage1a,
    screen_stage1b,
)
from .protocol import (
    BATCH_SIZE,
    IN_DEPTH,
    N_CLUSTERS,
    SHORT_SLOT,
)


def _combine(parts):
    require(len(parts) > 0 and all(p.keys() == parts[0].keys() for p in parts), "combine drift")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def collect_stage1(out, *, include_decoy=True):
    """Reload Stage 1A (and optionally Stage 1B) scored arrays strictly from disk."""
    h1_data, h1_meta = read(out, "text-h1")
    c2_data, c2_meta = read(out, "arm-TEXT-CHAIN-2TURN")
    cm_data, cm_meta = read(out, "arm-TEXT-CHAIN-MASKED-1B")
    tn_data, tn_meta = read(out, "arm-TEXT-NULL-CHECK")
    out_d = {
        "TEXT-H1": h1_data,
        "TEXT-CHAIN-2TURN": c2_data,
        "TEXT-CHAIN-MASKED-1B": cm_data,
        "TEXT-NULL-CHECK": tn_data,
        "meta": {
            "h1": h1_meta,
            "TEXT-CHAIN-2TURN": c2_meta,
            "TEXT-CHAIN-MASKED-1B": cm_meta,
            "TEXT-NULL-CHECK": tn_meta,
        },
    }
    if include_decoy:
        cd_data, cd_meta = read(out, "arm-TEXT-CHAIN-DECOY")
        out_d["TEXT-CHAIN-DECOY"] = cd_data
        out_d["meta"]["TEXT-CHAIN-DECOY"] = cd_meta
    return out_d


def collect_arms(out, arm_names):
    """Reload executed Turn-2 arm archives strictly from disk."""
    data = {}
    meta = {}
    for name in arm_names:
        d, m = read(out, f"arm-{name}")
        require(m.get("name") == name, f"arm receipt drift {name}")
        data[name] = d
        meta[name] = m
    return data, meta


def _splice_decoy_plus_mhat(decoy_kv, text_mhat_kv, *, suffix_start, bank_ids_120):
    """Build length-(L_1+1) spliced KV: [KV_decoy(0..suffix_start), KV_text_mhat(suffix_start..L_1+1)]."""
    n_layers = len(decoy_kv["k"])
    b_idx = torch.as_tensor(bank_ids_120, dtype=torch.long)
    k_out, v_out = [], []
    for l_idx in range(n_layers):
        dk = decoy_kv["k"][l_idx][b_idx][:, :, :suffix_start, :]
        dv = decoy_kv["v"][l_idx][b_idx][:, :, :suffix_start, :]
        tk = text_mhat_kv["k"][l_idx][:, :, suffix_start:, :]
        tv = text_mhat_kv["v"][l_idx][:, :, suffix_start:, :]
        k_out.append(torch.cat((dk, tk), dim=2).contiguous())
        v_out.append(torch.cat((dv, tv), dim=2).contiguous())
    return {"k": k_out, "v": v_out}


def _system_reference(model, sys_ids, width, count, *, in_depth):
    """Match the source batch, tail batch and prefix width without any query or bank."""
    require(0 < len(sys_ids) <= width and count > 0, "invalid system reference shape")
    # Only the causal system segment is retained. The suffix is constant padding.
    row = list(sys_ids) + [sys_ids[-1]] * (width - len(sys_ids))
    kv = inf.extract_prefix_kv(
        model, [row] * count, in_depth=in_depth, chunk_size=BATCH_SIZE
    )
    return inf.slice_kv(kv, range(len(sys_ids)))


def _eval_turn2_arm(
    model,
    panel,
    kv_bundle,
    *,
    name,
    idx_key,
    turn2_start_pos,
    gold_key="gold",
    expected_noncarrier_fn=None,
    noncarrier_len=0,
    check_opposing_equal=False,
    swap_base_logits=None,
    carrier_hashes=None,
    carrier_slice=None,
    chain_invalid=None,
    deadline=None,
):
    """Run all 960 Turn-2 rows in batches of 64 against fresh K/V caches with full provenance checks."""
    h2_rows = panel["h2_rows"]
    cands = panel["candidates"]
    parts = []
    batch_receipts = []
    batch_logits = []
    opposing_equal_all = True
    swap_exact_all = True
    reuse_ok = True
    prov_ok = True
    n_layers = len(kv_bundle["k"])

    for b_idx, start in enumerate(range(0, len(h2_rows), BATCH_SIZE)):
        if deadline is not None:
            require(monotonic() < deadline, f"deadline during {name} start={start}")
        chunk = h2_rows[start : start + BATCH_SIZE]
        idxs = [r[idx_key] for r in chunk]
        idx_t = torch.as_tensor(idxs, dtype=torch.long)
        pk = [kv_bundle["k"][l][idx_t] for l in range(n_layers)]
        pv = [kv_bundle["v"][l][idx_t] for l in range(n_layers)]
        t2_ids = [r["turn2"] for r in chunk]

        if carrier_hashes is not None and carrier_slice is not None:
            cs, ce = carrier_slice
            sub = {"k": [k[:, :, cs:ce, :] for k in pk], "v": [v[:, :, cs:ce, :] for v in pv]}
            got_h = inf.hash_kv_bundle(sub)["per_row_sha256"]
            exp_h = carrier_hashes["per_row_sha256"]
            for local_i, row_id in enumerate(idxs):
                if got_h[local_i] != exp_h[row_id]:
                    reuse_ok = False

        exp_nc = expected_noncarrier_fn(chunk) if expected_noncarrier_fn is not None else None
        logits, rcpt = inf.run_turn2_with_kv(
            model,
            pk,
            pv,
            t2_ids,
            turn2_start_pos=turn2_start_pos,
            expected_noncarrier=exp_nc,
            noncarrier_len=noncarrier_len,
        )
        if not rcpt["provenance_verified"]:
            prov_ok = False

        opp_local = torch.arange(len(chunk), dtype=torch.long, device=logits.device) ^ 2
        if check_opposing_equal and not same(logits, logits[opp_local]):
            opposing_equal_all = False
        if swap_base_logits is not None and not same(logits, swap_base_logits[b_idx][opp_local]):
            swap_exact_all = False

        scored = inf.score_h2_rows(chunk, logits, cands, gold_key=gold_key)
        parts.append(scored)
        batch_receipts.append({"start": start, **rcpt})
        batch_logits.append(logits.detach())

    combined = _combine(parts)
    if chain_invalid is not None:
        combined["chain_invalid"] = np.asarray(chain_invalid, dtype=bool)

    meta = {
        "name": name,
        "rows": len(h2_rows),
        "idx_key": idx_key,
        "gold_key": gold_key,
        "turn2_start_pos": int(turn2_start_pos),
        "noncarrier_len": int(noncarrier_len),
        "provenance_verified": bool(prov_ok),
        "batches": batch_receipts,
    }
    if check_opposing_equal:
        meta["opposing_logits_equal"] = bool(opposing_equal_all)
    if swap_base_logits is not None:
        meta["swap_tensor_exact"] = bool(swap_exact_all)
    if carrier_hashes is not None:
        meta["carrier_reuse"] = {
            "verified": bool(reuse_ok),
            "unique_carriers": carrier_hashes["count"],
            "aggregate_sha256": carrier_hashes["aggregate_sha256"],
        }
    return combined, meta, batch_logits


def _save_arm(out, files, name, data, meta):
    stem = f"arm-{name}"
    store(out, stem + ".npz", data)
    files[stem + ".npz"] = sha(out / (stem + ".npz"))
    files[stem + ".json"] = atomic(out / (stem + ".json"), meta)


def _empty_result(verdict, screen1a, screen1b=None, integrity=None, recon_meta=None):
    return {
        **verdict,
        "effective_n": N_CLUSTERS,
        "screen_stage1a": screen1a,
        "screen_stage1b": screen1b or {},
        "preconditions": {},
        "kv_oracle_token": {},
        "primary_outcomes": {},
        "primary_gates": {},
        "swap_donor": {},
        "perm_h1": {},
        "decoy_leakage": {},
        "paired_vs_ceiling": {},
        "conditional_on_h1_correct": {},
        "recomp_probes": {},
        "diagnostics": {},
        "hop1_readout": {},
        "integrity": integrity or {},
        "recon_meta": recon_meta or {},
    }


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
    short_slot=SHORT_SLOT,
):
    device = model.device
    index15 = draws(N_CLUSTERS, n_draws)
    spans = panel["spans"]
    sys_len = spans["sys"][1]
    suffix_start = spans["suffix"][0]
    h1_width = spans["h1_width"]
    colon_pos = spans["colon"]
    h1_slots = spans["slot_positions"]
    single_colon = spans["single_colon"]
    single_t2_start = spans["single_turn2_start"]
    t2_start_latent = spans["turn2_start_latent"]
    t2_start_text = spans["turn2_start_text"]

    # =========================================================================
    # STAGE 1A: Pure-text screen & K/V replay identity (BEFORE any block-10 patch)
    # =========================================================================
    require(monotonic() < deadline, "stage1a deadline")
    # Match the producing extraction, not the subsequent 960-row receiver batches.
    sys_refs = {}

    def _exp_sys(width, idx_key="h1_id"):
        count = len(panel["banks" if idx_key == "bank_id" else "h1_rows"])
        key = f"{count}x{width}"
        if key not in sys_refs:
            sys_refs[key] = _system_reference(
                model, panel["sys_ids"], width, count, in_depth=in_depth
            )
        ref = sys_refs[key]

        def expected(chunk):
            rows = torch.as_tensor([r[idx_key] for r in chunk], dtype=torch.long)
            return tuple([t.index_select(0, rows) for t in ref[k]] for k in ("k", "v"))

        return expected

    h1_true_ids = [r["true"] for r in panel["h1_rows"]]
    h1_logits, sec_h1 = log.measure(
        "text_h1", partial(inf.run_direct_full_forward, model, h1_true_ids)
    )
    text_h1_scores = inf.score_h1_rows(
        panel["h1_rows"], h1_logits, panel["candidates"]["copy"]
    )
    store(out, "text-h1.npz", text_h1_scores)
    files["text-h1.npz"] = sha(out / "text-h1.npz")
    files["text-h1.json"] = atomic(
        out / "text-h1.json",
        {
            "name": "TEXT-H1",
            "count": len(panel["h1_rows"]),
            "logits_sha": sha_tensor(h1_logits),
            "seconds": sec_h1,
        },
    )

    # Append greedy decoded m_hat to full TEXT-H1 context (length L_1 + 1).
    full_h1_plus_mhat = []
    h1_misses = []
    for h1_id, h1 in enumerate(panel["h1_rows"]):
        pred_tok = int(text_h1_scores["top"][h1_id])
        if pred_tok == h1["gold"]:
            decoded = tok.decode([pred_tok])
            require(decoded == " " + h1["word"], f"TEXT-H1 decode mismatch {h1['word']!r}")
        else:
            h1_misses.append(
                {
                    "h1_id": h1_id,
                    "word": h1["word"],
                    "gold": h1["gold"],
                    "pred": pred_tok,
                    "decoded": tok.decode([pred_tok]),
                }
            )
        full_h1_plus_mhat.append(h1["true"] + [pred_tok])

    # Any H1 miss is scored as a failed chain row (never dropped or substituted, #4810).
    h1_miss_ids = {m["h1_id"] for m in h1_misses}
    chain_invalid = np.asarray(
        [r["h1_id"] in h1_miss_ids for r in panel["h2_rows"]], dtype=bool
    )

    # Enforce equal-shape gates and retain unequal-width diagnostics (#4835).
    replay_rows = [
        full_h1_plus_mhat[r["h1_id"]] + r["turn2"] for r in panel["h2_rows"][:BATCH_SIZE]
    ]
    keep_1b_text = [*range(sys_len), colon_pos, h1_width]
    replay_check, sec_rep = log.measure(
        "kv_replay_check",
        partial(
            inf.check_kv_replay_identities,
            model,
            replay_rows,
            h1_width + 1,
            keep_1b_text,
            in_depth=in_depth,
        ),
    )
    log.event("kv_replay_check", "done", seconds=sec_rep, **replay_check)

    require(replay_check["passed"], "K/V replay integrity failure before Turn 2 scoring")

    # Extract full TEXT-H1 + m_hat K/V once, then slice for TEXT-CHAIN-MASKED-1B (#4811).
    kv_text_mhat = inf.extract_prefix_kv(model, full_h1_plus_mhat, in_depth=in_depth)
    d_2t, m_2t, _ = _eval_turn2_arm(
        model,
        panel,
        kv_text_mhat,
        name="TEXT-CHAIN-2TURN",
        idx_key="h1_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=_exp_sys(t2_start_text),
        noncarrier_len=sys_len,
        chain_invalid=chain_invalid,
        deadline=deadline,
    )
    _save_arm(out, files, "TEXT-CHAIN-2TURN", d_2t, m_2t)

    kv_text_masked_1b = inf.slice_kv(kv_text_mhat, keep_1b_text)
    d_m1, m_m1, _ = _eval_turn2_arm(
        model,
        panel,
        kv_text_masked_1b,
        name="TEXT-CHAIN-MASKED-1B",
        idx_key="h1_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=_exp_sys(t2_start_text),
        noncarrier_len=sys_len,
        chain_invalid=chain_invalid,
        deadline=deadline,
    )
    _save_arm(out, files, "TEXT-CHAIN-MASKED-1B", d_m1, m_m1)

    # Stage 1A structural text null: one query-free TEXT-H1 per bank + shared greedy continuation,
    # identical opposing receivers, actual logits compared before any failure mask (#4818).
    noq_true_rows = [b["noq_true"] for b in panel["banks"]]
    noq_h1_logits = inf.run_direct_full_forward(model, noq_true_rows)
    noq_shared_tok = noq_h1_logits.argmax(dim=1).tolist()
    noq_true_plus_cont = [row + [int(tok_id)] for row, tok_id in zip(noq_true_rows, noq_shared_tok, strict=True)]
    kv_text_noq = inf.extract_prefix_kv(model, noq_true_plus_cont, in_depth=in_depth)
    d_tn, m_tn, _ = _eval_turn2_arm(
        model,
        panel,
        kv_text_noq,
        name="TEXT-NULL-CHECK",
        idx_key="bank_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=_exp_sys(t2_start_text, "bank_id"),
        noncarrier_len=sys_len,
        check_opposing_equal=True,
        deadline=deadline,
    )
    m_tn["shared_continuation_tokens"] = [int(t) for t in noq_shared_tok]
    _save_arm(out, files, "TEXT-NULL-CHECK", d_tn, m_tn)

    verify(out, files)
    s1a_reload = collect_stage1(out, include_decoy=False)
    screen1a = screen_stage1a(
        panel,
        s1a_reload["TEXT-H1"],
        s1a_reload["TEXT-CHAIN-2TURN"],
        s1a_reload["TEXT-CHAIN-MASKED-1B"],
        s1a_reload["TEXT-NULL-CHECK"],
        s1a_reload["meta"]["TEXT-NULL-CHECK"],
        replay_check,
        index15,
    )
    files["screen-text.json"] = atomic(
        out / "screen-text.json",
        {"files": files.copy(), "screen": screen1a, "h1_misses": h1_misses},
    )
    log.event(
        "stage1a",
        "sealed",
        sha256=files["screen-text.json"],
        integrity_passed=screen1a["integrity_passed"],
        passed=screen1a["passed"],
        missed=screen1a["missed"],
    )

    if not screen1a["integrity_passed"] or not screen1a["passed"]:
        verify(out, files)
        verdict = decide(screen1a, None, {}, {})
        return _empty_result(verdict, screen1a)

    # =========================================================================
    # STAGE 1B: Pinned Step-2 adapter, independent KV_decoy_ref, TEXT-CHAIN-DECOY
    # =========================================================================
    require(monotonic() < deadline, "stage1b deadline")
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

    # Hop-1 4-slot N-into-N self-patch identity check across all 120 neutral prompts.
    h1_neutral_ids = [r["neutral"] for r in panel["h1_rows"]]
    h1_sp_batches = []
    for start in range(0, len(h1_neutral_ids), BATCH_SIZE):
        enc = encode_h2_batch(model, h1_neutral_ids[start : start + BATCH_SIZE], depth=in_depth)
        sp = inf.check_h1_self_patch(model, enc["h"], enc["logits"], h1_slots, depth=in_depth)
        h1_sp_batches.append({"start": start, **sp})
    self_patch_h1 = {
        "all_passed": all(x["passed"] for x in h1_sp_batches),
        "batches_checked": len(h1_sp_batches),
        "batches": h1_sp_batches,
    }

    # Independently construct KV_decoy_ref(b) for all 30 banks (Record 799, donor 799, Slot unknown.).
    decoy_slot_idx = torch.as_tensor(
        [[donor_to_idx[dk] for dk in b["decoy_donor_keys"]] for b in panel["banks"]],
        dtype=torch.long,
        device=device,
    )
    kv_decoy_ref, sec_dec = log.measure(
        "extract_decoy_ref",
        partial(
            inf.extract_prefix_kv,
            model,
            [b["decoy_neutral"] for b in panel["banks"]],
            in_depth=in_depth,
            donor_slots=recon_donors[decoy_slot_idx],
            slot_positions=h1_slots,
            return_colon_hidden=False,
        ),
    )
    log.event("extract_decoy_ref", "done", banks=len(panel["banks"]), seconds=sec_dec)

    def _exp_decoy_pre_suffix(chunk):
        b_idx = torch.as_tensor([r["bank_id"] for r in chunk], dtype=torch.long)
        return (
            [k[b_idx][:, :, :suffix_start, :] for k in kv_decoy_ref["k"]],
            [v[b_idx][:, :, :suffix_start, :] for v in kv_decoy_ref["v"]],
        )

    bank_ids_120 = [r["bank_id"] for r in panel["h1_rows"]]
    kv_text_decoy = _splice_decoy_plus_mhat(
        kv_decoy_ref, kv_text_mhat, suffix_start=suffix_start, bank_ids_120=bank_ids_120
    )
    d_dec, m_dec, _ = _eval_turn2_arm(
        model,
        panel,
        kv_text_decoy,
        name="TEXT-CHAIN-DECOY",
        idx_key="h1_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
        chain_invalid=chain_invalid,
        deadline=deadline,
    )
    _save_arm(out, files, "TEXT-CHAIN-DECOY", d_dec, m_dec)

    verify(out, files)
    s1b_reload = collect_stage1(out, include_decoy=True)
    screen1b = screen_stage1b(
        panel,
        s1b_reload["TEXT-CHAIN-DECOY"],
        s1b_reload["meta"]["TEXT-CHAIN-DECOY"],
        self_patch_h1,
        recon_meta,
        index15,
        strict_pin=strict_pin,
    )
    files["screen-decoy.json"] = atomic(
        out / "screen-decoy.json",
        {"files": files.copy(), "screen": screen1b},
    )
    log.event(
        "stage1b",
        "sealed",
        sha256=files["screen-decoy.json"],
        integrity_passed=screen1b["integrity_passed"],
        passed=screen1b["passed"],
        missed=screen1b["missed"],
    )

    if not screen1b["integrity_passed"] or not screen1b["passed"]:
        verify(out, files)
        verdict = decide(screen1a, screen1b, {}, {})
        return _empty_result(verdict, screen1a, screen1b, recon_meta=recon_meta)

    # =========================================================================
    # STAGE 2 & 3: Latent Hop-1 K/V extraction (ZERO lm_head!), nulls, primary & diagnostics
    # =========================================================================
    require(monotonic() < deadline, "stage2_extract deadline")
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
    bank_slot_idx = torch.as_tensor(
        [[donor_to_idx[dk] for dk in b["donor_keys"]] for b in panel["banks"]],
        dtype=torch.long,
        device=device,
    )

    # All extract_prefix_kv calls NEVER invoke model.lm_head!
    kv_lat_orig = inf.extract_prefix_kv(
        model,
        h1_neutral_ids,
        in_depth=in_depth,
        donor_slots=recon_donors[eval_slot_idx],
        slot_positions=h1_slots,
        return_colon_hidden=True,
    )
    kv_lat_perm = inf.extract_prefix_kv(
        model,
        h1_neutral_ids,
        in_depth=in_depth,
        donor_slots=recon_donors[eval_perm_slot_idx],
        slot_positions=h1_slots,
        return_colon_hidden=True,
    )
    kv_lat_noq = inf.extract_prefix_kv(
        model,
        [b["noq_neutral"] for b in panel["banks"]],
        in_depth=in_depth,
        donor_slots=recon_donors[bank_slot_idx],
        slot_positions=h1_slots,
        return_colon_hidden=False,
    )
    # Query-only carrier built over all-unknown slots (zero short-record patching!).
    kv_q_only = inf.extract_prefix_kv(
        model, h1_neutral_ids, in_depth=in_depth, return_colon_hidden=False
    )
    # KV-ORACLE-TOKEN: intact LATENT-H1 prefix + literal gold token appended at position L_1!
    kv_oracle_token = inf.extract_prefix_kv(
        model,
        [r["neutral"] + [r["gold"]] for r in panel["h1_rows"]],
        in_depth=in_depth,
        donor_slots=recon_donors[eval_slot_idx],
        slot_positions=h1_slots,
        return_colon_hidden=False,
    )
    kv_text_orig = inf.extract_prefix_kv(model, h1_true_ids, in_depth=in_depth)
    kv_single = inf.extract_prefix_kv(
        model, [r["true"] for r in panel["single_rows"]], in_depth=in_depth
    )

    executed_arms = []

    def _run_and_save(name, kv_b, **kwargs):
        d, m, bl = _eval_turn2_arm(model, panel, kv_b, name=name, deadline=deadline, **kwargs)
        _save_arm(out, files, name, d, m)
        executed_arms.append(name)
        return d, m, bl

    # 1. Pre-scoring structural 0/240 nulls THROUGH EACH PRIMARY SPLICE (#4809)!
    null_interval = intervals(index15)

    def _null_stop(name):
        data, meta = read(out, "arm-" + name)
        check = check_structural_null(panel, data, meta, null_interval)
        log.event(name, "checked", **check)
        if check["passed"]:
            return None
        verify(out, files)
        pre = {name: check}
        result = _empty_result(
            decide(screen1a, screen1b, pre, {}), screen1a, screen1b, recon_meta=recon_meta
        )
        result["preconditions"] = pre
        return result

    keep_1b = [*range(sys_len), colon_pos]
    kv_null_1b = inf.slice_kv(kv_lat_noq, keep_1b)
    _run_and_save(
        "KV-NULL-1B",
        kv_null_1b,
        idx_key="bank_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_sys(h1_width, "bank_id"),
        noncarrier_len=sys_len,
        check_opposing_equal=True,
    )
    if (stop := _null_stop("KV-NULL-1B")) is not None:
        return stop

    kv_null_multi = inf.splice_kv(
        kv_decoy_ref, kv_lat_noq, carrier_start=suffix_start, carrier_end=h1_width
    )
    _run_and_save(
        "KV-NULL-MULTI",
        kv_null_multi,
        idx_key="bank_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
        check_opposing_equal=True,
    )

    if (stop := _null_stop("KV-NULL-MULTI")) is not None:
        return stop

    # 2. KV-ORACLE-TOKEN (Stage-2 precondition).
    _run_and_save(
        "KV-ORACLE-TOKEN",
        kv_oracle_token,
        idx_key="h1_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=_exp_sys(t2_start_text),
        noncarrier_len=sys_len,
    )

    # 3. Primary Arm 1: KV-ANSWER-1B + SWAP-DONOR + PERM-H1.
    kv_ans_1b = inf.slice_kv(kv_lat_orig, keep_1b)
    hashes_1b = inf.hash_kv_bundle(
        {"k": [k[:, :, sys_len:, :] for k in kv_ans_1b["k"]], "v": [v[:, :, sys_len:, :] for v in kv_ans_1b["v"]]}
    )
    _, _, bl_1b = _run_and_save(
        "KV-ANSWER-1B",
        kv_ans_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_sys(h1_width),
        noncarrier_len=sys_len,
        carrier_hashes=hashes_1b,
        carrier_slice=(sys_len, sys_len + 1),
    )
    _run_and_save(
        "SWAP-KV-ANSWER-1B",
        kv_ans_1b,
        idx_key="opp_h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_sys(h1_width, "opp_h1_id"),
        noncarrier_len=sys_len,
        swap_base_logits=bl_1b,
        carrier_hashes=hashes_1b,
        carrier_slice=(sys_len, sys_len + 1),
    )
    kv_perm_1b = inf.slice_kv(kv_lat_perm, keep_1b)
    _run_and_save(
        "PERM-KV-ANSWER-1B",
        kv_perm_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        gold_key="perm_gold",
        expected_noncarrier_fn=_exp_sys(h1_width),
        noncarrier_len=sys_len,
    )

    # 4. Primary Arm 2: KV-DECOY-MULTI + SWAP-DONOR + PERM-H1.
    b_idx_120 = torch.as_tensor(bank_ids_120, dtype=torch.long)
    kv_decoy_multi = inf.splice_kv(
        kv_decoy_ref,
        kv_lat_orig,
        carrier_start=suffix_start,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    hashes_multi = inf.hash_kv_bundle(
        {
            "k": [k[:, :, suffix_start:h1_width, :] for k in kv_decoy_multi["k"]],
            "v": [v[:, :, suffix_start:h1_width, :] for v in kv_decoy_multi["v"]],
        }
    )
    _, _, bl_multi = _run_and_save(
        "KV-DECOY-MULTI",
        kv_decoy_multi,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
        carrier_hashes=hashes_multi,
        carrier_slice=(suffix_start, h1_width),
    )
    _run_and_save(
        "SWAP-KV-DECOY-MULTI",
        kv_decoy_multi,
        idx_key="opp_h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
        swap_base_logits=bl_multi,
        carrier_hashes=hashes_multi,
        carrier_slice=(suffix_start, h1_width),
    )
    kv_perm_multi = inf.splice_kv(
        kv_decoy_ref,
        kv_lat_perm,
        carrier_start=suffix_start,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _run_and_save(
        "PERM-KV-DECOY-MULTI",
        kv_perm_multi,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        gold_key="perm_gold",
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
    )

    # 5. Mandatory paired recomputation probes (MULTI & 1B) + opposing-query swaps!
    kv_recomp_multi = inf.splice_kv(
        kv_lat_noq,
        kv_q_only,
        carrier_start=suffix_start,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _, _, bl_rm = _run_and_save(
        "KV-RECOMP-PROBE-MULTI",
        kv_recomp_multi,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
    )
    _run_and_save(
        "SWAP-RECOMP-MULTI",
        kv_recomp_multi,
        idx_key="opp_h1_id",
        turn2_start_pos=t2_start_latent,
        swap_base_logits=bl_rm,
    )
    kv_recomp_1b = inf.splice_kv(
        kv_lat_noq,
        kv_q_only,
        carrier_start=colon_pos,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _, _, bl_r1 = _run_and_save(
        "KV-RECOMP-PROBE-1B",
        kv_recomp_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
    )
    _run_and_save(
        "SWAP-RECOMP-1B",
        kv_recomp_1b,
        idx_key="opp_h1_id",
        turn2_start_pos=t2_start_latent,
        swap_base_logits=bl_r1,
    )

    # 6. Descriptive diagnostics.
    _run_and_save("KV-INTACT", kv_lat_orig, idx_key="h1_id", turn2_start_pos=t2_start_latent)
    kv_noq_same = inf.splice_kv(
        kv_lat_noq,
        kv_lat_orig,
        carrier_start=suffix_start,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _run_and_save("KV-NOQ-SAMEBANK", kv_noq_same, idx_key="h1_id", turn2_start_pos=t2_start_latent)
    kv_suffix_1b = inf.slice_kv(kv_lat_orig, [*range(sys_len), *range(suffix_start, h1_width)])
    _run_and_save(
        "KV-SUFFIX-1B",
        kv_suffix_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_sys(h1_width),
        noncarrier_len=sys_len,
    )
    kv_decoy_1b = inf.splice_kv(
        kv_decoy_ref,
        kv_lat_orig,
        carrier_start=colon_pos,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _run_and_save(
        "KV-DECOY-1B",
        kv_decoy_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
    )
    kv_nosys = inf.slice_kv(kv_lat_orig, [colon_pos])
    _run_and_save("KV-ANSWER-1B-NOSYS", kv_nosys, idx_key="h1_id", turn2_start_pos=t2_start_latent)

    kv_th1_1b = inf.slice_kv(kv_text_orig, keep_1b)
    _run_and_save(
        "KV-TEXTH1-ANSWER-1B",
        kv_th1_1b,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_sys(h1_width),
        noncarrier_len=sys_len,
    )
    kv_th1_dec = inf.splice_kv(
        kv_decoy_ref,
        kv_text_orig,
        carrier_start=suffix_start,
        carrier_end=h1_width,
        base_row_idx=b_idx_120,
    )
    _run_and_save(
        "KV-TEXTH1-DECOY-MULTI",
        kv_th1_dec,
        idx_key="h1_id",
        turn2_start_pos=t2_start_latent,
        expected_noncarrier_fn=_exp_decoy_pre_suffix,
        noncarrier_len=suffix_start,
    )
    kv_single_1b = inf.slice_kv(kv_single, [*range(sys_len), single_colon])
    _run_and_save(
        "KV-SINGLE-ANSWER-1B",
        kv_single_1b,
        idx_key="h1_id",
        turn2_start_pos=single_t2_start,
        expected_noncarrier_fn=_exp_sys(single_t2_start),
        noncarrier_len=sys_len,
    )

    # Save post-block-28 colon residuals to disk and seal BEFORE the offline readout (#4818)!
    colon_path = out / "colon-hidden.safetensors"
    save_file(
        {
            "orig": kv_lat_orig["colon_hidden"].contiguous(),
            "perm": kv_lat_perm["colon_hidden"].contiguous(),
        },
        str(colon_path),
    )
    files["colon-hidden.safetensors"] = sha(colon_path)

    integrity = {
        "kv_replay_identities": replay_check,
        "self_patch_h1": self_patch_h1,
        "sys_ref_sha256": {
            shape: inf.hash_kv_bundle(ref)["aggregate_sha256"]
            for shape, ref in sys_refs.items()
        },
        "decoy_ref_sha256": inf.hash_kv_bundle(kv_decoy_ref)["aggregate_sha256"],
        "carrier_1b_sha256": hashes_1b["aggregate_sha256"],
        "carrier_multi_sha256": hashes_multi["aggregate_sha256"],
        "colon_hidden_sha256": files["colon-hidden.safetensors"],
        "spans": spans,
        "executed_arms": executed_arms,
    }
    files["integrity.json"] = atomic(out / "integrity.json", integrity)
    log.event("kv_workspace", "sealed", arms=len(executed_arms), sha256=files["integrity.json"])

    # Post-seal offline Hop-1 colon logits readout reloaded from sealed colon-hidden.safetensors (#4807/#4818).
    saved_colon = load_file(str(colon_path), device="cpu")
    hop1_readout = {
        "colon_hidden_sha256": files["colon-hidden.safetensors"],
        "orig": inf.readout_colon_logits(
            model,
            saved_colon["orig"],
            panel["h1_rows"],
            panel["candidates"]["copy"],
            gold_key="gold",
        ),
        "perm": inf.readout_colon_logits(
            model,
            saved_colon["perm"],
            panel["h1_rows"],
            panel["candidates"]["copy"],
            gold_key="perm_gold",
        ),
    }
    files["hop1-readout.json"] = atomic(out / "hop1-readout.json", hop1_readout)
    log.event(
        "hop1_readout",
        "sealed",
        orig_hits=hop1_readout["orig"]["hits"],
        perm_hits=hop1_readout["perm"]["hits"],
    )

    # Full seal verification & reload-from-disk recount repeatability!
    verify(out, files)
    saved_1a = json.loads((out / "screen-text.json").read_text())
    saved_1b = json.loads((out / "screen-decoy.json").read_text())
    verify(out, saved_1a["files"])
    verify(out, saved_1b["files"])
    require(saved_1a["screen"] == screen1a and saved_1b["screen"] == screen1b, "screen replay drift")

    s1_rel = collect_stage1(out, include_decoy=True)
    arms_rel, meta_rel = collect_arms(out, executed_arms)
    result = recount_full(
        panel,
        s1_rel,
        arms_rel,
        meta_rel,
        index15,
        screen1a=screen1a,
        screen1b=screen1b,
        integrity=integrity,
        recon_meta=recon_meta,
        hop1_readout=hop1_readout,
        strict_pin=strict_pin,
    )
    s1_rel2 = collect_stage1(out, include_decoy=True)
    arms_rel2, meta_rel2 = collect_arms(out, executed_arms)
    require(
        result
        == recount_full(
            panel,
            s1_rel2,
            arms_rel2,
            meta_rel2,
            index15,
            screen1a=screen1a,
            screen1b=screen1b,
            integrity=integrity,
            recon_meta=recon_meta,
            hop1_readout=hop1_readout,
            strict_pin=strict_pin,
        ),
        "recount repeatability drift",
    )
    return result
