"""Step 4c execution: single-turn frozen K/V word-slot transplant with exact #4871/#4898/#4900 controls."""

from functools import partial
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import same, sha_tensor
from . import inference as inf
from .metrics import draws, recount_full
from .protocol import (
    ALL_ARMS,
    BATCH_SIZE,
    IN_DEPTH,
    N_BANKS,
    SHORT_SLOT,
)


def _combine(parts):
    require(len(parts) > 0 and all(p.keys() == parts[0].keys() for p in parts), "combine drift")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _assemble_slots(rows, donor_map, key_field):
    """Build [N, 4, d] BF16 block-10 short-record donor tensor for LATENT-H1 banks."""
    return torch.stack(
        [torch.stack([donor_map[k] for k in r[key_field]], dim=0) for r in rows], dim=0
    )


def _eval_h2_arm(
    model,
    h2_rows,
    candidates,
    *,
    name,
    rope_offset,
    prefix44_kv,
    prefix_idx_key,
    slot_kv,
    slot_hashes,
    slot_idx_key,
    gold_key="gold",
    is_transplant=True,
    check_opposing_pairs=None,
    compare_orig_logits=None,
    chain_invalid=None,
    deadline=None,
):
    """Run all 960 Hop-2 rows against fresh contiguous caches with byte-exact provenance & slot-hash checks."""
    parts = []
    batch_receipts = []
    all_logits = []
    prov_ok = True
    slot_ok = True
    noun_excluded = True
    n_layers = len(prefix44_kv["k"])
    noncarrier_len = int(prefix44_kv["k"][0].size(2))

    for start in range(0, len(h2_rows), BATCH_SIZE):
        if deadline is not None:
            require(monotonic() < deadline, f"deadline during {name} start={start}")
        chunk = h2_rows[start : start + BATCH_SIZE]
        p_idx = torch.as_tensor([r[prefix_idx_key] for r in chunk], dtype=torch.long)
        s_idx = torch.as_tensor([r[slot_idx_key] for r in chunk], dtype=torch.long)

        exp_nc = None
        exp_hashes = None
        if is_transplant:
            for r in chunk:
                for tok_id in (r["word_token"], r["perm_word_token"]):
                    if tok_id in r["neutral45"] or tok_id in r["suffix22"]:
                        noun_excluded = False
                        require(False, f"noun token leaked into transplant receiver row={r['row_idx']}")
            pk = [
                torch.cat(
                    (prefix44_kv["k"][l][p_idx], slot_kv["k"][l][s_idx]), dim=2
                ).contiguous()
                for l in range(n_layers)
            ]
            pv = [
                torch.cat(
                    (prefix44_kv["v"][l][p_idx], slot_kv["v"][l][s_idx]), dim=2
                ).contiguous()
                for l in range(n_layers)
            ]
            exp_nc = (
                [prefix44_kv["k"][l][p_idx] for l in range(n_layers)],
                [prefix44_kv["v"][l][p_idx] for l in range(n_layers)],
            )
            exp_hashes = [slot_hashes[r[slot_idx_key]] for r in chunk]
        else:
            pk = [prefix44_kv["k"][l][p_idx] for l in range(n_layers)]
            pv = [prefix44_kv["v"][l][p_idx] for l in range(n_layers)]

        suffix_rows = [r["suffix22"] for r in chunk]
        logits, rcpt = inf.run_suffix_with_kv(
            model,
            pk,
            pv,
            suffix_rows,
            rope_offset=rope_offset,
            expected_noncarrier=exp_nc,
            noncarrier_len=noncarrier_len if is_transplant else 0,
            expected_slot_hashes=exp_hashes,
        )
        if not rcpt["provenance_verified"]:
            prov_ok = False
        if not rcpt["slot_hash_verified"]:
            slot_ok = False
        parts.append(inf.score_h2_rows(chunk, logits, candidates, gold_key=gold_key))
        batch_receipts.append({"start": start, **rcpt})
        all_logits.append(logits.detach().cpu())

    combined = _combine(parts)
    if chain_invalid is not None:
        combined["chain_invalid"] = np.asarray(chain_invalid, dtype=bool)

    full_logits = torch.cat(all_logits, dim=0)
    meta = {
        "name": name,
        "rows": len(h2_rows),
        "rope_offset": int(rope_offset),
        "is_transplant": bool(is_transplant),
        "provenance_verified": bool(prov_ok),
        "slot_hash_verified": bool(slot_ok),
        "noun_id_excluded": bool(noun_excluded),
        "logits_sha": sha_tensor(full_logits),
        "batches": batch_receipts,
    }
    if check_opposing_pairs is not None:
        opp_eq = all(same(full_logits[a], full_logits[b]) for a, b in check_opposing_pairs)
        meta["opposing_logits_equal"] = bool(opp_eq)
        meta["opposing_pairs_checked"] = len(check_opposing_pairs)
    if compare_orig_logits is not None:
        opp_idx = [r["opponent_row"] for r in h2_rows]
        reord_eq = all(same(full_logits[i], compare_orig_logits[o]) for i, o in enumerate(opp_idx))
        meta["reordered_logits_equal"] = bool(reord_eq)
    return combined, meta, full_logits


def _save_arm(out, files, name, data, meta):
    stem = f"arm-{name}"
    store(out, stem + ".npz", data)
    files[stem + ".npz"] = sha(out / (stem + ".npz"))
    files[stem + ".json"] = atomic(out / (stem + ".json"), meta)


def collect_all(out):
    """Reload all Step 4c scored arrays and metadata strictly from disk."""
    h1_data, h1_meta = read(out, "text-h1")
    ph1_data, ph1_meta = read(out, "perm-text-h1")
    data = {"TEXT-H1": h1_data, "PERM-TEXT-H1": ph1_data}
    meta = {"TEXT-H1": h1_meta, "PERM-TEXT-H1": ph1_meta}
    for name in ALL_ARMS:
        d, m = read(out, f"arm-{name}")
        require(m.get("name") == name, f"arm receipt drift {name}")
        data[name] = d
        meta[name] = m
    return data, meta


def _verify_prefix45_only_slot44_varies(kv_ref45, kv_self, h1_rows, slot_len):
    """Verify 0..43 bytewise across all layers against SELF and opposing pairs (#4900 pt 3)."""
    n_layers = len(kv_ref45["k"])
    self_eq = all(
        same(kv_ref45[kind][l][:, :, :slot_len, :], kv_self[kind][l][:, :, :slot_len, :])
        for kind in ("k", "v")
        for l in range(n_layers)
    )
    opp_eq = all(
        same(
            kv_ref45[kind][l][h1["h1_id"], :, :slot_len, :],
            kv_ref45[kind][l][h1["opp_h1_id"], :, :slot_len, :],
        )
        for h1 in h1_rows
        if h1["h1_id"] < h1["opp_h1_id"]
        for kind in ("k", "v")
        for l in range(n_layers)
    )
    return {"self_0_to_43_exact": bool(self_eq), "opposing_0_to_43_exact": bool(opp_eq), "passed": bool(self_eq and opp_eq)}


def _slice_first(kv, n_pos):
    return {
        "k": [k[:, :, :n_pos, :].clone().contiguous() for k in kv["k"]],
        "v": [v[:, :, :n_pos, :].clone().contiguous() for v in kv["v"]],
    }


def run(model, tok, panel, recon, out, log, deadline, files, *, n_draws=200000):
    index30 = draws(N_BANKS, n_draws)
    sp = panel["spans"]
    h2_slot = sp["h2_slot"]
    h2_prefix_len = sp["h2_prefix_len"]
    off_nat = sp["offset_native"]
    off_lat = sp["offset_latent"]
    off_txt = sp["offset_text"]
    colon_pos = sp["h1_colon_pos"]
    mhat_pos = sp["h1_mhat_pos"]
    h1_slots = sp["h1_slots"]
    in_depth = min(IN_DEPTH, len(model.model.layers) - 1) if len(model.model.layers) <= IN_DEPTH else IN_DEPTH

    # 1. Stage-1 H1 self-patch identity at block 10 + short-record donor extraction via pinned RES-RECON.
    require(monotonic() < deadline, "h1_self_patch deadline")
    h1_sp_batches = []
    h1_neutral_ids = [r["neutral"] for r in panel["h1_rows"]]
    for start in range(0, len(h1_neutral_ids), BATCH_SIZE):
        chunk_ids = h1_neutral_ids[start : start + BATCH_SIZE]
        enc = inf.encode_h1_batch(model, chunk_ids, depth=in_depth)
        sp_b = inf.check_h1_self_patch(model, enc["h"], enc["logits"], h1_slots, depth=in_depth)
        h1_sp_batches.append({"start": start, **sp_b})
    h1_self_patch = {
        "passed": all(x["passed"] for x in h1_sp_batches),
        "batches_checked": len(h1_sp_batches),
        "batches": h1_sp_batches,
    }
    log.event("h1_self_patch", "done", passed=h1_self_patch["passed"], batches=len(h1_sp_batches))
    files["h1-self-patch.json"] = atomic(out / "h1-self-patch.json", h1_self_patch)

    donor_keys = sorted(panel["short_donors"])
    donor_ids = [panel["short_donors"][k]["ids"] for k in donor_keys]
    short_slot = sp.get("short_slot", SHORT_SLOT)
    raw_donors, sec_don = log.measure(
        "short_donors",
        partial(inf.extract_short_donors, model, donor_ids, depth=in_depth, slot=short_slot),
    )
    with torch.no_grad():
        recon_donors = recon(raw_donors).bfloat16().contiguous()
    donor_map = {k: recon_donors[i] for i, k in enumerate(donor_keys)}
    log.event("short_donors", "done", seconds=sec_don, count=len(donor_map))

    # 2. TEXT-H1 & PERM-TEXT-H1 (120 rows each; sealed as text-h1 and perm-text-h1).
    h1_logits, sec_h1 = log.measure(
        "text_h1", partial(inf.run_direct_full_forward, model, [r["true"] for r in panel["h1_rows"]])
    )
    text_h1_scores = inf.score_h1_rows(
        panel["h1_rows"], h1_logits, panel["candidates"]["copy"], gold_key="gold"
    )
    store(out, "text-h1.npz", text_h1_scores)
    files["text-h1.npz"] = sha(out / "text-h1.npz")
    files["text-h1.json"] = atomic(
        out / "text-h1.json",
        {"name": "TEXT-H1", "count": len(panel["h1_rows"]), "logits_sha": sha_tensor(h1_logits), "seconds": sec_h1},
    )

    perm_h1_logits, sec_ph1 = log.measure(
        "perm_text_h1",
        partial(inf.run_direct_full_forward, model, [r["perm_true"] for r in panel["h1_rows"]]),
    )
    perm_h1_scores = inf.score_h1_rows(
        panel["h1_rows"], perm_h1_logits, panel["candidates"]["copy"], gold_key="perm_gold"
    )
    store(out, "perm-text-h1.npz", perm_h1_scores)
    files["perm-text-h1.npz"] = sha(out / "perm-text-h1.npz")
    files["perm-text-h1.json"] = atomic(
        out / "perm-text-h1.json",
        {
            "name": "PERM-TEXT-H1",
            "count": len(panel["h1_rows"]),
            "logits_sha": sha_tensor(perm_h1_logits),
            "seconds": sec_ph1,
        },
    )

    h1_pred = [int(text_h1_scores["top"][i]) for i in range(len(panel["h1_rows"]))]
    perm_h1_pred = [int(perm_h1_scores["top"][i]) for i in range(len(panel["h1_rows"]))]
    h1_misses = []
    for i, r in enumerate(panel["h1_rows"]):
        if h1_pred[i] == r["gold"]:
            require(tok.decode([h1_pred[i]]) == " " + r["word"], f"TEXT-H1 decode mismatch {r['word']!r}")
        else:
            h1_misses.append({"h1_id": i, "word": r["word"], "gold": r["gold"], "pred": h1_pred[i]})
    perm_h1_misses = []
    for i, r in enumerate(panel["h1_rows"]):
        if perm_h1_pred[i] == r["perm_gold"]:
            require(
                tok.decode([perm_h1_pred[i]]) == " " + r["perm_word"],
                f"PERM-TEXT-H1 decode mismatch {r['perm_word']!r}",
            )
        else:
            perm_h1_misses.append({"h1_id": i, "perm_word": r["perm_word"], "perm_gold": r["perm_gold"], "pred": perm_h1_pred[i]})

    miss_ids = {m["h1_id"] for m in h1_misses}
    perm_miss_ids = {m["h1_id"] for m in perm_h1_misses}
    mask_h1 = np.asarray([r["h1_id"] in miss_ids for r in panel["h2_rows"]], dtype=bool)
    mask_opp = np.asarray([r["opp_h1_id"] in miss_ids for r in panel["h2_rows"]], dtype=bool)
    mask_perm = np.asarray([r["h1_id"] in perm_miss_ids for r in panel["h2_rows"]], dtype=bool)

    # 3. Exact Gate-1 replay check (#4871/#4888) on ALL THREE offsets (0, 21, 22), fail closed immediately!
    self_prefix45_rows = [
        r["h2_neutral45"][:h2_slot] + [h1_pred[r["h1_id"]]] for r in panel["h1_rows"]
    ]
    replay_full64 = [
        self_prefix45_rows[r["h1_id"]] + r["suffix22"] for r in panel["h2_rows"][:BATCH_SIZE]
    ]
    replay_checks = {}
    for key, off, mono in (
        ("offset_0", off_nat, True),
        ("offset_21", off_lat, False),
        ("offset_22", off_txt, False),
    ):
        rc, sec_r = log.measure(
            f"replay_{key}",
            partial(
                inf.check_kv_replay_identities,
                model,
                replay_full64,
                h2_prefix_len,
                rope_offset=off,
                check_monolithic=mono,
            ),
        )
        log.event(f"replay_{key}", "done", seconds=sec_r, **rc)
        replay_checks[key] = rc
    files["replay.json"] = atomic(out / "replay.json", replay_checks)
    require(
        all(replay_checks[k]["passed"] for k in ("offset_0", "offset_21", "offset_22")),
        "kv replay gate failed on one or more offsets",
    )

    # 4. Extract KV-SELF-{NATIVE, OFFSET-21, OFFSET-22} AND matched 45-tok query-free prefix references (#4900 pt 3).
    kv_self_0 = inf.extract_prefix_kv(model, self_prefix45_rows, rope_offset=off_nat)
    kv_self_21 = inf.extract_prefix_kv(model, self_prefix45_rows, rope_offset=off_lat)
    kv_self_22 = inf.extract_prefix_kv(model, self_prefix45_rows, rope_offset=off_txt)

    neutral45_rows = [r["h2_neutral45"] for r in panel["h1_rows"]]
    kv_ref45_21 = inf.extract_prefix_kv(model, neutral45_rows, rope_offset=off_lat)
    kv_ref45_22 = inf.extract_prefix_kv(model, neutral45_rows, rope_offset=off_txt)

    pchk_21 = _verify_prefix45_only_slot44_varies(kv_ref45_21, kv_self_21, panel["h1_rows"], h2_slot)
    pchk_22 = _verify_prefix45_only_slot44_varies(kv_ref45_22, kv_self_22, panel["h1_rows"], h2_slot)
    prefix_checks = {
        "offset_21": pchk_21,
        "offset_22": pchk_22,
        "passed": bool(pchk_21["passed"] and pchk_22["passed"]),
    }
    files["prefix-provenance.json"] = atomic(out / "prefix-provenance.json", prefix_checks)
    require(prefix_checks["passed"], "45-token query-free prefix 0..43 provenance mismatch")

    # Discard slot 44 from independent 45-token query-free references before inserting carriers!
    kv_pref44_21 = _slice_first(kv_ref45_21, h2_slot)
    kv_pref44_22 = _slice_first(kv_ref45_22, h2_slot)

    # 5. Evaluate 3 positive controls (KV-SELF-NATIVE, KV-SELF-OFFSET-21, KV-SELF-OFFSET-22).
    for name, off, kv_s in (
        ("KV-SELF-NATIVE", off_nat, kv_self_0),
        ("KV-SELF-OFFSET-21", off_lat, kv_self_21),
        ("KV-SELF-OFFSET-22", off_txt, kv_self_22),
    ):
        d, m, _ = _eval_h2_arm(
            model,
            panel["h2_rows"],
            panel["candidates"],
            name=name,
            rope_offset=off,
            prefix44_kv=kv_s,
            prefix_idx_key="h1_id",
            slot_kv=None,
            slot_hashes=None,
            slot_idx_key="h1_id",
            is_transplant=False,
            chain_invalid=mask_h1,
            deadline=deadline,
        )
        _save_arm(out, files, name, d, m)

    # 6. Extract all Hop-1 carriers, deriving expected donor hashes independently from unsliced final column (#4923)!
    colon_width = colon_pos + 1
    mhat_width = mhat_pos + 1

    # 6a. Primary LATENT-H1 (neutral bank + 4 short-record RES-RECON donors at block 10, pos 65, ZERO lm_head!).
    lat_donors = _assemble_slots(panel["h1_rows"], donor_map, "donor_keys")
    kv_lat_h1 = inf.extract_prefix_kv(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        rope_offset=0,
        in_depth=in_depth,
        donor_slots=lat_donors,
        slot_positions=h1_slots,
        return_logits=False,
    )
    hash_lat = inf.final_column_donor_hashes(kv_lat_h1, expected_seq_len=colon_width)
    slot_lat = inf.slice_slot_kv(kv_lat_h1, colon_pos)

    lat_null_donors = _assemble_slots(panel["banks"], donor_map, "donor_keys")
    kv_lat_null = inf.extract_prefix_kv(
        model,
        [b["noq_neutral"] for b in panel["banks"]],
        rope_offset=0,
        in_depth=in_depth,
        donor_slots=lat_null_donors,
        slot_positions=h1_slots,
        return_logits=False,
    )
    hash_lat_null = inf.final_column_donor_hashes(kv_lat_null, expected_seq_len=colon_width)
    slot_lat_null = inf.slice_slot_kv(kv_lat_null, colon_pos)

    lat_perm_donors = _assemble_slots(panel["h1_rows"], donor_map, "perm_donor_keys")
    kv_lat_perm = inf.extract_prefix_kv(
        model,
        [r["neutral"] for r in panel["h1_rows"]],
        rope_offset=0,
        in_depth=in_depth,
        donor_slots=lat_perm_donors,
        slot_positions=h1_slots,
        return_logits=False,
    )
    hash_lat_perm = inf.final_column_donor_hashes(kv_lat_perm, expected_seq_len=colon_width)
    slot_lat_perm = inf.slice_slot_kv(kv_lat_perm, colon_pos)

    # 6b. Descriptive TEXT-COLON (literal TEXT-H1 pos 65, ZERO lm_head, unmasked!).
    kv_tcol_h1 = inf.extract_prefix_kv(
        model, [r["true"] for r in panel["h1_rows"]], rope_offset=0, return_logits=False
    )
    hash_tcol = inf.final_column_donor_hashes(kv_tcol_h1, expected_seq_len=colon_width)
    slot_tcol = inf.slice_slot_kv(kv_tcol_h1, colon_pos)

    kv_tcol_null = inf.extract_prefix_kv(
        model, [b["noq_true"] for b in panel["banks"]], rope_offset=0, return_logits=False
    )
    hash_tcol_null = inf.final_column_donor_hashes(kv_tcol_null, expected_seq_len=colon_width)
    slot_tcol_null = inf.slice_slot_kv(kv_tcol_null, colon_pos)

    kv_tcol_perm = inf.extract_prefix_kv(
        model, [r["perm_true"] for r in panel["h1_rows"]], rope_offset=0, return_logits=False
    )
    hash_tcol_perm = inf.final_column_donor_hashes(kv_tcol_perm, expected_seq_len=colon_width)
    slot_tcol_perm = inf.slice_slot_kv(kv_tcol_perm, colon_pos)

    # 6c. Token-backed diagnostic TEXT (literal TEXT-H1 + m_hat, pos 66; noun ID NEVER enters receiver!).
    h1_plus_mhat = [r["true"] + [h1_pred[i]] for i, r in enumerate(panel["h1_rows"])]
    kv_txt_h1 = inf.extract_prefix_kv(model, h1_plus_mhat, rope_offset=0, return_logits=False)
    hash_txt = inf.final_column_donor_hashes(kv_txt_h1, expected_seq_len=mhat_width)
    slot_txt = inf.slice_slot_kv(kv_txt_h1, mhat_pos)

    noq_true_rows = [b["noq_true"] for b in panel["banks"]]
    noq_logits = inf.run_direct_full_forward(model, noq_true_rows)
    noq_shared_tok = noq_logits.argmax(dim=1).tolist()
    noq_plus_cont = [row + [int(t)] for row, t in zip(noq_true_rows, noq_shared_tok, strict=True)]
    kv_txt_null = inf.extract_prefix_kv(model, noq_plus_cont, rope_offset=0, return_logits=False)
    hash_txt_null = inf.final_column_donor_hashes(kv_txt_null, expected_seq_len=mhat_width)
    slot_txt_null = inf.slice_slot_kv(kv_txt_null, mhat_pos)

    perm_plus_mhat = [r["perm_true"] + [perm_h1_pred[i]] for i, r in enumerate(panel["h1_rows"])]
    kv_txt_perm = inf.extract_prefix_kv(model, perm_plus_mhat, rope_offset=0, return_logits=False)
    hash_txt_perm = inf.final_column_donor_hashes(kv_txt_perm, expected_seq_len=mhat_width)
    slot_txt_perm = inf.slice_slot_kv(kv_txt_perm, mhat_pos)

    # Seal unsliced source donor hashes & row IDs on disk for independent auditability (#4923).
    h1_ids_list = [r["h1_id"] for r in panel["h1_rows"]]
    bank_ids_list = [b["bank_id"] for b in panel["banks"]]
    donor_sources = {
        "LATENT": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": h1_ids_list, "hashes": hash_lat},
        "LATENT_NULL": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": bank_ids_list, "hashes": hash_lat_null},
        "LATENT_PERM": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": h1_ids_list, "hashes": hash_lat_perm},
        "TEXT_COLON": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": h1_ids_list, "hashes": hash_tcol},
        "TEXT_COLON_NULL": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": bank_ids_list, "hashes": hash_tcol_null},
        "TEXT_COLON_PERM": {"source_seq_len": colon_width, "column": colon_pos, "row_ids": h1_ids_list, "hashes": hash_tcol_perm},
        "TEXT": {"source_seq_len": mhat_width, "column": mhat_pos, "row_ids": h1_ids_list, "hashes": hash_txt},
        "TEXT_NULL": {"source_seq_len": mhat_width, "column": mhat_pos, "row_ids": bank_ids_list, "hashes": hash_txt_null},
        "TEXT_PERM": {"source_seq_len": mhat_width, "column": mhat_pos, "row_ids": h1_ids_list, "hashes": hash_txt_perm},
    }
    files["donor-sources.json"] = atomic(out / "donor-sources.json", donor_sources)

    # 7. Run all 12 transplant, null, WRONG-Q, and PERM-H1 arms!
    opp_pairs = [
        (r["row_idx"], r["opponent_row"])
        for r in panel["h2_rows"]
        if r["row_idx"] < r["opponent_row"]
    ]
    require(len(opp_pairs) == 480, "expected 480 opposing Hop-2 pairs")

    families = (
        ("LATENT", off_lat, kv_pref44_21, slot_lat, hash_lat, slot_lat_null, hash_lat_null, slot_lat_perm, hash_lat_perm, None, None, None),
        ("TEXT-COLON", off_lat, kv_pref44_21, slot_tcol, hash_tcol, slot_tcol_null, hash_tcol_null, slot_tcol_perm, hash_tcol_perm, None, None, None),
        ("TEXT", off_txt, kv_pref44_22, slot_txt, hash_txt, slot_txt_null, hash_txt_null, slot_txt_perm, hash_txt_perm, mask_h1, mask_opp, mask_perm),
    )
    for tag, off, pref44, s_main, h_main, s_null, h_null, s_perm, h_perm, m_main, m_wq, m_perm in families:
        d_main, meta_main, logits_main = _eval_h2_arm(
            model,
            panel["h2_rows"],
            panel["candidates"],
            name=f"KV-TRANSPLANT-{tag}",
            rope_offset=off,
            prefix44_kv=pref44,
            prefix_idx_key="h1_id",
            slot_kv=s_main,
            slot_hashes=h_main,
            slot_idx_key="h1_id",
            gold_key="gold",
            is_transplant=True,
            chain_invalid=m_main,
            deadline=deadline,
        )
        _save_arm(out, files, f"KV-TRANSPLANT-{tag}", d_main, meta_main)

        d_null, meta_null, _ = _eval_h2_arm(
            model,
            panel["h2_rows"],
            panel["candidates"],
            name=f"KV-NULL-{tag}",
            rope_offset=off,
            prefix44_kv=pref44,
            prefix_idx_key="h1_id",
            slot_kv=s_null,
            slot_hashes=h_null,
            slot_idx_key="bank_id",
            gold_key="gold",
            is_transplant=True,
            check_opposing_pairs=opp_pairs,
            chain_invalid=None,
            deadline=deadline,
        )
        if tag == "TEXT":
            meta_null["shared_continuation_tokens"] = [int(t) for t in noq_shared_tok]
        _save_arm(out, files, f"KV-NULL-{tag}", d_null, meta_null)

        d_wq, meta_wq, _ = _eval_h2_arm(
            model,
            panel["h2_rows"],
            panel["candidates"],
            name=f"WRONG-Q-{tag}",
            rope_offset=off,
            prefix44_kv=pref44,
            prefix_idx_key="h1_id",
            slot_kv=s_main,
            slot_hashes=h_main,
            slot_idx_key="opp_h1_id",
            gold_key="gold",
            is_transplant=True,
            compare_orig_logits=logits_main,
            chain_invalid=m_wq,
            deadline=deadline,
        )
        _save_arm(out, files, f"WRONG-Q-{tag}", d_wq, meta_wq)

        d_perm, meta_perm, _ = _eval_h2_arm(
            model,
            panel["h2_rows"],
            panel["candidates"],
            name=f"PERM-H1-{tag}",
            rope_offset=off,
            prefix44_kv=pref44,
            prefix_idx_key="h1_id",
            slot_kv=s_perm,
            slot_hashes=h_perm,
            slot_idx_key="h1_id",
            gold_key="perm_gold",
            is_transplant=True,
            chain_invalid=m_perm,
            deadline=deadline,
        )
        _save_arm(out, files, f"PERM-H1-{tag}", d_perm, meta_perm)

    # Full seal verification & reload-from-disk recount repeatability.
    verify(out, files)
    rel_data, rel_meta = collect_all(out)
    result = recount_full(
        panel, rel_data, rel_meta, replay_checks, h1_self_patch, prefix_checks, index30
    )
    rel_data2, rel_meta2 = collect_all(out)
    require(
        result
        == recount_full(
            panel, rel_data2, rel_meta2, replay_checks, h1_self_patch, prefix_checks, index30
        ),
        "recount repeatability drift",
    )
    result["h1_misses"] = h1_misses
    result["perm_h1_misses"] = perm_h1_misses
    log.event(
        "stage2_kv_transplant",
        "done",
        interpretation=result["interpretation"],
        exit2_trigger=result["exit2_trigger_fired"],
        lat_all4=result["primary_latent"]["arm"]["all_four"]["hits"],
        tcol_all4=result["diagnostic_text_colon"]["arm"]["all_four"]["hits"],
        txt_all4=result["diagnostic_text"]["arm"]["all_four"]["hits"],
    )
    return result
