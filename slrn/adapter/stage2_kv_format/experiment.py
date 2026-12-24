"""Step 4b-F execution: pure text-only two-turn format check with #4835 replay gates (zero latent patching)."""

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
from .protocol import BATCH_SIZE, N_CLUSTERS


def _combine(parts):
    require(len(parts) > 0 and all(p.keys() == parts[0].keys() for p in parts), "combine drift")
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _system_reference(model, sys_ids, width, count, *, pad_id):
    """Independently build KV_sys_ref at the exact producing (count, width) extraction geometry (#4835)."""
    require(width >= len(sys_ids), "reference width shorter than system prompt")
    pad = [int(pad_id)] * (width - len(sys_ids))
    kv = inf.extract_prefix_kv(model, [list(sys_ids) + pad for _ in range(count)])
    return inf.slice_kv(kv, range(len(sys_ids)))


def _eval_task_arm(
    model,
    rows,
    candidates,
    kv_bundle,
    *,
    name,
    idx_key,
    turn2_start_pos,
    expected_noncarrier_fn,
    noncarrier_len,
    check_opposing_pairs=None,
    chain_invalid=None,
    deadline=None,
):
    """Run all uniform-task Turn-2 rows (120 copy or 480 category) against fresh K/V caches."""
    parts = []
    batch_receipts = []
    all_logits = []
    prov_ok = True
    n_layers = len(kv_bundle["k"])

    for start in range(0, len(rows), BATCH_SIZE):
        if deadline is not None:
            require(monotonic() < deadline, f"deadline during {name} start={start}")
        chunk = rows[start : start + BATCH_SIZE]
        idxs = [r[idx_key] for r in chunk]
        idx_t = torch.as_tensor(idxs, dtype=torch.long)
        pk = [kv_bundle["k"][l][idx_t] for l in range(n_layers)]
        pv = [kv_bundle["v"][l][idx_t] for l in range(n_layers)]
        t2_ids = [r["turn2"] for r in chunk]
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
        parts.append(inf.score_task_rows(chunk, logits, candidates))
        batch_receipts.append({"start": start, **rcpt})
        all_logits.append(logits.detach().cpu())

    combined = _combine(parts)
    if chain_invalid is not None:
        combined["chain_invalid"] = np.asarray(chain_invalid, dtype=bool)

    meta = {
        "name": name,
        "rows": len(rows),
        "idx_key": idx_key,
        "turn2_start_pos": int(turn2_start_pos),
        "noncarrier_len": int(noncarrier_len),
        "provenance_verified": bool(prov_ok),
        "batches": batch_receipts,
    }
    if check_opposing_pairs is not None:
        full_logits = torch.cat(all_logits, dim=0)
        opp_eq = all(same(full_logits[a], full_logits[b]) for a, b in check_opposing_pairs)
        meta["opposing_logits_equal"] = bool(opp_eq)
        meta["opposing_pairs_checked"] = len(check_opposing_pairs)
    return combined, meta


def _save_arm(out, files, name, data, meta):
    stem = f"arm-{name}"
    store(out, stem + ".npz", data)
    files[stem + ".npz"] = sha(out / (stem + ".npz"))
    files[stem + ".json"] = atomic(out / (stem + ".json"), meta)


def collect_all(out):
    """Reload all Step 4b-F scored arrays and metadata strictly from disk."""
    h1_data, h1_meta = read(out, "text-h1")
    data = {"TEXT-H1": h1_data}
    meta = {"TEXT-H1": h1_meta}
    names = (
        "TEXT-CHAIN-2TURN-copy",
        "TEXT-CHAIN-2TURN-category",
        "TEXT-CHAIN-MASKED-1B-copy",
        "TEXT-CHAIN-MASKED-1B-category",
        "TEXT-NULL-CHECK-copy",
        "TEXT-NULL-CHECK-category",
    )
    for name in names:
        d, m = read(out, f"arm-{name}")
        require(m.get("name") == name, f"arm receipt drift {name}")
        data[name] = d
        meta[name] = m
    return data, meta


def run(model, tok, panel, out, log, deadline, files, *, n_draws=200000):
    index15 = draws(N_CLUSTERS, n_draws)
    spans = panel["spans"]
    sys_len = spans["sys"][1]
    h1_width = spans["h1_width"]
    colon_pos = spans["colon"]
    t2_start_text = spans["turn2_start_text"]

    # Matched-shape KV_sys_ref builder (#4835: 120 = 64+56 chunks, 30 = 30 chunk).
    sys_refs = {}

    def _exp_sys(width, idx_key):
        count = len(panel["banks" if idx_key == "bank_id" else "h1_rows"])
        key = f"{count}x{width}"
        if key not in sys_refs:
            sys_refs[key] = _system_reference(
                model,
                panel["sys_ids"],
                width,
                count,
                pad_id=panel["eval_tokens"]["unknown"],
            )
        ref = sys_refs[key]

        def expected(chunk):
            ridx = torch.as_tensor([r[idx_key] for r in chunk], dtype=torch.long)
            return tuple([t.index_select(0, ridx) for t in ref[k]] for k in ("k", "v"))

        return expected

    # 1. TEXT-H1 (120 rows under updated system prompt).
    require(monotonic() < deadline, "text_h1 deadline")
    h1_true_ids = [r["true"] for r in panel["h1_rows"]]
    h1_logits, sec_h1 = log.measure(
        "text_h1", partial(inf.run_direct_full_forward, model, h1_true_ids)
    )
    text_h1_scores = inf.score_task_rows(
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

    # Each failed H1 invalidates 1 copy row and 4 category rows on both ceilings (#4856).
    miss_ids = {m["h1_id"] for m in h1_misses}
    copy_invalid = np.asarray([r["h1_id"] in miss_ids for r in panel["copy_rows"]], dtype=bool)
    cat_invalid = np.asarray([r["h1_id"] in miss_ids for r in panel["cat_rows"]], dtype=bool)

    # 2. Exact #4835 replay gates on BOTH copy width (23) AND category width (36) (#4856)!
    keep_1b_text = [*range(sys_len), colon_pos, h1_width]
    copy_replay_rows = [
        full_h1_plus_mhat[r["h1_id"]] + r["turn2"] for r in panel["copy_rows"][:BATCH_SIZE]
    ]
    cat_replay_rows = [
        full_h1_plus_mhat[r["h1_id"]] + r["turn2"] for r in panel["cat_rows"][:BATCH_SIZE]
    ]
    replay_copy, sec_rcp = log.measure(
        "kv_replay_copy",
        partial(inf.check_kv_replay_identities, model, copy_replay_rows, h1_width + 1, keep_1b_text),
    )
    log.event("kv_replay_copy", "done", seconds=sec_rcp, **replay_copy)
    replay_cat, sec_rct = log.measure(
        "kv_replay_category",
        partial(inf.check_kv_replay_identities, model, cat_replay_rows, h1_width + 1, keep_1b_text),
    )
    log.event("kv_replay_category", "done", seconds=sec_rct, **replay_cat)
    replay_checks = {"copy": replay_copy, "category": replay_cat}
    files["replay.json"] = atomic(out / "replay.json", replay_checks)
    require(
        replay_copy["passed"] and replay_cat["passed"],
        "kv replay gate failed on copy or category width",
    )

    # 3. Extract full TEXT-H1 + m_hat K/V once (120 = 64+56), then slice for TEXT-CHAIN-MASKED-1B.
    kv_text_mhat = inf.extract_prefix_kv(model, full_h1_plus_mhat)
    kv_text_masked = inf.slice_kv(kv_text_mhat, keep_1b_text)
    exp_sys_120 = _exp_sys(h1_width + 1, "h1_id")

    for arm_prefix, kv_b in (
        ("TEXT-CHAIN-2TURN", kv_text_mhat),
        ("TEXT-CHAIN-MASKED-1B", kv_text_masked),
    ):
        d_cp, m_cp = _eval_task_arm(
            model,
            panel["copy_rows"],
            panel["candidates"]["copy"],
            kv_b,
            name=f"{arm_prefix}-copy",
            idx_key="h1_id",
            turn2_start_pos=t2_start_text,
            expected_noncarrier_fn=exp_sys_120,
            noncarrier_len=sys_len,
            chain_invalid=copy_invalid,
            deadline=deadline,
        )
        _save_arm(out, files, f"{arm_prefix}-copy", d_cp, m_cp)

        d_ct, m_ct = _eval_task_arm(
            model,
            panel["cat_rows"],
            panel["candidates"]["category"],
            kv_b,
            name=f"{arm_prefix}-category",
            idx_key="h1_id",
            turn2_start_pos=t2_start_text,
            expected_noncarrier_fn=exp_sys_120,
            noncarrier_len=sys_len,
            chain_invalid=cat_invalid,
            deadline=deadline,
        )
        _save_arm(out, files, f"{arm_prefix}-category", d_ct, m_ct)

    # 4. TEXT-NULL-CHECK: one query-free TEXT-H1 per bank + shared greedy continuation,
    # explicit opp_h1_id pairs (60 copy) and explicit (pair_idx, rotation) pairs (240 category)!
    noq_true_rows = [b["noq_true"] for b in panel["banks"]]
    noq_logits = inf.run_direct_full_forward(model, noq_true_rows)
    noq_shared_tok = noq_logits.argmax(dim=1).tolist()
    noq_plus_cont = [
        row + [int(tid)] for row, tid in zip(noq_true_rows, noq_shared_tok, strict=True)
    ]
    kv_text_noq = inf.extract_prefix_kv(model, noq_plus_cont)
    exp_sys_30 = _exp_sys(h1_width + 1, "bank_id")

    # Explicit 60 opposing copy pairs via opp_h1_id (NEVER h1_id ^ 1, #4856)!
    copy_opp_pairs = [
        (r["h1_id"], r["opp_h1_id"])
        for r in panel["copy_rows"]
        if r["h1_id"] < r["opp_h1_id"]
    ]
    cat_opp_pairs = [
        (r["row_idx"], r["opponent_row"])
        for r in panel["cat_rows"]
        if r["row_idx"] < r["opponent_row"]
    ]
    require(len(copy_opp_pairs) == 60 and len(cat_opp_pairs) == 240, "null pair counts")

    d_ncp, m_ncp = _eval_task_arm(
        model,
        panel["copy_rows"],
        panel["candidates"]["copy"],
        kv_text_noq,
        name="TEXT-NULL-CHECK-copy",
        idx_key="bank_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=exp_sys_30,
        noncarrier_len=sys_len,
        check_opposing_pairs=copy_opp_pairs,
        deadline=deadline,
    )
    m_ncp["shared_continuation_tokens"] = [int(t) for t in noq_shared_tok]
    _save_arm(out, files, "TEXT-NULL-CHECK-copy", d_ncp, m_ncp)

    d_nct, m_nct = _eval_task_arm(
        model,
        panel["cat_rows"],
        panel["candidates"]["category"],
        kv_text_noq,
        name="TEXT-NULL-CHECK-category",
        idx_key="bank_id",
        turn2_start_pos=t2_start_text,
        expected_noncarrier_fn=exp_sys_30,
        noncarrier_len=sys_len,
        check_opposing_pairs=cat_opp_pairs,
        deadline=deadline,
    )
    m_nct["shared_continuation_tokens"] = [int(t) for t in noq_shared_tok]
    _save_arm(out, files, "TEXT-NULL-CHECK-category", d_nct, m_nct)

    # Full seal verification & reload-from-disk recount repeatability.
    verify(out, files)
    rel_data, rel_meta = collect_all(out)
    result = recount_full(panel, rel_data, rel_meta, replay_checks, index15)
    rel_data2, rel_meta2 = collect_all(out)
    require(
        result == recount_full(panel, rel_data2, rel_meta2, replay_checks, index15),
        "recount repeatability drift",
    )
    result["h1_misses"] = h1_misses
    log.event(
        "stage2_kv_format",
        "done",
        interpretation=result["interpretation"],
        h1_hits=result["text_h1"]["copy"]["hits"],
        cat_2t=result["text_chain_2turn"]["category"]["hits"],
        copy_2t=result["text_chain_2turn"]["copy"]["hits"],
        all4_2t=result["text_chain_2turn"]["all_four"]["hits"],
        cat_m1=result["text_chain_masked_1b"]["category"]["hits"],
        copy_m1=result["text_chain_masked_1b"]["copy"]["hits"],
        all4_m1=result["text_chain_masked_1b"]["all_four"]["hits"],
    )
    return result
