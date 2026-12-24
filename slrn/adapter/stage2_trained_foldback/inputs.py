"""Strict injector-unseen word splits, 2,560 train + 160 val LATENT-H1/H2 contexts, and Step 4a eval panel."""

from random import Random

from ..bench import WORDS, Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_latent_foldback.inputs import (
    COMPLEMENTARY_PAIRINGS,
    H1_SYSTEM,
    _cyclic_shift_plus1,
    render_h1_prompt,
    render_literal_h2_prompt,
)
from ..stage2_native_recon.inputs import (
    SHORT_DONOR,
    TARGET_PREFIX,
    train_words as step2_train_words,
)
from ..stage2_semantic_slot.inputs import POOLS, build as build_step1
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    EVAL_BANK_OFFSET,
    H1_SLOTS,
    H1_WIDTH,
    H2_LEN,
    H2_SLOT,
    LETTERS,
    N_BANKS,
    N_H1,
    N_H2_ROWS,
    N_TRAIN_ARRANGEMENTS,
    N_TRAIN_BANKS,
    N_TRAIN_CONTEXTS,
    N_TRAIN_WORDS,
    N_VAL_ARRANGEMENTS,
    N_VAL_BANKS,
    N_VAL_CONTEXTS,
    N_VAL_WORDS,
    PLACEHOLDER_OPTIONS,
    SHORT_LEN,
    SHORT_SLOT,
    SPLIT_SEED,
    STEP1_DATA,
    TRAIN_ARR_SEED_BASE,
    TRAIN_H1_OFFSET,
    TRAIN_H2_OFFSET,
    TRAIN_WORDS_SHA,
    VAL_ARR_SEED_BASE,
    VAL_H1_OFFSET,
    VAL_H2_OFFSET,
    VAL_WORDS_SHA,
)


def render_h1_noq_prompt(r, number, words):
    """Render query-free Hop-1 prompt (`Task: copy Slot unknown.`) matching exact 66-token layout."""
    require(len(words) == 4, "invalid 4-slot noq H1 args")
    lines = [f"Record {number}"]
    for i, w in enumerate(words):
        lines.append(f"Slot {LETTERS[i]}: {w}.")
    lines.append("Task: copy Slot unknown.")
    user = "\n".join(lines)
    messages = [
        {"role": "system", "content": H1_SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + H1_SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "H1 noq chat template drift",
    )
    return text, list(r.encode(text))


def build_word_splits():
    """Construct exact #4906 injector-unseen validation split (320 train, 80 val, 0 eval/injector overlap in val)."""
    eval_words = {w for g in POOLS.values() for w in g}
    reserved = eval_words | set(CATEGORIES) | {"unknown", *LETTERS}
    pool = [w for w in WORDS if w not in reserved]
    require(len(pool) == 436, f"expected 436 disjoint pool words, got {len(pool)}")
    rng = Random(SPLIT_SEED)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    train = list(shuffled[:N_TRAIN_WORDS])
    val = list(shuffled[N_TRAIN_WORDS : N_TRAIN_WORDS + N_VAL_WORDS])

    seen = set(step2_train_words())
    val_seen_idx = [i for i, w in enumerate(val) if w in seen]
    train_unseen_idx = [i for i, w in enumerate(train) if w not in seen]
    require(len(val_seen_idx) == 55 and len(train_unseen_idx) >= 55, "injector swap counts drift")
    for vi, ti in zip(val_seen_idx, train_unseen_idx[: len(val_seen_idx)], strict=True):
        val[vi], train[ti] = train[ti], val[vi]

    require(
        len(set(train)) == N_TRAIN_WORDS
        and len(set(val)) == N_VAL_WORDS
        and set(train).isdisjoint(val)
        and set(train).isdisjoint(reserved)
        and set(val).isdisjoint(reserved)
        and sum(w in seen for w in val) == 0
        and sum(w in seen for w in train) == 239
        and digest(train) == TRAIN_WORDS_SHA
        and digest(val) == VAL_WORDS_SHA,
        "train/val word split pin drift",
    )
    return train, val


def _build_split_contexts(
    r,
    words_list,
    word_tokens,
    short_donors,
    register_short_donor,
    *,
    n_arrangements,
    n_banks,
    seed_base,
    h1_offset,
    h2_offset,
    is_val=False,
):
    """Build deterministic 4-slot LATENT-H1 and neutral/target Hop-2 copy contexts for train or val."""
    contexts = []
    h2_neutral_by_rec = {}
    target_prefixes = {}

    for b in range(n_banks):
        h2_num = h2_offset + b
        _, neut_ids = render_literal_h2_prompt(r, h2_num, "unknown", list(PLACEHOLDER_OPTIONS), "copy")
        require(len(neut_ids) == H2_LEN and neut_ids[H2_SLOT] == 9788, f"neutral H2 drift {h2_num}")
        h2_neutral_by_rec[str(h2_num)] = neut_ids

    for arr in range(n_arrangements):
        rng = Random(seed_base + arr)
        perm = list(words_list)
        rng.shuffle(perm)
        for b in range(n_banks):
            bank_words = perm[b * 4 : (b + 1) * 4]
            h1_num = h1_offset + b
            h2_num = h2_offset + b
            donor_keys = [
                register_short_donor(h1_num, w, word_tokens[w]) for w in bank_words
            ]
            base_idx = len(contexts)
            for q, w in enumerate(bank_words):
                _, n_ids = render_h1_prompt(r, h1_num, ["unknown"] * 4, q)
                _, t_ids = render_h1_prompt(r, h1_num, bank_words, q)
                spos = [i for i, (x, y) in enumerate(zip(t_ids, n_ids, strict=True)) if x != y]
                require(
                    len(n_ids) == len(t_ids) == H1_WIDTH
                    and tuple(spos) == H1_SLOTS
                    and [n_ids[p] for p in spos] == [9788] * 4,
                    f"split H1 alignment drift arr={arr} b={b} q={q}",
                )
                # Extract h_10* target from actual H2 record number and word, sharing identical prefixes (#4909).
                tp_key = f"{h2_num}:{w}"
                if tp_key not in target_prefixes:
                    tp_ids = list(r.encode(TARGET_PREFIX.format(number=h2_num, noun=w)))
                    require(
                        len(tp_ids) >= H2_SLOT + 1 and tp_ids[H2_SLOT] == word_tokens[w],
                        f"target prefix boundary drift {tp_key}",
                    )
                    target_prefixes[tp_key] = tp_ids
                # Verify literal H2 copy boundary on actual H2 number & placeholder options.
                _, h2_t = render_literal_h2_prompt(r, h2_num, w, list(PLACEHOLDER_OPTIONS), "copy")
                require(
                    len(h2_t) == H2_LEN
                    and h2_t[H2_SLOT] == word_tokens[w]
                    and h2_t[:H2_SLOT] == h2_neutral_by_rec[str(h2_num)][:H2_SLOT]
                    and h2_t[H2_SLOT + 1 :] == h2_neutral_by_rec[str(h2_num)][H2_SLOT + 1 :],
                    f"split H2 alignment drift {tp_key}",
                )
                row = {
                    "ctx_idx": base_idx + q,
                    "arrangement": arr,
                    "bank_idx": b,
                    "slot_q": q,
                    "h1_number": h1_num,
                    "h2_number": h2_num,
                    "word": w,
                    "gold": word_tokens[w],
                    "neutral_h1": n_ids,
                    "donor_keys": donor_keys,
                    "target_prefix_key": tp_key,
                }
                if is_val:
                    # Fixed within-bank derangement q -> (q + 1) % 4 (#4909).
                    row["deranged_ctx_idx"] = base_idx + ((q + 1) % 4)
                    row["deranged_word"] = bank_words[(q + 1) % 4]
                contexts.append(row)

    return contexts, h2_neutral_by_rec, target_prefixes


def build(tok):
    """Build complete Exit 2 manifest: 2,560 train contexts, 160 val contexts, and Step 4a eval panel."""
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    train_words, val_words = build_word_splits()
    eval_nouns = [w for cat in CATEGORIES for w in POOLS[cat]]
    all_words = [*eval_nouns, *train_words, *val_words, *CATEGORIES, *LETTERS, *PLACEHOLDER_OPTIONS, "unknown"]
    tokens = {}
    for w in all_words:
        if w in tokens:
            continue
        (tok_id,) = r.encode(" " + w)
        require(
            r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"answer boundary drift for {w!r}",
        )
        tokens[w] = tok_id
    require(tokens["unknown"] == 9788, "unknown token drift")
    require(
        len({tokens[w] for w in [*eval_nouns, *train_words, *val_words]})
        == len(eval_nouns) + len(train_words) + len(val_words),
        "token collision across eval/train/val words",
    )

    short_donors = {}

    def register_short_donor(number, word, tok_id):
        key = f"{number}:{word}"
        if key not in short_donors:
            ids = list(r.encode(SHORT_DONOR.format(number=number, noun=word)))
            require(
                len(ids) == SHORT_LEN and ids[SHORT_SLOT] == tok_id,
                f"short donor boundary drift for {key}",
            )
            short_donors[key] = {"number": number, "word": word, "token": tok_id, "ids": ids}
        return key

    train_ctx, train_h2_neut, train_tpref = _build_split_contexts(
        r,
        train_words,
        tokens,
        short_donors,
        register_short_donor,
        n_arrangements=N_TRAIN_ARRANGEMENTS,
        n_banks=N_TRAIN_BANKS,
        seed_base=TRAIN_ARR_SEED_BASE,
        h1_offset=TRAIN_H1_OFFSET,
        h2_offset=TRAIN_H2_OFFSET,
        is_val=False,
    )
    val_ctx, val_h2_neut, val_tpref = _build_split_contexts(
        r,
        val_words,
        tokens,
        short_donors,
        register_short_donor,
        n_arrangements=N_VAL_ARRANGEMENTS,
        n_banks=N_VAL_BANKS,
        seed_base=VAL_ARR_SEED_BASE,
        h1_offset=VAL_H1_OFFSET,
        h2_offset=VAL_H2_OFFSET,
        is_val=True,
    )
    require(len(train_ctx) == N_TRAIN_CONTEXTS and len(val_ctx) == N_VAL_CONTEXTS, "split context count drift")

    # Build Step 4a untouched 30-bank eval panel (exact 120 H1, 30 noq null banks, 960 H2 rows).
    step1_rows = eval_panel["rows"]
    require(len(step1_rows) == N_H2_ROWS, "step1 row count")
    pair_groups = {}
    for p in range(60):
        r0 = step1_rows[p * 16]
        r1 = step1_rows[p * 16 + 2]
        key = tuple(sorted((r0["label"], r1["label"])))
        pair_groups.setdefault(key, []).append(
            {
                "pair_idx": p,
                "members": [
                    {"role": 0, "word": r0["word"], "label": r0["label"], "token": tokens[r0["word"]], "step1_donor": p * 16},
                    {"role": 1, "word": r1["word"], "label": r1["label"], "token": tokens[r1["word"]], "step1_donor": p * 16 + 2},
                ],
            }
        )

    rng_bank = Random(BANK_SEED)
    banks = []
    h1_rows = []
    donor_to_h1 = {}
    pair_to_bank = {}

    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng_bank.shuffle(ga)
        rng_bank.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bank_id = len(banks)
            number = EVAL_BANK_OFFSET + bank_id
            entries = [
                {**pa["members"][0], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pa["members"][1], "pair_idx": pa["pair_idx"], "pair_in_bank": 0},
                {**pb["members"][0], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
                {**pb["members"][1], "pair_idx": pb["pair_idx"], "pair_in_bank": 1},
            ]
            rng_bank.shuffle(entries)
            words = [e["word"] for e in entries]
            labels = [e["label"] for e in entries]
            perm_words = _cyclic_shift_plus1(words)
            perm_labels = _cyclic_shift_plus1(labels)
            donor_keys = [register_short_donor(number, e["word"], e["token"]) for e in entries]
            perm_donor_keys = _cyclic_shift_plus1(donor_keys)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
            _, noq_true = render_h1_noq_prompt(r, number, words)
            _, noq_neutral = render_h1_noq_prompt(r, number, ["unknown"] * 4)
            noq_spos = [i for i, (a, b) in enumerate(zip(noq_true, noq_neutral, strict=True)) if a != b]
            require(
                len(noq_neutral) == H1_WIDTH and tuple(noq_spos) == H1_SLOTS,
                f"eval noq H1 drift bank={bank_id}",
            )
            pair_to_bank[pa["pair_idx"]] = (bank_id, 0)
            pair_to_bank[pb["pair_idx"]] = (bank_id, 1)
            banks.append(
                {
                    "bank_id": bank_id,
                    "number": number,
                    "pair_indices": [pa["pair_idx"], pb["pair_idx"]],
                    "words": words,
                    "labels": labels,
                    "perm_words": perm_words,
                    "perm_labels": perm_labels,
                    "donor_keys": donor_keys,
                    "perm_donor_keys": perm_donor_keys,
                    "opp_slots": opp_slots,
                    "noq_neutral": noq_neutral,
                }
            )
            for q, e in enumerate(entries):
                h1_id = bank_id * 4 + q
                opp_h1_id = bank_id * 4 + opp_slots[q]
                t_text, t_ids = render_h1_prompt(r, number, words, q)
                _, n_ids = render_h1_prompt(r, number, ["unknown"] * 4, q)
                spos = [i for i, (a, b) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b]
                require(
                    len(t_ids) == len(n_ids) == H1_WIDTH
                    and tuple(spos) == H1_SLOTS
                    and list(r.encode(t_text + " " + e["word"])) == t_ids + [e["token"]],
                    f"eval H1 drift bank={bank_id} q={q}",
                )
                donor_to_h1[e["step1_donor"]] = h1_id
                h1_rows.append(
                    {
                        "h1_id": h1_id,
                        "bank_id": bank_id,
                        "number": number,
                        "slot_q": q,
                        "opp_slot": opp_slots[q],
                        "opp_h1_id": opp_h1_id,
                        "pair_idx": e["pair_idx"],
                        "word": e["word"],
                        "label": e["label"],
                        "gold": e["token"],
                        "perm_word": perm_words[q],
                        "perm_label": perm_labels[q],
                        "perm_gold": tokens[perm_words[q]],
                        "true": t_ids,
                        "neutral": n_ids,
                        "slot_positions": spos,
                        "donor_keys": donor_keys,
                        "perm_donor_keys": perm_donor_keys,
                    }
                )

    h2_rows = []
    for idx, srow in enumerate(step1_rows):
        h1_id = donor_to_h1[srow["donor"]]
        h1 = h1_rows[h1_id]
        pair_idx = idx // 16
        bank_id, pair_in_bank = pair_to_bank[pair_idx]
        task = "copy" if idx % 2 == 0 else "category"
        options = srow["order"].split(" ")
        perm_word = h1["perm_word"]
        perm_label = h1["perm_label"]
        perm_gold = tokens[perm_word] if task == "copy" else tokens[perm_label]
        opp_idx = idx ^ 2
        opp_h1_id = donor_to_h1[step1_rows[opp_idx]["donor"]]
        require(
            opp_h1_id == h1["opp_h1_id"]
            and srow["neutral"] == step1_rows[opp_idx]["neutral"]
            and len(srow["true"]) == H2_LEN
            and srow["true"][H2_SLOT] == tokens[srow["word"]]
            and srow["neutral"][H2_SLOT] == 9788,
            f"eval H2 invariant drift row={idx}",
        )
        h2_rows.append(
            {
                "row_idx": idx,
                "pair_idx": pair_idx,
                "h2_number": 100 + pair_idx,
                "bank_id": bank_id,
                "pair_in_bank": pair_in_bank,
                "rotation": srow["rotation"],
                "order": srow["order"],
                "options": options,
                "position": srow["position"],
                "perm_position": options.index(perm_label),
                "task": task,
                "h1_id": h1_id,
                "opp_h1_id": opp_h1_id,
                "opponent_row": opp_idx,
                "word": srow["word"],
                "label": srow["label"],
                "gold": srow["gold"],
                "perm_word": perm_word,
                "perm_label": perm_label,
                "perm_gold": perm_gold,
                "true": srow["true"],
                "neutral": srow["neutral"],
            }
        )

    candidates = {
        "copy": [tokens[w] for w in eval_nouns],
        "category": [tokens[c] for c in CATEGORIES],
        "val_copy": [tokens[w] for w in val_words],
    }
    target_prefixes = {**train_tpref, **val_tpref}
    spans = {
        "h1_width": H1_WIDTH,
        "h1_slots": list(H1_SLOTS),
        "h2_len": H2_LEN,
        "h2_slot": H2_SLOT,
        "short_slot": SHORT_SLOT,
    }
    return {
        "tokens": tokens,
        "candidates": candidates,
        "spans": spans,
        "train_words": train_words,
        "val_words": val_words,
        "short_donors": short_donors,
        "target_prefixes": target_prefixes,
        "train_h2_neutral": train_h2_neut,
        "val_h2_neutral": val_h2_neut,
        "train_contexts": train_ctx,
        "val_contexts": val_ctx,
        "banks": banks,
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
        "audit": {
            "train_words_sha256": TRAIN_WORDS_SHA,
            "val_words_sha256": VAL_WORDS_SHA,
            "n_train_contexts": len(train_ctx),
            "n_val_contexts": len(val_ctx),
            "n_short_donors": len(short_donors),
            "n_target_prefixes": len(target_prefixes),
            "n_banks": N_BANKS,
            "n_h1": N_H1,
            "n_h2_rows": N_H2_ROWS,
            "step1_data_sha256": STEP1_DATA,
            "banks_sha256": digest(banks),
            "spans": spans,
        },
    }
