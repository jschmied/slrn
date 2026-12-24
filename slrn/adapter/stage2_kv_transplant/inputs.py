"""Reused Step 4a 30 disjoint banks, query-free H1 nulls, and frozen-receiver 960 Hop-2 rows."""

from random import Random

from ..bench import Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_latent_foldback.inputs import (
    COMPLEMENTARY_PAIRINGS,
    H1_SYSTEM,
    _cyclic_shift_plus1,
    render_h1_prompt,
)
from ..stage2_native_recon.inputs import SHORT_DONOR
from ..stage2_semantic_slot.inputs import POOLS, build as build_step1
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    EVAL_BANK_OFFSET,
    H1_COLON_POS,
    H1_MHAT_POS,
    H1_SLOTS,
    H1_WIDTH,
    H2_LEN,
    H2_PREFIX_LEN,
    H2_SLOT,
    H2_SUFFIX_LEN,
    LETTERS,
    N_BANKS,
    N_H1,
    N_H2_ROWS,
    OFFSET_LATENT,
    OFFSET_TEXT,
    SHORT_LEN,
    SHORT_SLOT,
    STEP1_DATA,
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


def build(tok):
    """Build Step 4c manifest: 30 disjoint banks, 120 H1 rows, 30 noq banks, 960 Step-1 H2 rows."""
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    eval_nouns = [w for cat in CATEGORIES for w in POOLS[cat]]
    eval_tokens = {}
    for w in [*eval_nouns, *CATEGORIES, *LETTERS, "unknown"]:
        (tok_id,) = r.encode(" " + w)
        require(
            r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"eval answer boundary drift for {w!r}",
        )
        eval_tokens[w] = tok_id
    require(
        len(set(eval_tokens.values())) == 129 and eval_tokens["unknown"] == 9788,
        "eval vocab drift",
    )

    step1_rows = eval_panel["rows"]
    require(len(step1_rows) == N_H2_ROWS, "step1 row count")
    pair_groups = {}
    for p in range(60):
        r0 = step1_rows[p * 16]
        r1 = step1_rows[p * 16 + 2]
        key = tuple(sorted((r0["label"], r1["label"])))
        entry = {
            "pair_idx": p,
            "h2_number": 100 + p,
            "members": [
                {
                    "role": 0,
                    "word": r0["word"],
                    "label": r0["label"],
                    "token": eval_tokens[r0["word"]],
                    "step1_donor": p * 16,
                },
                {
                    "role": 1,
                    "word": r1["word"],
                    "label": r1["label"],
                    "token": eval_tokens[r1["word"]],
                    "step1_donor": p * 16 + 2,
                },
            ],
        }
        pair_groups.setdefault(key, []).append(entry)
    require(
        len(pair_groups) == 6 and all(len(v) == 10 for v in pair_groups.values()),
        "step1 pair groups drift",
    )

    rng_bank = Random(BANK_SEED)
    short_donors = {}

    def register_short_donor(number, word, tok_id):
        key = f"{number}:{word}"
        if key not in short_donors:
            ids = list(r.encode(SHORT_DONOR.format(number=number, noun=word)))
            require(
                len(ids) == SHORT_LEN and ids[SHORT_SLOT] == tok_id,
                f"short donor boundary drift for {key}",
            )
            short_donors[key] = {
                "number": number,
                "word": word,
                "token": tok_id,
                "ids": ids,
            }
        return key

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
            require(
                len(set(words)) == 4 and set(labels) == set(CATEGORIES),
                f"bank {bank_id} category/word uniqueness",
            )
            perm_words = _cyclic_shift_plus1(words)
            perm_labels = _cyclic_shift_plus1(labels)
            donor_keys = [
                register_short_donor(number, e["word"], e["token"]) for e in entries
            ]
            perm_donor_keys = _cyclic_shift_plus1(donor_keys)
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]

            _, noq_true = render_h1_noq_prompt(r, number, words)
            _, noq_neutral = render_h1_noq_prompt(r, number, ["unknown"] * 4)
            noq_spos = [
                i for i, (a, b) in enumerate(zip(noq_true, noq_neutral, strict=True)) if a != b
            ]
            require(
                len(noq_true) == len(noq_neutral) == H1_WIDTH
                and tuple(noq_spos) == H1_SLOTS
                and [noq_true[p] for p in noq_spos] == [eval_tokens[w] for w in words]
                and [noq_neutral[p] for p in noq_spos] == [9788] * 4,
                f"noq H1 alignment drift bank={bank_id}",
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
                    "noq_true": noq_true,
                    "noq_neutral": noq_neutral,
                    "slot_positions": noq_spos,
                }
            )

            for q, e in enumerate(entries):
                h1_id = bank_id * 4 + q
                opp_h1_id = bank_id * 4 + opp_slots[q]
                t_text, t_ids = render_h1_prompt(r, number, words, q)
                _, n_ids = render_h1_prompt(r, number, ["unknown"] * 4, q)
                pt_text, pt_ids = render_h1_prompt(r, number, perm_words, q)
                spos = [i for i, (a, b) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b]
                pspos = [i for i, (a, b) in enumerate(zip(pt_ids, n_ids, strict=True)) if a != b]
                gold = e["token"]
                perm_gold = eval_tokens[perm_words[q]]
                require(
                    len(t_ids) == len(n_ids) == len(pt_ids) == H1_WIDTH
                    and tuple(spos) == H1_SLOTS
                    and spos == pspos
                    and [t_ids[p] for p in spos] == [eval_tokens[w] for w in words]
                    and [pt_ids[p] for p in spos] == [eval_tokens[w] for w in perm_words]
                    and [n_ids[p] for p in spos] == [9788] * 4
                    and list(r.encode(t_text + " " + e["word"])) == t_ids + [gold]
                    and list(r.encode(pt_text + " " + perm_words[q])) == pt_ids + [perm_gold]
                    and perm_words[q] != e["word"]
                    and perm_labels[q] != e["label"],
                    f"H1 alignment drift bank={bank_id} q={q}",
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
                        "pair_in_bank": e["pair_in_bank"],
                        "h2_number": 100 + e["pair_idx"],
                        "step1_donor": e["step1_donor"],
                        "word": e["word"],
                        "label": e["label"],
                        "gold": gold,
                        "perm_word": perm_words[q],
                        "perm_label": perm_labels[q],
                        "perm_gold": perm_gold,
                        "true": t_ids,
                        "neutral": n_ids,
                        "perm_true": pt_ids,
                        "slot_positions": spos,
                        "donor_keys": donor_keys,
                        "perm_donor_keys": perm_donor_keys,
                    }
                )

    require(
        len(banks) == N_BANKS
        and len(h1_rows) == N_H1
        and len(donor_to_h1) == N_H1
        and len({w for b in banks for w in b["words"]}) == N_H1,
        "eval bank coverage drift",
    )

    # Enrich Step-1's 960 Hop-2 rows, keeping ORIGINAL receiver prefix/suffix/order/quartets frozen (#4898).
    h2_rows = []
    h1_prefix45_neutral = {}
    for idx, srow in enumerate(step1_rows):
        h1_id = donor_to_h1[srow["donor"]]
        h1 = h1_rows[h1_id]
        pair_idx = idx // 16
        bank_id, pair_in_bank = pair_to_bank[pair_idx]
        require(
            bank_id == h1["bank_id"]
            and len(srow["true"]) == H2_LEN
            and len(srow["neutral"]) == H2_LEN
            and srow["true"][H2_SLOT] == eval_tokens[srow["word"]]
            and srow["neutral"][H2_SLOT] == 9788
            and srow["true"][:H2_SLOT] == srow["neutral"][:H2_SLOT]
            and srow["true"][H2_SLOT + 1 :] == srow["neutral"][H2_SLOT + 1 :],
            f"H2 alignment drift row={idx}",
        )
        task = "copy" if idx % 2 == 0 else "category"
        options = srow["order"].split(" ")
        perm_word = h1["perm_word"]
        perm_label = h1["perm_label"]
        perm_gold = eval_tokens[perm_word] if task == "copy" else eval_tokens[perm_label]
        perm_position = options.index(perm_label)
        opp_idx = idx ^ 2
        opp_h1_id = donor_to_h1[step1_rows[opp_idx]["donor"]]
        neutral45 = srow["neutral"][:H2_PREFIX_LEN]
        suffix22 = srow["neutral"][H2_PREFIX_LEN:]
        require(
            opp_h1_id == h1["opp_h1_id"]
            and len(neutral45) == H2_PREFIX_LEN
            and len(suffix22) == H2_SUFFIX_LEN
            and srow["neutral"] == step1_rows[opp_idx]["neutral"]
            and eval_tokens[srow["word"]] not in neutral45
            and eval_tokens[srow["word"]] not in suffix22
            and eval_tokens[perm_word] not in neutral45
            and eval_tokens[perm_word] not in suffix22,
            f"H2 neutral/exclusion invariant failed row={idx}",
        )
        if h1_id in h1_prefix45_neutral:
            require(h1_prefix45_neutral[h1_id] == neutral45, f"prefix45 drift h1={h1_id}")
        else:
            h1_prefix45_neutral[h1_id] = neutral45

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
                "perm_position": perm_position,
                "task": task,
                "h1_id": h1_id,
                "opp_h1_id": opp_h1_id,
                "opponent_row": opp_idx,
                "word": srow["word"],
                "word_token": eval_tokens[srow["word"]],
                "label": srow["label"],
                "provenance": srow["provenance"],
                "gold": srow["gold"],
                "perm_word": perm_word,
                "perm_word_token": eval_tokens[perm_word],
                "perm_label": perm_label,
                "perm_gold": perm_gold,
                "neutral45": neutral45,
                "suffix22": suffix22,
                "true": srow["true"],
                "neutral": srow["neutral"],
            }
        )

    require(len(h1_prefix45_neutral) == N_H1, "missing h1 prefix45")
    for h1 in h1_rows:
        h1["h2_neutral45"] = h1_prefix45_neutral[h1["h1_id"]]
        opp = h1_rows[h1["opp_h1_id"]]
        require(
            h1["h2_neutral45"] == h1_prefix45_neutral[opp["h1_id"]],
            f"opposing h1 prefix45 mismatch h1={h1['h1_id']}",
        )

    spans = {
        "h1_width": H1_WIDTH,
        "h1_slots": list(H1_SLOTS),
        "h1_colon_pos": H1_COLON_POS,
        "h1_mhat_pos": H1_MHAT_POS,
        "h2_len": H2_LEN,
        "h2_slot": H2_SLOT,
        "h2_prefix_len": H2_PREFIX_LEN,
        "h2_suffix_len": H2_SUFFIX_LEN,
        "offset_native": 0,
        "offset_latent": OFFSET_LATENT,
        "offset_text": OFFSET_TEXT,
    }
    candidates = {
        "copy": [eval_tokens[w] for w in eval_nouns],
        "category": [eval_tokens[c] for c in CATEGORIES],
    }
    audit = {
        "n_eval_nouns": len(eval_nouns),
        "n_banks": N_BANKS,
        "n_h1": N_H1,
        "n_h2_rows": N_H2_ROWS,
        "n_short_donors": len(short_donors),
        "single_token_verified": True,
        "spans": spans,
        "step1_data_sha256": STEP1_DATA,
        "banks_sha256": digest(banks),
    }
    return {
        "eval_tokens": eval_tokens,
        "candidates": candidates,
        "spans": spans,
        "short_donors": short_donors,
        "banks": banks,
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
        "audit": audit,
    }
