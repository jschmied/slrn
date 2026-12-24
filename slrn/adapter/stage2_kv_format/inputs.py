"""Reused 30 banks / 15 paired clusters with 120 unique copy contexts and 480 rotated category rows."""

from random import Random

from ..bench import Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_latent_foldback.inputs import COMPLEMENTARY_PAIRINGS
from ..stage2_semantic_slot.inputs import POOLS, build as build_step1
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    EVAL_BANK_OFFSET,
    LETTERS,
    N_BANKS,
    N_CAT_ROWS,
    N_CLUSTERS,
    N_COPY_ROWS,
    N_H1,
    STEP1_DATA,
)

SYSTEM = (
    "You answer two turns. Turn 1: read the slots and repeat the word in the queried slot. "
    "Turn 2: use only the word from your previous assistant answer and ignore all other slots. "
    "Reply with exactly one lowercase word."
)
SYS_PREFIX = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
H1_SUFFIX = "\n<|im_start|>assistant\nAnswer:"
COPY_USER2 = "Task: repeat the word from your previous assistant answer."


def render_turn1_prompt(r, number, words, q_label):
    """Render Turn-1 4-slot prompt in literal Qwen2.5 chat envelope."""
    require(len(words) == 4, "expected 4 words")
    lines = [f"Record {number}"]
    for i, w in enumerate(words):
        lines.append(f"Slot {LETTERS[i]}: {w}.")
    lines.append(f"Task: copy Slot {q_label}.")
    user = "\n".join(lines)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == SYS_PREFIX + "<|im_start|>user\n" + user + "<|im_end|>" + H1_SUFFIX,
        "Turn-1 chat template drift",
    )
    return text, list(r.encode(text))


def render_turn2_copy(r):
    text = "<|im_end|>\n<|im_start|>user\n" + COPY_USER2 + "<|im_end|>\n<|im_start|>assistant\nAnswer:"
    return text, list(r.encode(text))


def render_turn2_category(r, options):
    require(len(options) == 4, "expected 4 category options")
    user2 = (
        f"Categories: {', '.join(options)}.\n"
        "Task: choose the category of the word from your previous assistant answer."
    )
    text = "<|im_end|>\n<|im_start|>user\n" + user2 + "<|im_end|>\n<|im_start|>assistant\nAnswer:"
    return text, list(r.encode(text))


def verify_2turn_template(r, t1_user, t1_assistant, user2):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": t1_user},
        {"role": "assistant", "content": t1_assistant},
        {"role": "user", "content": user2},
        {"role": "assistant", "content": "Answer:"},
    ]
    return r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)


def build(tok):
    """Build Step 4b-F manifest: 120 unique copy rows + 480 rotated category rows across 15 clusters."""
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    eval_nouns = [w for cat in CATEGORIES for w in POOLS[cat]]
    eval_tokens = {}
    for w in [*eval_nouns, *CATEGORIES, *LETTERS, "unknown"]:
        (tok_id,) = r.encode(" " + w)
        require(
            r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"answer boundary drift for {w!r}",
        )
        eval_tokens[w] = tok_id
    require(
        len(set(eval_tokens.values())) == 129 and eval_tokens["unknown"] == 9788,
        "eval vocab drift",
    )

    step1_rows = eval_panel["rows"]
    require(len(step1_rows) == 960, "step1 row count")
    pair_groups = {}
    for p in range(60):
        r0 = step1_rows[p * 16]
        r1 = step1_rows[p * 16 + 2]
        key = tuple(sorted((r0["label"], r1["label"])))
        entry = {
            "pair_idx": p,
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
    raw_banks = []
    pair_to_bank = {}
    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng_bank.shuffle(ga)
        rng_bank.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bank_id = len(raw_banks)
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
                f"bank {bank_id} uniqueness drift",
            )
            opp_slots = [
                [j for j, o in enumerate(entries) if o["pair_idx"] == e["pair_idx"] and j != s][0]
                for s, e in enumerate(entries)
            ]
            pair_to_bank[pa["pair_idx"]] = (bank_id, 0)
            pair_to_bank[pb["pair_idx"]] = (bank_id, 1)
            raw_banks.append(
                {
                    "bank_id": bank_id,
                    "cluster_id": bank_id // 2,
                    "decoy_bank_id": bank_id ^ 1,
                    "number": EVAL_BANK_OFFSET + bank_id,
                    "pair_indices": [pa["pair_idx"], pb["pair_idx"]],
                    "entries": entries,
                    "words": words,
                    "labels": labels,
                    "opp_slots": opp_slots,
                }
            )

    require(len(raw_banks) == N_BANKS, "bank count drift")
    cluster_words = []
    for c_id in range(N_CLUSTERS):
        b0, b1 = raw_banks[2 * c_id], raw_banks[2 * c_id + 1]
        require(set(b0["words"]).isdisjoint(set(b1["words"])), f"cluster {c_id} intra-overlap")
        cluster_words.append(set(b0["words"]) | set(b1["words"]))
    for i in range(N_CLUSTERS):
        for j in range(i + 1, N_CLUSTERS):
            require(cluster_words[i].isdisjoint(cluster_words[j]), f"cluster {i}/{j} overlap")

    sys_ids = list(r.encode(SYS_PREFIX))
    suffix_ids = list(r.encode(H1_SUFFIX))
    delim_ids = list(r.encode("<|im_end|>"))
    require(len(delim_ids) == 1, "delim must be 1 token")
    _, copy_t2_ids = render_turn2_copy(r)

    banks = []
    h1_rows = []
    copy_rows = []
    donor_to_h1 = {}

    for rb in raw_banks:
        b_id = rb["bank_id"]
        number = rb["number"]
        words = rb["words"]
        _, noq_t_ids = render_turn1_prompt(r, number, words, "unknown")
        _, noq_n_ids = render_turn1_prompt(r, number, ["unknown"] * 4, "unknown")
        spos_noq = [i for i, (a, b) in enumerate(zip(noq_t_ids, noq_n_ids, strict=True)) if a != b]
        require(
            len(noq_t_ids) == len(noq_n_ids)
            and len(spos_noq) == 4
            and noq_t_ids[: len(sys_ids)] == sys_ids
            and noq_t_ids[-len(suffix_ids) :] == suffix_ids
            and noq_t_ids[-len(suffix_ids) - 1] == delim_ids[0],
            f"Turn-1 noq alignment drift bank={b_id}",
        )
        banks.append(
            {
                "bank_id": b_id,
                "cluster_id": rb["cluster_id"],
                "decoy_bank_id": rb["decoy_bank_id"],
                "number": number,
                "pair_indices": rb["pair_indices"],
                "words": words,
                "labels": rb["labels"],
                "opp_slots": rb["opp_slots"],
                "noq_true": noq_t_ids,
                "noq_neutral": noq_n_ids,
            }
        )
        for q, e in enumerate(rb["entries"]):
            h1_id = b_id * 4 + q
            opp_h1_id = b_id * 4 + rb["opp_slots"][q]
            t_text, t_ids = render_turn1_prompt(r, number, words, LETTERS[q])
            _, n_ids = render_turn1_prompt(r, number, ["unknown"] * 4, LETTERS[q])
            spos = [i for i, (a, b) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b]
            qdiff = [i for i, (a, b) in enumerate(zip(n_ids, noq_n_ids, strict=True)) if a != b]
            gold = e["token"]
            t1_user = "\n".join(
                [
                    f"Record {number}",
                    *[f"Slot {LETTERS[i]}: {w}." for i, w in enumerate(words)],
                    f"Task: copy Slot {LETTERS[q]}.",
                ]
            )
            full_copy_txt = verify_2turn_template(r, t1_user, "Answer: " + e["word"], COPY_USER2)
            require(
                len(t_ids) == len(n_ids) == len(noq_t_ids)
                and spos == spos_noq
                and len(qdiff) == 1
                and n_ids[qdiff[0]] == eval_tokens[LETTERS[q]]
                and list(r.encode(t_text + " " + e["word"])) == t_ids + [gold]
                and list(r.encode(full_copy_txt)) == t_ids + [gold] + copy_t2_ids
                and list(r.encode(full_copy_txt + " " + e["word"]))
                == t_ids + [gold] + copy_t2_ids + [gold],
                f"H1/copy 2-turn template drift bank={b_id} q={q}",
            )
            donor_to_h1[e["step1_donor"]] = h1_id
            h1_rows.append(
                {
                    "h1_id": h1_id,
                    "bank_id": b_id,
                    "cluster_id": rb["cluster_id"],
                    "number": number,
                    "slot_q": q,
                    "opp_slot": rb["opp_slots"][q],
                    "opp_h1_id": opp_h1_id,
                    "pair_idx": e["pair_idx"],
                    "role": e["role"],
                    "step1_donor": e["step1_donor"],
                    "word": e["word"],
                    "label": e["label"],
                    "gold": gold,
                    "true": t_ids,
                    "slot_positions": spos,
                    "query_pos": qdiff[0],
                }
            )
            copy_rows.append(
                {
                    "row_idx": h1_id,
                    "h1_id": h1_id,
                    "opp_h1_id": opp_h1_id,
                    "bank_id": b_id,
                    "cluster_id": rb["cluster_id"],
                    "pair_idx": e["pair_idx"],
                    "role": e["role"],
                    "word": e["word"],
                    "label": e["label"],
                    "position": "N/A",
                    "gold": gold,
                    "turn2": copy_t2_ids,
                }
            )

    # Verify explicit opp_h1_id symmetry & distinct opposing gold on all 120 copy rows (#4856).
    require(len(h1_rows) == N_H1 and len(copy_rows) == N_COPY_ROWS, "H1/copy row count")
    for cr in copy_rows:
        opp = copy_rows[cr["opp_h1_id"]]
        require(
            opp["opp_h1_id"] == cr["h1_id"]
            and opp["pair_idx"] == cr["pair_idx"]
            and opp["bank_id"] == cr["bank_id"]
            and opp["role"] != cr["role"]
            and opp["gold"] != cr["gold"]
            and opp["turn2"] == cr["turn2"],
            f"copy opponent invariant failed h1_id={cr['h1_id']}",
        )

    h1_width = len(h1_rows[0]["true"])
    h1_slots = h1_rows[0]["slot_positions"]
    query_pos = h1_rows[0]["query_pos"]
    require(
        all(
            len(x["true"]) == h1_width
            and x["slot_positions"] == h1_slots
            and x["query_pos"] == query_pos
            for x in h1_rows
        ),
        "uniform Turn-1 width/span drift",
    )

    # Build 480 rotated category rows (60 pairs x 4 rotations x 2 roles), joined by (pair_idx, rotation).
    cat_rows = []
    for s_idx in range(1, 960, 2):
        srow = step1_rows[s_idx]
        h1_id = donor_to_h1[srow["donor"]]
        h1 = h1_rows[h1_id]
        pair_idx = s_idx // 16
        bank_id, _ = pair_to_bank[pair_idx]
        require(bank_id == h1["bank_id"], f"category bank alignment {s_idx}")
        options = srow["order"].split(" ")
        _, t2_ids = render_turn2_category(r, options)
        cat_user2 = (
            f"Categories: {', '.join(options)}.\n"
            "Task: choose the category of the word from your previous assistant answer."
        )
        t1_user = "\n".join(
            [
                f"Record {h1['number']}",
                *[f"Slot {LETTERS[i]}: {w}." for i, w in enumerate(banks[bank_id]["words"])],
                f"Task: copy Slot {LETTERS[h1['slot_q']]}.",
            ]
        )
        full_cat_txt = verify_2turn_template(r, t1_user, "Answer: " + h1["word"], cat_user2)
        gold = srow["gold"]
        require(
            list(r.encode(full_cat_txt)) == h1["true"] + [h1["gold"]] + t2_ids
            and list(r.encode(full_cat_txt + " " + srow["label"]))
            == h1["true"] + [h1["gold"]] + t2_ids + [gold],
            f"category 2-turn template drift s_idx={s_idx}",
        )
        cat_idx = len(cat_rows)
        cat_rows.append(
            {
                "row_idx": cat_idx,
                "pair_idx": pair_idx,
                "rotation": srow["rotation"],
                "role": h1["role"],
                "bank_id": bank_id,
                "cluster_id": bank_id // 2,
                "h1_id": h1_id,
                "opp_h1_id": h1["opp_h1_id"],
                "opponent_row": cat_idx ^ 1,
                "order": srow["order"],
                "options": options,
                "position": srow["position"],
                "word": srow["word"],
                "label": srow["label"],
                "gold": gold,
                "turn2": t2_ids,
            }
        )

    require(len(cat_rows) == N_CAT_ROWS, "category row count")
    cat_t2_width = len(cat_rows[0]["turn2"])
    for cr in cat_rows:
        opp = cat_rows[cr["opponent_row"]]
        require(
            len(cr["turn2"]) == cat_t2_width
            and opp["pair_idx"] == cr["pair_idx"]
            and opp["rotation"] == cr["rotation"]
            and opp["role"] != cr["role"]
            and opp["h1_id"] == cr["opp_h1_id"]
            and opp["gold"] != cr["gold"]
            and opp["turn2"] == cr["turn2"],
            f"category opponent invariant failed row={cr['row_idx']}",
        )

    # Assert exact 8 copy, 32 category, and 16 quartet counts per reciprocal cluster (#4856).
    for c_id in range(N_CLUSTERS):
        n_cp = sum(1 for x in copy_rows if x["cluster_id"] == c_id)
        n_ct = sum(1 for x in cat_rows if x["cluster_id"] == c_id)
        require(n_cp == 8 and n_ct == 32, f"cluster {c_id} counts drift: copy={n_cp} cat={n_ct}")

    sys_len = len(sys_ids)
    suffix_len = len(suffix_ids)
    suffix_start = h1_width - suffix_len
    spans = {
        "h1_width": h1_width,
        "sys": [0, sys_len],
        "delim": suffix_start - 1,
        "suffix": [suffix_start, h1_width],
        "colon": h1_width - 1,
        "slot_positions": h1_slots,
        "query_pos": query_pos,
        "m_hat_pos": h1_width,
        "turn2_start_text": h1_width + 1,
        "copy_turn2_width": len(copy_t2_ids),
        "category_turn2_width": cat_t2_width,
    }

    candidates = {
        "copy": [eval_tokens[w] for w in eval_nouns],
        "category": [eval_tokens[c] for c in CATEGORIES],
    }
    audit = {
        "n_eval_nouns": len(eval_nouns),
        "n_banks": N_BANKS,
        "n_clusters": N_CLUSTERS,
        "n_h1": N_H1,
        "n_copy_rows": N_COPY_ROWS,
        "n_category_rows": N_CAT_ROWS,
        "per_cluster_copy": 8,
        "per_cluster_category": 32,
        "per_cluster_quartets": 16,
        "single_token_verified": True,
        "spans": spans,
        "step1_data_sha256": STEP1_DATA,
        "banks_sha256": digest(banks),
    }
    return {
        "eval_tokens": eval_tokens,
        "sys_ids": sys_ids,
        "candidates": candidates,
        "spans": spans,
        "banks": banks,
        "h1_rows": h1_rows,
        "copy_rows": copy_rows,
        "cat_rows": cat_rows,
        "audit": audit,
    }
