"""Reused Step 4a 30 disjoint banks, 15 reciprocal decoy pairs (b ^ 1), and 2-turn K/V spans."""

from random import Random

from ..bench import Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_latent_foldback.inputs import COMPLEMENTARY_PAIRINGS, _cyclic_shift_plus1
from ..stage2_native_recon.inputs import SHORT_DONOR
from ..stage2_semantic_slot.inputs import POOLS, build as build_step1
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    DECOY_NUMBER,
    EVAL_BANK_OFFSET,
    LETTERS,
    N_BANKS,
    N_CLUSTERS,
    N_H1,
    N_H2_ROWS,
    SHORT_LEN,
    SHORT_SLOT,
    STEP1_DATA,
)

SYSTEM = (
    "Read the slots. In turn 1, repeat the word in the queried slot. "
    "In turn 2, for copy repeat that selected word, and for category choose its "
    "category from the list. Reply with exactly one lowercase word."
)
SYS_PREFIX = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
H1_SUFFIX = "\n<|im_start|>assistant\nAnswer:"


def render_turn1_prompt(r, number, words, q_label):
    """Render Turn-1 4-slot prompt in literal Qwen2.5 chat envelope (q_label in A..D or 'unknown')."""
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


def render_single_turn1_prompt(r, number, word):
    """Render 1-word Hop-1 prompt sharing the exact Step 4b system prompt."""
    user = f"Record {number}\nWord: {word}.\nTask: copy."
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == SYS_PREFIX + "<|im_start|>user\n" + user + "<|im_end|>" + H1_SUFFIX,
        "SINGLE Turn-1 chat template drift",
    )
    return text, list(r.encode(text))


def render_turn2_suffix(r, options, task):
    """Render literal Turn-2 continuation appended immediately after Turn-1 Answer: (or Answer: {m})."""
    require(task in ("copy", "category") and len(options) == 4, "invalid Turn-2 args")
    user2 = f"Categories: {', '.join(options)}.\nTask: {task}."
    text = "<|im_end|>\n<|im_start|>user\n" + user2 + "<|im_end|>\n<|im_start|>assistant\nAnswer:"
    return text, list(r.encode(text))


def verify_2turn_template(r, t1_user, t1_assistant, options, task):
    """Verify full 2-turn string matches apply_chat_template byte-for-byte."""
    user2 = f"Categories: {', '.join(options)}.\nTask: {task}."
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": t1_user},
        {"role": "assistant", "content": t1_assistant},
        {"role": "user", "content": user2},
        {"role": "assistant", "content": "Answer:"},
    ]
    return r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)


def build(tok):
    """Build complete Step 4b manifest reusing Step 4a banks with 15 reciprocal decoy pairs."""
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

    # Group Step 1's 60 pairs and reproduce Step 4a's exact 30 banks (BANK_SEED = 240).
    step1_rows = eval_panel["rows"]
    require(len(step1_rows) == N_H2_ROWS, "step1 row count")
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

    raw_banks = []
    pair_to_bank = {}
    for key_a, key_b in COMPLEMENTARY_PAIRINGS:
        ga = pair_groups[key_a].copy()
        gb = pair_groups[key_b].copy()
        rng_bank.shuffle(ga)
        rng_bank.shuffle(gb)
        for pa, pb in zip(ga, gb, strict=True):
            bank_id = len(raw_banks)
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
                    "number": number,
                    "pair_indices": [pa["pair_idx"], pb["pair_idx"]],
                    "entries": entries,
                    "words": words,
                    "labels": labels,
                    "opp_slots": opp_slots,
                }
            )

    # Verify 15 strictly disjoint reciprocal decoy pairs (b ^ 1).
    require(len(raw_banks) == N_BANKS, "bank count drift")
    cluster_word_sets = []
    for c_id in range(N_CLUSTERS):
        b0 = raw_banks[2 * c_id]
        b1 = raw_banks[2 * c_id + 1]
        require(
            b0["decoy_bank_id"] == b1["bank_id"]
            and b1["decoy_bank_id"] == b0["bank_id"]
            and set(b0["words"]).isdisjoint(set(b1["words"])),
            f"reciprocal decoy pair {c_id} overlap",
        )
        cluster_word_sets.append(set(b0["words"]) | set(b1["words"]))
    for i in range(N_CLUSTERS):
        for j in range(i + 1, N_CLUSTERS):
            require(
                cluster_word_sets[i].isdisjoint(cluster_word_sets[j]),
                f"cross-cluster overlap {i}/{j}",
            )

    # Compute exact span boundaries on Turn-1 template.
    sys_ids = list(r.encode(SYS_PREFIX))
    suffix_ids = list(r.encode(H1_SUFFIX))
    delim_ids = list(r.encode("<|im_end|>"))
    require(len(delim_ids) == 1, "delim must be 1 token")

    banks = []
    h1_rows = []
    single_rows = []
    donor_to_h1 = {}

    for rb in raw_banks:
        b_id = rb["bank_id"]
        d_id = rb["decoy_bank_id"]
        number = rb["number"]
        words = rb["words"]
        labels = rb["labels"]
        decoy_words = raw_banks[d_id]["words"]
        decoy_labels = raw_banks[d_id]["labels"]
        perm_words = _cyclic_shift_plus1(words)
        perm_labels = _cyclic_shift_plus1(labels)

        donor_keys = [register_short_donor(number, w, eval_tokens[w]) for w in words]
        perm_donor_keys = _cyclic_shift_plus1(donor_keys)
        # Fixed decoy donor number 799 (#4809)!
        decoy_donor_keys = [
            register_short_donor(DECOY_NUMBER, w, eval_tokens[w]) for w in decoy_words
        ]

        # Query-free real bank prefix (for KV-NULL-1B, KV-NULL-MULTI, KV-RECOMP-PROBE, KV-NOQ-SAMEBANK).
        noq_t_text, noq_t_ids = render_turn1_prompt(r, number, words, "unknown")
        _, noq_n_ids = render_turn1_prompt(r, number, ["unknown"] * 4, "unknown")
        # Fixed query-free decoy prefix (Record 799, Slot unknown., decoy bank B_decoy).
        _, decoy_n_ids = render_turn1_prompt(r, DECOY_NUMBER, ["unknown"] * 4, "unknown")
        _, decoy_t_ids = render_turn1_prompt(r, DECOY_NUMBER, decoy_words, "unknown")

        spos_noq = [i for i, (a, b) in enumerate(zip(noq_t_ids, noq_n_ids, strict=True)) if a != b]
        spos_dec = [i for i, (a, b) in enumerate(zip(decoy_t_ids, decoy_n_ids, strict=True)) if a != b]
        require(
            len(noq_t_ids) == len(noq_n_ids) == len(decoy_n_ids) == len(decoy_t_ids)
            and spos_noq == spos_dec
            and len(spos_noq) == 4
            and noq_n_ids[: len(sys_ids)] == sys_ids
            and decoy_n_ids[: len(sys_ids)] == sys_ids
            and noq_n_ids[-len(suffix_ids) :] == suffix_ids
            and decoy_n_ids[-len(suffix_ids) :] == suffix_ids
            and noq_n_ids[-len(suffix_ids) - 1] == delim_ids[0]
            and decoy_n_ids[-len(suffix_ids) - 1] == delim_ids[0],
            f"Turn-1 noq/decoy alignment drift bank={b_id}",
        )

        banks.append(
            {
                "bank_id": b_id,
                "cluster_id": rb["cluster_id"],
                "decoy_bank_id": d_id,
                "number": number,
                "pair_indices": rb["pair_indices"],
                "words": words,
                "labels": labels,
                "perm_words": perm_words,
                "perm_labels": perm_labels,
                "decoy_words": decoy_words,
                "decoy_labels": decoy_labels,
                "donor_keys": donor_keys,
                "perm_donor_keys": perm_donor_keys,
                "decoy_donor_keys": decoy_donor_keys,
                "opp_slots": rb["opp_slots"],
                "noq_true": noq_t_ids,
                "noq_neutral": noq_n_ids,
                "decoy_neutral": decoy_n_ids,
                "decoy_true": decoy_t_ids,
            }
        )

        for q, e in enumerate(rb["entries"]):
            h1_id = b_id * 4 + q
            opp_h1_id = b_id * 4 + rb["opp_slots"][q]
            t_text, t_ids = render_turn1_prompt(r, number, words, LETTERS[q])
            _, n_ids = render_turn1_prompt(r, number, ["unknown"] * 4, LETTERS[q])
            pt_text, pt_ids = render_turn1_prompt(r, number, perm_words, LETTERS[q])
            spos = [i for i, (a, b) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b]
            qdiff = [i for i, (a, b) in enumerate(zip(n_ids, noq_n_ids, strict=True)) if a != b]
            gold = e["token"]
            perm_gold = eval_tokens[perm_words[q]]
            require(
                len(t_ids) == len(n_ids) == len(pt_ids) == len(noq_n_ids)
                and spos == spos_noq
                and len(qdiff) == 1
                and n_ids[qdiff[0]] == eval_tokens[LETTERS[q]]
                and noq_n_ids[qdiff[0]] == 9788
                and t_ids[: len(sys_ids)] == sys_ids
                and t_ids[-len(suffix_ids) :] == suffix_ids
                and t_ids[-len(suffix_ids) - 1] == delim_ids[0]
                and list(r.encode(t_text + " " + e["word"])) == t_ids + [gold]
                and list(r.encode(pt_text + " " + perm_words[q])) == pt_ids + [perm_gold]
                and perm_words[q] != e["word"]
                and perm_labels[q] != e["label"],
                f"H1 prompt span drift bank={b_id} q={q}",
            )
            donor_to_h1[e["step1_donor"]] = h1_id
            h1_rows.append(
                {
                    "h1_id": h1_id,
                    "bank_id": b_id,
                    "cluster_id": rb["cluster_id"],
                    "decoy_bank_id": d_id,
                    "number": number,
                    "slot_q": q,
                    "opp_slot": rb["opp_slots"][q],
                    "opp_h1_id": opp_h1_id,
                    "pair_idx": e["pair_idx"],
                    "pair_in_bank": e["pair_in_bank"],
                    "step1_donor": e["step1_donor"],
                    "word": e["word"],
                    "label": e["label"],
                    "gold": gold,
                    "perm_word": perm_words[q],
                    "perm_label": perm_labels[q],
                    "perm_gold": perm_gold,
                    "decoy_word": decoy_words[q],
                    "decoy_label": decoy_labels[q],
                    "true": t_ids,
                    "neutral": n_ids,
                    "perm_true": pt_ids,
                    "slot_positions": spos,
                    "query_pos": qdiff[0],
                    "donor_keys": donor_keys,
                    "perm_donor_keys": perm_donor_keys,
                    "decoy_donor_keys": decoy_donor_keys,
                }
            )

            s_text, s_ids = render_single_turn1_prompt(r, number, e["word"])
            require(
                s_ids[: len(sys_ids)] == sys_ids
                and s_ids[-len(suffix_ids) :] == suffix_ids
                and list(r.encode(s_text + " " + e["word"])) == s_ids + [gold],
                f"SINGLE prompt drift bank={b_id} q={q}",
            )
            single_rows.append(
                {
                    "h1_id": h1_id,
                    "bank_id": b_id,
                    "cluster_id": rb["cluster_id"],
                    "number": number,
                    "word": e["word"],
                    "label": e["label"],
                    "gold": gold,
                    "true": s_ids,
                }
            )

    h1_width = len(h1_rows[0]["true"])
    h1_slots = h1_rows[0]["slot_positions"]
    query_pos = h1_rows[0]["query_pos"]
    single_width = len(single_rows[0]["true"])
    require(
        len(h1_rows) == N_H1
        and len(single_rows) == N_H1
        and all(
            len(x["true"]) == h1_width
            and x["slot_positions"] == h1_slots
            and x["query_pos"] == query_pos
            for x in h1_rows
        )
        and all(len(x["true"]) == single_width for x in single_rows),
        "uniform Turn-1 width/span drift",
    )

    # Exact zero-based Turn-1 span coordinates.
    sys_len = len(sys_ids)
    suffix_len = len(suffix_ids)
    suffix_start = h1_width - suffix_len
    delim_pos = suffix_start - 1
    colon_pos = h1_width - 1
    # Query span runs from "Task:" start up to delim_pos (exclusive of delim_pos).
    q_marker = list(r.encode("Task:"))
    # Locate "Task:" immediately preceding query_pos.
    q_start = None
    for pos in range(h1_slots[-1] + 1, query_pos):
        if h1_rows[0]["neutral"][pos : pos + len(q_marker)] == q_marker:
            q_start = pos
            break
    require(q_start is not None and sys_len < q_start < delim_pos, "query span boundary")
    spans = {
        "h1_width": h1_width,
        "sys": [0, sys_len],
        "bank": [sys_len, q_start],
        "query": [q_start, delim_pos],
        "delim": delim_pos,
        "suffix": [suffix_start, h1_width],
        "colon": colon_pos,
        "slot_positions": h1_slots,
        "query_pos": query_pos,
        "single_width": single_width,
        "single_colon": single_width - 1,
    }

    # Build 960 Turn-2 rows (uniform width across copy & category, exact 2-turn template verified).
    h2_rows = []
    for idx, srow in enumerate(step1_rows):
        h1_id = donor_to_h1[srow["donor"]]
        h1 = h1_rows[h1_id]
        pair_idx = idx // 16
        bank_id, pair_in_bank = pair_to_bank[pair_idx]
        require(bank_id == h1["bank_id"], f"bank alignment row={idx}")
        task = "copy" if idx % 2 == 0 else "category"
        options = srow["order"].split(" ")
        t2_text, t2_ids = render_turn2_suffix(r, options, task)
        gold = srow["gold"]
        answer = srow["word"] if task == "copy" else srow["label"]
        perm_word = h1["perm_word"]
        perm_label = h1["perm_label"]
        perm_gold = eval_tokens[perm_word] if task == "copy" else eval_tokens[perm_label]
        decoy_word = h1["decoy_word"]
        decoy_label = h1["decoy_label"]
        decoy_gold = eval_tokens[decoy_word] if task == "copy" else eval_tokens[decoy_label]

        # Verify byte-exact 2-turn chat template and tokenization boundary (empty & literal answer).
        t1_user = "\n".join(
            [
                f"Record {h1['number']}",
                *[f"Slot {LETTERS[i]}: {w}." for i, w in enumerate(banks[bank_id]["words"])],
                f"Task: copy Slot {LETTERS[h1['slot_q']]}.",
            ]
        )
        full_latent_txt = verify_2turn_template(r, t1_user, "Answer:", options, task)
        full_text_txt = verify_2turn_template(
            r, t1_user, "Answer: " + h1["word"], options, task
        )
        require(
            list(r.encode(full_latent_txt)) == h1["true"] + t2_ids
            and list(r.encode(full_text_txt)) == h1["true"] + [h1["gold"]] + t2_ids
            and list(r.encode(full_text_txt + " " + answer))
            == h1["true"] + [h1["gold"]] + t2_ids + [gold],
            f"2-turn chat template boundary drift row={idx}",
        )
        opp_idx = idx ^ 2
        opp_h1_id = donor_to_h1[step1_rows[opp_idx]["donor"]]
        require(opp_h1_id == h1["opp_h1_id"], f"opponent h1 mismatch row={idx}")
        h2_rows.append(
            {
                "row_idx": idx,
                "pair_idx": pair_idx,
                "bank_id": bank_id,
                "cluster_id": bank_id // 2,
                "decoy_bank_id": bank_id ^ 1,
                "pair_in_bank": pair_in_bank,
                "rotation": srow["rotation"],
                "order": srow["order"],
                "options": options,
                "position": srow["position"],
                "task": task,
                "h1_id": h1_id,
                "opp_h1_id": opp_h1_id,
                "opponent_row": opp_idx,
                "word": srow["word"],
                "label": srow["label"],
                "provenance": srow["provenance"],
                "gold": gold,
                "perm_word": perm_word,
                "perm_label": perm_label,
                "perm_gold": perm_gold,
                "decoy_word": decoy_word,
                "decoy_label": decoy_label,
                "decoy_gold": decoy_gold,
                "turn2": t2_ids,
            }
        )

    t2_width = len(h2_rows[0]["turn2"])
    require(
        all(len(row["turn2"]) == t2_width for row in h2_rows)
        and all(
            h2_rows[i]["turn2"] == h2_rows[i ^ 2]["turn2"] for i in range(N_H2_ROWS)
        ),
        "Turn-2 uniform width or opposing receiver identity drift",
    )
    spans["turn2_width"] = t2_width
    spans["turn2_start_latent"] = h1_width
    spans["turn2_start_text"] = h1_width + 1
    spans["single_turn2_start"] = single_width

    candidates = {
        "copy": [eval_tokens[w] for w in eval_nouns],
        "category": [eval_tokens[c] for c in CATEGORIES],
    }
    audit = {
        "n_eval_nouns": len(eval_nouns),
        "n_banks": len(banks),
        "n_clusters": N_CLUSTERS,
        "n_h1": len(h1_rows),
        "n_h2_rows": len(h2_rows),
        "decoy_number": DECOY_NUMBER,
        "all_clusters_disjoint": True,
        "all_reciprocal_pairs_disjoint": True,
        "single_token_verified": True,
        "short_donors_verified": len(short_donors),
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
        "single_rows": single_rows,
        "h2_rows": h2_rows,
        "short_donors": short_donors,
        "audit": audit,
    }
