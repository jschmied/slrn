"""30 disjoint 4-slot eval banks, PERM-H1/FOLD-SINGLE prompts, and 4-fold disjoint N_train."""

from random import Random

from ..bench import Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_native_recon.inputs import (
    SHORT_DONOR,
    TARGET_PREFIX,
    TRAIN_OPTIONS,
    train_words as step2_train_words,
)
from ..stage2_semantic_slot.inputs import (
    POOLS,
    SLOT as STEP1_SLOT,
    build as build_step1,
    prompt as step1_prompt,
)
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    EVAL_BANK_OFFSET,
    FOLD_SIZE,
    H2_LEN,
    H2_SLOT,
    LETTERS,
    N_BANKS,
    N_FOLDS,
    N_H1,
    N_H2_ROWS,
    N_TRAIN,
    N_TRAIN_EXAMPLES,
    N_TRAIN_WORDS_SHA,
    PREFIX_LEN,
    SHORT_LEN,
    SHORT_SLOT,
    STEP1_DATA,
    TRAIN_BANK_NUMBERS,
    TRAIN_FOLD_SEED,
    TRAIN_H2_NUMBERS,
)

H1_SYSTEM = (
    "Read the slots. Repeat the word in the queried slot. "
    "Reply with exactly one lowercase word."
)
SINGLE_SYSTEM = (
    "Read the record. Repeat the word. "
    "Reply with exactly one lowercase word."
)
COMPLEMENTARY_PAIRINGS = (
    (("animal", "food"), ("occupation", "vehicle")),
    (("animal", "occupation"), ("food", "vehicle")),
    (("animal", "vehicle"), ("food", "occupation")),
)


def render_h1_prompt(r, number, words, q):
    """Render 4-slot Hop 1 copy prompt in literal Step-1 chat envelope."""
    require(len(words) == 4 and 0 <= q < 4, "invalid 4-slot H1 prompt args")
    lines = [f"Record {number}"]
    for i, w in enumerate(words):
        lines.append(f"Slot {LETTERS[i]}: {w}.")
    lines.append(f"Task: copy Slot {LETTERS[q]}.")
    user = "\n".join(lines)
    messages = [
        {"role": "system", "content": H1_SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + H1_SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "H1 chat template drift",
    )
    return text, list(r.encode(text))


def render_single_prompt(r, number, word):
    """Render 1-word FOLD-SINGLE Hop 1 prompt in literal Step-1 chat envelope."""
    user = f"Record {number}\nWord: {word}.\nTask: copy."
    messages = [
        {"role": "system", "content": SINGLE_SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text
        == "<|im_start|>system\n"
        + SINGLE_SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + user
        + r.tail,
        "FOLD-SINGLE chat template drift",
    )
    return text, list(r.encode(text))


def render_literal_h2_prompt(r, number, word_text, options, task):
    """Render literal Step-1 H2 prompt for TEXT-CHAIN decoded text."""
    return step1_prompt(r, number, word_text, options, task)


def _cyclic_shift_plus1(seq):
    """Exact Step 3c cyclic rotation: new slot j gets old slot (j + 1) % 4."""
    require(len(seq) == 4, "cyclic shift expects 4 slots")
    return [seq[(j + 1) % 4] for j in range(4)]


def build(tok):
    """Build complete Step 4a eval + 4-fold disjoint N_train manifest (string-keyed JSON-safe)."""
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    eval_nouns = [w for cat in CATEGORIES for w in POOLS[cat]]
    eval_noun_set = set(eval_nouns)
    reserved = eval_noun_set | set(CATEGORIES) | {"unknown"}

    # Verify single-token leading-space encoding & Answer: boundary for eval vocab.
    eval_tokens = {}
    for w in [*eval_nouns, *CATEGORIES, "unknown"]:
        (tok_id,) = r.encode(" " + w)
        require(
            r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"eval answer boundary drift for {w!r}",
        )
        eval_tokens[w] = tok_id
    require(
        len(set(eval_tokens.values())) == 125 and eval_tokens["unknown"] == 9788,
        "eval vocab drift",
    )

    # Disjoint N_train words & single-token verification.
    train_words = step2_train_words()
    require(
        len(train_words) == N_TRAIN
        and len(set(train_words)) == N_TRAIN
        and set(train_words).isdisjoint(reserved),
        "train/eval noun overlap",
    )
    eval_tok_set = set(eval_tokens.values())
    train_tokens = {}
    for w in train_words:
        (tok_id,) = r.encode(" " + w)
        require(
            tok_id not in eval_tok_set
            and r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"train token boundary drift for {w!r}",
        )
        train_tokens[w] = tok_id
    require(len(set(train_tokens.values())) == N_TRAIN, "duplicate train token")

    # Group Step 1's 60 pairs by their sorted category pair (10 pairs per group).
    step1_rows = eval_panel["rows"]
    require(len(step1_rows) == N_H2_ROWS, "step1 row count")
    pair_groups = {}
    pair_info = []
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
        pair_info.append(entry)
        pair_groups.setdefault(key, []).append(entry)
    require(
        len(pair_groups) == 6 and all(len(v) == 10 for v in pair_groups.values()),
        "step1 pair group counts drift",
    )

    # Deterministically form 30 strictly disjoint 4-slot banks (numbers 700..729).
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
    single_rows = []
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

            # Locate each slot's Step-1 pair opponent inside this bank.
            opp_slots = []
            for s, e in enumerate(entries):
                opps = [
                    j
                    for j, o in enumerate(entries)
                    if o["pair_idx"] == e["pair_idx"] and j != s
                ]
                require(len(opps) == 1, f"bank {bank_id} pair opponent lookup")
                opp_slots.append(opps[0])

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
                    len(t_ids) == len(n_ids) == len(pt_ids)
                    and len(spos) == 4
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

                s_text, s_ids = render_single_prompt(r, number, e["word"])
                require(
                    list(r.encode(s_text + " " + e["word"])) == s_ids + [gold],
                    f"FOLD-SINGLE boundary drift bank={bank_id} q={q}",
                )
                single_rows.append(
                    {
                        "h1_id": h1_id,
                        "bank_id": bank_id,
                        "number": number,
                        "word": e["word"],
                        "label": e["label"],
                        "gold": gold,
                        "true": s_ids,
                    }
                )

    require(
        len(banks) == N_BANKS
        and len(h1_rows) == N_H1
        and len(single_rows) == N_H1
        and len(donor_to_h1) == N_H1
        and len({w for b in banks for w in b["words"]}) == N_H1,
        "eval bank coverage drift",
    )
    h1_width = len(h1_rows[0]["true"])
    h1_slots = h1_rows[0]["slot_positions"]
    single_width = len(single_rows[0]["true"])
    require(
        all(len(row["true"]) == h1_width and row["slot_positions"] == h1_slots for row in h1_rows)
        and all(len(row["true"]) == single_width for row in single_rows),
        "uniform H1 or single prompt width drift",
    )

    # Enrich Step-1's 960 Hop-2 rows with bank, H1 index, opponent H1 index, and PERM-H1 golds.
    # Original H2 record number, option order, neutral receiver, and quartet grouping stay UNCHANGED!
    h2_rows = []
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
            and srow["neutral"][H2_SLOT] == 9788,
            f"H2 alignment drift row={idx}",
        )
        task = "copy" if idx % 2 == 0 else "category"
        perm_word = h1["perm_word"]
        perm_label = h1["perm_label"]
        perm_gold = eval_tokens[perm_word] if task == "copy" else eval_tokens[perm_label]
        opp_idx = idx ^ 2
        opp_h1_id = donor_to_h1[step1_rows[opp_idx]["donor"]]
        require(
            opp_h1_id == h1["opp_h1_id"]
            and srow["neutral"] == step1_rows[opp_idx]["neutral"],
            f"WRONG-Q neutral receiver invariant failed row={idx}",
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
                "options": srow["order"].split(" "),
                "position": srow["position"],
                "task": task,
                "h1_id": h1_id,
                "opp_h1_id": opp_h1_id,
                "opponent_row": opp_idx,
                "word": srow["word"],
                "label": srow["label"],
                "provenance": srow["provenance"],
                "gold": srow["gold"],
                "perm_word": perm_word,
                "perm_label": perm_label,
                "perm_gold": perm_gold,
                "true": srow["true"],
                "neutral": srow["neutral"],
            }
        )

    # Build 4 strictly disjoint 64-noun N_train folds (1,024 examples, zero N_eval overlap).
    rng_train = Random(TRAIN_FOLD_SEED)
    shuffled_train = train_words.copy()
    rng_train.shuffle(shuffled_train)
    train_folds = [
        shuffled_train[f * FOLD_SIZE : (f + 1) * FOLD_SIZE] for f in range(N_FOLDS)
    ]
    require(
        len(train_folds) == N_FOLDS
        and all(len(fold) == FOLD_SIZE for fold in train_folds)
        and len({w for fold in train_folds for w in fold}) == N_TRAIN,
        "train fold partition drift",
    )

    train_examples = []
    for f, fold_words in enumerate(train_folds):
        fold_set = set(fold_words)
        # 4 rows of 16 nouns; across rounds r=0..3 every noun sits in slots A, B, C, D once.
        groups = [fold_words[k * 16 : (k + 1) * 16] for k in range(4)]
        for r_idx in range(4):
            h1_num = TRAIN_BANK_NUMBERS[r_idx]
            col_orders = []
            for k in range(4):
                g = groups[(k + r_idx) % 4].copy()
                rng_train.shuffle(g)
                col_orders.append(g)
            for b in range(16):
                bank_words = [col_orders[k][b] for k in range(4)]
                require(
                    len(set(bank_words)) == 4 and set(bank_words) <= fold_set,
                    f"train bank fold purity drift f={f} r={r_idx} b={b}",
                )
                donor_keys = [
                    register_short_donor(h1_num, w, train_tokens[w]) for w in bank_words
                ]
                for q, w in enumerate(bank_words):
                    tok_id = train_tokens[w]
                    h2_num = TRAIN_H2_NUMBERS[q]
                    _, t_ids = render_h1_prompt(r, h1_num, bank_words, q)
                    _, n_ids = render_h1_prompt(r, h1_num, ["unknown"] * 4, q)
                    spos = [i for i, (a, b_) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b_]
                    prefix = list(r.encode(TARGET_PREFIX.format(number=h2_num, noun=w)))
                    full_t = step1_prompt(r, h2_num, w, list(TRAIN_OPTIONS), "copy")[1]
                    require(
                        len(t_ids) == h1_width
                        and len(n_ids) == h1_width
                        and spos == h1_slots
                        and len(prefix) == PREFIX_LEN
                        and prefix[STEP1_SLOT] == tok_id
                        and prefix[: STEP1_SLOT + 1] == full_t[: STEP1_SLOT + 1],
                        f"train example boundary drift w={w} q={q}",
                    )
                    train_examples.append(
                        {
                            "example_id": len(train_examples),
                            "fold": f,
                            "word": w,
                            "token": tok_id,
                            "h1_number": h1_num,
                            "h2_number": h2_num,
                            "slot_q": q,
                            "bank_words": bank_words,
                            "donor_keys": donor_keys,
                            "h1_neutral": n_ids,
                            "target_prefix": prefix,
                        }
                    )

    # Verify every N_train noun appears once in each slot (A..D) and never crosses folds.
    require(len(train_examples) == N_TRAIN_EXAMPLES, "train example count")
    word_slots = {}
    word_folds = {}
    for ex in train_examples:
        word_slots.setdefault(ex["word"], []).append(ex["slot_q"])
        word_folds.setdefault(ex["word"], set()).add(ex["fold"])
        require(
            set(ex["bank_words"]).isdisjoint(reserved),
            "eval noun leaked into train bank",
        )
    require(
        len(word_slots) == N_TRAIN
        and all(sorted(v) == [0, 1, 2, 3] for v in word_slots.values())
        and all(len(v) == 1 for v in word_folds.values()),
        "train slot coverage or fold leak",
    )

    candidates = {
        "copy": [eval_tokens[w] for w in eval_nouns],
        "category": [eval_tokens[c] for c in CATEGORIES],
    }

    audit = {
        "n_eval_nouns": len(eval_nouns),
        "n_train_nouns": len(train_words),
        "n_banks": len(banks),
        "n_h1": len(h1_rows),
        "n_h2_rows": len(h2_rows),
        "n_train_examples": len(train_examples),
        "n_train_folds": N_FOLDS,
        "overlap": len(set(train_words) & reserved),
        "token_overlap": len(set(train_tokens.values()) & eval_tok_set),
        "single_token_verified": True,
        "short_donors_verified": len(short_donors),
        "h1_width": h1_width,
        "h1_slot_positions": h1_slots,
        "single_width": single_width,
        "h2_width": H2_LEN,
        "h2_slot": H2_SLOT,
        "prefix_len": PREFIX_LEN,
        "step1_data_sha256": STEP1_DATA,
        "train_words_sha256": N_TRAIN_WORDS_SHA,
        "banks_sha256": digest(banks),
        "train_folds_sha256": digest(train_folds),
    }

    return {
        "eval_tokens": eval_tokens,
        "train_tokens": train_tokens,
        "candidates": candidates,
        "banks": banks,
        "h1_rows": h1_rows,
        "single_rows": single_rows,
        "h2_rows": h2_rows,
        "train_folds": train_folds,
        "train_examples": train_examples,
        "short_donors": short_donors,
        "audit": audit,
    }
