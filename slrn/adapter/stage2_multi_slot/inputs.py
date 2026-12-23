"""72-bank K=4 multi-slot copy/substitution/permutation schedule, K=2/8 capacity and conditional semantics."""

from random import Random

from ..bench import WORDS, Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_native_recon.inputs import SHORT_DONOR, train_words as step2_train_words
from .protocol import (
    BATCH_SIZE,
    CLUSTER_COUNTS,
    CODEX_B_PROTOTYPES,
    LETTERS,
    NEW_CATEGORIES,
    NEW_POOLS,
    NUMBER_OFFSETS,
    PRIMARY_CATEGORIES,
    PRIMARY_POOLS,
    SCHEDULE_SEED,
    SHORT_LEN,
    SHORT_SLOT,
)

SYSTEM = (
    "Read the slots. For copy, repeat the word in the queried slot. "
    "For category, choose its category from the list. "
    "For find, reply with the single uppercase letter of the matching slot. "
    "For same, answer lowercase yes or no using the categories list. "
    "Reply with exactly one word or letter."
)


def word_to_category(pools):
    return {w: cat for cat, group in pools.items() for w in group}


def verify_disjoint_pools():
    primary_nouns = [w for cat in PRIMARY_CATEGORIES for w in PRIMARY_POOLS[cat]]
    new_nouns = [w for cat in NEW_CATEGORIES for w in NEW_POOLS[cat]]
    primary_set = set(primary_nouns)
    new_set = set(new_nouns)
    primary_labels = set(PRIMARY_CATEGORIES)
    new_labels = set(NEW_CATEGORIES)
    step2_train = set(step2_train_words())
    values_set = set(WORDS)

    require(len(primary_nouns) == len(primary_set) == 120, "primary noun count drift")
    require(len(new_nouns) == len(new_set) == 32, "new noun count drift")
    require(primary_set.isdisjoint(step2_train), "primary/step2 train overlap")
    require(new_set.isdisjoint(step2_train), "block D/step2 train overlap")
    require(new_set.isdisjoint(primary_set | primary_labels | {"unknown"}), "block D/step1 overlap")
    require(new_labels.isdisjoint(primary_set | primary_labels | {"unknown"}), "block D labels/step1 overlap")
    require(new_set.isdisjoint(new_labels), "block D noun/label overlap")
    require(new_set <= values_set and new_labels <= values_set, "block D not in values.txt")
    require(new_set.isdisjoint(CODEX_B_PROTOTYPES), "block D/codexB overlap")
    return {
        "n_primary_nouns": len(primary_nouns),
        "n_primary_categories": len(PRIMARY_CATEGORIES),
        "n_new_nouns": len(new_nouns),
        "n_new_categories": len(NEW_CATEGORIES),
        "overlap_primary_step2_train": 0,
        "overlap_new_step1": 0,
        "overlap_new_step2_train": 0,
        "overlap_new_codex_b": 0,
    }


def _derange_by_category(words, categories, pools, w2c, rng):
    wrong = []
    for w in words:
        cat = w2c[w]
        other_cats = [c for c in categories if c != cat]
        wrong.append(rng.choice(pools[rng.choice(other_cats)]))
    require(
        all(w2c[a] != w2c[b] and a != b for a, b in zip(words, wrong, strict=True)),
        "category derangement failed",
    )
    return wrong


def _cyclic_permute(words):
    perm = list(words[1:]) + [words[0]]
    require(all(a != b for a, b in zip(words, perm, strict=True)), "permutation fixed point")
    return perm


def draw_schedule():
    """Deterministic string-keyed schedule across 72 K=4 banks, 24 K=2, 24 K=8, and 32 Block D banks."""
    verify_disjoint_pools()
    rng = Random(SCHEDULE_SEED)
    w2c = word_to_category(PRIMARY_POOLS)
    w2c_new = word_to_category(NEW_POOLS)
    clusters = {"k4": [], "k2": [], "k8": [], "new4": []}

    # Primary K = 4 (72 independent banks, numbers 500..571; first 48 carry orthogonal descriptive semantics).
    for c in range(CLUSTER_COUNTS["k4"]):
        number = NUMBER_OFFSETS["k4"] + c
        cat_order = list(PRIMARY_CATEGORIES)
        rng.shuffle(cat_order)
        slots_init = [rng.choice(PRIMARY_POOLS[cat]) for cat in cat_order]
        s_star = c % 4
        rot = (c // 4) % 4
        s_other = (s_star + 1 + (c // 16) % 3) % 4
        target_edit_cat = w2c[slots_init[s_other]]
        w_edit = rng.choice([w for w in PRIMARY_POOLS[target_edit_cat] if w not in slots_init])
        slots_edit = list(slots_init)
        slots_edit[s_star] = w_edit
        slots_perm = _cyclic_permute(slots_init)
        require(
            w_edit != slots_init[s_star]
            and w2c[w_edit] != w2c[slots_init[s_star]]
            and w2c[w_edit] == w2c[slots_init[s_other]],
            "k4 edit invariant",
        )

        if c % 2 == 0:
            same_init, same_edit = list(slots_init), list(slots_edit)
            same_gold_init, same_gold_edit = "no", "yes"
        else:
            same_init, same_edit = list(slots_edit), list(slots_init)
            same_gold_init, same_gold_edit = "yes", "no"

        options = list(PRIMARY_CATEGORIES[rot:] + PRIMARY_CATEGORIES[:rot])
        clusters["k4"].append(
            {
                "cluster": c,
                "k": 4,
                "block": "primary",
                "number": number,
                "rot": rot,
                "options": options,
                "s_star": s_star,
                "s_other": s_other,
                "slots_init": slots_init,
                "slots_edit": slots_edit,
                "slots_perm": slots_perm,
                "same_init": same_init,
                "same_edit": same_edit,
                "same_gold_init": same_gold_init,
                "same_gold_edit": same_gold_edit,
                "wrong_init": _derange_by_category(slots_init, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_edit": _derange_by_category(slots_edit, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_perm": _derange_by_category(slots_perm, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_same_init": _derange_by_category(same_init, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_same_edit": _derange_by_category(same_edit, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
            }
        )

    # K = 2 descriptive (24 banks, numbers 572..595).
    for c in range(CLUSTER_COUNTS["k2"]):
        number = NUMBER_OFFSETS["k2"] + c
        s_star = c % 2
        s_other = 1 - s_star
        rot = (c // 2) % 4
        if c % 2 == 0:
            c0, c1 = rng.sample(PRIMARY_CATEGORIES, 2)
            slots_init = [rng.choice(PRIMARY_POOLS[c0]), rng.choice(PRIMARY_POOLS[c1])]
            w_edit = rng.choice([w for w in PRIMARY_POOLS[w2c[slots_init[s_other]]] if w != slots_init[s_other]])
            slots_edit = list(slots_init)
            slots_edit[s_star] = w_edit
            same_gold_init, same_gold_edit = "no", "yes"
        else:
            c_same = rng.choice(PRIMARY_CATEGORIES)
            slots_init = list(rng.sample(PRIMARY_POOLS[c_same], 2))
            c_diff = rng.choice([cat for cat in PRIMARY_CATEGORIES if cat != c_same])
            w_edit = rng.choice(PRIMARY_POOLS[c_diff])
            slots_edit = list(slots_init)
            slots_edit[s_star] = w_edit
            same_gold_init, same_gold_edit = "yes", "no"

        slots_perm = _cyclic_permute(slots_init)
        options = list(PRIMARY_CATEGORIES[rot:] + PRIMARY_CATEGORIES[:rot])
        clusters["k2"].append(
            {
                "cluster": c,
                "k": 2,
                "block": "primary",
                "number": number,
                "rot": rot,
                "options": options,
                "s_star": s_star,
                "s_other": s_other,
                "slots_init": slots_init,
                "slots_edit": slots_edit,
                "slots_perm": slots_perm,
                "same_init": list(slots_init),
                "same_edit": list(slots_edit),
                "same_gold_init": same_gold_init,
                "same_gold_edit": same_gold_edit,
                "wrong_init": _derange_by_category(slots_init, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_edit": _derange_by_category(slots_edit, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_perm": _derange_by_category(slots_perm, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
            }
        )

    # K = 8 descriptive (24 banks, numbers 596..619).
    for c in range(CLUSTER_COUNTS["k8"]):
        number = NUMBER_OFFSETS["k8"] + c
        slots_init = []
        for cat in PRIMARY_CATEGORIES:
            slots_init.extend(rng.sample(PRIMARY_POOLS[cat], 2))
        rng.shuffle(slots_init)
        s_star = c % 8
        rot = (c // 6) % 4
        cat_star = w2c[slots_init[s_star]]
        if c % 2 == 0:
            s_pair = rng.choice([i for i in range(8) if w2c[slots_init[i]] != cat_star])
            edit_cat = w2c[slots_init[s_pair]]
            w_edit = rng.choice([w for w in PRIMARY_POOLS[edit_cat] if w not in slots_init])
            same_gold_init, same_gold_edit = "no", "yes"
        else:
            same_idxs = [i for i in range(8) if i != s_star and w2c[slots_init[i]] == cat_star]
            require(len(same_idxs) == 1, "k8 twin slot")
            s_pair = same_idxs[0]
            edit_cat = rng.choice([cat for cat in PRIMARY_CATEGORIES if cat != cat_star])
            w_edit = rng.choice([w for w in PRIMARY_POOLS[edit_cat] if w not in slots_init])
            same_gold_init, same_gold_edit = "yes", "no"

        slots_edit = list(slots_init)
        slots_edit[s_star] = w_edit
        slots_perm = _cyclic_permute(slots_init)
        options = list(PRIMARY_CATEGORIES[rot:] + PRIMARY_CATEGORIES[:rot])
        clusters["k8"].append(
            {
                "cluster": c,
                "k": 8,
                "block": "primary",
                "number": number,
                "rot": rot,
                "options": options,
                "s_star": s_star,
                "s_other": s_pair,
                "slots_init": slots_init,
                "slots_edit": slots_edit,
                "slots_perm": slots_perm,
                "same_init": list(slots_init),
                "same_edit": list(slots_edit),
                "same_gold_init": same_gold_init,
                "same_gold_edit": same_gold_edit,
                "wrong_init": _derange_by_category(slots_init, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_edit": _derange_by_category(slots_edit, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
                "wrong_perm": _derange_by_category(slots_perm, PRIMARY_CATEGORIES, PRIMARY_POOLS, w2c, rng),
            }
        )

    # Block D descriptive new-category block (32 banks, numbers 620..651).
    for c in range(CLUSTER_COUNTS["new4"]):
        number = NUMBER_OFFSETS["new4"] + c
        cat_order = list(NEW_CATEGORIES)
        rng.shuffle(cat_order)
        slots_init = [rng.choice(NEW_POOLS[cat]) for cat in cat_order]
        s_star = c % 4
        rot = (c // 4) % 4
        s_other = (s_star + 1 + (c // 16) % 2) % 4
        options = list(NEW_CATEGORIES[rot:] + NEW_CATEGORIES[:rot])
        clusters["new4"].append(
            {
                "cluster": c,
                "k": 4,
                "block": "new_k4",
                "number": number,
                "rot": rot,
                "options": options,
                "s_star": s_star,
                "s_other": s_other,
                "slots_init": slots_init,
                "wrong_init": _derange_by_category(slots_init, NEW_CATEGORIES, NEW_POOLS, w2c_new, rng),
            }
        )

    return clusters


def _render_prompt(r, number, words, task, *, options=None, q=None, q1=None, q2=None, target_cat=None):
    lines = [f"Record {number}"]
    for i, w in enumerate(words):
        lines.append(f"Slot {LETTERS[i]}: {w}.")
    if task == "copy":
        lines.append(f"Task: copy Slot {LETTERS[q]}.")
    elif task == "category":
        lines.append(f"Categories: {', '.join(options)}.")
        lines.append(f"Task: category of Slot {LETTERS[q]}.")
    elif task == "find_by_category":
        lines.append(f"Task: find the {target_cat} slot (A, B, C, or D).")
    elif task == "same_category":
        lines.append(f"Categories: {', '.join(options)}.")
        lines.append(
            f"Task: same category for Slot {LETTERS[q1]} and Slot {LETTERS[q2]}? Reply lowercase yes or no."
        )
    else:
        raise ValueError(f"unknown task {task}")
    user = "\n".join(lines)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "chat template drift",
    )
    return text, list(r.encode(text))


def build(tok):
    audit = verify_disjoint_pools()
    r = Renderer(tok)
    w2c = word_to_category(PRIMARY_POOLS)
    w2c_new = word_to_category(NEW_POOLS)
    primary_nouns = [w for cat in PRIMARY_CATEGORIES for w in PRIMARY_POOLS[cat]]
    new_nouns = [w for cat in NEW_CATEGORIES for w in NEW_POOLS[cat]]
    answer_vocab = (
        primary_nouns
        + new_nouns
        + list(PRIMARY_CATEGORIES)
        + list(NEW_CATEGORIES)
        + list(LETTERS)
        + ["yes", "no", "unknown"]
    )
    tokens = {}
    for ans in answer_vocab:
        (tok_id,) = r.encode(" " + ans)
        require(
            r.encode("Answer: " + ans) == r.encode("Answer:") + (tok_id,),
            f"answer boundary drift for {ans!r}",
        )
        tokens[ans] = tok_id
    require(
        len(set(tokens.values())) == len(answer_vocab) and tokens["unknown"] == 9788,
        "duplicate answer token or unknown id drift",
    )

    candidates = {
        "copy": [tokens[w] for w in primary_nouns],
        "category": [tokens[c] for c in PRIMARY_CATEGORIES],
        "find_by_category": [tokens[l] for l in LETTERS[:4]],
        "same_category": [tokens["yes"], tokens["no"]],
        "new_copy": [tokens[w] for w in new_nouns],
        "new_category": [tokens[c] for c in NEW_CATEGORIES],
    }

    clusters = draw_schedule()
    short_donors = {}

    def register_donors(number, word_list):
        keys = []
        for w in word_list:
            key = f"{number}:{w}"
            if key not in short_donors:
                ids = list(r.encode(SHORT_DONOR.format(number=number, noun=w)))
                require(
                    len(ids) == SHORT_LEN and ids[SHORT_SLOT] == tokens[w],
                    f"short donor boundary drift for {key}",
                )
                short_donors[key] = {"number": number, "word": w, "token": tokens[w], "ids": ids}
            keys.append(key)
        return keys

    grouped_rows = {}

    def add_row(
        block,
        k,
        task,
        cand_key,
        cl,
        *,
        stage,
        role,
        words,
        wrong_words,
        answer,
        slot_q=None,
        q1=None,
        q2=None,
        target_cat=None,
    ):
        number = cl["number"]
        t_text, t_ids = _render_prompt(
            r,
            number,
            words,
            task,
            options=cl["options"],
            q=slot_q,
            q1=q1,
            q2=q2,
            target_cat=target_cat,
        )
        _, n_ids = _render_prompt(
            r,
            number,
            ["unknown"] * k,
            task,
            options=cl["options"],
            q=slot_q,
            q1=q1,
            q2=q2,
            target_cat=target_cat,
        )
        gold = tokens[answer]
        slot_pos = [i for i, (a, b) in enumerate(zip(t_ids, n_ids, strict=True)) if a != b]
        require(
            len(t_ids) == len(n_ids)
            and len(slot_pos) == k
            and [t_ids[p] for p in slot_pos] == [tokens[w] for w in words]
            and [n_ids[p] for p in slot_pos] == [9788] * k
            and list(r.encode(t_text + " " + answer)) == t_ids + [gold],
            f"multi-slot alignment drift block={block} k={k} task={task} cluster={cl['cluster']}",
        )
        donor_keys = register_donors(number, words)
        wrong_keys = register_donors(number, wrong_words)
        gkey = f"{block}_k{k}_{task}"
        grouped_rows.setdefault(gkey, []).append(
            {
                "group": gkey,
                "block": block,
                "k": k,
                "task": task,
                "cand_key": cand_key,
                "cluster": cl["cluster"],
                "number": number,
                "rot": cl["rot"],
                "stage": stage,  # "init", "edit", "perm"
                "role": role,  # "target", "collateral", "perm", "find_target", "find_other", "same"
                "slot_q": slot_q,
                "q1": q1,
                "q2": q2,
                "target_cat": target_cat,
                "answer": answer,
                "gold": gold,
                "true": t_ids,
                "neutral": n_ids,
                "slot_positions": slot_pos,
                "donor_keys": donor_keys,
                "wrong_keys": wrong_keys,
            }
        )

    # Primary K = 4 (72 banks): ALL 4 slots queried on init, edit (1 target + 3 collateral), and perm copy!
    for cl in clusters["k4"]:
        s_star, s_other = cl["s_star"], cl["s_other"]
        for sq in range(4):
            role = "target" if sq == s_star else "collateral"
            add_row("primary", 4, "copy", "copy", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=cl["slots_init"][sq], slot_q=sq)
            add_row("primary", 4, "copy", "copy", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=cl["slots_edit"][sq], slot_q=sq)
            add_row("primary", 4, "copy", "copy", cl, stage="perm", role="perm", words=cl["slots_perm"], wrong_words=cl["wrong_perm"], answer=cl["slots_perm"][sq], slot_q=sq)
        # Descriptive K = 4 semantics on first 48 orthogonal banks.
        if cl["cluster"] < CLUSTER_COUNTS["k4_sem"]:
            for role, sq in (("target", s_star), ("collateral", s_other)):
                add_row("primary", 4, "category", "category", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=w2c[cl["slots_init"][sq]], slot_q=sq)
                add_row("primary", 4, "category", "category", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=w2c[cl["slots_edit"][sq]], slot_q=sq)
            for role, sq in (("find_target", s_star), ("find_other", s_other)):
                tc = w2c[cl["slots_init"][sq]]
                add_row("primary", 4, "find_by_category", "find_by_category", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=LETTERS[sq], target_cat=tc)
            add_row("primary", 4, "same_category", "same_category", cl, stage="init", role="same", words=cl["same_init"], wrong_words=cl["wrong_same_init"], answer=cl["same_gold_init"], q1=s_star, q2=s_other)
            add_row("primary", 4, "same_category", "same_category", cl, stage="edit", role="same", words=cl["same_edit"], wrong_words=cl["wrong_same_edit"], answer=cl["same_gold_edit"], q1=s_star, q2=s_other)

    # K = 2 descriptive (24 banks): all 2 slots on init/edit/perm copy + category + same_category.
    for cl in clusters["k2"]:
        s_star, s_other = cl["s_star"], cl["s_other"]
        for sq in range(2):
            role = "target" if sq == s_star else "collateral"
            add_row("primary", 2, "copy", "copy", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=cl["slots_init"][sq], slot_q=sq)
            add_row("primary", 2, "copy", "copy", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=cl["slots_edit"][sq], slot_q=sq)
            add_row("primary", 2, "copy", "copy", cl, stage="perm", role="perm", words=cl["slots_perm"], wrong_words=cl["wrong_perm"], answer=cl["slots_perm"][sq], slot_q=sq)
            add_row("primary", 2, "category", "category", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=w2c[cl["slots_init"][sq]], slot_q=sq)
            add_row("primary", 2, "category", "category", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=w2c[cl["slots_edit"][sq]], slot_q=sq)
        add_row("primary", 2, "same_category", "same_category", cl, stage="init", role="same", words=cl["same_init"], wrong_words=cl["wrong_init"], answer=cl["same_gold_init"], q1=s_star, q2=s_other)
        add_row("primary", 2, "same_category", "same_category", cl, stage="edit", role="same", words=cl["same_edit"], wrong_words=cl["wrong_edit"], answer=cl["same_gold_edit"], q1=s_star, q2=s_other)

    # K = 8 descriptive (24 banks): all 8 slots on init/edit/perm copy + category + same_category.
    for cl in clusters["k8"]:
        s_star, s_pair = cl["s_star"], cl["s_other"]
        for sq in range(8):
            role = "target" if sq == s_star else "collateral"
            add_row("primary", 8, "copy", "copy", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=cl["slots_init"][sq], slot_q=sq)
            add_row("primary", 8, "copy", "copy", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=cl["slots_edit"][sq], slot_q=sq)
            add_row("primary", 8, "copy", "copy", cl, stage="perm", role="perm", words=cl["slots_perm"], wrong_words=cl["wrong_perm"], answer=cl["slots_perm"][sq], slot_q=sq)
            add_row("primary", 8, "category", "category", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=w2c[cl["slots_init"][sq]], slot_q=sq)
            add_row("primary", 8, "category", "category", cl, stage="edit", role=role, words=cl["slots_edit"], wrong_words=cl["wrong_edit"], answer=w2c[cl["slots_edit"][sq]], slot_q=sq)
        add_row("primary", 8, "same_category", "same_category", cl, stage="init", role="same", words=cl["same_init"], wrong_words=cl["wrong_init"], answer=cl["same_gold_init"], q1=s_star, q2=s_pair)
        add_row("primary", 8, "same_category", "same_category", cl, stage="edit", role="same", words=cl["same_edit"], wrong_words=cl["wrong_edit"], answer=cl["same_gold_edit"], q1=s_star, q2=s_pair)

    # Block D descriptive new-category block (32 banks, copy + category).
    for cl in clusters["new4"]:
        for role, sq in (("target", cl["s_star"]), ("collateral", cl["s_other"])):
            w = cl["slots_init"][sq]
            add_row("new_k4", 4, "copy", "new_copy", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=w, slot_q=sq)
            add_row("new_k4", 4, "category", "new_category", cl, stage="init", role=role, words=cl["slots_init"], wrong_words=cl["wrong_init"], answer=w2c_new[w], slot_q=sq)

    batches = []
    group_widths = {}
    group_slots = {}
    for gkey in sorted(grouped_rows):
        rows = grouped_rows[gkey]
        width = len(rows[0]["true"])
        spos = rows[0]["slot_positions"]
        require(
            all(len(row["true"]) == width and row["slot_positions"] == spos for row in rows),
            f"variable width or slot shift in {gkey}",
        )
        group_widths[gkey] = width
        group_slots[gkey] = spos
        for offset in range(0, len(rows), BATCH_SIZE):
            chunk = rows[offset : offset + BATCH_SIZE]
            batches.append(
                {
                    "id": f"{gkey}_{offset}",
                    "group": gkey,
                    "block": chunk[0]["block"],
                    "k": chunk[0]["k"],
                    "task": chunk[0]["task"],
                    "cand_key": chunk[0]["cand_key"],
                    "width": width,
                    "slot_positions": spos,
                    "rows": chunk,
                }
            )

    audit.update(
        {
            "single_token_verified": True,
            "short_donors_verified": len(short_donors),
            "n_batches": len(batches),
            "total_rows": sum(len(b["rows"]) for b in batches),
            "group_widths": group_widths,
            "group_slots": group_slots,
            "schedule_sha256": digest(clusters),
        }
    )
    return {
        "tokens": tokens,
        "candidates": candidates,
        "short_donors": short_donors,
        "batches": batches,
        "audit": audit,
    }
