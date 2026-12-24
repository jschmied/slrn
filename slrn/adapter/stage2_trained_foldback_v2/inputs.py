"""Runtime tfb1-diag branch loader, 4,000-word tokenizer split with irregular exclusions, P0/P1 & semantic prompts."""

import json
import math
import re
from pathlib import Path
from random import Random

from ..bench import Renderer, require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_latent_foldback.inputs import (
    COMPLEMENTARY_PAIRINGS,
    _cyclic_shift_plus1,
    render_h1_prompt,
    render_literal_h2_prompt,
)
from ..stage2_native_recon.inputs import (
    SHORT_DONOR,
    TARGET_PREFIX,
    train_words as step2_train_words,
)
from ..stage2_semantic_slot.inputs import POOLS, SYSTEM, build as build_step1
from ..stage2_trained_foldback.inputs import build_word_splits, render_h1_noq_prompt
from .protocol import (
    BANK_SEED,
    CATEGORIES,
    EVAL_BANK_OFFSET,
    EXPECTED_ELIGIBLE,
    EXPECTED_P0_TRAIN_RECEIVERS,
    EXPECTED_P0_VAL_RECEIVERS,
    EXPECTED_P1_TRAIN_RECEIVERS,
    EXPECTED_P1_VAL_RECEIVERS,
    EXPECTED_TRAIN_SEM_KEYS,
    EXPECTED_VAL_SEM_KEYS,
    H1_SLOTS,
    H1_WIDTH,
    H2_LEN,
    H2_SLOT,
    IRREGULAR_INFLECTIONS,
    LETTERS,
    N_BANKS,
    N_ELIGIBLE_CUTOFF,
    N_H1,
    N_H2_ROWS,
    N_TRAIN_ARRANGEMENTS,
    N_TRAIN_BANKS,
    N_TRAIN_CONTEXTS,
    N_TRAIN_WORDS,
    N_VAL_ARRANGEMENTS,
    N_VAL_BANKS,
    N_VAL_CONTEXTS,
    P1_DISTRACTORS,
    P1_QUARTETS,
    P1_THRESHOLD_PP,
    PLACEHOLDER_OPTIONS,
    PROMPT_KEYWORDS,
    SEM_LEN,
    SEM_USER_SUFFIX,
    SHORT_LEN,
    SHORT_SLOT,
    STEP1_DATA,
    TARGET_PREFIX_LEN,
    TRAIN_4000_SHA,
    TRAIN_ARR_SEED_BASE,
    TRAIN_H1_OFFSET,
    TRAIN_H2_OFFSET,
    TRAIN_NUM_CYCLE,
    VAL_ARR_SEED_BASE,
    VAL_H1_OFFSET,
    VAL_H2_OFFSET,
    VAL_WORDS_SHA,
    WORD_SPLIT_SEED,
)

_WORD_RE = re.compile(r" [a-z]{3,12}")


def _is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def load_diag_decision(diag_report_path, expected_diag_sha):
    """Verify sealed tfb1-diag report SHA256 BEFORE reading finite record-100 P to lock P1 vs P0."""
    path = Path(diag_report_path)
    require(path.is_file(), f"diagnostic report missing: {path}")
    require(
        isinstance(expected_diag_sha, str) and len(expected_diag_sha) == 64,
        "expected diagnostic report SHA256 must be a 64-char hex digest",
    )
    actual_sha = sha(path)
    require(
        actual_sha == expected_diag_sha,
        f"diagnostic report SHA256 mismatch: {actual_sha} != {expected_diag_sha}",
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(report, dict) and isinstance(report.get("records"), dict), "invalid diag report schema")
    records = report["records"]
    rec100 = records.get("100")
    require(
        isinstance(rec100, dict) and isinstance(rec100.get("contrast_pp"), dict),
        "missing records['100'].contrast_pp in diag report",
    )
    p100_raw = rec100["contrast_pp"].get("P")
    require(_is_finite_number(p100_raw), f"nonfinite records['100'].contrast_pp.P: {p100_raw!r}")
    p_primary = float(p100_raw)
    p_branch = "P1" if p_primary >= P1_THRESHOLD_PP else "P0"

    rec280 = records.get("280") if isinstance(records.get("280"), dict) else {}
    c280 = rec280.get("contrast_pp") if isinstance(rec280.get("contrast_pp"), dict) else {}
    return {
        "diag_report_sha256": actual_sha,
        "rule": f"records['100'].contrast_pp.P >= {P1_THRESHOLD_PP} -> P1 else P0",
        "p_branch": p_branch,
        "p_primary_100": p_primary,
        "record_100_contrast_pp": rec100["contrast_pp"],
        "record_280_contrast_pp": c280,
        "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
    }


def render_sem_prompt(r, number, word):
    """Render frozen semantic distillation prompt sharing SYSTEM + Record/Word prefix through slot 44."""
    user = f"Record {number}\nWord: {word}.{SEM_USER_SUFFIX}"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "semantic prompt chat template drift",
    )
    return text, list(r.encode(text))


def p1_options_for_bank(arrangement, bank_idx):
    """Deterministic per-(arrangement, bank_idx) P1 distractor quartet and cyclic rotation."""
    qi = (int(arrangement) + int(bank_idx)) % len(P1_QUARTETS)
    rot = (int(arrangement) * 2 + int(bank_idx)) % 4
    q = P1_QUARTETS[qi]
    return list(q[rot:] + q[:rot])


def build_exclusion_set(eval_nouns, val_words):
    """Build exact pre-cutoff anti-leakage exclusion set (regular suffixes + IRREGULAR_INFLECTIONS + reserved)."""
    excluded = set()
    for w in [*eval_nouns, *val_words]:
        excluded.update((w, w + "s", w + "es", w + "ed", w + "ing", w + "er", w + "est"))
        if w.endswith("y"):
            excluded.update((w[:-1] + "ies", w[:-1] + "ied"))
        if w.endswith("e"):
            excluded.update((w + "d", w + "r", w[:-1] + "ing", w[:-1] + "est"))
        excluded.update(IRREGULAR_INFLECTIONS.get(w, ()))
    for c in CATEGORIES:
        excluded.update((c, c + "s"))
    excluded.update(step2_train_words())
    for d in P1_DISTRACTORS:
        excluded.update((d, d + "s"))
    excluded.update(PROMPT_KEYWORDS)
    return excluded


def build_train_words(
    r,
    eval_nouns,
    val_words,
    *,
    strict_pins=True,
    n_train_words=N_TRAIN_WORDS,
    n_cutoff=N_ELIGIBLE_CUTOFF,
    sem_len=SEM_LEN,
):
    """Deterministically build 100% RES-RECON-unseen training words from tokenizer vocab before cutoff."""
    excluded = build_exclusion_set(eval_nouns, val_words)
    answer_ids = r.encode("Answer:")
    _, sem_neut_200 = render_sem_prompt(r, TRAIN_H2_OFFSET, "unknown")
    sem_prefix_200 = (
        "<|im_start|>system\n"
        + SYSTEM
        + f"<|im_end|>\n<|im_start|>user\nRecord {TRAIN_H2_OFFSET}\nWord: "
    )
    sem_suffix_200 = "." + SEM_USER_SUFFIX + r.tail
    actual_sem_len = len(sem_neut_200)
    if strict_pins:
        require(actual_sem_len == sem_len == SEM_LEN, f"SEM_LEN drift: {actual_sem_len} != {SEM_LEN}")
    else:
        sem_len = actual_sem_len

    vocab_items = sorted(r.tok.get_vocab().items(), key=lambda kv: kv[1])
    eligible = []
    seen_words = set()
    for _, tid in vocab_items:
        s = r.tok.decode([tid])
        if not _WORD_RE.fullmatch(s):
            continue
        w = s[1:]
        if w in excluded or w in seen_words:
            continue
        if r.encode(" " + w) != (tid,):
            continue
        if r.encode("Answer: " + w) != answer_ids + (tid,):
            continue
        sd = r.encode(SHORT_DONOR.format(number=TRAIN_H1_OFFSET, noun=w))
        if len(sd) != SHORT_LEN or sd[SHORT_SLOT] != tid:
            continue
        tp = r.encode(TARGET_PREFIX.format(number=TRAIN_H2_OFFSET, noun=w))
        if len(tp) != TARGET_PREFIX_LEN or tp[H2_SLOT] != tid:
            continue
        sp = list(r.encode(sem_prefix_200 + w + sem_suffix_200))
        if (
            len(sp) != sem_len
            or sp[H2_SLOT] != tid
            or sp[: H2_SLOT + 1] != list(tp[: H2_SLOT + 1])
            or sp[:H2_SLOT] != sem_neut_200[:H2_SLOT]
            or sp[H2_SLOT + 1 :] != sem_neut_200[H2_SLOT + 1 :]
        ):
            continue
        seen_words.add(w)
        eligible.append(w)

    if strict_pins:
        require(
            len(eligible) == EXPECTED_ELIGIBLE,
            f"eligible tokenizer word count drift: {len(eligible)} != {EXPECTED_ELIGIBLE}",
        )
    require(len(eligible) >= n_train_words, f"too few eligible words: {len(eligible)} < {n_train_words}")
    pool = sorted(eligible[: min(len(eligible), n_cutoff)])
    rng = Random(WORD_SPLIT_SEED)
    rng.shuffle(pool)
    chosen = list(pool[:n_train_words])
    if strict_pins:
        pin = digest(chosen)
        require(pin == TRAIN_4000_SHA, f"TRAIN_4000_SHA drift: {pin} != {TRAIN_4000_SHA}")
    require(
        len(chosen) == n_train_words
        and len(set(chosen)) == n_train_words
        and set(chosen).isdisjoint(excluded),
        "train word exclusion or uniqueness drift",
    )
    return chosen, len(eligible), sem_len


def _build_split_contexts(
    r,
    words_list,
    word_tokens,
    short_donors,
    register_short_donor,
    *,
    p_branch,
    n_arrangements,
    n_banks,
    seed_base,
    h1_offset,
    h2_offset,
    num_cycle,
    sem_len,
    unknown_tok,
    is_val=False,
):
    """Build deterministic 4-slot LATENT-H1, (record, ordered options)-keyed H2 copy, and slot-44 semantic contexts."""
    contexts = []
    h2_neutral_by_key = {}
    sem_neutral_by_rec = {}
    sem_prompts = {}
    target_prefixes = {}

    for arr in range(n_arrangements):
        rng = Random(seed_base + arr)
        perm = list(words_list)
        rng.shuffle(perm)
        for b in range(n_banks):
            bank_words = perm[b * 4 : (b + 1) * 4]
            rec_off = b % num_cycle if num_cycle is not None else b
            h1_num = h1_offset + rec_off
            h2_num = h2_offset + rec_off
            opts = p1_options_for_bank(arr, b) if p_branch == "P1" else list(PLACEHOLDER_OPTIONS)
            h2_rec_key = f"{h2_num}:{' '.join(opts)}"
            if h2_rec_key not in h2_neutral_by_key:
                _, neut_ids = render_literal_h2_prompt(r, h2_num, "unknown", opts, "copy")
                require(
                    len(neut_ids) == H2_LEN and neut_ids[H2_SLOT] == unknown_tok,
                    f"neutral H2 drift {h2_rec_key}",
                )
                h2_neutral_by_key[h2_rec_key] = neut_ids
            neut_h2 = h2_neutral_by_key[h2_rec_key]

            sem_rec_key = str(h2_num)
            if sem_rec_key not in sem_neutral_by_rec:
                _, sem_n = render_sem_prompt(r, h2_num, "unknown")
                require(
                    len(sem_n) == sem_len and sem_n[H2_SLOT] == unknown_tok,
                    f"neutral semantic prompt drift {sem_rec_key}",
                )
                sem_neutral_by_rec[sem_rec_key] = sem_n
            sem_n = sem_neutral_by_rec[sem_rec_key]

            donor_keys = [register_short_donor(h1_num, w, word_tokens[w]) for w in bank_words]
            base_idx = len(contexts)
            for q, w in enumerate(bank_words):
                _, n_ids = render_h1_prompt(r, h1_num, ["unknown"] * 4, q)
                _, t_ids = render_h1_prompt(r, h1_num, bank_words, q)
                spos = [i for i, (x, y) in enumerate(zip(t_ids, n_ids, strict=True)) if x != y]
                require(
                    len(n_ids) == len(t_ids) == H1_WIDTH
                    and tuple(spos) == H1_SLOTS
                    and [n_ids[p] for p in spos] == [unknown_tok] * 4,
                    f"split H1 alignment drift arr={arr} b={b} q={q}",
                )
                tp_key = f"{h2_num}:{w}"
                if tp_key not in target_prefixes:
                    tp_ids = list(r.encode(TARGET_PREFIX.format(number=h2_num, noun=w)))
                    require(
                        len(tp_ids) == TARGET_PREFIX_LEN and tp_ids[H2_SLOT] == word_tokens[w],
                        f"target prefix boundary drift {tp_key}",
                    )
                    target_prefixes[tp_key] = tp_ids
                tp_ids = target_prefixes[tp_key]

                _, h2_t = render_literal_h2_prompt(r, h2_num, w, opts, "copy")
                require(
                    len(h2_t) == H2_LEN
                    and h2_t[H2_SLOT] == word_tokens[w]
                    and h2_t[: H2_SLOT + 1] == tp_ids[: H2_SLOT + 1]
                    and h2_t[:H2_SLOT] == neut_h2[:H2_SLOT]
                    and h2_t[H2_SLOT + 1 :] == neut_h2[H2_SLOT + 1 :],
                    f"split H2 alignment drift {tp_key}",
                )

                sem_key = f"{h2_num}:{w}"
                if sem_key not in sem_prompts:
                    _, sem_t = render_sem_prompt(r, h2_num, w)
                    require(
                        len(sem_t) == sem_len
                        and sem_t[H2_SLOT] == word_tokens[w]
                        and sem_t[: H2_SLOT + 1] == tp_ids[: H2_SLOT + 1]
                        and sem_t[:H2_SLOT] == sem_n[:H2_SLOT]
                        and sem_t[H2_SLOT + 1 :] == sem_n[H2_SLOT + 1 :],
                        f"semantic prompt alignment drift {sem_key}",
                    )
                    sem_prompts[sem_key] = sem_t

                row = {
                    "ctx_idx": base_idx + q,
                    "arrangement": arr,
                    "bank_idx": b,
                    "slot_q": q,
                    "h1_number": h1_num,
                    "h2_number": h2_num,
                    "h2_rec_key": h2_rec_key,
                    "sem_rec_key": sem_rec_key,
                    "sem_key": sem_key,
                    "options": opts,
                    "word": w,
                    "gold": word_tokens[w],
                    "neutral_h1": n_ids,
                    "donor_keys": donor_keys,
                    "target_prefix_key": tp_key,
                }
                if is_val:
                    row["deranged_ctx_idx"] = base_idx + ((q + 1) % 4)
                    row["deranged_word"] = bank_words[(q + 1) % 4]
                contexts.append(row)

    return contexts, h2_neutral_by_key, sem_neutral_by_rec, sem_prompts, target_prefixes


def build(tok, *, p_branch="P0", strict_pins=True):
    """Build complete Exit 2b manifest: 8,000 train contexts, 160 val contexts, semantic prompts, and Step 4a eval."""
    require(p_branch in ("P0", "P1"), f"invalid p_branch: {p_branch!r}")
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    _, val_words = build_word_splits()
    eval_nouns = [w for cat in CATEGORIES for w in POOLS[cat]]
    train_words, n_eligible, sem_len = build_train_words(
        r,
        eval_nouns,
        val_words,
        strict_pins=strict_pins,
        n_train_words=N_TRAIN_WORDS,
        n_cutoff=N_ELIGIBLE_CUTOFF,
        sem_len=SEM_LEN,
    )

    all_words = [
        *eval_nouns,
        *train_words,
        *val_words,
        *CATEGORIES,
        *LETTERS,
        *PLACEHOLDER_OPTIONS,
        *P1_DISTRACTORS,
        "unknown",
    ]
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
    unknown_tok = tokens["unknown"]
    require(unknown_tok == 9788, "unknown token drift")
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

    (
        train_ctx,
        train_h2_neut,
        train_sem_neut,
        train_sem_prompts,
        train_tpref,
    ) = _build_split_contexts(
        r,
        train_words,
        tokens,
        short_donors,
        register_short_donor,
        p_branch=p_branch,
        n_arrangements=N_TRAIN_ARRANGEMENTS,
        n_banks=N_TRAIN_BANKS,
        seed_base=TRAIN_ARR_SEED_BASE,
        h1_offset=TRAIN_H1_OFFSET,
        h2_offset=TRAIN_H2_OFFSET,
        num_cycle=TRAIN_NUM_CYCLE,
        sem_len=sem_len,
        unknown_tok=unknown_tok,
        is_val=False,
    )
    (
        val_ctx,
        val_h2_neut,
        val_sem_neut,
        val_sem_prompts,
        val_tpref,
    ) = _build_split_contexts(
        r,
        val_words,
        tokens,
        short_donors,
        register_short_donor,
        p_branch=p_branch,
        n_arrangements=N_VAL_ARRANGEMENTS,
        n_banks=N_VAL_BANKS,
        seed_base=VAL_ARR_SEED_BASE,
        h1_offset=VAL_H1_OFFSET,
        h2_offset=VAL_H2_OFFSET,
        num_cycle=None,
        sem_len=sem_len,
        unknown_tok=unknown_tok,
        is_val=True,
    )
    require(len(train_ctx) == N_TRAIN_CONTEXTS and len(val_ctx) == N_VAL_CONTEXTS, "split context count drift")
    if strict_pins:
        require(
            len(train_sem_prompts) == EXPECTED_TRAIN_SEM_KEYS
            and len(val_sem_prompts) == EXPECTED_VAL_SEM_KEYS,
            f"semantic key count drift: {len(train_sem_prompts)}/{len(val_sem_prompts)}",
        )
        exp_tr_rec = EXPECTED_P1_TRAIN_RECEIVERS if p_branch == "P1" else EXPECTED_P0_TRAIN_RECEIVERS
        exp_va_rec = EXPECTED_P1_VAL_RECEIVERS if p_branch == "P1" else EXPECTED_P0_VAL_RECEIVERS
        require(
            len(train_h2_neut) == exp_tr_rec and len(val_h2_neut) == exp_va_rec,
            f"neutral receiver count drift ({p_branch}): {len(train_h2_neut)}/{len(val_h2_neut)}",
        )

    # Build exact Step 4a untouched 30-bank eval panel (120 H1, 30 noq null banks, 960 H2 rows).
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
            and srow["neutral"][H2_SLOT] == unknown_tok,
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
        "sem_len": sem_len,
        "short_slot": SHORT_SLOT,
    }
    return {
        "p_branch": p_branch,
        "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
        "tokens": tokens,
        "candidates": candidates,
        "spans": spans,
        "train_words": train_words,
        "val_words": val_words,
        "short_donors": short_donors,
        "target_prefixes": target_prefixes,
        "train_h2_neutral": train_h2_neut,
        "val_h2_neutral": val_h2_neut,
        "train_sem_neutral": train_sem_neut,
        "val_sem_neutral": val_sem_neut,
        "train_sem_prompts": train_sem_prompts,
        "val_sem_prompts": val_sem_prompts,
        "train_contexts": train_ctx,
        "val_contexts": val_ctx,
        "banks": banks,
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
        "audit": {
            "p_branch": p_branch,
            "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
            "n_eligible_tokenizer_words": n_eligible,
            "train_words_sha256": digest(train_words),
            "val_words_sha256": VAL_WORDS_SHA,
            "n_train_contexts": len(train_ctx),
            "n_val_contexts": len(val_ctx),
            "n_train_h2_receivers": len(train_h2_neut),
            "n_val_h2_receivers": len(val_h2_neut),
            "n_train_sem_keys": len(train_sem_prompts),
            "n_val_sem_keys": len(val_sem_prompts),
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
