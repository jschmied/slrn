"""Disjoint N_train construction, short standalone donors and Step 1 eval reuse."""

from random import Random

from ..bench import WORDS, Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_semantic_slot.inputs import (
    POOLS,
    SLOT,
    SYSTEM,
    build as build_step1,
    prompt as step1_prompt,
)
from .protocol import (
    FIT_SEED,
    N_TRAIN,
    N_TRAIN_WORDS_SHA,
    PREFIX_LEN,
    SHORT_LEN,
    SHORT_SLOT,
    SPLIT_SEED,
    STEP1_DATA,
    TRAIN_NUMBERS,
)

SHORT_DONOR = "Entry {number}\nTerm: {noun}"
TARGET_PREFIX = (
    "<|im_start|>system\n"
    + SYSTEM
    + "<|im_end|>\n<|im_start|>user\nRecord {number}\nWord: {noun}."
)
TRAIN_OPTIONS = tuple(POOLS)


def train_words():
    excluded = {w for group in POOLS.values() for w in group} | set(POOLS) | {"unknown"}
    pool = [w for w in WORDS if w not in excluded]
    require(len(pool) == 436, "disjoint pool size drift")
    order = pool.copy()
    Random(SPLIT_SEED).shuffle(order)
    chosen = sorted(order[:N_TRAIN])
    require(
        len(chosen) == N_TRAIN
        and len(set(chosen)) == N_TRAIN
        and set(chosen).isdisjoint(excluded)
        and digest(chosen) == N_TRAIN_WORDS_SHA,
        "train word split drift",
    )
    return chosen


def build(tok):
    eval_panel = build_step1(tok)
    require(digest(eval_panel) == STEP1_DATA, "step1 eval manifest drift")

    r = Renderer(tok)
    eval_nouns = {w for group in POOLS.values() for w in group}
    reserved = eval_nouns | set(POOLS) | {"unknown"}
    words = train_words()
    require(set(words).isdisjoint(reserved), "train/eval noun overlap")

    # Verify short standalone donor encoding for all 120 Step 1 eval donors.
    eval_short_donors = {}
    eval_donor_order = sorted(int(k) for k in eval_panel["donors"])
    require(len(eval_donor_order) == 120, "eval donor count")
    for donor_id in eval_donor_order:
        row = eval_panel["rows"][donor_id]
        w = row["word"]
        number = 100 + donor_id // 16
        tok_id = row["true"][SLOT]
        short = list(r.encode(SHORT_DONOR.format(number=number, noun=w)))
        c_prefix = eval_panel["donors"][str(donor_id)]["C"][: SLOT + 1]
        require(
            len(short) == SHORT_LEN
            and short[SHORT_SLOT] == tok_id
            and len(c_prefix) == SLOT + 1
            and c_prefix[SLOT] == tok_id,
            f"eval short donor boundary drift for {w}",
        )
        eval_short_donors[str(donor_id)] = {
            "word": w,
            "number": number,
            "token": tok_id,
            "short": short,
            "c_prefix": c_prefix,
        }

    # Verify single-token leading-space encoding & answer boundary for all 256 N_train nouns.
    eval_token_set = set(eval_panel["choices"]) | {9788}
    train_tokens = {}
    for w in words:
        (tok_id,) = r.encode(" " + w)
        require(
            tok_id not in eval_token_set
            and r.encode("Answer: " + w) == r.encode("Answer:") + (tok_id,),
            f"train token boundary drift for {w}",
        )
        train_tokens[w] = tok_id
    require(len(set(train_tokens.values())) == N_TRAIN, "duplicate train tokens")

    # Build the 4 shared neutral copy prompts for CE-BASELINE (numbers 200..203).
    train_neutral_prompts = []
    for number in TRAIN_NUMBERS:
        _, n_ids = step1_prompt(r, number, "unknown", list(TRAIN_OPTIONS), "copy")
        require(len(n_ids) == 67 and n_ids[SLOT] == 9788, "train neutral prompt drift")
        train_neutral_prompts.append(n_ids)

    # Build 1,024 pre-instruction training pairs (256 nouns x 4 numbers).
    train_pairs = []
    for w in words:
        tok_id = train_tokens[w]
        for num_idx, number in enumerate(TRAIN_NUMBERS):
            short = list(r.encode(SHORT_DONOR.format(number=number, noun=w)))
            prefix = list(r.encode(TARGET_PREFIX.format(number=number, noun=w)))
            full_t = step1_prompt(r, number, w, list(TRAIN_OPTIONS), "copy")[1]
            require(
                len(short) == SHORT_LEN
                and short[SHORT_SLOT] == tok_id
                and len(prefix) == PREFIX_LEN
                and prefix[SLOT] == tok_id
                and prefix[: SLOT + 1] == full_t[: SLOT + 1],
                f"train pair boundary drift for {w}/{number}",
            )
            train_pairs.append(
                {
                    "word": w,
                    "number": number,
                    "neutral_index": num_idx,
                    "gold": tok_id,
                    "short": short,
                    "prefix": prefix,
                }
            )

    Random(FIT_SEED).shuffle(train_pairs)
    require(len(train_pairs) == N_TRAIN * len(TRAIN_NUMBERS) == 1024, "train pair count")

    return {
        "eval": eval_panel,
        "eval_short_donors": eval_short_donors,
        "train_words": words,
        "train_tokens": train_tokens,
        "train_neutral_prompts": train_neutral_prompts,
        "train_pairs": train_pairs,
        "audit": {
            "n_train": len(words),
            "n_eval": len(eval_nouns),
            "overlap": len(set(words) & reserved),
            "token_overlap": len(set(train_tokens.values()) & eval_token_set),
            "short_slot": SHORT_SLOT,
            "short_len": SHORT_LEN,
            "prefix_len": PREFIX_LEN,
            "all_short_verified": True,
            "train_words_sha256": N_TRAIN_WORDS_SHA,
        },
    }
