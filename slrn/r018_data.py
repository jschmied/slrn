"""Frozen R-018 fixtures. No generation at import or during recount."""

import functools
import operator
import re
import subprocess
import sys
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from . import frozen_study as fs
from . import i008s_inputs
from .adapter.stage2_trained_foldback_v2 import inputs as i
from .frozen_study import check

PLAN = Path(__file__).resolve().parents[1] / "docs/plan/r-018-carrier.md"
LOCK = "2b1a56595f0dfd4d5a6e64e01dfc4ebb4ffd33886232c3a5a19b577f1332361a"
SMOKE, TRAIN, EVAL = 891823, 891857, 891858
LABELS = ["anatomy", "food", "occupation", "building"]
CODES = ["alpha", "beta", "gamma", "delta"]
BOOKS = [1342, 1661, 11, 2701]
PAIRS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def rng(root, tag):
    return np.random.default_rng(np.random.SeedSequence([root, 18, tag]))


def seed(root, tag):
    return int(rng(root, tag).bit_generator.random_raw()) & ((1 << 63) - 1)


def inventory():
    check(fs.sha(PLAN) == LOCK, "plan")
    panel = {
        k: re.search(r"^\| " + k + r" \| (.*) \|$", PLAN.read_text(), re.MULTILINE)[1].split()
        for k in LABELS
    }
    words = [w for group in panel.values() for w in group]
    check(
        len(set(words)) == 120 and sha256(" ".join(words).encode()).hexdigest() in PLAN.read_text(),
        "inventory",
    )
    return panel


def read_books(folder, tok):
    outputs = []
    for n in BOOKS:
        ref = re.search(rf"^\| \[{n}\].*?`([a-f0-9]{{64}})`", PLAN.read_text(), re.MULTILINE)[1]
        # No script, module or search path supplied by the input directory.
        raw = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                (
                    "import sys,pathlib; p=pathlib.Path(sys.argv[1]); "
                    "sys.exit(1) if p.is_symlink() or not p.is_file() or p.stat().st_size>2000000 else sys.stdout.buffer.write(p.read_bytes())"
                ),
                str((folder / f"pg{n}.txt").absolute()),
            ],
            cwd="/",
        )
        check(sha256(raw).hexdigest() == ref, f"book {n}")
        lines = raw.decode("utf-8").splitlines()
        (start,) = [k for k, x in enumerate(lines) if x.startswith("*** START")]
        (end,) = [k for k, x in enumerate(lines) if x.startswith("*** END")]
        ids = tok.encode(
            "\n".join(lines[start + 1 : end]), add_special_tokens=False, truncation=False
        )[2048:]
        check(len(ids) >= 4096, "book length")
        outputs.append(np.asarray(ids[: len(ids) // 128 * 128]).reshape(-1, 128))
    return outputs


def token(r, w):
    ids = r.encode(" " + w)
    check(len(ids) == 1 and r.encode("Answer: " + w) == r.encode("Answer:") + ids, "token " + w)
    return int(ids[0])


def donor(r, number, w):
    ids = list(r.encode(i.SHORT_DONOR.format(number=number, noun=w)))
    check(len(ids) == 9 and ids[8] == token(r, w), "short donor")
    return ids


def prompt(r, number, word, options, task):
    ids = i.render_literal_h2_prompt(r, number, word, options, task)[1]
    check(len(ids) == 67 and ids[44] == token(r, word), "receiver slot")
    return ids


def prepare(r, smoke=True):
    panel = inventory()
    words = functools.reduce(operator.iadd, panel.values(), [])
    old = functools.reduce(operator.iadd, i.POOLS.values(), []) + functools.reduce(
        operator.iadd, [v.split() for v in i008s_inputs.POOLS.values()], []
    )
    _, legacy = i.build_word_splits()
    check(
        set(words).isdisjoint(i.build_exclusion_set([w.lower() for w in old], legacy)),
        "historic overlap",
    )
    ids = [token(r, w) for w in words + LABELS + CODES + ["unknown", "word"]]
    check(len(ids) == len(set(ids)), "token collision")
    for w in words:
        donor(r, 700, w)
        for opts in permutations(LABELS):
            for task in ("copy", "category"):
                prompt(r, 700, w, list(opts), task)
    blocked = [w.lower() for w in old] + words + LABELS + CODES
    pool, _, _ = i.build_train_words(
        r, blocked, legacy, strict_pins=False, n_train_words=16000, n_cutoff=16000
    )
    pool = sorted(pool, key=lambda w: token(r, w))[8000 if smoke else 0 : 16000 if smoke else 8000]
    check(
        len(set(pool)) == 8000 and not set(ids).intersection(token(r, w) for w in pool),
        "pool leakage",
    )
    return sorted(pool)


def context(r, root, words, validation):
    rows = []
    n = len(words) // 4
    for arr in range(2):
        order = rng(root, 2 + arr if not validation else 4)
        if validation:
            order.random(arr * len(words) + 1)
        perm = order.permutation(words).tolist()
        for b in range(n):
            bank = perm[4 * b : 4 * b + 4]
            opts = i.p1_options_for_bank(arr, b)
            h1 = 840 + b if validation else 760 + b % 80
            h2 = 280 + b if validation else 200 + b % 80
            donors = [donor(r, h1, w) for w in bank]
            for q, w in enumerate(bank):
                slot = i.render_h1_prompt(r, h1, ["unknown"] * 4, q)[1]
                true = i.render_h1_prompt(r, h1, bank, q)[1]
                check(
                    len(slot) == len(true) == 66
                    and [j for j in range(66) if slot[j] != true[j]] == list(i.H1_SLOTS),
                    "H1",
                )
                copy = prompt(r, h2, "unknown", opts, "copy")
                sem = i.render_sem_prompt(r, h2, "unknown")[1]
                gold = token(r, w)
                target = list(r.encode(i.TARGET_PREFIX.format(number=h2, noun=w)))
                teacher = i.render_sem_prompt(r, h2, w)[1]
                check(
                    len(target) == 46
                    and len(sem) == 70
                    and target[:45] == teacher[:45]
                    and teacher == sem[:44] + [gold] + sem[45:]
                    and copy[:44] == sem[:44]
                    and prompt(r, h2, w, opts, "copy") == copy[:44] + [gold] + copy[45:],
                    "target alignment",
                )
                rows.append(
                    {
                        "word": w,
                        "h1": slot,
                        "donors": donors,
                        "copy": copy,
                        "sem": sem,
                        "teacher": teacher,
                        "target": target,
                        "gold": gold,
                    }
                )
    return rows


def training(r, root, pool):
    count = 320 if root == SMOKE else 4000
    words = rng(root, 1).permutation(pool).tolist()
    train = words[:count]
    blocked = i.build_exclusion_set(train, [])
    valid = rng(root, 4).permutation([w for w in words[count:] if w not in blocked]).tolist()[:80]
    check(
        len(valid) == 80 and len({token(r, w) for w in train + valid}) == count + 80,
        "disjoint training",
    )
    return {
        "train": context(r, root, train, False),
        "valid": context(r, root, valid, True),
        "words": train + valid,
        "seeds": [seed(root, k) for k in (5, 6, 7, 8)],
    }


def relation(r, n, options, codes):
    pairs = ", ".join(f"{k} means {v}" for k, v in zip(options, codes, strict=True))
    text = (
        "<|im_start|>system\n"
        + i.SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + f"Record {n}\nWord: unknown.\nCodes: {pairs}, shape means metal.\nTask: Give the code for the word's category."
        + r.tail
    )
    ids = list(r.encode(text))
    check(ids[44] == token(r, "unknown"), "relation")
    return ids


def evaluation(r, root, books, used, pool):
    panel = inventory()
    smoke = root == SMOKE
    if smoke:
        excluded = set(used)
        extra = [w for w in pool if w not in excluded][:120]
        panel = {k: extra[30 * j : 30 * j + 30] for j, k in enumerate(LABELS)}
    check(
        not {token(r, w) for w in used}.intersection(
            token(r, w) for w in functools.reduce(operator.iadd, panel.values(), [])
        ),
        "evaluation leakage",
    )
    pools = [rng(root, 1 + j).permutation(panel[k]).tolist() for j, k in enumerate(LABELS)]
    sh, swap, cipher, ret = [rng(root, k) for k in (5, 6, 10, 8)]
    send = []
    query = []
    for b in range(3 if smoke else 30):
        n = 700 + b
        phys = sh.permutation(4).tolist()
        ws = [pools[x][b] for x in phys]
        shuffled = ws.copy()
        while any(a == z for a, z in zip(shuffled, ws, strict=True)):
            swap.shuffle(shuffled)
        labels = [LABELS[phys[ws.index(w)]] for w in shuffled]
        opts = sh.permutation(LABELS).tolist()
        codes = cipher.permutation(CODES).tolist()
        for j in PAIRS[b % 3]:
            q = phys.index(j)
            word = ws[q]
            send.append(
                {
                    "word": word,
                    "gold": token(r, word),
                    "label": LABELS[j],
                    "other": token(r, shuffled[q]),
                    "other_label": labels[q],
                    "h1": i.render_h1_prompt(r, n, ["unknown"] * 4, q)[1],
                    "literal": i.render_h1_prompt(r, n, ws, q)[1],
                    "null": i.render_h1_noq_prompt(r, n, ["unknown"] * 4)[1],
                    "donors": [donor(r, n, w) for w in ws],
                    "permuted": [donor(r, n, w) for w in shuffled],
                    "relation": relation(r, n, LABELS, codes),
                    "code": token(r, codes[j]),
                }
            )
        for pair in range(2):
            for rot in range(4):
                order = opts[rot:] + opts[:rot]
                for m in range(2):
                    idx = b * 4 + pair * 2 + m
                    row = send[idx]
                    for task in ("copy", "category"):
                        neutral = prompt(r, n, "unknown", order, task)
                        literal = prompt(r, n, row["word"], order, task)
                        check(
                            literal == neutral[:44] + [row["gold"]] + neutral[45:], "eval alignment"
                        )
                        query.append(
                            {
                                "id": idx,
                                "task": task,
                                "bank": b,
                                "rotation": rot,
                                "options": order,
                                "neutral": neutral,
                                "literal": literal,
                                "gold": row["gold"] if task == "copy" else token(r, row["label"]),
                                "perm": row["other"]
                                if task == "copy"
                                else token(r, row["other_label"]),
                            }
                        )
    chunks = [a[ret.choice(len(a), 32, replace=False)].tolist() for a in books]
    return {"send": send, "query": query, "books": chunks}
