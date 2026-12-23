"""One fixed 2 x 2 grid per record. Neither answers nor option lists enter a forward."""

from collections import Counter
from random import Random
from string import ascii_lowercase

from ..bench import WORDS, Renderer, require

SYSTEM = "Read the record. Reply with exactly one lowercase letter."
INSTRUCTIONS = ("first", "last")


def pairs():
    require(
        len(set(WORDS)) == len(WORDS) == 512
        and all(w.isascii() and w.isalpha() and w.islower() for w in WORDS),
        "vocabulary",
    )
    result = []
    for n, size, count in ((4, 162, 56), (5, 132, 42), (6, 97, 30)):
        pool = [w for w in WORDS if len(w) == n and w[0] != w[-1]]
        require(len(pool) == size, "pool")
        Random(156 + n).shuffle(pool)
        for _ in range(count):
            a = pool.pop(0)
            b = next((w for w in pool if len(set(a[0] + a[-1] + w[0] + w[-1])) == 4), None)
            require(b is not None, "missing partner")
            pool.remove(b)
            result.append((a, b))
    rng = Random(163)
    rng.shuffle(result)
    require(len(result) == 128 and len({w for p in result for w in p}) == 256, "pair overlap")
    return [p[::-1] if rng.randrange(2) else p for p in result]


def prompt(r, number, word, instruction, tokens):
    user = f"Record {number}\nWord: {word}.\nWhat is the {instruction} letter of this word?"
    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "template drift",
    )
    ids = r.encode(text)
    slot = len(r.encode(text.split("Word:")[0] + "Word:"))
    require(ids[slot : slot + 1] == r.encode(" " + word), "slot drift")
    for letter, token in zip(ascii_lowercase, tokens, strict=True):
        require(r.encode(text + " " + letter) == ids + (token,), "answer boundary")
    return {"text": text, "ids": list(ids), "slot": slot, "end": len(ids) - 1}


def changes(x, y):
    return [(i, a, b) for i, (a, b) in enumerate(zip(x["ids"], y["ids"], strict=True)) if a != b]


def build(tok):
    r = Renderer(tok)
    tokens = []
    for c in ascii_lowercase:
        (token,) = r.encode(" " + c)
        tokens.append(token)
    require(len(set(tokens)) == 26 and r.encode(" unknown") == (9788,), "labels")
    true, neutral = [], []
    for i, words in enumerate(pairs()):
        for instruction in INSTRUCTIONS:
            neutral.append(prompt(r, 100 + i, "unknown", instruction, tokens))
        for w in words:
            for j, instruction in enumerate(INSTRUCTIONS):
                row = prompt(r, 100 + i, w, instruction, tokens)
                idx = WORDS.index(w)
                q = 2 * i + j
                require(
                    changes(row, neutral[q]) == [(row["slot"], r.values[idx], 9788)],
                    "receiver alignment",
                )
                gold = tokens[ascii_lowercase.index(w[0] if j == 0 else w[-1])]
                lines = row["text"].splitlines()
                parsed = next(x for x in lines if x.startswith("Word: "))[6:-1]
                question = next(x for x in lines if x.startswith("What is the "))
                answer = parsed[0] if " first " in question else parsed[-1]
                require(
                    parsed == w
                    and r.encode(row["text"] + " " + answer) == tuple(row["ids"]) + (gold,),
                    "gold",
                )
                true.append(dict(**row, word=idx, neutral=q, gold=gold, donor=len(true) - j))
        require(len({x["gold"] for x in true[-4:]}) == 4, "ambiguous quartet")
    rows = true + neutral
    s = rows[0]["slot"]
    require(
        len({x["text"] for x in rows}) == 768
        and all(x["slot"] == s and x["end"] == 44 and len(x["ids"]) == 45 for x in rows),
        "alignment",
    )
    require(Counter(x["neutral"] for x in true) == dict.fromkeys(range(256), 2), "neutral map")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        ((k, u, v),) = changes(a, b)
        require(k > s and (u, v) == (1156, 1537), "instruction drift")
    return {
        "true": true,
        "neutral": neutral,
        "slot": s,
        "positions": list(range(45)),
        "letters": tokens,
        "batch_starts": list(range(0, 512, 64)),
    }
