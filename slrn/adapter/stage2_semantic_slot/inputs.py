"""One fixed noun pair per cluster. No model outputs enter construction."""

from collections import Counter
from itertools import combinations
from random import Random

from ..bench import WORDS, Renderer, require
from ..stage2_fresh.inputs import digest
from ..stage2_heldout_values.inputs import word_split

SLOT = 44
NOTE = [32, 2805, 5185, 369, 279, 6604, 11017, 624]
TASKS = ("copy", "category")
SYSTEM = (
    "Read the record. For copy, repeat the word. For category, choose its category "
    "from the list. Reply with exactly one lowercase word."
)
CONTEXT = (
    "The following is a single dictionary entry. It contains one common noun. "
    "Keep the entry exactly as originally written. Do not change capitalization, "
    "add a definition, or give examples.\nEntry {number}\nTerm: {noun}"
)
PAIRS = "ef62210980f56e3bc1c7e3e511898d218a19a216b2928941a24b4096388ed590"
GRID = "c3f7c728a6e65d17f29460ea5d392d00a321791670fceb085bb2f4c569784cc6"
POOLS = {
    "animal": [
        "dog",
        "cat",
        "horse",
        "sheep",
        "lion",
        "tiger",
        "snake",
        "whale",
        "shark",
        "monkey",
        "elephant",
        "wolf",
        "fox",
        "deer",
        "frog",
        "turtle",
        "rabbit",
        "goose",
        "goat",
        "pig",
        "cow",
        "bird",
        "bee",
        "butterfly",
        "spider",
        "dolphin",
        "panda",
        "eagle",
        "owl",
        "lizard",
    ],
    "food": [
        "apple",
        "lemon",
        "peach",
        "pear",
        "cherry",
        "grape",
        "plum",
        "coconut",
        "strawberry",
        "banana",
        "pineapple",
        "mango",
        "onion",
        "garlic",
        "potato",
        "carrot",
        "cabbage",
        "corn",
        "rice",
        "pasta",
        "bread",
        "cake",
        "cheese",
        "pizza",
        "sandwich",
        "burger",
        "cookie",
        "cereal",
        "salad",
        "soup",
    ],
    "occupation": [
        "doctor",
        "teacher",
        "nurse",
        "artist",
        "writer",
        "farmer",
        "chef",
        "lawyer",
        "judge",
        "actor",
        "singer",
        "soldier",
        "dentist",
        "engineer",
        "scientist",
        "professor",
        "musician",
        "pilot",
        "painter",
        "journalist",
        "photographer",
        "architect",
        "baker",
        "mechanic",
        "plumber",
        "surgeon",
        "librarian",
        "accountant",
        "firefighter",
        "astronaut",
    ],
    "vehicle": [
        "car",
        "truck",
        "train",
        "plane",
        "boat",
        "ship",
        "bike",
        "bus",
        "van",
        "taxi",
        "bicycle",
        "motorcycle",
        "helicopter",
        "airplane",
        "aircraft",
        "jet",
        "rocket",
        "submarine",
        "yacht",
        "tractor",
        "ambulance",
        "wagon",
        "ferry",
        "scooter",
        "sedan",
        "jeep",
        "spacecraft",
        "canoe",
        "tram",
        "kayak",
    ],
}


def draw():
    rng = Random(180)
    pools = {k: v.copy() for k, v in POOLS.items()}
    for words in pools.values():
        rng.shuffle(words)
    pairs = []
    for i in range(10):
        for a, b in combinations(pools, 2):
            pair = [[a, pools[a].pop()], [b, pools[b].pop()]]
            pairs.append(pair[::-1] if i % 2 else pair)
    rng.shuffle(pairs)
    require(digest(pairs) == PAIRS, "noun draw drift")
    for pair in pairs:
        options = list(pools)
        rng.shuffle(options)
        yield pair, options


def prompt(r, number, word, options, task, displaced=False):
    note = "A short note for the reader follows.\n" if displaced else ""
    user = f"{note}Record {number}\nWord: {word}.\nCategories: {', '.join(options)}.\nTask: {task}."
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "chat template",
    )
    return text, list(r.encode(text))


def build(tok):
    r = Renderer(tok)
    nouns = [w for group in POOLS.values() for w in group]
    vocab = nouns + list(POOLS) + ["unknown"]
    tokens = {}
    for word in vocab:
        (token,) = r.encode(" " + word)
        tokens[word] = token
        require(r.encode("Answer: " + word) == r.encode("Answer:") + (token,), "answer boundary")
    require(len(set(tokens.values())) == 125 and tokens["unknown"] == 9788, "vocabulary")
    _, unseen = word_split()
    rows = []
    grid = []
    donors = {}
    for i, (pair, options) in enumerate(draw()):
        number = 100 + i
        for rotation in range(4):
            neutral = [prompt(r, number, "unknown", options, t)[1] for t in TASKS]
            for role, (label, w) in enumerate(pair):
                provenance = (
                    "outside"
                    if w not in WORDS
                    else ("unseen" if WORDS.index(w) in unseen else "seen")
                )
                donor = i * 16 + role * 2
                for j, task in enumerate(TASKS):
                    text, x = prompt(r, number, w, options, task)
                    answer = w if not j else label
                    gold = tokens[answer]
                    n = neutral[j]
                    require(
                        len(x) == 67
                        and x[SLOT] == tokens[w]
                        and n == x[:SLOT] + [9788] + x[SLOT + 1 :]
                        and list(r.encode(text + " " + answer)) == x + [gold],
                        "token boundary",
                    )
                    if len(rows) == donor:
                        c = list(r.encode(CONTEXT.format(number=number, noun=w)))
                        d = prompt(r, number, w, options, task, True)[1]
                        require(
                            len(c) == 45 and c[-1] == tokens[w] and d == x[:36] + NOTE + x[36:],
                            "context/displacement",
                        )
                        donors[str(donor)] = {"C": c + x[45:], "D": d}
                    grid.append([x, n, SLOT, gold])
                    rows.append(
                        {
                            "word": w,
                            "label": label,
                            "provenance": provenance,
                            "rotation": rotation,
                            "order": " ".join(options),
                            "position": options.index(label),
                            "donor": donor,
                            "opponent": len(rows) ^ 2,
                            "true": x,
                            "neutral": n,
                            "gold": gold,
                        }
                    )
            options = options[1:] + options[:1]
    require(digest(grid) == GRID and len(donors) == 120, "registered grid")
    for i, row in enumerate(rows):
        x = row["true"]
        require(
            sum(a != b for a, b in zip(x, rows[i ^ 1]["true"], strict=True)) == 1
            and [j for j, (a, b) in enumerate(zip(x, rows[i ^ 2]["true"], strict=True)) if a != b]
            == [SLOT]
            and x[:45] == rows[row["donor"]]["true"][:45],
            "crossed rows",
        )
    require(
        Counter(x["provenance"] for x in rows[::16] + rows[2::16])
        == {"outside": 45, "seen": 60, "unseen": 15},
        "provenance",
    )
    return {
        "rows": rows,
        "donors": donors,
        "choices": [tokens[w] for w in vocab[:-1]],
        "batch_starts": list(range(0, 960, 64)),
        "grid": GRID,
    }
