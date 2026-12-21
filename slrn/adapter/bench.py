"""Stage 0 dev only. The generator is independent of model predictions."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

CELLS = (16, 32)
COUNT = 512
GAP = 512
# Hash of (draw, both writes, write indices, gap) from the r5 renderer at 20fa335.
R5_PAIRS_SHA = "f0248b97639c6aac9407e59b44201682407503bc7717bce174081f06140658d3"
WORDS = Path(__file__).with_name("values.txt").read_text().split()
RELATIONS = [
    "locker",
    "desk",
    "room",
    "badge",
    "ticket",
    "mail",
    "file",
    "shelf",
    "phone",
    "safe",
    "box",
    "radio",
    "door",
    "car",
    "seat",
    "bag",
]
FILLER = (
    " It was raining.",
    " It was sunny.",
    " A breeze passed.",
    " It was late.",
    " The wind stopped.",
    " It was quiet.",
    " It was cold.",
    " It was dark.",
)
QUESTION = " Which code word completes the following record?"
SYSTEM = "Read the records carefully. Answer the question with only the exact code word."
# Reserve distinct consonants for each split. Stage 0 uses development only.
POOLS = {"train": "bcdf", "dev": "ghjk", "test": "lmnp", "confirmation": "rstv"}


@dataclass(frozen=True)
class History:
    keys: tuple[tuple[str, str], ...]
    labels: tuple[int, ...]
    queries: tuple[int, ...]
    change: int  # index into queries
    new: int
    filler: tuple[str, ...]
    gap: str


def draw(n, index):
    if n not in CELLS or not 0 <= index < COUNT:
        raise ValueError("outside stage-0 dev")
    return _draw(n, index, "dev", Random(f"slrn-adapter-r5/dev/{n}/{index}"))


def _draw(n, index, split, rng):
    syllables = [c + v for c in POOLS[split] for v in "aeiou"]
    names = [a.title() + b for a in syllables for b in syllables]
    names = rng.sample(names, n)
    relations = rng.sample(RELATIONS, n // 2)
    keys, queries = [], []
    # Each 2x2 rectangle has one same-name and one same-relation foil per key.
    for i in range(0, n, 4):
        a, b = names[i : i + 2], names[i + 2 : i + 4]
        block = [(x + " " + y, rel) for x, y in (a, b) for rel in relations[i // 2 : i // 2 + 2]]
        keys.extend(block)
    rng.shuffle(keys)  # Keep foil distance independent of quartet construction.
    for start in range(0, n, n // 4):
        queries.extend(rng.sample(range(start, start + n // 4), 2))
    rng.shuffle(queries)
    change = rng.choice([j for j, q in enumerate(queries) if q // (n // 4) == index % 4])
    labels = tuple(rng.randrange(512) for _ in keys)
    new = (labels[queries[change]] + rng.randrange(1, 512)) % 512
    return History(
        tuple(keys),
        labels,
        tuple(queries),
        change,
        new,
        tuple(rng.choices(FILLER, k=n - 1)),
        "".join(rng.choices(FILLER, k=GAP // 4)),
    )


@dataclass(frozen=True)
class Rendered:
    original: tuple[int, ...]  # write only
    edited: tuple[int, ...]
    writes: tuple[int, ...]
    gap: tuple[int, ...]
    suffixes: tuple[tuple[int, ...], ...]
    targets: tuple[int, ...]  # indices in the 512-word list
    change: int
    new: int

    def positions(self):
        return 2 * (len(self.original) + len(self.gap) + sum(map(len, self.suffixes)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stem(name, relation):
    """The public two-field cue, including the leading space but no answer."""
    return f" The {relation} code for {name} is"


class Renderer:
    def __init__(self, tok):
        self.tok = tok
        self.values = []
        for word in WORDS:
            ids = self.encode(" " + word)
            require(len(ids) == 1, "multi-token value")
            self.values.append(ids[0])
        require(len(self.values) == len(set(self.values)) == 512, "ambiguous values")
        for text in FILLER:
            require(len(self.encode(text)) == 4, "gap unit changed")
        self.header = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\nRecords:"
        self.tail = "<|im_end|>\n<|im_start|>assistant\nAnswer:"
        # Check all labels, even if a particular draw never queries them.
        sample = stem("Gaha Jaki", "desk")
        for word, token in zip(WORDS, self.values):
            for left, right in [
                (self.header + sample, "."),
                (self.tail + sample, ""),
            ]:
                require(
                    self.encode(left + " " + word + right)
                    == self.encode(left) + (token,) + self.encode(right),
                    "context-dependent label",
                )

    def encode(self, text):
        return tuple(self.tok.encode(text, add_special_tokens=False, truncation=False))

    def render(self, h):
        require(len(set(h.keys)) == len(h.keys), "duplicate record key")
        stems = [stem(*key) for key in h.keys]
        cues = [self.encode(text) for text in stems]
        require(all(cues) and len(set(cues)) == len(cues), "ambiguous stem IDs")
        gap = self.encode(h.gap)
        require(len(gap) == GAP, "gap length changed")
        suffixes, variants = [], []
        for edited in (False, True):
            labels = list(h.labels)
            if edited:
                labels[h.queries[h.change]] = h.new
            text = self.header
            writes = []
            for i, (cue, label) in enumerate(zip(stems, labels, strict=True)):
                if i:
                    text += h.filler[i - 1]
                text += cue
                writes.append(len(text))
                text += " " + WORDS[label] + "."
            enc = self.tok(
                text, add_special_tokens=False, return_offsets_mapping=True, truncation=False
            )
            prefix = tuple(enc.input_ids)
            offsets = {a: (j, b) for j, (a, b) in enumerate(enc.offset_mapping)}
            indices = []
            for start, label, cue in zip(writes, labels, cues, strict=True):
                j, end = offsets[start]
                require(
                    end == start + 1 + len(WORDS[label]) and prefix[j] == self.values[label],
                    "fact boundary",
                )
                require(prefix[j - len(cue) : j] == cue, "fact stem IDs changed")
                indices.append(j)
            if not edited:
                marks = tuple(indices)
            else:
                require(tuple(indices) == marks, "edit moved writes")
            variants.append(prefix)
            for j, q in enumerate(h.queries):
                user = text[len(self.header) :] + h.gap + QUESTION
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Records:" + user},
                    {"role": "assistant", "content": "Answer:" + stems[q]},
                ]
                rendered = self.tok.apply_chat_template(
                    messages, tokenize=False, continue_final_message=True
                )
                ending = QUESTION + self.tail + stems[q]
                require(rendered == text + h.gap + ending, "unexpected chat template")
                suffix = self.encode(ending)
                require(suffix[-len(cues[q]) :] == cues[q], "answer stem IDs changed")
                if edited:
                    require(suffix == suffixes[j], "edit changed question")
                else:
                    suffixes.append(suffix)
                prompt = prefix + gap + suffix
                require(
                    len(prompt) + 1 <= 32768 and self.encode(rendered) == prompt,
                    "prompt boundary or length",
                )
                require(
                    self.encode(rendered + " " + WORDS[labels[q]])
                    == prompt + (self.values[labels[q]],),
                    "answer boundary",
                )
        a, b = variants
        diffs = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        require(diffs == [marks[h.queries[h.change]]], "edit must replace one value token")
        return Rendered(
            a,
            b,
            marks,
            gap,
            tuple(suffixes),
            tuple(h.labels[q] for q in h.queries),
            h.change,
            h.new,
        )


def prepare(tok):
    renderer = Renderer(tok)
    cells = {}
    digest = sha256(str(renderer.values).encode())
    invariant = sha256()
    for n in CELLS:
        cells[n] = []
        for i in range(COUNT):
            history = draw(n, i)
            row = renderer.render(history)
            invariant.update(
                repr((history, row.original, row.edited, row.writes, row.gap)).encode()
            )
            digest.update(repr(row).encode())
            cells[n].append(row)
    require(invariant.hexdigest() == R5_PAIRS_SHA, "r5 draws or write/gap IDs changed")
    return cells, renderer.values, digest.hexdigest()
