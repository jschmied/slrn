"""Balanced two-key interventions. No inferred answers enter a question."""

from dataclasses import asdict, dataclass
from itertools import combinations
from random import Random

from ..bench import GAP, QUESTION, WORDS, Renderer, _draw, require, stem
from ..s1_data import make_case, sample
from ..stable_address.inputs import WriteInput, from_prefix
from ..stage2_fresh.inputs import check, digest, keyset
from ..stage2_replication.inputs import dev, prior_keys

COUNT = 128
PRIOR = "086ad89fb136c7a31a681620fde04a3da94e63e8e93a1cc5aae3d1a0dd69677b"
YES, NO = 7414, 2308
GOLD = (YES, NO, NO, YES)
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))
SYSTEM = "Decide whether the two records have the same code word. Answer with Yes or No only."
ASK = "\nDo the two records have the same code word?"


@dataclass(frozen=True)
class Trial:
    index: int
    slots: tuple
    codes: tuple
    labels: tuple
    permutation: tuple
    marks: tuple
    writes: tuple
    writer: WriteInput
    queries: tuple
    latent: tuple
    cues: tuple
    explicit: tuple


def roles(i, h):
    # A rectangle's two names share exactly the same relation set.
    relations = {}
    for name, rel in h.keys:
        relations.setdefault(name, set()).add(rel)
    components = [frozenset(relations[name]) for name, _ in h.keys]
    groups = set(components)
    require(
        len(groups) == 4
        and len(set.union(*(set(g) for g in groups))) == 8
        and all(len(g) == 2 and components.count(g) == 4 for g in groups),
        "rectangle drift",
    )
    rng = Random(f"slrn-s2/96/roles/{i}")
    a, b = rng.choice(
        [(j, k) for j, k in combinations(sorted(h.queries), 2) if components[j] != components[k]]
    )
    codes = tuple(rng.sample([j for j in range(512) if j not in h.labels], 4))
    return ((b, a) if i % 2 else (a, b)), codes


def comparison(r, stems, words, reverse):
    x, y = stems[::-1] if reverse else stems
    u, v = words[::-1] if reverse else words
    left = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\nFirst record:"
    mid = "\nSecond record:"
    user = "First record:" + x + u + mid + y + v + ASK
    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = left + x + u + mid + y + v + ASK + r.tail
    ids = r.encode(text)
    ends = (len(r.encode(left + x)) - 1, len(r.encode(left + x + u + mid + y)) - 1)
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text
        and ids == sum((r.encode(piece) for piece in (left, x, u, mid, y, v, ASK + r.tail)), ())
        and ends[0] < ends[1] < len(ids) - 1
        and all((ids[t],) == r.encode(" is") for t in ends)
        and r.encode(text + " Yes") == ids + (YES,)
        and r.encode(text + " No") == ids + (NO,),
        "comparison token drift",
    )
    return ids, ends[::-1] if reverse else ends


def trial(r, i, h):
    row = r.render(h)
    (period,) = r.encode(".")
    case = make_case(i, h, row, period)
    slots, codes = roles(i, h)
    stems = tuple(stem(*h.keys[j]) for j in slots)
    reverse = bool((i // 2) % 2)
    latent, cues = comparison(r, stems, ("", ""), reverse)
    explicit = tuple(
        comparison(r, stems, tuple(" " + WORDS[codes[j]] for j in pair), reverse)[0]
        for pair in PAIRS
    )
    require(all(len(s) == len(latent) + 2 for s in explicit), "explicit length drift")
    cues16 = tuple(r.encode(stem(*key)) for key in h.keys)
    wrapper = r.encode(QUESTION + r.tail)

    def address(ids):
        return from_prefix(ids, row.writes, GAP, cues16, wrapper)

    writer = address(row.original)
    queries = tuple(row.suffixes[h.queries.index(j)] for j in slots)
    require(
        queries == tuple(writer.sequences[j] for j in slots)
        and GAP == len(row.gap) == 512
        and len(wrapper) == 15,
        "address drift",
    )
    writes = []
    # Neutral, Au, Av, Bu, Bv, followed by four ordinary causal rewrites.
    for pair in ((2, 3), (0, 3), (1, 3), (2, 0), (2, 1), *PAIRS):
        ids = list(row.original)
        for slot, code in zip(slots, pair, strict=True):
            ids[row.writes[slot]] = r.values[codes[code]]
        ids = tuple(ids)
        require(
            address(ids) == writer and all(ids[m + 1] == period for m in row.writes),
            "write position drift",
        )
        writes.append(ids)
    return Trial(
        i,
        slots,
        tuple(r.values[c] for c in codes),
        tuple(r.values[c] for c in h.labels),
        case.permutation,
        row.writes,
        tuple(writes),
        writer,
        queries,
        latent,
        cues,
        explicit,
    )


def build(tok, fresh, inter, repl):
    prior = prior_keys(fresh, inter)
    old = dev(93)
    require(
        check(old, prior) == repl["keysets_sha256"]
        and digest(sorted(prior)) == repl["prior_sha256"],
        "replication keys changed",
    )
    prior.update(map(keyset, old))
    require(len(prior) == 11120 and digest(sorted(prior)) == PRIOR, "prior drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "code list drift")
    group = [_draw(16, i, "dev", Random(f"slrn-s2/96/dev/{i}")) for i in range(COUNT)]
    key_hash = check(group, prior)

    def prepare(histories):
        cases = [trial(r, i, h) for i, h in enumerate(histories)]
        Random(97).shuffle(cases)
        return cases

    fixtures = prepare([sample("train", i) for i in range(16)])
    cases = prepare(group)
    manifest = {
        "prior_sha256": PRIOR,
        "keysets_sha256": key_hash,
        "training_sha256": digest([asdict(t) for t in fixtures]),
        "trials": [asdict(t) for t in cases],
        "gold": GOLD,
        "donors": [cases[i ^ 1].index for i in range(COUNT)],
    }
    return fixtures, cases, manifest
