"""Deterministic 384/128 value-word split, 19,792-set ledger and fresh V1 panels."""

from dataclasses import replace
from random import Random

from ..bench import GAP, QUESTION, WORDS, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case, sample
from ..stage2_fresh.inputs import digest, exclusions, keyset
from ..stage2_independent_writer import inputs as iw
from ..stage2_intermediate.inputs import dev as inter_dev
from ..stage2_readout_fit.inputs import short_only, split_audit
from ..stage2_single_fact import inputs as sf
from ..stage2_value_position import inputs as vp
from ..stage2_writer_moments import inputs as wm
from ..stage2_writer_position import inputs as wp
from .protocol import PRIOR_LEDGER, SPLIT_SHA, UNION_SHA

COUNTS = {"train": 512, "dev": 512}
SPLIT_SEED = 150
TRAIN_SEED = 151
DEV_SEED = 152
SHUFFLE_SEED = 153


def word_split(seed=SPLIT_SEED):
    order = list(range(len(WORDS)))
    Random(seed).shuffle(order)
    v_seen = sorted(order[:384])
    v_unseen = sorted(order[384:])
    require(
        len(v_seen) == 384
        and len(v_unseen) == 128
        and set(v_seen).isdisjoint(v_unseen)
        and digest({"seen": v_seen, "unseen": v_unseen}) == SPLIT_SHA,
        "word split drift",
    )
    return v_seen, v_unseen


def ledger(wr_manifest):
    seen, _ = exclusions()
    for seed in (87, 90, 93):
        seen.update(map(keyset, inter_dev(seed)))
    for i in range(128):
        seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/96/dev/{i}"))))
    seen.update(keyset(sample("train", i)) for i in range(7568, 8592))
    for i in range(sf.COUNT):
        seen.update(keyset(h) for h in sf.draw(i)[0])
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/104/dev/{i}"))
        m = vp.grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, vp.grow(m, 64, i)))
    for p in range(4):
        for i in range(96):
            seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/107/dev/{p}/{i}"))))
    for p in range(2):
        for i in range(96):
            seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/108/dev/{p}/{i}"))))
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/109/dev/{i}"))
        m = wp.grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, wp.grow(m, 64, i)))
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/112/dev/{i}"))
        m = iw.grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, iw.grow(m, 64, i)))
    for i in range(320):
        h = _draw(16, i, "dev", Random(f"slrn-s2/115/dev/{i}"))
        m = wm.grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, wm.grow(m, 64, i)))
    for seed in (118, 123):
        for i in range(48):
            seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/{seed}/dev/{i}"))))
    for split, seed, n in (
        ("train", 128, 256),
        ("dev", 129, 256),
        ("train", 133, 256),
        ("dev", 134, 512),
        ("train", 139, 256),
        ("dev", 140, 512),
        ("train", 143, 256),
        ("dev", 144, 512),
    ):
        for i in range(n):
            seen.add(keyset(_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))))
    require(
        len(seen) == wr_manifest["distinct"] == 19792
        and digest(sorted(seen)) == wr_manifest["union"] == PRIOR_LEDGER,
        "prior ledger drift",
    )
    return seen


def open_history(h, i, v_seen):
    rng = Random(f"slrn-s2/{TRAIN_SEED}/open/{i}")
    labels = tuple(rng.choice(v_seen) for _ in range(len(h.keys)))
    target_label = labels[h.queries[h.change]]
    others = [v for v in v_seen if v != target_label]
    return replace(h, labels=labels, new=rng.choice(others))


def balanced_dev_history(h, i, v_seen, v_unseen):
    rng = Random(f"slrn-s2/{DEV_SEED}/dev-labels/{i}")
    labels = list(h.labels)
    for q in range(4):
        slots = sorted(s for s in h.queries if s // 4 == q)
        require(len(slots) == 2, "quarter drift")
        if rng.randrange(2):
            slots.reverse()
        labels[slots[0]] = rng.choice(v_seen)
        labels[slots[1]] = rng.choice(v_unseen)
    new_val = (labels[h.queries[h.change]] + 1) % len(WORDS)
    return replace(h, labels=tuple(labels), new=new_val)


def render_item(r, split, i, h, header, wrapper, period):
    c = Case(i, h, r.render(h), derange(16, i))
    w = writer(r, c, wrapper, period)
    item = vp.Item(c, w, tuple(range(16)))
    require(
        w.start == len(c.row.original) + GAP
        and sorted(j // 4 for j in h.queries) == [0, 0, 1, 1, 2, 2, 3, 3]
        and c.row.original[:header] == r.encode(r.header),
        "write layout",
    )
    meta = short_only(
        {
            "split": split,
            "index": i,
            "keys": h.keys,
            "header": header,
            "short": c.row.original,
            "slots16": c.row.writes,
            "target": h.queries,
            "suffixes": c.row.suffixes,
            "gold": [r.values[j] for j in c.row.targets],
            "start": w.start,
            "writer": w.sequences,
        }
    )
    iw.independent(r, item, meta, wrapper)
    del meta["long"], meta["slots64"]
    return item, meta


def build(tok, wr_manifest):
    seen = ledger(wr_manifest)
    r = Renderer(tok)
    require(r.values == wr_manifest["values"] and GAP == 512, "vocabulary or gap drift")
    v_seen, v_unseen = word_split(SPLIT_SEED)
    seen_tokens = [r.values[j] for j in v_seen]
    unseen_tokens = [r.values[j] for j in v_unseen]
    seen_set = set(seen_tokens)
    unseen_set = set(unseen_tokens)
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")

    train_open, train_closed = [], []
    meta_open, meta_closed = [], []
    for i in range(COUNTS["train"]):
        h_closed = _draw(16, i, "train", Random(f"slrn-s2/{TRAIN_SEED}/train/{i}"))
        ks = keyset(h_closed)
        require(ks not in seen, "train background overlap")
        seen.add(ks)
        h_open = open_history(h_closed, i, v_seen)
        require(
            all(lbl in v_seen for lbl in h_open.labels) and h_open.new in v_seen,
            "unseen word leaked into OPEN train",
        )
        it_o, m_o = render_item(r, "train", i, h_open, header, wrapper, period)
        it_c, m_c = render_item(r, "train", i, h_closed, header, wrapper, period)
        require(
            m_o["keys"] == m_c["keys"]
            and m_o["target"] == m_c["target"]
            and m_o["start"] == m_c["start"]
            and m_o["writer"] == m_c["writer"]
            and m_o["suffixes"] == m_c["suffixes"],
            "train open/closed structural mismatch",
        )
        train_open.append(it_o)
        train_closed.append(it_c)
        meta_open.append(m_o)
        meta_closed.append(m_c)

    order = list(range(COUNTS["dev"]))
    Random(SHUFFLE_SEED).shuffle(order)
    dev_items, meta_dev = [], []
    for i in order:
        h0 = _draw(16, i, "dev", Random(f"slrn-s2/{DEV_SEED}/dev/{i}"))
        ks = keyset(h0)
        require(ks not in seen, "dev background overlap")
        seen.add(ks)
        h_dev = balanced_dev_history(h0, i, v_seen, v_unseen)
        it_d, m_d = render_item(r, "dev", i, h_dev, header, wrapper, period)
        unseen_flags = [tok_id in unseen_set for tok_id in m_d["gold"]]
        require(
            sum(unseen_flags) == 4
            and all(
                sum(
                    unseen_flags[k]
                    for k, slot in enumerate(m_d["target"])
                    if slot // 4 == q
                )
                == 1
                for q in range(4)
            ),
            "dev quarter unseen balance drift",
        )
        m_d["unseen"] = unseen_flags
        dev_items.append(it_d)
        meta_dev.append(m_d)

    require(len(seen) == 20816 and digest(sorted(seen)) == UNION_SHA, "union ledger drift")
    audit_open = split_audit(meta_open, meta_dev)
    audit_closed = split_audit(meta_closed, meta_dev)
    open_all_labels = {row[-2] for m in meta_open for row in m["independent"]}
    require(open_all_labels.isdisjoint(unseen_set), "OPEN train contains unseen token")
    require(open_all_labels <= seen_set, "OPEN train contains unknown token")

    manifest = {
        "prior": PRIOR_LEDGER,
        "distinct": len(seen),
        "union": UNION_SHA,
        "values": r.values,
        "split_seed": SPLIT_SEED,
        "split_sha256": SPLIT_SHA,
        "v_seen_indices": v_seen,
        "v_unseen_indices": v_unseen,
        "v_seen_tokens": seen_tokens,
        "v_unseen_tokens": unseen_tokens,
        "word_lengths": {
            "seen_mean_chars": sum(len(WORDS[j]) for j in v_seen) / len(v_seen),
            "unseen_mean_chars": sum(len(WORDS[j]) for j in v_unseen) / len(v_unseen),
        },
        "split_audit": {"open": audit_open, "closed": audit_closed},
        "open_train_unique_labels": len(open_all_labels),
        "train_open": meta_open,
        "train_closed": meta_closed,
        "dev": meta_dev,
    }
    panels = {"train_open": train_open, "train_closed": train_closed, "dev": dev_items}
    return panels, manifest
