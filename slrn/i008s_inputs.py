"""I-008s. Reuse the registered arrangement, replace only evaluation nouns."""

from random import Random

from slrn.adapter.stage2_trained_foldback_v2 import inputs as i
from slrn.frozen_study import check

POOLS = {
    "animal": (
        "ape beetle buffalo camel carp crab ox dove doe hare hawk hen kitten leopard llama calf "
        "moth pigeon pony puppy yak rat robin cougar squirrel stag trout viper worm elk"
    ),
    "food": (
        "almond avocado barley beans broccoli cauliflower celery curry fries ginger hamburger "
        "jam jelly lettuce mushroom mustard noodles olive peanut peas pudding pumpkin raspberry "
        "sausage spinach steak sushi syrup walnut yogurt"
    ),
    "occupation": (
        "administrator analyst athlete auditor author banker barber broker butcher cashier "
        "clerk comedian composer consultant dancer designer detective economist editor "
        "historian inspector instructor magician merchant miner physicist programmer sailor "
        "tailor waiter"
    ),
    "vehicle": (
        "automobile camper UAV buggy caravan carriage RV cart convertible coupe cruiser "
        "transporter tug kart pickup raft rover shuttle skateboard sled spaceship subway drones "
        "cycle trailer vessel wheelchair SUV ATV liner"
    ),
}


def build(tok, seed):
    panel = i.build(tok, p_branch="P1", strict_pins=True)
    r = i.Renderer(tok)
    legacy = [w for pool in i.POOLS.values() for w in pool]
    old = panel["val_words"]
    train = panel["train_words"]
    fresh = []
    rename = {}
    rng = Random(f"{seed}/eval")
    for cat, words in POOLS.items():
        pool = words.split()
        rng.shuffle(pool)
        rename.update(zip(i.POOLS[cat], pool, strict=True))
        fresh.extend(pool)
    check(
        len(set(fresh)) == 120
        and set(fresh).isdisjoint(set(train) | i.build_exclusion_set(legacy, old)),
        "fresh overlap",
    )
    pool, *_ = i.build_train_words(
        r, legacy, old, strict_pins=False, n_train_words=i.N_ELIGIBLE_CUTOFF
    )
    check(pool[:4000] == train, "training recipe")
    blocked = i.build_exclusion_set(legacy + fresh, old + train)
    words = Random(f"{seed}/select").sample([w for w in pool[4000:] if w not in blocked], 80)
    tokens = panel["tokens"]
    for word in words + fresh:
        (tid,) = r.encode(" " + word)
        check(
            r.encode("Answer: " + word) == r.encode("Answer:") + (tid,)
            and tid not in tokens.values(),
            "token overlap",
        )
        tokens[word] = tid
    donors = panel["short_donors"]

    def register(number, w, tid):
        key = f"{number}:{w}"
        ids = list(r.encode(i.SHORT_DONOR.format(number=number, noun=w)))
        check(len(ids) == i.SHORT_LEN and ids[i.SHORT_SLOT] == tid, "donor")
        donors[key] = {"number": number, "word": w, "token": tid, "ids": ids}
        return key

    ctx, neutral, sem, prompts, _ = i._build_split_contexts(
        r,
        words,
        tokens,
        donors,
        register,
        p_branch="P1",
        n_arrangements=2,
        n_banks=20,
        seed_base=Random(f"{seed}/arr").getrandbits(63),
        h1_offset=860,
        h2_offset=300,
        num_cycle=None,
        sem_len=i.SEM_LEN,
        unknown_tok=tokens["unknown"],
        is_val=True,
    )
    check(len(ctx) == 160, "selection rows")
    panel["selection"] = {
        "val_contexts": ctx,
        "val_h2_neutral": neutral,
        "val_sem_neutral": sem,
        "val_sem_prompts": prompts,
        "val_words": words,
        "candidates": {"val_copy": [tokens[w] for w in words]},
    }
    for b in panel["banks"]:
        for prefix in ("", "perm_"):
            ws = [rename[w] for w in b[prefix + "words"]]
            b[prefix + "words"] = ws
            b[prefix + "donor_keys"] = [register(b["number"], w, tokens[w]) for w in ws]
    for h in panel["h1_rows"]:
        b = panel["banks"][h["bank_id"]]
        for prefix in ("", "perm_"):
            w = rename[h[prefix + "word"]]
            h[prefix + "word"] = w
            h[prefix + "gold"] = tokens[w]
            h[prefix + "donor_keys"] = b[prefix + "donor_keys"]
        text, h["true"] = i.render_h1_prompt(r, b["number"], b["words"], h["slot_q"])
        check(list(r.encode(text + " " + h["word"])) == h["true"] + [h["gold"]], "H1")
    for h in panel["h2_rows"]:
        for prefix in ("", "perm_"):
            w = rename[h[prefix + "word"]]
            h[prefix + "word"] = w
            if h["task"] == "copy":
                h[prefix + "gold"] = tokens[w]
        expected = h["neutral"].copy()
        expected[i.H2_SLOT] = tokens[h["word"]]
        _, h["true"] = i.render_literal_h2_prompt(
            r, h["h2_number"], h["word"], h["options"], h["task"]
        )
        check(expected == h["true"], "H2")
    panel["candidates"]["copy"] = [tokens[w] for w in fresh]
    panel["short_donors"] = {k: d for k, d in donors.items() if d["word"] not in rename}
    for w in legacy:
        del tokens[w]
    audit = panel["audit"]
    audit["template_sha256"] = audit.pop("step1_data_sha256")
    audit.update(
        banks_sha256=i.digest(panel["banks"]),
        n_short_donors=len(panel["short_donors"]),
        selection_sha256=i.digest(panel["selection"]),
        fresh_sha256=i.digest(fresh),
        seed=seed,
    )
    return panel
