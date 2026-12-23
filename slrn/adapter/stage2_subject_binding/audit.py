"""Cross-check the verdict from saved greedy tokens and literal subject positions."""

import json
from fractions import Fraction

from ..bench import require
from .inputs import batch_id


def check_decision(store):
    def read(name):
        return json.loads((store.out / (name + ".json")).read_text())

    p = read("manifest")
    result = read("binding")["result"]
    sealed = read("text")["result"]
    require(
        result["gate"] == sealed["gate"] and result["T"] == sealed["T"], "changed text evidence"
    )
    eligible = set()
    verdict = "INCONCLUSIVE"
    for arm in ("T", "direct", "matched", "repeated"):
        predictions = [store.read(arm + "-" + batch_id(b))["top"].tolist() for b in range(16)]
        successes = set()
        reversals = set()
        counts = []
        for i in range(36):
            hits = wrong = 0
            for b, values in enumerate(predictions):
                t = p["batches"][batch_id(b)][i]["T"]
                asked = t[-9]
                require(asked in (t[48], t[58]) and t[48] != t[58], "invalid record labels")
                target, rival = (t[50], t[60]) if asked == t[48] else (t[60], t[50])
                hits += values[i] == target
                wrong += values[i] == rival
            counts.append(hits)
            if hits == 16:
                successes.add(i)
            if wrong == 16:
                reversals.add(i)
        if arm == "T":
            eligible = successes
        for key, pairs in (("all", set(range(36))), ("E", eligible)):
            s = result[arm][key]
            require(
                (s["pairs"], s["hits"], s["strict"], s["reverse"])
                == (
                    len(pairs),
                    sum(counts[i] for i in pairs),
                    len(successes & pairs),
                    len(reversals & pairs),
                ),
                "literal recount mismatch",
            )
        if arm == "T":
            groups = {i // 3 for i in eligible}
            allowed = len(eligible) >= 27 and len(groups) >= 10
            require(
                allowed == result["latent_run"] == sealed["gate"]["qualified"]
                and [i in eligible for i in range(36)] == sealed["gate"]["eligible"],
                "text gate mismatch",
            )
            if not allowed:
                require(not (store.out / "donors.npz").exists(), "donors before qualification")
                break
        if arm == "direct":
            rate = Fraction(len(eligible & successes), len(eligible))
            reverse = Fraction(len(eligible & reversals), len(eligible))
            verdict = (
                "PASS" if rate >= Fraction(7, 10) and rate - reverse >= Fraction(1, 2) else "MISS"
            )
    require(result["interpretation"] == verdict, "independent verdict mismatch")
