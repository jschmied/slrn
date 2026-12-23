"""Recheck both raw inputs, bindings and optimizer evidence."""

import json
import math

import numpy as np

from ..bench import require
from ..stage2_readout_fit.audit import validate
from ..stage2_value_position.inference import digest_arrays


def verify_steps(out, name, train):
    """Independently derive the required proportions and bind every update to the cache."""
    source = name.split("-")[1]
    units = {"A": {"A": 1}, "I": {"I": 1}, "P": {"A": 1, "I": 1}, "W": {"A": 2, "I": 1}}[source]
    entries = list(map(json.loads, (out / (name + ".jsonl")).read_text().splitlines()))
    require(len(entries) == 64, "step count")
    bindings = []
    last = 0.0
    for i, t in enumerate(entries):
        j = i % 16
        rows = slice(j * 16, (j + 1) * 16)
        y = train["y"][rows]
        components = t["components"]
        require(
            t["step"] == i + 1
            and t["batch"] == j
            and t["pass_index"] == i // 16
            and t["lr"] == 0.0005 * (1 + math.cos(math.pi * i / 64))
            and 0 < t["gradient"] < math.inf
            and last < t["elapsed_s"] <= 15
            and list(components) == list(units),
            "update drift",
        )
        last = t["elapsed_s"]
        for v, c in components.items():
            require(
                c["coefficient"] == units[v] / sum(units.values())
                and 0 <= c["loss"] < math.inf
                and c["labels"] == y.size == 128
                and c["signal_sha256"] == digest_arrays(train[v + "/signal"][rows]).tobytes().hex()
                and c["labels_sha256"] == digest_arrays(y).tobytes().hex(),
                "step binding drift",
            )
            bindings.append((i, v, c["signal_sha256"], c["labels_sha256"]))
        expected = math.fsum(units[v] * c["loss"] for v, c in components.items()) / sum(
            units.values()
        )
        require(math.isclose(t["loss"], expected, rel_tol=1e-14), "weighted loss drift")
    return bindings


def check_scores(row, meta, pins):
    validate(row, meta)
    n = len(meta)
    same = (row["A/signal"] == row["I/signal"]).all(-1)
    require(set(pins) == {f"L/{fit}" for fit in "AIPW"}, "reader set")
    for name, pin in pins.items():
        site = "L"
        for v in "AI":
            k = f"{name}/{v}/"
            require(
                np.array_equal(row[k + "input"], digest_arrays(row[v + "/signal"]))
                and np.array_equal(row[k + "prefix"], row[site + "/clean"])
                and row[k + "weight"].tobytes().hex() == pin,
                "reader drift",
            )
            for h in ("input", "prefix", "logits", "weight"):
                require(row[k + h].shape == (1, 32) and row[k + h].dtype == np.uint8, "hash layout")
            score = {
                key[len(k) :]: val
                for key, val in row.items()
                if key.startswith(k)
                and key[len(k) :] not in ("input", "prefix", "logits", "weight")
            }
            require(all(val.shape == (n, 8) for val in score.values()), "score layout")
            y = row["y"]
            rival = score["other_id"]
            margin = score["gold"] - score["other"]
            expected = np.where(margin > 0, y, np.where(margin < 0, rival, np.minimum(y, rival)))
            require(
                (score["relative"] > 0).all()
                and (score["ce"] >= 0).all()
                and (rival != y).all()
                and (score["ties"] >= 1).all()
                and np.array_equal(score["top"], expected)
                and np.array_equal(score["top_logit"], np.maximum(score["gold"], score["other"]))
                and np.array_equal(score["margin"], margin)
                and (score["rival_id"] != y).all()
                and np.array_equal(score["gold"] - score["rival"], score["vs_rival"])
                and np.array_equal(score["gold"] - score["space"], score["vs_space"]),
                "score drift",
            )

            if v == "I":
                for field in score:
                    require(
                        np.array_equal(score[field][same], row[name + "/A/" + field][same]),
                        "identical signal score drift",
                    )
