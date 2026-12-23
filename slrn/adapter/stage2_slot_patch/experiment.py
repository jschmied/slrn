"""Seal the text result before any intervention. Recount from linked files at exit."""

import hashlib
import json
from time import monotonic

import numpy as np

from ..bench import require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_task_search.experiment import combine
from . import inference as inf
from .metrics import draws, recount, verify_decision


def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(out, stem):
    with np.load(out / (stem + ".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    return data, json.loads((out / (stem + ".json")).read_text())


def collect(out, panel, patched):
    arms = ("T", "N", "P14", "P26") if patched else ("T", "N")
    parts = {a: [] for a in arms}
    for start in panel["batch_starts"]:
        text, t = read(out, f"text-{start}")
        rows = inf.select(panel, start)
        require(
            t["positions"] == checksum(np.tile(panel["positions"], (64, 1)).astype(np.int64)),
            "position drift",
        )
        for arm, group in rows.items():
            require(
                t[arm]["input"] == checksum(np.asarray([r["ids"] for r in group], dtype=np.int64)),
                "prompt drift",
            )
            for depth in inf.DEPTHS:
                vectors = text[arm + str(depth)]
                checks = t["prefix"][str(depth)]
                require(
                    vectors.dtype == np.int16
                    and vectors.ndim == 2
                    and len(vectors) == 64
                    and np.array_equal(vectors[::2], vectors[1::2])
                    and all(
                        checks[k]
                        for k in ("instruction_equal", "before_slot_equal", "neutral_equal")
                    ),
                    "prefix replay",
                )
                if arm == "N":
                    require(
                        np.array_equal(
                            vectors.reshape(16, 4, -1)[:, 0:1].repeat(4, 1),
                            vectors.reshape(16, 4, -1),
                        ),
                        "neutral slots",
                    )
        if patched:
            patch, trace = read(out, f"patch-{start}")
            donors = patch["donors"]
            require(np.array_equal(donors, [r["donor"] for r in rows["T"]]), "donor order")
            require(
                set(trace) == {"P0", "P14", "P26", "T14", "T26", "N14", "N26"}, "control coverage"
            )
            for name, m in trace.items():
                source = "N" if name.startswith("N") else "T"
                slot = text[source + name[1:]][donors - start]
                require(
                    m["slot"] == checksum(slot) and m["off_before"] == m["off_after"], "patch bytes"
                )
                if name in ("P14", "P26"):
                    n = trace["N" + name[1:]]
                    require(
                        m["before"] == n["before"] and m["off_after"] == n["off_before"],
                        "receiver drift",
                    )
                else:
                    require(
                        m["replay"] == source and m["logits"] == t[source]["logits"],
                        "logit control",
                    )
                    if name != "P0":
                        require(m["before"] == m["after"], "self patch drift")
            text.update(patch)
        for arm in arms:
            parts[arm].append(
                {k.split("/")[1]: v for k, v in text.items() if k.startswith(arm + "/")}
            )
    return {arm: combine(batches) for arm, batches in parts.items()}


def run(model, panel, out, log, deadline, files):
    index = draws()
    cache = {}
    screen = None
    for phase in ("text", "patch"):
        patched = phase == "patch"
        for start in panel["batch_starts"]:
            require(monotonic() < deadline, "batch deadline")
            if patched:
                (data, trace), elapsed = log.measure(
                    phase, inf.patch_batch, model, panel, start, cache.pop(start), start=start
                )
            else:
                (data, trace, cache[start]), elapsed = log.measure(
                    phase, inf.text_batch, model, panel, start, start=start
                )
            stem = f"{phase}-{start}"
            key = stem + ".npz"
            store(out, key, data)
            files[key] = sha(out / key)
            files[stem + ".json"] = atomic(out / (stem + ".json"), trace)
            log.event(phase, "saved", start=start, seconds=elapsed, sha256=files[key])
        verify(out, files)
        data = collect(out, panel, patched)
        result = recount(panel, data, index)
        verify_decision(data, index, result)
        if not patched:
            screen = result
            files["screen.json"] = atomic(
                out / "screen.json", {"files": files.copy(), "result": result}
            )
            log.event(
                "text", "sealed", sha256=files["screen.json"], passed=result["gates"]["T"]["passed"]
            )
            if not result["gates"]["T"]["passed"]:
                break
    verify(out, files)
    saved = json.loads((out / "screen.json").read_text())
    verify(out, saved["files"])
    require(
        screen == saved["result"]
        and all(result["outcomes"][k] == screen["outcomes"][k] for k in ("T", "N"))
        and result["gates"]["T"] == screen["gates"]["T"]
        and result == recount(panel, collect(out, panel, patched), index),
        "recount drift",
    )
    require(patched == screen["gates"]["T"]["passed"], "wrong stop")
    sites = {
        a: ("pass" if result["gates"][a]["passed"] else "miss") if patched else "not_run"
        for a in ("P14", "P26")
    }
    nominated = [k for k, v in sites.items() if v == "pass"]
    interpretation = (
        "text_miss" if not patched else ("spelling_route" if nominated else "patch_miss")
    )
    return dict(
        **result,
        sites=sites,
        nominated=nominated,
        interpretation=interpretation,
        missed_text_instructions=screen["gates"]["T"]["missed_instructions"],
        decision="stop_for_review",
        scope="single-slot spelling only",
    )
