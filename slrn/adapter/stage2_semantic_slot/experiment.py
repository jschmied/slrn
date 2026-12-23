"""Seal the complete text phase, then independently recount saved evidence."""

import json
from time import monotonic

import numpy as np

from ..bench import require
from ..stage0 import sha
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_slot_patch.experiment import checksum, read
from ..stage2_task_search.experiment import combine
from . import inference as inf
from .metrics import decision, draws, recount


def check_inputs(panel, start, traces):
    for arm, m in traces.items():
        ids, pos = inf.inputs(panel, start, arm)
        require(
            m["ids"] == checksum(ids) and m["positions"] == checksum(pos), "input replay " + arm
        )


def check_patch(panel, start, text, t, a, trace):
    ix, opp = inf.indices(start)
    require(np.array_equal(a["donors"], ix) and np.array_equal(a["opposing"], opp), "mapping")
    require(set(trace["inputs"]) == {"C", "D", "G", "blank"}, "donor set")
    check_inputs(panel, start, trace["inputs"])
    cells = trace["cells"]
    expected = {"M0", "U0"} | {k + str(d) for d in inf.DEPTHS for k in "TNZ" + inf.KINDS}
    require(set(cells) == expected, "continuation coverage")
    for d in (0, *inf.DEPTHS):
        for k in ("C", "D", "G", "blank"):
            x = a[k + str(d)]
            require(
                x.dtype == np.int16
                and x.shape == text["T0"].shape
                and np.array_equal(x, x[ix - start]),
                "donor shape or reuse",
            )
            if d == 0:
                require(np.array_equal(x, text["T0"]), "embedding drift")
        require(np.array_equal(a[f"C{d}"], a[f"blank{d}"]), "suffix control")
        for k in "MU" if not d else "TNZ" + inf.KINDS:
            m = cells[k + str(d)]
            x = (
                a[k + str(d)]
                if k in "CDG"
                else text[f"N{d}"]
                if k == "N"
                else text[f"T{d}"][opp - start if k == "Z" else ix - start]
            )
            require(m["slot"] == checksum(x) and m["off_before"] == m["off_after"], "slot receipt")
            if not d or k in "TNZ":
                logit = (
                    t["T"]["opposing_logits"] if k == "Z" else t["N" if k == "N" else "T"]["logits"]
                )
                require(m["logits"] == logit, "control replay")
                if d:
                    require(m["before"] == m["after"], "identity receipt")
            else:
                ctrl = cells[("N" if k == "U" else "Z") + str(d)]
                require(all(m[f] == ctrl[f] for f in ("before", "off_before")), "receiver drift")
        if not d:
            require(cells["M0"]["after"] == cells["U0"]["after"], "embedding receiver")


def collect(out, panel, patched):
    arms = ("T", "N", *inf.CELLS) if patched else ("T", "N")
    parts = {a: [] for a in arms}
    for start in panel["batch_starts"]:
        text, t = read(out, f"text-{start}")
        require(set(t) == {"T", "N"}, "text coverage")
        check_inputs(panel, start, t)
        ix, _ = inf.indices(start)
        for d in (0, *inf.DEPTHS):
            require(t["T"][str(d)] == t["N"][str(d)], "earlier prefix")
            for arm, source in (("T", ix - start), ("N", np.arange(64) // 16 * 16)):
                a = text[arm + str(d)]
                require(
                    a.dtype == np.int16
                    and a.ndim == 2
                    and len(a) == 64
                    and np.array_equal(a, a[source]),
                    "prefix replay",
                )
        if patched:
            patch, trace = read(out, f"patch-{start}")
            check_patch(panel, start, text, t, patch, trace)
            text.update(patch)
        require({k.split("/")[0] for k in text if "/" in k} == set(arms), "score coverage")
        for arm in arms:
            parts[arm].append(
                {k.split("/")[1]: v for k, v in text.items() if k.startswith(arm + "/")}
            )
    return {arm: combine(seq) for arm, seq in parts.items()}


def run(model, panel, out, log, deadline, files):
    index = draws()
    screen = None
    for phase in ("text", "patch"):
        patched = phase == "patch"
        for start in panel["batch_starts"]:
            require(monotonic() < deadline, "batch deadline")
            (data, trace, cache), elapsed = log.measure(
                "replay" if patched else "text", inf.text_batch, model, panel, start, start=start
            )
            if patched:
                prior, meta = read(out, f"text-{start}")
                require(
                    meta == trace
                    and prior.keys() == data.keys()
                    and all(np.array_equal(prior[k], v) for k, v in data.items()),
                    "text replay drift",
                )
                (data, trace), elapsed = log.measure(
                    "patch", inf.patch_batch, model, panel, start, cache, start=start
                )
            del cache
            stem = f"{phase}-{start}"
            key = stem + ".npz"
            store(out, key, data)
            files[key] = sha(out / key)
            files[stem + ".json"] = atomic(out / (stem + ".json"), trace)
            log.event(phase, "saved", start=start, seconds=elapsed, sha256=files[key])
        verify(out, files)
        result = recount(panel, collect(out, panel, patched), index)
        if not patched:
            screen = result
            files["screen.json"] = atomic(
                out / "screen.json", {"files": files.copy(), "result": result}
            )
            passed = result["gates"]["T"]["passed"]
            log.event("text", "sealed", sha256=files["screen.json"], passed=passed)
            if not passed:
                break
    verify(out, files)
    saved = json.loads((out / "screen.json").read_text())
    verify(out, saved["files"])
    require(
        screen == saved["result"]
        and result["gates"]["T"] == screen["gates"]["T"]
        and all(screen["outcomes"][k] == result["outcomes"][k] for k in ("T", "N"))
        and result == recount(panel, collect(out, panel, patched), index),
        "recount drift",
    )
    return decision(result)
