"""Run one sequential panel with a mandatory all-head baseline replay."""

import math

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.capture import collect, encode, metadata
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import PanelBridge, diagnostics
from ..lm_ranks.capture import store
from ..lm_read.experiment import frozen, load_projection
from ..stage0 import sha
from . import protocol as plan
from .capture import at_head, read, replay, training
from .fit import fit
from .metrics import recount


def generate(model, heads, probes, sets, values, out, log, direct, panel, root):
    start = frozen(model, heads, probes)
    files = []
    passes = {"dev": 0, "train": 0}
    banks = {}
    for split in ("calibration", "train", "dev"):
        banks[split], _ = log.measure(
            "cache", encode, model, sets[split], split == "dev", log, split=split
        )
    cal, train, dev = (banks[k] for k in ("calibration", "train", "dev"))

    def archive(name, arrays):
        files.append(name + ".npz")
        return store(out / files[-1], arrays)

    def score(name, key, questions, site="M", bridge=None, signal=None):
        data, _ = log.measure(
            "score",
            collect,
            model,
            questions,
            site,
            bridge,
            signal,
            values,
            sets["dev"],
            key,
            fit=name,
            condition=key,
        )
        passes["dev"] += 1
        return data

    shared = read(root / "dev.npz")
    actual = metadata(sets["dev"], values) | score("shared", "off", dev.questions)
    require(actual.keys() == shared.keys(), "baseline metadata drift")
    hashes = {"shared": replay(actual, shared)}
    end = str(plan.STEPS[-1])
    original, reads, cal_v = {}, {}, {}
    for arm in ARMS:
        head, mean = heads[arm], probes[arm]["v_mean"]
        cal_v[arm] = cal.signals(head, mean)["original"]
        reads[arm] = dev.signals(head, mean)
        b = load_projection(root, arm, PanelBridge(model, "linear"))
        ref = panel["fits"][arm]
        b.scale = ref["scale"]
        h = torch.cat([q.delimiters() for q in cal.questions])
        final = diagnostics(b, h, cal_v[arm])
        require(
            b.scale == direct["arms"][arm]["calibration"]["scale"]
            and math.isclose(final["ratio"], ref["final_calibration"]["ratio"], rel_tol=1e-5),
            "baseline calibration drift",
        )
        prior = read(root / (arm + ".npz"))
        hashes[arm] = replay({"index": shared["index"]}, prior)
        for key in (end, *plan.CONTROLS):
            signal = reads[arm]["original" if key == end else key]
            data = score(arm + "-M1", key, dev.questions, "M", b, signal)
            hashes[arm].update(replay(data, prior))
        original[arm] = b, prior
    log.event("baseline", "verified", dev=sha(root / "dev.npz"), passes=passes["dev"])
    train_meta = archive("train", metadata(sets["train"], values))
    qs = {}
    for split, bank in banks.items():
        high, _ = log.measure("prefix", at_head, model, bank.questions, split=split)
        qs[split] = {"M": bank.questions, "H": high}
    cal_h = {s: torch.cat([q.delimiters() for q in rows]) for s, rows in qs["calibration"].items()}

    def new_fit(arm, cell, name, site, signal):
        data = {"index": shared["index"]}

        def evaluate(key, bridge):
            x = reads[arm][key if key in plan.CONTROLS else "original"]
            data.update(score(name, key, qs["dev"][site], site, bridge, x))

        (b, info), elapsed = log.measure(
            "fit",
            fit,
            model,
            values,
            cell,
            direct["arms"][arm],
            cal_h[site],
            cal_v[arm],
            qs["train"][site],
            signal,
            sets["train"],
            out,
            log,
            name,
            evaluate,
            cell=name,
        )
        info["fit_s"] = elapsed
        files.extend([name + ".jsonl", name + ".safetensors"])
        for key in (end, *plan.CONTROLS):
            evaluate(key, b)
        return b, info, archive(name, data)

    setup_peak = peaks(model.device)
    fits, summary = {}, {}
    for arm in ARMS:
        signal = train.signals(heads[arm], probes[arm]["v_mean"])["original"]
        baseline, recorded = original.pop(arm)
        dev_data = {"M1": recorded}
        train_data = {}
        for cell in plan.CELLS:
            site = cell[0]
            name = arm + "-" + cell
            if model.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(model.device)
            if cell == "M1":
                b = baseline
                ref = panel["fits"][arm]
                info = {
                    k: ref[k]
                    for k in ("scale", "parameters", "initial_calibration", "final_calibration")
                }
                info.update(
                    steps=0,
                    source_steps=ref["steps"],
                    weight_sha256=panel["files"][arm + ".safetensors"],
                )
            else:
                b, info, dev_data[cell] = new_fit(arm, cell, name, site, signal)
            compact, elapsed = log.measure(
                "train_score",
                training,
                model,
                qs["train"][site],
                site,
                b,
                signal,
                values,
                train_meta,
                cell=name,
            )
            passes["train"] += 1
            train_data[cell] = archive(name + "-train", compact)
            info.update(
                site=site, arm=arm, cell=cell, train_score_s=elapsed, peak_bytes=peaks(model.device)
            )
            fits[name] = info
            require(frozen(model, heads, probes) == start, "frozen tensor drift")
        summary[arm], _ = log.measure(
            "recount", recount, shared, train_meta, dev_data, train_data, arm=arm
        )
    size = sum((out / k).stat().st_size for k in files)
    require(len(set(files)) == 40 and size < plan.MAX_BYTES, "artifact count or size")
    all_peaks = [setup_peak, *(t["peak_bytes"] for t in fits.values())]
    return {
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "baseline_verified": True,
        "frozen": True,
        "replay_sha256": hashes,
        "fits": fits,
        "results": summary,
        "files": {k: sha(out / k) for k in files},
        "artifact_bytes": size,
        "updates": sum(t["steps"] for t in fits.values()),
        "dev_passes": passes["dev"],
        "train_passes": passes["train"],
        "train_questions": int(train_meta["y"].size),
        "questions": int(shared["y"].size),
        "changed": int((shared["y"] != shared["z"]).sum()),
        "calibration_questions": len(sets["calibration"]) * 8,
        "cache_bytes": {k: b.nbytes() for k, b in banks.items()},
        "head_hidden_bytes": {k: sum(q.hidden.nbytes for q in v["H"]) for k, v in qs.items()},
        "peak_allocated": max(x["allocated"] for x in all_peaks),
        "peak_reserved": max(x["reserved"] for x in all_peaks),
    }
