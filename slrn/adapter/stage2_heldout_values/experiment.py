"""End-to-end Stage 2 V1 orchestration, sealing and saved-array recount."""

from functools import partial
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import BATCH, batches
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_readout_fit.fit import weight_pin
from ..stage2_single_fact.inference import fence
from .fit import STEPS, optimize
from .inference import cache_train_batch, center_stock_train, evaluate_dev_batch
from .inputs import COUNTS
from .metrics import DRAWS, recount
from .protocol import ARMS


def run(
    model, head, probes, panels, manifest, out, log, deadline, staging, *, steps=STEPS, draws=DRAWS
):
    modules = {"head": head}
    initial = fingerprint(model, modules, probes)
    save(out / "initial.json", {"state_sha256": initial[1], "staging": staging})
    files = {k: sha(out / k) for k in ("manifest.json", "plan.json", "initial.json")}

    open_groups = list(batches(panels["train_open"]))
    closed_groups = list(batches(panels["train_closed"]))
    open_metas = list(batches(manifest["train_open"]))
    closed_metas = list(batches(manifest["train_closed"]))
    require(
        len(open_groups) == len(closed_groups) == len(open_metas) == len(closed_metas) > 0,
        "train batch layout drift",
    )

    train_batches = []
    train_hits = train_total = train_ties = 0
    times = {"train_cache": [], "fit": {}, "dev": []}

    for j, (go, gc, mo, mc) in enumerate(
        zip(open_groups, closed_groups, open_metas, closed_metas, strict=True)
    ):
        require(deadline - time.monotonic() > 120, "train cache budget")
        (tb, stats), elapsed = log.measure(
            "train_cache", cache_train_batch, model, head, probes, go, gc, mo, mc, batch=j
        )
        train_batches.append(tb)
        train_hits += stats["hits"]
        train_total += stats["total"]
        train_ties += stats["ties"]
        times["train_cache"].append(elapsed)

    train_exact = bool(train_hits == train_total and train_ties == 0)
    train_address = {
        "hits": train_hits,
        "total": train_total,
        "ties": train_ties,
        "exact": train_exact,
    }
    mean_stock_open, mean_stock_closed, stock_open_sigs, stock_closed_sigs = center_stock_train(
        train_batches
    )
    save(
        out / "stock-means.json",
        {
            "open_norm": float(mean_stock_open.norm().item()),
            "closed_norm": float(mean_stock_closed.norm().item()),
            "open_mean": mean_stock_open.cpu().tolist(),
            "closed_mean": mean_stock_closed.cpu().tolist(),
        },
    )
    files["stock-means.json"] = sha(out / "stock-means.json")

    train_seal = {
        "train_address": train_address,
        "files": dict(files),
        "monotonic_s": time.monotonic(),
    }
    files["train-seal.json"] = atomic(out / "train-seal.json", train_seal)
    log.event("train-seal", "sealed", sha256=files["train-seal.json"], train_exact=train_exact)

    paths_l = [b.path_l for b in train_batches]
    arm_inputs = {
        "COMMON-OPEN": ([b.common_open for b in train_batches], [b.gold_open for b in train_batches]),
        "COMMON-CLOSED": (
            [b.common_closed for b in train_batches],
            [b.gold_closed for b in train_batches],
        ),
        "STOCK-OPEN": (stock_open_sigs, [b.gold_open for b in train_batches]),
        "STOCK-CLOSED": (stock_closed_sigs, [b.gold_closed for b in train_batches]),
    }

    bridges = {}
    fits = {}
    for arm in ARMS:
        require(deadline - time.monotonic() > 60, f"fit budget {arm}")
        sigs, golds = arm_inputs[arm]
        (bridge, rec), elapsed = log.measure(
            "optimize",
            partial(optimize, steps=steps),
            model,
            arm,
            paths_l,
            sigs,
            golds,
            out,
            deadline,
            arm=arm,
        )
        bridges[arm] = bridge
        fits[arm] = {**rec, "phase_s": elapsed}
        times["fit"][arm] = rec["seconds"]
        for ext in (".jsonl", ".safetensors"):
            fname = arm + ext
            files[fname] = sha(out / fname)

    require(
        fingerprint(model, modules, probes) == initial
        and len({b.weight.data_ptr() for b in bridges.values()}) == len(ARMS),
        "fit isolation drift",
    )
    weights = {arm: weight_pin(b) for arm, b in bridges.items()}
    fit_seal = {"fits": fits, "weights": weights, "files": dict(files), "monotonic_s": time.monotonic()}
    files["fit-seal.json"] = atomic(out / "fit-seal.json", fit_seal)
    log.event("fit-seal", "sealed", sha256=files["fit-seal.json"])

    # Free training caches before dev pass.
    train_batches.clear()
    arm_inputs.clear()
    paths_l.clear()

    dev_groups = list(batches(panels["dev"]))
    dev_metas = list(batches(manifest["dev"]))
    require(len(dev_groups) == len(dev_metas) > 0, "dev batch layout drift")

    parity = None
    bypass = None
    for j, (gd, md) in enumerate(zip(dev_groups, dev_metas, strict=True)):
        require(deadline - time.monotonic() > 30, "dev budget")
        fence(model.device)
        t0 = time.monotonic()
        row, p_chk, b_chk = evaluate_dev_batch(
            model,
            head,
            probes,
            bridges,
            mean_stock_open,
            mean_stock_closed,
            gd,
            md,
            check_parity=(j == 0),
        )
        fence(model.device)
        elapsed = time.monotonic() - t0
        times["dev"].append(elapsed)
        log.event("dev", "done", batch=j, seconds=elapsed)
        name = f"dev-{j}.npz"
        store(out, name, row)
        files[name] = sha(out / name)
        if j == 0:
            parity = p_chk
            bypass = b_chk
            save(out / "dev-controls.json", {"bulk_parity": parity, "zero_bypass": bypass})
            files["dev-controls.json"] = sha(out / "dev-controls.json")

    require(
        fingerprint(model, modules, probes) == initial
        and {arm: weight_pin(b) for arm, b in bridges.items()} == weights,
        "post-dev state drift",
    )
    verify(out, files)

    # Recount strictly from reloaded NPZ arrays on disk.
    loaded = []
    for j in range(len(dev_groups)):
        with np.load(out / f"dev-{j}.npz", allow_pickle=False) as arc:
            loaded.append(dict(arc))
    combined = {k: np.concatenate([r[k] for r in loaded], axis=0) for k in loaded[0]}
    require(len(combined["y"]) == len(manifest["dev"]), "recount row drift")

    bypass_exact = bool(bypass is not None and all(bypass.values()))
    bulk_parity_exact = bool(parity is not None and (parity["bitwise"] or parity["max_rel_l2"] <= 1e-4))
    recounted, _ = log.measure(
        "recount",
        partial(
            recount,
            train_exact=train_exact,
            bypass_exact=bypass_exact,
            bulk_parity_exact=bulk_parity_exact,
            draws=draws,
        ),
        combined,
        manifest["v_seen_tokens"],
        manifest["v_unseen_tokens"],
    )

    return {
        **recounted,
        "status": "stop_for_review",
        "train_address": train_address,
        "controls": {"bulk_parity": parity, "zero_bypass": bypass},
        "fits": fits,
        "weights": weights,
        "state_sha256": initial[1],
        "split_audit": manifest["split_audit"],
        "word_lengths": manifest["word_lengths"],
        "open_train_unique_labels": manifest["open_train_unique_labels"],
        "times": times,
        "updates": len(ARMS) * steps,
        "labels": sum(f["labels"] for f in fits.values()),
        "teacher_calls": 0,
        "peak": peaks(model.device),
        "files": files,
    }
