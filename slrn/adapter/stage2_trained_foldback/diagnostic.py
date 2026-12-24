"""Offline GB10 tfb1 diagnostic. No optimizer, training or checkpoint selection."""

import argparse
import json
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..stage0 import Qwen2TokenizerFast, libraries, sha
from ..stage1 import Progress
from ..stage2_composition.experiment import fingerprint
from ..stage2_fresh.inputs import digest
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_slot_patch.experiment import read
from ..stage2_slot_patch.inference import sha_tensor
from ..stage2_task_search.protocol import ROOT, STATES, small_snapshot
from ..stage2_task_search.runner import stage
from . import diagnostic_panel as dp
from . import experiment as ex
from . import inference as inf
from .bridge import load_bridge_verified
from .inputs import build
from .metrics import check_single_task_scores
from .protocol import (
    BATCH_SIZE,
    BRIDGE_RANK,
    H1_SLOTS,
    H2_SLOT,
    IN_DEPTH,
    OUT_TAP,
    STEP2_RES_RECON_SHA,
    TRAIN_OPT_SEED,
    admit,
    sources,
)

LIMIT = 300
LAYOUT = "dc83bdb9abb6b4153ed4d1c2a94afcfd10e99575e0db5e5b757d07217da4f670"


def match(folder, stem, scores, meta):
    expected, info = read(folder, stem)
    require(
        meta == info
        and expected.keys() == scores.keys()
        and all(np.array_equal(scores[k], a) for k, a in expected.items()),
        f"original replay failed: {stem}",
    )
    return info["logits_sha"]


@torch.no_grad()
def replay(model, recon, bridge, panel, folder, deadline):
    """Match original batch shapes and token order, including the split's donor extraction."""
    val, ev = panel["val_contexts"], panel["h1_rows"]

    def taps(rows, bank_rows, field):
        keys = sorted({key for row in bank_rows for key in row["donor_keys"]})
        raw = inf.extract_short_donors(model, [panel["short_donors"][k]["ids"] for k in keys])
        donors = dict(zip(keys, recon(raw).bfloat16().contiguous(), strict=True))
        return inf.extract_hop1_taps(
            model,
            [row[field] for row in rows],
            taps=(OUT_TAP,),
            in_depth=IN_DEPTH,
            donor_slots=ex._assemble_slots(rows, donors, "donor_keys"),
            slot_positions=H1_SLOTS,
            return_logits=False,
        )["taps"][OUT_TAP]

    v = taps(val, panel["train_contexts"] + val, "neutral_h1")
    keys = sorted(panel["val_h2_neutral"])
    h = inf.encode_h2_batch(model, [panel["val_h2_neutral"][k] for k in keys])["h"]
    a, meta, _, vfold = ex._eval_val_contexts(
        model,
        bridge,
        val,
        v,
        dict(zip(keys, h, strict=True)),
        slot=H2_SLOT,
        depth=IN_DEPTH,
        cands=panel["candidates"]["val_copy"],
    )
    val_sha = match(folder, "val_copy", a, meta)
    efold = bridge(taps(ev, panel["banks"], "neutral")).bfloat16().contiguous()
    a, meta, _ = ex._eval_h2_folded_arm(
        model,
        panel["h2_rows"],
        panel["candidates"],
        efold,
        inf.hash_vectors(efold)["per_vector_sha256"],
        name="TRAINED-FOLD-28",
        idx_key="h1_id",
        deadline=deadline,
    )
    eval_sha = match(folder, dp.FOLD, a, meta)
    return {"V": vfold, "E": efold}, {"val_copy": val_sha, dp.FOLD: eval_sha}


@torch.no_grad()
def cross(model, panel, vectors, out, files, *, depth=IN_DEPTH):
    """Reuse the same ordered BF16 carrier batch for every prompt in its cohort."""
    for cohort, vec in vectors.items():
        name = f"vectors-{cohort}.json"
        hashes = inf.hash_vectors(vec)
        hashes["batch_sha256"] = [sha_tensor(x) for x in vec.split(BATCH_SIZE)]
        files[name] = atomic(out / name, hashes)
    prompts = list({tuple(ids) for group in dp.receivers(panel).values() for ids in group.values()})
    prompts.sort()
    prefixes = inf.encode_h2_prefix_h10(model, prompts, depth=depth)
    cache = dict(zip(prompts, prefixes, strict=True))
    for name, cohort, ids, rows, choices in dp.arms(panel):
        parts, receipts = [], []
        for start in range(0, len(rows), BATCH_SIZE):
            chunk = rows[start : start + BATCH_SIZE]
            vec = vectors[cohort][start : start + len(chunk)]
            h = cache[tuple(ids)].expand(len(chunk), -1, -1).contiguous()
            logits, info = inf.run_h2_patch(model, h, vec, slot=H2_SLOT, depth=depth)
            require(
                info["slot"] == sha_tensor(vec) and info["off_before"] == info["off_after"],
                "slot drift",
            )
            receipts.append({"start": start, **info})
            parts.append(inf.score_val_copy_rows(chunk, logits, choices))
        ex._save_arm(
            out,
            files,
            name,
            ex._combine(parts),
            {"ids": ids, "cohort": cohort, "batches": receipts},
        )


def recount(out, panel, files):
    verify(out, files)
    spec = dp.layout(panel)
    require(
        digest(spec) == LAYOUT and json.loads((out / "layout.json").read_text()) == spec,
        "layout drift",
    )
    result, slots = {}, {}
    for cohort, rows in dp.cohorts(panel).items():
        hashes = json.loads((out / f"vectors-{cohort}.json").read_text())
        require(hashes["count"] == len(hashes["per_vector_sha256"]) == len(rows), "vector count")
        for start, pin in zip(range(0, len(rows), BATCH_SIZE), hashes["batch_sha256"], strict=True):
            slots[cohort, start] = pin
    for name, cohort, ids, rows, choices in dp.arms(panel):
        data, info = read(out, name)
        require(info["ids"] == ids and info["cohort"] == cohort, "receiver drift")
        check_single_task_scores(rows, data, choices)
        for start, receipt in zip(range(0, len(rows), BATCH_SIZE), info["batches"], strict=True):
            require(
                receipt["start"] == start
                and receipt["off_before"] == receipt["off_after"]
                and slots[cohort, start] == receipt["slot"],
                "patch or carrier reuse drift",
            )
        result[name] = data
    return dp.summarize(panel, result)


def plan(panel, pin):
    require(digest(dp.layout(panel)) == LAYOUT, "unexpected layout")
    return {
        "tfb1_report": dp.REPORT,
        "bridge": dp.BRIDGE,
        "epoch": 13,
        "source": pin,
        "backbone": STATES["1.5"],
        "recon": STEP2_RES_RECON_SHA,
        "layout": LAYOUT,
        "deadline_s": LIMIT,
        "training_steps": 0,
        "rows": 3760,
    }


@torch.no_grad()
def worker(args):
    out, folder = args.out, args.tfb1
    panel = dp.sealed(folder)
    source = admit(args.source_sha256)
    original = json.loads((folder / "plan.json").read_text())
    require(all(source.get(k) == v for k, v in original["source"].items()), "tfb1 dependency drift")
    require(
        libraries() == original["libraries"]
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == "NVIDIA GB10",
        "require original GB10 environment",
    )
    require(sha(args.recon_weights) == STEP2_RES_RECON_SHA, "RES-RECON pin")
    torch.manual_seed(TRAIN_OPT_SEED)
    torch.set_float32_matmul_precision("highest")
    files = {
        "plan.json": atomic(out / "plan.json", plan(panel, args.source_sha256)),
        "layout.json": atomic(out / "layout.json", dp.layout(panel)),
    }
    log = Progress(out)
    with small_snapshot(args.snapshot) as snapshot:
        tok = Qwen2TokenizerFast.from_pretrained(snapshot, local_files_only=True)
        require(build(tok) == panel, "manifest replay")
        model, _ = stage(snapshot, "1.5", log)
        initial = fingerprint(model, {}, {})
        require(initial[1] == STATES["1.5"], "backbone pin")
        recon, _ = inf.load_pinned_recon(args.recon_weights, model, strict_pin=True)
        bridge, _ = load_bridge_verified(
            folder / "adapter.safetensors", 1536, BRIDGE_RANK, model.device, expected_sha=dp.BRIDGE
        )
        before = ex._snapshot_module_state(recon)
        frozen = ex._snapshot_module_state(bridge)
        vectors, anchors = replay(model, recon, bridge, panel, folder, monotonic() + LIMIT)
        files["anchors.json"] = atomic(out / "anchors.json", anchors)
        cross(model, panel, vectors, out, files)
        torch.cuda.synchronize()
        ex._verify_recon_unchanged(
            recon,
            before,
            recon_path=args.recon_weights,
            expected_recon_sha=STEP2_RES_RECON_SHA,
            stage="final",
        )
        require(
            all(inf.same(v.cpu(), frozen[k]) for k, v in bridge.state_dict().items()),
            "live bridge drift",
        )
        require(
            fingerprint(model, {}, {}) == initial and source == admit(args.source_sha256),
            "backbone or source drift",
        )
    files["progress.jsonl"] = sha(out / "progress.jsonl")
    atomic(out / "result.json", {"files": files, "summary": recount(out, panel, files)})


def verify_result(args):
    out = args.out
    panel = dp.sealed(args.tfb1)
    result = json.loads((out / "result.json").read_text())
    files = result["files"]
    required = {
        "plan.json",
        "layout.json",
        "anchors.json",
        "progress.jsonl",
        "vectors-V.json",
        "vectors-E.json",
    }
    required.update(f"{arm}.{ext}" for arm in dp.layout(panel) for ext in ("json", "npz"))
    require(
        files.keys() == required
        and json.loads((out / "plan.json").read_text()) == plan(panel, digest(sources())),
        "plan, source or file list drift",
    )
    anchors = {name: read(args.tfb1, name)[1]["logits_sha"] for name in ("val_copy", dp.FOLD)}
    require(json.loads((out / "anchors.json").read_text()) == anchors, "anchor drift")
    summary = recount(out, panel, files)
    require(result["summary"] == summary, "disk recount drift")
    return {
        "result_sha256": sha(out / "result.json"),
        **summary,
        "anchors": anchors,
        "plan": plan(panel, digest(sources())),
    }


def execute(args):
    out = args.out
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (args.tfb1, args.snapshot, args.recon_weights.parent, ROOT.parents[1])
        ),
        "output overlaps inputs",
    )
    start = monotonic()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        proc = multiprocessing.get_context("spawn").Process(target=worker, args=(args,))
        proc.start()
        try:
            proc.join(max(0, start + LIMIT - monotonic()))
            if proc.is_alive():
                raise TimeoutError("tfb1 diagnostic deadline")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
        require(proc.exitcode == 0, f"worker rc {proc.exitcode}")
        report = verify_result(args)
        require(monotonic() - start < LIMIT, "report deadline")
        pin = atomic(out / "report.json", report)
    except BaseException as exc:
        atomic(out / "interrupted.json", {"error": repr(exc), "elapsed_s": monotonic() - start})
        raise
    print(json.dumps(report, indent=2), pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfb1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--recon-weights", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--recount", metavar="REPORT_SHA256")
    args = parser.parse_args()
    if args.recount:
        p = args.out / "report.json"
        require(
            sha(p) == args.recount and not (args.out / "interrupted.json").exists(), "report drift"
        )
        report = verify_result(args)
        require(json.loads(p.read_text()) == report, "report recount drift")
        print(json.dumps(report, indent=2))
    elif args.snapshot and args.recon_weights and args.source_sha256:
        execute(args)
    else:
        parser.error("run needs --snapshot --recon-weights --source-sha256")


if __name__ == "__main__":
    main()
