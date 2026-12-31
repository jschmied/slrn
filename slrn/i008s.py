"""Semantic reselection of the unchanged tfb2f training trajectory."""

import argparse
import json
import math
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i008s_inputs as inputs
from slrn.adapter.stage2_trained_foldback_v2 import experiment as e
from slrn.adapter.stage2_trained_foldback_v2 import metrics as m
from slrn.adapter.stage2_trained_foldback_v2 import protocol as p
from slrn.adapter.stage2_trained_foldback_v2 import runner as r
from slrn.frozen_study import check

FORMAL_SEED = 891831
SMOKE_SEED = 891823


def choose(rows):
    check([x["epoch"] for x in rows] == list(range(1, 13)), "epoch inventory")
    check(
        all(math.isfinite(x["val_sem_kl"]) and x["guard"]["integrity_passed"] for x in rows),
        "invalid candidate",
    )
    eligible = [x for x in rows if x["guard"]["gate_passed"]]
    check(rows[0] in eligible, "epoch-one guard failed")
    return min(eligible, key=lambda x: (x["val_sem_kl"], x["epoch"]))["epoch"]


class Reselection:
    def __init__(self, out, files):
        self.out = out
        self.files = files

    def save(self, epoch, bridge):
        name = f"epoch-{epoch:02d}.safetensors"
        check(name not in self.files, "duplicate checkpoint")
        self.files[name] = e.save_bridge_atomic(
            self.out / name,
            {k: v.detach().float().cpu().clone() for k, v in bridge.state_dict().items()},
        )

    def reload(self, epoch, model):
        name = f"epoch-{epoch:02d}.safetensors"
        return e.load_bridge_verified(
            self.out / name,
            model.config.hidden_size,
            e.BRIDGE_RANK,
            model.device,
            expected_sha=self.files[name],
        )[0]

    @torch.no_grad()
    def select(self, model, recon, split, donors, sp, copy_winner):
        ctx = split["val_contexts"]
        keys = sorted({k for row in ctx for k in row["donor_keys"]})
        h = e.inf.extract_short_donors(
            model, [donors[k]["ids"] for k in keys], depth=e.IN_DEPTH, slot=sp["short_slot"]
        )
        slots = e._assemble_slots(
            ctx, dict(zip(keys, recon(h).bfloat16().contiguous(), strict=True)), "donor_keys"
        )
        taps = e.inf.extract_hop1_taps(
            model,
            [x["neutral_h1"] for x in ctx],
            taps=(e.TAP_EARLY, e.TAP_LATE),
            in_depth=e.IN_DEPTH,
            donor_slots=slots,
            slot_positions=sp["h1_slots"],
            return_logits=False,
        )["taps"]
        kwargs = {"slot": sp["h2_slot"], "depth": e.IN_DEPTH}
        maps = []
        for key in ("val_h2_neutral", "val_sem_neutral"):
            states, patch = e._encode_neutral_map(model, split[key], source_name=key, **kwargs)
            check(patch["passed"], "semantic split self patch")
            maps.append(states)
        prompts = split["val_sem_prompts"]
        keys = sorted(prompts)
        teacher = dict(
            zip(
                keys,
                e.inf.extract_sem_teacher_states(model, [prompts[k] for k in keys]),
                strict=True,
            )
        )
        targets = torch.stack([teacher[x["sem_key"]] for x in ctx]).contiguous()
        rows = []
        for epoch in range(1, 13):
            bridge = self.reload(epoch, model)
            args = (model, bridge, ctx, taps[e.TAP_EARLY], taps[e.TAP_LATE], maps[0])
            cands = split["candidates"]["val_copy"]
            data, meta, logits, preds = e._eval_val_contexts(*args, cands=cands, **kwargs)
            wrong, wm, _, _ = e._eval_val_contexts(
                *args, cands=cands, derange=True, orig_logits=logits, **kwargs
            )
            receipts = []
            for arm, x, info in (("copy", data, meta), ("wrong", wrong, wm)):
                name = f"select-{epoch:02d}-{arm}"
                e._save_arm(self.out, self.files, name, x, info)
                receipts.extend(e.read(self.out, name))
            guard = m.check_val_recount(split, *receipts)
            rows.append(
                {
                    "epoch": epoch,
                    "guard": guard,
                    **e._eval_val_sem_kl(model, preds, ctx, maps[1], targets, **kwargs),
                }
            )
        selected = choose(rows)
        receipt = {
            "semantic_selection": rows,
            "selected_epoch": selected,
            "legacy_copy_winner": copy_winner,
            "selected_sha256": self.files[f"epoch-{selected:02d}.safetensors"],
        }
        self.files["selection.json"] = r.atomic(self.out / "selection.json", receipt)
        r.verify(self.out, self.files)
        return selected, self.reload(selected, model).state_dict()

    @torch.no_grad()
    def controls(self, model, panel, taps, fold, deadline):
        bridge = self.reload(1, model)
        vectors = bridge(taps[e.TAP_EARLY], taps[e.TAP_LATE]).bfloat16().contiguous()
        rows, candidates = panel["h2_rows"], panel["candidates"]
        data, meta, _ = e._eval_h2_folded_arm(
            model,
            rows,
            candidates,
            vectors,
            e.inf.hash_vectors(vectors)["per_vector_sha256"],
            name="EPOCH-1",
            idx_key="h1_id",
            slot=panel["spans"]["h2_slot"],
            depth=e.IN_DEPTH,
            deadline=deadline,
        )
        e._save_arm(self.out, self.files, "arm-EPOCH-1", data, meta)
        parts = []
        for start in range(0, len(rows), e.BATCH_SIZE):
            chunk = rows[start : start + e.BATCH_SIZE]
            h = fold[[z["h1_id"] for z in chunk]].to(model.device)
            logits = model.lm_head(model.model.norm(h)).float()
            parts.append(e.inf.score_h2_rows(chunk, logits, candidates))
        e._save_arm(
            self.out,
            self.files,
            "arm-HEAD",
            e._combine(parts),
            {"input": "selected folded carrier", "receiver": False},
        )


def contrast(current, baseline, interval, legacy):
    delta = np.asarray(current) - np.asarray(baseline)
    ci = interval(delta, contrast=True)
    return {"gain": float(delta.mean()), "ci95": ci, "passed": bool(legacy == "PASS" and ci[0] > 0)}


def recount(folder, panel, result):
    interval = m.intervals(m.draws())
    summaries = {}
    for arm in ("TRAINED-FOLD-26-28", "EPOCH-1", "HEAD"):
        data, _ = e.read(folder, "arm-" + arm)
        summaries[arm] = m.summarize_h2_arm(panel, data, interval)[0]
    a, b = [summaries[x]["per_bank"]["all_four"] for x in ("TRAINED-FOLD-26-28", "EPOCH-1")]
    return {"arms": summaries, **contrast(a, b, interval, result["interpretation"])}


HISTORICAL = "6438cd1996fbaef48a86f7ecce53a925f31f141bfb430e5f23904b80cf72130c"


def replay_audit(historical, rerun, rerun_sha, dim=1536, rank=e.BRIDGE_RANK):
    with torch.random.fork_rng(devices=[]):
        a, b = [
            e.load_bridge_verified(path, dim, rank, torch.device("cpu"), expected_sha=pin)[
                0
            ].state_dict()
            for path, pin in ((historical, HISTORICAL), (rerun, rerun_sha))
        ]
    return {
        "historical_sha256": HISTORICAL,
        "rerun_sha256": rerun_sha,
        "bitwise_equal": all(e.same(a[k], b[k]) for k in a),
        "max_abs": max(float((a[k].double() - b[k].double()).abs().max()) for k in a),
    }


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "out",
        "snapshot",
        "recon-weights",
        "diag-report",
        "historical-adapter",
        "exposure-log",
    ):
        parser.add_argument("--" + name, type=Path, required=name in ("out", "snapshot"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    out = args.out
    folder = out.with_name(out.name + ".evidence")
    check(
        not folder.exists() and not folder.is_symlink() and not out.is_symlink(), "existing output"
    )
    source = p.sources()
    pin = r.digest(source)
    p.admit(pin)
    if not args.smoke:
        check(
            args.historical_adapter
            and args.recon_weights
            and args.diag_report
            and args.exposure_log,
            "formal inputs missing",
        )
        check(
            platform.python_version_tuple()[:2] == ("3", "12")
            and r.libraries()["torch"] == "2.15.0+cu132"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_name() == "NVIDIA GB10",
            "offline GB10 required",
        )
        check(r.sha(args.recon_weights) == p.STEP2_RES_RECON_SHA, "recon pin")
        check(r.sha(args.historical_adapter) == HISTORICAL, "historical adapter pin")
        diag = r.load_diag_decision(args.diag_report, p.DIAG_REPORT_SHA)
        check(diag["p_branch"] == "P1", "branch drift")
    check(args.snapshot.is_dir(), "snapshot directory")
    tok = r.Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    if not args.smoke:
        with r.small_snapshot(args.snapshot) as pinned:
            r.Qwen2TokenizerFast.from_pretrained(pinned, local_files_only=True)
    info = fs.start(
        out,
        args.smoke,
        args.exposure_log,
        study="I-008s",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    info.update(
        adapter_sha256=pin,
        inputs_sha256=fs.sha(inputs.__file__),
        historical_allocated_gb=16.50,
        estimated_peak_gb=24,
    )
    panel = inputs.build(tok, info["seed"])
    info.update(audit=panel["audit"], manifest_sha256=r.digest(panel))
    print("estimated peak 24 GB (GB10 budget, historical allocated peak 16.50 GB)", flush=True)
    if args.smoke:
        fs.save(out, {**info, "complete": True, "scope": "CPU tokenizer and panel only"})
        return
    folder.mkdir()
    log = r.Progress(folder)
    files = {
        "manifest.json": r.atomic(folder / "manifest.json", panel),
        "plan.json": r.atomic(
            folder / "plan.json",
            {
                **info,
                "source": source,
                "diag": diag,
                "libraries": r.libraries(),
                "train_seed": p.TRAIN_OPT_SEED,
                "bootstrap_seed": p.BOOTSTRAP_SEED,
            },
        ),
    }
    check(panel == json.loads((folder / "manifest.json").read_text()), "manifest replay")
    torch.manual_seed(p.TRAIN_OPT_SEED)
    torch.cuda.manual_seed_all(p.TRAIN_OPT_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    with r.small_snapshot(args.snapshot) as snapshot:
        pinned = r.Qwen2TokenizerFast.from_pretrained(snapshot, local_files_only=True)
        check(panel == inputs.build(pinned, info["seed"]), "pinned replay")
        model, staging = r.stage(snapshot, "1.5", log)
        fp = r.fingerprint(model, {}, {})
        check(fp[1] == r.STATES["1.5"], "state drift")
        recon, meta = r.load_pinned_recon(args.recon_weights, model, strict_pin=True)
        files["initial.json"] = r.atomic(
            folder / "initial.json", {"staging": staging, "state_sha256": fp[1], "recon": meta}
        )
        r.verify(folder, files)
        result = e.run(
            model,
            pinned,
            panel,
            recon,
            folder,
            log,
            start + p.LIMIT,
            files,
            diag_decision=diag,
            initial_fp=fp,
            recon_path=args.recon_weights,
            expected_recon_sha=p.STEP2_RES_RECON_SHA,
            reselection=Reselection(folder, files),
        )
        if "epoch-01.safetensors" in files:
            info["epoch_one_replay"] = replay_audit(
                args.historical_adapter,
                folder / "epoch-01.safetensors",
                files["epoch-01.safetensors"],
            )
        gate = recount(folder, panel, result) if result.get("eval_executed") else {"passed": False}
        check(
            fp == r.fingerprint(model, {}, {})
            and r.sha(args.recon_weights) == p.STEP2_RES_RECON_SHA
            and r.sha(args.diag_report) == p.DIAG_REPORT_SHA,
            "frozen inputs drift",
        )
        check(
            r.digest(panel) == info["manifest_sha256"]
            and source == p.admit(pin)
            and fs.sha(inputs.__file__) == info["inputs_sha256"]
            and fs.sha(__file__) == info["source_sha256"],
            "source or panel drift",
        )
        torch.cuda.synchronize()
        r.verify(folder, files)
        check(monotonic() - start < p.LIMIT, "deadline")
        fs.save(
            out,
            {
                **info,
                "complete": True,
                "files": files,
                "peak": r.peaks(model.device),
                "legacy": result,
                "gate": gate,
                "elapsed": monotonic() - start,
            },
        )
        print("report sha256", fs.sha(out), "peak bytes", r.peaks(model.device))
        if not gate["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
