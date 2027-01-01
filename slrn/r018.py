"""One offline R-018 smoke or guarded formal run. See docs/plan/r-018-run.md."""

import argparse
import json
import math
import os
import platform
import re
import resource
import signal
import subprocess
import time
from hashlib import sha256
from pathlib import Path


def environment():
    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )


if __name__ == "__main__":
    environment()

import numpy as np
import torch

from . import frozen_study as fs
from . import r018_data as d
from . import r018_eval as ev
from . import r018_fit as f
from . import r018_model as m
from . import r018_resume as rr
from . import r018_score as sc
from .adapter.stage2_trained_foldback_v2 import protocol as p
from .adapter.stage2_trained_foldback_v2 import runner as r
from .frozen_study import check

LIMIT = 9000
HOST = 16_000_000_000
DEVICE = 32_000_000_000
N = 200000


def folder(out):
    return out.with_name(out.name + ".evidence")


def read(path):
    return json.loads(path.read_text())


def sources():
    base = Path(__file__).parent
    return {
        **{x.name: fs.sha(x) for x in base.glob("r018*.py")},
        "guard": fs.sha(fs.__file__),
        "plan": fs.sha(d.PLAN),
        "adapter": r.digest(p.sources()),
    }


def reservations(path, seeds):
    lines = path.read_text().splitlines()
    out = {}
    for seed in seeds:
        rows = [s for s in lines if re.search(rf"\b{seed}\b", s)]
        check(
            any(re.search(r"\bRESERVED\b", s) for s in rows)
            and not any(re.search(r"\b(DRAWN|RETIRED|CANCELLED)\b", s) for s in rows),
            "reservation " + str(seed),
        )
        out[str(seed)] = sha256("\n".join(rows).encode()).hexdigest()
    return out


def inventory():
    return {
        "model": 3_200_000_000,
        "fp32_head": 1536 * 151936 * 4,
        "parameters": 5906176 * 4,
        "gradients": 5906176 * 4,
        "optimizer": 5906176 * 8,
        "caches": 1_600_000_000,
        "workspace": 2_000_000_000,
        "logits": 256 * 151936 * 4 * 9,
        "checkpoint": 5906176 * 4,
        "activation_per_example": 230_000_000,
    }


def microbatch(free):
    ledger = inventory()
    live = sum(ledger.values()) - ledger["activation_per_example"]
    for n in (64, 32, 16, 8):
        if 1.25 * (live + n * ledger["activation_per_example"]) <= min(DEVICE, free):
            return n
    raise ValueError("device budget")


def sync_files(out, info):
    root = folder(out)
    info["files"] = {
        x.name: fs.sha(x) for x in root.iterdir() if x.is_file() and x.name != "progress.jsonl"
    }
    fs.save(out, info)


def score(root, names, smoke):
    panel = read(root / "eval.json")
    common = read(root / "text.json")
    arms = {k: read(root / f"{k}-eval.json") for k in names}
    fits = {k: read(root / f"{k}-fit.json") for k in names}
    with np.load(root / "resamples.npz", allow_pickle=False) as res:
        bank, book = res["banks"], res["books"]
        b = 3 if smoke else 30
        check(
            bank.shape == (N, b)
            and book.shape == (N, 4, 32)
            and bank.max() < b
            and book.max() < 32,
            "resamples",
        )
        result = sc.controls(panel, common, arms, bank, book)
    return sc.decide(result, fits, smoke), result


def costs(root, names, smoke):
    common = read(root / "shared.json")["trace"]["flops"]
    data = {}
    for k in names:
        row = read(root / f"{k}-fit.json")
        n = 10 if smoke else 125
        check(
            [x["step"] for x in row["curve"]] == list(range(-2 if smoke else 0, n)), "update count"
        )
        samples = [x["wall"] for x in row["curve"] if x["step"] >= (0 if smoke else 2)]
        update = row["trace"]["flops"]
        data[k] = {
            "update": update,
            "total": common + update * (n + 2 * int(smoke)) + row["validation_trace"]["flops"],
            "steady": float(np.median(samples)),
            "p90": float(np.quantile(samples, 0.9, method="higher")),
        }
    for k, row in data.items():
        row["ratios"] = {j: row[j] / data["B"][j] for j in ("update", "total", "steady")}
        row["ok"] = all(
            abs(v - 1) <= (0.25 if j == "steady" else 0.05) for j, v in row["ratios"].items()
        )
    return data


def projection(root, info):
    micro = info["micro"]
    parts = info["timing"]
    service = {}
    # Extrapolate every smoke batch at p90. Repeated fixed work stays charged.
    for k in "BCL":
        row = read(root / f"{k}-fit.json")
        a = read(root / f"{k}-eval.json")
        service[k] = (
            125 * row["p90"]
            + row["verification"]["wall"]
            + 1.5 * parts[k + "pin"]
            + max(x["wall"] for x in row["curve"] if x["step"] < 0)
        )
        extra = max(
            0.0, parts[k + "eval"] - sum(x["wall"] for x in a["times"]) - a["language"]["wall"]
        )
        service[k + "eval"] = (
            math.ceil(960 / micro)
            * float(np.quantile([x["wall"] for x in a["times"]], 0.9, method="higher"))
            + 10 * extra
            + a["language"]["wall"]
        )
    service.update(
        setup=parts["setup"],
        prepare=parts["prepare"] * 12.5,
        ridge=parts["ridge"] * 2,
        audit=parts["audit"],
        text=parts["text"] * 10,
        recount=parts["recount"] * 10,
        writer=parts["writer"] * 12.5 + 30,
    )
    return service


def memory_fits(host, device):
    return 0 < host <= HOST and 0 <= device <= DEVICE and host + device <= 48_000_000_000


def host_sample(info, rollup, peak_rss):
    fields = {
        row.split(":")[0]: int(row.split()[1]) * 1024
        for row in rollup
        if row.startswith(("Pss:", "Rss:"))
    }
    check(0 < fields["Pss"] <= fields["Rss"], "invalid PSS")
    info["rss_peak"] = max(info.get("rss_peak", 0), peak_rss)
    info["last_smaps"] = fields
    info["pss"] = info["host"] = max(info["host"], fields["Pss"])
    info["pss_samples"] = info.get("pss_samples", 0) + 1


def forecast(elapsed, service, host, device, remaining=None):
    total = elapsed + 1.25 * math.fsum(
        service[k] for k in (service if remaining is None else remaining)
    )
    h = 1.25 * (host + 1_500_000_000)
    v = 1.25 * (device + 1_600_000_000)
    return {
        "seconds": total,
        "projected_host": h,
        "projected_device": v,
        "projected_combined": h + v,
        "phases": service,
        "fits": total <= LIMIT and memory_fits(h, v),
    }


def recount(out):
    info = read(out)
    root = folder(out)
    check(info["source"] == sources() and info["source"]["plan"] == d.LOCK, "source binding")
    for name, h in info["files"].items():
        check(Path(name).name == name and fs.sha(root / name) == h, "file " + name)
    smoke = info["smoke"]
    origin = rr.archived(root, info) if "resume" in info else info
    for phase, seed in (("train", d.TRAIN), ("eval", d.EVAL)):
        rec = read(root / f"{phase}-exposure.json")
        check(
            rec["seed"] == (d.SMOKE if smoke else seed)
            and rec["source_sha256"] == origin["source"]["r018.py"]
            and rec["mode"] == ("smoke" if smoke else "formal"),
            "exposure",
        )
    seal = read(root / "seal.json")
    check(all(fs.sha(root / (k + ".json")) == v for k, v in seal.items()), "pre-evaluation seal")
    branch = read(root / "branch.json")
    check(
        branch["panel"] == fs.sha(root / "eval.json")
        and branch["train"] == fs.sha(root / "train.json"),
        "branch binding",
    )
    first, result = score(root, "BC", smoke)
    check(first == read(root / "branch.json")["decision"], "blind branch")
    names = "BCL" if first == "RUN_L" else "BC"
    decision = first
    if len(names) == 3:
        decision, result = score(root, names, smoke)
    else:
        check(not (root / "L-fit.json").exists(), "extra fit")
    check(result == read(root / "scores.json") and decision == info["decision"], "score recount")
    check(costs(root, names, smoke) == info["costs"], "cost recount")
    for k in names:
        row = read(root / f"{k}-fit.json")
        check(row["order"] == read(root / "B-fit.json")["order"], "paired training")
        expected = {"bridge", "low"} if k == "L" else {"bridge"}
        check(set(row["hashes"]) == expected, "checkpoint list")
        for key, h in row["hashes"].items():
            check(fs.sha(root / f"{k}-{key}.safetensors") == h, "weights")
    if smoke and "forecast" in info:
        check(
            forecast(info["elapsed"], projection(root, info), info["host"], info["device"])
            == info["forecast"],
            "forecast",
        )
    return info


def digest_buffers(lm, recon):
    h = sha256()
    for t in [*lm.buffers(), *recon.buffers(), *recon.parameters(), lm._r018_head]:
        h.update(t.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@torch.no_grad()
def restore_init(tr, losses):
    # The prefix saved the six training-only validation losses, not the initial tensors.
    # Replay only the winning deterministic FP64 solve, with the original tie-break.
    check(
        [lam for _, lam in losses] == list(p.RIDGE_LAMBDAS)
        and all(math.isfinite(loss) for loss, _ in losses),
        "saved ridge choices",
    )
    _, lam = min(losses)
    u = m.bridge.encode_dual_init_fp64(*(x.cpu() for x in tr["taps"]))
    return m.bridge.fit_centered_ridge_fp64(u, tr["target"].cpu(), lam)


def run(args):
    start = time.monotonic()
    resume = args.resume_from_evidence
    out = resume.with_name("resume.json") if resume else args.out
    root = folder(out)
    smoke = args.smoke
    check(
        not out.exists() and not out.is_symlink() and not root.exists() and not root.is_symlink(),
        "new output",
    )
    info = {
        "smoke": smoke,
        "complete": False,
        "decision": "UNRESOLVED",
        "source": sources(),
        "timing": {},
        "inventory": inventory(),
        "libraries": r.libraries(),
        "python": platform.python_version(),
        "host": 0,
        "device": 0,
    }
    prev = 0
    if resume:
        check(resume.is_absolute() and resume.name == "formal.json" and not smoke, "formal path")
        original = folder(resume)
        prefix = rr.verify(original, info["source"])
        proof = rr.receipt(original, prefix, args.exposure_log)
        for key in ("libraries", "python", "inventory"):
            check(info[key] == prefix[key], "changed " + key)
        for key in (
            "smoke_hash",
            "smoke_elapsed",
            "micro",
            "state",
            "buffers",
            "recon",
            "book_hashes",
            "tokenizer",
            "reservations",
            "host",
            "device",
            "costs",
        ):
            info[key] = prefix[key]
        prev = prefix["elapsed"] + prefix["smoke_elapsed"]
        check(0 < prev < LIMIT, "prefix time")
        info.update(resume=proof, prior_seconds=prev)
    # A fixed sibling directory is the exclusive one-use claim, including after failure.
    root.mkdir()
    fs.save(out, info)
    times = info["timing"]

    def elapsed():
        return time.monotonic() - start

    def guard(sample=False):
        with open("/proc/self/smaps_rollup") as src:
            host_sample(info, src, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        if sample:
            rows = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            usage = sum(
                int(v.strip()) << 20
                for line in rows.splitlines()
                for pid, v in [line.split(",", 1)]
                if pid.strip() == str(os.getpid()) and v.strip().isdigit()
            )
            info["context"] = max(
                info.get("context", 0),
                usage - torch.cuda.memory_reserved(),
                0 if usage else 1 << 30,
            )
        info["device"] = max(
            info["device"], torch.cuda.max_memory_reserved() + info.get("context", 0)
        )
        info["allocated"] = torch.cuda.max_memory_allocated()
        info["combined"] = info["host"] + info["device"]
        check(memory_fits(info["host"], info["device"]), "memory cap")
        check(elapsed() + prev <= (600 if smoke else LIMIT), "wall cap")

    def save(name, obj):
        t = time.monotonic()
        fs.save(root / (name + ".json"), obj)
        times["writer"] = times.get("writer", 0.0) + time.monotonic() - t

    def stage(name):
        guard(True)
        info["stage"] = name
        print("R-018", name, round(elapsed(), 2), flush=True)
        fs.save(out, info)

    def branch_bc():
        t = time.monotonic()
        decision, scores = score(root, "BC", smoke)
        times["recount"] = time.monotonic() - t
        save(
            "branch",
            {
                "decision": decision,
                "panel": fs.sha(root / "eval.json"),
                "train": fs.sha(root / "train.json"),
            },
        )
        return decision, scores

    def finish(decision, scores):
        if resume:
            rr.verify(original, info["source"])
            check(rr.receipt(original, prefix, args.exposure_log) == proof, "ledger drift")
        save("scores", scores)
        info["decision"] = decision
        if smoke:
            info["bf16_ties_resolved"], info["scored_rows"] = lm._ties.tolist()
        sync_files(out, info)
        t = time.monotonic()
        recount(out)
        times["recount"] += time.monotonic() - t
        guard(True)
        info.update(elapsed=elapsed(), recounted=True)
        if smoke:
            info["forecast"] = forecast(
                info["elapsed"], projection(root, info), info["host"], info["device"]
            )
            print(
                json.dumps(
                    {k: info[k] for k in ("forecast", "costs", "bf16_ties_resolved", "scored_rows")}
                ),
                flush=True,
            )
            check(
                info["forecast"]["fits"] and all(z["ok"] for z in info["costs"].values()),
                "smoke forecast or parity",
            )
        info.update(complete=True, stage="complete")
        fs.save(out, info)
        print(decision, flush=True)

    def alarm(*_):
        raise TimeoutError("R-018 cap")

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(600 if smoke else max(1, int(LIMIT - prev - elapsed())))
    try:
        check(
            info["source"]["plan"] == d.LOCK
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_name() == "NVIDIA GB10"
            and info["libraries"]["torch"] == "2.15.0+cu132",
            "offline GB10",
        )
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        micro = microbatch(torch.cuda.mem_get_info()[0])
        if resume:
            check(info["micro"] == micro, "changed microbatch")
            rr.copy_prefix(original, root)
            rr.archived(root, info)
            check(
                costs(root, "BC", False) == info["costs"]
                and all(z["ok"] for z in info["costs"].values()),
                "original parity",
            )
            stage("resume-BC")
            decision, scores = branch_bc()
            if decision != "RUN_L":
                finish(decision, scores)
                return
            # Keep only the blind decision through the training phase.
            del scores
        info["micro"] = micro
        if not smoke and not resume:
            old = recount(args.smoke_report)
            check(
                old["smoke"]
                and old["complete"]
                and old["forecast"]["fits"]
                and old["micro"] == micro
                and old["libraries"] == info["libraries"]
                and all(z["ok"] for z in old["costs"].values()),
                "need bound passing smoke",
            )
            prev = old["elapsed"]
            signal.alarm(max(1, int(LIMIT - prev - elapsed())))
            info["smoke_hash"] = fs.sha(args.smoke_report)
            info["smoke_elapsed"] = prev
            info["reservations"] = reservations(args.exposure_log, [d.TRAIN, d.EVAL])
        stage("intake")
        log = r.Progress(root)
        if resume:
            log.path = root / "resume-progress.jsonl"
        check(r.load_diag_decision(args.diag_report, p.DIAG_REPORT_SHA)["p_branch"] == "P1", "P1")
        with r.small_snapshot(args.snapshot) as view:
            tok = r.Qwen2TokenizerFast.from_pretrained(view, local_files_only=True)
            renderer = d.i.Renderer(tok)
            word = d.token(renderer, "word")
            if not resume:
                pool = d.prepare(renderer, smoke)
                books = d.read_books(args.books, tok)
            lm, _ = r.stage(view, "1.5", log)
        recon, meta = r.load_pinned_recon(args.recon_weights, lm, strict_pin=True)
        lm._r018_head = lm.lm_head.weight.detach().float()
        lm._ties = torch.zeros(2, dtype=torch.long, device=lm.device) if smoke else None
        initial = r.fingerprint(lm, {}, {})
        buffers = digest_buffers(lm, recon)
        check(initial[1] == r.STATES["1.5"], "state")
        info.update(
            state=initial[1],
            buffers=buffers,
            recon=meta,
            book_hashes={str(n): fs.sha(args.books / f"pg{n}.txt") for n in d.BOOKS},
            tokenizer=r.PINS["1.5"]["files"]["tokenizer.json"]["sha256"],
        )

        if resume:
            rr.archived(root, info)

        def frozen():
            with r.small_snapshot(args.snapshot):
                pass
            check(
                sources() == info["source"]
                and r.fingerprint(lm, {}, {}) == initial
                and digest_buffers(lm, recon) == buffers
                and all(x.grad is None for x in recon.parameters())
                and fs.sha(args.recon_weights) == p.STEP2_RES_RECON_SHA
                and fs.sha(args.diag_report) == p.DIAG_REPORT_SHA,
                "frozen",
            )
            guard()

        def expose(name, seed):
            stage("before-" + name)
            if not smoke:
                check(
                    reservations(args.exposure_log, [seed])[str(seed)]
                    == info["reservations"][str(seed)],
                    "changed reservation",
                )
                service = old["forecast"]["phases"]
                remaining = set(service) - (
                    {"setup"}
                    if name == "train"
                    else {"setup", "prepare", "ridge", "audit", "B", "C"}
                )
                service = service.copy()
                if name == "eval":
                    service["L"] = max(
                        service["L"],
                        125 * max(v["p90"] for v in info["costs"].values())
                        + times["Bpin"]
                        + read(root / "B-fit.json")["verification"]["wall"],
                    )
                check_projection = forecast(
                    prev + elapsed(),
                    service,
                    max(info["host"], old["host"]),
                    max(info["device"], old["device"]),
                    sorted(remaining),
                )
                info[name + "_forecast"] = check_projection
                fs.save(out, info)
                check(check_projection["fits"], "failed forecast")
            return fs.start(
                root / f"{name}-exposure.json",
                smoke,
                args.exposure_log,
                study="R-018 " + name,
                source=__file__,
                smoke_seed=d.SMOKE,
                formal_seed=seed,
            )["seed"]

        times["setup"] = elapsed()
        if resume:
            t = time.monotonic()
            train = read(root / "train.json")
        else:
            seed = expose("train", d.TRAIN)
            t = time.monotonic()
            train = d.training(renderer, seed, pool)
            save("train", train)
        seeds = train["seeds"]
        with f.Trace() as trace:
            tr = f.prepare(lm, recon, train["train"], word, micro)
            va = f.prepare(lm, recon, train["valid"], word, micro, True)
        guard()
        times["prepare"] = time.monotonic() - t
        if resume:
            stage("restore-init")
            with f.Clock(lm) as c:
                init = restore_init(tr, read(root / "shared.json")["ridge"])
            times["restore_init"] = c.cost["wall"]
        else:
            stage("ridge")
            with f.Clock(lm) as c, trace:
                init, losses = f.ridge(lm, tr, va, seeds, micro)
            times["ridge"] = c.cost["wall"]
            save("shared", {"ridge": losses, "trace": trace.report()})
            with f.Clock(lm) as c:
                arm = m.Arm("B", 1536, seeds[0], seeds[-1]).to(lm.device).eval()
                arm.bridge.set_ridge_weights(*init)
                x, refs = f.batch(tr, slice(16), "copy")
                check(
                    torch.equal(
                        x,
                        m.inf.encode_h2_prefix_h10(
                            lm, [row["copy"] for row in train["train"][:16]]
                        ),
                    ),
                    "prefix cache",
                )
                audit = m.audit(lm, x, f.send(arm, tr, slice(16)), refs)
                save("audit", audit)
                del arm, x, refs
            times["audit"] = c.cost["wall"]

        def fit_one(name):
            stage("fit-" + name)
            frozen()
            row = f.fit(lm, name, tr, va, seeds, init, micro, root, smoke, guard)
            save(name + "-fit", row)
            t = time.monotonic()
            frozen()
            times[name + "pin"] = 2 * (time.monotonic() - t)
            if name == "B" and not smoke:
                check(sc.validation(row), "weak B")

        def parity(names):
            info["costs"] = costs(root, names, smoke)
            if not smoke:
                check(all(z["ok"] for z in info["costs"].values()), "parity")

        if not resume:
            fit_one("B")
            fit_one("C")
            parity("BC")
            save(
                "seal",
                {
                    name: fs.sha(root / (name + ".json"))
                    for name in ("train", "shared", "B-fit", "C-fit", "audit")
                },
            )
            sync_files(out, info)
            seed = expose("eval", d.EVAL)
            t = time.monotonic()
            panel = d.evaluation(renderer, seed, books, train["words"], pool)
            save("eval", panel)
            np.savez(
                root / "resamples.npz",
                banks=d.rng(seed, 7).integers(
                    3 if smoke else 30, size=(N, 3 if smoke else 30), dtype=np.uint8
                ),
                books=d.rng(seed, 9).integers(32, size=(N, 4, 32), dtype=np.uint8),
            )
            common = ev.text(lm, renderer, panel, micro)
            save("text", common)
            times["text"] = time.monotonic() - t

        def evaluate(name):
            stage("evaluate-" + name)
            row = read(root / f"{name}-fit.json")
            with f.Clock(lm) as c:
                a = f.restore(lm, name, seeds, root, row["hashes"])
                result = ev.evaluate(lm, recon, a, panel, word, micro, common, guard)
            times[name + "eval"] = c.cost["wall"]
            save(name + "-eval", result)
            frozen()

        if not resume:
            evaluate("B")
            evaluate("C")
            decision, scores = branch_bc()
            del panel, common
            if decision == "RUN_L":
                del scores
        if decision == "RUN_L":
            if resume:
                rr.archived(root, info)
                check(rr.receipt(original, prefix, args.exposure_log) == proof, "ledger drift")
            fit_one("L")
            parity("BCL")
            if resume:
                hashes = read(root / "L-fit.json")["hashes"]
                check(
                    set(hashes) == {"bridge", "low"}
                    and all(
                        fs.sha(root / f"L-{key}.safetensors") == h for key, h in hashes.items()
                    ),
                    "L weights before panel",
                )
                rr.archived(root, info)
                check(rr.receipt(original, prefix, args.exposure_log) == proof, "ledger drift")
            branch = read(root / "branch.json")
            check(
                branch["panel"] == fs.sha(root / "eval.json")
                and branch["train"] == fs.sha(root / "train.json"),
                "saved data",
            )
            panel = read(root / "eval.json")
            common = read(root / "text.json")
            evaluate("L")
            t = time.monotonic()
            decision, scores = score(root, "BCL", smoke)
            times["recount"] += time.monotonic() - t
        finish(decision, scores)
    finally:
        signal.alarm(0)
        if not info["complete"]:
            info.update(elapsed=elapsed(), decision="UNRESOLVED")
            sync_files(out, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recount", type=Path)
    mode.add_argument("--smoke-report", type=Path)
    mode.add_argument("--resume-from-evidence", type=Path, metavar="ABSOLUTE_FORMAL_JSON")
    for name in ("out", "snapshot", "recon-weights", "diag-report", "books", "exposure-log"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.recount:
        info = recount(args.recount)
        check(info["complete"], "incomplete report")
        print(info["decision"], "recount passed", flush=True)
        return
    check(
        all((args.snapshot, args.recon_weights, args.diag_report, args.books))
        and (args.out is None) == (args.resume_from_evidence is not None)
        and args.smoke == (args.exposure_log is None),
        "inputs",
    )
    run(args)


if __name__ == "__main__":
    main()
