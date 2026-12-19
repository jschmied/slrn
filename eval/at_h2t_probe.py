"""FP32 device sizing on fixtures only. No scored stream, checkpoint or model selection."""

import gc
import hashlib
import math
import resource
import time
from random import Random

import torch

from data.at_h2t_fixtures import NEAR, SEEN, T, edit, events
from data.manifests import Case, fingerprint
from data.synthetic import LOADS, QUERY, TIME, _events
from slrn import at_shift_training, budget
from slrn.at_h2t import CONFIGURATIONS, NAMESPACE, SEED, H2TModel
from slrn.at_h2t_preflight import CHARGE, CLEANUP_SECONDS, MAX_SECONDS, STEPS, WARM
from slrn.at_shift import Budget, environment, source
from slrn.train import digest, prepare, write_json

from .state_memory import cache_bytes

EVAL_BATCH = 32
TOLERANCE = 1e-4


def parity_inputs():
    parts = (
        events(NEAR[:2] + SEEN[:2], n=2),
        events(NEAR[1:] + SEEN[1:]),
        edit(events(), (0, T - 31), (1, T - 160)),
    )
    return {k: torch.cat([x[k] for x in parts]) for k in parts[0]}


def synthetic_batch(index):
    """Cycle all eight write counts. Never consume a pilot seed domain or stream."""
    rng = Random(f"h2t-probe-only/{index}")
    batch = []
    for row, count in enumerate(LOADS):
        grid = (NEAR, SEEN)[(index + row) % 2]
        t = rng.randrange(384, 512)
        target = t - grid[(index // 2 + row) % 4]
        other = rng.sample(range(t - 1), count - 1)
        positions = [target, *(p + (p >= target) for p in other)]
        writes = {p: (TIME, rng.randrange(256)) for p in positions}
        sample = _events(512, writes, {t: target}, "probe")
        batch.append(Case(f"probe/{index}/{row}", sample))
    return tuple(batch)


def configuration(fields, batches):
    if len(CONFIGURATIONS) != 10 or len(set(CONFIGURATIONS)) != 10:
        raise ValueError("unexpected A-T registry")
    if len(batches) != WARM + STEPS or any(len(b) != budget.BATCH_SEQUENCES for b in batches):
        raise ValueError("unexpected synthetic training shape")
    charge = len(CONFIGURATIONS) * len(batches) * budget.BATCH_POSITIONS
    if charge != CHARGE:
        raise ValueError("position charge mismatch")
    h = hashlib.sha256()
    for name in sorted(fields):
        h.update(name.encode())
        h.update(fields[name].numpy().tobytes())
    for batch in batches:
        for case in batch:
            h.update(fingerprint(case))
    return {
        "schema": "h2t-device-probe-v1",
        "namespace": NAMESPACE,
        "seed": SEED,
        "task": "A-T",
        "models": CONFIGURATIONS,
        "inputs_sha256": h.hexdigest(),
        "precision": "fp32",
        "tf32": False,
        "parity_rows": len(fields["kind"]),
        "max_abs": TOLERANCE,
        "train_batch": budget.BATCH_SEQUENCES,
        "length": budget.SEQUENCE_LENGTH,
        "optimizer": "AdamW",
        "foreach": False,
        "peak_lr": budget.PEAK_LR,
        "decay": budget.WEIGHT_DECAY,
        "clip": budget.GRAD_CLIP,
        "scheduler_warmup": budget.WARMUP_UPDATES,
        "warm_updates": WARM,
        "timed_updates": STEPS,
        "charged_train_positions": charge,
        "eval_batch": EVAL_BATCH,
        "eval_forwards": 1,
        "max_seconds": MAX_SECONDS,
        "cleanup_s": CLEANUP_SECONDS,
    }


def compare(ref, actual, mask):
    if ref.shape != actual.shape or ref.dtype != torch.float32 or actual.dtype != torch.float32:
        raise ValueError("FP32 parity shape or dtype")
    if not (mask.sum(1) == 1).all() or not len(mask):
        raise ValueError("one parity query per row required")
    diff = (ref - actual).abs()
    error = float(diff.max())
    matches = int((ref[mask].argmax(-1) == actual[mask].argmax(-1)).sum())
    if not error <= TOLERANCE or matches != len(mask):
        raise ValueError(f"FP32 parity failed: max_abs={error}, matches={matches}/{len(mask)}")
    return {"max_abs": error, "max_abs_query": float(diff[mask].max()), "matched_queries": matches}


def fresh(identity):
    torch.manual_seed(SEED)
    return H2TModel(*identity)


@torch.no_grad()
def parity(identity, fields, check):
    model = fresh(identity).eval()
    ref = model(**fields)[0]
    check()
    actual = model.cuda()(**{k: v.cuda() for k, v in fields.items()})[0].cpu()
    return compare(ref, actual, fields["kind"] == QUERY)


def peaks():
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not 0 < allocated <= reserved:
        raise ValueError("missing allocator peaks")
    return {"allocated_bytes": allocated, "reserved_bytes": reserved}


def elapsed(start):
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid synchronized duration")
    return seconds


@torch.no_grad()
def eval_forward(model, batches, check):
    # Reuse the first four synthetic batches, never construct evaluation data.
    samples = [case.sample for batch in batches[:4] for case in batch]
    if len(samples) != EVAL_BATCH:
        raise ValueError("unexpected eval batch")
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    inputs = {k: torch.stack([getattr(s, k) for s in samples]).cuda() for k in samples[0].public()}
    torch.cuda.synchronize()
    check()
    start = time.monotonic()
    logits, cache = model(**inputs)
    seconds = elapsed(start)
    peak = peaks()
    if logits.dtype != torch.float32 or not logits.isfinite().all():
        raise FloatingPointError("invalid forward logits")
    state, kv = cache_bytes(cache, EVAL_BATCH)
    return {
        "seconds": seconds,
        "sequences_per_s": EVAL_BATCH / seconds,
        "peak": peak,
        "state_bytes_per_block": state,
        "kv_position_bytes_per_block": kv,
    }


def measure(identity, batches, check):
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = fresh(identity).cuda().train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    objects = model, opt, budget.make_scheduler(opt)
    torch.cuda.synchronize()
    start = time.monotonic()
    for i, batch in enumerate(batches):
        if i == WARM:
            warm_seconds = elapsed(start)
            start = time.monotonic()
        # The same public fields, transfer, clipping and moment checks as v2.
        at_shift_training._step(objects, batch, device, check)
    seconds = elapsed(start)
    training = {
        "warm_seconds": warm_seconds,
        "seconds": seconds,
        "positions_per_s": STEPS * budget.BATCH_POSITIONS / seconds,
        "queries_per_s": STEPS * budget.BATCH_SEQUENCES / seconds,
        "peak": peaks(),
    }
    check()
    opt.zero_grad(set_to_none=True)
    forward = eval_forward(model, batches, check)
    return {
        "training": training,
        "eval_forward": forward,
        "parameters": sum(p.numel() for p in model.parameters()),
        "static_buffer_bytes": sum(b.nbytes for b in model.buffers()),
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def probe(root, deadline, attempt):
    check = Budget(deadline)
    check()
    head = source()
    torch.set_num_threads(1)
    fields = parity_inputs()
    batches = [synthetic_batch(i) for i in range(WARM + STEPS)]
    config = configuration(fields, batches)
    if attempt["charged_train_positions"] != config["charged_train_positions"]:
        raise ValueError("unmatched dispatcher charge")
    prepare(SEED, "cuda")
    report = {
        "attempt": attempt,
        "commit": head,
        "config": config,
        "config_sha256": digest(config),
        "environment": environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "rows": [],
        "passed": False,
    }
    progress = root / "progress.json"
    write_json(progress, report)
    # No optimizer step until all ten device comparisons pass.
    for identity in CONFIGURATIONS:
        check()
        print("parity", *identity, flush=True)
        result = parity(identity, fields, check)
        report["rows"].append(
            {"variant": identity[0], "permutation": identity[1], "parity": result}
        )
        write_json(progress, report)
    for identity, row in zip(CONFIGURATIONS, report["rows"], strict=True):
        check()
        gc.collect()
        torch.cuda.empty_cache()
        print("measure", *identity, flush=True)
        row.update(measure(identity, batches, check))
        write_json(progress, report)
    torch.cuda.synchronize()
    if source() != head:
        raise ValueError("revision changed during preflight")
    check()
    report["passed"] = True
    write_json(root / "candidate.json", report)
