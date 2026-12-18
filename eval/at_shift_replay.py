"""Step 1 only. Replay the original seed-11 A-T failure on CPU.

The original 2442-validation reports are trusted checkpoint receipts. The
published CSV pins the four native N=4 accuracies but contains no weight hashes.
No training state is restored. Only the native validation recipe is regenerated.
"""

import io
import json
import platform
import re
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from data import manifests
from data.synthetic import LOADS, OFFSETS, change_offset
from slrn.at_shift_model import ShiftModel
from slrn.attention import rope
from slrn.model import ToyModel

# Copy just the A-T validation commitment from screening-v011.json. Keep the
# full registry and the original driver out of the replay path.
_RECIPE = dict(name="A-T", seed=11, phase="validation", count=1000)
_VALIDATION = {
    "recipe": _RECIPE,
    "histories": 16000,
    "sha256": "5a177b1fcb12cda46f55ac046584417b4fba943a261107ad365fd44ab765759d",
}
_GRID = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224)}
_CORRECT = {"T0": {"near": 368, "seen": 343}, "T1": {"near": 391, "seen": 2}}
# Visible split, distinct histories, changed winner, all three correct, and
# candidate hits (94.31% of 2970 and 97.09% of 2958 identify unique counts).
_AUDIT = {"T0": ("seen", 990, 172, 0, 2801), "T1": ("near", 986, 205, 1, 2872)}
_BATCH = 8


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(x):
    if x.dtype != torch.float32 or x.device.type != "cpu" or not torch.isfinite(x).all():
        raise ValueError("expected finite CPU FP32 tensors")
    return x


def _checkpoint(root, variant):
    run = f"{variant}_AT_s11_v011"
    directory = root / run
    report_bytes = (directory / "2442-validation/report.json").read_bytes()
    record_bytes = (directory / "checkpoint-2442.json").read_bytes()
    report, record = json.loads(report_bytes), json.loads(record_bytes)
    identity = dict(
        run_id=run,
        status="complete",
        task="A-T",
        seed=11,
        variant=variant,
        permutation="P1",
        precision="fp32",
        evaluation_phase="validation",
        eval_count=1000,
        optimizer_updates=2442,
        dataset_manifest=_digest({"validation": _VALIDATION}),
    )
    _require(all(report[k] == v for k, v in identity.items()), f"{run} validation identity")
    evaluation = report["evaluation"]
    _require(evaluation["manifests"] == {"validation": _VALIDATION}, "validation manifest")
    _require(
        record == dict(report["training"], checkpoint_sha256=report["checkpoint_sha256"]),
        "checkpoint sidecar disagrees with validation",
    )
    for field in ("train_data_hash", "config_hash"):
        _require(
            re.fullmatch("[0-9a-f]{64}", report[field]) and record[field] == report[field],
            f"{run} {field}",
        )
    _require(
        (record["updates"], record["positions"], record["train_sequences"])
        == (2442, 10002432, 19536),
        "training cursor",
    )
    # Hash the very bytes being loaded. Never follow path fields from a report.
    raw = (directory / "checkpoint-2442.pt").read_bytes()
    _require(sha256(raw).hexdigest() == report["checkpoint_sha256"], f"{run} checkpoint SHA-256")
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    _require(
        saved["version"] == "v0.11"
        and saved["identity"] == ("A-T", variant, "P1")
        and saved["state"] == dict(task="A-T", seed=11, updates=2442)
        and (saved["cursor"], saved["positions"]) == (19536, 10002432),
        f"{run} checkpoint identity",
    )
    for tensor in saved["model"].values():
        _finite(tensor)
    evidence = {
        "report_sha256": sha256(report_bytes).hexdigest(),
        "sidecar_sha256": sha256(record_bytes).hexdigest(),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "train_data_hash": report["train_data_hash"],
        "config_hash": report["config_hash"],
    }
    return saved["model"], evaluation["cells"], evidence


def _check_request(sample, split):
    _require(
        split in _GRID
        and sample.split == split
        and len(sample.queries) == 1
        and sample.queries[0].lag in _GRID[split]
        and set(sample.candidate_lags) <= set(_GRID[split]),
        "unexpected validation request",
    )
    manifests.check_sample(sample)


def _validation():
    _require(all(OFFSETS[k] == grid for k, grid in _GRID.items()), "changed validation grid")
    digest = sha256()
    counts = Counter()
    cells = {split: [] for split in _GRID}
    ids = set()
    for case in manifests.iter_cases(**_RECIPE):
        _require(
            case.source == "A-T"
            and case.phase == "validation"
            and case.intervention is None
            and case.case_id not in ids,
            "invalid validation case",
        )
        ids.add(case.case_id)
        x = case.sample
        _check_request(x, x.split)
        digest.update(manifests.fingerprint(case))
        n = x.n_writes
        counts[x.split, n, x.queries[0].lag] += 1
        if n == 4:
            cells[x.split].append(case)
    expected = {(s, n, d): 250 for s, grid in _GRID.items() for n in LOADS for d in grid}
    _require(len(ids) == _VALIDATION["histories"] and counts == expected, "validation balance")
    _require(digest.hexdigest() == _VALIDATION["sha256"], "validation SHA-256")
    return cells


def _requests(sample, split):
    """Original first, followed by both other requests on the same prefix."""
    _check_request(sample, split)
    _require(sample.n_writes == 4, "expected four writes")
    (q,) = sample.queries
    requests = [sample]
    for lag in sample.candidate_lags:
        if lag != q.lag:
            other = change_offset(sample, lag)
            _check_request(other, split)
            _require(
                other.queries[0].position == q.position
                and other.queries[0].lag == lag
                and all(
                    torch.equal(getattr(sample, k), getattr(other, k))
                    for k in ("kind", "key", "value")
                ),
                "prefix changed",
            )
            requests.append(other)
    return requests


def _inputs(samples):
    inputs = {k: torch.stack([getattr(s, k) for s in samples]) for k in samples[0].public()}
    index = torch.arange(len(samples)), torch.tensor([s.queries[0].position for s in samples])
    labels = torch.tensor([int(s.targets[s.queries[0].position]) for s in samples])
    return inputs, index, labels


def _native_cells(model, cases, saved):
    results = {}
    for split, expected in _CORRECT[model.variant].items():
        (receipt,) = [c for c in saved if c["split"] == split and c["n"] == 4]
        _require(
            receipt["name"] == "validation"
            and receipt["queries"] == receipt["sequences"] == len(cases[split]) == 1000
            and receipt["correct"] == expected
            and receipt["accuracy"] == expected / 1000,
            "validation receipt",
        )
        correct, loss = 0, 0.0
        for batch in batched(cases[split], _BATCH):
            inputs, index, labels = _inputs([c.sample for c in batch])
            logits = _finite(model(**inputs)[0])[index]
            correct += int((logits.argmax(-1) == labels).sum())
            loss += float(
                torch.nn.functional.cross_entropy(logits, labels, reduction="none").double().sum()
            )
        _require(
            correct == expected and abs(loss / 1000 - receipt["nll"]) <= 1e-6,
            f"{model.variant} {split} native N=4 replay mismatch",
        )
        results[split] = dict(
            correct=correct, histories=1000, accuracy=correct / 1000, nll=loss / 1000
        )
    return results


def _margin(logits, labels):
    target = logits.gather(1, labels[:, None])
    rivals = logits.scatter(1, labels[:, None], -torch.inf)
    return _finite(target[:, 0] - rivals.amax(1))


def _head_metrics(qkv, index, targets, phase, window):
    """Single fresh, unpadded document. Rivals include every other visible key."""
    rows, times = index
    positions = torch.arange(qkv.size(1)).expand(len(rows), -1)
    distance = times[:, None] - positions
    visible = distance >= 0
    if window is not None:
        visible &= distance < window
    _require((targets >= 0).all() and visible[rows, targets].all(), "invisible target")
    raw = qkv.view(len(rows), -1, 8, 64)
    keys = rope(raw[:, :, 4:6].transpose(1, 2), positions).repeat_interleave(2, 1)
    queries = rope(raw[rows, times, :4].unsqueeze(2), phase[:, None])
    scores = _finite((queries * keys).sum(-1) / 8)
    scores.masked_fill_(~visible[:, None], -torch.inf)
    target = targets[:, None, None].expand(-1, 4, 1)
    weight = scores.softmax(-1).gather(2, target).squeeze(2)
    best_other = scores.scatter(2, target, -torch.inf).amax(2)
    gap = scores.gather(2, target).squeeze(2) - best_other
    return weight, gap


def _instrument(stack, model, number, inputs, index, labels, mode, metrics):
    block = model.blocks[number]
    attn = block.attention
    prefix = f"block{number + 1}_"
    rows, times = index
    lag = inputs["lag"]
    targets = times - lag[index]
    _require(attn.window == (None if model.variant == "T0" else 32), "unexpected window")
    _require(
        (targets >= 0).all() and (attn.window is None or (lag[index] < attn.window).all()),
        "invisible target",
    )
    forced_v = None

    def observe_lag(module, args, kwargs):
        _, valid, reset, past = args
        _require(valid.all() and not reset.any() and past is None, "expected fresh replay")
        actual = kwargs.get("query_lag")
        if mode == "shift":
            _require(actual is not None and torch.equal(actual, lag), "missing query shift")
        else:
            _require(actual is None, "expected native query phase")

    def observe_qkv(module, args, output):
        nonlocal forced_v
        _finite(output)
        if mode == "forced":
            # GQA heads 0,1 share V0 and 2,3 share V1.
            values = output[rows, targets].view(len(rows), 8, 64)[:, 6:]
            forced_v = values.repeat_interleave(2, 1).flatten(1)
            return
        phase = targets if mode == "shift" else times
        weight, gap = _head_metrics(output, index, targets, phase, attn.window)
        for h in range(4):
            metrics[f"{prefix}head{h}_target_weight"] = weight[:, h]
            metrics[f"{prefix}head{h}_score_gap"] = gap[:, h]

    def force(module, args):
        (x,) = args
        replacement = x.clone()
        replacement[index] = forced_v
        return (replacement,)

    # Read the frozen classifier on intermediate residuals to locate margin
    # changes. The extra classifier calls never feed back into the forward.
    def after_attention(module, args):
        metrics[prefix + "attention_margin"] = _margin(model.head(args[0][index]), labels)

    def after_block(module, args, output):
        metrics[prefix + "output_margin"] = _margin(model.head(output[0][index]), labels)

    stack.callback(attn.register_forward_pre_hook(observe_lag, with_kwargs=True).remove)
    stack.callback(attn.qkv.register_forward_hook(observe_qkv).remove)
    if mode == "forced":
        stack.callback(attn.out.register_forward_pre_hook(force).remove)
    stack.callback(block.ff_norm.register_forward_pre_hook(after_attention).remove)
    stack.callback(block.register_forward_hook(after_block).remove)


def _diagnose(model, samples, mode):
    _require(mode in ("native", "shift", "forced"), "unknown replay mode")
    split = _AUDIT[model.variant][0]
    for sample in samples:
        _check_request(sample, split)
    inputs, index, labels = _inputs(samples)
    metrics = {}
    with ExitStack() as stack:
        for i in range(2):
            _instrument(stack, model, i, inputs, index, labels, mode, metrics)
        logits = _finite(model(**inputs)[0])[index]
    metrics["margin"] = _margin(logits, labels)
    # Each row of the candidate matrix is in request order, original first.
    candidates = labels.view(-1, 3).repeat_interleave(3, 0)
    logp = _finite(logits.log_softmax(1).gather(1, candidates))
    prediction = logits.argmax(1)
    metrics["candidate_mass"] = logp.exp().sum(1)
    metrics["candidate_hit"] = (prediction[:, None] == candidates).any(1).float()
    metrics["correct"] = (prediction == labels).float()
    triples = logp.view(-1, 3, 3)
    right = triples.diagonal(dim1=1, dim2=2)
    metrics["logp_lift"] = ((3 * right - triples.sum(1)) / 2).flatten()
    values = _finite(torch.stack(list(metrics.values()), dim=1)).tolist()
    return [
        dict(prediction=pred, candidate_logp=probs, metrics=dict(zip(metrics, row, strict=True)))
        for pred, probs, row in zip(prediction.tolist(), logp.tolist(), values, strict=True)
    ]


def _history(requests):
    predictions = {r["prediction"] for r in requests}
    scores = [r["metrics"] for r in requests]
    return {
        "winner_changed": int(len(predictions) > 1),
        "all_right": int(all(r["correct"] for r in scores)),
        **{key: sum(r[key] for r in scores) / 3 for key in scores[0]},
    }


def _rows(native, shifted, cases):
    split = _AUDIT[native.variant][0]
    for batch in batched(cases, _BATCH // 3):
        requests = [_requests(c.sample, split) for c in batch]
        samples = [x for group in requests for x in group]
        modes = {
            "native": _diagnose(native, samples, "native"),
            "shift": _diagnose(shifted, samples, "shift"),
            "forced": _diagnose(native, samples, "forced"),
        }
        for i, (case, group) in enumerate(zip(batch, requests, strict=True)):
            yield {
                "variant": native.variant,
                "split": split,
                "case_id": case.case_id,
                "original_lag": group[0].queries[0].lag,
                "lags": [x.queries[0].lag for x in group],
                "targets": [int(x.targets[x.queries[0].position]) for x in group],
                **{mode: results[3 * i : 3 * i + 3] for mode, results in modes.items()},
            }


def _paired_changes(original_lags, native, other):
    """10,000 paired history resamples within the original offset strata."""
    keys = list(other[0])
    diff = np.array([[b[k] - a[k] for k in keys] for a, b in zip(native, other, strict=True)])
    rng = np.random.default_rng(11)
    strata = [np.flatnonzero(original_lags == lag) for lag in np.unique(original_lags)]
    draws = np.empty((10000, len(keys)))
    for start in range(0, len(draws), 100):
        indices = np.concatenate([rng.choice(s, (100, len(s))) for s in strata], axis=1)
        draws[start : start + 100] = diff[indices].mean(axis=1)
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)
    return {
        key: {"mean": float(mean), "interval95": [float(low), float(high)]}
        for key, mean, low, high in zip(keys, diff.mean(axis=0), lo, hi, strict=True)
    }


def _summarize(variant, rows):
    split, count, changed, all_right, hits = _AUDIT[variant]
    _require(len(rows) == count, "distinct triple count")
    lags = np.array([r["original_lag"] for r in rows])
    summary = dict(
        split=split,
        histories=count,
        requests=3 * count,
        histories_by_lag={str(d): int((lags == d).sum()) for d in _GRID[split]},
    )
    histories = {}
    for mode in ("native", "shift", "forced"):
        scores = [_history(r[mode]) for r in rows]
        histories[mode] = scores
        correct = sum(int(q["metrics"]["correct"]) for r in rows for q in r[mode])
        summary[mode] = {
            "winner_changed": sum(h["winner_changed"] for h in scores),
            "all_right": sum(h["all_right"] for h in scores),
            "correct": correct,
            "accuracy": correct / (3 * count),
            "candidate_hits": sum(
                int(q["metrics"]["candidate_hit"]) for r in rows for q in r[mode]
            ),
            "means": {key: sum(h[key] for h in scores) / count for key in scores[0]},
        }
    native = summary["native"]
    _require(
        (native["winner_changed"], native["all_right"]) == (changed, all_right),
        f"{variant} historical changed/all-right counts",
    )
    _require(native["candidate_hits"] == hits, f"{variant} historical candidate hits")
    for mode in ("shift", "forced"):
        summary[mode + "_minus_native"] = _paired_changes(
            lags, histories["native"], histories[mode]
        )
    summary["forced"]["at_least_90_percent"] = 10 * summary["forced"]["correct"] >= 9 * 3 * count
    return summary


def _control(variant, checkpoint, cells):
    weights, saved, evidence = checkpoint
    native = ToyModel(variant, "A-T").eval()
    shifted = ShiftModel(variant).eval()
    for model in (native, shifted):
        model.load_state_dict(weights, strict=True)
    validation = _native_cells(native, cells, saved)
    split, count, *_ = _AUDIT[variant]
    distinct = []
    for case in cells[split]:
        x = case.sample
        if len({int(x.value[x.queries[0].position - d]) for d in x.candidate_lags}) == 3:
            distinct.append(case)
    _require(len(distinct) == count, f"{variant} distinct triple count")
    rows = list(_rows(native, shifted, distinct))
    summary = _summarize(variant, rows)
    return dict(inputs=evidence, validation_n4=validation, distinct_n4=summary), rows


def _write_rows(directory, rows):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "at-shift-replay.jsonl"
    digest = sha256()
    # Temporary file is owner-only. Publish only complete, verified evidence.
    with NamedTemporaryFile(dir=directory, delete_on_close=False) as stream:
        for row in rows:
            line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            stream.write(line)
            digest.update(line)
        stream.close()
        Path(stream.name).replace(path)
    return dict(file=path.name, histories=len(rows), sha256=digest.hexdigest())


@torch.inference_mode()
def replay(root: Path, *, output_dir: Path | None = None) -> dict:
    """Verify both archived controls. Caller must select one CPU thread.

    Each distinct history has three requests in original-first order. The
    transplant and forced routing are descriptive only, with no pass gate.
    """
    _require(torch.get_num_threads() == 1, "replay requires one CPU thread")
    _require(torch.get_default_dtype() == torch.float32, "replay requires FP32")
    source = Path(__file__).resolve().parents[1]
    paths = (
        "eval/at_shift_replay.py",
        "slrn/attention.py",
        "slrn/model.py",
        "data/manifests.py",
        "data/synthetic.py",
        "data/oracles.py",
    )
    report = {
        "source_sha256": {p: sha256((source / p).read_bytes()).hexdigest() for p in paths},
        "environment": dict(
            device="cpu",
            threads=1,
            precision="fp32",
            torch=str(torch.__version__),
            python=platform.python_version(),
            numpy=np.__version__,
            system=platform.system(),
            machine=platform.machine(),
        ),
        "validation": deepcopy(_VALIDATION),
        "diagnostics": {
            "score_gap": "target minus strongest other visible key, scaled pre-softmax",
            "margin": "correct logit minus strongest other class under the frozen head",
            "paired_intervals": "95% percentile, 10000 history resamples by original lag, seed 11",
        },
        "controls": {},
    }
    rows = []
    with (
        torch.device("cpu"),
        torch.autocast("cpu", enabled=False),
        torch.random.fork_rng(devices=[]),
    ):
        checkpoints = {v: _checkpoint(root, v) for v in _AUDIT}
        _require(
            len({c[2]["train_data_hash"] for c in checkpoints.values()}) == 1,
            "different historical training prefixes",
        )
        cells = _validation()
        for variant, checkpoint in checkpoints.items():
            summary, details = _control(variant, checkpoint, cells)
            report["controls"][variant] = summary
            rows.extend(details)
    json.dumps(report, allow_nan=False)
    if output_dir is not None:
        report["details"] = _write_rows(output_dir, rows)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="original v0.11 runs root")
    parser.add_argument("--output-dir", type=Path, help="private directory for per-history JSONL")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay(args.root, output_dir=args.output_dir), allow_nan=False, indent=2))
