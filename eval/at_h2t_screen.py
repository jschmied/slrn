"""One fixed-budget A-T model at a time, paired in the audited history order."""

import hashlib
import json
from collections import Counter
from itertools import batched

import torch

from data import at_h2t
from data.synthetic import LOADS, OFFSETS, WRITE
from eval import at_shift_screen as v2
from slrn.train import file_hash

BATCH = 32


def _batches(cases, stream, expected, check):
    digest = hashlib.sha256()
    for chunk in batched(cases, BATCH):
        check()
        for case in chunk:
            if case.source != stream:
                raise ValueError("unexpected stream")
            at_h2t.update_digest(digest, case)
        yield chunk
    if digest.hexdigest() != expected:
        raise ValueError(f"{stream} digest mismatch")


def _forward(model, inputs, times, check, off=False):
    check()
    # No cache reuse across histories, changes of request or suppression modes.
    logits, cache = model(**inputs, memory_off=off)
    if logits.dtype != torch.float32 or logits.shape != (*inputs["kind"].shape, 256):
        raise ValueError("unexpected FP32 scores")
    finite = torch.isfinite(logits).all()
    for block in cache:
        finite &= block.kv.keys.isfinite().all() & block.kv.values.isfinite().all()
        if block.state is not None:
            finite &= block.state.isfinite().all()
    if not finite:
        raise FloatingPointError("nonfinite evaluation")
    return logits[torch.arange(len(times), device=times.device), times].cpu()


def _inputs(samples, device):
    public = [x.public() for x in samples]
    inputs = {k: torch.stack([f[k] for f in public]).to(device) for k in public[0]}
    times = torch.tensor([x.queries[0].position for x in samples], device=device)
    return inputs, times


@torch.inference_mode()
def validate(model, cases, path, expected, check):
    model.eval()
    device = next(model.parameters()).device
    counts, hits = Counter(), Counter()
    with path.open("x") as out:
        for chunk in _batches(cases, "validation", expected, check):
            samples = [c.sample for c in chunk]
            inputs, times = _inputs(samples, device)
            scores = _forward(model, inputs, times, check)
            target = torch.tensor([int(s.targets[s.queries[0].position]) for s in samples])
            losses = torch.nn.functional.cross_entropy(scores, target, reduction="none")
            for case, pred, label, loss in zip(
                chunk, scores.argmax(-1).tolist(), target.tolist(), losses.tolist(), strict=True
            ):
                x = case.sample
                key = f"{x.split}/{x.n_writes}"
                counts[key] += 1
                hits[key] += int(label == pred)
                row = {
                    "id": case.case_id,
                    "cell": key,
                    "lag": x.queries[0].lag,
                    "label": label,
                    "prediction": pred,
                    "nll": loss,
                }
                print(json.dumps(row, allow_nan=False), file=out)
    if counts != {f"{s}/{n}": 4 * v2._PER_OFFSET for s in ("near", "seen") for n in LOADS}:
        raise ValueError("incomplete validation")
    return {k: {"count": v, "correct": hits[k]} for k, v in counts.items()}


def _scores(model, name, stream, requests, check):
    intervention = stream.startswith("intervention-")
    replay = stream in ("seen", "replication")
    hybrid = name not in ("T0", "T1")
    device = next(model.parameters()).device
    chunks = {name: []}
    if hybrid and not intervention:
        chunks[name + "-off"] = []
    edited = {}
    samples = [x for group in requests for x in group]
    for part in batched(samples, BATCH):
        inputs, times = _inputs(part, device)
        for key, pieces in chunks.items():
            pieces.append(_forward(model, inputs, times, check, off=key != name))
        # Intervention batches may span multiple forwards, but never have edits.
        if intervention or name == "T0":
            continue
        indices = [i for i, x in enumerate(part) if replay or (name == "T1" and x.n_writes == 4)]
        if indices:
            # Advanced indexing gives private copies. Edit only the target value.
            sub = {k: v[indices] for k, v in inputs.items()}
            t = times[indices]
            rows = torch.arange(len(indices), device=device)
            p = t - sub["lag"][rows, t]
            sub["value"][rows, p] = (sub["value"][rows, p] + 1) % 256
            edited = dict(zip(indices, _forward(model, sub, t, check, off=hybrid), strict=True))
    return {key: torch.cat(values) for key, values in chunks.items()}, edited


def _rows(model, name, stream, cases, check):
    requests = [v2._requests(stream, c) for c in cases]
    scores, edited = _scores(model, name, stream, requests, check)
    start = 0
    for i, (case, group) in enumerate(zip(cases, requests, strict=True)):
        x = case.sample
        q = x.queries[0]
        targets = [int(s.targets[q.position]) for s in group]
        candidates = [int(x.value[q.position - d]) for d in x.candidate_lags]
        meta = {
            "stream": stream,
            "split": x.split,
            "n": x.n_writes,
            "case_id": case.case_id,
            "position": q.position,
            "offset": q.lag,
            "lags": [s.queries[0].lag for s in group],
            "targets": targets,
            "candidate_lags": x.candidate_lags,
            "candidate_values": candidates,
        }
        end = start + len(group)
        if len(group) > 1:
            result = {k: v2._intervention(v[start:end], targets) for k, v in scores.items()}
        else:
            stored = x.value[x.kind == WRITE].tolist()
            result = {
                k: v2._main(v[start], targets[0], candidates, stored) for k, v in scores.items()
            }
            if i in edited:
                key = name if name == "T1" else name + "-off"
                delta = float((scores[key][start].double() - edited[i].double()).abs().max())
                pred = int(edited[i].argmax())
                label = (targets[0] + 1) % 256
                result[key].update(
                    edited_target=label,
                    edited_prediction=pred,
                    edited_correct=int(pred == label),
                    edit_max_abs=delta,
                )
        yield meta, result
        start = end


@torch.inference_mode()
def screen(model, name, streams, path, digests, cells, check):
    """Store metadata once with T0. Every subsequent file joins by ID and exact order."""
    model.eval()
    ids = set()
    with path.open("x") as out:
        for stream, (split, loads) in v2._STREAMS.items():
            counts = Counter()
            cursor = Counter()
            for chunk in _batches(streams[stream], stream, digests[stream], check):
                for meta, result in _rows(model, name, stream, chunk, check):
                    case_id, n = meta["case_id"], meta["n"]
                    if not case_id or case_id in ids:
                        raise ValueError("duplicate or empty history ID")
                    ids.add(case_id)
                    counts[n, meta["offset"]] += 1
                    group = cells[stream, n]
                    if name == "T0":
                        row = {**meta, **result}
                        group.append(row)
                    else:
                        paired = group[cursor[n]]
                        if (
                            any(paired[k] != v for k, v in meta.items())
                            or paired.keys() & result.keys()
                        ):
                            raise ValueError("mismatched or repeated paired observation")
                        paired.update(result)
                        row = {"case_id": case_id, **result}
                    cursor[n] += 1
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
                    if stream in ("seen", "replication") and name != "T0":
                        key = "T1" if name == "T1" else name + "-off"
                        if result[key]["edit_max_abs"] > v2._TOLERANCE:
                            raise ValueError(f"{key} target leakage in {stream} {case_id}")
                out.flush()
            if counts != {(n, d): v2._PER_OFFSET for n in loads for d in OFFSETS[split]}:
                raise ValueError(f"incomplete {stream} screen")
    return {"histories": len(ids), "sha256": file_hash(path)}
