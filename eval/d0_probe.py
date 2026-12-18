"""Fixed A-K ridge probe on the two native target-only first-query reads."""

from hashlib import sha256
from itertools import batched

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from data.manifests import Case, fingerprint
from slrn.model import ToyModel

PENALTY = 0.001
CLASSES = 256


def _reads(model, batch):
    """Only the target impulse and subsequent transitions reach either A-K read."""
    samples = [case.sample for case in batch]
    queries = [s.queries[0] for s in samples]
    device = model.key.weight.device
    fields = torch.stack(
        [
            torch.stack((s.key[q.write_position], s.value[q.write_position], s.key[q.position]))
            for s, q in zip(samples, queries, strict=True)
        ]
    ).to(device)
    key, value, query = model.key(fields[:, 0]), model.value(fields[:, 1]), model.key(fields[:, 2])
    write = torch.ones(len(batch), device=device, dtype=torch.bool)
    ell = key.new_zeros(len(batch), 3)
    lag = torch.zeros_like(fields[:, 0])
    steps = [q.position - q.write_position for q in queries]
    ages = torch.tensor(steps, device=device)
    reads = []
    for block in model.blocks:
        memory = block.memory
        state = memory.write(key, value, write)
        # Match the FP32 scan's rounding at every tick. M0's transition is identity.
        if model.variant != "M0":
            remaining = ages.view(-1, *([1] * len(memory.state_shape)))
            for t in range(max(steps)):
                state = torch.where(remaining > t, memory.advance(state), state)
        read = memory.read(state, query, ell, lag)
        if model.variant == "D0":
            read = read * block.read_gain
        reads.append(read)
    return torch.cat(reads, dim=1).cpu()


def _ridge(features, labels, classes):
    """Centering both matrices leaves the intercept unpenalized."""
    x = features.double()
    center = x.mean(0)
    x = x - center
    rms = x.square().mean().sqrt()
    if not rms.isfinite() or rms < 1e-8:
        raise ValueError(f"invalid pooled fit RMS: {float(rms)}")
    x /= rms
    y = one_hot(labels, classes).double()
    intercept = y.mean(0)
    gram = x.T @ x
    # The objective averages row errors, so the unnormalized Gram needs n * lambda.
    gram.diagonal().add_(len(x) * PENALTY)
    weights = torch.linalg.solve(gram, x.T @ (y - intercept))
    if not weights.isfinite().all():
        raise FloatingPointError("nonfinite ridge coefficients")
    return center, rms, weights, intercept


def _digest(*tensors):
    """Hash little-endian, row-major bytes in argument order."""
    digest = sha256()
    for tensor in tensors:
        array = tensor.numpy()
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return digest.hexdigest()


def _check_rows(features, labels, stage, cases=None):
    if (
        not features.is_cpu
        or features.dtype != torch.float32
        or features.shape != (labels.numel(), 512)
        or not labels.is_cpu
        or labels.dtype != torch.long
        or labels.shape != (len(features),)
        or not len(features)
    ):
        raise ValueError(f"expected {stage} CPU FP32 [n,512] reads and int64 [n] labels")
    invalid = ~features.isfinite().all(1) | (labels < 0) | (labels >= CLASSES)
    if invalid.any():
        i = int(invalid.nonzero()[0, 0])
        row = i if cases is None else cases[i].case_id
        raise ValueError(f"invalid {stage} reads or label at {row}")


@torch.inference_mode()
def fit_probe(
    model: ToyModel,
    fit_cases: list[Case],
    eval_features: Tensor,
    eval_labels: Tensor,
    batch_size: int,
) -> tuple[list[int], dict]:
    """Use caller-verified ordered splits. Return evaluation hits in input order."""
    if (
        model.training
        or model.task != "A-K"
        or model.permutation != "P1"
        or model.variant not in ("D0", "M0", "M0-d")
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("expected an FP32 eval-mode A-K P1 D0, M0 or M0-d model")
    if not fit_cases or batch_size < 1:
        raise ValueError("expected fit cases and a positive batch size")
    _check_rows(eval_features, eval_labels, "eval")
    device = model.key.weight.device
    if device.type == "cuda" and (
        torch.backends.cuda.matmul.allow_tf32 or not torch.are_deterministic_algorithms_enabled()
    ):
        raise ValueError("probe requires deterministic CUDA with TF32 disabled")
    with torch.autocast(device.type, enabled=False):
        features = torch.cat([_reads(model, batch) for batch in batched(fit_cases, batch_size)])
    labels = torch.stack([c.sample.targets[c.sample.queries[0].position] for c in fit_cases])
    _check_rows(features, labels, "fit", fit_cases)
    center, rms, weights, intercept = _ridge(features, labels, CLASSES)

    def hits(rows, targets):
        scores = ((rows.double() - center) / rms) @ weights + intercept
        if not scores.isfinite().all():
            raise FloatingPointError("nonfinite ridge scores")
        # Columns are in token ID order. argmax returns the first maximum.
        return (scores.argmax(1) == targets).long()

    correct = hits(eval_features, eval_labels).tolist()
    return correct, {
        "variant": model.variant,
        "batch_size": batch_size,
        "fit_rows": len(features),
        "eval_rows": len(correct),
        "fit_label_counts": labels.bincount(minlength=CLASSES).tolist(),
        "ridge_penalty": PENALTY,
        "pooled_rms": float(rms),
        "fit_sha256": sha256(b"".join(map(fingerprint, fit_cases))).hexdigest(),
        "fit_features_sha256": _digest(features),
        "eval_features_sha256": _digest(eval_features),
        "coefficients_sha256": _digest(weights, intercept),
        "fit_hits": int(hits(features, labels).sum()),
        "eval_hits": sum(correct),
        "accuracy": sum(correct) / len(correct),
    }
