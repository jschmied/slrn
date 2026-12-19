"""Read-only inputs for the frozen H2-T seen-sweep diagnostic."""

import json
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from slrn import at_h2t_matrix as matrix
from slrn.at_h2t import NAMESPACE, SEED, H2TModel
from slrn.at_h2t_frozen import REPORT_SHA256
from slrn.train import digest

from . import at_h2t, at_shift
from .manifests import Case, check_sample
from .synthetic import LOADS, Sample

_HEAD = "b01c72ab5bf480dea0acd89af74969435360d86f"
_IDENTITIES = {
    "D0-L": ("D0-L", "P1"),
    "D1-L-P1": ("D1-L", "P1"),
    "D1-L-P2": ("D1-L", "P2"),
    "M0": ("M0", "P1"),
}
MODELS = tuple(_IDENTITIES)
_LOADS = (1, 2, 4)
_OFFSETS = (128, 160, 192, 224)
_KEEP = 32
_Check = Callable[[], None]


def _read(path, expected, check):
    check()
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    check()
    return raw


def _receipts(root, check, supplied=None):
    # Re-pin on use so callers cannot substitute a different checkpoint hash.
    report = json.loads(_read(root / "report.json", REPORT_SHA256, check))
    if supplied is not None and supplied != report:
        raise ValueError("report differs from frozen receipt")
    if report["commit"] != _HEAD or report["passed"] is not True:
        raise ValueError("expected the completed H2-T matrix at the frozen commit")
    matrix.verify(report, json.loads((root / "attempt.json").read_bytes()))
    config = report["config"]
    if (
        digest(config) != report["config_sha256"]
        or config["namespace"] != NAMESPACE
        or config["seed"] != SEED
        or any(config["models"][name] != list(pair) for name, pair in _IDENTITIES.items())
    ):
        raise ValueError("invalid frozen configuration")
    registry = json.loads(_read(root / "streams.json", report["manifest_sha256"], check))
    if registry["namespace"] != NAMESPACE:
        raise ValueError("unexpected manifest namespace")
    return report, registry


def verify_root(root: Path, check: _Check) -> dict:
    """Verify the aggregate receipts. Model files are checked on demand."""
    report, _ = _receipts(root, check)
    return report


def load_model(root: Path, report: dict, name: str, check: _Check) -> H2TModel:
    """Load only the final model state from the exact bytes verified here."""
    if name not in MODELS:
        raise ValueError("unsupported diagnostic model")
    report, registry = _receipts(root, check, report)
    record = report["models"][name]
    path = root / name
    training = json.loads(_read(path / "training.json", record["training_sha256"], check))
    family, permutation = _IDENTITIES[name]
    identity = {"namespace": NAMESPACE, "seed": SEED, "family": family, "permutation": permutation}
    binding = dict(
        identity,
        commit=_HEAD,
        config_sha256=report["config_sha256"],
        manifest_sha256=report["manifest_sha256"],
        train_sha256=registry["digests"]["train"],
        attempt_sha256=digest(report["attempt"]),
    )
    final = {
        "binding": binding,
        "updates": matrix.UPDATES,
        "cursor": matrix.UPDATES * 8,
        "positions": matrix.POSITIONS,
    }
    expected = dict(identity, **final, train_sha256=binding["train_sha256"])
    if training != record["training"] or any(training[k] != v for k, v in expected.items()):
        raise ValueError("training record or binding mismatch")

    payload = _read(path / "checkpoint.pt", training["checkpoint_sha256"], check)
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    check()
    if saved["identity"] != ("A-T", f"{NAMESPACE}/{family}", permutation) or any(
        saved[k] != v for k, v in final.items()
    ):
        raise ValueError("checkpoint identity, binding or progress mismatch")

    with torch.device("cpu"):
        model = H2TModel(family, permutation)
    weights = saved["model"]
    if any(w.dtype != torch.float32 or w.device.type != "cpu" for w in weights.values()):
        raise ValueError("expected CPU FP32 weights")
    model.load_state_dict(weights, strict=True)
    if any(not t.isfinite().all() for t in (*model.parameters(), *model.buffers())):
        raise FloatingPointError("nonfinite model state")
    check()
    return model.eval()


def select_cases(root: Path, report: dict, check: _Check) -> list[Case]:
    """Retain the first 32 per diagnostic cell in original stream order."""
    _, registry = _receipts(root, check, report)
    seen = registry["manifests"]["seen"]
    ordered = sha256()
    by_load = {n: sha256() for n in LOADS}
    counts = Counter()
    selected = []
    for case in at_h2t.iter_cases("seen"):
        check()
        if case.source != "seen":
            raise ValueError("unexpected stream")
        # Use the same validated fingerprint for both commitments as at audit.
        key = at_shift._fingerprint(case)
        ordered.update(key)
        sample = case.sample
        n, lag = sample.n_writes, sample.queries[0].lag
        by_load[n].update(key)
        counts[n, lag] += 1
        if n in _LOADS and lag in _OFFSETS and counts[n, lag] <= _KEEP:
            selected.append(case)

    if not ordered.hexdigest() == seen["sha256"] == registry["digests"]["seen"]:
        raise ValueError("ordered seen stream digest mismatch")
    if counts.total() != seen["histories"]:
        raise ValueError("seen history count mismatch")
    for n, hasher in by_load.items():
        offsets = {str(d): counts[n, d] for d in _OFFSETS}
        cell = seen["cells"][f"seen/{n}"]
        if (
            hasher.hexdigest() != cell["sha256"]
            or offsets != cell["offsets"]
            or sum(offsets.values()) != cell["histories"]
            or (n in _LOADS and min(offsets.values()) < _KEEP)
        ):
            raise ValueError(f"invalid or incomplete seen cell for N={n}")
    check()
    return selected


def edit(sample: Sample) -> tuple[torch.Tensor, int | None, bool]:
    """Return a value-only edit. A collision means the selected swap is a no-op."""
    n = sample.n_writes
    if sample.split != "seen" or n not in _LOADS or not sample.candidate_lags:
        raise ValueError("expected a diagnostic seen sample")
    check_sample(sample)
    (query,) = sample.queries
    target = query.write_position
    value = sample.value.clone()
    if n == 1:
        value[target] = (value[target] + 1) % 256
        return value, None, False

    partner = min(d for d in sample.candidate_lags if d != query.lag)
    other = query.position - partner
    value[target], value[other] = sample.value[other], sample.value[target]
    return value, partner, bool(value[target] == value[other])
