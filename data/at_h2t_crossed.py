"""Reproduce the two committed sweeps and the frozen T0 positive control."""

import hashlib
import json
from collections import Counter
from io import BytesIO

import torch

from data import at_h2t, at_shift
from data import at_h2t_frozen as frozen
from data.synthetic import LOADS, OFFSETS
from slrn.at_h2t import NAMESPACE, SEED, H2TModel
from slrn.at_h2t_matrix import POSITIONS, UPDATES
from slrn.train import digest


def cases(stream, registry, check):
    if stream not in ("near", "seen"):
        raise ValueError("unapproved stream")
    manifest = registry["manifests"][stream]
    ordered = hashlib.sha256()
    by_load = {n: hashlib.sha256() for n in LOADS}
    counts = Counter()
    selected = []
    ids = set()
    for c in at_h2t.iter_cases(stream):
        check()
        if c.source != stream or not c.case_id or c.case_id in ids:
            raise ValueError("invalid or duplicate case")
        ids.add(c.case_id)
        key = at_shift._fingerprint(c)
        n = c.sample.n_writes
        counts[n, c.sample.queries[0].lag] += 1
        ordered.update(key)
        by_load[n].update(key)
        if stream == "near" or n == 2:
            selected.append(c)
    if not (
        ordered.hexdigest() == registry["digests"][stream] == manifest["sha256"]
        and len(ids) == manifest["histories"] == 8000
    ):
        raise ValueError("sweep commitment mismatch")
    for n, h in by_load.items():
        cell = manifest["cells"][f"{stream}/{n}"]
        offsets = {str(d): counts[n, d] for d in OFFSETS[stream]}
        if (
            cell["sha256"] != h.hexdigest()
            or cell["histories"] != 1000
            or cell["offsets"] != offsets
            or set(offsets.values()) != {250}
        ):
            raise ValueError("sweep cell mismatch")
    return selected


def load_t0(root, receipt, check):
    report, registry = frozen._receipts(root, check, receipt)
    if report["config"]["models"]["T0"] != ["T0", "P1"]:
        raise ValueError("unexpected T0 configuration")
    record = report["models"]["T0"]
    path = root / "T0"
    training = json.loads(frozen._read(path / "training.json", record["training_sha256"], check))
    identity = {"namespace": NAMESPACE, "seed": SEED, "family": "T0", "permutation": "P1"}
    binding = {
        **identity,
        "commit": report["commit"],
        "config_sha256": report["config_sha256"],
        "manifest_sha256": report["manifest_sha256"],
        "train_sha256": registry["digests"]["train"],
        "attempt_sha256": digest(report["attempt"]),
    }
    final = {"binding": binding, "updates": UPDATES, "cursor": UPDATES * 8, "positions": POSITIONS}
    expected = {**identity, **final, "train_sha256": binding["train_sha256"]}
    if training != record["training"] or any(training[k] != v for k, v in expected.items()):
        raise ValueError("T0 training or binding mismatch")
    raw = frozen._read(path / "checkpoint.pt", training["checkpoint_sha256"], check)
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if saved["identity"] != ("A-T", f"{NAMESPACE}/T0", "P1") or any(
        saved[k] != v for k, v in final.items()
    ):
        raise ValueError("T0 checkpoint identity or progress mismatch")
    with torch.device("cpu"):
        model = H2TModel("T0", "P1")
    if any(w.dtype != torch.float32 or w.device.type != "cpu" for w in saved["model"].values()):
        raise ValueError("expected FP32 T0 weights")
    model.load_state_dict(saved["model"], strict=True)
    if not all(t.isfinite().all() for t in (*model.parameters(), *model.buffers())):
        raise FloatingPointError("nonfinite T0")
    check()
    return model.eval()
