"""Verify the frozen lanes evidence before interpreting any final logits."""

import hashlib

import numpy as np

from . import lanes_run
from .c4_run import read
from .deltaproduct import REFERENCES
from .track_b_run import sha

REPORTS = {
    836300: "cafb81fc2aa67fd58f4dedd32ce13b13c66afde43bf32a2322532cfae1cd34d6",
    836400: "8b36a9333ad690b301e5d5e68db4d351929413e34ef999e497e8ebe529ca9d18",
    837300: "3fb679185b356d5e78f2a2dccb1e7ab2da2a79551eb845bad60067fc0f380cd5",
    837400: "e674cc606afd0c60d80ff2505e54aae202a48b1bd9c4010175aca1f5973325dd",
}


def source(root, plan, manifest):
    seed = plan["seed"]
    if root is None:
        raise ValueError(f"{seed} requires --lanes-root")
    path = root / f"{plan['task']}-{plan['rep']}"
    if (path / "interrupted.json").exists() or sha(path / "report.json") != REPORTS[seed]:
        raise ValueError(f"{seed} original report seal")
    report = read(path / "report.json")
    files = report["files"]
    if (
        any(report[k] != plan[k] for k in ("mode", "task", "rep"))
        or sha(path / "plan.json") != files["plan.json"]
    ):
        raise ValueError(f"{seed} original plan seal")
    receipt = read(path / "plan.json")
    lanes_run.check_plan(receipt, plan)
    if receipt["manifest"] != manifest:
        raise ValueError(f"{seed} original lanes manifest")
    return path, files


def payloads(old, new, classes):
    for a in (old, new):
        if a.shape != (6912, classes) or a.dtype.str != "<f4" or not np.isfinite(a).all():
            raise ValueError("invalid logit shape, dtype or value")
    bits = old.view("<u4") != new.view("<u4")
    if bits.any():
        i, j = np.argwhere(bits)[0]
        delta = abs(old.astype(np.float64) - new).max()
        raise ValueError(
            f"{bits.sum()} differing scalars, first row {i} class {j}, "
            f"{old.view('<u4')[i, j]:08x} vs {new.view('<u4')[i, j]:08x}, max absolute difference {delta}"
        )
    return {
        key: hashlib.sha256(a.tobytes(order="C")).hexdigest()
        for key, a in (("original", old), ("refit", new))
    }


def check(root, out, plan, manifest):
    seed = plan["seed"]
    path, files = source(root, plan, manifest)
    checked = {}
    errors = []
    keys = list(map(str, plan["lengths"]))
    for arm in REFERENCES:
        for law in plan["laws"]:
            name = f"{arm}-{law}-test.npz"
            try:
                if sha(path / name) != files[name]:
                    raise ValueError("original test file seal")
                with (
                    np.load(path / name, allow_pickle=False) as old,
                    np.load(out / name, allow_pickle=False) as new,
                ):
                    if any(sorted(a.files) != sorted(keys) for a in (old, new)):
                        raise ValueError(f"length keys {old.files} vs {new.files}")
                    for n in keys:
                        try:
                            checked[f"{arm}-{law}-{n}"] = payloads(old[n], new[n], plan["classes"])
                        except ValueError as exc:
                            errors.append(f"{seed} {arm} {law} L={n} {exc}")
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f"{seed} {arm} {law} {exc}")
    if errors or len(checked) != 54:
        raise ValueError("lanes determinism failure " + str(errors))
    return {"report_sha256": REPORTS[seed], "matches": checked}
