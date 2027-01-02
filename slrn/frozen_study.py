"""Shared preflight and output handling for frozen follow-ups. No CLI seed overrides."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--exposure-log", type=Path)
    return vars(p.parse_args())


def start(out, smoke, exposure_log, *, study, source, smoke_seed, formal_seed):
    check(not out.exists() and out.parent.is_dir(), "need new output in existing directory")
    info = {
        "study": study,
        "complete": False,
        "mode": "smoke" if smoke else "formal",
        "seed": smoke_seed if smoke else formal_seed,
        "source_sha256": sha(source),
        "helper_sha256": sha(__file__),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    if smoke:
        check(exposure_log is None, "smoke cannot consume a reservation")
        out.touch(exist_ok=False)
    else:
        check(isinstance(formal_seed, int) and formal_seed != smoke_seed, "no formal seed pinned")
        check(exposure_log is not None and exposure_log.is_file(), "exposure ledger required")
        with exposure_log.open("r+") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            rows = [s for s in log if re.search(rf"\b{formal_seed}\b", s)]
            check(any(re.search(r"\bRESERVED\b", s) for s in rows), "no reservation")
            check(not any(re.search(r"\bDRAWN\b", s) for s in rows), "already drawn")
            out.touch(exist_ok=False)
            log.seek(0, 2)
            log.write(
                f"\n- {time.strftime('%Y-%m-%d %H:%M')} {formal_seed} DRAWN once "
                f"by {study} ({info['source_sha256'][:16]}) -> {out}\n"
            )
            log.flush()
            os.fsync(log.fileno())
    save(out, info)
    return info


def save(out, report):
    text = json.dumps(report, allow_nan=False, sort_keys=True, indent=1)
    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False) as tmp:
        tmp.write(text + "\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, out)


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        x = np.ascontiguousarray(x)
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()
