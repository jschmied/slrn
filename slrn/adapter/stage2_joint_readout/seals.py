"""Commit L independently from optional work and recover it after worker exit."""

import json
import os
import time
from pathlib import Path

from ..bench import require
from ..stage0 import save, sha


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    require(not path.exists(), "already sealed")
    save(tmp, data)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    require(json.loads(path.read_text()) == data, "seal write drift")
    return sha(path)


def verify(out, files):
    require(
        all(Path(k).name == k and sha(out / k) == pin for k, pin in files.items()), "evidence drift"
    )


def seal_primary(out, report, log, deadline):
    verify(out, report["files"])
    pin = atomic(out / "L-report.json", report)
    seal = {
        "report_sha256": pin,
        "retention": report["retention"],
        "files": report["files"],
        "deadline": deadline,
        "monotonic_s": time.monotonic(),
    }
    digest = atomic(out / "L-seal.json", seal)
    log.event("L-seal", "sealed", sha256=digest)
    require(time.monotonic() <= deadline, "L deadline")
    return digest


def recover(out, deadline):
    seal = json.loads((out / "L-seal.json").read_text())
    digest = sha(out / "L-seal.json")
    # An interrupted optional event can leave a torn final line.
    with (out / "progress.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["phase"] == "L-seal" and event["event"] == "sealed":
                require(
                    event["sha256"] == digest
                    and seal["deadline"] == deadline
                    and deadline - 600 <= seal["monotonic_s"] <= event["monotonic_s"] <= deadline,
                    "invalid L seal time or digest",
                )
                break
        else:
            raise ValueError("uncommitted L seal")
    path = out / "L-report.json"
    require(sha(path) == seal["report_sha256"], "L report drift")
    report = json.loads(path.read_text())
    require(
        report["files"] == seal["files"] and report["retention"] == seal["retention"],
        "L binding drift",
    )
    verify(out, seal["files"])
    return digest, report
