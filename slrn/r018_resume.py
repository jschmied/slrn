"""One sealed d22caa2 prefix. Never create or replace an exposure."""

import fcntl
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path

from . import frozen_study as fs
from . import r018_data as d
from .frozen_study import check

MANIFEST = "formal-prefix-SHA256SUMS"
PIN = "fd28db6243bc7dbf3f2f7d04cd6220e2429ce2ca6bd6988d2923b6ec64608892"
PREVIOUS = {
    "r018.py": "0c8ce11e01f49c4b46b5effaa5f82a14bb3a3b5d45e4ea27921b42a21acbfa88",
    "r018_data.py": "2fd4e58afff3e5496373b04d54cdddca323f3689f2e153a8a66fc9b4fb0e0d2a",
    "r018_score.py": "80673242c0d2c90bdbc9941433d403e681d6ccbeef19dea28aa317f4615e4512",
    "plan": "789242fcf4136bb7656abbb48e7a2a25c77ef1f6171709e2432bbc51532e752d",
}
DRAWS = (("train", d.TRAIN, "17:27"), ("eval", d.EVAL, "17:34"))
SEALED = ("train", "shared", "B-fit", "C-fit", "audit")
FILES = {
    "progress.jsonl",
    "resamples.npz",
    "train-exposure.json",
    "eval-exposure.json",
    "eval.json",
    "text.json",
    "seal.json",
    *(k + ".json" for k in SEALED),
    *(k + suffix for k in "BC" for suffix in ("-bridge.safetensors", "-eval.json")),
}


def verify(root, source, *, archive=False):
    """Match the original relative names, including the formerly unhashed progress log."""
    base = root if archive else root.parent
    if not archive:
        check(
            root.name == "formal.json.evidence"
            and not root.is_symlink()
            and {p.name for p in root.iterdir()} == FILES,
            "unexpected prefix contents",
        )
    manifest = base / MANIFEST
    check(not manifest.is_symlink() and manifest.is_file(), "missing manifest")
    data = manifest.read_bytes()
    check(sha256(data).hexdigest() == PIN, "prefix manifest")
    paths = {"formal.json": base / "formal.json"}
    paths.update({"formal.json.evidence/" + name: root / name for name in FILES})
    hashes = {}
    for line in data.decode("ascii").splitlines():
        h, sep, key = line.partition("  ")
        check(sep and key in paths, "prefix path")
        path = paths.pop(key)
        check(path.is_file() and not path.is_symlink() and fs.sha(path) == h, "prefix file " + key)
        hashes[path.name] = h
    check(not paths, "incomplete manifest")
    del hashes["formal.json"], hashes["progress.jsonl"]
    old = json.loads((base / "formal.json").read_bytes())
    original = {k: v for k, v in source.items() if k != "r018_resume.py"} | PREVIOUS
    check(
        old["source"] == original
        and old["files"] == hashes
        and old["smoke"] is False
        and old["complete"] is False
        and old["decision"] == "UNRESOLVED"
        and old["stage"] == "evaluate-C",
        "wrong formal prefix",
    )
    seal = json.loads((root / "seal.json").read_bytes())
    check(seal == {k: hashes[k + ".json"] for k in SEALED}, "original seal")
    for phase, seed, _ in DRAWS:
        rec = json.loads((root / f"{phase}-exposure.json").read_bytes())
        check(
            rec["source_sha256"] == original["r018.py"]
            and rec["helper_sha256"] == original["guard"]
            and rec["study"] == "R-018 " + phase
            and rec["mode"] == "formal"
            and rec["seed"] == seed,
            "original exposure",
        )
    return old


def check_rows(root, old, rows):
    for phase, seed, stamp in DRAWS:
        matches = [line for line in rows if re.search(rf"\b{seed}\b", line)]
        path = root / f"{phase}-exposure.json"
        expected = (
            f"- 2027-01-01 {stamp} {seed} DRAWN once by R-018 {phase} "
            f"({PREVIOUS['r018.py'][:16]}) -> {path}"
        )
        check(
            matches
            and matches[-1] == expected
            and sha256("\n".join(matches[:-1]).encode()).hexdigest()
            == old["reservations"][str(seed)],
            "changed reservation or DRAWN entry " + str(seed),
        )


def receipt(root, old, ledger):
    with ledger.open("r") as log:
        fcntl.flock(log, fcntl.LOCK_SH)
        rows = [
            line
            for line in log.read().splitlines()
            if any(re.search(rf"\b{seed}\b", line) for _, seed, _ in DRAWS)
        ]
    check_rows(root, old, rows)
    return {"manifest": PIN, "original": str(root), "rows": rows}


def copy_prefix(original, root):
    for name in FILES:
        shutil.copyfile(original / name, root / name)
    for name in ("formal.json", MANIFEST):
        shutil.copyfile(original.parent / name, root / name)


def archived(root, info):
    proof = info["resume"]
    old = verify(root, info["source"], archive=True)
    check(proof["manifest"] == PIN and not info["smoke"], "resume receipt")
    check_rows(Path(proof["original"]), old, proof["rows"])
    for key in (
        "smoke_hash",
        "smoke_elapsed",
        "micro",
        "libraries",
        "python",
        "state",
        "buffers",
        "recon",
        "book_hashes",
        "tokenizer",
        "reservations",
    ):
        check(info[key] == old[key], "resume drift " + key)
    return old
