"""Immutable contract for the approved A-K read-gain screen."""

import json
from hashlib import sha256
from pathlib import Path

from .calibrate_gain import INIT_SEED, VERSION, fp32_bits

DATA_SEED = 12
COUNT = 1000
RECORD = Path(__file__).with_name(f"{VERSION}.json")
RECORD_SHA256 = "e32ef77cb20a3fdb0e3dc0fd1c1423337ea51973a81ac46c9ab374cce83266da"
SPECTRAL = ("A0", "D0", "D1")


def load_record():
    raw = RECORD.read_bytes()
    if sha256(raw).hexdigest() != RECORD_SHA256:
        raise ValueError("A-K calibration record mismatch")
    record = json.loads(raw)
    if record["version"] != VERSION or record["fp32_bits"] != [
        fp32_bits(x) for x in record["gains"]
    ]:
        raise ValueError("wrong calibration version or gain bits")
    return record


def settings(variant, *, unscaled=False):
    if unscaled and variant != "D0":
        raise ValueError("only D0 has an unscaled comparison")
    record = load_record()
    gains = None
    if variant in SPECTRAL:
        gains = [1.0, 1.0] if unscaled else record["gains"]
    return {
        "experiment": VERSION,
        "data_seed": DATA_SEED,
        "init_seed": INIT_SEED,
        "calibration_sha256": RECORD_SHA256,
        "read_gains": gains,
        "gain_bits": [fp32_bits(g) for g in gains] if gains else None,
        "gain_static_bytes": 8 if gains else 0,
        "unscaled": unscaled,
    }


def install(model, options):
    if options["read_gains"]:
        model.set_read_gains(tuple(options["read_gains"]), options["calibration_sha256"])
    check(model, options)


def check(model, options):
    buffers = [b.read_gain for b in model.blocks if hasattr(b, "read_gain")]
    if sum(t.nbytes for t in buffers) != options["gain_static_bytes"] or [
        fp32_bits(t.item()) for t in buffers
    ] != (options["gain_bits"] or []):
        raise ValueError("unexpected A-K gain buffers")
    if buffers and model.read_gain_record_sha256 != RECORD_SHA256:
        raise ValueError("unexpected A-K gain record")
