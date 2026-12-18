"""Immutable contract for the approved A-K read-gain screen."""

import json
from hashlib import sha256
from pathlib import Path

from .calibrate_gain import INIT_SEED, VERSION, fp32_bits

DATA_SEED = 12
ORIGINAL = (INIT_SEED, DATA_SEED)
REPLICATION = (21, 22)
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


def check_seeds(init_seed, data_seed):
    if (
        type(init_seed) is not int
        or type(data_seed) is not int
        or (init_seed, data_seed) not in (ORIGINAL, REPLICATION)
    ):
        raise ValueError("A-K gain requires init/data seeds 11/12 or 21/22")


def settings(variant, *, unscaled=False, init_seed=INIT_SEED, data_seed=DATA_SEED):
    check_seeds(init_seed, data_seed)
    if unscaled and variant != "D0":
        raise ValueError("only D0 has an unscaled comparison")
    record = load_record()
    gains = None
    if variant in SPECTRAL:
        gains = [1.0, 1.0] if unscaled else record["gains"]
    return {
        "experiment": VERSION,
        "data_seed": data_seed,
        "init_seed": init_seed,
        "calibration_sha256": RECORD_SHA256,
        "read_gains": gains,
        "gain_bits": [fp32_bits(g) for g in gains] if gains else None,
        "gain_static_bytes": 8 if gains else 0,
        "unscaled": unscaled,
    }


def install(model, options):
    if "derivation_sha256" in options:
        from .single_write_derivation import RECORD_SHA256 as expected

        if options["derivation_sha256"] != expected:
            raise ValueError("unexpected A-K derivation record")
        model.derivation_sha256 = expected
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
