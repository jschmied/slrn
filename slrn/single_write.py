"""Frozen A-K single-write protocol. Keep v1 identities and seed pairs distinct."""

from pathlib import Path

from data.gain_audit import AuditedStreams

from . import gain
from .config import resolve_config
from .model import KEY_MODELS

VERSION = "ak-single-write-v1"
SCREEN = (31, 32)
REPEAT = (41, 42)
PARENTS = {"A0-abs": "A0", "D1-relative": "D1"}
ORIGINALS = (*KEY_MODELS, "D0-unit")
SUMMARY = "single-write-summary.json"
AUDIT = "single-write-audit.json"
PASS = "single-write-pass.json"


def check_seeds(init_seed, data_seed):
    if (
        type(init_seed) is not int
        or type(data_seed) is not int
        or (init_seed, data_seed) not in (SCREEN, REPEAT)
    ):
        raise ValueError("single-write requires init/data seeds 31/32 or 41/42")


def settings(variant, *, init_seed, data_seed, unscaled=False):
    from .single_write_derivation import RECORD_SHA256

    check_seeds(init_seed, data_seed)
    parent = PARENTS.get(variant, variant)
    if parent not in KEY_MODELS:
        raise ValueError("unknown A-K arm")
    # Use the original calibration, including the unit control, verbatim.
    return dict(
        gain.settings(parent, unscaled=unscaled),
        experiment=VERSION,
        init_seed=init_seed,
        data_seed=data_seed,
        derivation_sha256=RECORD_SHA256,
    )


def run_id(label, init_seed, data_seed):
    return f"{label}_{VERSION}_init{init_seed}_data{data_seed}"


class Streams(AuditedStreams):
    """Only open a repeat stream after verifying the preceding paired evidence."""

    def __init__(self, init_seed, data_seed, pass_record: Path | None = None, *, device):
        from . import single_write_derivation
        from .single_write_preflight import check_device
        from .single_write_results import verify_pass

        check_seeds(init_seed, data_seed)
        if (pass_record is not None) != ((init_seed, data_seed) == REPEAT):
            raise ValueError("a 31/32 pass record is required only for the 41/42 repeat")
        record = gain.load_record()
        single_write_derivation.verify()
        self.init_seed = init_seed
        if pass_record is None:
            self.candidates = tuple(PARENTS)
            prior = None
        else:
            self.candidates, prior = verify_pass(pass_record)
        self.preflight = check_device(device, init_seed, data_seed, self.candidates)
        super().__init__(data_seed, screen_audit_sha256=prior)
        receipt = self.receipt()
        if (
            receipt["data_seed"] != data_seed
            or receipt["calibration_input_sha256"] != record["input_sha256"]
        ):
            raise ValueError("wrong audited data seed or calibration digest")

    def config(self, task, variant, permutation, seed):
        if (task, permutation, seed) != ("A-K", "P1", self.init_seed):
            raise ValueError("wrong single-write task, permutation or initialization")
        parent = PARENTS.get(variant, variant)
        cfg = resolve_config(task, parent, permutation, seed, "screening")
        if variant in PARENTS:
            if variant not in self.candidates:
                raise ValueError("candidate ineligible for repeat")
            cfg["variant"] = variant
            cfg["memory"]["readout"] = {
                "A0-abs": "absolute_query_hadamard_then_query_gated",
                "D1-relative": "relative_phase_then_tied_key_hadamard_then_query_gated",
            }[variant]
        return cfg
