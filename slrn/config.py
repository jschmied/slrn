"""Resolve a v0.11 selector to the full frozen pilot configuration."""

from importlib.resources import files
from pathlib import Path

import yaml

from .model import configurations


def _validate(supplied, fixed, path=""):
    for name, value in supplied.items():
        key = f"{path}{name}"
        if name not in fixed or type(value) is not type(fixed[name]):
            raise ValueError(f"unknown or incorrectly typed field {key}")
        if isinstance(value, dict):
            _validate(value, fixed[name], key + ".")
        elif value != fixed[name]:
            raise ValueError(f"{key} conflicts with the v0.11 configuration")


def resolve_config(task, variant, permutation, seed, phase):
    if (variant, permutation) not in configurations(task, phase=phase):
        raise ValueError("configuration outside the requested v0.11 phase")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("invalid seed")
    cfg = yaml.safe_load(files("slrn").joinpath("defaults.yaml").read_text())
    cfg.update(phase=phase, task=task, variant=variant, permutation=permutation, seed=seed)
    if task == "A-T":
        cfg["data"]["queries_per_sequence_max"] = 1
    m = cfg["memory"]
    if variant == "T0":
        m["window"] = None
    if not variant.startswith("D1"):
        m["phase"] = "zero"
    if permutation == "P2":
        m["frequency_permutation_seed"] = m["time_phase_permutation_seeds"][1]
    if variant.endswith("-L"):
        m.update(public_lag_alignment=True, lag_decoder="shared_ridge_rule")
    if variant == "A0":
        m["vector_write"] = "separable_additive"
    if variant == "M0-d":
        m["matrix_decay"] = "matched_mode_rows"
    if variant.startswith("M"):
        m.update(readout="normalized_key_matrix_product", decay=m["matrix_decay"])
    if variant.startswith("T"):
        m.update(readout="none", decay="none")
    if variant == "L16-L":
        m.update(decay="legendre_zoh")
    return cfg


def load_config(path, *, variant=None, permutation=None, seed=None, phase=None):
    """Allow explicit frozen fields in YAML. Recompute dependent settings on override."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or not {"task", "variant", "seed"} <= raw.keys():
        raise ValueError("expected task, variant and seed")
    task = raw["task"]
    base = resolve_config(
        task,
        raw["variant"],
        raw.get("permutation", "P1"),
        raw["seed"],
        raw.get("phase", "screening"),
    )
    _validate(raw, base)
    if permutation is None:
        permutation = (
            "P1" if variant is not None and variant != base["variant"] else base["permutation"]
        )
    return resolve_config(
        task,
        base["variant"] if variant is None else variant,
        permutation,
        base["seed"] if seed is None else seed,
        base["phase"] if phase is None else phase,
    )
