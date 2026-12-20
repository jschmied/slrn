"""An ordered, immutable A-K sweep. No model or device imports in the parent."""

import json
import math
import re
from dataclasses import asdict, dataclass, replace

from . import aspect_run, functional_run

NAMESPACE = "ak-sweep-v1"
SPECTRAL = ("d0_l2", "d0_pair")


@dataclass(frozen=True)
class Spec:
    name: str
    family: str
    seed: int = 21
    updates: int = 977
    key_dim: int = 16
    value_dim: int = 16
    beta: float | None = None
    alpha: float | None = None
    reference: str = "M0"
    calibrated: bool = False

    @property
    def state_bytes(self):
        return 4 * self.key_dim * self.value_dim

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not re.fullmatch(r"[a-zA-SU-Z](?:[a-zA-Z0-9._-]{0,62}[a-zA-Z0-9])?", self.name)
            or self.name in {"C2-theta", "Q4-0", "Q4-theta", "R4-0"}
            or self.family not in ("matrix", "delta", *SPECTRAL)
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or type(self.updates) is not int
            or self.updates not in (977, 1954)
            or type(self.key_dim) is not int
            or type(self.value_dim) is not int
            or self.key_dim <= 0
            or (not isinstance(self, CapacitySpec) and self.state_bytes not in (1024, 2048))
            or (self.family in SPECTRAL and (self.key_dim, self.value_dim) != (16, 16))
            or (
                self.family == "delta"
                and not isinstance(self, CapacitySpec)
                and (self.key_dim, self.value_dim) not in ((16, 16), (32, 16))
            )
            or not isinstance(self.reference, str)
            or type(self.calibrated) is not bool
            or (self.calibrated and self.family == "matrix")
        ):
            raise ValueError(f"invalid variant {self.name!r}")
        for value in (self.beta, self.alpha):
            if value is not None and (
                self.family != "delta"
                or type(value) is not float
                or not math.isfinite(value)
                or not 0 < value < 1
            ):
                raise ValueError("invalid initial gate")


@dataclass(frozen=True)
class CapacitySpec(Spec):
    """Separate from JSON-loaded sweeps and the archived wide protocol."""

    def __post_init__(self):
        super().__post_init__()
        if (
            (self.key_dim, self.value_dim, self.updates) != (64, 16, 977)
            or self.family not in ("matrix", "delta")
            or self.alpha is not None
            or (self.family == "delta") != self.calibrated
            or (self.calibrated and self.beta != 0.1)
        ):
            raise ValueError("invalid capacity shape or write rule")


@dataclass(frozen=True)
class HalfSpec(Spec):
    """Keep the original wide manifests byte-stable. Only B binds this extra field."""

    prediction_scale: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if self.family != "delta" or self.prediction_scale != 0.5:
            raise ValueError("half subtraction requires a delta arm at 0.5")


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate config key")
    return dict(items)


def score_specs(specs):
    # The long arm is paired against its own 977 snapshot as well as archived M0.
    arms = []
    for s in specs:
        if s.updates == 1954:
            half = replace(s, name=s.name + "-0977", updates=977)
            arms.extend((replace(s, reference=half.name), half))
        else:
            arms.append(s)
    return tuple(arms)


def load(path, *, prior_specs=()):
    if path.is_symlink() or not path.is_file():
        raise ValueError("need a regular config file")
    rows = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty variant list")
    try:
        specs = tuple(Spec(**row) for row in rows)
    except TypeError as exc:
        raise ValueError("invalid sweep entry") from exc
    scored = score_specs(specs)
    archives = set(aspect_run.ARMS) | {s.name for s in prior_specs}
    known = archives | {s.name for s in scored}
    used = {name.casefold() for name in archives}
    used.update(("attempt.json", "report.json", "candidate.json", "interrupted.json", "report.tmp"))
    for spec in scored:
        if (
            spec.name.casefold() in used
            or "_vs_" in spec.name
            or spec.reference == spec.name
            or spec.reference not in known
        ):
            raise ValueError("duplicate or reserved name, self-pair or missing reference")
        used.add(spec.name.casefold())
    return specs


def manifest(specs):
    return [asdict(spec) for spec in specs]


def fingerprint(specs):
    return functional_run._digest(manifest(specs))


def limits(specs, *, reused=()):
    n = len(specs)
    calibrated = {s.name for s in specs if s.calibrated or s.family in SPECTRAL}
    if not set(reused) <= calibrated:
        raise ValueError("unexpected prior calibration")
    calibrations = len(calibrated.difference(reused))
    return {
        "preflight": (max(900, 180 * n), 300, n * 20480 + calibrations * 3 * 64 * 512),
        "fit": (max(2400, 600 * n), 900, sum(s.updates for s in specs) * 4096),
        "screen": (max(3600, 600 * n), 1200, 0),
    }
