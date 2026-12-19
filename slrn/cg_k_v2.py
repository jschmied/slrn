"""CG-K v2 models. Seed the caller's torch RNG with 61 before each arm."""

from .cg_k import CGModel as _CGModel
from .cg_k import Check, _noop

NAMESPACE = "cg-k-v2"
ARMS = ("C2-0", "Q4-0", "D0", "M0", "T0", "T1")


class CGModel(_CGModel):
    """Use the native CG-K implementation with the v2 arm set and identity."""

    def __init__(self, name: str, *, check: Check = _noop):
        if name not in ARMS:
            raise ValueError(name)
        super().__init__(name, check=check)
        self.variant = f"{NAMESPACE}/{name}"
