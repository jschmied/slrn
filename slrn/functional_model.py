"""Use the shared comparison architectures unchanged under a distinct study identity."""

from .cg_k import _noop
from .shared_model import SharedModel

NAMESPACE = "ak-functional-21-22-v1"


class FunctionalModel(SharedModel):
    def __init__(self, name, *, check=_noop):
        super().__init__(name, check=check)
        self.variant = f"{NAMESPACE}/{name}"
