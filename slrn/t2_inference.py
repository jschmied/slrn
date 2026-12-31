"""Default GB10 receipt and public inference entry point for new runners."""

from . import _t2_engine as _engine

# The replay imports these names here. Keep the validated implementation in
# _t2_engine.py byte-identical to 484f793 so the receipt checks its real digest.
from ._t2_engine import (
    ARCHIVE,
    BATCHES,
    DEPTHS,
    DIGEST,
    SCHEMA,
    _Runner,
    _Structured,
    accepted,
    cell_pass,
    grid_pass,
    identity,
)

__all__ = [
    "ARCHIVE",
    "BATCHES",
    "DEPTHS",
    "DIGEST",
    "RECEIPT",
    "RECEIPT_SHA256",
    "SCHEMA",
    "_Runner",
    "_Structured",
    "accepted",
    "cell_pass",
    "grid_pass",
    "identity",
    "load_runner",
]

RECEIPT = ARCHIVE.parents[1] / "t2-replay-2026-12-31" / "receipt.json"
RECEIPT_SHA256 = "38190651dd8974d1677eadb425889693febf73ca894e3a460bc8a4ef5f8731d4"


def load_runner(task, checkpoint, device, *, receipt=RECEIPT, receipt_sha256=RECEIPT_SHA256):
    """Use the archived replay by default. Pass receipt=None to force native."""
    return _engine.load_runner(
        task, checkpoint, device, receipt=receipt, receipt_sha256=receipt_sha256
    )
