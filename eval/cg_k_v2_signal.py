"""CG-K v2 first-query diagnostics for the 245 and 1,220 checkpoints."""

from pathlib import Path

from slrn.cg_k_v2 import ARMS, NAMESPACE

from . import cg_k_signal as _shared

_ARMS = ARMS[:4]
_PRIMARY = ("C2-0", "Q4-0")


def _select(source, check):
    """Keep the first 128 histories in each of the six validation cells."""
    return _shared._select(source, check)


def measure(model, selected, path: Path, check) -> dict:
    """Write signal.jsonl exclusively in this arm's fresh milestone directory."""
    return _shared._measure(model, selected, path, check, _ARMS, NAMESPACE)


def decide(summaries) -> dict:
    """Stop only if C2-0 and Q4-0 are both weak against paired M0 at unity."""
    if set(summaries) != set(_ARMS):
        raise ValueError("expected exactly four memory summaries")
    return _shared._decide(summaries, _ARMS, _PRIMARY)
