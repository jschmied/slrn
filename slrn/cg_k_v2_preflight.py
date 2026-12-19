"""Disposable CG-K v2 fixtures. Reserve five full update equivalents per arm."""

from .cg_k_preflight import _preflight, _Probe
from .cg_k_v2 import ARMS, NAMESPACE, CGModel


def preflight(root, check):
    """Run the shared parity, budget and exact resume checks on all six arms."""
    probe = _Probe(
        model=CGModel,
        namespace=NAMESPACE,
        arms=("C2-0", "Q4-0", "D0", "M0", "T0", "T1"),
        init_seed=61,
        data_seed=62,
        milestones=(245, 971, 1220),
        max_positions=30_105_600,
    )
    return _preflight(root, check, ARMS, probe)
