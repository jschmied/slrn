"""Disposable probes only. The three historical arms never receive a new fit."""

from pathlib import Path

from .cg_k_preflight import _Probe
from .functional_model import NAMESPACE, FunctionalModel
from .shared_preflight import _run_probe


def preflight(root, check):
    check()
    if not Path(root).is_dir():
        raise NotADirectoryError(root)
    probe = _Probe(
        model=FunctionalModel,
        namespace="ak-functional-21-22-v1",
        arms=("S32", "M0", "T0", "T1"),
        init_seed=21,
        data_seed=22,
        milestones=(977,),
        max_positions=4_083_712,
    )
    return _run_probe(probe, NAMESPACE, 1, check)
