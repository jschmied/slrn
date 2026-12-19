"""CG-K v2 endpoint controls. Keep the validation lock and pilot screening rules."""

from functools import partial

from slrn.cg_k_v2 import NAMESPACE

from .cg_k_controls import _run

DATA_SEED = 62
_COUNT = 1000


def controls(models, folder, check):
    """Score the final T0/T1 pair. The caller verifies returned commitments against the audit."""
    from data.cg_k_v2 import cases

    return _run(
        models,
        folder,
        check,
        partial(cases, check=check),
        _COUNT,
        namespace=NAMESPACE,
        seed=DATA_SEED,
    )
