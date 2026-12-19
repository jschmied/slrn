"""Fixed seed-13 H2-T histories and prefit CPU commitments."""

from collections.abc import Callable, Iterator

from slrn.at_h2t import NAMESPACE, SEED

from . import at_shift as shift
from .manifests import Case
from .synthetic import LOADS

_TRAIN = 977 * 8
update_digest = shift.update_digest


def _recipe(stream):
    # Reuse the closed v2 grid and phase checks. H2-T has only one train length.
    recipe = shift._recipe(stream, _TRAIN) if stream == "train" else shift._recipe(stream)
    return dict(recipe, namespace=NAMESPACE, seed=SEED)


def iter_cases(stream: str) -> Iterator[Case]:
    """Regenerate one complete stream in the order committed by audit_streams."""
    return shift._cases(_recipe(stream))


def _prior_domains(check_budget):
    """Reserve native and shifted mixed IDs and seeds using only their derivations."""
    used = shift._old_domains(check_budget)
    for namespace, seed in (("at-shift-v1", 11), (shift.SHIFT_ID, shift.SEED)):
        for stream in ("train", "validation"):
            recipe = dict(shift._recipe(stream), namespace=namespace, seed=seed)
            for i, n, split, _ in shift._schedule(recipe, used):
                if i % 1024 == 0:
                    check_budget()
                case_id = shift._domain(used, recipe, "case", n, split, i)
                # Mixed streams never redraw candidate collisions.
                shift._domain(used, recipe, "history", case_id, 0)
    return used


def _audit(recipes, used, check_budget, retain, *, draw=None):
    prefixes = set()
    repeats = {str(n): 0 for n in LOADS}
    records = {}
    saved = {}
    for recipe in recipes:
        name = recipe["stream"]
        cases = shift._cases(recipe, used, draw=draw, check_budget=check_budget)
        rows = [] if retain is not None else None
        records[name] = shift._audit_stream(recipe, cases, prefixes, repeats, retain=rows)
        if rows is not None:
            saved[name] = rows
    registry = shift._registry(records, repeats, namespace=NAMESPACE)
    check_budget()
    if retain is not None:
        retain.update(saved)
    return registry


def audit_streams(
    check_budget: Callable[[], None], *, retain: dict[str, list[Case]] | None = None
) -> dict:
    """Check all seven streams before fitting and return their JSON registry.

    Pass an empty dict to keep the exact audited cases in commitment order.
    Treat the retained samples and tensors as read-only across all consumers.
    Budget exceptions propagate without publishing partially audited streams.
    """
    if retain is not None and (not isinstance(retain, dict) or retain):
        raise ValueError("retain must be an empty dict")
    check_budget()
    recipes = [_recipe(name) for name in shift._STREAMS]
    return _audit(recipes, _prior_domains(check_budget), check_budget, retain)
