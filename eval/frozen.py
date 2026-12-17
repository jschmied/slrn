"""Generate v0.11 G2a manifest commitments before running the screening."""

import json
from pathlib import Path

from data.manifests import manifest

GROUPS = {
    "A-K": ("A-Near", "A1", "A2-H2-K", "A-Boundary", "A1-sequence"),
    "A-T": ("AT-Near", "AT1-seen", "AT1-holdout", "AT2-seen", "AT2-holdout", "AT-Spacing"),
}
FROZEN = Path(__file__).with_name("screening-v011.json")


def recipes(task, seed, count, smoke=False):
    """A1-H1 is A1 at N=16. RandomNear reuses AT1. Neither needs another forward."""
    groups = [(task, "validation")]
    if not smoke:
        groups.extend((name, "screening") for name in GROUPS[task])
    return [{"name": name, "seed": seed, "count": count, "phase": phase} for name, phase in groups]


def freeze(task, seed, count, smoke=False):
    result = {}
    for recipe in recipes(task, seed, count, smoke):
        record = manifest(**recipe)
        key = "validation" if recipe["phase"] == "validation" else recipe["name"]
        result[key] = {k: record[k] for k in ("recipe", "histories", "sha256")}
    return result


if __name__ == "__main__":
    print(json.dumps({task: freeze(task, 11, 1000) for task in GROUPS}, indent=2))


def expected(task, seed, count, smoke=False):
    """Use the checked-in commitments for the pilot and audit small fixture runs locally."""
    if (seed, count) != (11, 1000):
        return freeze(task, seed, count, smoke)
    records = json.loads(FROZEN.read_text())[task]
    return {"validation": records["validation"]} if smoke else records


def verify(records, measured):
    if set(records) != set(measured):
        raise ValueError("unexpected evaluation manifests")
    for name, record in records.items():
        if any(record[k] != measured[name][k] for k in ("sha256", "histories")):
            raise ValueError(f"evaluation manifest mismatch for {name}")
