"""Random function banks. Only shuffled writes and public prompts reach the model."""

import numpy as np


def generate(seed, count):
    """Use a separate PCG64 stream for each split, independent of the model."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def permutations(n):
        return rng.permuted(np.tile(np.arange(n), (count, 1)), axis=1)

    table = rng.integers(8, size=(count, 24))
    order = permutations(24)
    # Canonical query types are copy, copy, head-only XOR and composition.
    copy = permutations(24)[:, :2]
    xor = rng.integers(24, size=(count, 1))
    f, g, h = permutations(3).T
    start = 8 * f + rng.integers(8, size=count)
    slots = permutations(4)
    keys = np.concatenate((copy, xor, start[:, None]), axis=1)
    return {
        "order": order,
        "values": np.take_along_axis(table, order, axis=1),
        "prompts": np.take_along_axis(keys, slots, axis=1),
        "slots": slots,
        "second": g,
        "third": h,
        "shifts": rng.integers(1, 8, size=(count, 3)),
        "unused": 8 * h + rng.integers(8, size=count),
    }


def canonical(data):
    return np.take_along_axis(data["prompts"], data["slots"].argsort(1), axis=1)


def facts(data):
    return np.take_along_axis(data["values"], data["order"].argsort(1), axis=1)


def labels(data):
    """Keep targets in canonical order. The middle symbols are for diagnostics only."""
    row = np.arange(len(data["order"]))
    table = facts(data)
    prompts = canonical(data)
    direct = np.take_along_axis(table, prompts, axis=1)
    y = direct[:, 3]
    second = 8 * data["second"] + y
    z = table[row, second]
    third = 8 * data["third"] + z
    out = direct.copy()
    out[:, 2] ^= 1
    out[:, 3] = z
    return {
        "targets": out,
        "y": y,
        "third_answer": table[row, third],
        "second_key": second,
        "fixed": (y == prompts[:, 3] % 8),
        "age1": 23 - data["order"].argsort(1)[row, prompts[:, 3]],
        "age2": 23 - data["order"].argsort(1)[row, second],
    }


def edits(data):
    """Three separate interventions. Unused means unused by the two-hop request."""
    keys = (canonical(data)[:, 3], labels(data)["second_key"], data["unused"])
    rows = np.arange(len(keys[0]))
    inverse = data["order"].argsort(1)
    result = {}
    for j, name in enumerate(("first", "second", "unused")):
        v = data["values"].copy()
        idx = rows, inverse[rows, keys[j]]
        v[idx] = (v[idx] + data["shifts"][:, j]) % 8
        result[name] = dict(data, values=v)
    return result


def audit(data):
    """Independent dictionary replay from chronological events. Never consult targets to query."""
    truth = labels(data)
    for i, (keys, values, prompts, slots) in enumerate(
        zip(
            data["order"].tolist(),
            data["values"].tolist(),
            data["prompts"].tolist(),
            data["slots"].tolist(),
            strict=True,
        )
    ):
        if (
            sorted(keys) != list(range(24))
            or sorted(slots) != list(range(4))
            or not all(0 <= v < 8 for v in values)
        ):
            raise ValueError("invalid bank")
        bank = dict(zip(keys, values, strict=True))
        a, b, c, x = [prompts[slots.index(j)] for j in range(4)]
        g, h = int(data["second"][i]), int(data["third"][i])
        if a == b or {x // 8, g, h} != {0, 1, 2} or data["unused"][i] // 8 != h:
            raise ValueError("invalid prompt")
        y = bank[x]
        z = bank[8 * g + y]
        if (
            truth["targets"][i].tolist() != [bank[a], bank[b], bank[c] ^ 1, z]
            or truth["y"][i] != y
            or truth["third_answer"][i] != bank[8 * h + z]
            or truth["age1"][i] != 23 - keys.index(x)
            or truth["age2"][i] != 23 - keys.index(8 * g + y)
        ):
            raise ValueError("dictionary mismatch")


def audit_splits(train, test):
    """Reject duplicate contents even under different write orders, including test twins."""
    seen = set()
    for data in (train, test, *edits(test).values()):
        audit(data)
        for bank in facts(data).astype("uint8"):
            key = bank.tobytes()
            if key in seen:
                raise ValueError("repeated bank")
            seen.add(key)
    if not np.all((test["shifts"] >= 1) & (test["shifts"] <= 7)):
        raise ValueError("invalid edit shift")
    return len(seen)
