"""Paired uncertainty for the standard sweep's audited A1 far/32 rows."""

_COUNT = 1000
_DRAWS = 10_000
_SEED = 3628
_BATCH = 100
_METRICS = ("accuracy", "first_half_accuracy", "joint_switch")


def _method():
    return {
        "name": "A1",
        "split": "far",
        "n": 32,
        "histories": _COUNT,
        "draws": _DRAWS,
        "seed": _SEED,
        "generator": "NumPy PCG64",
        "sampling": "1000 whole histories with replacement, shared across all arms and metrics",
        "units": "test minus reference in percentage points, ratios of summed counts",
        "accuracy": "all queries",
        "first_half_accuracy": "queries for writes 1-16 (intervening_writes >= 16)",
        "joint_switch": "first query, path 11, both old and new target ranks strictly 1",
        "ci95_pp": "nominal two-sided percentile interval (2.5, 97.5), linear interpolation",
        "caveats": (
            "History uncertainty only, conditional on fixed fits. "
            "No adjustment for selection or multiple comparisons."
        ),
    }


def _cell(row):
    return (row["name"], row["split"], row["n"]) == ("A1", "far", 32)


def _totals(model):
    (cell,) = (r for r in model["cells"] if _cell(r))
    (first,) = (r for r in model["write_order"] if r["n"] == 32 and r["half"] == "first")
    switch = model["first_query"]["32"]
    if (
        cell["sequences"] != _COUNT
        or cell["queries"] != 8 * _COUNT
        or switch["histories"] != _COUNT
        or type(first["queries"]) is not int
        or not 0 < first["queries"] <= cell["queries"]
    ):
        raise ValueError("invalid A1 far/32 denominators")
    totals = (cell["queries"], first["queries"], _COUNT)
    hits = (cell["correct"], first["correct"], switch["joint"])
    rates = (cell["accuracy"], first["accuracy"], switch["rate"])
    for n, k, rate in zip(totals, hits, rates, strict=True):
        if type(k) is not int or not 0 <= k <= n or rate != k / n:
            raise ValueError("inconsistent A1 far/32 model summary")
    return totals, hits


def _validate(result, standard, pairs):
    contrasts = result["contrasts"]
    if (
        not pairs
        or set(result) != {"method", "contrasts"}
        or result["method"] != _method()
        or contrasts.keys() != pairs.keys()
    ):
        raise ValueError("unexpected bootstrap method or comparisons")
    changes = standard["paired_changes"]
    for label, (test, ref) in pairs.items():
        row = contrasts[label]
        if (
            set(row) != {"test", "reference", *_METRICS}
            or row["test"] != test
            or row["reference"] != ref
            or test == ref
        ):
            raise ValueError(f"invalid bootstrap contrast {label}")
        totals, left = _totals(standard["models"][test])
        other, right = _totals(standard["models"][ref])
        if totals != other:
            raise ValueError("unmatched query counts")
        for key, n, a, b in zip(_METRICS, totals, left, right, strict=True):
            item = row[key]
            gained, lost = item["gained"], item["lost"]
            ci = item["ci95_pp"]
            if (
                set(item) != {"count", "gained", "lost", "difference_pp", "ci95_pp"}
                or type(item["count"]) is not int
                or item["count"] != n
                or type(gained) is not int
                or type(lost) is not int
                or not 0 <= gained <= min(a, n - b)
                or not 0 <= lost <= min(b, n - a)
                or gained - lost != a - b
                or type(item["difference_pp"]) not in (int, float)
                or item["difference_pp"] != 100 * (a - b) / n
                or not isinstance(ci, list)
                or len(ci) != 2
                or any(type(x) not in (int, float) for x in ci)
                or not -100 <= ci[0] <= ci[1] <= 100
                or (not gained and ci[1] > 0)
                or (not lost and ci[0] < 0)
            ):
                raise ValueError(f"inconsistent bootstrap {label} {key}")
        if label in changes:
            (change,) = (r for r in changes[label] if _cell(r))
            if change["queries"] != totals[0] or any(
                change[prefix + field] != row[key][field]
                for key, prefix in (("accuracy", ""), ("joint_switch", "switch_"))
                for field in ("gained", "lost", "difference_pp")
            ):
                raise ValueError(f"unmatched standard paired changes for {label}")


def validate(result, standard, pairs):
    """Check the compact report against the decision without loading numeric libraries."""
    try:
        _validate(result, standard, pairs)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("malformed bootstrap or standard decision") from exc


def _history(row, index):
    case, queries = row["case_id"], row["query_metadata"]
    if (
        not _cell(row)
        or not isinstance(case, str)
        or not case
        or row["queries"] != 8
        or len(queries) != 8
        or row["lags"] != [q["lag"] for q in queries]
    ):
        raise ValueError("expected A1 far/32 history with eight queries")
    identity, hits, first = [], [], []
    for q in queries:
        later = q["intervening_writes"]
        if (
            q["load_at_query"] != 32
            or type(later) is not int
            or not 0 <= later < 32
            or type(q["correct"]) is not int
            or q["correct"] != int(q["prediction"] == q["target"])
        ):
            raise ValueError("invalid query metadata")
        identity.append((q["position"], q["write_position"], q["lag"], later, q["target"]))
        hits.append(q["correct"])
        first.append(later >= 16)
    if sum(hits) != row["correct"]:
        raise ValueError("inconsistent history hits")

    edit, q = row["causal"], queries[0]
    scores = edit["paths"]["11"]
    if (
        edit["case_id"] != case
        or edit["query"] != q["position"]
        or edit["target_write"] != q["write_position"]
        or edit["target"] != q["target"]
        or edit["replacement"] != q["target"] ^ (1 + index % 255)
        or scores["old"]["prediction"] != q["prediction"]
    ):
        raise ValueError("unmatched first-query intervention")
    for side, target in (("old", edit["target"]), ("new", edit["replacement"])):
        score = scores[side]
        if (
            type(score["rank"]) is not int
            or not 1 <= score["rank"] <= 256
            or (score["rank"] == 1) != (score["margin"] > 0)
            or (score["rank"] == 1 and score["prediction"] != target)
        ):
            raise ValueError("invalid strict target rank")
    joint = scores["old"]["rank"] == scores["new"]["rank"] == 1
    return (case, identity), hits, first, int(joint)


def _read(rows, standard, check):
    import numpy as np

    anchor, values = None, {}
    for name, records in rows.items():
        check()
        if len(records) != _COUNT:
            raise ValueError(f"expected 1000 histories for {name}")
        identities, hits, first, switches = zip(
            *(_history(r, i) for i, r in enumerate(records)), strict=True
        )
        if anchor is None:
            if len({case for case, _ in identities}) != _COUNT:
                raise ValueError("duplicate history")
            anchor = identities
        elif identities != anchor:
            raise ValueError(f"unmatched history or query order for {name}")
        hits = np.asarray(hits, dtype=np.int64)
        mask = np.asarray(first)
        values[name] = hits, hits * mask, np.asarray(switches)[:, None]
        totals, observed = _totals(standard["models"][name])
        if totals[1] != mask.sum() or observed != tuple(x.sum() for x in values[name]):
            raise ValueError(f"history counts disagree with standard summary for {name}")
    if not values:
        raise ValueError("missing histories")
    return values, mask.sum(axis=1)


def _intervals(columns, first, check):
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(_SEED))
    values = np.column_stack([*columns, first]).astype(np.float64)
    samples = np.empty((_DRAWS, len(columns)))
    for start in range(0, _DRAWS, _BATCH):
        check()
        batch = samples[start : start + _BATCH]
        indices = rng.integers(_COUNT, size=(len(batch), _COUNT), dtype=np.int64)
        # One multiplicity matrix avoids a draws x histories x contrasts array.
        indices += _COUNT * np.arange(len(batch))[:, None]
        counts = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        sums = counts @ values
        if (sums[:, -1] == 0).any():
            raise ValueError("no first-half queries in a bootstrap draw")
        # Each contrast has three columns in _METRICS order. Only the number
        # of queries targeting the first 16 writes varies between draws.
        batch[:] = 100 * sums[:, :-1]
        batch[:, 0::3] /= 8 * _COUNT
        batch[:, 1::3] /= sums[:, -1, None]
        batch[:, 2::3] /= _COUNT
    check()
    return np.percentile(samples, [2.5, 97.5], axis=0, method="linear").T.tolist()


def evaluate(rows, standard, pairs, check):
    """Consume ordered far/32 rows captured during the standard paired-file audit."""
    if not pairs:
        raise ValueError("expected bootstrap comparisons")
    try:
        values, first = _read(rows, standard, check)
        contrasts, columns, items = {}, [], []
        totals = (8 * _COUNT, int(first.sum()), _COUNT)
        for label, (test, ref) in pairs.items():
            row = contrasts[label] = {"test": test, "reference": ref}
            for key, n, a, b in zip(_METRICS, totals, values[test], values[ref], strict=True):
                diff = a - b
                columns.append(diff.sum(axis=1))
                row[key] = {
                    "count": n,
                    "gained": int((diff > 0).sum()),
                    "lost": int((diff < 0).sum()),
                    "difference_pp": 100 * int(diff.sum()) / n,
                }
                items.append(row[key])
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("malformed A1 far/32 histories or comparison") from exc
    for item, interval in zip(items, _intervals(columns, first, check), strict=True):
        item["ci95_pp"] = interval
    result = {"method": _method(), "contrasts": contrasts}
    validate(result, standard, pairs)
    return result
