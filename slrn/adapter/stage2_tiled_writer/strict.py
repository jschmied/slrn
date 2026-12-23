"""Cross-call equality in addition to the unchanged reference and retrieval checks."""

from collections import Counter

import numpy as np

from ..bench import require
from .screen import STREAMS
from .tiles import accounting


def shapes(layout, groups):
    records = [r for rs, _ in groups for r in rs]
    return {s: [len(records), max(len(getattr(layout, s)(r)) for r in records)] for s in STREAMS}


def schedule(layout, batch, first, controls):
    groups = batch.groups
    records, start = groups[0]

    def single(r):
        return [([r], start)]

    if not controls:
        return [groups, [groups[0]], single(records[8]), single(layout.changed(records[8]))]
    result = [single(layout.changed(records[8]))]
    if first:
        result.extend(single(r) for rs, _ in groups for r in rs)
        result.append(groups)
        result.append([(groups[i][0][:n], groups[i][1]) for i, n in enumerate((1, 3, 7, 16))])
        wide = [*records, groups[1][0][0]]
        result.append([(wide, start)])
        result.extend(single(r) for r in wide)
        for i in (0, 8, 15):
            result.extend([single(layout.changed(records[i]))] * 2)
    return result


def workload(layout, batch, first, layers, log, controls=False):
    calls = [shapes(layout, g) for g in schedule(layout, batch, first, controls)]
    expected = {s: [c[s] for c in calls] for s in STREAMS}
    return accounting(log, layers, expected)


def check_bits(rows, groups, layout, first, prior, screen=None):
    results = {}

    def compare(name, x, y):
        require(x.dtype == y.dtype == np.int16 and x.shape == y.shape, "comparison layout")
        bad = np.flatnonzero((x != y).any(-1))
        results[name] = {
            "rows": int(x.size // x.shape[-1]),
            "mismatches": len(bad),
            "first": int(bad[0]) if len(bad) else None,
        }

    for s in STREAMS:
        bulk = rows["candidate/" + s]
        compare("bank/" + s, bulk[0], rows["bank/" + s])
        compare("write/" + s, bulk[0, 8:9], rows["write/" + s])
        if screen is not None:
            compare("screen/" + s, bulk.reshape(256, -1), screen[s])
        if first:
            for alt in ("reverse", "single"):
                compare(alt + "/" + s, bulk, rows[alt + "/" + s])
            pieces = np.concatenate([bulk[i, :n] for i, n in enumerate((1, 3, 7, 16))])
            compare("ragged/" + s, pieces, rows["ragged/" + s])
            compare("wide_bulk/" + s, bulk[0], rows["wide/" + s][:16])
            compare("wide_single/" + s, rows["wide_single/" + s], rows["wide/" + s])
        # Include repeated identities even across different panels, edits and the wide row.
        pairs = [
            (r, start, bulk[i, j]) for i, (rs, start) in enumerate(groups) for j, r in enumerate(rs)
        ]
        records, start = groups[0]
        if first:
            pairs.append((groups[1][0][0], start, rows["wide/" + s][16]))
        edits = [("replace", 8), *([(f"edit{i}", i) for i in (0, 8, 15)] if first else [])]
        for label, i in edits:
            out = rows[label + "/" + s]
            fresh = "fresh" if label == "replace" else label + "_fresh"
            compare(label + "_fresh/" + s, rows[fresh + "/" + s], out[i : i + 1])
            if s == "key":
                compare(label + "_original/key", bulk[0, i : i + 1], out[i : i + 1])
            pairs.append((layout.changed(records[i]), start, out[i]))
        attempts = 0
        bad = []
        for i, (r, address, v) in enumerate(pairs):
            k = (s, address, r)
            if k in prior:
                attempts += 1
                if prior[k] != v.tobytes():
                    bad.append(i)
            else:
                prior[k] = v.tobytes()
        results["repeated/" + s] = {
            "rows": attempts,
            "mismatches": len(bad),
            "first": bad[0] if bad else None,
        }
    return results


def summarize(checked):
    rows = Counter()
    bad = Counter()
    failed = []
    for stem, checks in checked.items():
        for name, c in checks.items():
            rows[name] += c["rows"]
            bad[name] += c["mismatches"]
            if c["mismatches"]:
                failed.append([stem, name, c["first"]])
    require(
        all(
            rows["single/" + s] == 768
            and rows["bank/" + s] == 768
            and rows["write/" + s] == 48
            and rows["wide_single/" + s] == 51
            and rows["ragged/" + s] == 81
            and rows["screen/" + s] == 256
            for s in STREAMS
        ),
        "strict coverage",
    )
    return {"rows": dict(rows), "mismatches": dict(bad), "failures": failed}
