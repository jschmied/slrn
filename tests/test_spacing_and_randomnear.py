from collections import Counter
from dataclasses import replace
from itertools import product

import pytest
import torch

from data.manifests import check_sample, iter_cases
from data.synthetic import (
    ANCHOR,
    OFFSETS,
    SPACING_OFFSETS,
    SPACINGS,
    change_offset,
)
from eval.spacing import (
    TRAIN,
    lag_distances,
    observe,
    random_near,
    random_near_report,
    spacing_metadata,
    spacing_report,
)

DISTANCES = {
    # Query lag -> nearest train, training distance, main holdout distance
    145: (160, 15, 1),
    161: (160, 1, 15),
    169: (160, 9, 7),
    177: (192, 15, 1),
    185: (192, 7, 9),
    193: (192, 1, 15),
    209: (224, 15, 1),
}


def test_spacing_grid_exact_integer_distances():
    assert set(DISTANCES) == SPACING_OFFSETS
    assert SPACING_OFFSETS.isdisjoint(TRAIN + OFFSETS["holdout"])
    for lag, (nearest, dt, dh) in DISTANCES.items():
        assert lag_distances(lag) == {
            "lag": lag,
            "nearest_train": nearest,
            "d_train": dt,
            "d_holdout": dh,
        }


def test_spacing_histories_and_intervention():
    strata = Counter()
    cases = iter_cases("AT-Spacing", seed=1, phase="confirmation", count=12)
    for case in cases:
        x = case.sample
        check_sample(x)
        assert x.n_writes == 2 and not x.random_lags
        info = spacing_metadata(x)
        (q,) = x.queries
        s, sign = info["s"], info["sign"]
        strata[s, sign, info["anchor"]] += 1
        assert set(x.candidate_lags) == {ANCHOR, ANCHOR + sign * s}
        assert q.lag == (ANCHOR if info["anchor"] else ANCHOR + sign * s)
        assert info["target"] == lag_distances(q.lag)
        d = info["competitor"]["lag"]
        assert abs(d - q.lag) == s
        y = change_offset(x, d)
        check_sample(y)
        assert q.position == y.queries[0].position
        assert y.targets[q.position] == x.value[q.position - d]
        assert spacing_metadata(y)["competitor"] == info["target"]
        for field in ("kind", "value", "key"):
            assert torch.equal(x.public()[field], y.public()[field])
    assert strata == {k: 3 for k in product(SPACINGS, (-1, 1), (False, True))}


@pytest.mark.parametrize(
    "ages,distance,side,label",
    [
        ([], None, "NA", "NA"),
        ([159], 1, "younger", "1-4"),
        ([164, 258], 4, "older", "1-4"),
        ([155, 165, 6], 5, "tie", "5-16"),
        ([144], 16, "younger", "5-16"),
        ([177], 17, "older", ">16"),
        ([1, 50, 270], 110, "tie", ">16"),
    ],
)
def test_forced_candidate_is_never_random(ages, distance, side, label):
    info = random_near(160, [160, 192, 224], ages)
    assert info["d_min_random"] == distance
    assert info["d_min_any"] == (min(distance, 32) if ages else 32)
    assert info["side"] == side and info["bin"] == label
    assert info["nearest_random_lags"] == tuple(d for d in ages if abs(d - 160) == distance)
    assert info["recent_competitors"] == sum(d <= 31 for d in ages)
    assert info["older_competitors"] + info["recent_competitors"] == len(ages) + 2


def test_single_write_no_competitors_and_invalid_partition():
    info = random_near(128, [128], [])
    assert info["bin"] == info["side"] == "NA" and info["d_min_any"] is None
    with pytest.raises(ValueError):
        random_near(128, [128, 160], [160])


def _predict(value):
    z = torch.zeros(256)
    z[value] = 4
    return z


def _spacing_fixture():
    # Deliberately unequal stratum counts to catch sequence-weighted pooling.
    rows = []
    for case in iter_cases("AT-Spacing", seed=3, phase="screening", count=11):
        info = spacing_metadata(case.sample)
        s, anchor = info["s"], info["anchor"]
        y = int(case.sample.targets.max())
        right, wrong = _predict(y), _predict((y + 1) % 256)
        logits = {
            "L16-L": right if s == 32 else wrong,
            "D1-L-P1": right if anchor or s == 16 else wrong,
            "D1-L-P2": wrong,
            "D0-L": right,
        }
        diagnostics = {"D1-L-P1": {"target_gain": s / 32, "interference": 1 / s}}
        rows.append(observe(case, logits, diagnostics=diagnostics))
    return rows


def test_spacing_contrasts_and_reference_differences():
    rows = _spacing_fixture()
    report = spacing_report(rows, bootstrap_seed=5, draws=40)
    assert len(report["strata"]) == 12
    assert sum(r["count"] for r in report["strata"]) == 33
    assert report["all"][8]["metrics"]["D1-L-P1"]["accuracy"]["mean"] == 50
    for s in (8, 16):
        all_rows = report["all"][s]["minus_32"]
        anchor = report["anchor"][s]["minus_32"]
        assert anchor["D1-L-P1"]["accuracy"]["mean"] == 0
        diff = 0 if s == 8 else 50
        assert all_rows["D1-L-P1"]["accuracy"]["mean"] == diff
        assert all_rows["D1-L-P1"]["nll"]["mean"] == pytest.approx(-4 * diff / 100)
        assert all_rows["D1-L-P1"]["target_gain"]["mean"] == s / 32 - 1
        assert anchor["D1-L-P1"]["interference"]["mean"] == 1 / s - 1 / 32
        assert all_rows["D1-L-P1 minus L16-L"]["accuracy"]["mean"] == diff + 100
        for model in ("D1-L-P1", "D1-L-P2", "D0-L"):
            assert anchor[f"{model} minus L16-L"]["accuracy"]["ci95"] == [100, 100]


def test_bootstrap_independent_across_spacing_but_paired_across_models():
    rows = []
    counts = Counter()
    for case in iter_cases("AT-Spacing", seed=9, phase="screening", count=32):
        info = spacing_metadata(case.sample)
        key = info["s"], info["sign"], info["anchor"]
        counts[key] += 1
        y = int(case.sample.targets.max())
        z = _predict((y + counts[key] % 2) % 256)
        rows.append(observe(case, {"L16-L": z, "D1-L-P1": z}))
    report = spacing_report(rows, bootstrap_seed=83, draws=100)
    for s in (8, 16):
        effects = report["all"][s]["minus_32"]
        lo, hi = effects["D1-L-P1"]["accuracy"]["ci95"]
        assert lo < 0 < hi
        assert effects["D1-L-P1 minus L16-L"]["accuracy"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="duplicated"):
        spacing_report([*rows, rows[0]], bootstrap_seed=1)
    with pytest.raises(ValueError, match="unpaired"):
        spacing_report(
            [*rows[1:], replace(rows[0], scores={"L16-L": rows[0].scores["L16-L"]})],
            bootstrap_seed=1,
        )


def test_random_near_uses_at1_cases_and_pairs_each_offset_load_and_split():
    rows = []
    for name in ("AT1-seen", "AT1-holdout"):
        for case in iter_cases(name, seed=13, phase="screening", count=12):
            x = case.sample
            (q,) = x.queries
            y = int(x.targets.max())
            right, wrong = _predict(y), _predict((y + 1) % 256)
            logits = {"D1-L-P1": right, "D1-L-P2": wrong, "D0-L": right, "L16-L": wrong}
            row = observe(case, logits, diagnostics={"D1-L-P1": {"z_R_over_target": 0.25}})
            assert row.case_id == case.case_id
            assert row.metadata["d_min_random"] == min(
                (abs(d - q.lag) for d in x.random_lags), default=None
            )
            rows.append(row)
    report = random_near_report(rows, bootstrap_seed=5, draws=30)
    assert report == random_near_report(reversed(rows), bootstrap_seed=5, draws=30)
    assert sum(cell["count"] for cell in report) == len(rows)
    assert len(report) == (4 + 3) * (2 + 6 * 3)
    assert any(not c["count"] for c in report)
    for cell in report:
        assert (cell["bin"] == "NA") == (cell["n"] < 4)
        assert cell["count"] == sum(cell["sides"].values())
        assert cell["count"] == sum(
            (r.split, r.n, r.delta, r.metadata["bin"])
            == (cell["split"], cell["n"], cell["delta"], cell["bin"])
            for r in rows
        )
        if cell["count"]:
            m = cell["metrics"]
            assert m["D1-L-P1"]["z_R_over_target"]["mean"] == 0.25
            assert m["D1-L-P1 minus L16-L"]["accuracy"]["mean"] == 100
            assert m["D1-L-P2 minus D0-L"]["accuracy"]["mean"] == -100
            assert m["D1-L-P1 minus D0-L"]["accuracy"]["ci95"] == (
                [0, 0] if cell["count"] > 1 else None
            )


def test_candidate_selection_and_stored_error_are_distinct():
    for case in iter_cases("AT2-seen", seed=2, phase="screening", count=4):
        x = case.sample
        t = x.queries[0].position
        a, b = [int(x.value[t - d]) for d in x.candidate_lags[:2]]
        if a != b:
            break
    assert a != b
    y = int(x.targets[t])
    other = b if y == a else a
    z = _predict((max(a, b) + 1) % 256)
    if int(z.argmax()) in (a, b):
        z = _predict(1)
    z[y] = 1
    row = observe(case, {"m": z, "ref": _predict(other)})
    assert row.metadata["candidate_baseline"] == 100 * (0.5 + 0.5 / 256)
    assert row.scores["m"]["unstored"] == 1 and row.scores["m"]["selection"] == 100
    assert row.scores["ref"]["candidate_output"] == row.scores["ref"]["other_stored"] == 1
    assert row.scores["ref"]["accuracy"] == row.scores["ref"]["selection"] == 0


def test_random_near_rejects_at2_and_pooled_phases():
    def first(name, phase):
        case = next(iter_cases(name, seed=11, phase=phase, count=1))
        return observe(case, {"D0-L": _predict(0)})

    with pytest.raises(ValueError, match="AT1"):
        random_near_report([first("AT2-seen", "screening")], bootstrap_seed=11)
    rows = [first("AT1-seen", phase) for phase in ("screening", "confirmation")]
    with pytest.raises(ValueError, match="phases"):
        random_near_report(rows, bootstrap_seed=11)
