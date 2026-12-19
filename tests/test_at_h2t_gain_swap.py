"""CPU hand-built histories and simulated paired query logits only."""

import json
from contextlib import nullcontext
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from data.manifests import Case
from data.synthetic import TIME, _events
from eval.at_h2t_gain_swap import swaps


def _case(i, n=4, lag=160):
    t = 399 + i % 8
    others = [d for d in (128, 160, 192, 224) if d != lag]
    candidates = (lag, *others[: min(n, 3) - 1])
    other = (9,) if n == 4 else ()
    # Row zero swaps identical bytes. Row one can have an unrelated duplicate.
    values = (255, 255 if i % 8 == 0 else 1, 1 if i % 8 == 1 else 12, 255)
    writes = {t - d: (TIME, values[j]) for j, d in enumerate((*candidates, *other))}
    sample = _events(512, writes, {t: t - lag}, "seen", candidates, other)
    return Case(f"{n}/{lag}/{i}", sample)


def _run(cases, predict, family="D1-L", check=lambda: None):
    out = StringIO()
    path = Mock()
    path.open.return_value = nullcontext(out)
    with torch.inference_mode():
        report = swaps(SimpleNamespace(family=family), cases, path, predict, check)
    path.open.assert_called_once_with("x")
    return report, [json.loads(line) for line in out.getvalue().splitlines()]


def test_grid_and_paired_counts():
    cases = [_case(i, n, lag) for n in (2, 4) for lag in (128, 160, 192, 224) for i in range(32)]
    check = Mock(return_value=None)
    calls = []

    def predict(model, samples, values, deadline, *, parity):
        assert deadline is check and parity is True
        start = len(calls) // 2 * 8
        assert len(samples) == 8
        assert all(s is cases[start + j].sample for j, s in enumerate(samples))
        assert (values is None) == (len(calls) % 2 == 0)
        calls.append(values is None)
        unity = torch.zeros(8, 256)
        unity[:, [255, 1, 9]] = torch.tensor([4.0, 1.0, 3.0])
        amplified = unity.clone()
        if values is None:
            amplified[3, 1] = 4  # replacement tied before edit
            amplified[4, 1] = 6  # already winning before edit
        else:
            assert isinstance(values, list)
            for i, (s, v) in enumerate(zip(samples, values, strict=True)):
                (q,) = s.queries
                partner = q.position - min(d for d in s.candidate_lags if d != q.lag)
                expected = s.value.clone()
                expected[q.write_position], expected[partner] = (
                    s.value[partner],
                    s.value[q.write_position],
                )
                assert torch.equal(v, expected)
                assert int(s.value[q.write_position]) == 255
            unity[1:5, 255] = 2
            unity[1:5, 1] = torch.tensor([6.0, 3.0, 3.0, 3.0])
            amplified[1:, 255] = 2
            amplified[1:, 1] = 6
            amplified[1, 1] = 3  # tie after edit, no win
        return unity, amplified

    report, rows = _run(cases, predict, check=check)
    assert calls == [True, False] * 32
    assert [r["case_id"] for r in rows] == [c.case_id for c in cases]
    assert "case_id" not in json.dumps(report, allow_nan=False)
    assert report["overall"]["histories"] == 256
    assert report["overall"]["effective"] == 224
    assert report["overall"]["swap_collisions"] == 32
    assert report["overall"]["candidate_collisions"] == 48
    assert report["by_load"]["2"]["effective"] == 112
    assert report["by_lag"]["128"]["effective"] == 56
    assert len(report["by_cell"]) == 8
    assert rows[0]["collision"] and rows[0]["unity"]["pair_shift"] is None
    assert rows[0]["unity"]["joint_correct"]
    assert rows[1]["partner_lag"] == 160
    assert not rows[1]["candidate_collision"]
    assert rows[129]["candidate_collision"] and not rows[129]["collision"]
    assert rows[1]["unity"] == {
        "original_margin_before": 1,
        "original_margin_after": -4,
        "replacement_margin_before": -3,
        "replacement_margin_after": 3,
        "pair_shift": 7,
        "logit_delta_max": 5,
        "new_win": True,
        "original_correct": True,
        "edited_correct": True,
        "joint_correct": True,
    }
    assert not rows[1]["amplified"]["new_win"]
    assert rows[3]["amplified"]["new_win"] and not rows[3]["amplified"]["joint_correct"]
    assert rows[4]["amplified"]["edited_correct"] and not rows[4]["amplified"]["new_win"]
    cell = report["by_cell"]["4/160"]
    assert cell["effective"] == 28 and cell["candidate_collisions"] == 8
    assert cell["unity"] == {
        "original_correct": 28,
        "edited_correct": 4,
        "joint_correct": 4,
        "new_wins": 4,
        "positive_pairs": 16,
        "median_pair_shift": 4,
        "median_original_margin_before": 1,
        "median_original_margin_after": -1,
        "median_replacement_margin_before": -3,
        "median_replacement_margin_after": 0,
        "median_original_change": -2,
        "median_replacement_change": 3,
        "logit_delta_max": 5,
    }
    assert cell["amplified"]["new_wins"] == 20
    assert cell["vs_unity"] == {
        "new_win": {"gained": 20, "lost": 4},
        "edited_correct": {"gained": 24, "lost": 4},
        "joint_correct": {"gained": 16, "lost": 4},
        "median_original_change": 0,
        "median_edited_change": 3,
    }


def _perturb(gain, row, base, amount):
    def predict(model, samples, values, check, parity):
        pair = (torch.zeros(8, 256), torch.zeros(8, 256))
        pair[gain][row, 17] = base + (amount if values is not None else 0)
        return pair

    return predict


@pytest.mark.parametrize("gain", (0, 1))
def test_controls(gain):
    cases = [_case(i) for i in range(8)]
    key = ("unity", "amplified")[gain]
    report, _ = _run(cases, _perturb(gain, 1, 100, 0.001), "M0")
    assert report["overall"][key]["logit_delta_max"] == pytest.approx(0.001, abs=4e-6)
    with pytest.raises(AssertionError, match=key):
        _run(cases, _perturb(gain, 1, 100, 0.002), "M0")
    with pytest.raises(AssertionError, match=key):
        _run(cases, _perturb(gain, 0, 0, 1e-8), "M0")
    with pytest.raises(AssertionError, match=key):
        _run(cases, _perturb(gain, 0, 0, 1e-8), "D0-L")
    with pytest.raises(FloatingPointError):
        _run(cases, _perturb(gain, 1, 0, float("nan")))


def test_empty_directional_cell_and_deadline():
    cases = [_case(8 * i) for i in range(8)]
    predict = _perturb(0, 0, 0, 0)
    report, _ = _run(cases, predict)
    cell = report["overall"]
    assert cell["effective"] == 0 and cell["swap_collisions"] == 8
    assert cell["unity"]["median_pair_shift"] is None
    assert cell["vs_unity"]["median_edited_change"] is None
    with pytest.raises(TimeoutError):
        _run(cases, predict, check=Mock(side_effect=TimeoutError))
