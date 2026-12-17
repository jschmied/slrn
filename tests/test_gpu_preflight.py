import math

import pytest

from eval.gpu_preflight import PreflightError, check_parity, check_training

GOOD_P = {"max_abs": 1.5e-6, "argmax_equal_scored": 51, "scored": 51, "finite_cpu": True, "finite_gpu": True}
GOOD_T = {"final_loss": 2.2, "max_grad_norm": 3.0, "updates_per_s": 4.0, "finite_weights": True}


def test_good_rows_pass():
    check_parity(GOOD_P)
    check_training(GOOD_T)


@pytest.mark.parametrize(
    "change",
    [{"finite_gpu": False}, {"finite_cpu": False}, {"argmax_equal_scored": 50},
     {"max_abs": 1e-3}, {"max_abs": math.nan}],
)
def test_parity_failures_stop(change):
    with pytest.raises(PreflightError):
        check_parity({**GOOD_P, **change})


@pytest.mark.parametrize(
    "change",
    [{"final_loss": math.nan}, {"max_grad_norm": math.inf}, {"finite_weights": False}],
)
def test_training_failures_stop(change):
    with pytest.raises(PreflightError):
        check_training({**GOOD_T, **change})
