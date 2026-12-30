import math

from slrn.budget_audit import windows


def rows(f, lr_end=0.001):
    out = []
    for s in range(1, 12001, 50):
        lr = lr_end + (0.02 - lr_end) * 0.5 * (1 + math.cos(math.pi * s / 12000))
        out.append({"step": s, "loss": f(s) + 0.01 * ((s // 50) % 3 - 1), "lr": lr})
    return out


def test_labels():
    assert windows(rows(lambda s: 2.0 - s / 12000), "loss")["label"] == "still_falling"
    assert windows(rows(lambda s: 1.5), "loss")["label"] == "flat_under_decay_unknown"
    assert windows(rows(lambda s: 1.5, lr_end=0.02), "loss")["label"] == "flat"
    assert windows(rows(lambda s: 0.03), "loss")["label"] == "fit"
