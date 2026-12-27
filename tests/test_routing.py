import itertools

import numpy as np
import pytest
import torch

from data.dihedral import ORDERS
from data.e1 import permutation_table
from data.e1_floor import graphs, twins
from slrn.e1_eval import tensors
from slrn.routing import FAMILIES, HEADS, Controller, decision, representation, store
from slrn.routing_eval import metrics, panels
from slrn.routing_fit import SEEDS, batches, digest_batch, labels, train_step
from slrn.routing_run import cell, choose, controls, pilots, plan_for, schedules


@pytest.mark.parametrize("law", ["D4", "S3"])
def test_so4_oracle(law):
    n = ORDERS[law]
    r = representation(n)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(2 * n, 3))
    torch.testing.assert_close(r[:, None] @ r[None, :], r[permutation_table(n)])
    model = Controller(law, "scalar").eval()
    for b in (twins(28, law, 8, 3, True), graphs(29, law, 16, np.arange(1, 9), True)):
        x, q = tensors(b, "cpu")
        for mem in ("slot", "m8b"):
            tr = model(store(x, mem), q, exact=HEADS, analytic=True)
            row, _ = metrics(tr, b, labels(b, law, "cpu"), False)
            for k in ("op", "branch", "stop", "route", "joint", "answer"):
                assert row[k] == row["n"]
            assert row["cap_miss"] == 0
            assert tr.raw_h.shape == (len(q), x.size(1) + 2, 12)
            assert tr.raw_halt_logits.shape == tr.raw_h.shape[:2]
            torch.testing.assert_close(tr.raw_h.norm(dim=-1), torch.ones_like(tr.raw_halt_logits))


@pytest.mark.parametrize(("family", "regime"), list(itertools.product(FAMILIES, "ABC")))
def test_gradients(family, regime):
    m = Controller("D4", family)
    b = next(batches(8, "D4", 10, 8, "mixed"))
    loss, prob = train_step(m, b, "D4", regime, None, 4, 10, "cpu", 8)
    loss.backward()
    assert (prob > 0) == (regime == "C")
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())


def test_no_teacher_at_eval_and_hard_copies():
    b = twins(713, "D4", 8, 3)
    x, q = tensors(b, "cpu")
    m = Controller("D4", "mlp")
    bank = store(x, "slot")
    tr = m(bank, q)
    m.eval()
    with pytest.raises(ValueError, match="teacher"):
        m(bank, q, teacher={})
    test = m(bank, q)
    torch.testing.assert_close(tr, test)
    assert torch.equal(tr.address[:, 1:], tr.copied[:, :-1])
    i = torch.arange(len(q))[:, None]
    child = torch.as_tensor(b.fields)[i, tr.address, 1:3]
    assert (child == tr.copied[:, :, None]).any(-1).all()
    # Corrupt the scoring-only analytic matrices. Learned outputs cannot change.
    m.codes.fill_(float("nan"))
    m.analytic.fill_(float("nan"))
    torch.testing.assert_close(test, m(bank, q))


def test_early_stop_and_miss():
    b = twins(331, "D4", 8, 3)
    x, q = tensors(b, "cpu")
    tr = Controller("D4", "mlp").eval()(store(x, "slot"), q, exact=HEADS, analytic=True)
    for sign in (-1, 1):
        replaced = tr._replace(raw_halt_logits=sign * torch.ones_like(tr.raw_halt_logits))
        step, miss, pred, h, pc = decision(replaced)
        index = 0 if sign == 1 else -1
        assert torch.equal(h, tr.raw_h[:, index])
        assert torch.equal(pc, tr.copied[:, index])
        assert torch.equal(pred, tr.raw_logits[:, index].argmax(1))
        assert torch.all(step == (1 if sign == 1 else 10))
        assert torch.all(miss == (sign == -1))
        row, _ = metrics(replaced, b, labels(b, "D4", "cpu"), True)
        assert not row["stop"] and not row["pair_joint"]
        assert row["by_hop"][0]["gate_n"] == 128
        assert row["by_hop"][1]["branch_n"] == (0 if sign == 1 else 128)


def test_pairing_schedule_and_split():
    assert (len(pilots()), len(controls()), len(list(schedules()))) == (18, 18, 8)
    a, b = ([digest_batch(x) for x in batches(99, "D4", 12, 8, s)] for s in ("ordered", "permuted"))
    assert a != b and sorted(a) == sorted(b)
    assert plan_for(cell("long", SEEDS[0], "mlp", "C"), "cpu", False)["steps"] == 12000
    assert next(batches(99, "D4", 12000, 8, "mixed")).ids.shape == (8, 12)
    assert all(
        b.ids.max() < 512 and b.lengths.max() <= 3 for _, b, _ in panels(8, "D4", "pilot", False)
    )
    novel = [b for name, b, _ in panels(8, "S3", "confirm", False) if name.startswith("novel")]
    assert min(b.ids.min() for b in novel) >= 512 and max(b.lengths.max() for b in novel) == 8


def test_promotion_uses_both_seeds_and_long_uses_validation():
    scores = {
        (f, r, s): {"test": [95, 100], "validation": [10, 100]}
        for f, r, s in itertools.product(FAMILIES, "ABC", SEEDS)
    }
    scores["scalar", "A", SEEDS[0]]["test"] = [94, 100]
    scores["scalar", "A", SEEDS[0]]["validation"] = [99, 100]
    scores["mlp", "C", SEEDS[1]]["validation"] = [99, 100]
    selected = choose(scores)
    assert len(selected["promoted"]) == 8 and ["scalar", "A"] not in selected["promoted"]
    assert selected["long"] == [["scalar", "A"], ["mlp", "C"]]
