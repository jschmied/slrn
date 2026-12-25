"""Only disposable streams and synthetic decisions. Never draw a scored bank."""

import math

import numpy as np
import pytest
import torch

from data import c3, dihedral
from eval.lanes import PRIMARY, across, decide, diagnostic, final, intervals, summarize
from slrn import lanes_run as runner
from slrn.c3 import real_action
from slrn.c4_run import arrays, read
from slrn.dihedral import build as transfer
from slrn.lanes import ARMS, build, count_replay, mechanism, quaternion, resources, so3
from slrn.lanes_run import TASKS, compare, pin, protocol, replay, run, streams, verify
from slrn.track_b_run import fingerprint, sha, state, write


@pytest.mark.parametrize("task", TASKS)
def test_frozen_recipe(task):
    p = protocol("smoke", task)
    for rep in (1, 2):
        s = protocol("screen", task, rep)
        assert s["seed"] == TASKS[task] + 200 + 100 * rep
        assert s["warm_cycles"] * 4 + s["cycles"] * 5 == 1250
        assert s["draws"] == 10000 and s["test"] == (2048 if task == "Q8" else 2304)
    with pytest.raises(ValueError):
        protocol("screen", task)
    with pytest.raises(ValueError):
        protocol("probe", task, 1)
    _, train, diag, test = streams(p)
    assert len(train) == 14 and all(len(b["x"]) == 192 for b in train)
    assert set(test) == set(c3.LENGTHS + c3.LONG)
    assert len(diag[32]["site"]) == p["diagnostic"]
    assert np.count_nonzero(test[512]["site"] + 1 < 128) == p["test"] // 2
    k = p["classes"]
    heads = {}
    sizes = [(96, 16, 64), (96, 16, 64), (72, 12, 36), (108, 12, 48), (72, 8, 32), (36, 4, 16)]
    for arm, (transition, width, mac) in zip(ARMS, sizes, strict=True):
        m = build(arm, p)
        assert resources(arm, k) == {
            "parameters": transition + k * width,
            "width": width,
            "state_bytes": width * 4,
            "transition": transition,
            "step_mac": mac,
            "head_mac": k * width,
        }
        assert m.raw.numel() == transition
        assert torch.equal(heads.setdefault(width, m.head.weight), m.head.weight)
        if arm in ("Q", "C", "SO4x3"):
            assert fingerprint(state(m)) == fingerprint(state(transfer(arm, p["seed"] + 1, k)))
        torch.testing.assert_close(m.start.norm(), torch.tensor(1.0))
        t = m.transitions()
        assert (
            abs(float((t.detach() - torch.eye(t.size(-1))).square().sum(-2).mean().sqrt()) - 0.1)
            < 1e-6
        )
        x = torch.from_numpy(diag[32]["x"][:8]).long()
        serial = m(x)
        torch.testing.assert_close(serial, m(x, tree=True), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(serial, m.scan(x, m.transitions(True)), rtol=1e-3, atol=1e-3)
        serial.square().sum().backward()
        assert all(torch.isfinite(v.grad).all() and v.grad.norm() > 0 for v in m.parameters())


def test_so3_coordinates_and_gradients():
    raw = torch.tensor([[0.23, -0.14, 0.28]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(so3, (raw,))
    expected = torch.tensor(
        [[0, -0.23, 0.14], [0.23, 0, -0.28], [-0.14, 0.28, 0]], dtype=torch.float64
    )
    torch.testing.assert_close(so3(raw)[0], torch.matrix_exp(expected))
    torch.testing.assert_close(so3(raw)[0].det(), torch.tensor(1.0, dtype=torch.float64))


@pytest.mark.parametrize("task", ["D4", "S3"])
def test_polygon_orbit_and_suffix_order(task):
    p = protocol("smoke", task)
    book, _, _, panels = streams(p)
    n = dihedral.ORDERS[task]
    token = dihedral.alphabet(n)[0]
    for arm in ARMS[2:]:
        m = build(arm, p).eval().requires_grad_(False)
        d = m.start.size(-1)
        reps = []
        for a in range(n):
            angle = 2 * math.pi * a / n
            r = torch.eye(d)
            c, s = math.cos(angle), math.sin(angle)
            r[:2, :2] = torch.tensor([[c, -s], [s, c]])
            reflection = torch.eye(d)
            reflection[1, 1] = reflection[2, 2] = -1
            reps.extend([r, r @ reflection])
        reps = torch.stack(reps)[:, None].expand(-1, m.lanes, -1, -1)
        ops = torch.empty_like(reps[:6])
        ops[book["tokens"]] = reps[token]
        points = (reps @ m.start[..., None]).flatten(1)
        assert torch.pdist(points).min() > 0.5
        m.head.weight[book["group"]] = points
        for panel in panels.values():
            ids = np.r_[0:8, p["test"] : p["test"] + 8, -8:0]
            x = torch.as_tensor(panel["x"][ids]).long()
            assert np.array_equal(m(x, operators=ops).argmax(-1).numpy(), panel["group"][ids])
        info = mechanism(m, book, panels[32], "group")
        assert len(info["direct"]) == 6 and len(info["rn_prefix_by_lane"]) == m.lanes


def test_q8_exact_products_and_sign():
    units = torch.eye(4, dtype=torch.float64)[1:]
    tokens = torch.stack([units, -units], 1).flatten(0, 1)
    left = real_action(tokens)[:, None]
    adjoint = torch.stack([torch.diag(2 * u[1:].square() - 1) for u in tokens])[:, None]
    for ops, expected in [(left, 2.0), (adjoint, 0.0)]:
        start = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)[
            :, : ops.size(-1)
        ] / math.sqrt(2.0)
        q = quaternion(ops, start)
        assert q["products"]["max"] == q["products"]["rms"] == 0
        assert q["commutator"] == q["ij"] == q["ji"] == 0
        assert q["central"] == expected and q["min_opposite"] == pytest.approx(expected)
    assert quaternion(left[[0, 1, 2, 3, 5, 4]], torch.ones(1, 4, dtype=torch.float64))["ij"] > 0


def perfect(panel, law, k):
    return np.eye(k, dtype=np.float32)[panel[law]]


def test_wrong_sign_relation_ties_and_count_replay():
    p = protocol("smoke", "Q8")
    book, _, diag, _ = streams(p)
    panel = diag[32]
    n = len(panel["site"])
    z = perfect(panel, "Q8", 8)

    def score():
        return summarize({"Q-Q8": {"32": z}}, {32: panel}, book, p)[0]["Q-Q8"]["32"]

    assert score()["sign_among_errors"]["rate"] is None
    ids = book["Q8"].argsort()[panel["Q8"][[0, n]]]
    z[[0, n]] = np.eye(8)[book["Q8"][ids ^ 2]]
    assert score()["sign_among_errors"] == {"hits": 1, "n": 1, "rate": 1.0}
    z[1] = 0.0
    assert score()["sign_among_errors"]["rate"] == 0.5
    assert score()["both"]["hits"] == n - 2
    fake = np.zeros_like(z)
    fake[[2, n + 2]] = z[[2, n + 2]]
    report = count_replay(build("C", p), panel, fake)
    assert set(report) == {"2"} and report["2"]["left_margin"] == 1


def test_paired_bootstrap_and_verdict():
    a, b = PRIMARY
    hits = {arm: np.ones(2304, dtype=bool) for arm in ARMS}
    key = f"{a}-{b}"
    ceiling = intervals(hits, np.random.default_rng(77), 10)[key]
    assert ceiling["joint_ceiling"] and ceiling["extra_losses_to_margin"] == 24
    hits[a][:23] = False
    hits[b][23:26] = False
    rng = np.random.default_rng(17)
    ref = np.random.default_rng(17)
    for _ in range(2):
        table = intervals(hits, rng, 205)
        assert len(table) == 5
        row = table[key]
        assert row["counts"] == {"00": 0, "01": 23, "10": 3, "11": 2278}
        idx = ref.integers(2304, size=(205, 2304))
        delta = (hits[a].astype(int) - hits[b])[idx].mean(1)
        np.testing.assert_allclose(
            [row["lo_pp"], row["hi_pp"]], np.percentile(delta, [2.5, 97.5]) * 100
        )
        assert row["extra_losses_to_margin"] == 4
    yes = dict.fromkeys(ARMS, True)
    assert decide("D4", yes, yes, -1.0, False) == "retention_miss"
    assert decide("S3", yes, yes, -0.999, False) == "retained"
    assert decide("D4", {**yes, b: False}, yes, 0.0, False) == "inconclusive_reference"
    assert decide("D4", yes, {**yes, a: False}, 0.0, False) == "inconclusive_control"
    assert decide("D4", yes, yes, 0.0, True) == "review_commuting_pair"
    assert decide("Q8", yes, yes, 0.0, False) == "diagnostic_only"
    cells = {(t, r): "retained" for t in ("D4", "S3") for r in (1, 2)}
    assert across(cells)["cross_task_retained"]
    cells["S3", 2] = "retention_miss"
    assert not across(cells)["cross_task_retained"]
    with pytest.raises(ValueError):
        across({**cells, ("Q8", 1): "retained"})


def test_control_gates_and_stress():
    p = protocol("smoke", "D4")
    book, _, diag, test = streams(p)
    raw = {
        f"{a}-{law}": {str(n): perfect(panel, law, 8) for n, panel in test.items()}
        for a in ARMS
        for law in p["laws"]
    }
    small = {
        f"C-{law}": {str(n): perfect(panel, law, 8) for n, panel in diag.items()}
        for law in p["laws"]
    }
    assert diagnostic(small, diag, book, p)["gate"] == "review_commuting_pair"
    for z in small["C-group"].values():
        z.fill(0)
    assert diagnostic(small, diag, book, p)["gate"] == "expand"
    small["C-cyclic"]["8"].fill(0)
    assert diagnostic(small, diag, book, p)["gate"] == "diagnose_positive_control"
    for z in raw["C-group"].values():
        z.fill(0)
    raw["SO3x4-group"]["512"].fill(0)
    assert final(raw, test, book, p)["verdict"] == "retained"
    raw["SO3x4-group"]["64"].fill(0)
    assert final(raw, test, book, p)["verdict"] == "retention_miss"


def test_smoke_receipts_replay_and_parity(tmp_path):
    out = tmp_path / "smoke"
    receipt = run(out, "smoke", "Q8", pin())
    assert verify(out, receipt)["verdict"] == "smoke_only"
    diag = replay(out, receipt)["diagnostic_only"]
    assert len(diag) == 22 and all(d["max_abs_logit"] == 0 for d in diag.values())
    file = out / "SO3x4-probe.npz"
    saved = arrays(file)
    saved["32-tree"][0, 0] += 1
    np.savez(file, **saved)
    with pytest.raises(ValueError, match="seal"):
        verify(out, receipt)
    report = read(out / "report.json")
    report["files"][file.name] = sha(file)
    write(out / "report.json", report)
    with pytest.raises(ValueError, match="parity"):
        verify(out, sha(out / "report.json"))


def test_disposable_control_stop_and_linkage(tmp_path, monkeypatch):
    def fixture(mode, task, rep=None):
        p = protocol("smoke", task)
        return dict(p, mode=mode, rep=rep, seed=p["seed"] + (1 if mode == "probe" else 2))

    monkeypatch.setattr(runner, "protocol", fixture)
    probe = tmp_path / "probe-fixture"
    screen = tmp_path / "screen-fixture"
    task = "S3"
    digest = run(probe, "probe", task, pin())
    with pytest.raises(ValueError, match="linkage"):
        run(screen, "screen", "D4", pin(), 1, probe, digest)
    receipt = run(screen, "screen", task, pin(), 1, probe, digest)
    assert verify(screen, receipt, digest)["verdict"] == "diagnose_positive_control"
    assert not list(screen.glob("*-test.npz"))
    with pytest.raises(ValueError, match="required"):
        verify(screen, receipt, "bad")
    entry = (screen, receipt, digest)
    with pytest.raises(ValueError, match="unexpected cell"):
        compare([entry, entry])
    with pytest.raises(ValueError, match="recount"):
        scores = read(screen / "scores.json")
        scores["diagnostic"]["Q-group"]["8"]["ties"] += 1
        write(screen / "scores.json", scores)
        report = read(screen / "report.json")
        report["files"]["scores.json"] = sha(screen / "scores.json")
        write(screen / "report.json", report)
        verify(screen, sha(screen / "report.json"), digest)


def test_cost_projection_and_invalid_samples():
    train = {str(n): {"counted_flops": 10, "step_s": 0.5} for n in c3.WARM + c3.LENGTHS}
    times = {
        str(n): {
            "serial_s": 2.0,
            "table_s": 1.0,
            "head_s": 0.5,
            "tree_table_s": 1.0,
            "prefix_s": 5.0,
            "tree_s": 4.0,
        }
        for n in c3.LENGTHS + c3.LONG
    }
    measurements = {arm: {"train": train, "eval": times, "peak_bytes": 100} for arm in ARMS}
    for task in TASKS:
        estimate = runner.estimate(measurements, protocol("probe", task))
        batches = 32 if task == "Q8" else 36
        assert estimate["per_arm"]["SO3x4"]["counted_flops"] == 12500
        assert estimate["four_fit_train_s"] == 4 * 625
        assert estimate["two_expanded_cells_s"] == 24 * (625 + 9 * 3 * batches)
    times["512"]["table_s"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        runner.estimate(measurements, protocol("probe", "D4"))


def test_comparison_requires_matching_probes(monkeypatch):
    def checked(path, report_sha, probe_sha):
        task, rep = path.name.split("-")
        return {"mode": "screen", "task": task, "rep": int(rep), "verdict": "retained"}

    monkeypatch.setattr(runner, "verify", checked)
    entries = [(f"{t}-{r}", "digest", t) for t in ("D4", "S3") for r in (1, 2)]
    assert compare(entries)["cross_task_retained"]
    with pytest.raises(ValueError, match="inconsistent probes"):
        compare([*entries[:-1], ("S3-2", "digest", "other")])
    with pytest.raises(ValueError, match="unexpected cell"):
        compare([*entries, ("Q8-1", "digest", "Q8")])
