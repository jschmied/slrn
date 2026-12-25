"""DeltaProduct algebra, stream parity, gates and evidence checks (CPU only)."""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from data.dihedral import alphabet
from eval.deltaproduct import decide, final, intervals
from slrn import deltaproduct as dp
from slrn import deltaproduct_reference as reference
from slrn import deltaproduct_run as run
from slrn.deltaproduct_diagnostics import relations
from slrn.track_b_run import sha, write


@pytest.mark.parametrize("task", ["D4", "S3"])
def test_accounting_and_paired_draws(task):
    p = run.protocol("smoke", task)
    a, b, c = [dp.build(k, p) for k in dp.SHAPES]
    for model, (params, size, cost) in zip(
        (a, b, c),
        (((212, 204), 720, 48), ((140, 132), 432, 24), ((146, 138), 456, 48)),
        strict=True,
    ):
        counts = dp.resources(model.kind, p["classes"])
        assert counts["parameters"] == params[int(task == "S3")]
        assert counts["state_bytes"] == 48 and counts["step_mac"] == cost
        assert counts["table_bytes"] == size == sum(x.numel() * 4 for x in model.transitions())
        assert counts["dense_table_bytes"] == sum(x.numel() * 4 for x in model.transitions(True))
        assert torch.equal(model.head.weight, a.head.weight)
        torch.testing.assert_close(model.start.norm(), torch.tensor(1.0))
        torch.testing.assert_close(model.beta(), torch.full_like(model.U, 1.99))
    assert torch.equal(a.Q, b.Q)
    for k in ("W", "V", "U"):
        assert torch.equal(getattr(a, k)[:1], getattr(b, k))


def independent(model, x):
    h = model.start.expand(len(x), -1, -1, -1)
    for token in x.T:
        for j in range(len(model.W)):
            k = F.normalize(F.silu(model.W[j][:, :, token].permute(2, 0, 1)), dim=-1)
            v = model.V[j][:, :, token].permute(2, 0, 1)
            b = 2 * model.U[j][:, :, token].permute(2, 0, 1).sigmoid()
            a = torch.eye(3) - torch.einsum("bmi,bmj->bmij", k * b, k)
            h = a @ h + torch.einsum("bmi,bmj->bmij", k, b * v)
    q = F.normalize(F.silu(model.Q[:, :, x[:, -1]].permute(2, 0, 1)), dim=-1)
    z = torch.einsum("bmid,bmi->bmd", h, q).flatten(1)
    return h, 4 * z @ F.normalize(model.head.weight, dim=1).T


@pytest.mark.parametrize("arm", dp.SHAPES)
def test_affine_gradients(arm):
    model = dp.build(arm, run.protocol("smoke", "D4")).double()
    x = torch.tensor([[0, 1, 2, 3, 4, 5, 0], [1, 1, 4, 2, 0, 5, 3]])
    h, z = independent(model, x)

    def gradients(logits):
        return torch.autograd.grad(logits.square().sum(), tuple(model.parameters()))

    expected = gradients(z)
    for path in ("serial", "tree", "prefix"):
        table = model.transitions(path != "serial")
        states = model.states(x, table[0], path)
        out = model.scan(x, table) if path == "prefix" else model(x, tree=path == "tree")
        for actual, want in zip((states, out, *gradients(out)), (h, z, *expected), strict=True):
            torch.testing.assert_close(actual, want, rtol=1e-8, atol=1e-8)
    assert torch.equal(model(x), model(x))
    if arm == "DP2":
        steps, _ = model.transitions()
        assert not torch.allclose(h, dp.serial(x, model.start, steps.flip(1)))
        assert not torch.allclose(
            dp.affine(steps)[..., 3:],
            dp.affine(steps[:, :1])[..., 3:] + dp.affine(steps[:, 1:])[..., 3:],
        )


@pytest.mark.parametrize("n", [3, 4])
def test_exact_lifted_actions(n):
    model = dp.DeltaProduct("DP2", 2 * n).double()
    # Rotation about z, or a half turn about the planar reflection axis.
    steps = torch.zeros(6, 2, 2, 6, dtype=torch.double)
    steps[..., -1] = 2
    for i, g in enumerate(alphabet(n)[0]):
        theta = (g // 2) * math.pi / n
        normals = (
            [[0, 0, 1], [-math.sin(theta), math.cos(theta), 0]]
            if g % 2
            else [[1, 0, 0], [math.cos(theta), math.sin(theta), 0]]
        )
        steps[i, :, :, :3] = torch.tensor(normals, dtype=torch.double)[:, None, :]
    ops = dp.affine(steps)
    stats = relations(ops, n)
    for v in [stats["product"], *stats["direct"], stats["r_ri"], stats["srs"]]:
        assert v["linear"]["max"] < 1e-12 and v["write"]["max"] == 0
    q = F.normalize(torch.tensor([1.0, 0.0, 1.0], dtype=torch.double), dim=0).expand(1, 2, 3)
    orbit = []
    for g in range(2 * n):
        word = [2] * (g % 2) + [0] * (g // 2) or [2, 2]
        h = dp.serial(torch.tensor([word]), model.start, steps)
        orbit.append(dp.readout(h, q)[0])
    z = torch.stack(orbit)
    assert torch.equal((z @ F.normalize(z).T).argmax(1), torch.arange(2 * n))


def test_norm_and_gate_guards():
    model = dp.DeltaProduct("DP2", 8)
    b = model.beta().detach().numpy()[None]
    run.check_gates({"beta": b, "eigen": 1 - b}, model, model, 0)
    with pytest.raises(ValueError, match="trajectory"):
        run.check_gates({"beta": b, "eigen": b}, model, model, 0)
    with torch.no_grad():
        model.W[0, 0, :, 0].zero_()
    with pytest.raises(ValueError, match="norm"):
        model.transitions()


def test_intervals_and_control_qualification():
    hits = {a: np.ones(2304, dtype=bool) for a in dp.ARMS}
    row = intervals(hits, np.random.default_rng(42), 100)["DP2-SO4x3"]
    assert row["joint_ceiling"] and row["degenerate"] and row["extra_losses_to_margin"] == 24
    hits["DP2"][:24] = False
    hits["SO4x3"][50:52] = False
    row = intervals(hits, np.random.default_rng(12), 107)["DP2-SO4x3"]
    ix = np.random.default_rng(12).integers(2304, size=(107, 2304))
    delta = hits["DP2"].astype(int) - hits["SO4x3"]
    np.testing.assert_allclose(
        [row["lo_pp"], row["hi_pp"]], np.percentile(100 * delta[ix].mean(1), [2.5, 97.5])
    )
    assert row["counts"] == {"10": 2, "01": 24, "11": 2278, "00": 0}
    yes = {k: k != "DP1" for k in dp.ARMS}
    assert decide(yes, yes, -1, False) == "retention_miss"
    assert decide(yes, yes, -0.999, False) == "retained"
    assert decide(yes, {**yes, "DP2": False}, 0, False) == "inconclusive_control"
    assert decide({**yes, "SO4x3": False}, yes, 0, False) == "inconclusive_reference"


def test_recount_and_stress():
    p = run.protocol("smoke", "S3")
    book, _, _, panels = run.streams(p)
    raw = {
        f"{a}-{law}": {str(n): np.eye(6)[v[law]] for n, v in panels.items()}
        for a in dp.ARMS
        for law in p["laws"]
    }
    for logits in raw["C-group"].values():
        logits.fill(0)
    raw["DP2-group"]["512"].fill(0)
    raw["DP1-cyclic"]["256"].fill(0)
    result = final(raw, panels, book, p)
    assert result["verdict"] == "retained"
    assert result["final"]["DP2-group"]["512"]["ties"] == 864
    assert not result["contrasts"]["256"]["DP2-DP1"]["controls_pass"]
    raw["DP2-cyclic"]["256"].fill(0)
    assert final(raw, panels, book, p)["verdict"] == "inconclusive_control"


def test_signed_zero_seal_and_scope(tmp_path, monkeypatch):
    p = run.protocol("screen", "S3", 2)
    root = tmp_path / "old"
    root.mkdir()
    new = tmp_path / "new"
    new.mkdir()
    arr = {str(n): np.zeros((6912, 6), dtype="<f4") for n in p["lengths"]}
    files = {}
    for arm in dp.REFERENCES:
        for law in p["laws"]:
            name = f"{arm}-{law}-test.npz"
            for path in (root, new):
                np.savez(path / name, **arr)
            files[name] = sha(root / name)
    monkeypatch.setattr(reference, "source", lambda *_: (root, files))
    assert len(reference.check(None, new, p, {})["matches"]) == 54
    arr["512"][3, 2] = -0.0
    np.savez(new / "Q-cyclic-test.npz", **arr)
    with pytest.raises(ValueError, match="837400 Q cyclic L=512 .*row 3 class 2"):
        reference.check(None, new, p, {})
    del arr["512"]
    np.savez(new / "Q-cyclic-test.npz", **arr)
    with pytest.raises(ValueError, match="length keys"):
        reference.check(None, new, p, {})


def test_closed_gate_and_tamper(tmp_path):
    p = run.protocol("smoke", "D4")
    data = run.streams(p)
    files = {}
    plan = {**p, "mode": "screen"}
    rows = run.run_fits(plan, data, files.__setitem__, files.__getitem__, lambda *args, **kw: None)
    assert len(rows) == 4 and not any(k.endswith("-test") for k in files)
    scores = run.recount_fits(files.__getitem__, plan, data, rows, tmp_path, None)
    assert scores["verdict"] == "diagnose_positive_control"
    files["Q-group-initial"]["raw"].fill(0)
    with pytest.raises(ValueError, match="initial weights"):
        run.recount_fits(files.__getitem__, plan, data, rows, tmp_path, None)


def test_report_and_task_pins(tmp_path):
    with pytest.raises(ValueError):
        run.protocol("screen", "Q8", 1)
    with pytest.raises(ValueError):
        run.protocol("screen", "S3", 3)
    p = run.protocol("screen", "D4", 1)
    write(tmp_path / "report.json", {})
    with pytest.raises(ValueError, match="report seal"):
        run.verify(tmp_path, "wrong")
    with pytest.raises(ValueError, match="required"):
        run.check_probe(p, None, None)
    with pytest.raises(ValueError, match="lanes-root"):
        reference.source(None, p, {})
    assert len(reference.REPORTS) == 4
    for value in reference.REPORTS.values():
        assert value in (run.ROOT / "docs/track-b-deltaproduct.md").read_text()


def test_compare(monkeypatch):
    def checked(path, *args):
        task, rep = path.name.split("-")
        return {"mode": "screen", "task": task, "rep": int(rep), "verdict": "retained"}

    monkeypatch.setattr(run, "verify", checked)
    entries = [(f"{t}-{r}", "hash", t) for t in run.TASKS for r in (1, 2)]
    assert run.compare(entries, None)["cross_task_retained"]
    with pytest.raises(ValueError, match="inconsistent probes"):
        run.compare([*entries[:-1], ("S3-2", "hash", "other")], None)
    with pytest.raises(ValueError, match="four primary"):
        run.compare(entries[:-1], None)
