"""Local fixtures only. No dependency on retained checkpoints, GPU or ledger."""

import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from slrn import ec4, orl3
from slrn import orl3_bench as b
from slrn import orl3_controls as ctrl
from slrn import orl3_data as d
from slrn import orl3_engines as eng
from slrn.orl3_native import straight, validate_graph
from slrn.orl3_worker import fits_memory, measure


def core():
    m = ec4.build_model("B6b-A", 891601, "cpu").eval().requires_grad_(False)
    m.state_embed.weight.copy_(torch.eye(12, 8))
    m.decoder.weight.copy_(torch.eye(8, 12))
    return m


def fixture():
    return [
        d.pack(bytes([x ^ ((a + c) % 7 + 1) for x in range(8) for a in range(3)]), d.identifier(c))
        for c in range(6)
    ]


@pytest.fixture
def records():
    return {
        (i, c, l): d.pack(r[48:72], d.identifier(i, c, l))
        for i in range(8)
        for c, r in enumerate(fixture())
        for l in d.LABELS
    }


@pytest.mark.parametrize("visibility", [None, "2,5"])
def test_formal_intake_keeps_device_visibility(tmp_path, monkeypatch, records, visibility):
    # Simulate the intake dependencies, including a fresh import of any launcher.
    monkeypatch.delitem(sys.modules, "slrn.orl1", raising=False)
    if visibility is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
    monkeypatch.setattr(d, "DEV", 101)
    monkeypatch.setattr(d, "TEST", 102)
    ledger = tmp_path / "ledger"
    original = "101 RESERVED\n102 RESERVED\n"
    ledger.write_text(original)
    args = SimpleNamespace(
        smoke=False,
        raw=ledger,
        smoke_report=ledger,
        exposure_log=ledger,
        stage1_root=tmp_path,
        core_root=tmp_path,
        x1_root=tmp_path,
    )
    ctx = MagicMock()
    ctx.Pool.return_value.__enter__.return_value.apply.return_value = ({}, {})
    monkeypatch.setattr(orl3.mp, "get_context", lambda mode: ctx)
    monkeypatch.setattr(d, "export", lambda path: (records, bytes(48)))
    monkeypatch.setattr(eng, "build", lambda root: {})
    meta = {"environment": {}}
    saved = {"complete": True, "smoke": True, "recounted": True, "meta": meta}
    monkeypatch.setattr(orl3, "json_file", lambda path: saved)
    monkeypatch.setattr(orl3, "recount", lambda path: {"spec": {"costs": {}}})
    monkeypatch.setattr(b, "project", lambda spec: {"fits": True})
    orl3.intake(args, meta, tmp_path)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visibility
    assert "slrn.orl1" not in sys.modules
    assert ledger.read_text() == original
    assert d.reservations(ledger, [102])["102"] == meta["reservations"]["102"]
    ledger.write_text(original + "102 DRAWN\n")
    with pytest.raises(ValueError, match="already drawn"):
        d.reservations(ledger, [102])


def test_checkpoint_plan_devices(tmp_path, monkeypatch):
    from slrn import ec4_run

    pins = {}
    for line in d.DESIGN.read_text().splitlines():
        if line.startswith("89160") and len(line.split()) == 2:
            seed, digest = line.split()
            pins[int(seed)] = digest
            cell = tmp_path / f"ec5-x1-{seed}-B6b-A"
            cell.mkdir()
            plan = {
                "seed": int(seed),
                "core_arm": "B6b-A",
                "smoke": False,
                "core_final_sha256": digest,
                "stage1_manifest_sha256": d.S1,
            }
            (cell / "plan.json").write_text(json.dumps(plan))
            (cell / "report.json").write_text(json.dumps({"plan": plan}))

    def verify(s2, arms, *, probe_device, stage1_root):
        assert probe_device is None and arms == ("B6b-A",)
        assert s2 == tmp_path and stage1_root == tmp_path
        return {
            "stage1_manifest_sha256": d.S1,
            "final_shas": {(k, "B6b-A"): v for k, v in pins.items()},
        }

    real_sha = d.sha

    def sha(path):
        if path.name == "final.pt":
            return pins[int(path.parent.name.split("-")[2])]
        return real_sha(path)

    monkeypatch.setattr(d, "sha", sha)
    monkeypatch.setattr(ec4_run, "verify_stage2_parity_eligibility", verify)
    assert d.checkpoints(tmp_path, tmp_path, tmp_path) == pins
    pins[891601] = "0" * 64
    with pytest.raises(ValueError, match="ec5-x1-891601"):
        d.checkpoints(tmp_path, tmp_path, tmp_path)


def test_memory_caps():
    gib = 1 << 30
    assert fits_memory(6 * gib, 2 * gib)
    assert fits_memory(4 * gib, 4 * gib)
    assert not fits_memory(6 * gib + 1, gib)
    assert not fits_memory(gib, 4 * gib + 1)
    assert not fits_memory(5 * gib, 3 * gib + 1)


def test_validator():
    a = d.rows([d.request(4, []), d.request(3, [0]), d.request(4, [2, 0, 1])])
    graph = straight(a)
    validate_graph(a, graph)
    graph[1, 1, 1] = 1
    with pytest.raises(d.Invalid):
        validate_graph(a, graph)
    r = fixture()[0]
    with pytest.raises(d.Invalid):
        d.decode(r, d.binding(r), {})
    with pytest.raises(d.Invalid):
        d.allow([r, r])
    d.validate(a)
    with pytest.raises(d.Invalid):
        d.validate(a[:, 1:])
    broken = a.copy()
    broken[0, -1] = 2
    with pytest.raises(d.Invalid):
        d.validate(broken)


def test_fixture(records, tmp_path, monkeypatch):
    path = tmp_path / "trace.gz"
    tape = b.Tape(path, True)
    data, _, order, ban, h = b.fixture(tape, records, d.SMOKE, True)
    tape.close()
    assert len(data) == 24 and ban and len(order) == 24
    for i in range(4):
        assert np.array_equal(data[i, 4][1], data[i, 5][1])
    monkeypatch.setattr(d, "make_split", None)
    tape = b.Tape(path)
    assert b.fixture(tape, records, d.SMOKE, True)[-1] == h
    tape.close()
    assert len(b.breakdown(data)) == 24 * 16


def test_stock_forward():
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rs = fixture()
        tiles = [d.requests(d.SMOKE, 0, i, set())[:64] for i in range(6)]
        perms = [d.permutations(d.SMOKE, 0, i, 5) for i in range(6)]
        report = ctrl.controls(
            eng.NATIVE[0], None, core(), rs, tiles, perms, [[r, r] for r in rs], bytes(48)
        )
        assert report["audit"] == b.intervention_hashes(rs, tiles, perms, [[r, r] for r in rs])
        assert report["selector"] and report["distinguishing"] and report["retained"] == 5
        a = d.requests(d.SMOKE, 0, 0, set())
        for s in eng.NATIVE[:2]:
            obj = eng.install(s, None, core(), rs[0], d.binding(rs[0]), d.allow(rs))
            ctrl.check_result(rs[0], a, obj.run(a, True))
            assert (
                measure(s, None, core(), rs[0], a, 1, (d.binding(rs[0]), d.allow(rs)))["result"]
                == d.oracle(rs[0], a)[0].tobytes().hex()
            )
    finally:
        torch.set_num_threads(old)


@pytest.mark.skipif(
    platform.machine() not in ("aarch64", "arm64") or not shutil.which("c++"),
    reason="requires ARM NEON",
)
def test_compiled_cpu(tmp_path):
    if sys.platform != "linux":
        return _check_compiled_cpu(tmp_path)

    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) < 4:
        # A pre-bound OpenMP runtime may already have pinned the main thread.
        if (
            os.environ.get("OMP_PLACES")
            and os.environ.get("OMP_PROC_BIND", "false").lower() != "false"
        ):
            return _check_compiled_cpu(tmp_path)
        pytest.skip("four allowed CPUs required for the pinned OpenMP grid")

    # Torch can initialize OpenMP during import. Bind before importing it in
    # a clean interpreter, leaving the rest of the pytest session untouched.
    env = os.environ.copy()
    env.update(orl3.ENV, OMP_PROC_BIND="close", OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in cpus))
    path = Path(__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(path.parents[1]), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-B", str(path), str(tmp_path)], env=env, check=True)


def _check_compiled_cpu(tmp_path):
    eng.build(tmp_path, False, "c++")
    libs = eng.Libraries(tmp_path, False)
    rs = fixture()
    a = np.concatenate(
        (d.probes(), d.requests(d.SMOKE, 0, 1, set()), d.rows([d.request(1, [2] * 63)]))
    )
    for s in eng.DIRECT[:1] + eng.CPU:
        obj = eng.install(s, libs, None, rs[2], d.binding(rs[2]), d.allow(rs))
        ctrl.check_result(rs[2], a, obj.run(a, True))
        assert (
            measure(s, libs, None, rs[2], a, 2, (d.binding(rs[2]), d.allow(rs)))["result"]
            == d.oracle(rs[2], a)[0].tobytes().hex()
        )
    tiles = [d.requests(d.SMOKE, 0, i, set())[:64] for i in range(6)]
    perms = [d.permutations(d.SMOKE, 0, i, 5) for i in range(6)]
    assert ctrl.controls(
        eng.CPU[-1], libs, None, rs, tiles, perms, [[r, r] for r in rs], bytes(48)
    )["cell"]


def test_selection():
    entries = [
        [s, size, [[[x] * 3] * 24, [[y] * 3] * 24]]
        for s, size, x, y in [("a", 8, 1, 4), ("b", 8, 2, 2), ("c", 4, 2, 2), ("d", 2, 4, 1)]
    ]
    assert b.choose(entries)["winner"] == "c"


def test_gate():
    native = eng.NATIVE[0]
    ext = (eng.CPU[0], eng.GPU[0])
    arms = (native, *eng.DIRECT, *ext)
    fixed = {s: [0.0] * 8 for s in arms}
    cells = {
        (i, c, q, s): [1 if s == native else 2] * 7
        for i in range(8)
        for c in range(6)
        for q in b.QS
        for s in arms
    }
    series = [(native, eng.DIRECT, cells)]
    assert b.gate(series, fixed, 0, fixed)["decision"] == "CONTINUE"
    assert b.schedule(cells, native, fixed) == []
    cells[1, 0, 64, eng.DIRECT[0]] = [1] * 7
    cells[2, 5, 1024, eng.DIRECT[1]] = [1] * 7
    assert b.schedule(cells, native, fixed) == [1, 2]
    assert b.gate(series, fixed, 0, fixed)["decision"] == "TRANSFER_ONLY"
    cells[1, 0, 64, eng.DIRECT[0]] = [2] * 7
    other = cells.copy()
    series.append((native, ext, other))
    assert b.gate(series, fixed, 0, fixed)["decision"] == "SCOPED_TRANSFER_ADVANTAGE"
    other[0, 1, 64, native] = [2] * 7
    assert b.gate(series, fixed, 0, fixed)["common"] == list(range(1, 2)) + list(range(3, 8))


class Dummy:
    def status(self):
        return {"system": {"pss": 1, "peak_host": 1, "peak_device": 1}}

    def __call__(self, s, block, op, *args):
        if op == "controls":
            rs, tiles, *_ = args
            answers = [
                d.oracle(r, np.concatenate((d.probes(), a))) for r, a in zip(rs, tiles, strict=True)
            ]
            return {
                "setting": s,
                "audit": b.intervention_hashes(*args[:4]),
                "archived": 12,
                "distinguishing": 1,
                "selector": s.startswith("native"),
                "refusals": True,
                "cell": True,
                "substitution": True,
                "retained": 5,
                "transport": 6,
                "changes": [{}, {}],
                "banks": [0] * 6,
                "probe_bytes": [x.tobytes().hex() for x, _ in answers],
                "traces": [x.tobytes().hex() for _, x in answers],
            }
        r, a, *count = args[:-1]
        y, path = d.oracle(r, a)
        return {
            "ns": 16000000,
            "cpu_ns": 1,
            "result": y.tobytes().hex(),
            "trace": path.tobytes().hex(),
            "count": count[0] if count else 1,
            "resident_ms": 1,
            "runtime_bytes": 1,
            "host_io": 2,
        }


def test_smoke_receipt(records, tmp_path, monkeypatch):
    path = tmp_path / "evidence.gz"
    tape = b.Tape(path, Dummy())
    meta = {"clock": b.calibration()}
    result = orl3.smoke(tape, meta, records, bytes(48))
    tape.close()
    assert len(result["spec"]["costs"]) == 84
    assert not b.project(result["spec"], 3600)["fits"]
    monkeypatch.setattr(d, "make_split", None)
    tape = b.Tape(path)
    assert result == orl3.smoke(tape, meta, records, bytes(48))
    tape.close()
    with gzip.open(path, "rt") as src:
        lines = src.readlines()
    row = json.loads(lines[3])
    row[1]["result"] = "00"
    with gzip.open(path, "wt") as dst:
        dst.writelines([*lines[:3], json.dumps(row) + "\n", *lines[4:]])
    tape = b.Tape(path)
    with pytest.raises(ValueError, match="incorrect job"):
        orl3.smoke(tape, meta, records, bytes(48))
    tape.close()


@pytest.mark.parametrize(("scenario", "expected"), [("early", 3), ("reversal", 5), ("together", 5)])
def test_schedules_without_draw(monkeypatch, scenario, expected):
    # No ledger, RNG, model, records or dispatcher. Exercise just the branching.
    seen = []
    sealed = object()
    calibration = object()

    def split(tape, records, root, development, exclude=None):
        return calibration if development else sealed, None, None, None, "hash"

    def select(tape, settings, dev, order, meta):
        assert dev is calibration
        seen.append(settings)
        arms = (eng.NATIVE[0], *eng.DIRECT) if settings == b.FIRST else (eng.CPU[0], eng.GPU[0])
        return {s: {"setup": {"start": 0}} for s in arms}, {}

    def timing(tape, settings, data, *args):
        assert data is sealed
        seen.append(settings)
        return (
            {
                (i, c, q, s): [1 if scenario == "early" or s.startswith("native") else 3] * 7
                for i in range(8)
                for c in range(6)
                for q in b.QS
                for s in settings
            },
            None,
            None,
        )

    monkeypatch.setattr(b, "fixture", split)
    monkeypatch.setattr(b, "warm", lambda *a: None)
    monkeypatch.setattr(b, "controls", lambda *a: None)
    monkeypatch.setattr(b, "breakdown", lambda *a: None)
    monkeypatch.setattr(b, "develop", select)
    monkeypatch.setattr(b, "schedule", lambda *a: [] if scenario == "together" else [0, 1])
    monkeypatch.setattr(b, "rounds", timing)
    monkeypatch.setattr(b, "project", lambda *a, **kw: {"fits": True})
    monkeypatch.setattr(orl3, "forecast", lambda *a, **kw: {"fits": True})
    monkeypatch.setattr(
        orl3, "status", lambda *a: {"native": {"loads": {f"cpu.{891601 + i}": 0 for i in range(8)}}}
    )
    result = orl3.formal(
        None,
        {
            "spec": {"costs": {}, "later_startup": 1},
            "build": {},
            "startup": {},
            "clock": {"floor": 1},
            "export_seconds": 0,
        },
        None,
        None,
    )
    assert len(result["chosen"]) == expected
    if scenario == "early":
        assert b.LATER not in seen and result["gate"]["decision"] == "TRANSFER_ONLY"
    elif scenario == "reversal":
        assert seen[2] == b.LATER and seen[1][0] == seen[3][0] and len(seen) == 4
    else:
        assert seen[1] == b.LATER and len(seen) == 3


if __name__ == "__main__":
    _check_compiled_cpu(Path(sys.argv[1]))
