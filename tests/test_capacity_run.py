"""Private capacity runner admission, probe, fake-clock fit and binding checks."""

import json
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import pytest
from test_wide_train import _binding, check, streams  # noqa: F401

from slrn import capacity_run as job
from slrn import capacity_stage as stage
from slrn import cg_k_preflight as probe
from slrn import gain, sweep_d0, wide_train
from slrn.sweep_config import CapacitySpec, Spec


def test_plan():
    assert (
        job.functional_run._digest(job.plan())
        == "b13a530128ef066da140c3778a77940e1ac914f680842f861501ff17ffa46025"
    )
    assert job._reserved("preflight") == 221184
    assert job._reserved("screen") == 24231936
    assert job.AVAILABLE - job._reserved("screen") == 2432
    assert [s.state_bytes for s in job.SPECS] == [4096] * 6
    assert len({s.name for s in job.SPECS + job.wide_run.SPECS}) == 12
    for s in job.SPECS:
        with pytest.raises(ValueError):
            Spec(**asdict(s))
        with pytest.raises(ValueError):
            replace(s, key_dim=32, value_dim=32)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;from slrn import capacity_run; from eval import capacity_control, capacity_screen; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_admission(tmp_path, monkeypatch):
    src = tmp_path / "wide"
    src.mkdir()
    args = SimpleNamespace(
        wide_root=src,
        root=tmp_path / "attempt",
        stage="preflight",
        remaining_seconds=1800,
        dispatcher_id="test",
        prior_sha256=None,
    )
    with pytest.raises(ValueError, match="wide preflight"):
        job.dispatch(args)
    monkeypatch.setattr(job.frozen_run, "authenticate", lambda *_: {})
    args.remaining_seconds = 600
    with pytest.raises(TimeoutError):
        job.dispatch(args)
    args.remaining_seconds = 1800
    args.prior_sha256 = "a" * 64
    with pytest.raises(ValueError, match="prior"):
        job.dispatch(args)
    assert not args.root.exists()
    args.root = src / "sub"
    with pytest.raises(ValueError, match="separate"):
        job.dispatch(args)


def test_probes(tmp_path, monkeypatch):
    # Exercise all six real CPU fixture probes. Substitute the pilot and timing boundaries.
    calls = []

    def calibrate(check, *, family, factory):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(11)
            model = factory(
                calibration={"gains": [1.0, 1.0], "fp32_bits": ["3f800000"] * 2}, check=check
            )
        calls.append(model.name)
        assert all(b.memory.state_shape == (64, 16) for b in model.blocks)
        original = gain.load_record()
        return dict(
            version=job.NAMESPACE,
            arm=model.name,
            family=family,
            pilot_sha256=gain.RECORD_SHA256,
            **{k: original[k] for k in ("init_seed", "seeds", "input_sha256", "m0")},
            positions=98304,
            sequential=[x / 10 for x in original["m0"]],
            replay=original["m0"],
            gains=[10.0, 10.0],
            fp32_bits=["41200000"] * 2,
        )

    monkeypatch.setattr(sweep_d0, "calibrate", calibrate)
    monkeypatch.setattr(probe, "_DEVICE", "cpu")
    monkeypatch.setattr(
        probe,
        "_measure",
        lambda fn: (fn(), {"seconds": 0.01, "peak_allocated_bytes": 1, "peak_reserved_bytes": 2}),
    )
    p = stage._probe(tmp_path, check)
    assert calls == [job.DELTAS[0]]
    src = {
        old.name: p["arms"][s.name] for old, s in zip(job.wide_run.SPECS, job.SPECS, strict=True)
    }
    wide = {"preflight": {"probe": {"arms": src, "device": "cpu"}}}
    report = {"probe": p, "archive": {"backbone_sha256": "a" * 64}}
    job._probe(report, wide)
    assert set(job.forecast("fit", p, wide=wide)) == set(p["arms"])
    costs = job.forecast("screen", p, wide=wide)
    assert len(costs) == 12 and set(costs.values()) == {81.92}
    # Alter one arm while keeping the local gain and replay individually valid.
    arm = p["arms"][job.DELTAS[-1]]
    arm["calibration"] = dict(arm["calibration"], sequential=[1.0, 1.0])
    with pytest.raises(ValueError, match="shared pilot"):
        job._probe(report, wide)
    with pytest.raises(ValueError, match="invalid capacity pilot"):
        job._pilot(arm["calibration"])


@dataclass(frozen=True)
class Mini(CapacitySpec):
    def __post_init__(self):
        assert self.updates == 1 and self.state_bytes == 4096


def test_pairs_and_restore(tmp_path, streams, monkeypatch):  # noqa: F811
    specs = tuple(Mini(**{**asdict(s), "updates": 1}) for s in job.SPECS)
    monkeypatch.setattr(job, "SPECS", specs)
    report = {
        "commit": "a" * 40,
        "attempt": {"config_sha256": "b" * 64, "prior_sha256": "c" * 64},
        "cpu_sha256": "d" * 64,
        "previous_screen_sha256": "e" * 64,
    }
    rows = {seed: wide_train.batches(seed, check) for seed in (125, 126, 127)}
    wide = {"fit": {"streams": {str(k): wide_train.metadata(v) for k, v in rows.items()}}}
    arms = {s.name: _binding(s, rows[s.seed + 100]) for s in specs}
    streams[1].clear()
    stage._fit(tmp_path, report, {"arms": arms}, wide, check)
    assert streams[1] == [125, 126, 127]
    assert len(report["fit"]) == 6
    for spec in specs:
        receipt = report["fit"][spec.name]
        assert receipt["state_bytes_per_block"] == [4096, 4096]
        binding = json.loads(json.dumps(receipt["binding"]))
        model, verified = wide_train.restore(tmp_path / spec.name, binding, check, spec=spec)
        assert not model.training and verified["binding"] == binding
        binding["spec"]["key_dim"] = 32
        with pytest.raises(ValueError, match="binding"):
            wide_train.restore(tmp_path / spec.name, binding, check, spec=spec)


def test_wrong_stream_stops_before_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(wide_train, "batches", lambda seed, check: seed)
    monkeypatch.setattr(wide_train, "metadata", lambda seed: {"data_seed": seed + 1})
    wide = {"fit": {"streams": {"125": {"data_seed": 125}}}}
    with pytest.raises(ValueError, match="stream"):
        stage._fit(tmp_path, {}, {}, wide, check)
    assert not list(tmp_path.iterdir())
