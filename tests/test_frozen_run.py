"""Admission, provenance, fail-closed behavior and accounting without a device."""

import json
import subprocess
import sys
from functools import partial

import pytest

from slrn import frozen_run as f
from slrn import wide_run


def check():
    pass


def test_protocol_and_no_device_import():
    assert f.STAGES == ("preflight", "screen")
    assert (
        f.functional_run._digest(f.plan())
        == "517fddceabf92e4ad8fd82a38d39456273e502a0f098bc5841816e9503b395b7"
    )
    assert f.functional_run._digest(wide_run.plan()) == f.WIDE_PLAN
    assert (
        {k: v[2] for k, v in f.LIMITS.items()}
        == f.plan()["reservations"]
        == dict.fromkeys(f.STAGES, 0)
    )
    assert (
        sum(f.forecast("screen", {s.name: 8 for s in wide_run.SPECS}).values())
        == 6 * (4 * 4096 + 3 * 1024) + 3 * 512 * 6
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from slrn import frozen_run
from eval import frozen_natural, frozen_order
assert 'torch' not in sys.modules
""",
        ],
        check=True,
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "wide"
    previous = None
    hashes = {}
    for name in f.REPORTS:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "attempt.json").write_text("{}")
        if name == "fit":
            (folder / "checkpoint.pt").write_bytes(b"fixture")
        r = {
            "commit": f.WIDE_COMMIT,
            "plan": wide_run.plan(),
            "passed": True,
            "attempt": {"stage": name, "prior_sha256": previous, "config_sha256": f.WIDE_PLAN},
            "files": f.guard.inventory(folder),
            "environment": {"device": "NVIDIA GB10"},
            "probe": {
                "arms": {s.name: {"eval_forward": {"seconds": 0.01}} for s in wide_run.SPECS}
            },
        }
        path = folder / "report.json"
        path.write_text(json.dumps(r))
        previous = hashes[name] = f.guard.checksum(path)
    monkeypatch.setattr(f, "REPORTS", hashes)
    return root


@pytest.mark.parametrize("stage", list(f.REPORTS))
def test_exact_wide_bytes(source, stage):
    assert set(f.reports(source)) == set(f.REPORTS)
    p = source / stage / "report.json"
    saved = p.read_bytes()
    p.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="digest"):
        f.reports(source)
    p.rename(p.with_suffix(".backup"))
    p.symlink_to(p.with_suffix(".backup"))
    with pytest.raises(ValueError, match="linked"):
        f.reports(source)


def test_checkpoint_inventory_before_restore(source, monkeypatch):
    seen = []
    monkeypatch.setattr(wide_run, "_fit", lambda folder, report: seen.append(folder))
    f.authenticate(source, check)
    (source / "fit/checkpoint.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fit artifacts"):
        f.authenticate(source, check)
    assert seen == [source / "fit"]


def test_dispatch_refusals(tmp_path, source):
    def cli(stage="preflight", root=tmp_path / "frozen", ticket="t", seconds="900", *extra):
        f.main(
            [
                "--root",
                str(root),
                "--stage",
                stage,
                "--wide-root",
                str(source),
                "--dispatcher-id",
                ticket,
                "--remaining-seconds",
                seconds,
                *extra,
            ]
        )

    with pytest.raises(ValueError, match="separate"):
        cli(root=source / "sub")
    with pytest.raises(TimeoutError):
        cli(seconds="40")
    with pytest.raises(ValueError, match="allocation"):
        cli(ticket=" ")
    with pytest.raises(ValueError, match="unexpected prior"):
        cli("preflight", tmp_path / "frozen", "t", "900", "--prior-sha256", "a" * 64)
    with pytest.raises(FileNotFoundError):
        cli("screen", seconds="3600")
    assert not (tmp_path / "frozen").exists()


def test_preflight_chain(tmp_path, source):
    records = f.reports(source)
    stage = tmp_path / "preflight"
    stage.mkdir()
    attempt = {
        "stage": "preflight",
        "prior_sha256": None,
        "max_seconds": 900,
        "cleanup_s": f.guard.CLEANUP,
        "config_sha256": f.functional_run._digest(f.plan()),
        "device_forecast": {},
        "reserved_positions": 0,
    }
    (stage / "attempt.json").write_text(json.dumps(attempt))
    report = {
        "attempt": attempt,
        "files": f.guard.inventory(stage),
        "environment": records["fit"]["environment"],
        "plan": f.plan(),
        "reserved_total": 0,
        "commit": "a" * 40,
        "probe": f.rates(records),
        "write_parity": True,
        "prefix_sha256": f.PREFIX,
        "passed": True,
    }
    verify = partial(f.validate, wide=records, check=check)

    def admit(r):
        path = stage / "report.json"
        path.write_text(json.dumps(r))
        return f.prior(tmp_path, "screen", f.guard.checksum(path), verify=verify)

    assert admit(report) == {"preflight": report}
    for key, value in (
        ("reserved_total", 1),
        ("write_parity", False),
        ("probe", {}),
        ("passed", False),
        ("prefix_sha256", "b" * 64),
        ("plan", {}),
        ("environment", {}),
    ):
        with pytest.raises(ValueError):
            admit({**report, key: value})
    with pytest.raises(ValueError, match="checksum"):
        f.prior(tmp_path, "screen", "a" * 64, verify=verify)
    (stage / "extra").touch()
    with pytest.raises(ValueError):
        admit(report)
