"""Config freeze, exact reservations, CPU-only probes and a disposable chain."""

import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_c2_run as baseline
from test_cg_k_preflight import cpu as cpu_fixture  # noqa: F401
from test_functional_run import chain  # noqa: F401
from test_sweep_d0 import synthetic  # noqa: F401

from slrn import sweep_config as cfg
from slrn import sweep_preflight
from slrn import sweep_run as job
from slrn import sweep_stage as stage
from slrn.cg_k_run import checksum
from slrn.train import write_json

CONFIG = Path(job.__file__).resolve().parents[1] / "configs/sweep.json"


def test_frozen_plan(tmp_path):
    specs = cfg.load(CONFIG)
    assert len(specs) == 11 and len(cfg.score_specs(specs)) == 12
    assert (
        cfg.fingerprint(specs) == "ddf138682514efc86f145ea89cbdca4c8ead2790a797517e9cdd23bfa8fcb668"
    )
    assert [row[2] for row in cfg.limits(specs).values()] == [716800, 48021504, 0]
    assert cfg.fingerprint(specs) != cfg.fingerprint((replace(specs[0], beta=0.02), *specs[1:]))
    assert [s.name for s in specs if s.state_bytes == 2048] == ["M0-32x16"]
    subprocess.run(
        [sys.executable, "-c", "import sys, slrn.sweep_run; assert 'torch' not in sys.modules"],
        check=True,
    )
    file = tmp_path / "plan.json"
    file.write_text('[{"family":"delta","name":"other","beta":0.07}]')
    assert cfg.load(file) == (cfg.Spec("other", "delta", beta=0.07),)


@pytest.mark.parametrize(
    "row",
    [
        '{"family":"matrix","name":"M0"}',
        '{"family":"matrix","name":"../out"}',
        '{"family":"matrix","name":"xx","name":"yy"}',
        '{"family":"matrix","name":"xx","key_dim":13}',
        '{"family":"matrix","name":"xx","reference":"missing"}',
        '{"family":"delta","name":"xx","alpha":NaN}',
        '{"family":"delta","name":"xx","beta":true}',
        '{"family":"matrix","name":"xx","updates":1954},{"family":"matrix","name":"xx-0977"}',
    ],
)
def test_bad_row(tmp_path, row):
    path = tmp_path / "bad.json"
    path.write_text("[" + row + "]")
    with pytest.raises(ValueError):
        cfg.load(path)


@pytest.mark.usefixtures("cpu_fixture")
def test_wider_values_with_native_key_width(tmp_path):
    spec = cfg.Spec("M0-16x32", "matrix", key_dim=16, value_dim=32)
    result = sweep_preflight.preflight(tmp_path, lambda: None, (spec,))
    assert result["passed"], result.get("error")
    arm = result["arms"][spec.name]
    assert arm["parameters_trainable"] == 2910976 + 16384
    assert arm["eval_forward"]["state_bytes_per_block"] == [2048, 2048]
    assert arm["training"]["exact_resume"]


@pytest.mark.usefixtures("cpu_fixture", "synthetic")
def test_disposable_plan(tmp_path):
    specs = cfg.load(CONFIG)
    p = sweep_preflight.preflight(tmp_path, lambda: None, specs)
    assert p["passed"], (p.get("failed_arm"), p.get("error"))
    arms = p["arms"]
    report = {"probe": p, "archive": {"backbone_sha256": arms["M0-long"]["backbone_sha256"]}}
    assert job._probe(report, specs)
    assert arms["M0-32x16"]["parameters_trainable"] == 2910976 + 8192
    assert arms["M0-8x32"]["parameters_trainable"] == 2910976 + 12288
    assert arms["M0-seed23"]["backbone_sha256"] != arms["M0-long"]["backbone_sha256"]
    assert job.forecast("fit", p, specs=specs)["M0-long"] == 977
    arms["Delta-b10"]["training"]["exact_resume"] = False
    with pytest.raises(ValueError, match="restart"):
        job._probe(report, specs)


def _fixture_fit(path, binding, check, *, spec, prepared):
    assert len(prepared[0]) == spec.updates
    parent = None
    for target in range(977, spec.updates + 1, 977):
        stem = path / f"checkpoint-{target:04d}"
        for suffix in (".pt", ".started"):
            stem.with_suffix(suffix).write_text(stem.name)
        row = {
            "variant": f"{cfg.NAMESPACE}/{spec.name}",
            "seed": spec.seed,
            "data_seed": 22,
            "initial_state_sha256": "init",
            "parameters_trainable": 2910976,
            "state_sha256": "trained",
            "state_bytes_per_block": [1024, 1024],
            "train_queries": 45923 if target == 977 else 91838,
            "updates": target,
            "positions": target * 4096,
            "train_data_hash": "prefix" if target == 977 else "long",
            "binding": binding,
            "steps": [],
            "started_sha256": checksum(stem.with_suffix(".started")),
            "checkpoint_sha256": checksum(stem.with_suffix(".pt")),
            "parent_checkpoint_sha256": parent,
        }
        parent = row["checkpoint_sha256"]
        write_json(stem.with_suffix(".json"), row)
        stem.with_suffix(".sha256").write_text(checksum(stem.with_suffix(".json")))
    return row


def test_stage_chain(chain, monkeypatch):  # noqa: F811
    import test_aspect_run as asp

    old, sha, anchor, *_ = asp._chain(chain, monkeypatch)
    for module in (job, stage):
        monkeypatch.setattr(module, "ASPECT", anchor)
    specs = (cfg.Spec("short", "matrix"), cfg.Spec("long", "matrix", updates=1954))
    scored = cfg.score_specs(specs)
    names = tuple(s.name for s in scored)
    protocol = SimpleNamespace(FITS=names, ARMS=names + job.aspect.ARMS, NAMESPACE=cfg.NAMESPACE)
    alloc = cfg.limits(specs)
    probe = baseline._probe()
    probe.update(
        reserved_positions=alloc["preflight"][2],
        fitting_positions=alloc["fit"][2],
        arms={
            s.name: dict(
                probe["arms"]["Delta"],
                variant=f"{cfg.NAMESPACE}/{s.name}",
                seed=s.seed,
                calibration=None,
                backbone_sha256="base",
                parameters_trainable=2910976,
                initial_read_local_rms={s.name: [1, 1], "M0": [1, 1]},
                eval_forward={"seconds": 0.001, "state_bytes_per_block": [1024] * 2},
            )
            for s in specs
        },
    )
    monkeypatch.setattr(sweep_preflight, "preflight", lambda *_: probe)

    def prepared(*_):
        return {
            977: ([0] * 977, {977: "prefix"}, "ids"),
            1954: ([0] * 1954, {1954: "long"}, "extended"),
        }

    def snapshots(path, binding, check, *, spec):
        return {
            n: (baseline._Model(), job._read(path / f"checkpoint-{n:04d}.json"))
            for n in range(977, spec.updates + 1, 977)
        }

    monkeypatch.setattr(stage.sweep_train, "batches", prepared)
    monkeypatch.setattr(stage.sweep_train, "fit", _fixture_fit)
    monkeypatch.setattr(stage.sweep_train, "restore_all", snapshots)
    monkeypatch.setattr(stage, "_state_hash", lambda _: "trained")

    def standard(arms, folder, audit, check, plan, c2, aspect):
        assert tuple(a.name for a in arms.values()) == names
        assert plan == scored and aspect == old / "screen/screen"
        return baseline._screen(arms, folder, audit, check, protocol=protocol)

    def grid(arms, folder, audit, check, standard, plan, prior):
        assert set(arms) == set(protocol.ARMS) and prior == old / "screen"
        result = asp._grid(job.aspect.ARMS, folder, audit, check, standard)
        result["namespace"] = cfg.NAMESPACE
        for c in result["cells"]:
            c["models"] = dict.fromkeys(arms)
        return result

    def diagnostics(arms, *args):
        d = stage.aspect_diagnostics.evaluate()
        d["rank"] = {a: {"blocks": [{}, {}]} for a in arms}
        return d

    monkeypatch.setattr(stage.c2_screen, "sweep", standard)
    monkeypatch.setattr(stage.aspect_grid, "sweep", grid)
    monkeypatch.setattr(stage.aspect_diagnostics, "sweep", diagnostics)
    root = old.parent / "sweep"
    verify = partial(job.validate, cpu=chain.cpu_root, sha=sha, specs=specs)
    previous = None
    for name in job.STAGES:
        records = job.aspect.prior(root, name, previous, verify=verify)
        folder = root / name
        folder.mkdir(parents=True)
        attempt = {
            "stage": name,
            "prior_sha256": previous,
            "cleanup_s": 30,
            "config_sha256": cfg.fingerprint(specs),
            "max_seconds": alloc[name][0],
            "reserved_positions": alloc[name][2],
            "device_forecast": job.forecast(name, probe, specs=specs) if records else {},
        }
        write_json(folder / "attempt.json", attempt)
        stage.run(
            folder,
            1e12,
            attempt,
            records,
            archive=chain.archive,
            cpu=chain.cpu_root,
            sha=sha,
            c2_root=chain.root,
            aspect_root=old,
            specs=specs,
        )
        r = job._read(folder / "candidate.json")
        verify(folder, r, attempt)
        assert r["passed"]
        write_json(folder / "report.json", r)
        previous = checksum(folder / "report.json")
    with pytest.raises(ValueError, match="plan"):
        verify(folder, r, attempt, specs=specs[::-1])
    history = {"screen": job._read(old / "screen/report.json")}
    monkeypatch.setattr(job.reuse, "original", lambda: specs)
    monkeypatch.setattr(job.reuse, "SCREEN", previous)
    monkeypatch.setattr(job.reuse, "COMMIT", r["commit"])
    records = job.reuse.read(root, chain.cpu_root, sha, history)
    assert records["screen"] == r
    (root / "fit/long/checkpoint-0977.pt").write_text("changed")
    with pytest.raises(ValueError, match="stage evidence"):
        job.aspect.prior(root, "screen", attempt["prior_sha256"], verify=verify)

    with pytest.raises(ValueError, match="stage evidence"):
        job.reuse.read(root, chain.cpu_root, sha, history)


@pytest.mark.usefixtures("cpu_fixture")
def test_replication_preflight(tmp_path, synthetic, monkeypatch):  # noqa: F811
    reuse = job.reuse
    specs = cfg.load(
        CONFIG.with_name("replication.json"), prior_specs=cfg.score_specs(reuse.original())
    )
    assert cfg.fingerprint(specs) == reuse.REPLICATION
    assert len(specs) == 6 and len(cfg.score_specs(specs)) == 7
    pilot = next(s for s in reuse.original() if s.name == "Delta-b10")
    old = sweep_preflight.preflight(tmp_path, lambda: None, (pilot,))["arms"]
    synthetic.clear()
    reused = reuse.pilots(old)
    p = sweep_preflight.preflight(tmp_path, lambda: None, specs, reused=reused)
    assert p["passed"], p.get("error")
    assert len(synthetic) == 3
    assert (p["reserved_positions"], p["fitting_positions"]) == (221184, 28012544)
    assert sum(row[2] for row in cfg.limits(specs, reused=reused).values()) == 28233728
    report = {"probe": p, "archive": {"backbone_sha256": old["Delta-b10"]["backbone_sha256"]}}
    assert job._probe(report, specs, reused=reused)
    old["M0-seed23"] = {"backbone_sha256": p["arms"]["Delta-b10-seed23"]["backbone_sha256"]}
    reuse.verify_probe(p, old)
    assert p["arms"]["Delta-b10-32x16"]["parameters_trainable"] == 2919682
    saved = tmp_path / "preflight/report.json"
    saved.parent.mkdir()
    write_json(saved, {"probe": {"arms": old}})
    monkeypatch.setattr(reuse, "PROBE", checksum(saved))
    assert reuse.probe_source(tmp_path) == old
    saved.write_text("{}")
    with pytest.raises(ValueError, match="probe mismatch"):
        reuse.probe_source(tmp_path)
    old["M0-seed23"]["backbone_sha256"] = "changed"
    with pytest.raises(ValueError, match="backbone"):
        reuse.verify_probe(p, old)


def test_reject_stale_replication_before_allocation(tmp_path, monkeypatch):
    root = tmp_path / "new"
    paths = ["archive", "cpu_root", "c2_root", "aspect_root", "sweep_root"]
    args = SimpleNamespace(root=root, config=CONFIG, **{name: tmp_path / name for name in paths})
    for name in paths:
        getattr(args, name).mkdir()
    monkeypatch.setattr(
        job.guard, "_dispatch", lambda *_a, **_k: pytest.fail("unexpected allocation")
    )
    with pytest.raises(ValueError):
        job.dispatch(args)
    args.config = CONFIG.with_name("replication.json")
    (args.sweep_root / "preflight").mkdir()
    (args.sweep_root / "preflight/report.json").write_text("{}")
    with pytest.raises(ValueError, match="probe mismatch"):
        job.dispatch(args)
    args.root = args.sweep_root / "nested"
    with pytest.raises(ValueError, match="separate"):
        job.dispatch(args)
    assert not root.exists()
