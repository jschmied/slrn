"""Synthetic stage chain, fixed clocks and host-only proof of the admission rules."""

import subprocess
import sys
from functools import partial
from types import SimpleNamespace

import pytest
from test_functional_archive import _fixture
from test_shared_preflight import cpu as cpu_fixture  # noqa: F401

from slrn import functional_run as job
from slrn import functional_stage as worker
from slrn.cg_k_run import checksum, inventory
from slrn.train import digest, write_json


def test_charges_and_parent():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, slrn.functional_run; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
    assert job.STAGES == ("preflight", "reference", "fit", "final")
    assert [job.reserved(s) for s in job.STAGES] == [81920, 81920, 4083712, 4083712]
    assert 15620608 - job.reserved("final") == 11536896
    assert [v[0] for v in job.LIMITS.values()] == [1500, 1500, 2400, 3600]


@pytest.mark.usefixtures("cpu_fixture")
def test_disposable(tmp_path):
    probe = worker.functional_preflight.preflight(tmp_path, lambda: None)
    assert probe["passed"], probe.get("error")
    job._probe(probe, True)
    assert job.forecast("fit", probe) == {"S32": 977 / 2}
    assert job.forecast("reference", probe) == {"T0": 46000 / 16, "T1": 49000 / 16}
    assert job.forecast("final", probe) == {"S32": 70000 / 16, "M0": 70000 / 16}
    probe["arms"]["M0"]["training"]["exact_resume"] = False
    with pytest.raises(ValueError, match="fixture"):
        job._probe(probe, True)


def _audit():
    return {
        "train_sha256": {"977": "prefix"},
        "ordered_ids_sha256": {"train": "ids"},
        "manifests": {},
    }


def test_cpu_command(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    original = _fixture(archive, monkeypatch)
    audit = _audit()
    audit["train_sha256"]["977"] = original["audit"]["train_sha256"]["977"]
    for module in (job, worker):
        monkeypatch.setattr(module, "AUDIT", digest(audit))
    monkeypatch.setattr(worker.at_shift, "source", lambda: "clean")
    monkeypatch.setattr(worker, "_environment", lambda: {"python": "fixture"})
    monkeypatch.setattr(worker.data, "audit", lambda check: audit)
    monkeypatch.setattr(worker, "prepare", lambda seed, device: None)
    cpu = tmp_path / "cpu"
    sha = worker.cpu_verify(archive, cpu)
    receipt, loaded = job.cpu_receipt(cpu, sha)
    assert loaded == audit and receipt["commit"] == "clean"
    with pytest.raises(FileExistsError):
        worker.cpu_verify(archive, cpu)
    with pytest.raises(ValueError, match="custody"):
        job.cpu_receipt(cpu, "changed")
    write_json(cpu / "audit.json", {})
    with pytest.raises(ValueError, match="custody"):
        job.cpu_receipt(cpu, sha)


@pytest.fixture
def chain(tmp_path, monkeypatch):
    root, archive, cpu = (tmp_path / name for name in ("run", "archive", "cpu"))
    archive.mkdir()
    cpu.mkdir()
    audit = _audit()
    monkeypatch.setattr(job, "AUDIT", digest(audit))
    write_json(cpu / "audit.json", audit)
    summary = {
        "arms": {n: {"native_parity": True} for n in ("T0", "T1", "M0")},
        "train_sha256": "prefix",
        "backbone_sha256": "base",
    }
    receipt = {
        "archive": summary,
        "namespace": job.NAMESPACE,
        "commit": "clean",
        "environment": {},
        "audit_sha256": job.AUDIT,
        "audit_file_sha256": checksum(cpu / "audit.json"),
        "initial_state_sha256": "init",
        "passed": True,
    }
    write_json(cpu / "receipt.json", receipt)
    sha = checksum(cpu / "receipt.json")
    verify = partial(job.validate, cpu=cpu, sha=sha)

    def save(stage, previous=None, good=True):
        folder = root / stage
        folder.mkdir(parents=True)
        cap, _, charge = job.LIMITS[stage]
        attempt = {
            "stage": stage,
            "reserved_positions": charge,
            "prior_sha256": previous,
            "cleanup_s": 30,
            "max_seconds": cap,
            "device_forecast": {},
        }
        write_json(folder / "attempt.json", attempt)
        r = dict(
            receipt,
            environment={"device": "NVIDIA GB10"},
            attempt=attempt,
            reserved_total=job.reserved(stage),
            cpu_sha256=sha,
            passed=good,
        )
        if stage == "preflight":
            r["probe"] = {
                "passed": good,
                "init_seed": 21,
                "data_seed": 22,
                "reserved_positions": 81920,
                "fitting_positions": 4001792,
                "max_total_positions": 4083712,
                "arms": {
                    name: {
                        "variant": job.NAMESPACE + "/" + name,
                        "fixture_positions": 20480,
                        "training": {"seconds": 0.1, "exact_resume": True},
                        "eval_forward": {"seconds": 0.01},
                    }
                    for name in job.MEMORY + job.CONTROLS
                },
            }
        elif stage == "reference":
            _controls(folder, r, good)
        elif stage == "fit":
            _fit(folder, r, audit)
        else:
            _final(folder, r, good)
        r["files"] = inventory(folder)
        verify(folder, r, attempt)
        write_json(folder / "report.json", r)
        return checksum(folder / "report.json")

    return SimpleNamespace(
        save=save,
        prior=partial(job.prior, root, verify=verify),
        root=root,
        archive=archive,
        cpu_root=cpu,
        cpu_sha256=sha,
    )


def _controls(folder, r, good):
    path = folder / "controls"
    path.mkdir()
    validation = {}
    reports = {}
    hashes = {}
    for name in job.CONTROLS:
        arm = path / name
        arm.mkdir()
        validation[name] = {
            "split": "far" if name == "T0" else "near",
            "n": 16,
            "accuracy": 0.9 if good else 0.899,
            "passed": good,
        }
        (arm / "validation.jsonl").write_bytes(b"fixture")
        reports[name] = {"paired_sha256": checksum(arm / "validation.jsonl")}
        if good:
            (arm / "paired.jsonl").write_bytes(b"fixture")
            write_json(arm / "report.json", reports[name])
            hashes[name] = checksum(arm / "report.json")
    write_json(
        path / "validation.json", {"validation": validation, "reports": reports, "passed": good}
    )
    result = {
        "validation": validation,
        "passed": good,
        "validation_sha256": checksum(path / "validation.json"),
    }
    if good:
        result.update(
            report_sha256=hashes,
            controls={
                "issues": [],
                "leakage_failures": [],
                "T1_far": [{"sequences": 1000, "upper95": 0.01390625}] * 10,
                "T0_near": 0.9,
                "T1_near": 0.9,
                "T0_far": 0.9,
            },
        )
    write_json(path / "decision.json", result)
    r["controls"] = dict(result, archive=r["archive"])


def _fit(folder, r, audit):
    path = folder / "S32" / "checkpoint-0977"
    path.parent.mkdir()
    for ext in (".pt", ".started"):
        path.with_suffix(ext).write_bytes(b"test")
    r["fit"] = {
        "name": "S32",
        "variant": job.NAMESPACE + "/S32",
        "updates": 977,
        "positions": 4001792,
        "binding": job.binding(r, audit),
        "train_data_hash": "prefix",
        "initial_state_sha256": "init",
        "checkpoint_sha256": checksum(path.with_suffix(".pt")),
        "started_sha256": checksum(path.with_suffix(".started")),
        "state_bytes_per_block": [1536, 0],
        "kv_and_position_bytes_per_block": [33024, 33024],
    }
    write_json(path.with_suffix(".json"), dict(r["fit"], steps=[]))
    path.with_suffix(".sha256").write_text(checksum(path.with_suffix(".json")))


def _final(folder, r, good):
    path = folder / "screen"
    path.mkdir()
    write_json(path / "validation.json", {})
    for arm in job.MEMORY:
        (path / arm).mkdir()
        for file in ("report.json", "probe.json", "paired.jsonl"):
            (path / arm / file).write_bytes(b"test")
    screen = {
        "namespace": job.NAMESPACE,
        "data_seed": 92,
        "manifests": {},
        "ordered_ids_sha256": {},
        "files_sha256": inventory(path),
        "valid": good,
        "flag_followup": False,
        "decision": "close_competition" if good else "invalid",
        "gates": {
            "leakage": True,
            "memory_off": good,
            "isolated": True,
            "primary": False,
            "near": True,
            "switch": True,
        },
    }
    write_json(path / "decision.json", screen)
    r["screen"] = dict(screen, decision_sha256=checksum(path / "decision.json"))


@pytest.mark.parametrize("valid", [True, False])
def test_custody(chain, valid):
    p = chain.save("preflight")
    r = chain.save("reference", p)
    f = chain.save("fit", r)
    assert list(chain.prior("final", f)) == ["fit", "reference", "preflight"]
    chain.save("final", f, valid)
    with pytest.raises(ValueError, match="prior report"):
        chain.prior("final", r)
    (chain.root / "fit" / "S32" / "checkpoint-0977.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="stage evidence"):
        chain.prior("final", f)


def test_failed_reference(chain):
    p = chain.save("preflight")
    r = chain.save("reference", p, False)
    with pytest.raises(ValueError, match="did not pass"):
        chain.prior("fit", r)
    assert not (chain.root / "fit").exists()


def test_admission(chain):
    chain.stage = "preflight"
    chain.dispatcher_id = "fixture"
    chain.remaining_seconds = 1030
    chain.prior_sha256 = None
    with pytest.raises(TimeoutError):
        job.dispatch(chain)
    assert not chain.root.exists()
    chain.root = chain.archive / "nested"
    with pytest.raises(ValueError, match="separate"):
        job.dispatch(chain)


def test_execute_keeps_the_three_references_frozen(monkeypatch, tmp_path):
    audit = _audit()
    audit["manifests"]["validation"] = {}
    audit["ordered_ids_sha256"]["validation"] = "ids"
    transitions = []

    class Frozen:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            assert device == "cuda"
            transitions.append(self.name)
            return self

    models = {n: Frozen(n) for n in ("T0", "T1", "M0")}

    def references(controls, folder, check, cases, count, *, namespace, seed):
        assert set(controls) == {"T0", "T1"}
        assert (count, namespace, seed) == (1000, job.NAMESPACE, 92)
        return {
            "passed": True,
            "controls": {},
            "manifests": audit["manifests"],
            "ordered_ids_sha256": {"validation": "ids"},
        }

    def fresh(stage):
        path = tmp_path / stage
        path.mkdir()
        return path, {
            "attempt": {"stage": stage, "device_forecast": {}, "prior_sha256": "last"},
            "archive": {"backbone_sha256": "base"},
            "initial_state_sha256": "init",
            "commit": "id",
            "cpu_sha256": "sha",
        }

    def fit(folder, binding, check):
        assert folder == tmp_path / "fit" / "S32"
        assert not list(folder.iterdir())
        return {
            "initial_state_sha256": "init",
            "binding": binding,
            "state_sha256": "trained",
            "steps": [],
        }

    def evaluate(pair, folder, audit, check):
        assert pair["M0"] is models["M0"] and pair["S32"].name == "S32"
        return {"valid": True, "flag_followup": False}

    monkeypatch.setattr(worker.cg_k_controls, "_run", references)
    monkeypatch.setattr(worker.functional_train, "fit", fit)
    monkeypatch.setattr(
        worker.functional_train, "restore", lambda *args: (Frozen("S32"), fit(*args))
    )
    monkeypatch.setattr(worker.functional_final, "evaluate", evaluate)
    monkeypatch.setattr(worker, "_state_hash", lambda model: "trained")
    records = {}
    for stage in ("reference", "fit", "final"):
        path, r = fresh(stage)
        assert worker._execute(path, r, records, models, audit, lambda *_: None)
        records[stage] = r
    assert transitions == ["T0", "T1", "S32", "M0"]
