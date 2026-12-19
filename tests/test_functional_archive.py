"""Use published receipts with disposable, untrained CPU checkpoints only."""

import json
from io import BytesIO

import pytest
import torch
from test_d0_inputs import _case, _report

from eval import d0_inputs as source
from eval import functional_archive as archive
from slrn import budget
from slrn.cg_k import _noop
from slrn.cg_k_train import _state_hash
from slrn.functional_model import FunctionalModel
from slrn.model import ToyModel
from slrn.shared_train import _backbone
from slrn.train import file_hash


def _saved(name):
    model = ToyModel(name)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, foreach=False)
    schedule = budget.make_scheduler(opt).state_dict()
    schedule.update(last_epoch=977, _step_count=978, _last_lr=[3e-4])
    optimizer = opt.state_dict()
    optimizer["param_groups"][0]["lr"] = 3e-4
    for i, p in enumerate(model.parameters()):
        optimizer["state"][i] = {
            "step": torch.tensor(977.0),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
        }
    return {
        "version": "v0.11",
        "identity": ("A-K", name, "P1"),
        "state": {"task": "A-K", "seed": 22, "updates": 977},
        "cursor": 7816,
        "positions": 4001792,
        "optimizer": optimizer,
        "scheduler": schedule,
        "model": model.state_dict(),
    }


def _fixture(root, monkeypatch):
    evidence = source.verify_receipts()
    paths = {n: f"{source._run_id(n)}/0977-screening/report.json" for n in evidence["runs"]}
    controls = {n: paths[n].replace("screening", "validation") for n in ("T0", "T1")}
    summary = dict(evidence["summary"], reports=paths, validation=[controls])
    (root / "gain-summary.json").write_text(json.dumps(summary))
    (root / "gain-audit.json").write_text(json.dumps(evidence["audit"]))
    for name in ("T0", "T1", "M0"):
        path = root / paths[name]
        path.parent.mkdir(parents=True)
        weights = path.parent.parent / "checkpoint-0977.pt"
        torch.save(_saved(name), weights)
        paired = path.with_name("paired.jsonl")
        case = _case("0")
        if name != "M0":
            first = case["query_metadata"][0]
            del first["target_only_nll"], first["intact_minus_target_only_nll"]
        if name == "T0":
            del case["leakage_max_abs"]
        paired.write_text(
            "".join(json.dumps(dict(case, case_id=str(i))) + "\n" for i in range(1000))
        )
        row = evidence["runs"][name]
        row.update(checkpoint_sha256=file_hash(weights), paired_sha256=file_hash(paired))
        report = _report(name, row, evidence["audit"])
        report.update(train_queries=45923, train_positions=4001792)
        report["training"]["train_queries"] = 45923
        if name != "M0":
            report["evaluation"].update(
                memory_off=[],
                leakage_checks=[{"max_abs": 0.0, "memory_off": False}] * (3 if name == "T1" else 0),
                gain_diagnostics={
                    "read_local_rms": [],
                    "nonquery_reads_zero": None,
                    "target_only": None,
                },
            )
        path.write_text(json.dumps(report))
        row["report_sha256"] = file_hash(path)
        meta = dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"])
        weights.with_suffix(".json").write_text(json.dumps(meta))
    monkeypatch.setattr(source, "verify_receipts", lambda: evidence)
    return evidence


def test_archive(tmp_path, monkeypatch):
    evidence = _fixture(tmp_path, monkeypatch)
    before = torch.get_rng_state()
    summary, models = archive.load(tmp_path, _noop)
    assert archive.verify(tmp_path, _noop) == json.loads(json.dumps(summary, allow_nan=False))
    assert torch.equal(before, torch.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        assert summary["backbone_sha256"] == _backbone(FunctionalModel("S32"))
    assert set(models) == set(summary["arms"]) == {"T0", "T1", "M0"}
    for name, model in models.items():
        assert isinstance(model, FunctionalModel) and not model.training
        assert model.variant == f"ak-functional-21-22-v1/{name}"
        assert all(not p.requires_grad and not p.is_cuda for p in model.parameters())
        arm = summary["arms"][name]
        assert arm["variant"] == name and arm["native_parity"]
        assert arm["state_sha256"] == _state_hash(model) != arm["initial_state_sha256"]
        # Exercise Module._apply's per-tensor copies without opening a device.
        model._apply(lambda tensor: tensor.clone())
        assert arm["state_sha256"] == _state_hash(model)

    folder = tmp_path / source._run_id("T0")
    path = folder / "0977-screening/report.json"
    row = evidence["runs"]["T0"]
    report = json.loads(path.read_bytes())
    report["config"]["seed"] = 11
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="report.json SHA-256"):
        archive.verify(tmp_path, _noop)
    row["report_sha256"] = file_hash(path)
    with pytest.raises(ValueError, match="raw config"):
        archive.verify(tmp_path, _noop)
    report["config"]["seed"] = 21
    path.write_text(json.dumps(report))
    row["report_sha256"] = file_hash(path)
    weights = folder / "checkpoint-0977.pt"
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint-0977.pt SHA-256"):
        archive.verify(tmp_path, _noop)


def test_exit_rechecks_loaded_files(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    paired = tmp_path / source._run_id("T0") / "0977-screening/paired.jsonl"
    restore = archive._restore

    def change_after_load(name, payload, check):
        result = restore(name, payload, check)
        if name == "M0":
            paired.write_bytes(b"changed")
        return result

    monkeypatch.setattr(archive, "_restore", change_after_load)
    with pytest.raises(ValueError, match="paired.jsonl SHA-256"):
        archive.verify(tmp_path, _noop)


def test_checkpoint_rejections():
    saved = _saved("T1")

    def reject(message):
        stream = BytesIO()
        torch.save(saved, stream)
        with pytest.raises(ValueError, match=message):
            archive._restore("T1", stream.getvalue(), _noop)

    saved["cursor"] -= 1
    reject("progress")
    saved["cursor"] += 1
    saved["scheduler"]["last_epoch"] -= 1
    reject("scheduler")
    saved["scheduler"]["last_epoch"] += 1
    saved["optimizer"]["state"][0]["step"].zero_()
    reject("AdamW step")
    saved["optimizer"]["state"][0]["step"].fill_(977)
    saved["model"]["blocks.0.read_gain"] = torch.ones(())
    reject("gain")
    del saved["model"]["blocks.0.read_gain"]
    saved["model"]["key.weight"][0, 0] = torch.nan
    reject("FP32")


@pytest.mark.parametrize("target", ["logits", "cache"])
def test_parity_rejects_drift(target):
    native = ToyModel("M0").eval()
    adapter = FunctionalModel("M0").eval()
    adapter.load_state_dict(native.state_dict())

    def change(module, args, output):
        logits, cache = output
        if target == "cache":
            cache[0].state.add_(1)
        else:
            logits.add_(1)

    adapter.register_forward_hook(change)
    with pytest.raises(AssertionError):
        archive._parity(native, adapter)
