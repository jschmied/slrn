"""Private archive layout with untrained CPU tensors and synthetic paired rows."""

import json

import pytest
import torch
from test_d0_inputs import _case, _report
from test_functional_archive import _saved

from eval import c2_archive as archive
from eval import d0_inputs as source
from slrn import gain
from slrn.cg_k import CGModel, _noop
from slrn.cg_k_train import _state_hash
from slrn.model import ToyModel
from slrn.shared_train import _backbone
from slrn.train import file_hash


def _checkpoint(name):
    saved = _saved(name)
    if name == "D0":
        saved["read_gain_record_sha256"] = gain.RECORD_SHA256
        for i, value in enumerate(gain.load_record()["gains"]):
            saved["model"][f"blocks.{i}.read_gain"].fill_(value)
    return saved


@pytest.fixture
def root(tmp_path, monkeypatch):
    evidence = source.verify_receipts()
    paths = {n: f"{source._run_id(n)}/0977-screening/report.json" for n in evidence["runs"]}
    controls = {n: paths[n].replace("screening", "validation") for n in ("T0", "T1")}
    summary = dict(evidence["summary"], reports=paths, validation=[controls])
    (tmp_path / "gain-summary.json").write_text(json.dumps(summary))
    (tmp_path / "gain-audit.json").write_text(json.dumps(evidence["audit"]))
    lines = "".join(json.dumps(_case(str(i))) + "\n" for i in range(1000))
    for name in ("D0", "M0"):
        path = tmp_path / paths[name]
        path.parent.mkdir(parents=True)
        weights = path.parent.parent / "checkpoint-0977.pt"
        torch.save(_checkpoint(name), weights)
        paired = path.with_name("paired.jsonl")
        paired.write_text(lines)
        row = evidence["runs"][name]
        row.update(checkpoint_sha256=file_hash(weights), paired_sha256=file_hash(paired))
        report = _report(name, row, evidence["audit"])
        report.update(train_positions=4001792, train_queries=45923)
        report["training"]["train_queries"] = 45923
        path.write_text(json.dumps(report))
        row["report_sha256"] = file_hash(path)
        meta = dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"])
        weights.with_suffix(".json").write_text(json.dumps(meta))
    monkeypatch.setattr(source, "verify_receipts", lambda: evidence)
    return tmp_path


def test_native_references(root, monkeypatch):
    before = torch.get_rng_state()
    summary, models = archive.load(root, _noop)
    assert torch.equal(before, torch.get_rng_state())
    assert set(summary["arms"]) == set(models) == {"D0", "M0"}
    assert summary["train_sha256"] == source.verify_receipts()["audit"]["train_sha256"]["977"]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        assert summary["backbone_sha256"] == _backbone(CGModel("C2-0"))
    for name, model in models.items():
        assert type(model) is ToyModel and not model.training
        assert (model.variant, model.task, model.permutation) == (name, "A-K", "P1")
        assert all(not p.requires_grad and p.device.type == "cpu" for p in model.parameters())
        gain.check(model, gain.settings(name, init_seed=21, data_seed=22))
        arm = summary["arms"][name]
        assert (
            arm["checkpoint_sha256"] == source.verify_receipts()["runs"][name]["checkpoint_sha256"]
        )
        assert arm["state_sha256"] == _state_hash(model) != arm["initial_state_sha256"]
        model._apply(lambda tensor: tensor.clone())

    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("recheck decoded weights"))
    archive.recheck(root, json.loads(json.dumps(summary, allow_nan=False)), models, _noop)
    with pytest.raises(ValueError, match="archive"):
        archive.recheck(root, dict(summary, backbone_sha256="changed"), models, _noop)
    models["M0"].variant = "M0-d"
    with pytest.raises(ValueError, match="frozen native"):
        archive.recheck(root, summary, models, _noop)
    models["M0"].variant = "M0"
    models["D0"].read_gain_record_sha256 = "wrong"
    with pytest.raises(ValueError, match="gain record"):
        archive.recheck(root, summary, models, _noop)
    models["D0"].read_gain_record_sha256 = gain.RECORD_SHA256
    models["M0"].key.weight[0, 0] += 1
    with pytest.raises(ValueError, match="state"):
        archive.recheck(root, summary, models, _noop)


def test_file_custody(root):
    summary, models = archive.load(root, _noop)
    folder = root / source._run_id("M0")
    for path in (
        folder / "0977-screening/paired.jsonl",
        folder / "0977-screening/report.json",
        folder / "checkpoint-0977.json",
        folder / "checkpoint-0977.pt",
    ):
        raw = path.read_bytes()
        path.write_bytes(b"{}")
        with pytest.raises(ValueError, match=path.name):
            archive.recheck(root, summary, models, _noop)
        path.write_bytes(raw)

    # Even consistently re-pinned synthetic files must match the D0 query order.
    paired = folder / "0977-screening/paired.jsonl"
    paired.write_text("".join(reversed(paired.read_text().splitlines(keepends=True))))
    row = source.verify_receipts()["runs"]["M0"]
    path = paired.with_name("report.json")
    report = json.loads(path.read_bytes())
    report["paired_sha256"] = row["paired_sha256"] = file_hash(paired)
    path.write_text(json.dumps(report))
    row["report_sha256"] = file_hash(path)
    with pytest.raises(ValueError, match="M0 A1 row"):
        archive.load(root, _noop)


@pytest.mark.parametrize("name", ["D0", "M0"])
def test_checkpoint_integrity(tmp_path, name):
    model = ToyModel(name)
    gain.install(model, gain.settings(name, init_seed=21, data_seed=22))
    saved = _checkpoint(name)
    path = tmp_path / "checkpoint.pt"

    def reject(message):
        torch.save(saved, path)
        with pytest.raises(ValueError, match=message):
            archive._restore(model, path, file_hash(path))

    if name == "D0":
        del saved["read_gain_record_sha256"]
        reject("gain record")
        saved["read_gain_record_sha256"] = gain.RECORD_SHA256
    saved["scheduler"]["last_epoch"] -= 1
    reject("scheduler")
    saved["scheduler"]["last_epoch"] += 1
    saved["optimizer"]["state"][0]["step"].zero_()
    reject("AdamW")
    saved["optimizer"]["state"][0]["step"].fill_(977)
    saved["model"]["blocks.0.read_gain"] = torch.ones(())
    reject("read gain")
