"""Initializations and synthetic one-update receipts using the fixed C2 fixture clock."""

from hashlib import sha256

import pytest
import torch
from test_c2_train import (
    TinyMatrix,
    _outputs,
    calibration,  # noqa: F401
    check,
)
from test_c2_train import binding as c2_binding  # noqa: F401

from slrn import c2_train as train
from slrn.aspect_run import FITS, NAMESPACE
from slrn.model import ToyModel
from slrn.training import checkpoint_paths


def test_seed21_aspect_initializations():
    assert train.prefix._STATE.updates == 977
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        native = ToyModel("M0")
        binding = {"namespace": NAMESPACE, "backbone_sha256": train._backbone(native)}
        for name in FITS:
            torch.default_generator.manual_seed(21)
            model = train._initialize(name, binding=binding, check=check)
            assert model.variant == f"{NAMESPACE}/{name}"
            assert train._backbone(model) == binding["backbone_sha256"]
            assert not hasattr(model, "read_gain_record_sha256")
            if name == "Delta-lowbeta":
                params = dict(model.named_parameters())
                for key, weight in native.named_parameters():
                    assert torch.equal(params.pop(key), weight)
                assert len(params) == 4
                for block in model.blocks:
                    beta = block.memory.W_beta
                    assert not beta.weight.count_nonzero() and beta.bias.requires_grad
                    assert torch.equal(beta.bias.sigmoid(), torch.tensor([0.1]))
            else:
                first, second = (block.memory for block in model.blocks)
                for mem in (first, second):
                    assert mem.W_key.weight.shape == (32, 256)
                    assert mem.W_value.weight.shape == (8, 256)
                    assert mem.W_out.weight.shape == (256, 8)
                assert first.W_key.weight.data_ptr() != second.W_key.weight.data_ptr()


class TinyAspect(TinyMatrix):
    def __init__(self, name, *, check):
        super().__init__("Delta" if name == "Delta-lowbeta" else "M0", check=check)
        self.name, self.variant = name, f"{NAMESPACE}/{name}"
        if name == "Delta-lowbeta":
            for block in self.blocks:
                block.memory.W_beta.bias = torch.nn.Parameter(torch.logit(torch.tensor([0.1])))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        assert key_traces == []
        scores = self.scores
        for block in self.blocks:
            mem = block.memory
            scale = mem.W_key.weight.flatten()
            if self.name == "Delta-lowbeta":
                scale = scale * (mem.W_beta.weight.mean() + mem.W_beta.bias).sigmoid()
            scores = scores + scale * self.scores
        return _outputs(scores, kind, lag)


@pytest.fixture
def binding(c2_binding, monkeypatch):  # noqa: F811
    monkeypatch.setattr(train, "AspectModel", TinyAspect)
    del c2_binding["calibration"]
    return dict(c2_binding, namespace=NAMESPACE)


def test_one_prefix_two_fits(tmp_path, binding, monkeypatch):
    prepared = train.batches(binding, check)
    monkeypatch.setattr(train.core, "_batches", lambda *args: pytest.fail("regenerated prefix"))
    for name in FITS:
        folder = tmp_path / name
        folder.mkdir()
        record = train.fit(folder, binding, check, name=name, prepared=prepared)
        model, restored = train.restore(folder, binding, check, name=name)
        assert restored == record and record["binding"] == binding
        assert record["variant"] == f"{NAMESPACE}/{name}"
        assert record["steps"][0]["keys"] == []
        assert record["fallback_count"] == record["key_channels"] == 0
        assert not model.training and model.scores.device.type == "cpu"
        assert (
            train.core._state_hash(model)
            == record["state_sha256"]
            != record["initial_state_sha256"]
        )
    with pytest.raises(ValueError, match="identity"):
        train.restore(tmp_path / FITS[0], binding, check, name=FITS[1])


def test_before_reservation(tmp_path, binding, monkeypatch):
    for change in ({"namespace": train.NAMESPACE}, {"calibration": {}}, {"backbone_sha256": "bad"}):
        with pytest.raises(ValueError, match="binding|calibration|backbone"):
            train.fit(tmp_path, binding | change, check, name="M0-32x8")

    batches, hashes, _ = train.batches(binding, check)
    with pytest.raises(ValueError, match="audit ID"):
        train.fit(tmp_path, binding, check, name="M0-32x8", prepared=(batches, hashes, "bad"))

    def wrong_bias(name, *, check):
        model = TinyAspect(name, check=check)
        torch.nn.init.zeros_(model.blocks[1].memory.W_beta.bias)
        return model

    monkeypatch.setattr(train, "AspectModel", wrong_bias)
    with pytest.raises(ValueError, match="initialization"):
        train.fit(tmp_path, binding, check, name="Delta-lowbeta")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize("change", ["moment", "schedule", "gain", "state"])
def test_resealed_checkpoint(tmp_path, binding, name, change):
    record = train.fit(tmp_path, binding, check, name=name)
    path, meta = checkpoint_paths(tmp_path, 1)
    saved = torch.load(path, weights_only=True)
    if change == "moment":
        slots = saved["optimizer"]["state"]
        slots[max(slots)]["exp_avg_sq"].fill_(-1)
    elif change == "schedule":
        saved["scheduler"]["last_epoch"] = 0
    elif change == "gain":
        saved["read_gain_record_sha256"] = None
    else:
        saved["model"]["scores"].zero_()
    torch.save(saved, path)
    record["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="AdamW|identity|state mismatch"):
        train.restore(tmp_path, binding, check, name=name)
