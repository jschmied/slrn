from pathlib import Path

import pytest
import yaml

from slrn.budget import ESCALATION_POSITIONS, SCREENING_POSITIONS, SMOKE_POSITIONS
from slrn.config import load_config
from slrn.model import configurations
from slrn.preflight import check

ROOT = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("task,filename", [("A-K", "toy_A.yaml"), ("A-T", "toy_AT.yaml")])
def test_preflight_matrix(task, filename):
    inputs = set()
    for variant, p in configurations(task):
        cfg = load_config(ROOT / filename, variant=variant, permutation=p)
        assert cfg["task"] == task
        assert cfg["train"]["total_positions"] == SCREENING_POSITIONS
        assert cfg["train"]["smoke_checkpoint_positions"] == SMOKE_POSITIONS
        assert cfg["train"]["escalation_limit_positions"] == ESCALATION_POSITIONS
        assert cfg["memory"]["public_lag_alignment"] == variant.endswith("-L")
        assert cfg["memory"]["frequency_permutation_seed"] == (314159 if p == "P1" else 271828)
        report = check(cfg)
        assert report["device"] == "cpu"
        assert report["state_storage_bytes_per_block"] == (
            [] if variant.startswith("T") else [1024] * 2
        )
        assert report["inactive_offset_parameters"] == (768 if task == "A-K" else 0)
        inputs.add(report["public_sha256"])
    assert len(inputs) == 1


def test_reject_inconsistent_pilot_configuration(tmp_path):
    with pytest.raises(ValueError):
        load_config(ROOT / "toy_A.yaml", variant="D1-L")
    with pytest.raises(ValueError):
        load_config(ROOT / "toy_AT.yaml", variant="D0-L", permutation="P2")
    path = tmp_path / "pilot.yaml"
    cfg = load_config(ROOT / "toy_AT.yaml")
    path.write_text(yaml.safe_dump(cfg))
    assert load_config(path) == cfg
    cfg["memory"]["window"] = 64
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="memory.window"):
        load_config(path)


def test_ak_p2_is_a_confirmation_factor_only():
    path = ROOT / "toy_A.yaml"
    with pytest.raises(ValueError, match="phase"):
        load_config(path, permutation="P2")
    cfg = load_config(path, permutation="P2", phase="confirmation")
    assert cfg["memory"]["frequency_permutation_seed"] == 271828
    assert set(configurations("A-K", phase="confirmation")) - set(configurations("A-K")) == {
        ("D1", "P2")
    }
    assert check(cfg)["public_sha256"] == check(load_config(path))["public_sha256"]


def test_data_and_filter_grids_match_defaults():
    from data.synthetic import LAG_BINS, LOADS, OFFSETS, TIME_QUERY_RANGE
    from slrn import filters
    from slrn.budget import GRAD_CLIP, SEQUENCE_LENGTH

    cfg = load_config(ROOT / "toy_AT.yaml")
    data, memory = cfg["data"], cfg["memory"]
    assert data["sequence_length"] == SEQUENCE_LENGTH == filters.WINDOW
    assert data["pair_counts"] == list(LOADS)
    assert data["primary_lag_bin"] == list(LAG_BINS["far"])
    assert data["ak_training_supplement"] == list(LAG_BINS["long"])
    assert data["ak_supplement_fraction_of_far"] == 0.25
    assert data["time_query_position_range"] == list(TIME_QUERY_RANGE)
    for name, split in (("primary", "seen"), ("heldout", "holdout"), ("near", "near")):
        assert data[f"time_{name}_offsets"] == list(OFFSETS[split])
    assert memory["lag_grid"] == [0, filters.WINDOW - 1]
    assert memory["legendre_window"] == filters.WINDOW
    assert memory["modes"] == filters.MODES == memory["legendre_order"]
    assert memory["complex_channels_per_mode"] == filters.CHANNELS
    gram, penalty = filters.ridge_system(filters.basis("D1-L"))
    assert penalty == pytest.approx(
        memory["lag_ridge_trace_fraction"] * gram.trace().real / filters.MODES
    )
    assert cfg["train"]["grad_clip"] == GRAD_CLIP


@pytest.mark.parametrize("variant", ["T0", "T1", "D1-L", "L16-L", "M0-d"])
def test_model_dimensions_match_preflight(variant, monkeypatch):
    import torch

    from slrn import attention
    from slrn.model import ToyModel

    cfg = load_config(ROOT / "toy_AT.yaml", variant=variant)
    spec, mem, data = cfg["model"], cfg["memory"], cfg["data"]
    width = spec["d_model"]
    model = ToyModel(variant, cfg["task"])
    assert model.key.weight.shape == (data["key_vocab"], width)
    assert model.value.weight.shape == model.head[-1].weight.shape == (data["value_classes"], width)
    assert model.offset.in_features == mem["offset_feature_dim"]
    assert len(model.blocks) == spec["n_blocks"]
    sdpa = attention.scaled_dot_product_attention
    calls = []

    def inspect_heads(q, k, v, **kwargs):
        calls.append(q.size(1))
        assert q.size(1) == spec["heads"]
        assert k.size(1) == v.size(1) == spec["kv_heads"]
        assert q.size(-1) * q.size(1) == width
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(attention, "scaled_dot_product_attention", inspect_heads)
    x = torch.tensor([[1, 0, 2]])
    with torch.no_grad():
        model(x, x, x, x)
    assert len(calls) == spec["n_blocks"]
    for block in model.blocks:
        assert block.attention.window == mem["window"]
        assert block.up.out_features == 2 * spec["ffn_dim"]
        assert block.down.in_features == spec["ffn_dim"]
        m = block.memory
        if variant in ("T0", "T1"):
            assert m is None
        elif variant == "M0-d":
            assert list(m.state_shape) == mem["matrix_state_shape"]
        else:
            assert m.U_k1.out_features == m.U_v1.out_features == mem["projection_rank"]
            assert m.W_read_a.out_features == m.W_read_b.in_features == mem["projection_rank"]
            assert m.W_gate.out_features == mem["modes"]
            assert m.ridge.shape[:2] == (mem["lag_grid"][1] + 1, mem["modes"])
            if variant == "L16-L":
                assert m.state_shape == (mem["legendre_order"], mem["legendre_payload_channels"])
            else:
                assert m.state_shape == (mem["modes"], mem["complex_channels_per_mode"], 2)
