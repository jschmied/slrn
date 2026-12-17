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
