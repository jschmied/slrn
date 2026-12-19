"""Small handcrafted grids with disposable CPU models and no generated streams."""

import json
from collections import Counter
from hashlib import sha256

import pytest
import test_functional_final
import torch
from test_shared_final import _cases, _check

from data import functional, gain_audit
from data.synthetic import QUERY, WRITE
from eval import c2_screen as job
from slrn import gain
from slrn.c2_gain import GainModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel

audit = test_functional_final.audit


@pytest.fixture
def models():
    from slrn.delta_model import DeltaModel

    calibration = {"gains": [2.0, 4.0], "fp32_bits": ["40000000", "40800000"]}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        models = {
            "C2-0": GainModel("C2-0", calibration=calibration),
            "Delta": DeltaModel("Delta", check=_check),
            "D0": ToyModel("D0"),
            "M0": ToyModel("M0").eval(),
        }
    gain.install(models["D0"], gain.settings("D0", init_seed=21, data_seed=22))
    with torch.no_grad():
        models["M0"].head[-1].weight.zero_()
        # Leave block 1 at beta = 0.5 and vary block 2 with the public key.
        models["Delta"].blocks[1].memory.W_beta.weight[0, 0] = 1
    return models


def test_grid(tmp_path, models, audit):
    root = tmp_path / "screen"

    def cases(name, check):
        if name != "validation":
            assert (root / "validation.json").exists()
        return _cases(name, check)

    result = job._run(models, tmp_path, audit, _check, cases, 2)
    assert models["C2-0"].training and not models["M0"].training
    assert result["valid"] and result["leakage_failures"] == []
    assert tuple(result["models"]) == ("C2-0", "Delta", "D0", "M0")
    assert result["manifests"] == audit["manifests"]
    raw = (root / "decision.json").read_bytes()
    assert result.pop("decision_sha256") == sha256(raw).hexdigest()
    assert json.loads(raw) == result
    for name, checksum in result["files_sha256"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == checksum
    four = [c.sample for c in _cases("A1", _check) if c.sample.n_writes == 4]
    data = b"".join(gain_audit._public_bytes(functional.payload(s, i)) for i, s in enumerate(four))
    assert result["payload_4"] == {"count": 2, "public_sha256": sha256(data).hexdigest()}
    locked = json.loads((root / "validation.json").read_bytes())
    for arm, summary in result["models"].items():
        assert len(summary["cells"]) == 46
        assert summary["replays"] == {"memory_off": 12, "payload": 8}
        assert len(summary["read_local_rms"]) == 8
        for r in summary["read_local_rms"]:
            assert r["queries"] == 2 * min(r["n"], 8)
            assert r["ratio"] == pytest.approx(r["read_rms"] / r["local_rms"])
        fields = {k: torch.stack([x.public()[k] for x in four]) for k in four[0].public()}
        traces = []
        with torch.inference_mode():
            models[arm](**fields, traces=traces)
        for r in summary["read_local_rms"]:
            if r["n"] == 4:
                trace = traces[r["block"] - 1]
                for field, t in (("read_rms", trace.reads), ("local_rms", trace.local)):
                    rms = t[fields["kind"] == QUERY].double().square().mean().sqrt()
                    assert r[field] == pytest.approx(rms.item())
        assert ("beta" in summary) == (arm == "Delta")
        if arm == "Delta":
            assert len(summary["beta"]) == 8
            for r in summary["beta"]:
                assert r["writes"] == 2 * r["n"]
                if r["block"] == 1:
                    assert r["min"] == r["mean"] == r["max"] == 0.5
                elif r["n"] == 4:
                    keys = traces[1].features.keys[fields["kind"] == WRITE]
                    beta = rmsnorm_fixed(keys)[:, 0].sigmoid().double()
                    assert beta.max() > beta.min()
                    for stat in ("mean", "min", "max"):
                        assert r[stat] == pytest.approx(getattr(beta, stat)().item())
        for r in summary["write_order"]:
            # The handcrafted grid asks only about the final eight writes.
            cell = next(c for c in summary["cells"] if c["name"] == "A1" and c["n"] == r["n"])
            if r["half"] == "first":
                assert r["queries"] == r["correct"] == 0 and r["accuracy"] is None
            else:
                assert all(r[k] == cell[k] for k in ("queries", "correct", "accuracy"))
        data = (root / arm / "paired.jsonl").read_bytes()
        assert (
            sha256(data[: locked[arm]["prefix_bytes"]]).hexdigest() == locked[arm]["prefix_sha256"]
        )
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == 92
        for n in job.LOADS:
            edits = [r["causal"] for r in rows if r["name"] == "A1" and r["n"] == n]
            assert [x["target"] ^ x["replacement"] for x in edits] == [1, 2]
            scores = summary["first_query"][str(n)]
            assert scores["histories"] == 2
            assert scores["joint"] == sum(job._switch(x, "11") for x in edits)
            if arm == "M0":
                assert scores["joint"] == 0 and scores["old"]["rank"] == 256
    pairs = {"D0": ("C2-0", "D0"), "M0": ("C2-0", "M0"), "Delta_vs_M0": ("Delta", "M0")}
    assert result["paired_changes"].keys() == pairs.keys()
    for label, changes in result["paired_changes"].items():
        left, right = [result["models"][a] for a in pairs[label]]
        assert len(changes) == 46
        for row, x, y in zip(changes, left["cells"], right["cells"], strict=True):
            assert row["gained"] - row["lost"] == x["correct"] - y["correct"]
            assert row["nll_change"] == x["nll"] - y["nll"]
            assert row["difference_pp"] == 100 * (row["gained"] - row["lost"]) / row["queries"]
            if row["name"] == "A1" and row["n"] in job.LOADS:
                a, b = [m["first_query"][str(row["n"])] for m in (left, right)]
                assert row["switch_gained"] - row["switch_lost"] == a["joint"] - b["joint"]
                for side in ("old", "new"):
                    assert row[side + "_nll_change"] == a[side]["nll"] - b[side]["nll"]


def test_audit_and_edits(audit, tmp_path):
    with pytest.raises(ValueError, match="audit digest"):
        job.evaluate({}, tmp_path, audit, _check)
    audit["interventions"]["seed 92 A1 payload"]["count"] -= 1
    with pytest.raises(ValueError, match="intervention mismatch"):
        list(
            job._stream(audit["manifests"]["A1"]["recipe"], _cases, audit, set(), _check, extra={})
        )


def test_leakage_retains_complete_screen(tmp_path, models, audit):
    def leak(module, args, kwargs, output):
        if kwargs.get("memory_off"):
            output[0][:, :, 0] += kwargs["value"].sum(1, keepdim=True)

    with models["M0"].register_forward_hook(leak, with_kwargs=True):
        result = job._run(models, tmp_path, audit, _check, _cases, 2)
    assert result["valid"] is False
    assert result["leakage_failures"] == ["M0"]
    assert all(len(m["cells"]) == 46 for m in result["models"].values())
    assert (tmp_path / "screen" / "decision.json").is_file()


def test_half_by_write_order():
    totals = Counter()
    for n in (16, 32):
        queries = [
            {"intervening_writes": later, "correct": hit}
            for later, hit in ((0, 0), (n // 2, 1), (n // 2 - 1, 0), (n - 1, 0))
        ]
        job._record_order(totals, n, queries)
    rows = job._write_order(totals)
    assert len(rows) == 4
    for r in rows:
        assert r["queries"] == 2
        assert r["correct"] == int(r["half"] == "first")
        assert r["accuracy"] == r["correct"] / 2
