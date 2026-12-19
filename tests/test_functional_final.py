"""Handcrafted histories only. No study data, optimizer or archive required."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import pytest
import torch
from test_shared_final import _cases, _check

from data import cg_k, functional, gain_audit
from data.manifests import fingerprint
from eval import frozen
from eval import functional_final as final
from slrn import functional_preflight, shared_preflight
from slrn.functional_model import NAMESPACE, FunctionalModel


@pytest.fixture
def audit():
    records, ids, edits = {}, {}, defaultdict(list)
    for recipe in frozen.recipes("A-K", 92, 2):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        rows = list(_cases(name, _check))
        records[name] = {
            "recipe": recipe,
            "histories": len(rows),
            "sha256": sha256(b"".join(map(fingerprint, rows))).hexdigest(),
        }
        ids[name] = sha256(b"".join(r.case_id.encode() for r in rows)).hexdigest()
        index = Counter()
        for row in rows:
            x = row.sample
            for kind, edit in cg_k._edits(92, name, x):
                edits[f"seed 92 {name} {kind}"].append(gain_audit._public_bytes(edit))
            if name == "A1" and (n := x.n_writes) in (1, 16, 32):
                edits["seed 92 A1 payload"].append(
                    gain_audit._public_bytes(functional.payload(x, index[n]))
                )
                edits["seed 92 A1 no-op"].append(gain_audit._public_bytes(x))
                index[n] += 1
    return {
        "namespace": NAMESPACE,
        "data_seed": 92,
        "manifests": records,
        "ordered_ids_sha256": ids,
        "interventions": {
            k: {"count": len(v), "public_sha256": sha256(b"".join(v)).hexdigest()}
            for k, v in edits.items()
        },
    }


@pytest.mark.parametrize("kind", ["ids", "payload", "no-op", "leakage"])
def test_stream_pins(audit, kind):
    if kind == "ids":
        audit["ordered_ids_sha256"]["A1"] = "wrong"
    else:
        audit["interventions"]["seed 92 A1 " + kind]["count"] -= 1
    with pytest.raises(ValueError, match="differ|mismatch"):
        list(final._stream(audit["manifests"]["A1"]["recipe"], _cases, audit, set(), _check))


def test_grid(tmp_path, audit, monkeypatch):
    root = tmp_path / "screen"

    def cases(name, check):
        if name != "validation":
            assert (root / "validation.json").exists()
        return _cases(name, check)

    monkeypatch.setattr(final.endpoint, "COUNT", 2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        models = {n: FunctionalModel(n) for n in final.ARMS}
    models["M0"].eval()
    result = final._run(models, tmp_path, audit, _check, cases, 2)
    assert models["S32"].training and not models["M0"].training
    assert len(result["paired_changes"]) == 46 and len(result["near_changes"]) == 8
    assert result["gates"]["leakage"] and not result["flag_followup"]
    assert result["manifests"] == audit["manifests"]
    for k, v in result["files_sha256"].items():
        assert sha256((root / k).read_bytes()).hexdigest() == v
    for name in models:
        locked = json.loads((root / "validation.json").read_bytes())[name]
        data = (root / name / "paired.jsonl").read_bytes()
        assert sha256(data[: locked["prefix_bytes"]]).hexdigest() == locked["prefix_sha256"]
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == 92 and sum("causal" in r for r in rows) == 6
        probe = json.loads((root / name / "probe.json").read_bytes())
        assert len(probe["scores"]) == len(probe["ranks"]) == 256
        original = next(row for row in rows if "causal" in row)
        original["causal"]["target"] += 1
        with pytest.raises(ValueError, match="intact"):
            final._match(original)
    raw = (root / "decision.json").read_bytes()
    assert result.pop("decision_sha256") == sha256(raw).hexdigest()
    assert json.loads(raw) == result


def test_preflight_budget(monkeypatch, tmp_path):
    def fixture(name, batches, check, probe):
        assert probe.milestones == (977,)
        assert probe.model(name).variant == f"{NAMESPACE}/{name}"
        return {"fixture_positions": 5 * 4096}

    monkeypatch.setattr(shared_preflight, "_arm", fixture)
    r = functional_preflight.preflight(tmp_path, _check)
    assert r["passed"] and len(r["arms"]) == 4
    assert r["reserved_positions"] == 81920
    assert r["fitting_positions"] == 4001792
    assert r["max_total_positions"] == 4083712
