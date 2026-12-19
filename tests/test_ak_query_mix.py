import hashlib
import json

import numpy as np
import pytest

from eval import ak_query_mix as mix


def test_cluster_draws():
    indices = np.random.default_rng(mix.SEED).integers(12, size=(201, 12))
    w = mix._draws(12, 201)
    np.testing.assert_array_equal(w[0], np.ones(12))
    np.testing.assert_array_equal(w[1:], [np.bincount(i, minlength=12) for i in indices])


def test_standardization(monkeypatch):
    monkeypatch.setattr(mix, "PAIRS", {"pair": ("test", "ref")})
    # Two strata with (1,3) and (1,1) observations, plus ten unmatched later queries.
    strata = [0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2]
    identity = [(200, 70, 130, s, 1) for s in strata]
    hits = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    data = {"test": np.column_stack((hits, 1 - hits)), "ref": np.zeros((16, 2))}
    result = mix.analyze(identity, data, draws=100)
    assert len(result["cells"]) == 128
    assert result["shared_cells"] == 2
    cell = result["cells"][0]
    assert cell["weight"] == 0.6
    assert cell["q2_8"]["queries"] == 3 and cell["q2_8"]["histories"] == 1
    assert result["cells"][1]["q1"]["effects"] == {}
    assert result["raw"]["q1"]["effects"]["pair"]["accuracy_pp"]["estimate"] == 50
    std = result["standardized"]
    assert std["q2_8"]["eligible"]["queries"] == 4
    gap = std["q1_minus_q2_8"]["effects"]["pair"]
    assert gap["accuracy_pp"] == {"estimate": 20, "ci95": None}
    assert gap["nll_nats"]["estimate"] == pytest.approx(-0.2)
    identity[0] = identity[8] = (220, 10, 210, 31, 1)
    result = mix.analyze(identity, data, draws=100)
    assert result["shared_cells"] == 0
    assert result["standardized"]["q1"]["effects"] == {}
    json.dumps(result, allow_nan=False)


def test_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, "COUNT", 12)
    monkeypatch.setattr(mix, "PAIRS", {"pair": ("a", "b")})
    roots = {key: tmp_path / key for key in mix.PINS}
    model = {
        "cells": [
            {
                "name": "A1",
                "n": 32,
                "split": "far",
                "queries": 96,
                "sequences": 12,
                "correct": 96,
                "nll": 1,
            }
        ],
        "first_query": {"32": {"old": {"nll": 1}}},
    }
    metric = {"count": 96, "gained": 0, "lost": 0, "ci95_pp": [0, 0]}
    contrast = {"accuracy": metric, "first_half_accuracy": metric}

    def setup(mismatch=False):
        for key, root in roots.items():
            report = {
                "passed": True,
                "screen": {"data_seed": 92, "valid": True, "models": {"a": model, "b": model}},
                "files": {},
                "bootstrap": {"contrasts": {"pair": contrast}},
            }
            (root / "screen").mkdir(exist_ok=True, parents=True)
            if key != "replication":
                name = "a" if key == "c2" else "b"
                path = f"screen/{name}/paired.jsonl"
                file = root / "screen" / path
                file.parent.mkdir(exist_ok=True, parents=True)
                qs = [
                    {
                        "position": 200 + i,
                        "write_position": 72 + i,
                        "lag": 128,
                        "load_at_query": 32,
                        "intervening_writes": 31 - i,
                        "correct": 1,
                        "prediction": i,
                        "target": i,
                        "nll": 1,
                    }
                    for i in range(8)
                ]
                if mismatch and name == "b":
                    qs[-1].update(target=123, prediction=123)
                with file.open("w") as f:
                    for i in range(12):
                        row = {
                            "case_id": mix._case_id(i),
                            "name": "A1",
                            "n": 32,
                            "split": "far",
                            "queries": 8,
                            "correct": 8,
                            "lags": [128] * 8,
                            "query_metadata": qs,
                            "causal": {"paths": {"11": {"old": {"nll": 1}}}},
                        }
                        print(json.dumps(row), file=f)
                report["files"][path] = hashlib.sha256(file.read_bytes()).hexdigest()
            raw = json.dumps(report).encode()
            (root / "screen/report.json").write_bytes(raw)
            monkeypatch.setitem(mix.PINS, key, hashlib.sha256(raw).hexdigest())

    setup()
    result = mix.run(roots)
    assert result["all"]["effects"]["pair"]["nll_nats"]["ci95"] == [0, 0]
    with (roots["sweep"] / "screen/screen/b/paired.jsonl").open("ab") as f:
        f.write(b'{"name":"A1","split":"far","n":16}')
    with pytest.raises(ValueError, match="digest"):
        mix.run(roots)
    setup(True)
    with pytest.raises(ValueError, match="unmatched queries"):
        mix.run(roots)
    (roots["c2"] / "screen/report.json").write_text("{}")
    with pytest.raises(ValueError, match="screen digest"):
        mix.run(roots)
