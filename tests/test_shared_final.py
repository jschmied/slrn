"""Small handcrafted CPU grids, with no fitted models or evaluation streams."""

import json
from collections import defaultdict
from hashlib import sha256
from itertools import product

import numpy as np
import pytest
import torch

from data import cg_k, gain_audit
from data.manifests import AK_CELLS, Case, fingerprint
from data.synthetic import LOADS, _events
from eval import frozen
from eval import shared_endpoint as endpoint
from eval import shared_endpoint_reads as reads
from eval import shared_final as final
from slrn.shared_model import NAMESPACE, SharedModel
from slrn.shared_run import _screen


def _check():
    pass


def _cases(name, check):
    validation = name == "validation"
    loads, bins = (LOADS, ("near", "far")) if validation else AK_CELLS[name]
    for n, split, equal in product(loads, bins, (False, True)):
        check()
        lag = {"near": 8, "boundary1": 32, "boundary2": 64, "far": 128}[split]
        writes = {j: (j, 7 if equal else j) for j in range(n)}
        questions = {j + lag: j for j in range(max(n - 8, 0), n)}
        yield Case(
            f"{name}/{split}/{n}/{equal}",
            _events(512, writes, questions, split),
            source="A-K" if validation else name,
            phase="validation" if validation else "screening",
        )


@pytest.fixture
def audit():
    records, ids, edits = {}, {}, defaultdict(list)
    for recipe in frozen.recipes("A-K", 82, 2):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        rows = list(_cases(name, _check))
        records[name] = {
            "recipe": recipe,
            "histories": len(rows),
            "sha256": sha256(b"".join(map(fingerprint, rows))).hexdigest(),
        }
        ids[name] = sha256(b"".join(r.case_id.encode() for r in rows)).hexdigest()
        for row in rows:
            for kind, edit in cg_k._edits(cg_k._SEED, name, row.sample):
                edits[f"seed 82 {name} {kind}"].append(gain_audit._public_bytes(edit))
    return {
        "namespace": NAMESPACE,
        "data_seed": 82,
        "manifests": records,
        "ordered_ids_sha256": ids,
        "exchange_no_ops": 2,
        "interventions": {
            k: {"count": len(v), "public_sha256": sha256(b"".join(v)).hexdigest()}
            for k, v in edits.items()
        },
    }


@pytest.fixture
def models():
    result = {}
    with torch.random.fork_rng(devices=[]):
        for name in endpoint.ARMS:
            torch.default_generator.manual_seed(101)
            result[name] = SharedModel(name)
    return result


def test_full_screen_with_native_untrained_models(tmp_path, models, audit):
    root = tmp_path / "screen"
    opened = []

    def cases(name, check):
        if name != "validation":
            assert (root / "validation.json").exists()
        opened.append(name)
        return _cases(name, check)

    models["M0"].eval()
    result = final._run(models, tmp_path, audit, _check, cases, 2)
    assert models["S32"].training and not models["M0"].training
    assert opened == ["validation", *frozen.GROUPS["A-K"]]
    assert result["manifests"] == audit["manifests"]
    assert result["gates"]["leakage"] and not result["flag_followup"]
    assert len(result["paired_changes"]) == 46
    assert len(result["near_changes"]) == 8
    raw = (root / "decision.json").read_bytes()
    assert set(result["files_sha256"]) == {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name != "decision.json"
    }
    files = {
        str(path.relative_to(tmp_path)): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert _screen(tmp_path, {"files": files, "screen": result}) is True
    assert result.pop("decision_sha256") == sha256(raw).hexdigest()
    assert json.loads(raw) == result
    for name, digest in result["files_sha256"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    for arm, summary in result["models"].items():
        assert summary["state_bytes_per_block"] == ([1536, 0] if arm == "S32" else [1024, 1024])
        assert summary["kv_and_position_bytes_per_block"] == [33024, 33024]
        assert summary["replays"] == {"memory_off": 12, "exchange": 4, "target_only": 4}
        assert len(summary["memory_off"]) == 3
        assert f"{arm}/probe.json" in result["files_sha256"]
        probe = json.loads((root / arm / "probe.json").read_bytes())
        scores = np.asarray(probe["scores"])
        assert scores.shape == (256, 256) and probe["key"] == 1
        assert (scores >= scores.diagonal()[:, None]).sum(1).tolist() == probe["ranks"]
        assert endpoint.ranks(probe["ranks"]) == summary["probe"]
        data = (root / arm / "paired.jsonl").read_bytes()
        lock = json.loads((root / "validation.json").read_bytes())[arm]
        assert sha256(data[: lock["prefix_bytes"]]).hexdigest() == lock["prefix_sha256"]
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == 92 and all(r["name"] == "validation" for r in rows[:32])
        assert sum("read_only" in r for r in rows) == 6
        primary = [r for r in rows if "first_query" in r]
        assert len(primary) == 4
        for row in primary:
            edit = row["first_query"]
            assert (edit["target_write"], edit["other_write"]) == (
                (0, 1) if row["n"] == 4 else (8, 0)
            )
            assert edit["no_op"] == (edit["outcome"] is None)
            assert edit["intact"]["prediction"] == row["query_metadata"][0]["prediction"]
            if edit["no_op"]:
                assert edit["intact"] == edit["edited"]
            else:
                assert edit["edited_target"] == edit["other_write"]
            parts = row["competition"]["matrices"]
            assert len(parts) == (1 if arm == "S32" else 2)
            assert len(parts[0]["other_key_squared"]) == row["n"] - 1
            summed = row["competition"]["sum"]
            np.testing.assert_allclose(
                summed["target"],
                np.array(parts[0]["projected"]["target"]) + parts[-1]["projected"]["target"],
                atol=1e-6,
            )
        for cell in summary["first_query"].values():
            assert cell["eligible"] == cell["no_ops"] == 1
            assert cell["read_only"]["histories"] == 2
            assert not any(cell["undefined_other_over_target"].values())
        assert all(not block._forward_pre_hooks for block in models[arm].blocks)


def test_bootstrap_matches_independent_stratified_draws():
    paired = {
        4: [(0.25, 0.5), (0.5, 0.25), (1, 0.25), (1, 1), (0.75, 0.25)],
        16: [(0.125, 0.25), (0.75, 0.25), (0.375, 0), (1, 1), (0.5, 0.5)],
    }
    rng = np.random.default_rng(81)
    samples = []
    for n in (4, 16):
        scores = np.array(paired[n])
        rows = scores[rng.integers(5, size=(10_000, 5))].mean(1)
        samples.append(100 * (rows[:, 0] - rows[:, 1]))
    primary = endpoint.bootstrap(paired, _check)
    assert primary["draws"] == 10000 and primary["bootstrap_seed"] == 81
    assert primary["difference_pp"] == 20
    np.testing.assert_allclose(
        primary["ci95_pp"], np.percentile(np.mean(samples, axis=0), [2.5, 97.5], method="linear")
    )
    for cell, sample in zip(primary["cells"], samples, strict=True):
        np.testing.assert_allclose(
            cell["ci95_pp"], np.percentile(sample, [2.5, 97.5], method="linear"), atol=1e-12
        )


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "full_m",
        "full_s",
        "rank",
        "hits",
        "primary",
        "lower",
        "negative",
        "near",
        "joint4",
        "joint16",
        "no_pairs",
        "leak",
    ],
)
def test_locked_thresholds(failure):
    isolated = {
        "S32": {"histories": 1000, "rank_sum": 2500, "strict_hits": 780, "full_hits": 900},
        "M0": {"histories": 1000, "rank_sum": 1500, "strict_hits": 800, "full_hits": 900},
    }
    # Exactly +3 pooled and zero at one load.
    primary = endpoint.bootstrap({4: [(0, 0)] * 100, 16: [(0.125, 0)] * 48 + [(0, 0)] * 52}, _check)
    assert primary["difference_pp"] == 3 and primary["ci95_pp"][0] > 0
    near = [{"n": n, "difference_pp": -2} for n in LOADS]
    swaps = {
        a: {n: {"eligible": 999, "both": 100 + int(a == "S32")} for n in ("4", "16")}
        for a in endpoint.ARMS
    }
    if failure in ("full_s", "full_m"):
        isolated["S32" if failure == "full_s" else "M0"]["full_hits"] -= 1
    elif failure == "rank":
        isolated["S32"]["rank_sum"] += 1
    elif failure == "hits":
        isolated["S32"]["strict_hits"] -= 1
    elif failure == "primary":
        primary["difference_pp"] = 2.9999
    elif failure == "lower":
        primary["ci95_pp"][0] = 0
    elif failure == "negative":
        primary = endpoint.bootstrap(
            {4: [(0, 0.25)] + [(0, 0)] * 99, 16: [(0.125, 0)] * 100}, _check
        )
    elif failure == "near":
        near[-1]["difference_pp"] = -2.00001
    elif failure in ("joint4", "joint16"):
        swaps["S32"][failure.removeprefix("joint")]["both"] -= 1
    elif failure == "no_pairs":
        for arm in swaps.values():
            arm["4"] = {"eligible": 0, "both": 0}
    result = endpoint.decide(primary, isolated, near, swaps, ["M0"] if failure == "leak" else [])
    assert result["flag_followup"] is (failure is None)
    if failure == "no_pairs":
        assert result["joint_exchange"][0]["difference_pp"] is None
    if failure == "leak":
        assert result["decision"] == "invalid"
    if failure in ("rank", "hits", "full_m", "full_s"):
        assert result["decision"] == "close_isolated"


@pytest.mark.parametrize("a", endpoint.ARMS)
@torch.inference_mode()
def test_tied_ranks_and_strict_exchange(a, models, tmp_path):
    model = models[a].eval()
    model.head[-1].weight.zero_()
    arm = final._Memory(model, _check)
    batch = [r for r in _cases("A1", _check) if r.sample.n_writes == 4]
    swapped = [
        next(x for k, x in cg_k._edits(cg_k._SEED, "A1", r.sample) if k == "exchange")
        for r in batch
    ]
    path = tmp_path / "test.jsonl"
    with path.open("xb") as out:
        arm.score("A1", batch, False, swapped, out)
    r, equal = map(json.loads, path.read_bytes().splitlines())
    assert r["read_only"]["rank"] == 256
    assert r["first_query"]["intact"]["correct"]
    assert not r["first_query"]["intact"]["strict_win"]
    assert r["first_query"]["outcome"] == "neither"
    assert equal["first_query"]["outcome"] is None
    assert reads.probe(model)["ranks"] == [256] * 256


@torch.inference_mode()
def test_bad_cache_or_key_norm(models):
    model = models["S32"].eval()
    s = next(_cases("A1", _check)).sample
    x = {k: v[None] for k, v in s.public().items()}
    _, cache = model(**x)
    cache[1].state = cache[0].state
    with pytest.raises(ValueError, match="duplicate shared"):
        final._cache(cache, x["kind"], True, False)
    cache[1].state = None
    cache[0].state[0, 0, 0] = torch.nan
    with pytest.raises(FloatingPointError):
        final._cache(cache, x["kind"], True, False)
    model.memory.W_key.weight.zero_()
    with pytest.raises(ValueError, match="floor"):
        reads.probe(model)


def test_wrong_seed_or_historical_edit_receipt(models, tmp_path, audit):
    audit["data_seed"] = 62
    with pytest.raises(ValueError, match="evaluation audit"):
        final._run(models, tmp_path, audit, _check, _cases, 2)
    audit["data_seed"] = 82
    edits = audit["interventions"]
    edits["seed 62 A1 exchange"] = edits.pop("seed 82 A1 exchange")
    with pytest.raises(ValueError, match="intervention receipt"):
        final._run(models, tmp_path, audit, _check, _cases, 2)
    assert not list(tmp_path.iterdir())


def test_validation_mismatch_never_opens_screen(models, tmp_path, audit):
    audit["ordered_ids_sha256"]["validation"] = "bad"

    def only_validation(name, check):
        assert name == "validation"
        return _cases(name, check)

    with pytest.raises(ValueError, match="validation manifest"):
        final._run(models, tmp_path, audit, _check, only_validation, 2)
    assert not (tmp_path / "screen/validation.json").exists()
    assert all(m.training for m in models.values())


@torch.inference_mode()
def test_equal_exchange_logit_change_rejected_and_hooks_removed(models, tmp_path):
    model = models["S32"].eval()
    arm = final._Memory(model, _check)
    case = next(
        c for c in _cases("A1", _check) if c.sample.n_writes == 4 and c.sample.value[0] == 7
    )
    # The only alteration is on the nominal no-op replay, after target-only.
    calls = 0

    def perturb(module, args, kwargs, output):
        nonlocal calls
        if kwargs["kind"].shape[1] == 512:
            calls += 1
            if calls == 3:
                output[0][0, case.sample.queries[0].position, 200] += 1

    with (
        model.register_forward_hook(perturb, with_kwargs=True),
        (tmp_path / "rows").open("xb") as out,
        pytest.raises(ValueError, match="equal-byte"),
    ):
        arm.score("A1", [case], False, [case.sample], out)
    assert all(not block._forward_pre_hooks for block in model.blocks)
