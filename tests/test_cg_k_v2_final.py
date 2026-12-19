"""Small handcrafted CPU grids only, including the complete memory screen."""

import json
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.gain_audit import _public_bytes
from data.manifests import AK_CELLS, Case, fingerprint
from data.synthetic import LOADS, WRITE, _events
from eval import cg_k_v2_exchange as exchange
from eval import cg_k_v2_final as final
from eval import decision, frozen
from slrn.attention import KV
from slrn.cg_k_v2 import CGModel
from slrn.model import Cache


def _check():
    pass


def _cases(name, check):
    validation = name == "validation"
    loads, splits = (LOADS, ("near", "far")) if validation else AK_CELLS[name]
    for n, split, equal in product(loads, splits, (False, True)):
        check()
        lag = {"near": 8, "boundary1": 32, "boundary2": 64, "far": 128}[split]
        writes = {i: (i, 7 if equal else i) for i in range(n)}
        questions = {i + lag: i for i in range(max(n - 8, 0), n)}
        yield Case(
            f"{name}/{split}/{n}/{equal}",
            _events(512, writes, questions, split),
            source="A-K" if validation else name,
            phase="validation" if validation else "screening",
        )


def _swap(s):
    t = s.queries[0].write_position
    other = 0 if t else 1
    v = s.value.clone()
    v[t], v[other] = s.value[other], s.value[t]
    return replace(s, value=v)


@pytest.fixture
def audit():
    records, ids = {}, {}
    edits = defaultdict(list)
    for recipe in frozen.recipes("A-K", 62, 2):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        rows = list(_cases(name, _check))
        records[name] = {
            "recipe": recipe,
            "histories": len(rows),
            "sha256": sha256(b"".join(map(fingerprint, rows))).hexdigest(),
        }
        ids[name] = sha256(b"".join(r.case_id.encode() for r in rows)).hexdigest()
        for r in rows:
            s = r.sample
            if name == "A1" and s.n_writes in (4, 16):
                edits["seed 62 A1 exchange"].append(_public_bytes(_swap(s)))
            if name == "A2-H2-K" or (name == "A1" and s.n_writes == 16):
                v = s.value.clone()
                v[s.queries[-1].write_position] += 1
                edits[f"seed 62 {name} leakage"].append(_public_bytes(replace(s, value=v)))
    return {
        "namespace": "cg-k-v2",
        "data_seed": 62,
        "manifests": records,
        "ordered_ids_sha256": ids,
        "interventions": {
            k: {"count": len(v), "public_sha256": sha256(b"".join(v)).hexdigest()}
            for k, v in edits.items()
        },
        "exchange_no_ops": 2,
    }


class _Block(torch.nn.Module):
    memory = SimpleNamespace(state_shape=(16, 16))

    def forward(self, kind, value, write):
        if not torch.equal(write, kind == WRITE):
            # The original bytes and events are still available on the local path.
            assert (write.sum(1) == 1).all()
            assert ((kind == WRITE).sum(1) > 1).all()
            assert (value.sum(1) > 0).all()
        return write


class _Fixture(torch.nn.Module):
    task, permutation = "A-K", "P1"

    def __init__(self, name, fault=None):
        super().__init__()
        self.name = name
        self.variant = f"cg-k-v2/{name}"
        self.blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.bias = torch.nn.Parameter(torch.zeros(256))
        self.fault = fault

    def forward(self, kind, key, value, lag, *, valid=None, cache=None, memory_off=False):
        assert torch.is_inference_mode_enabled() and not self.training
        logits = self.bias.expand(*kind.shape, -1).clone()
        if valid is not None:
            assert not valid.any() and cache
            if self.fault == "padding":
                logits.fill_(1)
            return logits, cache
        assert cache is None and not lag.any()
        masks = [block(kind, value, kind == WRITE) for block in self.blocks]
        assert torch.equal(*masks)
        if not memory_off or self.fault == "leak":
            # Keys in the fixture equal their write positions.
            pred = value.gather(1, key)
            if self.name == "C2-0":
                far = (torch.arange(512) - key >= 128) & (masks[0].sum(1, keepdim=True) > 1)
                pred = pred.masked_fill(far, 255)
            logits.scatter_(2, pred[..., None], 5)
            if self.fault == "tie":
                logits[..., 255] = 5
        width = 32
        positions = torch.arange(480, 512).expand(len(kind), -1)
        kv = torch.zeros(1).expand(len(kind), 2, width, 64)
        state = torch.zeros(len(kind), 16, 16)
        if self.fault == "state":
            state[0, 0, 0] = torch.nan
        if self.fault == "logits":
            logits[0, 0, 0] = torch.nan
        return logits, [Cache(KV(kv, kv, positions), state, memory_off) for _ in self.blocks]


def _models(fault=None):
    return {a: _Fixture(a, fault if a == "Q4-0" else None) for a in final._ARMS}


@pytest.mark.parametrize("fault", [None, "leak", "tie"])
def test_full_grid_and_gates(tmp_path, audit, fault):
    root = tmp_path / "screen"
    opened = []

    def cases(name, check):
        if name != "validation":
            assert set(json.loads((root / "validation.json").read_bytes())) == set(final._ARMS)
        opened.append(name)
        return _cases(name, check)

    models = _models(fault)
    models["M0"].eval()
    result = final._run(models, tmp_path, audit, _check, cases, 2)
    assert models["C2-0"].training and not models["M0"].training
    assert opened == ["validation", *frozen.GROUPS["A-K"]]
    assert result["flag_followup"] is (fault is None)
    assert result["leakage_failures"] == (["Q4-0"] if fault == "leak" else [])
    assert result["gates"]["exchange"] is (fault != "tie")
    assert result["primary"]["ci95_pp"] == [100, 100]
    assert result["primary"]["difference_pp"] == 100
    assert [r["n"] for r in result["near_changes"]] == list(LOADS)
    assert result["isolated_failures"] == []
    assert result["manifests"] == audit["manifests"]
    decision_file = (root / "decision.json").read_bytes()
    assert sha256(decision_file).hexdigest() == result.pop("decision_sha256")
    assert json.loads(decision_file) == result
    for path, digest in result["files_sha256"].items():
        assert sha256((root / path).read_bytes()).hexdigest() == digest
    for a, summary in result["models"].items():
        assert len(summary["cells"]) == 46 and summary["padding_ok"]
        assert len(summary["memory_off"]) == 3
        assert summary["replays"] == {"memory_off": 12, "exchange": 4, "target_only": 4}
        assert summary["replay_sequences"] == 20
        assert all(c["sequences"] == 2 for c in summary["leakage_checks"])
        assert summary["state_bytes_per_block"] == [1024] * 2
        raw = (root / a / "paired.jsonl").read_bytes()
        lock = json.loads((root / "validation.json").read_bytes())[a]
        assert sha256(raw[: lock["prefix_bytes"]]).hexdigest() == lock["prefix_sha256"]
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == 92 and all(r["name"] == "validation" for r in rows[:32])
        assert sum("leakage_max_abs" in r for r in rows) == 6
        first = [r["first_query"] for r in rows if "first_query" in r]
        assert len(first) == 4
        assert [(r["target_write"], r["other_write"]) for r in first] == [(0, 1)] * 2 + [(8, 0)] * 2
        for r in first:
            assert r["no_op"] == (r["outcome"] is None)
            assert r["target_only"]["correct"]
            if a == "Q4-0" and fault == "tie":
                assert r["intact"]["correct"] and not r["intact"]["strict_win"]
        for cell in summary["first_query"].values():
            assert cell["no_ops"] == cell["eligible"] == 1
            assert cell["both"] == int(a != "C2-0" and not (a == "Q4-0" and fault == "tie"))
    with pytest.raises(FileExistsError):
        final._run(models, tmp_path, audit, _check, cases, 2)


@pytest.mark.parametrize("arm", final._ARMS)
@torch.inference_mode()
def test_native_memory_hooks_and_padding(arm):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61)
        model = CGModel(arm).eval()
    batch = [c.sample for c in _cases("A1", _check) if c.sample.n_writes == 4]
    inputs = {k: torch.stack([s.public()[k] for s in batch]) for k in batch[0].public()}
    wrapper = final._Memory(model, _check)
    intact = wrapper(**inputs, memory_off=False)[0][:, 128]
    masks = []

    def observe(block, args, output):
        masks.append((args[1].values.clone(), args[2].clone()))

    hooks = [b.register_forward_hook(observe) for b in model.blocks]
    try:
        rows = list(exchange.replay(wrapper, batch, list(map(_swap, batch)), intact))
    finally:
        for h in hooks:
            h.remove()
    assert len(rows) == 2 and rows[1]["no_op"]
    assert wrapper.cost["padding_ok"] and len(masks) == 4
    for features, mask in masks[:2]:
        assert torch.equal(features[:, :4], model.value(inputs["value"][:, :4]))
        assert mask[:, 0].all() and mask.sum() == 2
    assert all(mask.sum() == 8 for _, mask in masks[2:])
    assert torch.equal(model(**inputs)[0][:, 128], intact)


def test_paired_stratified_bootstrap_reference():
    # A history has four or eight correlated queries. Compare a separate
    # whole-matrix draw with the evaluator's bounded-memory implementation.
    paired = {
        4: [[0, 0.25, 0, 0], [1, 0.75, 0, 0], [0.25, 0.75, 0, 0], [1, 1, 1, 1]],
        16: [[0.875, 1, 1, 1], [1, 0.125, 0, 0], [0.5, 0.875, 0, 0], [0.125, 1, 1, 1]],
    }
    rng = np.random.default_rng(61)
    reference = []
    for n in (4, 16):
        rows = np.array(paired[n])
        scores = rows[rng.integers(4, size=(10000, 4))].mean(axis=1)
        reference.append(100 * (scores[:, 1] - scores[:, 0]))
    result = final._bootstrap(paired, _check)
    assert result["difference_pp"] == 12.5
    assert (
        result["ci95_pp"]
        == np.percentile(np.mean(reference, axis=0), [2.5, 97.5], method="linear").tolist()
    )
    for cell, draws in zip(result["cells"], reference, strict=True):
        assert cell["ci95_pp"] == np.percentile(draws, [2.5, 97.5], method="linear").tolist()


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "near",
        "exchange4",
        "exchange16",
        "no_swaps",
        "floor_c",
        "floor_q",
        "small",
        "zero_lower",
    ],
)
def test_locked_thresholds(failure):
    means = {a: {("A1", "far", n): 0.25 for n in (1, 4, 16)} for a in final._ARMS}
    means["M0"]["A1", "far", 1] = 0
    if failure in ("floor_c", "floor_q"):
        arm = "C2-0" if failure == "floor_c" else "Q4-0"
        means[arm]["A1", "far", 1] = decision.CHANCE_LIMIT
    paired = {n: [[0, 0.25, 0, 0]] * 12 + [[0, 0, 0, 0]] * 88 for n in (4, 16)}
    if failure == "small":
        paired[16][0] = [0, 0.125, 0, 0]
    if failure == "zero_lower":
        paired = {
            4: [[0, 1, 0, 0]] + [[0, 0, 0, 0]] * 49,
            16: [[0, 1, 0, 0]] * 2 + [[0, 0, 0, 0]] * 48,
        }
    near = {n: [np.ones(100, dtype=bool), np.ones(100, dtype=bool)] for n in LOADS}
    near[128][1][: 3 if failure == "near" else 2] = False
    swaps = {
        a: {str(n): {"eligible": 100, "both": int(a == "Q4-0")} for n in (4, 16)}
        for a in final._ARMS
    }
    if failure in ("exchange4", "exchange16"):
        swaps["Q4-0"][failure.removeprefix("exchange")]["both"] = 0
    if failure == "no_swaps":
        for arm in swaps.values():
            arm["4"] = {"eligible": 0, "both": 0}
    result = final._endpoints(means, paired, near, swaps, [], _check)
    assert result["flag_followup"] is (failure is None)
    if failure != "small":
        assert result["primary"]["difference_pp"] == 3
    if failure == "zero_lower":
        assert result["primary"]["ci95_pp"][0] == 0
    if failure == "no_swaps":
        assert result["joint_exchange"][0]["difference_pp"] is None


@pytest.mark.parametrize("fault", ["state", "logits", "padding"])
def test_forward_failure_restores_modes(tmp_path, audit, fault):
    models = _models(fault)
    with pytest.raises((FloatingPointError, ValueError), match="finite|padded"):
        final._run(models, tmp_path, audit, _check, _cases, 2)
    assert all(m.training for m in models.values())
    assert not (tmp_path / "screen/validation.json").exists()


@pytest.mark.parametrize(
    "fault", ["ids", "manifest", "intervention", "no_ops", "lock", "rows", "deadline"]
)
def test_corrupt_evidence_or_interruption_cannot_produce_decision(tmp_path, audit, fault):
    root = tmp_path / "screen"
    opened = []
    if fault == "ids":
        audit["ordered_ids_sha256"]["validation"] = "bad"
    if fault == "manifest":
        audit["manifests"]["validation"]["sha256"] = "bad"
    if fault == "intervention":
        audit["interventions"]["seed 62 A1 exchange"]["count"] -= 1
    if fault == "no_ops":
        audit["exchange_no_ops"] = 0

    def cases(name, check):
        opened.append(name)
        if name == "A-Near":
            if fault == "lock":
                (root / "validation.json").write_bytes(b"{}")
            if fault == "rows":
                path = root / "D0/paired.jsonl"
                path.write_bytes(b" " + path.read_bytes())
        return _cases(name, check)

    def check():
        if fault == "deadline" and "A1" in opened:
            raise TimeoutError("deadline")

    models = _models()
    with pytest.raises(
        (ValueError, TimeoutError), match="audit|intervention|receipt|checksum|deadline"
    ):
        final._run(models, tmp_path, audit, check, cases, 2)
    if fault in ("ids", "manifest"):
        assert opened == ["validation"]
    assert not (root / "decision.json").exists()
    assert all(m.training for m in models.values())


def test_wrong_arm_or_namespace_before_streams(tmp_path, audit):
    models = _models()
    models["D0"].variant = "cg-k-v1/D0"
    with pytest.raises(ValueError, match="wrong memory"):
        final.evaluate(models, tmp_path, audit, _check)
    del models["D0"]
    with pytest.raises(ValueError, match="four memory"):
        final.evaluate(models, tmp_path, audit, _check)
    assert not list(tmp_path.iterdir())


@torch.inference_mode()
def test_no_op_mismatch_and_hook_cleanup():
    model = _Fixture("Q4-0").eval()
    arm = final._Memory(model, _check)
    sample = next(
        c.sample for c in _cases("A1", _check) if c.sample.n_writes == 4 and c.sample.value[0] == 7
    )
    inputs = {k: v[None] for k, v in sample.public().items()}
    intact = arm(**inputs, memory_off=False)[0][:, 128]
    with pytest.raises(ValueError, match="equal-byte"):
        list(exchange.replay(arm, [sample], [sample], intact + 0.001))
    model.fault = "state"
    with pytest.raises(FloatingPointError):
        list(exchange.replay(arm, [sample], [sample], intact))
    assert all(not block._forward_pre_hooks for block in model.blocks)


def test_exact_three_points_with_opposing_cell_effects():
    # 323/4000 and -166/8000 pool to exactly +3 pp. Averaging the
    # separately rounded cell estimates would drop below the cutoff.
    paired = {
        4: [[0, 0.25, 0, 0]] * 323 + [[0, 0, 0, 0]] * 677,
        16: [[0.125, 0, 0, 0]] * 166 + [[0, 0, 0, 0]] * 834,
    }
    primary = final._bootstrap(paired, _check)
    assert primary["difference_pp"] == 3
    assert primary["ci95_pp"][0] > 0
