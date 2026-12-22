"""Fresh load grid, cap accounting, controls and simultaneous bounds."""

from argparse import Namespace
from collections import Counter

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from slrn.adapter.bench import Rendered
from slrn.adapter.direct_panel.sites import PanelBridge
from slrn.adapter.p3_kv.capture import unpack
from slrn.adapter.p3_load.evidence import compact, split
from slrn.adapter.p3_load.experiment import ARMS, cache_load, shard
from slrn.adapter.p3_load.inputs import LOADS, derange, draw
from slrn.adapter.p3_load.memory import Policy, matrix, policies, search
from slrn.adapter.p3_load.metrics import decision, primary, readers, recount
from slrn.adapter.p3_load.protocol import LIMIT, STUDY, admit
from slrn.adapter.p3_load.runner import execute
from slrn.adapter.s1_data import Case
from slrn.adapter.s1_model import Adapter
from slrn.adapter.site_scale.capture import read
from slrn.adapter.stable_address.inputs import WriteInput
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_new_histories():
    for n in LOADS:
        for i in range(128):
            h = draw(n, i)
            assert len(set(h.keys)) == n and len(set(h.queries)) == 8
            names, relations = zip(*h.keys, strict=True)
            assert set(Counter(names).values()) == {2}
            assert len(set(relations)) == min(16, n // 2)
            assert set(Counter(relations).values()) == {max(2, n // 16)}
            assert sorted(q // (n // 4) for q in h.queries) == [0, 0, 1, 1, 2, 2, 3, 3]
            q = h.queries[h.change]
            assert q // (n // 4) == i % 4 and h.new != h.labels[q]
            perm = derange(n, i)
            assert sorted(perm) == list(range(n)) and all(j != k for j, k in enumerate(perm))
    assert draw(128, 0) == draw(128, 0) and draw(16, 0) != draw(16, 1)
    with pytest.raises(ValueError, match="outside load"):
        draw(160, 0)


def test_packed_payloads():
    x = torch.eye(128).expand(2, -1, -1)
    for small in (False, True):
        for p in policies(128, small):
            i = p.indices(128, [17, 23], "cpu")
            assert (i[:, 1:] > i[:, :-1]).all()
            if p.name.startswith("sample"):
                assert not torch.equal(i[0], i[1])
                assert torch.equal(i.flip(0), p.indices(128, [23, 17], "cpu"))
            else:
                assert torch.equal(i[0], torch.arange(128 - p.slots, 128))
            k = p.store(x, i)
            assert p.payload(k, k) == (p.cap or 131072)
            q = k.float()[:, :8]
            assert torch.equal(search(k, q, 12.0)["own"]["hard"], torch.arange(8).expand(2, 8))
    assert matrix(x, True)[0].nbytes == 32768
    with pytest.raises(ValueError, match="KV cap"):
        Policy("all", 128, False, 65536).payload(x, x)
    with pytest.raises(ValueError, match="ridge cap"):
        matrix(torch.ones(1, 129, 128))


def test_simultaneous_gate():
    grid = {n: {k: {"lower": 0.01} for k in readers(n, capped=True)} for n in LOADS}
    assert [len(grid[n]) for n in LOADS] == [4, 4, 4, 6, 6]
    assert "all32-hard" not in grid[96] and "all16-hard" in grid[128]
    grid[128]["all16-hard"]["lower"] = 0
    assert decision(grid) == [16, 32, 64, 96]
    grid[96].pop("sample64-soft")
    with pytest.raises(ValueError, match="family"):
        decision(grid)
    y = np.zeros((4, 8), int)
    records = {k + "-clean": {"original/full": np.ones_like(y)} for k in readers(96, capped=True)}
    records["T-clean"] = {"original/full": y}
    # One intact pair always wins, the other always ties.
    records["all16-hard-clean"]["original/full"][2:] = 0
    bounds = primary(96, records, y)
    assert bounds["all16-hard"]["estimate"] == 0.5 and bounds["all16-hard"]["lower"] == 0
    assert bounds["last64-hard"]["lower"] == 1


def test_receipt_and_output_guards(tmp_path):
    assert LIMIT == 2100 and STUDY == 1500
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        admit(tmp_path, {}, {})
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(p3_kv=tmp_path, out=tmp_path / "child"))


def tiny_cases(n):
    cases, writers = [], []
    for i in range(16):
        h = draw(n, i)
        seq = tuple((1, 2, j + 12, i + 20, 7) for j in range(n))
        tokens = tuple(v for j, label in enumerate(h.labels) for v in (j + 12, label + 20, 5))
        edit = list(tokens)
        edit[3 * h.queries[h.change] + 1] = h.new + 20
        row = Rendered(
            tokens,
            tuple(edit),
            tuple(range(1, 3 * n, 3)),
            (5,) * 512,
            tuple(seq[j] for j in h.queries),
            tuple(h.labels[j] for j in h.queries),
            h.change,
            h.new,
        )
        cases.append(Case(i, h, row, derange(n, i)))
        writers.append(WriteInput(len(tokens) + 512, seq))
    return cases, writers, {}


@torch.no_grad()
def test_overflow_shard(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(65)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=600,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
                attn_implementation="sdpa",
            )
        )
        .to(torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    heads = {a: Adapter(model, a).eval().requires_grad_(False) for a in ARMS}
    bridges = {a: PanelBridge(model, "linear").eval().requires_grad_(False) for a in ARMS}
    probes = {a: {"v_mean": torch.zeros(8)} for a in ARMS}
    probes["address"] = {"query": torch.randn(8, 32), "query_mean": torch.zeros(32)}
    log = Progress(tmp_path)
    root = tmp_path / "96"
    plans = {96: tiny_cases(96)}
    cache = cache_load(model, probes, plans, 96, log)
    data = shard(
        model, heads, bridges, probes, torch.arange(20, 532), plans[96][0], cache, 12.0, root, log
    )
    assert data["passes"] == 421
    assert all(sha(root / k) == v for k, v in data["files"].items())
    assert all(sha(root / "raw" / k) == v for k, v in data["raw"].items())
    shared = read(root / "shared.npz")
    address = read(root / "address.npz")
    scores = read(root / "COMMON.npz")
    result = recount(96, "COMMON", shared, address, scores)
    assert result == data["results"]["COMMON"]
    assert len(result["full"]["small_cap"]["cells"]) == 9
    assert "small_cap" not in data["results"]["GADD"]["full"]
    assert len(result["primary"]) == 6
    key = "sample64-hard-clean"
    rec = split(scores, shared["index"])[key]
    raw = unpack(read(root / "raw" / ("COMMON-" + key + ".npz")))
    for k, v in compact(raw, shared).items():
        np.testing.assert_array_equal(rec[k], v)
    scores["index"] = scores["index"][::-1]
    with pytest.raises(ValueError, match="order drift"):
        recount(96, "COMMON", shared, address, scores)
