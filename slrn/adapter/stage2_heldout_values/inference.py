"""Flattened bulk independent writer, zero-extra-forward STOCK projection and L scoring."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..s1_model import blocks, gather, norm, padded, tap
from ..stage2.bridge import read
from ..stage2_h2.bridge import norm as row_norm
from ..stage2_independent_writer.inference import isolated_layout, write_alone
from ..stage2_single_fact.inference import bits, store
from ..stage2_value_position.inference import prefix_hash
from ..stage2_writer_position import inference as wp


@dataclass
class TrainBatch:
    path_l: object
    selected: torch.Tensor
    target: torch.Tensor
    common_open: torch.Tensor  # (16, 8, 128) float32 gathered from BF16 bank
    common_closed: torch.Tensor
    stock_open_raw: torch.Tensor  # (16, 16, 128) float32 raw bank before centering
    stock_closed_raw: torch.Tensor
    gold_open: torch.Tensor  # (16, 8) int64
    gold_closed: torch.Tensor


@torch.no_grad()
def encode_layer14_values(model, meta):
    """One flattened short pass over 16*16=256 independent records; zero extra passes."""
    base = model.model
    device = model.device
    rows = [seq for x in meta for seq in x["independent"]]
    require(len(rows) == len(meta) * 16, "independent record count")
    ids = padded(rows, device)
    pos = torch.arange(ids.size(1), device=device)[None].expand(len(rows), -1)
    ends = torch.tensor([len(seq) - 2 for seq in rows], device=device)
    h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), pos, suffix=False)
    return norm(model)(gather(h, ends)).reshape(len(meta), 16, -1)


@torch.no_grad()
def project_common(x, head, v_mean):
    return (head.value(x.float()) - v_mean).bfloat16().contiguous()


@torch.no_grad()
def project_stock_raw(model, x, dim):
    v_proj = model.model.layers[tap(model)].self_attn.v_proj
    weight = v_proj.weight[:dim].float()
    bias = None if v_proj.bias is None else v_proj.bias[:dim].float()
    return F.linear(x.float(), weight, bias)


@torch.no_grad()
def lookup(model, address, group):
    n = len(group)
    keys = isolated(model, address, [x.writer for x in group], 16).bfloat16().contiguous()
    paths, query, ids, pos, ends = wp.questions(model, address, group)
    dots = query @ keys.float().mT
    selected = dots.argmax(2)
    ties = (dots == dots.max(2, keepdim=True).values).sum(2) > 1
    target = torch.tensor([x.case.history.queries for x in group], device=model.device)
    return {
        "keys": keys,
        "path_l": paths["L"],
        "query": query,
        "dots": dots,
        "selected": selected,
        "ties": ties,
        "target": target,
        "n": n,
    }


@torch.no_grad()
def cache_train_batch(model, head, probes, group_open, group_closed, meta_open, meta_closed):
    dim = head.value.out_features
    v_mean = probes["COMMON"]["v_mean"]
    addr = lookup(model, probes["address"], group_open)
    x_open = encode_layer14_values(model, meta_open)
    c_open = project_common(x_open, head, v_mean)
    s_open_raw = project_stock_raw(model, x_open, dim)
    del x_open

    x_closed = encode_layer14_values(model, meta_closed)
    c_closed = project_common(x_closed, head, v_mean)
    s_closed_raw = project_stock_raw(model, x_closed, dim)
    del x_closed

    sel = addr["selected"]
    sig_open = kv("hard", sel, c_open.float())
    sig_closed = kv("hard", sel, c_closed.float())
    gold_open = torch.tensor([m["gold"] for m in meta_open], device=model.device)
    gold_closed = torch.tensor([m["gold"] for m in meta_closed], device=model.device)
    stats = {
        "hits": int((sel == addr["target"]).sum().item()),
        "total": int(sel.numel()),
        "ties": int(addr["ties"].sum().item()),
    }
    return (
        TrainBatch(
            path_l=addr["path_l"],
            selected=sel,
            target=addr["target"],
            common_open=sig_open,
            common_closed=sig_closed,
            stock_open_raw=s_open_raw,
            stock_closed_raw=s_closed_raw,
            gold_open=gold_open,
            gold_closed=gold_closed,
        ),
        stats,
    )


@torch.no_grad()
def center_stock_train(batches):
    """Compute strictly split-local FP64 means and return centered BF16-decoded signals."""
    open_raw = torch.cat([b.stock_open_raw for b in batches], dim=0)
    closed_raw = torch.cat([b.stock_closed_raw for b in batches], dim=0)
    mean_open = open_raw.double().mean((0, 1)).float()
    mean_closed = closed_raw.double().mean((0, 1)).float()
    sigs_open, sigs_closed = [], []
    for b in batches:
        bank_o = (b.stock_open_raw - mean_open).bfloat16().contiguous()
        bank_c = (b.stock_closed_raw - mean_closed).bfloat16().contiguous()
        sigs_open.append(kv("hard", b.selected, bank_o.float()))
        sigs_closed.append(kv("hard", b.selected, bank_c.float()))
    return mean_open, mean_closed, sigs_open, sigs_closed


@torch.no_grad()
def check_bulk_parity(model, head, v_mean, meta, bank_bulk):
    """Verify flattened bulk pass matches legacy write_alone on batch 0."""
    legacy_meta = [{**x, "long": x["short"]} for x in meta]
    layout = isolated_layout(legacy_meta, model.device)
    bank_legacy = write_alone(model, head, v_mean, *layout)
    bitwise = bool(torch.equal(bank_bulk, bank_legacy))
    a, b = bank_bulk.double(), bank_legacy.double()
    rel_l2 = float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max().item())
    return {"bitwise": bitwise, "max_rel_l2": rel_l2, "rows": int(bank_bulk.shape[0] * 16)}


@torch.no_grad()
def check_zero_bypass(model, path_l, bridges, sample_signal):
    zero = torch.zeros_like(sample_signal)
    # Reference bypass: run blocks[L:] + final norm + lm_head directly on clean path_l.hidden.
    base = model.model
    h = blocks(base, base.layers[len(base.layers) - 2 :], path_l.hidden, path_l.positions)
    ref = model.lm_head(base.norm(gather(h, path_l.ends))).float()
    results = {}
    for name, bridge in bridges.items():
        got, _ = read(model, path_l, "L", bridge, zero)
        results[name] = bool(torch.equal(got, ref))
    return results


@torch.no_grad()
def evaluate_dev_batch(model, head, probes, bridges, mean_stock_open, mean_stock_closed, group, meta, check_parity=False):
    dim = head.value.out_features
    v_mean = probes["COMMON"]["v_mean"]
    addr = lookup(model, probes["address"], group)
    x = encode_layer14_values(model, meta)
    c_bank = project_common(x, head, v_mean)
    s_raw = project_stock_raw(model, x, dim)
    del x

    parity = check_bulk_parity(model, head, v_mean, meta, c_bank) if check_parity else None

    s_bank_open = (s_raw - mean_stock_open).bfloat16().contiguous()
    s_bank_closed = (s_raw - mean_stock_closed).bfloat16().contiguous()

    sel = addr["selected"]
    banks = {
        "COMMON-OPEN": c_bank,
        "COMMON-CLOSED": c_bank,
        "STOCK-OPEN": s_bank_open,
        "STOCK-CLOSED": s_bank_closed,
    }
    gold = torch.tensor([m["gold"] for m in meta], device=model.device)
    path_l = addr["path_l"]
    clean_norm = row_norm(gather(path_l.hidden, path_l.ends))
    before_hash = prefix_hash(path_l)

    out = {
        "index": np.asarray([m["index"] for m in meta], dtype=np.int32),
        "target": store(addr["target"]),
        "selected": store(sel),
        "ties": store(addr["ties"]),
        "y": store(gold),
        "unseen": np.asarray([m["unseen"] for m in meta], dtype=bool),
        "keys": bits(addr["keys"]),
        "common_bank": bits(c_bank),
    }

    for arm, bridge in bridges.items():
        bank = banks[arm]
        for mode, b_src in (("clean", bank), ("shuffled", bank.roll(1, 1))):
            sig = kv("hard", sel, b_src.float())
            logits, _ = read(model, path_l, "L", bridge, sig)
            require(torch.isfinite(logits).all(), f"nonfinite dev logits {arm}/{mode}")
            top = logits.argmax(1).reshape(len(meta), 8)
            ce = F.cross_entropy(logits, gold.flatten(), reduction="none").reshape(len(meta), 8)
            out[f"{arm}/{mode}/top"] = store(top)
            out[f"{arm}/{mode}/ce"] = store(ce)
            if mode == "clean":
                changed = bridge(path_l.hidden, None, (sig, path_l.ends))
                delta = gather(changed, path_l.ends).float() - gather(path_l.hidden, path_l.ends).float()
                rel = (delta.norm(dim=-1) / clean_norm).reshape(len(meta), 8)
                out[f"{arm}/clean/relative"] = store(rel)

    require(np.array_equal(before_hash, prefix_hash(path_l)), "dev prefix mutated")
    bypass = (
        check_zero_bypass(model, path_l, bridges, kv("hard", sel, c_bank.float()))
        if check_parity
        else None
    )
    return out, parity, bypass
