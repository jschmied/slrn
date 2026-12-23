"""Cache one actual retrieval and reuse it across the crossed readouts."""

from dataclasses import dataclass

import numpy as np
import torch

from ..bench import require
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..s1_model import gather
from ..stage2.bridge import read
from ..stage2_independent_writer.inference import write_alone
from ..stage2_intermediate.trace import relative
from ..stage2_single_fact.inference import bits, rewrite, store
from ..stage2_trace.capture import project
from ..stage2_value_position.inference import digest_arrays, prefix_hash
from ..stage2_writer_moments.inference import SITES, encode_context
from ..stage2_writer_position.inference import questions
from .audit import shift
from .inputs import short_only

CELLS = tuple(f"{fit}/{v}" for fit in "FAI" for v in "AIM")


@dataclass
class Batch:
    paths: dict
    signals: dict
    gold: torch.Tensor


@torch.no_grad()
def cache(model, head, probes, group, values, meta, stats=None):
    n = len(group)
    keys = isolated(model, probes["address"], [x.writer for x in group], 16).bfloat16().contiguous()
    paths, query, ids, pos, ends = questions(model, probes["address"], group)
    dots = query @ keys.float().mT
    chosen = dots.argmax(2)
    gold = values[torch.tensor([x.case.row.targets for x in group], device=model.device)]
    row = {
        "index": np.array([x.case.index for x in group]),
        "y": store(gold),
        "target": np.array([x.case.history.queries for x in group]),
        "keys": bits(keys),
        "query": store(query),
        "dots": store(dots),
        "selected": store(chosen),
        "question/ids": store(ids).reshape(n, 8, -1),
        "question/positions": store(pos).reshape(n, 8, -1),
        "end": store(ends).reshape(n, 8),
    }
    for site, q in paths.items():
        row[site + "/clean"] = prefix_hash(q)
    signals = {}
    layout = [short_only(x) for x in meta]
    for v in "AI" if stats is None else "AIM":
        if v == "M":
            bank = shift(row["I/bank"], stats).to(model.device)
        else:
            bank = encode_context(model, head, probes["COMMON"]["v_mean"], layout, v, row)
        require(
            bank.shape == keys.shape == (n, 16, head.value.out_features)
            and all(
                t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.untyped_storage().nbytes() == t.nbytes
                for t in (bank, keys)
            ),
            "bank layout",
        )
        signals[v] = kv("hard", chosen, bank.float())
        row[v + "/bank"] = bits(bank)
        row[v + "/signal"] = store(signals[v])
    return Batch(paths, signals, gold), row


@torch.no_grad()
def controls(model, head, probes, batch, row, readers):
    def tensor(k):
        return torch.as_tensor(row[k], device=model.device)

    args = (model, head, probes["COMMON"]["v_mean"])
    a = rewrite(*args, tensor("A/ids"), tensor("A/slots"))
    i = write_alone(*args, tensor("I/ids"), tensor("I/positions"), tensor("I/slots"), reverse=True)
    require(
        np.array_equal(bits(a), row["A/bank"]) and np.array_equal(bits(i), row["I/bank"]),
        "rewrite or reverse drift",
    )
    checks = {v: digest_arrays(row[v + "/bank"]).tobytes().hex() for v in "AI"}
    h = batch.paths["H"]
    bypass = model.lm_head(gather(h.hidden, h.ends)).float()
    require(torch.isfinite(bypass).all(), "nonfinite bypass")
    for name, bridge in readers.items():
        site = SITES[name.split("/")[0]]
        zero, _ = read(model, batch.paths[site], site, bridge, torch.zeros_like(batch.signals["A"]))
        require(torch.equal(zero, bypass), "zero drift")
        checks[name] = digest_arrays(store(zero)).tobytes().hex()
    return checks


@torch.no_grad()
def evaluate(model, batch, readers, values, row):
    gold = batch.gold
    for arm, site in SITES.items():
        q = batch.paths[site]
        for cell in CELLS:
            source, v = cell.split("/")
            signal = batch.signals[v]
            bridge = readers[f"{arm}/{source}"]
            key = f"{arm}/{cell}/"
            row[key + "prefix"] = prefix_hash(q)
            row[key + "input"] = digest_arrays(store(signal))
            row[key + "weight"] = digest_arrays(store(bridge.weight))
            logits, _ = read(model, q, site, bridge, signal)
            row[key + "logits"] = digest_arrays(store(logits))
            fields = project(logits, gold.flatten(), values)
            top = logits.amax(1)
            fields["ties"] = (logits == top[:, None]).sum(1)
            fields["top_logit"] = top
            other, idx = logits.scatter(1, gold.reshape(-1, 1), -torch.inf).max(1)
            fields["other"] = other
            fields["other_id"] = idx
            fields["margin"] = fields["gold"] - other
            changed = bridge(q.hidden, None, (signal, q.ends))
            fields["relative"] = relative(gather(changed, q.ends), gather(q.hidden, q.ends))
            for k, t in fields.items():
                row[key + k] = store(t.reshape_as(gold))
    for site, q in batch.paths.items():
        require(np.array_equal(prefix_hash(q), row[site + "/clean"]), "mutated prefix")
