"""One untimed bulk, bank and singleton comparison, with the original SDPA widths."""

from contextlib import ExitStack

import numpy as np
import torch

from ..bench import require
from ..s1_model import tap
from ..stage2_batched_writer.audit import describe, errors
from ..stage2_single_fact.audit import decode
from ..stage2_single_fact.inference import bits, store
from .tiles import accounting

SIZES = {"bulk": 256, "bank": 16, "write": 1}
WIDTHS = {"bulk": [25, 37], "bank": [24, 36], "write": [24, 36]}
FIELDS = ("q", "k", "v", "attention_in", "attention", "output")
STREAMS = ("key", "value")
PAIRS = (("bulk", "write"), ("bulk", "bank"), ("bank", "write"))


def groups_for(batch, arm):
    records, start = batch.groups[0]
    return {"bulk": batch.groups, "bank": batch.groups[:1], "write": [([records[8]], start)]}[arm]


def expected_ids(groups, layout, stream):
    fn = getattr(layout, stream)
    rows = [fn(r) for records, _ in groups for r in records]
    width = max(map(len, rows))
    return np.array([r + (0,) * (width - len(r)) for r in rows], dtype=np.int64)


@torch.no_grad()
def capture(w, batch, arm, data):
    model = w.encoder.model
    records, start = batch.groups[0]
    row = 0 if arm == "write" else 8
    calls = []

    def inputs(_, args, output):
        stream = w.ledger.stream
        calls.append(stream)
        data[stream + "/ids"] = store(args[0])

    with ExitStack() as stack:

        def hook(module, fn):
            stack.callback(module.register_forward_hook(fn).remove)

        def checkpoint(module, i, stage):
            def grab(_, args, y):
                stream = w.ledger.stream
                end = 24 if stream == "key" else 35
                prefix = f"{stream}/L{i}/"
                if stage == "attention":
                    data[prefix + "attention_in"] = bits(args[0][row, :end])
                data[prefix + stage] = bits(y[row, :end])

            hook(module, grab)

        hook(model.model.embed_tokens, inputs)
        for i, layer in enumerate(model.model.layers[: tap(model)]):
            for branch in "qkv":
                checkpoint(getattr(layer.self_attn, branch + "_proj"), i, branch)
            checkpoint(layer.self_attn.o_proj, i, "attention")
            checkpoint(layer, i, "output")
        if arm == "bulk":
            banks = w.write_batch(batch.groups)
        elif arm == "bank":
            banks = [w.write_many(records, start)]
        else:
            k, v = w.write(records[8], start)
            data["key"], data["value"] = bits(k[None]), bits(v[None])
        if arm != "write":
            for bank in banks:
                w.check_bank(bank)
            data["key"] = bits(torch.cat([b.keys for b in banks]))
            data["value"] = bits(torch.cat([b.values for b in banks]))
    require(calls == list(STREAMS), "screen forward order")


def compare_prefix(a, b, stream, layers):
    layer_rows = []
    for i in range(layers):
        counts = {}
        for field in FIELDS:
            name = f"{stream}/L{i}/{field}"
            x, y = a[name], b[name]
            require(
                x.shape == y.shape and x.ndim == 2 and len(x) == (24 if stream == "key" else 35),
                "consumed prefix length",
            )
            decode(x)
            decode(y)
            counts[field] = [int(np.count_nonzero(x != y)), int(np.count_nonzero(x[-1] != y[-1]))]
        layer_rows.append(counts)
    result = {"columns": ["prefix_unequal", "gathered_unequal"], "layers": layer_rows}
    for j, key in enumerate(("prefix", "gathered")):
        result[key + "_first_attention_input_change"] = next(
            (i for i, c in enumerate(layer_rows) if c["attention_in"][j]), None
        )
        result[key + "_first_boundary"] = next(
            ([i, f] for i, c in enumerate(layer_rows) for f in FIELDS if c[f][j]), None
        )
    return result


def evaluate(data, logs, batch, layout, layers):
    widths = {}
    numeric = {}
    diagnostics = {}
    consistency = {}
    workload = {}
    for arm, n in SIZES.items():
        d = data[arm]
        groups = groups_for(batch, arm)
        calls = {}
        widths[arm] = []
        for s, ref in (("key", "keys"), ("value", "I/bank")):
            ids = d[s + "/ids"]
            require(
                np.array_equal(ids, expected_ids(groups, layout, s)) and len(ids) == n,
                "screen input drift",
            )
            widths[arm].append(ids.shape[1])
            calls[s] = [ids.shape]
            rows = batch.archive[ref].reshape(256, -1)
            target = rows[8:9] if arm == "write" else rows[:n]
            numeric[arm + "/" + s] = describe(errors(target, d[s]))
        workload[arm] = accounting(logs[arm], layers, calls)
    require(widths == WIDTHS, "screen width drift")
    for left, right in PAIRS:
        name = left + "_vs_" + right
        diagnostics[name] = {"equal_widths": widths[left] == widths[right]}
        for s in STREAMS:
            diagnostics[name][s] = compare_prefix(data[left], data[right], s, layers)
            x = data[left][s]
            y = data[right][s]
            x = x[8:9] if right == "write" else x[:16]
            bad = np.flatnonzero((x != y).any(-1)).tolist()
            consistency[name + "/" + s] = {"rows": len(y), "failed": bad}
    passed = not any(v["failed"] for v in consistency.values()) and not any(
        v["failures"] for v in numeric.values()
    )
    return {
        "passed": passed,
        "numerical_ok": not any(v["failures"] for v in numeric.values()),
        "exact_ok": not any(v["failed"] for v in consistency.values()),
        "widths": widths,
        "width_order": list(STREAMS),
        "attention": diagnostics,
        "bits": consistency,
        "numerical": numeric,
        "workload": workload,
        "start": batch.groups[0][1],
        "slot": 8,
    }


def validate_case(batch, layout):
    records, start = batch.groups[0]
    require(
        start == 773
        and batch.archive["index"][0] == 1
        and len(layout.key(records[8])) == 24
        and len(layout.value(records[8])) == 36,
        "fixed case drift",
    )
