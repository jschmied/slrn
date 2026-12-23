"""Synchronized, paired writes. Only tokenized inputs enter the timed paths."""

from statistics import median
from time import monotonic

import torch

from ..bench import require
from ..stable_address.inputs import WriteInput, encode
from ..stage2_independent_writer.inference import isolated_layout, write_alone
from ..stage2_single_fact.inference import fence, store


class Timer:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        if self.cuda:
            self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def __enter__(self):
        fence(self.device)
        self.start = monotonic()
        if self.cuda:
            self.begin.record()

    def __exit__(self, *_):
        if self.cuda:
            self.end.record()
        fence(self.device)
        self.wall_s = monotonic() - self.start

    def result(self):
        return {
            "wall_s": self.wall_s,
            "cuda_s": self.begin.elapsed_time(self.end) / 1000 if self.cuda else None,
        }


def measured(w, run, expected):
    shapes = []

    def capture(module, args):
        shapes.append(list(args[0].shape))

    handle = w.model.model.embed_tokens.register_forward_pre_hook(capture)
    device = w.device
    full = Timer(device)
    try:
        if full.cuda:
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        with full:
            result = run()
    finally:
        handle.remove()
    require(shapes == expected, "forward count or input width drift")
    stats = {"full": full.result(), "calls": shapes}
    if full.cuda:
        peak = torch.cuda.max_memory_allocated(device)
        stats.update(
            allocated=peak, reserved=torch.cuda.max_memory_reserved(device), incremental=peak - base
        )
    return result, stats


def sizes(w, groups, width=None):
    records = [r for rows, _ in groups for r in rows]
    ns = [len(w.layout.key(r)) for r in records]
    vs = [len(w.layout.value(r)) for r in records]
    n = len(records)
    kw = max(ns)
    vw = width or max(vs)
    calls = [[n, kw]] + ([[len(groups), vw]] * 16 if width else [[n, vw]])
    return calls, {
        "entries": n,
        "key_tokens": sum(ns),
        "value_tokens": sum(vs),
        "key_padding": n * kw - sum(ns),
        "value_padding": n * vw - sum(vs),
        "payload_bytes": n * w.width * 4,
        "bank_starts": len(groups),
    }


def reference_keys(w, groups):
    writers = [
        WriteInput(start, tuple(w.layout.key(r) for r in records)) for records, start in groups
    ]
    return encode(w.model, w.address, writers).bfloat16().contiguous().flatten(0, 1)


def reference_layout(w, groups, width):
    meta = [
        {"long": range(width), "independent": [w.layout.value(r) for r in records]}
        for records, _ in groups
    ]
    return isolated_layout(meta, w.device)


def bulk(w, batch, reference):
    groups = batch.groups
    w.validate(groups)
    calls, stats = sizes(w, groups, batch.width if reference else None)
    key = Timer(w.device)
    value = Timer(w.device)

    def run():
        with key:
            keys = reference_keys(w, groups) if reference else w._keys(groups)
        layout = None
        with value:
            if reference:
                layout = reference_layout(w, groups, batch.width)
                values = write_alone(w.model, w.head, w.mean, *layout).flatten(0, 1)
            else:
                values = w._values(groups)
        return w.pack(groups, keys, values), layout

    (banks, layout), times = measured(w, run, calls)
    for bank in banks:
        w.check_bank(bank)
    if reference:
        for name, tensor in zip(("I/ids", "I/positions", "I/slots"), layout, strict=True):
            require((store(tensor) == batch.archive[name]).all(), "live padded reference drift")
    return banks, {**stats, **times, "key": key.result(), "value": value.result()}


def latency(w, batch, bank):
    records, start = batch.groups[0]
    change = w.layout.changed(records[8])
    copy = bank.copy()
    rows = {}
    outputs = {}
    for name, group, fn in (
        ("bank", records, lambda: w.write_many(records, start)),
        ("write", [records[8]], lambda: w.write(records[8], start)),
        ("replace", [change], lambda: w.replace(copy, 8, change)),
    ):
        calls, counts = sizes(w, [(group, start)])
        outputs[name], times = measured(w, fn, calls)
        rows[name] = {**counts, **times}
    return outputs, rows


@torch.no_grad()
def pair(w, batch, j):
    order = ["reference", "candidate"]
    if j % 2:
        order.reverse()
    banks = {}
    stats = {}
    for name in order:
        banks[name], stats[name] = bulk(w, batch, name == "reference")
    outputs, times = latency(w, batch, banks["candidate"][0])
    return banks, outputs, {"order": order, **stats, **times}


def costs(records):
    def describe(name, phase):
        rows = [r[name] for r in records]
        n = sum(x["entries"] for x in rows)
        seconds = sum(x[phase]["wall_s"] for x in rows)
        rates = [x[phase]["wall_s"] * 1e6 / x["entries"] for x in rows]
        return {
            "entries": n,
            "seconds": seconds,
            "us_per_record": 1e6 * seconds / n,
            "records_per_s": n / seconds,
            "median_us": median(rates),
            "min_us": min(rates),
            "max_us": max(rates),
        }

    result = {}
    for phase in ("key", "value", "full"):
        a, b = (describe(name, phase) for name in ("reference", "candidate"))
        result[phase] = {
            "reference": a,
            "candidate": b,
            "ratio": a["seconds"] / b["seconds"],
            "reduced": b["seconds"] < a["seconds"],
        }
    result["latency"] = {name: describe(name, "full") for name in ("bank", "write", "replace")}
    return result
