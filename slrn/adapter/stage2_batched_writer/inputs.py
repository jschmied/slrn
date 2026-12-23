"""Reconstruct complete writer input streams without handing targets to the writer."""

import json
from dataclasses import dataclass

import numpy as np

from ..bench import QUESTION, Renderer, require
from ..stable_address.inputs import WriteInput
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_independent_writer.inputs import extract
from ..stage2_joint_readout.protocol import PARENT as RF
from ..stage2_joint_readout.protocol import admit_parents
from ..stage2_readout_fit.inputs import short_only
from ..stage2_writer_moments.protocol import INDEPENDENT as IW
from .writer import Layout, Record

BASE = "3055376aecb3c230e461912a06de0f022caaede1"
PLAN = "d9465057c3b47e00eb1bf2b57af585273a4bece2c2eed3c76f4389ae07b5417e"
PANELS = ("iw1", "rf1_train", "rf1_dev")


@dataclass(frozen=True)
class Batch:
    groups: list
    width: int
    archive: dict


def admit(args):
    # The rf1 chain admits iw1 through the writer-moments receipt.
    plan, *_ = admit_parents(args)
    panels = {}
    pins = {}
    for name, d, pin in (("iw1", args.independent_writer, IW), ("rf1", args.readout_fit, RF)):
        p = json.loads((d / "plan.json").read_text())
        m = json.loads((d / "manifest.json").read_text())
        require(
            sha(d / "report.json") == pin
            and digest(m) == p["data_sha256"]
            and all(
                plan[k] == p[k]
                for k in (
                    "model_sha256",
                    "common_sha256",
                    "probes_sha256",
                    "libraries",
                    "device",
                    "cuda",
                )
            ),
            "input drift",
        )
        pins[name] = {"report": pin, "manifest": p["data_sha256"], "plan": sha(d / "plan.json")}
        for section in ["items"] if name == "iw1" else ["train", "dev"]:
            panel = name if name == "iw1" else name + "_" + section
            require(len(m[section]) == 256, "panel size")
            panels[panel] = (d, "writer" if name == "iw1" else section, m[section], m["values"])
    require(tuple(panels) == PANELS, "panel order")
    return plan, panels, pins


def layout(tok):
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    return Layout(
        renderer.encode(renderer.header),
        renderer.encode(QUESTION + renderer.tail),
        period,
        tuple(renderer.values),
    )


def reconstruct(x, layout):
    iw = "16" in x
    view = x["16"] if iw else x
    meta = x if iw else short_only(x)
    start = view["start"]
    require(
        x["header"] == len(layout.header)
        and start == len(x["short"]) + 512
        and len(x["independent"]) == len(x["stem_lengths"]) == 16,
        "record shape",
    )
    records = []
    for i, seq in enumerate(x["independent"]):
        r = Record(tuple(seq[x["header"] : -2]), seq[-2])
        require(
            layout.value(r) == tuple(seq) == extract(meta, i, x["stem_lengths"][i])
            and r.value in layout.labels,
            "record drift",
        )
        records.append(r)
    keys = tuple(map(layout.key, records))
    require(
        digest(repr(WriteInput(start, keys))) == view["writer"]
        if iw
        else keys == tuple(map(tuple, x["writer"])),
        "stem drift",
    )
    require(
        [list(keys[j]) for j in view["target"]] == x["suffixes"]
        and [records[j].value for j in view["target"]] == x["gold"],
        "query binding",
    )
    return records, start


def read_batch(panel, j, layout):
    d, prefix, rows, labels = panel
    require(tuple(labels) == layout.labels and 0 <= j < 16, "vocabulary or batch drift")
    meta = rows[16 * j : 16 * (j + 1)]
    groups = [reconstruct(x, layout) for x in meta]
    width = max(len(x["long" if prefix == "writer" else "short"]) for x in meta)
    with np.load(d / f"{prefix}-{j}.npz", allow_pickle=False) as data:
        a = {
            k: data[k]
            for k in (
                "keys",
                "query",
                "target",
                "selected",
                "dots",
                "I/signal",
                "I/bank",
                "I/ids",
                "I/slots",
                "I/positions",
                "index",
                "y",
                "question/ids",
                "question/positions",
                "end",
            )
        }
    require(
        a["query"].dtype == np.float32
        and a["query"].shape == (16, 8, 128)
        and np.isfinite(a["query"]).all()
        and a["I/ids"].shape == (16, 16, width)
        and np.array_equal(a["I/positions"], np.tile(np.arange(width), (16, 1))),
        "archive layout",
    )
    qw = a["question/ids"].shape[-1]
    for b, x in enumerate(meta):
        require(
            a["index"][b] == x["index"]
            and np.array_equal(a["target"][b], x.get("16", x)["target"])
            and np.array_equal(a["y"][b], x["gold"]),
            "archive identity",
        )
        for i, s in enumerate(x["independent"]):
            require(
                np.array_equal(a["I/ids"][b, i], s + [0] * (width - len(s)))
                and a["I/slots"][b, i] == len(s) - 2,
                "archive row",
            )
        for i, s in enumerate(x["suffixes"]):
            require(
                np.array_equal(a["question/ids"][b, i], s + [0] * (qw - len(s)))
                and a["end"][b, i] == len(s) - 1
                and np.array_equal(a["question/positions"][b, i], groups[b][1] + np.arange(qw)),
                "archive question",
            )
    return Batch(groups, width, a)
