"""I-034i. Frozen X4-R endpoint, spacing and cross-layout exchanges."""

import json
from copy import deepcopy

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i034e as e
from slrn import i034f as f
from slrn import i034g as g
from slrn import i034h as h
from slrn.frozen_study import check

FORMAL_SEED = 891836
SMOKE_SEED = 891826
H_SHA = "1ae1ac441f141e188eed0d7f2c38b24d9e0846b708de245a4d33ce063ab89708"
PAD = (None, None, "pad")
HOLES = {
    "early": range(2, 8),
    "late": range(14, 20),
    "two": (2, 3, 4, 17, 18, 19),
    "six": (3, 6, 9, 12, 15, 18),
}
PAIRS = (("tail14", "add0"), ("F3gap", "compact"))


def history():
    p = e.ROOT / "docs/results/i034h-2026-12-31/study.json"
    check(fs.sha(p) == H_SHA, "I-034h pin")
    used = h.history()
    fps = set(json.loads(p.read_text())["fingerprints"])
    check(len(fps) == 2014 and not used & fps, "I-034h history")
    return used | fps


def layouts(slots):
    core, fill = slots[:13], slots[13:14]
    check(len(core) == 13 and len(fill) == 1, "input size")
    views = {"add0": core + fill}
    for end in (18, 19, 20):
        views[f"move{end}"] = core + [PAD] * (end - 14) + fill
        for span in (14, 16, 18):
            views[f"L{span}_{end}"] = (
                [PAD] * (end - span) + core[:6] + [PAD] * (span - 14) + core[6:] + fill
            )
    for order, rows in (("first", fill + core), ("last", core + fill)):
        for kind, holes in HOLES.items():
            seq = iter(rows)
            views[f"{order}_{kind}"] = [PAD if j in holes else next(seq) for j in range(1, 21)]
    check(views["move20"] == views["last_late"], "tail alias")
    return views


def panel_for(seed, smoke, used):
    panel, guards, fps = h.panel_for(seed, smoke, used)
    for c in panel["contexts"]:
        v = c["variants"]
        for w, compact in (("W3", "M0"), ("W0", "M7")):
            v["compact_" + w] = v[compact]
            for j in range(e.N_DRAW):
                order = f"common{j}"
                for side, slots in enumerate(v["F3vis_" + w][order]):
                    for key, rows in layouts(slots).items():
                        name = key + "_" + w
                        ref = "front14" if key.startswith("first_") else "add0"
                        check(real(rows) == real(v[ref + "_" + w][order][side]), "changed records")
                        if key == "move20":
                            check(rows == v["tail14_" + w][order][side], "tail drift")
                        v.setdefault(name, {}).setdefault(order, [None, None])[side] = rows
    # Position changes never introduce new visible record sequences.
    guard_fps = {e.pilot.input_fp(ep) for eps in guards.values() for ep in eps}
    check(set(f.panel_fingerprints(panel, used | guard_fps)) | guard_fps == set(fps), "panel drift")
    return panel, fps


def real(rows):
    return [r for r in rows if r[1] is not None]


def contrast(idx, *terms):
    # Keep both sides and all orders of a pair together, including in differences of differences.
    x = sum(weight * np.asarray(row["ok"], float) for weight, row in terms)
    pair = x.mean(1)
    return {
        "gain": float(pair.sum()),
        "per_pair": pair.tolist(),
        "gains": float(np.maximum(x, 0).sum() / e.N_DRAW),
        "losses": float(np.maximum(-x, 0).sum() / e.N_DRAW),
        "ci95": np.quantile(pair[idx].sum(1), [0.025, 0.975]).tolist(),
    }


def differences(rows, idx):
    out = {}

    def add(name, *terms):
        out[name] = contrast(idx, *[(a, rows[b]) for a, b in terms])

    for key in ("move", "L14_", "L16_", "L18_"):
        a, b, c = [key + str(j) for j in (18, 19, 20)]
        add(key + "20-19", (1, c), (-1, b))
        add(key + "19-18", (1, b), (-1, a))
        add(key + "excess", (1, c), (-2, b), (1, a))
    for end in (18, 19, 20):
        for span in (16, 18):
            add(f"span{span}-{span - 2}/{end}", (1, f"L{span}_{end}"), (-1, f"L{span - 2}_{end}"))
    for prefix in ("first_", "last_"):
        a, b = prefix + "early", prefix + "late"
        add(prefix + "early-late", (1, a), (-1, b))
        for kind in ("two", "six"):
            add(prefix + kind + "-single", (1, prefix + kind), (-0.5, a), (-0.5, b))
    return out


def rotate(base):
    def shift(x):
        return x.roll(-2 * e.N_DRAW, 0)

    return {"second": tuple(map(shift, base["second"])), "state": shift(base["state"])}


def exchange(model, recipient, donor, t, idx):
    base, z, rows = recipient
    src, dz, other = donor
    check(list(map(real, rows)) == list(map(real, other)), "misaligned records")
    # Order-preserving layouts allow a gather by visible rank, including interior pads.
    mapped = base["state"].clone()
    for i, (left, right) in enumerate(zip(rows, other, strict=True)):
        dst = [j + 1 for j, r in enumerate(left) if r[1] is not None]
        orig = [j + 1 for j, r in enumerate(right) if r[1] is not None]
        mapped[i, dst] = src["state"][i, orig]

    def answer(d, mode="", state=None):
        return g.answer(model, base, d, mode, state)[0]

    errors = [
        h.agree(z, answer(base, "SR")),
        h.agree(z, answer(base, state=base["state"])),
        h.agree(dz, g.answer(model, src, src)[0]),
    ]
    # All real rows and query transplanted into recipient positions must recover donor.
    full = g.replace_query(mapped, src["state"])
    errors.append(h.agree(dz, answer(src, state=full)))
    cells = {"neither": h.totals(z, t), "records": h.totals(answer(src, state=mapped), t)}
    for prefix, d in (("", src), ("rotated_", rotate(src))):
        for mode in ("S", "R", "SR"):
            cells[prefix + mode] = h.totals(answer(d, mode), t)
    effects = {
        k: contrast(idx, (1, v), (-1, cells["neither"])) for k, v in cells.items() if k != "neither"
    }
    for prefix in ("", "rotated_"):
        effects[prefix + "interaction"] = contrast(
            idx,
            (1, cells[prefix + "SR"]),
            (-1, cells[prefix + "S"]),
            (-1, cells[prefix + "R"]),
            (1, cells["neither"]),
        )
    return {"cells": cells, "effects": effects}, max(errors)


def patch(model, spaced, compact, t, idx):
    forward, a = exchange(model, compact, spaced, t, idx)
    reverse, b = exchange(model, spaced, compact, t, idx)
    x, y = forward["cells"], reverse["cells"]
    measures = {
        "advantage": contrast(idx, (1, y["neither"]), (-1, x["neither"])),
        "gain": forward["effects"]["SR"],
        "loss": contrast(idx, (1, y["neither"]), (-1, y["SR"])),
        "specific_gain": contrast(idx, (1, x["SR"]), (-1, x["rotated_SR"])),
        "specific_loss": contrast(idx, (1, y["rotated_SR"]), (-1, y["SR"])),
    }
    return {"forward": forward, "reverse": reverse, "measures": measures}, max(a, b)


@torch.no_grad()
def evaluate(model, panel, idx):
    t = np.array([c["sides"][0].target for c in panel["contexts"]])
    errors = []
    views = {}
    for w in ("W3", "W0"):
        rows = {}
        saved = {}
        keys = layouts(panel["contexts"][0]["variants"]["F3vis_" + w]["common0"][0])
        for key in [*keys, "compact", "F3gap", "tail14"]:
            raw, slots = h.aligned(panel, key + "_" + w, t)
            check((raw[1].sum(1) == (13 if key in ("compact", "F3gap") else 14)).all(), "count")
            _, base, z, err = h.baseline(model, raw)
            errors.append(err)
            rows[key] = h.totals(z, t)
            if key in ("compact", "F3gap", "tail14", "add0"):
                saved[key] = (base, z, slots)
        check(rows["move20"] == rows["last_late"] == rows["tail14"], "alias drift")
        patches = {}
        for left, right in PAIRS:
            patches[left], err = patch(model, saved[left], saved[right], t, idx)
            errors.append(err)
        views[w] = {"rows": rows, "contrasts": differences(rows, idx), "patches": patches}
    return views, max(errors)


def screen(measures):
    transfer = all(
        m[k]["gain"] >= 4 and m[k]["ci95"][0] > 0
        for m in measures
        for k in ("advantage", "gain", "loss")
    )
    return {
        "transfer": transfer,
        "content_specific": transfer
        and all(m[k]["ci95"][0] > 0 for m in measures for k in ("specific_gain", "specific_loss")),
    }


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = h.load()
    used = history()
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-034i",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    panel, fps = panel_for(r["seed"], smoke, used)
    n = len(panel["contexts"])
    idx = np.random.default_rng([r["seed"], 911]).integers(n, size=(100 if smoke else 2000, n))
    r.update(
        n=n,
        fingerprints=fps,
        cells={},
        checkpoint_sha256={k: v[1] for k, v in models.items()},
        sources={m.__name__: fs.sha(m.__file__) for m in (e, f, g, h, h.i034_history, h.d)},
        variant_exclusions=[v for c in panel["contexts"] for v in c["variant_exclusions"]],
    )
    fs.save(out, r)
    for name, (model, _) in models.items():
        _, audit = evaluate(deepcopy(model).double(), panel, idx)
        cell, err = evaluate(model, panel, idx)
        r["cells"][name] = dict(**cell, double_max_abs=audit, fp32_max_abs=err)
        fs.save(out, r)
    r["offq_minus_base"] = {}
    for sd in h.d.DEV_SEEDS:
        for w in ("W3", "W0"):
            a, b = [r["cells"][f"{sd}-{arm}"][w]["rows"] for arm in ("offq", "base")]
            r["offq_minus_base"][f"{sd}/{w}"] = {k: contrast(idx, (1, a[k]), (-1, b[k])) for k in a}
    r["screen"] = (
        {}
        if smoke
        else {
            left: screen(
                [
                    r["cells"][f"{sd}-offq"]["W3"]["patches"][left]["measures"]
                    for sd in h.d.DEV_SEEDS
                ]
            )
            for left, _ in PAIRS
        }
    )
    r["complete"] = True
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["screen"])
