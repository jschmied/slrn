"""I-034j. One frozen, order-preserving spacing rule on binding and relevant evidence."""

import json
from copy import deepcopy

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i034e as e
from slrn import i034h as h
from slrn import i034i as i
from slrn.frozen_study import check

FORMAL_SEED = 891843
SMOKE_SEED = 891823
I_SHA = "e3fdf70b714bfa98f450404d39002a7b7489d27fc17717dd64863c46ba0885db"
FITS = tuple(f"{s}-{a}" for s in (891815, 891816) for a in ("base", "offq"))
GUARDS = ("d2", "changed")


def history():
    p = e.ROOT / "docs/results/i034i-2026-12-31/study.json"
    check(fs.sha(p) == I_SHA, "I-034i pin")
    r = json.loads(p.read_bytes())
    used = i.history()
    fps = set(r["fingerprints"])
    check(
        r["complete"]
        and r["mode"] == "formal"
        and r["seed"] == i.FORMAL_SEED
        and len(fps) == 2016
        and not used & fps,
        "I-034i history",
    )
    return used | fps


def spaced(inputs):
    """Use only the compact occupancy mask to choose destinations."""
    x, m, q = inputs
    y, mask = np.zeros_like(x), np.zeros_like(m)
    for row, visible in enumerate(m):
        n = int(visible.sum())
        check(1 <= n <= 20 and visible[:n].all(), "need compact rows of at most 20")
        slots = np.rint(np.linspace(0, 19, n)).astype(int)
        y[row, slots] = x[row, :n]
        mask[row, slots] = True
    check(np.array_equal(mask.sum(1), m.sum(1)) and np.array_equal(y[mask], x[m]), "record drift")
    return y, mask, q.copy()


def batches(panel, guards):
    # h.panel_for has certified each visible sequence and checked its history.
    t = np.array([c["sides"][0].target for c in panel["contexts"]])
    result = {}
    for w, key in (("W3", "M0"), ("W0", "M7")):
        raw, _ = h.aligned(panel, key, t)
        ref, _ = h.aligned(panel, "F3gap_" + w, t)
        gap = spaced(raw)
        check(
            (raw[1].sum(1) == 13).all()
            and all(np.array_equal(a, b) for a, b in zip(gap, ref, strict=True)),
            "I-034e gap drift",
        )
        result[w] = (raw, gap, t)
    for name in GUARDS:
        eps = guards[name]
        check(
            all(len(ep.observations) == (14 if name == "d2" else 13) for ep in eps), "guard count"
        )
        x, m, q, targets = e.ec6.encode_episodes(eps)
        raw = (x, m, q)
        gap = spaced(raw)
        check(np.array_equal(q, gap[2]) and (targets < 8).all(), "guard query drift")
        result[name] = (raw, gap, targets)
    return result


def guard_row(z, t):
    y = z.numpy()
    return dict(
        **e.side_stats(y, t),
        exact_rows=(y.argmax(1) == t).tolist(),
        forced_rows=(y[:, :8].argmax(1) == t).tolist(),
    )


def preservation(before, after, moved):
    losses = {}
    for metric in ("exact_rows", "forced_rows"):
        a, b = np.asarray(before[metric], bool), np.asarray(after[metric], bool)
        check(a.shape == b.shape == moved.shape, "guard alignment")
        losses[metric] = np.flatnonzero(a & ~b).tolist()
    # Report zero exact baselines explicitly. A forced success still tests preservation.
    tested = bool(moved.all() and moved.size and (before["exact"] or before["forced"]))
    return {
        "moved": int(moved.sum()),
        "tested": tested,
        "lost": losses,
        "preserved": not any(losses.values()),
    }


@torch.no_grad()
def evaluate(model, data, idx):
    cells = {}
    errors = []
    for name, (raw, gap, t) in data.items():
        scores = {}
        for layout, inputs in (("compact", raw), ("spaced", gap)):
            _, _, z, err = h.baseline(model, inputs)
            errors.append(err)
            scores[layout] = guard_row(z, t) if name in GUARDS else h.totals(z, t)
        a, b = scores["compact"], scores["spaced"]
        if name in GUARDS:
            scores.update(preservation(a, b, (raw[1] != gap[1]).any(1)))
        else:
            scores["contrast"] = i.contrast(idx, (1, b), (-1, a))
        cells[name] = scores
    return cells, max(errors)


def screen(cells):
    check(set(cells) == set(FITS), "need four frozen fits")
    gates = {}
    for name in FITS:
        c = cells[name]
        for guard in GUARDS:
            gates[f"{name}/{guard}"] = c[guard]["tested"] and c[guard]["preserved"]
        if name.endswith("-offq"):
            w = c["W3"]
            gates[f"{name}/W3"] = (
                w["spaced"]["both"] >= 28
                and w["contrast"]["gain"] >= 4
                and w["contrast"]["ci95"][0] > 0
            )
            gates[f"{name}/W0"] = c["W0"]["contrast"]["gain"] >= 0
    return {"gates": gates, "decision": "formatter_only" if all(gates.values()) else "hold"}


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = h.load()
    check(set(models) == set(FITS), "model set")
    used = history()
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-034j",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    try:
        panel, guards, fps = h.panel_for(r["seed"], smoke, used)
        n = len(panel["contexts"])
        idx = np.random.default_rng([r["seed"], 911]).integers(n, size=(100 if smoke else 2000, n))
        r.update(
            n=n,
            fingerprints=fps,
            cells={},
            history_i_sha256=I_SHA,
            checkpoint_sha256={k: v[1] for k, v in models.items()},
            sources={
                m.__name__: fs.sha(m.__file__)
                for m in (i, h, h.g, h.f, e, h.i034_history, h.d, e.ec6, e.pilot, e.probe, e.solver)
            },
            variant_exclusions=panel["variant_exclusions"],
            bootstrap_sha256=fs.digest(idx),
        )
        fs.save(out, r)
        data = batches(panel, guards)
        r["inputs"] = {
            k: {"compact": fs.digest(*a, t), "spaced": fs.digest(*b, t)}
            for k, (a, b, t) in data.items()
        }
        for name, (model, _) in models.items():
            _, audit = evaluate(deepcopy(model).double(), data, idx)
            cell, err = evaluate(model, data, idx)
            r["cells"][name] = dict(**cell, double_max_abs=audit, fp32_max_abs=err)
            fs.save(out, r)
        r["screen"] = {} if smoke else screen(r["cells"])
        r["complete"] = True
        fs.save(out, r)
        return r
    except Exception as exc:
        r.update(complete=False, abort=repr(exc))
        fs.save(out, r)
        raise


if __name__ == "__main__":
    print(run(**fs.args())["screen"])
