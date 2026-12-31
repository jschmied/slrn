"""I-034h. Frozen I-034d size, placement, access and query-path contrasts."""

import json
from copy import deepcopy

import numpy as np
import torch
from torch.nn.functional import pad

from slrn import frozen_study as fs
from slrn import i034_history
from slrn import i034d as d
from slrn import i034e as e
from slrn import i034f as f
from slrn import i034g as g
from slrn.frozen_study import check

FORMAL_SEED = 891833
SMOKE_SEED = 891826
G_REPORT = e.ROOT / "docs/results/i034g-2026-12-31/study.json"
G_SHA = "e788891abb176600af9005cc4393f68b2005e0cc5ae1e2002db7a48644678acb"
VIEWS = {13: ("M0", "M7"), 14: ("add0_W3", "add0_W0"), 20: f.VIEWS[20]}


def load():
    manifest = e.ROOT / "docs/results/i034d-2026-12-31/manifest.json"
    check(fs.sha(manifest) == e.I034D_MANIFEST_SHA, "I-034d manifest")
    pins = json.loads(manifest.read_text())
    models = {}
    for sd in d.DEV_SEEDS:
        for arm in d.ARMS:
            key = f"{sd}-{arm}"
            name = key + "/100000.pt"
            path = e.I034D_RUN / name
            check(fs.sha(path) == pins[name], "checkpoint drift")
            models[key] = (e.load_model(path), pins[name])
    return models


def history():
    used = f.historical_inputs()
    for path, sha in ((g.HISTORY, g.HISTORY_SHA), (G_REPORT, G_SHA)):
        check(fs.sha(path) == sha, "history pin")
        r = json.loads(path.read_text())
        fingerprints = set(r["fingerprints"])
        check(
            r["complete"]
            and r["mode"] == "formal"
            and len(fingerprints) == 864
            and not fingerprints & used,
            "history drift",
        )
        used.update(fingerprints)
    return used


def panel_for(seed, smoke, used):
    singles, pairs = e.pilot.build_pilot_check_suite(seed, smoke=smoke)
    contexts = []
    changed = []
    for i, pair in enumerate(pairs[e.BINDING]):
        c = e.build_contexts(pair, i, seed)
        contexts.append(c)
        changed.extend(ep for side in (pair.side_a, pair.side_b) for ep in side[:2])
        variants = c["variants"]
        for w in ("W3", "W0"):
            for order, sides in variants["F3vis_" + w].items():
                if not order.startswith("common"):
                    continue
                for j, slots in enumerate(sides):
                    core, fill = slots[:13], slots[13:]
                    extra = {f"add{k}": core + [v] for k, v in enumerate(fill)}
                    extra.update(
                        front14=fill[:1] + core,
                        tail14=core + [(None, None, "pad")] * 6 + fill[:1],
                        front20=fill + core,
                        reverse20=core + fill[::-1],
                    )
                    for name, rows in extra.items():
                        if order == "common0" and name.startswith("add"):
                            e.certify(c["sides"][j], [r for _, r, _ in rows])
                        variants.setdefault(name + "_" + w, {}).setdefault(order, [None, None])[
                            j
                        ] = rows
    check(len(contexts) == (4 if smoke else 32), "pair count")
    panel = {"contexts": contexts}
    i034_history.exclude_optional_history(panel, used)
    fps = f.panel_fingerprints(panel, used)
    seen = set(fps)
    guards = {"d2": singles["d2_hop1"], "changed": changed}
    for eps in guards.values():
        check(len(eps) == (16 if smoke else 128), "guard count")
        for ep in eps:
            e.certify(ep, ep.observations)
            fp = e.pilot.input_fp(ep)
            check(fp not in used and fp not in seen, "guard collision")
            seen.add(fp)
    d.ec6_diag._assert_train_family_only(
        [ep for c in contexts for ep in c["sides"]] + changed + guards["d2"]
    )
    return panel, guards, sorted(seen)


def masked(model, base, keys, layers, relay=""):
    h = base["h"]
    for i, layer in enumerate(model.layers):
        mask = g.blocking(keys, ~base["pad"], layers[i], relay if i == 0 else "")
        heads, _, _ = g.read(g.qkv(layer, h), base["pad"], mask)
        h = g.finish(layer, h + g.project(layer, heads))
    z = model.head(model.out_ln(h[:, 0]))
    check(torch.isfinite(z).all(), "mask logits")
    return z


def agree(a, b):
    if a.dtype == torch.float64:
        return g.parity(a, b)
    check(
        torch.isfinite(a).all()
        and torch.isfinite(b).all()
        and all(torch.equal(a[:, :n].argmax(1), b[:, :n].argmax(1)) for n in (8, 9)),
        "decision drift",
    )
    return float((a - b).abs().max())


def baseline(model, inputs):
    if model.pos_emb.dtype == torch.float64:
        inputs = tuple(x.astype(float) if x.dtype.kind == "f" else x for x in inputs)
    base = g.first(model, inputs)
    z = g.answer(model, base, base)[0]
    native = model(*map(torch.as_tensor, inputs))
    replay = torch.from_numpy(e.replay(model, *inputs, weights=True)[0])
    err = max(agree(z, native), agree(z, replay), agree(native, replay))
    return inputs, base, z, err


def access(model, inputs, base, keys):
    for name, layers in f.schedules():
        z = masked(model, base, keys, layers)
        if name == "both":
            ref = e.replay(model, *inputs, block=keys[:, 1:].numpy(), query_only=True)[0]
            agree(z, torch.from_numpy(ref))
        yield name, z
    for relay in ("incoming", "outgoing"):
        for direct in (False, True):
            yield (
                relay + ("_direct" if direct else ""),
                masked(model, base, keys, (f.HEADS if direct else (), ()), relay),
            )


def relevant(model, eps):
    slots = [
        [
            ((x, ops), (x, ops, y), "word" if len(ops) > 1 else "single")
            for x, ops, y in ep.observations
        ]
        for ep in eps
    ]
    inputs = tuple(
        np.stack(v)
        for v in zip(
            *(e.encode_slots(ep, row) for ep, row in zip(eps, slots, strict=True)), strict=True
        )
    )
    inputs, base, z, err = baseline(model, inputs)
    keys = pad(torch.from_numpy(np.stack([e._slot_mask(row, {"word"}) for row in slots])), (1, 0))
    check((keys.sum(1) > 0).all(), "no relevant words")
    t = np.asarray([ep.target for ep in eps])

    def score(y):
        return {
            **e.side_stats(y.numpy(), t),
            "exact_rows": (y.argmax(1).numpy() == t).tolist(),
            "forced_rows": (y[:, :8].argmax(1).numpy() == t).tolist(),
        }

    result = {"native": score(z)}
    for name, y in access(model, inputs, base, keys):
        row = score(y)
        row["preserved"] = all(
            not (np.asarray(result["native"][k]) & ~np.asarray(row[k])).any()
            for k in ("exact_rows", "forced_rows")
        )
        result[name] = row
    return result, err


def totals(z, t):
    ok = z.argmax(1).view(len(t), e.N_DRAW, 2).numpy() == t[:, None, None]
    return {
        "ok": ok.all(-1).tolist(),
        "both": float(ok.all(-1).mean(1).sum()),
        "sides": [e.side_stats(z.numpy()[s::2], np.repeat(t, e.N_DRAW)) for s in (0, 1)],
    }


def delta(a, b, idx):
    x = (np.asarray(a["ok"], float) - np.asarray(b["ok"], float)).mean(1)
    return {
        "gain": float(x.sum()),
        "per_pair": x.tolist(),
        "ci95": np.quantile(x[idx].sum(1), [0.025, 0.975]).tolist(),
    }


def aligned(panel, name, t):
    inputs, meta, slots = f.batch(panel, name, True)
    check(
        meta
        == [(i, f"common{j}", s) for i in range(len(t)) for j in range(e.N_DRAW) for s in (0, 1)],
        "order mismatch",
    )
    return inputs, slots


def primary(model, panel, size, t, idx):
    saved = []
    errors = []
    for name in VIEWS[size]:
        raw, slots = aligned(panel, name, t)
        if size == 13:
            other, _ = aligned(panel, "F3mask_" + ("W3" if name == "M0" else "W0"), t)
            check(all(np.array_equal(a, b) for a, b in zip(raw, other, strict=True)), "padding")
        check((raw[1].sum(1) == size).all(), "count")
        inputs, base, z, err = baseline(model, raw)
        errors.append(err)
        saved.append((inputs, base, z, slots))
    left, right = saved
    check(
        [[r[0] for r in row] for row in left[-1]] == [[r[0] for r in row] for row in right[-1]],
        "key alignment",
    )
    g.parity(left[1]["h"][:, 0], right[1]["h"][:, 0])
    dirs = {}
    for side, (inputs, base, z, slots) in enumerate(saved):
        donor = saved[1 - side][1]
        roles = g.role_masks(slots, 20 if size == 20 else 13)
        view = g.direction(model, base, donor, roles, t, 1 if not side else -1, idx)
        if model.pos_emb.dtype == torch.float32:
            view["readings"] = g.readings(base, donor, t, view)
        view["access"] = {}
        ref = totals(z, t)
        for label, keys in zip(("slot", "control"), roles[1:], strict=True):
            for name, y in access(model, inputs, base, keys):
                row = totals(y, t)
                row["vs_native"] = delta(row, ref, idx)
                view["access"][label + "_" + name] = row
                if name in ("L1", "incoming", "outgoing", "incoming_direct", "outgoing_direct"):
                    direct = view["cells"][label + "_" + ("all" if name == "L1" else name)]
                    check(row["ok"] == direct["ok"], "direct mask drift")
        if size > 13:
            fill = pad(
                torch.from_numpy(np.stack([e._slot_mask(row, {"filler"}) for row in slots])), (1, 0)
            )
            check((fill.sum(1) == size - 13).all(), "filler mask")
            for label, keys in (("fill", fill), ("joint", fill | roles[1])):
                y = masked(model, base, keys, f.ALL)
                agree(
                    y,
                    torch.from_numpy(
                        e.replay(model, *inputs, block=keys[:, 1:].numpy(), query_only=True)[0]
                    ),
                )
                view["access"][label] = totals(y, t)
            acc = view["access"]
            x = np.asarray(acc["joint"]["ok"], float) - np.asarray(acc["fill"]["ok"], float)
            view["interaction"] = delta(
                {"ok": x},
                {"ok": np.asarray(acc["slot_both"]["ok"], float) - np.asarray(ref["ok"], float)},
                idx,
            )
        dirs[("W3", "W0")[side]] = view
    return dirs, max(errors)


@torch.no_grad()
def evaluate(model, panel, guards, idx):
    t = np.asarray([c["sides"][0].target for c in panel["contexts"]])
    rows = {}
    paths = {}
    errors = []
    for size, names in VIEWS.items():
        paths[str(size)], err = primary(model, panel, size, t, idx)
        errors.append(err)
        for name, w in zip(names, ("W3", "W0"), strict=True):
            rows[name] = paths[str(size)][w]["cells"]["base"]
    contrasts = {}
    for j, w in enumerate(("W3", "W0")):
        a, b, c = [names[j] for names in VIEWS.values()]
        for key in [
            *(f"add{k}" for k in range(1, 7)),
            "front14",
            "tail14",
            "front20",
            "reverse20",
            "F3gap",
            "F4first",
            "F4last",
        ]:
            name = key + "_" + w
            raw, _ = aligned(panel, name, t)
            _, _, z, err = baseline(model, raw)
            errors.append(err)
            rows[name] = totals(z, t)
            ref = c if key in ("front20", "reverse20") else a if key.startswith("F") else b
            contrasts[name + "-" + ref] = delta(rows[name], rows[ref], idx)
        for x, y in ((b, a), (c, b), (c, a)):
            contrasts[x + "-" + y] = delta(rows[x], rows[y], idx)
    for size, (a, b) in VIEWS.items():
        contrasts[f"W0-W3/{size}"] = delta(rows[b], rows[a], idx)
    guard = {}
    for name, eps in guards.items():
        guard[name], err = relevant(model, eps)
        errors.append(err)
    return {
        "paths": paths,
        "views": rows,
        "contrasts": contrasts,
        "relevant": guard,
        "max_abs": max(errors),
    }


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = load()
    used = history()
    report = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-034h",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    panel, guards, fp = panel_for(report["seed"], smoke, used)
    n = len(panel["contexts"])
    idx = np.random.default_rng([report["seed"], 910]).integers(n, size=(100 if smoke else 2000, n))
    report.update(
        fingerprints=fp,
        n=n,
        variant_exclusions=[v for c in panel["contexts"] for v in c["variant_exclusions"]],
        sources={m.__name__: fs.sha(m.__file__) for m in (d, e, f, g, i034_history)},
        checkpoint_sha256={k: v[1] for k, v in models.items()},
        cells={},
        hypothesis="DESCRIPTIVE",
    )
    fs.save(out, report)
    for name, (model, _) in models.items():
        audit = evaluate(deepcopy(model).double(), panel, guards, idx)
        cell = evaluate(model, panel, guards, idx)
        cell["double_max_abs"] = audit["max_abs"]
        report["cells"][name] = cell
        fs.save(out, report)
    report["offq_minus_base"] = {}
    for seed in d.DEV_SEEDS:
        a, b = [report["cells"][f"{seed}-{arm}"]["views"] for arm in ("offq", "base")]
        report["offq_minus_base"][str(seed)] = {k: delta(a[k], b[k], idx) for k in a}
    report["preservation"] = {
        key: all(
            row[key]["preserved"]
            for cell in report["cells"].values()
            for row in cell["relevant"].values()
        )
        for key in next(iter(report["cells"].values()))["relevant"]["d2"]
        if key != "native"
    }
    report["complete"] = True
    fs.save(out, report)
    return report


if __name__ == "__main__":
    print(run(**fs.args())["hypothesis"])
