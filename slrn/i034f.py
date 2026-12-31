"""I-034f. Frozen CPU localization of the X4-R untouched-query failure.

See docs/exp-i034f.md. No optimizer, training intervention or held-out families.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

from slrn import i034e as e
from slrn.i034c_probe import require

PANEL_SEED = 891825
SMOKE_SEED = 891826
SCHEMA = "slrn.i034f.v1"
HEADS = (0, 1, 2, 3)
ALL = (HEADS, HEADS)
VIEWS = {13: ("M0", "M7"), 20: ("F3vis_W3", "F3vis_W0")}
POINTS = ("block1", "attention2", "block2")
UNRESOLVED = "UNRESOLVED"
COPY_MARGIN = 0.15
N_PAIRS = 32


def panel_fingerprints(panel, historical):
    """Keep repeated measures within one group, including reordered copies."""
    seen = set()
    for c in panel["contexts"]:
        current = {
            e.visible_fp(c["sides"][s], slots)
            for variant in c["variants"].values()
            for sides in variant.values()
            for s, slots in enumerate(sides)
        }
        require(not current & historical, "historical panel collision")
        require(not current & seen, "visible input shared across base pairs")
        seen.update(current)
    return sorted(seen)


def batch(panel, variant, common_only=False):
    meta, slots, data = [], [], []
    for i, c in enumerate(panel["contexts"]):
        for order, sides in c["variants"][variant].items():
            if common_only and not order.startswith("common"):
                continue
            for side, records in enumerate(sides):
                meta.append((i, order, side))
                slots.append(records)
                data.append(e.encode_slots(c["sides"][side], records))
    x, m, q = (np.stack(col) for col in zip(*data))
    return (x, m, q), meta, slots


def head_mask(block, heads):
    """MultiheadAttention uses batch-major (example, head) row order."""
    b, length = block.shape
    mask = torch.zeros(b, len(HEADS), length + 1, length + 1, dtype=torch.bool)
    mask[:, list(heads), 0, 1:] = torch.as_tensor(block)[:, None, :]
    return mask.flatten(0, 1)


@torch.no_grad()
def replay(model, inputs, block=None, layers=ALL):
    """Reuse the I-034e replay, intervening only on selected query rows."""
    require(not model.training and len(model.layers) == 2, "expected frozen two-layer model")
    updates, hooks = [], []

    def save_update(module, args, output):
        updates.append(output[0][:, 0].numpy().copy())

    def inject(mask):
        def apply(module, args, kwargs):
            return args, {**kwargs, "attn_mask": mask}

        return apply

    try:
        for i, layer in enumerate(model.layers):
            attn = layer["attn"]
            require(attn.num_heads == len(HEADS), "unexpected head count")
            if block is not None and layers[i]:
                mask = head_mask(block, layers[i])
                hooks.append(attn.register_forward_pre_hook(inject(mask), with_kwargs=True))
            if i == 1 and block is None:
                hooks.append(attn.register_forward_hook(save_update))
        z, att, states = e.replay(model, *inputs, weights=block is None)
    finally:
        for hook in hooks:
            hook.remove()
    require(np.isfinite(z).all(), "nonfinite replay logits")
    if block is not None:
        return {"z": z}
    ref = model(*(torch.as_tensor(a) for a in inputs)).numpy()
    err = float(np.max(np.abs(z - ref)))
    require(err < e.PARITY_TOL, f"unmasked parity {err}")
    for w in att:
        require(np.allclose(w.sum(-1), 1, atol=1e-5, rtol=0), "invalid attention mass")
    values = (states[0], states[0] + updates[0], states[1])
    require(np.isfinite(values).all(), "nonfinite query states")
    return {"z": z, "att": att, "states": values, "parity": err}


def unmasked(model, panel):
    res = {}
    for pair in VIEWS.values():
        for v in pair:
            inputs, meta, slots = batch(panel, v)
            res[v, None] = {
                **replay(model, inputs),
                "meta": meta,
                "roles": [[r for _, _, r in row] for row in slots],
            }
    for w, v in zip(("W3", "W0"), VIEWS[13]):
        inputs, meta, _ = batch(panel, "F3mask_" + w)
        masked = replay(model, inputs)
        ref = res[v, None]
        require(
            meta == ref["meta"] and np.array_equal(masked["z"], ref["z"]), "masked filler parity"
        )
        ref["parity"] = max(ref["parity"], masked["parity"])
    return res


def schedules():
    yield "both", ALL
    for layer in (1, 2):

        def select(heads, layer=layer):
            return (heads, ()) if layer == 1 else ((), heads)

        yield f"L{layer}", select(HEADS)
        for h in HEADS:
            yield f"L{layer}_block{h}", select((h,))
            yield f"L{layer}_keep{h}", select(tuple(j for j in HEADS if j != h))


def masked(model, panel, v, size):
    inputs, meta, slots = batch(panel, v, common_only=True)
    jobs = {
        "words": np.stack([e.option_block("target_query", row) for row in slots]),
        "control": np.stack(
            [
                e.option_block("anchors_query" if size == 13 else "fillers_query", row)
                for row in slots
            ]
        ),
    }
    out = {}
    for kind, block in jobs.items():
        for name, layers in schedules():
            z = replay(model, inputs, block, layers)["z"]
            if name == "both":
                old = e.replay(model, *inputs, block=block, query_only=True)[0]
                require(np.max(np.abs(z - old)) < e.PARITY_TOL, "both-layer parity")
            out[v, f"{kind}_{name}"] = {"z": z, "meta": meta}
    if size == 20:
        fillers = np.stack([e._slot_mask(row, {"filler"}) for row in slots])
        require((fillers.sum(1) == e.N_FILL).all(), "expected seven fillers")
        for name, block in (("fill", fillers), ("joint", fillers | jobs["words"])):
            out[v, name] = {**replay(model, inputs, block), "meta": meta}
    return out


def contrast(ref, var, span):
    require(ref["pairs"] == var["pairs"] and ref["n_draws"] == var["n_draws"], "unmatched")
    a, b = np.asarray(ref["ok"]), np.asarray(var["ok"])
    delta = var["both"] - ref["both"]
    fa, fb = (var[s]["forced"] - ref[s]["forced"] for s in ("A", "B"))
    margin = sum(var[s]["target_margin"] - ref[s]["target_margin"] for s in ("A", "B")) / 2
    return {
        "delta": delta,
        "forced_A": fa,
        "forced_B": fb,
        "margin": margin,
        "rescues": float((b & ~a).mean(1).sum()),
        "harms": float((a & ~b).mean(1).sum()),
        "label": e.classify(delta, fa, fb, margin, span, ref["both"], ref["n_pairs"]),
    }


def interaction(red, variant):
    """Pairwise difference of word-mask gains with and without filler access."""
    base, word, fill, both = (
        np.asarray(red[f"{variant}|{name}"]["both_per_pair"])
        for name in ("None", "words_both", "fill", "joint")
    )
    effect = (both - fill) - (word - base)
    return {"per_pair": effect.tolist(), "delta": float(effect.sum())}


def probe(x, test, targets):
    """Leave one whole pair out. Every pair contributes the same number of rows."""
    n = len(targets)
    require(n >= 2 and x.shape == test.shape and x.shape[0] == n, "probe shapes")
    y = np.eye(8)[targets]
    scores, missing = [], []
    for i in range(n):
        train = np.arange(n) != i
        a = x[train].reshape(-1, x.shape[-1]).astype(np.float64)
        b = np.repeat(y[train], x.shape[1], axis=0)
        mu, scale = a.mean(0), a.std(0).clip(min=1e-6)
        a = (a - mu) / scale
        weights = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (b - b.mean(0)))
        pred = (test[i] - mu) / scale @ weights + b.mean(0)
        require(np.isfinite(pred).all(), "nonfinite probe")
        scores.append(float((pred.argmax(1) == targets[i]).mean()))
        if targets[i] not in targets[train]:
            missing.append(i)
    return {"accuracy": float(np.mean(scores)), "per_pair": scores, "unseen_target_pairs": missing}


def probe_summary(res, size, targets):
    a, b = [res[v, None] for v in VIEWS[size]]
    require(a["meta"] == b["meta"], "unmatched probe inputs")
    idx = [j for j, (_, key, _) in enumerate(a["meta"]) if key.startswith("common")]
    require(
        [a["meta"][j] for j in idx]
        == [
            (i, f"common{k}", side)
            for i in range(len(targets))
            for k in range(e.N_DRAW)
            for side in range(2)
        ],
        "probe pair order",
    )
    out = {}
    for point, x, y in zip(POINTS, a["states"], b["states"], strict=True):
        w3, w0 = (z[idx].reshape(len(targets), 2 * e.N_DRAW, -1) for z in (x, y))
        out[point] = {
            "W0_W0": probe(w0, w0, targets),
            "W3_W3": probe(w3, w3, targets),
            "W0_W3": probe(w0, w3, targets),
        }
    return out


def copy_interval(residuals):
    """Conditional on wrong commits. Repeated orders and sides stay in their pair."""
    n = len(residuals)
    mean = float(np.mean(residuals)) if n else None
    result = {"n": n, "excess": mean, "ci90": None, "label": UNRESOLVED}
    if n < 16:
        return result
    radius = float(student_t.ppf(0.95, n - 1) * np.std(residuals, ddof=1) / np.sqrt(n))
    low, high = mean - radius, mean + radius
    result["ci90"] = [low, high]
    # Round-off at either boundary must never provide positive evidence.
    if low > COPY_MARGIN + 1e-12:
        result["label"] = "ABOVE"
    elif low > -COPY_MARGIN + 1e-12 and high < COPY_MARGIN - 1e-12:
        result["label"] = "EQUIVALENT"
    return result


def endpoints(ep):
    y = {int(v) for _, ops, v in ep.observations if len(ops) == 2} - {ep.target}
    t = {int(v) for v, _ in e.probe._anchors(ep).values()} - {ep.target}
    return {"word": y, "anchor": t, "either": y | t, "overlap": y & t}


def copy_summary(panel, zab):
    rows = []
    for c, prediction in zip(panel["contexts"], zab.argmax(-1), strict=True):
        sides = []
        for ep, p in zip(c["sides"], prediction.T, strict=True):
            wrong = p[(p != 8) & (p != ep.target)]
            sides.append(
                {
                    "wrong": len(wrong),
                    "abstain": int((p == 8).sum()),
                    "correct": int((p == ep.target).sum()),
                    **{
                        name: {
                            "hits": int(np.isin(wrong, list(values)).sum()),
                            "chance": len(values) / 7,
                        }
                        for name, values in endpoints(ep).items()
                    },
                }
            )
        rows.append(sides)
    result = {"pairs": rows}
    for name in ("word", "anchor", "either", "overlap"):
        excess = []
        for sides in rows:
            n = sum(s["wrong"] for s in sides)
            if n:
                excess.append(
                    sum(s[name]["hits"] - s["wrong"] * s[name]["chance"] for s in sides) / n
                )
        result[name] = copy_interval(excess)
    return result


def summary(red, v, span):
    base = red[f"{v}|None"]
    out = {k: base[k] for k in ("both", "both_per_pair", "pair_ids", "n_draws", "A", "B")}
    out["contrasts"] = {}
    for key, row in red.items():
        name, opt = key.split("|")
        if name == v and opt != "None":
            out["contrasts"][opt] = contrast(base, row, span)
    return out


def supported_heads(w3, w0):
    """A positive rescue needs the matched control and rewritten slots to stay quiet."""
    a, b = w3["contrasts"], w0["contrasts"]

    def small(r):
        return r["rescues"] <= 2 and r["harms"] <= 2

    def clean(name):
        return all(
            small(r) for r in (a["control_" + name], b["words_" + name], b["control_" + name])
        )

    def rescues(name):
        r = a["words_" + name]
        return clean(name) and r["label"] == "ASSOCIATED" and r["delta"] >= 8

    if not (
        w0["both"] >= 26
        and w3["both"] <= 24
        and rescues("both")
        and rescues("L2")
        and clean("L1")
        and small(a["words_L1"])
    ):
        return []
    heads = []
    for h in HEADS:
        single, keep = f"L2_block{h}", f"L2_keep{h}"
        if not (clean(single) and clean(keep)):
            return []
        r, k = a["words_" + single], a["words_" + keep]
        loss = a["words_L2"]["delta"] - k["delta"]
        if rescues(single) and loss >= 8:
            heads.append(h)
        elif not (small(r) and abs(loss) <= 2):
            return []
    return heads if 1 <= len(heads) <= 2 else []


def hypothesis(view):
    heads = supported_heads(view["W3"], view["W0"])
    probes = view["B1c"]
    before, after, final = (probes[p] for p in POINTS)
    calibrated = all(p["W0_W0"]["accuracy"] >= 0.75 for p in probes.values())
    drop = (
        before["W3_W3"]["accuracy"] >= 0.75
        and after["W3_W3"]["accuracy"] <= 0.50
        and final["W3_W3"]["accuracy"] <= 0.50
    )
    label = view["B1d"]["either"]["label"]
    choice = UNRESOLVED
    if heads and calibrated and drop:
        if label == "ABOVE":
            choice = "SPARSEMAX"
        elif label == "EQUIVALENT":
            choice = "GATE_65"
    return {
        "heads": heads,
        "calibrated": calibrated,
        "drop": drop,
        "copy": label,
        "hypothesis": choice,
    }


def decide(cells):
    choices = set()
    for seed in e.SEEDS:
        views = cells[f"{seed}/{e.PRIMARY}"]["views"]
        x, y = views["13"]["screen"], views["20"]["screen"]
        if x["heads"] != y["heads"] or abs(views["20"]["B1f"]["W3"]["delta"]) >= 8:
            return UNRESOLVED
        choices.update([x["hypothesis"], y["hypothesis"]])
    return choices.pop() if len(choices) == 1 else UNRESOLVED


def evaluate(model, panel):
    res = unmasked(model, panel)
    attention = e.attention_summary({"res": res})
    for roles in attention.values():
        for layer in roles.values():
            layer["line_total"] = [7 * m for m in layer["line"]]
    result = {"parity_max": max(r["parity"] for r in res.values()), "B1e": attention, "views": {}}
    for size, (a, b) in VIEWS.items():
        jobs = {(v, None): res[v, None] for v in (a, b)}
        for v in (a, b):
            jobs.update(masked(model, panel, v, size))
        red = e.reduce(panel, {"res": jobs})
        w3, w0 = red[f"{a}|None"], red[f"{b}|None"]
        span = sum(w3[s]["target_margin"] - w0[s]["target_margin"] for s in ("A", "B")) / 2
        view = {
            "W3": summary(red, a, span),
            "W0": summary(red, b, span),
            "B1c": probe_summary(res, size, w3["targets"]),
            "B1d": copy_summary(panel, w3["zab"]),
        }
        if size == 20:
            view["B1f"] = {"W3": interaction(red, a), "W0": interaction(red, b)}
        view["screen"] = hypothesis(view)
        result["views"][str(size)] = view
    return result


E_FINGERPRINTS = e.LEDGER / "i034e/fingerprints-891822.json"
E_SHA = "26b5da11aa0907789ea7f3202cb183c384d6f4632130cac1058497f7356a2df3"


def historical_inputs():
    require(e._sha(e.MANIFEST) == e.MANIFEST_SHA, "I-034c manifest mismatch")
    history = e.pinned_fingerprints()
    require(e._sha(E_FINGERPRINTS) == E_SHA, "I-034e digest mismatch")
    obj = json.loads(E_FINGERPRINTS.read_text())
    require(
        obj["seed"] == e.PANEL_SEED
        and obj["source"] == "slrn/i034e.py@e1523c3 build_panel+visible_fp",
        "I-034e provenance mismatch",
    )
    fps = obj["fingerprints"]
    require(
        len(fps) == 864
        and fps == sorted(set(fps))
        and all(len(fp) == 64 and all(c in "0123456789abcdef" for c in fp) for fp in fps),
        "invalid I-034e fingerprints",
    )
    return history.union(fps)


def reserve_output(out, log):
    """Claim the file and durably mark the single exposure before calling the builder."""
    require(log is not None and log.is_file(), "exposure log required")
    with log.open("r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        e._exposure_ok(fh.read(), PANEL_SEED, log)
        out.touch(exist_ok=False)
        fh.seek(0, 2)
        fh.write(
            f"\n- {time.strftime('%Y-%m-%d %H:%M')} {PANEL_SEED} DRAWN once by "
            f"slrn/i034f.py (source sha256 {e._sha(Path(__file__))[:16]}) -> {out}\n"
        )
        fh.flush()
        os.fsync(fh.fileno())


def write_report(out, report):
    """Keep the last completed cell if later evaluation or serialization fails."""
    text = json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, out)


def run(out: Path, *, exposure_log: Path | None = None, smoke=False):
    require(out.parent.is_dir() and not out.exists(), "need fresh output with existing parent")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = e.pinned_paths()
    history = historical_inputs()
    models = {}
    for key in [(sd, st) for sd in e.SEEDS for st in e.STEPS]:
        path, digest = paths[key]
        require(e._sha(path) == digest, "changed checkpoint")
        models[key] = e.load_model(path)
    if smoke:
        seed = SMOKE_SEED
        out.touch(exist_ok=False)
    else:
        seed = PANEL_SEED
        reserve_output(out, exposure_log)
    panel = e.build_panel(seed, smoke=smoke)
    n = len(panel["contexts"])
    report = {
        "schema": SCHEMA,
        "mode": "smoke" if smoke else "formal",
        "seed": seed,
        "init_seed": e.INIT_SEED,
        "primary": e.PRIMARY,
        "n_pairs": n,
        "excluded": panel["excluded"],
        "variant_exclusions": panel["variant_exclusions"],
        "source_sha256": e._sha(Path(__file__)),
        "replay_sha256": e._sha(Path(e.__file__)),
        "manifest_sha256": e.MANIFEST_SHA,
        "i034d_manifest_sha256": e.I034D_MANIFEST_SHA,
        "i034e_fingerprints_sha256": E_SHA,
        "cells": {},
        "hypothesis": UNRESOLVED,
    }
    report["complete"] = False
    write_report(out, report)
    expected = e.pilot.SMOKE_PILOT_PAIR_PER_SLICE if smoke else N_PAIRS
    require(n == expected and not panel["excluded"], "incomplete panel")
    report["fingerprints"] = panel_fingerprints(panel, history)
    report["n_visible_fingerprints"] = len(report["fingerprints"])
    for (sd, st), model in models.items():
        cell = evaluate(model, panel)
        cell["ckpt_sha256"] = paths[sd, st][1]
        report["cells"][f"{sd}/{st}"] = cell
        write_report(out, report)
        print(sd, st, cell["parity_max"], flush=True)
    if not smoke:
        report["hypothesis"] = decide(report["cells"])
    report["complete"] = True
    write_report(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exposure-log", type=Path)
    mode.add_argument("--smoke", action="store_true")
    r = run(**vars(parser.parse_args()))
    print(r["mode"], r["n_pairs"], r["hypothesis"])


if __name__ == "__main__":
    main()
