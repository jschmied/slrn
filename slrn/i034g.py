"""I-034g paired query path interventions. See docs/exp-i034g.md."""

import json
from copy import deepcopy
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from slrn import frozen_study as fs
from slrn import i034e as e
from slrn import i034f as f
from slrn.frozen_study import check

FORMAL_SEED = 891827
SMOKE_SEED = 891826
HISTORY = e.ROOT / "docs/results/i034f-2026-12-31/study.json"
HISTORY_SHA = "e9ba3c8ac7458616368f7e6505e42d450bad89877dc2537d2623c6c94aaae132"
FACTORS = ["".join(c) for n in range(4) for c in combinations("SVR", n)]
UNRESOLVED = "UNRESOLVED"


def parity(x, y):
    err = float((x - y).abs().max())
    check(err < 1e-6, f"parity failed {err}")
    return err


def logits(x, y, t):
    if x.dtype == torch.float64:
        return parity(x, y)
    check(
        x.shape == y.shape
        and x.dtype == y.dtype == torch.float32
        and torch.isfinite(x).all()
        and torch.isfinite(y).all(),
        "invalid logits",
    )
    for n in (8, 9):
        check(torch.equal(x[:, :n].argmax(1), y[:, :n].argmax(1)), f"{n}-class decisions")

    def both(z):
        return e.both_correct(z.numpy().reshape(len(t), e.N_DRAW, 2, 9), t)

    check(np.array_equal(both(x), both(y)), "paired decisions")
    return float((x - y).abs().max())


def qkv(layer, x):
    att = layer["attn"]
    b, n, d = x.shape
    return (
        F.linear(layer["ln1"](x), att.in_proj_weight, att.in_proj_bias)
        .view(b, n, 3, 4, d // 4)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
        .unbind()
    )


def read(parts, pad, mask=None):
    q, k, v = parts
    scores = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
    blocked = pad[:, None, None, :]
    if mask is not None:
        blocked = blocked | mask
    weights = scores.masked_fill(blocked, -torch.inf).softmax(-1)
    check(float((weights.sum(-1) - 1).abs().max()) < 1e-5, "row mass")
    check(not weights.masked_select(blocked).any(), "blocked mass")
    return weights @ v, weights, scores


def project(layer, heads):
    return layer["attn"].out_proj(heads.transpose(1, 2).flatten(2))


def finish(layer, x):
    return x + layer["ffn"](layer["ln2"](x))


def replace_query(x, y):
    return torch.cat([y[:, :1], x[:, 1:]], 1)


def first(model, inputs):
    x, m, q = map(torch.as_tensor, inputs)
    pad = F.pad(~m, (1, 0), value=False)
    h = torch.cat([model.q_proj(q)[:, None], model.obs_proj(x)], 1) + model.pos_emb
    layer = model.layers[0]
    parts = qkv(layer, h)
    heads, _, scores = read(parts, pad)
    update = project(layer, heads)
    state = finish(layer, h + update)
    return {
        "pad": pad,
        "h": h,
        "heads": heads,
        "update": update,
        "state": state,
        "parts": parts,
        "scores": scores[:, :, 0],
        "second": qkv(model.layers[1], state),
    }


def answer(model, base, donor, switch="", state=None):
    layer = model.layers[1]
    if state is None:
        state = base["state"]
        q, k, v = base["second"]
        dq, dk, dv = donor["second"]
        if "S" in switch or "Q" in switch:
            q = dq
        if "S" in switch or "K" in switch:
            k = torch.cat([dk[:, :, :1], k[:, :, 1:]], 2)
        if "V" in switch:
            v = torch.cat([dv[:, :, :1], v[:, :, 1:]], 2)
        if "R" in switch:
            state = replace_query(state, donor["state"])
    else:
        q, k, v = qkv(layer, state)
    heads, w, _ = read((q, k, v), base["pad"])
    h = finish(layer, state + project(layer, heads))
    z = model.head(model.out_ln(h[:, 0]))
    check(torch.isfinite(z).all(), "nonfinite logits")
    return z, w[:, :, 0]


def role_masks(slots, size):
    def mask(kind):
        return F.pad(
            torch.as_tensor(np.stack([e.option_block(kind + "_query", s) for s in slots])), (1, 0)
        )

    line = F.pad(torch.as_tensor(np.stack([e._slot_mask(s, {"line"}) for s in slots])), (1, 0))
    check((line.sum(1) == 7).all(), "line size")
    return line, mask("target"), mask("anchors" if size == 13 else "fillers")


def blocking(keys, valid, heads, relay=""):
    b, n = keys.shape
    mask = torch.zeros(b, 4, n, n, dtype=torch.bool)
    mask[:, list(heads), 0, :] = keys[:, None, :]
    rows = valid.clone()
    rows[:, 0] = False
    if relay == "incoming":
        edges = keys[:, :, None] & rows[:, None, :] & ~torch.eye(n, dtype=torch.bool)
        mask |= edges[:, None]
    elif relay == "outgoing":
        mask |= ((rows & ~keys)[:, :, None] & keys[:, None, :])[:, None]
    return mask


def ranking(scores, line, word, pad):
    # Per-row max and min line logits distinguish any line win from all seven.
    def top(m):
        return scores.masked_fill(~m[:, None, :], -torch.inf).amax(-1)

    t = top(word)
    low = scores.masked_fill(~line[:, None, :], torch.inf).amin(-1)

    def rate(x):
        return x.double().mean(0).tolist()

    return {
        "self_rank": rate(1 + ((scores > scores[:, :, :1]) & ~pad[:, None, :]).sum(-1)),
        "best_line_beats_word": rate(top(line) > t),
        "all_lines_beat_word": rate(low > t),
        "self_beats_word": rate(scores[:, :, 0] > t),
        "line_slot_win_fraction": rate(((scores > t[:, :, None]) & line[:, None, :]).sum(-1) / 7),
        "best_word_rank": rate(1 + ((scores > t[:, :, None]) & ~pad[:, None, :]).sum(-1)),
    }


def measure(z, w, line, t):
    n = len(t)
    pred = z.argmax(-1).view(n, e.N_DRAW, 2)
    ok = (pred == torch.as_tensor(t)[:, None, None]).all(-1).numpy()
    sides = []
    for i in range(2):
        s = e.side_stats(z.numpy()[i::2], np.repeat(t, e.N_DRAW))
        sides.append(
            {k: s[k] / e.N_DRAW for k in ("forced", "wrong_commit", "abstain")}
            | {"margin": s["target_margin"]}
        )
    weights = w.double()
    mass = (weights * line[:, None, :]).sum(-1)
    record = weights[:, :, 1:].sum(-1)
    cond = (mass / record).mean(0).tolist() if (record > 0).all() else None
    return {
        "both": float(ok.mean(1).sum()),
        "ok": ok.tolist(),
        "sides": sides,
        "line": mass.mean(0).tolist(),
        "conditional": cond,
        "self": weights[:, :, 0].mean(0).tolist(),
        "weights": weights.mean(0).tolist(),
    }


def effect(ref, row, sign, idx):
    a, b = np.asarray(ref["ok"]), np.asarray(row["ok"])
    diff = sign * (b.astype(float) - a).mean(1)
    row.update(
        gain=float(diff.sum()),
        rescues=float((b & ~a).mean(1).sum()),
        harms=float((a & ~b).mean(1).sum()),
        ci95=np.quantile(diff[idx].sum(1), [0.025, 0.975]).tolist(),
        forced_delta=[
            sign * (y["forced"] - x["forced"])
            for x, y in zip(ref["sides"], row["sides"], strict=True)
        ],
    )


def direction(model, base, donor, roles, t, sign, idx):
    line, words, control = roles
    data = {}
    layer = model.layers[0]
    ref, w0 = answer(model, base, base)
    logits(ref, answer(model, base, base, "SVR")[0], t)

    def add(name, state):
        z, w = answer(model, base, donor, state=state)
        data[name] = measure(z, w, line, t)
        return z

    for key in FACTORS + ["Q", "K"]:
        z, w = answer(model, base, donor, key)
        if key in ("V", "R", "VR"):
            parity(w, w0)
        data[key or "base"] = measure(z, w, line, t)
    state = replace_query(base["state"], donor["state"])
    swapped = finish(layer, base["h"] + replace_query(base["update"], donor["update"]))
    parity(state, swapped)
    whole = add("state", state)
    logits(whole, add("update", swapped), t)
    logits(whole, answer(model, base, donor, "SVR")[0], t)
    records = replace_query(donor["state"], base["state"])
    add("records", records)
    logits(add("full", replace_query(records, donor["state"])), answer(model, donor, donor)[0], t)
    for h in [(i,) for i in f.HEADS] + [(2, 3), f.HEADS]:
        hs = base["heads"].clone()
        hs[:, list(h), 0] = donor["heads"][:, list(h), 0]
        z = add("head" + "".join(map(str, h)), finish(layer, base["h"] + project(layer, hs)))
        if h == f.HEADS:
            logits(z, whole, t)
    for name, target in (("slot", words), ("control", control)):
        jobs = {"all": (f.HEADS, "")}
        for h in f.HEADS:
            jobs[f"block{h}"] = ((h,), "")
            jobs[f"keep{h}"] = (tuple(i for i in f.HEADS if i != h), "")
        for r in ("incoming", "outgoing"):
            jobs[r] = ((), r)
            jobs[r + "_direct"] = (f.HEADS, r)
        for label, (heads, relay) in jobs.items():
            mask = blocking(target, ~base["pad"], heads, relay)
            hs, _, _ = read(base["parts"], base["pad"], mask)
            state = finish(layer, base["h"] + project(layer, hs))
            if not heads:
                parity(state[:, 0], base["state"][:, 0])
            add(name + "_" + label, state)
    for row in data.values():
        effect(data["base"], row, sign, idx)

    def gain(key):
        return data[key or "base"]["gain"]

    marginal = {
        key: {
            bg or "base": gain("".join(c for c in "SVR" if c in bg + key)) - gain(bg)
            for bg in FACTORS
            if key not in bg
        }
        for key in "SVR"
    }
    return {
        "cells": data,
        "marginal": marginal,
        "SR_interaction": gain("SR") - gain("S") - gain("R"),
        "head23_interaction": gain("head23") - gain("head2") - gain("head3"),
        "ranking": ranking(base["scores"], line, words, base["pad"]),
    }


def screen(view, other, sd):
    c = view["cells"]
    baseline = c["base"]

    def gain(k):
        return c[k]["gain"]

    def quiet(k):
        return max(c[k]["rescues"], c[k]["harms"]) <= 2

    if gain("SVR") < 8 or min(c["SVR"]["forced_delta"]) <= 0:
        return UNRESOLVED
    if any(not quiet(k) for k in c if k.startswith("control_")):
        return UNRESOLVED
    for r in ("slot_incoming", "slot_outgoing"):
        if abs(gain(r)) >= 8 or abs(gain(r + "_direct") - gain(r) - gain("slot_all")) >= 8:
            return UNRESOLVED
    h = 1 if sd == 891691 else 2
    if gain(f"head{h}") < 8:
        return UNRESOLVED
    for key, others in (("R", ("S", "V", "SV")), ("S", ("R", "V", "VR"))):
        values = view["marginal"][key].values()
        if gain(key) < 8 or abs(gain(key) - gain("SVR")) > 2 or not all(map(quiet, others)):
            continue
        if min(values) <= 0 or max(values) - min(values) >= 8:
            continue
        if key == "R":
            return "RESIDUAL"
        if any(x["conditional"] is None for x in (baseline, other, c["S"])):
            continue

        def movement(metric, row):
            return float(np.mean(row[metric]) - np.mean(baseline[metric]))

        sep = movement("line", other)
        if (
            abs(sep) >= 0.1
            and np.sign(sep) * movement("line", c["S"]) >= 0.05
            and (movement("conditional", other) * movement("conditional", c["S"]) > 0)
        ):
            return "SELECTION"
    return UNRESOLVED


def classify(dirs, sd):
    a, b = dirs["W3"]["cells"], dirs["W0"]["cells"]
    h = 1 if sd == 891691 else 2
    if (
        b["base"]["both"] < 26
        or a["base"]["both"] > 24
        or b["base"]["both"] - a["base"]["both"] < 8
        or a[f"slot_block{h}"]["gain"] < 8
        or a["slot_all"]["gain"] - a[f"slot_keep{h}"]["gain"] < 8
    ):
        return UNRESOLVED
    if any(max(v["rescues"], v["harms"]) > 2 for k, v in b.items() if k.startswith("slot_")):
        return UNRESOLVED
    results = [
        screen(dirs[w], dirs[o]["cells"]["base"], sd) for w, o in (("W3", "W0"), ("W0", "W3"))
    ]
    return results[0] if results[0] == results[1] else UNRESOLVED


@torch.no_grad()
def evaluate(model, panel, sd, size, idx):
    audit = _evaluate(deepcopy(model).double(), panel, sd, size, idx)
    result = _evaluate(model, panel, sd, size, idx)
    result["fp32_max_abs"] = result["parity_max"]
    result["parity_max"] = audit["parity_max"]
    return result


def readings(base, donor, t, view):
    """Descriptive only. A whole-query patch necessarily copies the donor row."""

    def rows(state):
        return state[:, 0].numpy().reshape(len(t), 2 * e.N_DRAW, -1)

    original = rows(base["state"])
    source = rows(donor["state"])
    patched = rows(replace_query(base["state"], donor["state"]))
    cells = view["cells"]

    def gains(*names):
        return {k: cells[k]["gain"] for k in names}

    def interaction(group):
        return sum(
            (-1) ** (len(group) - len(k)) * cells[k or "base"]["gain"]
            for k in FACTORS
            if set(k) <= set(group)
        )

    return {
        "first_read_selection": gains(
            "slot_all", "control_all", "head0", "head1", "head2", "head3", "head23"
        ),
        "encoded_content": gains("V", "R", "VR", "state", "records"),
        "distinction_probe": {
            "recipient_on_recipient": f.probe(original, original, t),
            "recipient_on_patch": f.probe(original, patched, t),
            "donor_on_patch": f.probe(source, patched, t),
            "patch_on_patch": f.probe(patched, patched, t),
        },
        "second_read_interference": {
            "gain": gains("S", "Q", "K", "SV", "SR", "SVR"),
            "mass": {
                k: {m: cells[k][m] for m in ("line", "conditional", "self")}
                for k in ("base", "S", "Q", "K")
            },
        },
        "interactions": {k: interaction(k) for k in ("SV", "SR", "VR", "SVR")},
    }


def _evaluate(model, panel, sd, size, idx):
    t = np.array([c["sides"][0].target for c in panel["contexts"]])
    saved = []
    errors = []
    for v in f.VIEWS[size]:
        inputs, meta, slots = f.batch(panel, v, True)
        if model.pos_emb.dtype == torch.float64:
            inputs = tuple(a.astype(float) if a.dtype.kind == "f" else a for a in inputs)
        base = first(model, inputs)
        z = answer(model, base, base)[0]
        native = model(*map(torch.as_tensor, inputs))
        replay = torch.from_numpy(e.replay(model, *inputs, weights=True)[0])
        errors.extend([logits(z, native, t), logits(z, replay, t), logits(replay, native, t)])
        if size == 13:
            padded, keys, _ = f.batch(panel, "F3mask_" + ("W3" if v == "M0" else "W0"), True)
            check(
                keys == meta and all(np.array_equal(a, b) for a, b in zip(inputs, padded)),
                "masked-filler inputs",
            )
        saved.append((base, meta, slots))
    (a, ma, sa), (b, mb, sb) = saved
    check(
        ma
        == mb
        == [(i, f"common{j}", s) for i in range(len(t)) for j in range(e.N_DRAW) for s in (0, 1)],
        "order mismatch",
    )
    check(
        [[r[0] for r in row] for row in sa] == [[r[0] for r in row] for row in sb], "slot alignment"
    )
    parity(a["h"][:, 0], b["h"][:, 0])
    dirs = {
        "W3": direction(model, a, b, role_masks(sa, size), t, 1, idx),
        "W0": direction(model, b, a, role_masks(sb, size), t, -1, idx),
    }
    if model.pos_emb.dtype == torch.float32:
        for key, base, donor in (("W3", a, b), ("W0", b, a)):
            dirs[key]["readings"] = readings(base, donor, t, dirs[key])
    return {
        "parity_max": max(errors),
        "directions": dirs,
        "screen": classify(dirs, sd),
        "rank_ok": dirs["W3"]["ranking"]["all_lines_beat_word"][1 if sd == 891691 else 2] >= 0.75,
    }


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = e.pinned_paths()
    models = {s: e.load_model(paths[s, e.PRIMARY][0]) for s in e.SEEDS}
    check(fs.sha(HISTORY) == HISTORY_SHA, "I-034f hash")
    old = json.loads(HISTORY.read_text())
    check(
        old["complete"] and old["mode"] == "formal" and len(set(old["fingerprints"])) == 864,
        "I-034f history",
    )
    history = f.historical_inputs().union(old["fingerprints"])
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-034g",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    panel = e.build_panel(r["seed"], smoke=smoke)
    n = len(panel["contexts"])
    r.update(
        n=n,
        excluded=panel["excluded"],
        variant_exclusions=panel["variant_exclusions"],
        cells={},
        history_sha256=HISTORY_SHA,
        checkpoint_sha256={str(s): paths[s, e.PRIMARY][1] for s in e.SEEDS},
        hypothesis=UNRESOLVED,
    )
    fs.save(out, r)
    check(n == (4 if smoke else 32) and not panel["excluded"], "incomplete panel")
    r["fingerprints"] = f.panel_fingerprints(panel, history)
    idx = np.random.default_rng([r["seed"], 910]).integers(n, size=(100 if smoke else 2000, n))
    for sd, model in models.items():
        for size in f.VIEWS:
            r["cells"][f"{sd}/{size}"] = evaluate(model, panel, sd, size, idx)
            fs.save(out, r)
    labels = {v["screen"] for v in r["cells"].values()}
    if not smoke and len(labels) == 1:
        r["hypothesis"] = labels.pop()
    r["sparsemax_precondition"] = r["hypothesis"] == "SELECTION" and all(
        c["rank_ok"] for c in r["cells"].values()
    )
    r["complete"] = True
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["hypothesis"])
