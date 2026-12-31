"""I-034e: frozen paired sensitivity study of the X4-R distractor failure (docs/exp-i034e.md).

CPU only, no training. Loads the I-034c 891691/891692 transformer-inducer snapshots pinned to the
published manifest, builds paired variants of fresh binding contexts (panel 891822, drawn once under
the exposure-ledger lock), scores them through a replay forward that must match the model to 1e-6,
and reports the registered contrasts per seed. Attention and state similarity are descriptive.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slrn import ec6
from slrn import ec6_solver as solver
from slrn import ec6_x4r as pilot
from slrn import i034c
from slrn import i034c_probe as probe
from slrn.i034c_probe import BINDING, require

PANEL_SEED = 891822
SMOKE_SEED = 891823
INIT_SEED = 891823  # build-time init only; overwritten by the strict load
SEEDS = (891691, 891692)
STEPS = (1, 4000, 12000, 20000, 28000, 40000, 50000, 60000, 70000, 80000, 90000, 100000)
PRIMARY = 100000
ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path.home() / "notes/ledger/slrn"
RUN = LEDGER / "i034c/run-b42daab"
MANIFEST = ROOT / "docs/results/i034c-2026-12-31/manifest.json"
MANIFEST_SHA = "fceeb8261c03e1f33b33fbb9e85adce65fa6e4e6162fcca0803387f959b244d2"
I034D_RUN = LEDGER / "i034d/run-dc841e2"
I034D_MANIFEST_SHA = "b9b1b821d5da97ae3082fa04737c322eff6d52fa273ee73d7347252838632257"
N_DRAW = 4
N_FILL = 7
GAP_SLOTS = tuple(int(round(x)) for x in np.linspace(0, 19, 13))  # 13 visible over 20 slots
PARITY_TOL = 1e-6
SCHEMA = "slrn.i034e.v1"
ROLES = ("line", "anchor", "word", "rewritten", "other", "filler", "pad")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- inputs

def pinned_paths() -> dict[tuple[int, int], tuple[Path, str]]:
    if _sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("I-034c manifest hash mismatch")
    man = json.loads(MANIFEST.read_text())
    out = {}
    for sd in SEEDS:
        for st in STEPS:
            name = f"A-{sd}-11/{st}.pt"
            p = RUN / name
            if _sha(p) != man[name]:
                raise ValueError(f"{name}: checkpoint hash mismatch")
            out[sd, st] = (p, man[name])
    return out


def load_model(path: Path) -> torch.nn.Module:
    model = i034c.create_model(INIT_SEED, "11", "cpu")
    ref = model.state_dict()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict) or set(sd) != set(ref):
        raise ValueError(f"{path}: state_dict keys mismatch")
    for k, r in ref.items():
        t = sd[k]
        if (not torch.is_tensor(t) or t.layout != torch.strided or tuple(t.shape) != tuple(r.shape)
                or t.dtype != r.dtype or not bool(torch.isfinite(t).all())):
            raise ValueError(f"{path}: tensor {k} invalid")
    model.load_state_dict(sd, strict=True)
    return model.eval()


def pinned_fingerprints() -> set[str]:
    """I-034c pools/check/pilot and I-034d panel (incl. offq singles), pools and historical."""
    c_fp, d_fp, d_man = RUN / "fingerprints.json", I034D_RUN / "fingerprints.json", \
        I034D_RUN / "manifest.json"
    if _sha(c_fp) != json.loads(MANIFEST.read_text())["fingerprints.json"]:
        raise ValueError("I-034c fingerprints hash mismatch")
    if _sha(d_man) != I034D_MANIFEST_SHA or _sha(d_fp) != json.loads(d_man.read_text())[
            "fingerprints.json"]:
        raise ValueError("I-034d fingerprints hash mismatch")
    out: set[str] = set()
    for p in (c_fp, d_fp):
        for v in json.loads(p.read_text()).values():
            out.update(v)
    return out


# ---------------------------------------------------------------- contexts

def roles_of(ep) -> dict[tuple, str]:
    """Role per original key: line (direct on q_op), anchor, word, other direct."""
    repl = probe._anchors(ep)
    anchors = {(x, (a,)) for (x, (a, _)) in repl}
    out = {}
    for x, ops, _ in ep.observations:
        k = (x, ops)
        if len(ops) == 2:
            out[k] = "word"
        elif ops[0] == ep.q_op:
            out[k] = "line"
        elif k in anchors:
            out[k] = "anchor"
        else:
            out[k] = "other"
    return out


def certify(ep, obs) -> None:
    """Visible records valid, no disclosure, consistent with the table, query forced at target."""
    require(len(obs) <= ec6.M_MAX, "more than M_MAX records")
    keys = [(x, o) for x, o, _ in obs]
    require(len(set(keys)) == len(keys), "duplicate key")
    require(all((x, o) != (ep.q_s, (ep.q_op,)) for x, o in keys), "query disclosed")
    require(solver.satisfies_all_observations(ep.base_table, obs), "table violated")
    cert = solver.solve_query(list(obs), ep.q_s, ep.q_op)
    solver.verify_certificate(list(obs), ep.q_s, ep.q_op, cert)
    require(cert.label == "forced" and cert.value == ep.target, "query not forced at target")


def side_records(ep, mask: int) -> list[tuple[tuple, tuple, str]]:
    """(original key, record, role) in original order; mask bits rewrite words (key order)."""
    repl = probe._anchors(ep)
    wkeys = list(repl)
    role = roles_of(ep)
    out = []
    for x, ops, y in ep.observations:
        k = (x, ops)
        if k in repl and mask & (1 << wkeys.index(k)):
            nx, nops = repl[k]
            out.append((k, (nx, nops, y), "rewritten"))
        else:
            out.append((k, (x, ops, y), role[k]))
    return out


def three_op(ep, rec):
    """(x, [a, b], y) -> (x, [a, b, c], table[c][y]) with c the smallest op not q_op, a or b."""
    x, (a, b), y = rec
    c = min(u for u in range(8) if u not in (ep.q_op, a, b))
    return (x, (a, b, c), int(ep.base_table[c][y]))


def f6_choice(sides) -> int | None:
    """First word (original key order) whose anchor output t != q_s on both sides."""
    reps = [probe._anchors(e) for e in sides]
    for j, k in enumerate(list(reps[0])):
        if all(r[k][0] != e.q_s for r, e in zip(reps, sides)):
            return j
    return None


def build_contexts(pair, i: int, seed: int) -> dict[str, Any]:
    """All variants for one binding pair: name -> per side, per order key, list of slots
    (key, record or None, role). Common orders share one permutation of the 13 original slots
    (aligned by original key) that is reused at every size."""
    sides = pair.side_a[2], pair.side_b[2]
    require(len({(e.q_s, e.q_op, e.target) for e in sides}) == 1, "unmatched queries")
    origs = [[(x, o) for x, o, _ in e.observations] for e in sides]
    require(sorted(origs[0]) == sorted(origs[1]), "unmatched keys")
    canon = sorted(origs[0])
    fillers = probe._fill_keys(pair, np.random.default_rng([seed, i, 401]))
    j6 = f6_choice(sides)
    orders: dict[str, list[list[int]]] = {"raw": [list(range(13)), list(range(13))]}
    for d in range(N_DRAW):
        rng = np.random.default_rng([seed, i, 4021, d])
        common = rng.permutation(13)
        orders[f"common{d}"] = [list(common)] * 2
        orders[f"independent{d}"] = [list(rng.permutation(13)), list(rng.permutation(13))]
    out: dict[str, dict[str, list]] = {}
    failed: dict[str, str] = {}
    if j6 is None:
        failed["F6_A"] = failed["F6_B"] = "no anchor with t != q_s on both sides"

    def put(name, side, okey, slots):
        recs = [r for _, r, _ in slots if r is not None]
        if name in OPTIONAL:  # an optional variant never removes the pair's primary data
            if name in failed:
                return
            try:
                certify(sides[side], recs)
            except ValueError as err:
                failed[name] = str(err)
                return
        else:
            certify(sides[side], recs)
        out.setdefault(name, {}).setdefault(okey, [None, None])[side] = slots

    for side, ep in enumerate(sides):
        filler_recs = [((x, (u,)), (x, (u,), int(ep.base_table[u][x])), "filler")
                       for x, u in fillers]
        for okey, perms in orders.items():
            perm = perms[side]
            for mask in range(8):
                recs = {k: (k, r, ro) for k, r, ro in side_records(ep, mask)}
                if okey == "raw":
                    base = [recs[k] for k in origs[side]]
                else:
                    base = [recs[canon[p]] for p in perm]
                put(f"M{mask}", side, okey, base)
                if mask not in (0, 7):
                    continue
                w = "W3" if mask == 0 else "W0"
                put(f"F3vis_{w}", side, okey, base + filler_recs)
                put(f"F3mask_{w}", side, okey, base + [(k, None, "pad") for k, _, _ in filler_recs])
                gap = [(None, None, "pad")] * 20
                for s_, rec in zip(GAP_SLOTS, base):
                    gap[s_] = rec
                put(f"F3gap_{w}", side, okey, gap)
                wk = [r for r in base if r[2] in ("word", "rewritten")]
                ot = [r for r in base if r[2] not in ("word", "rewritten")]
                put(f"F4first_{w}", side, okey, wk + ot)
                put(f"F4last_{w}", side, okey, ot + wk)
                if mask == 0:
                    try:
                        f5 = [(k, three_op(ep, r), "word3") if ro == "word" else (k, r, ro)
                              for k, r, ro in base]
                    except ValueError as err:
                        failed.setdefault("F5_3op", str(err))
                    else:
                        put("F5_3op", side, okey, f5)
                else:
                    put("line_only", side, okey, [r for r in base if r[2] == "line"])
                    if j6 is not None:
                        repl = probe._anchors(ep)
                        wkey = list(repl)[j6]
                        (s_j, (a_j, b_j)) = wkey
                        t_j = repl[wkey][0]
                        line = {x: y for x, o, y in ep.observations if o == (ep.q_op,)}
                        y_j = next(y for x, o, y in ep.observations if (x, o) == wkey)
                        put("F6_A", side, okey, base + [(("f6",), (s_j, (a_j, ep.q_op),
                                                                     line[t_j]), "word")])
                        put("F6_B", side, okey, base + [(("f6",), (s_j, (a_j, b_j), y_j),
                                                                     "word")])
    if "F6_A" in failed or "F6_B" in failed:  # the F6 arms are paired: both or neither
        reason = failed.get("F6_A") or failed.get("F6_B")
        failed["F6_A"] = failed.get("F6_A", f"paired arm F6_B failed: {reason}")
        failed["F6_B"] = failed.get("F6_B", f"paired arm F6_A failed: {reason}")
    for name in failed:
        out.pop(name, None)
    return {"variants": out, "pair_id": i, "f6_eligible": "F6_A" in out and "F6_B" in out,
            "sides": sides,
            "fields": f2_fields(sides),
            "variant_exclusions": [{"pair": i, "variant": k, "reason": v}
                                   for k, v in sorted(failed.items())]}


OPTIONAL = ("F5_3op", "F6_A", "F6_B", "line_only")


def f2_fields(sides) -> dict[str, bool]:
    """Field-wise strata over both sides' words: x == q_s, anchor output t == q_s, y == target."""
    f = {"x_eq_qs": False, "t_eq_qs": False, "y_eq_target": False}
    for ep in sides:
        for (x, (a, b)), (t, _) in probe._anchors(ep).items():
            y = next(yy for xx, o, yy in ep.observations if (xx, o) == (x, (a, b)))
            f["x_eq_qs"] |= x == ep.q_s
            f["t_eq_qs"] |= t == ep.q_s
            f["y_eq_target"] |= y == ep.target
    return f


def visible_fp(ep, slots) -> str:
    recs = tuple(r for _, r, _ in slots if r is not None)
    return pilot.input_fp(replace(ep, observations=recs))


# ---------------------------------------------------------------- encoding and replay

def encode_slots(ep, slots) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like ec6.encode_episodes for one episode, with None slots as padding (mask False)."""
    x = np.zeros((ec6.M_MAX, ec6.OBS_DIM), dtype=np.float32)
    m = np.zeros(ec6.M_MAX, dtype=np.bool_)
    q = np.zeros(ec6.QUERY_DIM, dtype=np.float32)
    q[ep.q_s] = 1.0
    q[ec6.N_STATES + ep.q_op] = 1.0
    require(len(slots) <= ec6.M_MAX, "more than M_MAX slots")
    for j, (_, rec, _) in enumerate(slots):
        if rec is None:
            continue
        s0, ops, y = rec
        m[j] = True
        x[j, len(ops) - 1] = 1.0
        x[j, 4 + s0] = 1.0
        for k, op in enumerate(ops):
            x[j, 12 + k * ec6.N_STATES + op] = 1.0
        x[j, 44 + y] = 1.0
    return x, m, q


@torch.no_grad()
def replay(model, x, m, q, *, block=None, query_only=False, zero_pos=False, weights=False):
    """TransformerInducer forward with optional fixed-slot key blocking (block: (B, M) bool over
    record slots), applied to the query row only or to every row, in both layers; optional
    zeroed record position embeddings. Returns logits, per-layer query attention (B, H, L) and
    per-layer query states."""
    x, m, q = (torch.as_tensor(a) for a in (x, m, q))
    h = torch.cat([model.q_proj(q).unsqueeze(1), model.obs_proj(x)], dim=1)
    pos = model.pos_emb[:, : h.size(1)].clone()
    if zero_pos:
        pos[:, 1:] = 0.0
    h = h + pos
    b, n = h.shape[:2]
    pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool), ~m], dim=1)
    attn_mask = None
    if block is not None:
        cols = torch.cat([torch.zeros(b, 1, dtype=torch.bool), torch.as_tensor(block)], dim=1)
        am = cols[:, None, :].expand(b, n, n).clone()
        if query_only:
            am[:, 1:, :] = False
        heads = model.layers[0]["attn"].num_heads
        attn_mask = am.repeat_interleave(heads, dim=0)
    att, states = [], []
    for layer in model.layers:
        hh = layer["ln1"](h)
        a, w = layer["attn"](hh, hh, hh, key_padding_mask=pad, attn_mask=attn_mask,
                             need_weights=weights, average_attn_weights=False)
        h = h + a
        h = h + layer["ffn"](layer["ln2"](h))
        if weights:
            att.append(w[:, :, 0, :].numpy())
        states.append(h[:, 0].numpy().copy())
    return model.head(model.out_ln(h[:, 0])).numpy(), att, states


def parity(model, x, m, q) -> float:
    with torch.no_grad():
        ref = model(*(torch.as_tensor(a) for a in (x, m, q))).numpy()
    return float(np.max(np.abs(replay(model, x, m, q)[0] - ref)))


# ---------------------------------------------------------------- scoring

def side_stats(z: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    """Registered readouts for one side (abstention is class 8)."""
    s = probe.scores(z, t)
    val = z[:, :8]
    truth = val[np.arange(len(t)), t]
    other = val.copy()
    other[np.arange(len(t)), t] = -np.inf
    s["target_margin"] = float((truth - other.max(1)).mean())
    s["target_rank"] = float((val >= truth[:, None]).sum(1).mean())  # ties pessimistic, 1 = best
    s["abstain_correct_top"] = int(((z.argmax(1) == 8) & (val.argmax(1) == t)).sum())
    return s


def both_correct(zab: np.ndarray, t: np.ndarray) -> np.ndarray:
    """zab (pairs, draws, 2, 9): per pair, both sides correct on each draw, averaged over draws."""
    return (zab.argmax(-1) == t[:, None, None]).all(-1).mean(-1)


# ---------------------------------------------------------------- contrasts

CONTRASTS = (  # name, reference variant, variant, inference option
    ("F1_format", "M7", "M0", None),
    ("F3a_fillers_W0", "F3mask_W0", "F3vis_W0", None),
    ("F3a_fillers_W3", "F3mask_W3", "F3vis_W3", None),
    ("F3b_placement_W0", "M7", "F3gap_W0", None),
    ("F3b_placement_W3", "M0", "F3gap_W3", None),
    ("F4_slots_W3", "F4last_W3", "F4first_W3", None),
    ("F4_slots_W0", "F4last_W0", "F4first_W0", None),
    ("F4_positions_W3", "M0", "M0", "zero_pos"),
    ("F4_positions_W0", "M7", "M7", "zero_pos"),
    ("F6_final_op", "F6_B", "F6_A", None),
) + tuple(  # access masks: word slots (W3) or rewritten slots (W0) vs the matched control
    (f"mask_{tgt}_{scope}_{size}_{w}", ref, ref, f"{tgt}_{scope}")
    for size, w, ref in ((13, "W3", "M0"), (13, "W0", "M7"), (20, "W3", "F3vis_W3"),
                         (20, "W0", "F3vis_W0"))
    for tgt in ("target", "anchors" if size == 13 else "fillers")
    for scope in ("all", "query"))
# Mask variants M<k> follow I-034c: bit set = word rewritten. M0 = three words (W3), M7 = none (W0).


def classify(d_both: float, d_fa: float, d_fb: float, d_margin: float, ref_margin_span: float,
             ref_both: float, n: int) -> str:
    if n < 32:
        return "UNRESOLVED"
    if (ref_both == 0 and d_both <= 0) or (ref_both == 32 and d_both >= 0):
        if abs(d_both) < 8:
            return "ONE-SIDED"
    if abs(d_both) >= 8 and d_fa != 0 and d_fb != 0 and np.sign(d_fa) == np.sign(d_both) \
            == np.sign(d_fb):
        return "ASSOCIATED"
    if abs(d_both) <= 2 and abs(d_margin) < 0.1 * abs(ref_margin_span):
        return "SMALL OBSERVED EFFECT"
    return "MIXED"


# ---------------------------------------------------------------- panel and run

def build_panel(seed: int, *, smoke: bool = False) -> dict[str, Any]:
    _, pairs = pilot.build_pilot_check_suite(seed, smoke=smoke)
    ctx, excluded = [], []
    for i, pair in enumerate(pairs[BINDING]):
        try:
            ctx.append(build_contexts(pair, i, seed))
        except ValueError as e:  # registered exclusion, logged with its reason
            excluded.append({"pair": i, "reason": str(e)})
    return {"contexts": ctx, "excluded": excluded,
            "variant_exclusions": [x for c in ctx for x in c["variant_exclusions"]]}


def _slot_mask(slots, roles: set[str], first_n: int | None = None) -> np.ndarray:
    b = np.zeros(ec6.M_MAX, dtype=np.bool_)
    hits = [j for j, (_, r, ro) in enumerate(slots) if r is not None and ro in roles]
    for j in hits[:first_n]:
        b[j] = True
    return b


OPTIONS = {  # option -> (roles, first n, query only); every mask covers exactly 3 slots
    f"{t}_{sc}": (roles, n, sc == "query")
    for t, roles, n in (("target", {"word", "rewritten"}, None), ("anchors", {"anchor"}, None),
                        ("fillers", {"filler"}, 3))
    for sc in ("all", "query")}


def option_block(opt: str, slots) -> np.ndarray:
    roles, first_n, _ = OPTIONS[opt]
    b = _slot_mask(slots, roles, first_n)
    require(int(b.sum()) == 3, f"{opt}: mask covers {int(b.sum())} slots, not 3")
    if opt.startswith("fillers"):
        require(np.flatnonzero(b).tolist() == [13, 14, 15], "filler control not slots 14-16")
    return b


def evaluate(model, panel, *, weights: bool = False) -> dict[str, Any]:
    """Logits for every (variant, option) over pairs x orders x sides; parity checked."""
    ctx = panel["contexts"]
    names = sorted({v for c in ctx for v in c["variants"]})
    jobs = [(v, None) for v in names] + [(ref, opt) for _, ref, _, opt in CONTRASTS if opt]
    out: dict[tuple, Any] = {}
    max_par = 0.0
    for v, opt in jobs:
        rows, meta = [], []
        for pi, c in enumerate(ctx):
            if v not in c["variants"]:
                continue
            for okey, sides in c["variants"][v].items():
                for side, slots in enumerate(sides):
                    rows.append(encode_slots(c["sides"][side], slots) + (slots,))
                    meta.append((pi, okey, side))
        if not rows:
            continue
        x, m, q = (np.stack([r[k] for r in rows]) for k in range(3))
        if opt is None:
            z, att, st = replay(model, x, m, q, weights=weights)
            require(np.isfinite(z).all(), "nonfinite logits")
            with torch.no_grad():  # the scored logits themselves against the model
                ref = model(*(torch.as_tensor(a) for a in (x, m, q))).numpy()
            require(np.isfinite(ref).all(), f"{v}: nonfinite reference logits")
            err = float(np.max(np.abs(z - ref)))
            require(np.isfinite(err) and err < PARITY_TOL, f"{v}: replay parity {err}")
            max_par = max(max_par, err)
        elif opt == "zero_pos":
            z, att, st = replay(model, x, m, q, zero_pos=True)
        else:
            block = np.stack([option_block(opt, r[3]) for r in rows])
            z, att, st = replay(model, x, m, q, block=block, query_only=OPTIONS[opt][2])
        require(np.isfinite(z).all(), "nonfinite logits")
        roles_rows = [[ro for _, _, ro in r[3]] for r in rows]
        out[v, opt] = {"z": z, "meta": meta, "att": att, "states": st, "roles": roles_rows}
    require(max_par < PARITY_TOL, f"replay parity {max_par} >= {PARITY_TOL}")
    for masked, ref in (("F3mask_W3", "M0"), ("F3mask_W0", "M7")):  # runtime parity control
        a, b = out.get((masked, None)), out.get((ref, None))
        if a is not None and b is not None:
            ib = {mk: j for j, mk in enumerate(b["meta"])}
            same = all(np.array_equal(a["z"][j], b["z"][ib[mk]]) for j, mk in enumerate(a["meta"]))
            require(same, f"{masked} differs from {ref}")
    return {"res": out, "parity_max": max_par}


def reduce(panel, ev, order_prefix: str = "common") -> dict[str, Any]:
    """Per (variant, option): both-correct of the eligible pairs, side stats, per-pair values."""
    ctx = panel["contexts"]
    target = np.array([c["sides"][0].target for c in ctx])
    out = {}
    for (v, opt), r in ev["res"].items():
        keys = sorted({okey for _, okey, _ in r["meta"] if okey.startswith(order_prefix)})
        pis = sorted({pi for pi, okey, _ in r["meta"] if okey.startswith(order_prefix)})
        if not pis:
            continue
        idx = {mk: j for j, mk in enumerate(r["meta"])}
        zab = np.stack([[[r["z"][idx[pi, k, s]] for s in (0, 1)] for k in keys] for pi in pis])
        ok = (zab.argmax(-1) == target[pis][:, None, None]).all(-1)  # (pairs, draws)
        sides = {}
        for s, lab in ((0, "A"), (1, "B")):
            zz = zab[:, :, s].reshape(-1, 9)
            st = side_stats(zz, np.repeat(target[pis], len(keys)))
            st["raw_draw_totals"] = {k: st[k] for k in ("n", "exact", "forced", "abstain",
                                                         "wrong_commit", "high_conf_wrong",
                                                         "abstain_correct_top")}
            for k in st["raw_draw_totals"]:  # per pair, averaged over draws
                st[k] = st[k] / len(keys)
            sides[lab] = st
        out[f"{v}|{opt}"] = {"n_pairs": len(pis), "n_draws": len(keys), "pairs": pis,
                             "pair_ids": [ctx[p]["pair_id"] for p in pis], "zab": zab,
                             "targets": target[pis],
                             "both": float(ok.mean(1).sum()),
                             "both_per_pair": ok.mean(1).tolist(), "ok": ok.tolist(), **sides}
    return out


def _sides_on(r: dict[str, Any], idx: list[int]) -> dict[str, Any]:
    if "zab" not in r:  # synthetic records in tests
        return {k: r[k] for k in ("A", "B")}
    zab, t = r["zab"][idx], r["targets"][idx]
    out = {}
    for s, lab in ((0, "A"), (1, "B")):
        st = side_stats(zab[:, :, s].reshape(-1, 9), np.repeat(t, zab.shape[1]))
        out[lab] = {"forced": st["forced"] / zab.shape[1], "target_margin": st["target_margin"]}
    return out


def contrasts(red: dict[str, Any]) -> dict[str, Any]:
    span = red["M0|None"]["A"]["target_margin"] + red["M0|None"]["B"]["target_margin"] - (
        red["M7|None"]["A"]["target_margin"] + red["M7|None"]["B"]["target_margin"])
    out = {}
    for name, ref, var, opt in CONTRASTS:
        a, b = red.get(f"{ref}|None"), red.get(f"{var}|{opt}")
        if a is None or b is None:
            out[name] = {"label": "UNRESOLVED", "reason": "missing variant"}
            continue
        common = sorted(set(a["pairs"]) & set(b["pairs"]))
        if not common:
            out[name] = {"label": "UNRESOLVED", "n_pairs": 0, "reason": "no matched pairs"}
            continue
        ia = [a["pairs"].index(p) for p in common]
        ib = [b["pairs"].index(p) for p in common]
        oa = np.array(a["ok"], dtype=bool)[ia]
        ob = np.array(b["ok"], dtype=bool)[ib]
        require(oa.shape == ob.shape, "unmatched draws")
        pa, pb = oa.mean(1), ob.mean(1)
        rescues = float((ob & ~oa).mean(1).sum())  # on the same pair and draw
        harms = float((oa & ~ob).mean(1).sum())
        d_both = float(pb.sum() - pa.sum())
        sa, sb = _sides_on(a, ia), _sides_on(b, ib)  # side stats on the common pairs only
        d_fa = sb["A"]["forced"] - sa["A"]["forced"]
        d_fb = sb["B"]["forced"] - sa["B"]["forced"]
        d_m = (sb["A"]["target_margin"] + sb["B"]["target_margin"]
               - sa["A"]["target_margin"] - sa["B"]["target_margin"]) / 2
        out[name] = {"n_pairs": len(common), "ref_both": float(pa.sum()),
                     "var_both": float(pb.sum()), "delta_both": d_both,
                     "delta_forced_A": d_fa, "delta_forced_B": d_fb, "delta_margin": d_m,
                     "pairs_up": int((pb > pa).sum()), "pairs_down": int((pb < pa).sum()),
                     "rescues": rescues, "harms": harms,
                     "span_zero": bool(abs(span) <= 1e-9),
                     "ref_at_floor": bool(pa.sum() == 0),
                     "ref_at_ceiling": bool(pa.sum() == len(common)),
                     "label": classify(d_both, d_fa, d_fb, d_m, span / 2, float(pa.sum()),
                                       len(common))}
    return out


def attention_summary(ev) -> dict[str, Any]:
    """Descriptive, primary snapshot only: per order type, layer and head, the query row's
    attention mass per role divided by the role's slot count (null if absent) and on itself;
    count-weighted role mass plus self must sum to 1 per head."""
    out: dict[str, Any] = {}
    for v in ("M0", "M7", "F3vis_W3", "F3vis_W0"):
        r = ev["res"].get((v, None))
        if r is None or not r["att"]:
            continue
        for otype in ("common", "independent", "raw"):
            rows = [j for j, (_, okey, _) in enumerate(r["meta"]) if okey.startswith(otype)]
            per = {}
            for li, w in enumerate(r["att"]):
                acc = {ro: [] for ro in ROLES}
                selfm, total = [], []
                for j in rows:
                    row, roles = w[j], r["roles"][j]
                    tot = row[:, 0].copy()
                    selfm.append(row[:, 0])
                    for ro in ROLES:
                        js = [k + 1 for k, x in enumerate(roles) if x == ro]
                        if js:
                            acc[ro].append(row[:, js].sum(1) / len(js))
                            tot = tot + row[:, js].sum(1)
                    total.append(tot)
                require(np.allclose(total, 1.0, atol=1e-4), "attention mass does not sum to 1")
                per[f"layer{li + 1}"] = {
                    **{ro: (np.mean(acc[ro], 0).tolist() if acc[ro] else None) for ro in ROLES},
                    "self": np.mean(selfm, 0).tolist()}
            out[f"{v}|{otype}"] = per
    return out


def cosine_summary(ev) -> dict[str, Any]:
    """Descriptive, primary snapshot: per order type and layer, mean cosine of the query state
    between matched W3 (M0) and W0 (M7) rows."""
    a, b = ev["res"].get(("M0", None)), ev["res"].get(("M7", None))
    if a is None or b is None or a["meta"] != b["meta"]:
        return {}
    out = {}
    for otype in ("common", "independent", "raw"):
        rows = [j for j, (_, okey, _) in enumerate(a["meta"]) if okey.startswith(otype)]
        for li, (sa, sb) in enumerate(zip(a["states"], b["states"])):
            x, y = sa[rows], sb[rows]
            c = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1),
                                            1e-12)
            out[f"{otype}|layer{li + 1}"] = float(c.mean())
    return out


def f2_strata(panel, red) -> dict[str, Any]:
    """Descriptive: per field stratum, W0 (M7) and W3 (M0) both-correct and the paired
    difference W3 - W0 with n."""
    ctx = panel["contexts"]
    a, b = red["M7|None"], red["M0|None"]
    out = {}
    for f in ("x_eq_qs", "t_eq_qs", "y_eq_target"):
        for val in (True, False):
            pis = [i for i, c in enumerate(ctx) if c["fields"][f] == val
                   and i in a["pairs"] and i in b["pairs"]]
            w0 = sum(a["both_per_pair"][a["pairs"].index(p)] for p in pis)
            w3 = sum(b["both_per_pair"][b["pairs"].index(p)] for p in pis)
            out[f"{f}={val}"] = {"n_pairs": len(pis), "W0": float(w0), "W3": float(w3),
                                 "W3_minus_W0": float(w3 - w0)}
    return out


def word_count_means(red) -> dict[str, Any]:
    """Descriptive: both-correct by remaining word count (mean over the masks of that count);
    W3 = M0, W0 = M7 are the F1 endpoints."""
    out = {}
    for words in range(4):
        ms = [m for m in range(8) if 3 - bin(m).count("1") == words]
        vals = [red[f"M{m}|None"]["both"] for m in ms if f"M{m}|None" in red]
        out[f"W{words}"] = float(np.mean(vals)) if vals else None
    return out


# ---------------------------------------------------------------- ledger and run

_STATUS = {tok: re.compile(rf"\b{tok}\b") for tok in ("RESERVED", "DRAWN")}


def _exposure_ok(text: str, seed: int, log: Path) -> None:
    lines = [ln for ln in text.splitlines() if re.search(rf"\b{seed}\b", ln)]
    if not any(_STATUS["RESERVED"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} is not reserved in {log}")
    if any(_STATUS["DRAWN"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} was already drawn per {log}")


def run(out: Path, *, exposure_log: Path | None = None, smoke: bool = False,
        steps: tuple[int, ...] = STEPS) -> dict[str, Any]:
    if out.exists() or not out.parent.is_dir():
        raise ValueError(f"{out} exists or its parent is missing")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = pinned_paths()  # every pin before any draw
    hist = pinned_fingerprints()
    seed = SMOKE_SEED if smoke else PANEL_SEED
    if not smoke:
        if exposure_log is None or not exposure_log.is_file():
            raise ValueError("exposure log required")
        _exposure_ok(exposure_log.read_text(), seed, exposure_log)
        with open(exposure_log, "r+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                _exposure_ok(fh.read(), seed, exposure_log)
                with open(out, "x") as fo:
                    fo.write("")
                fh.seek(0, 2)
                fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {seed} DRAWN once by "
                         f"slrn/i034e.py (source sha256 {_sha(Path(__file__))[:16]}) -> {out}\n")
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    panel = build_panel(seed, smoke=smoke)
    fps = {visible_fp(c["sides"][s], slots) for c in panel["contexts"]
           for v in c["variants"].values() for sides in v.values()
           for s, slots in enumerate(sides)}
    require(not fps & hist, "panel overlaps a pinned historical input")
    result: dict[str, Any] = {}
    for sd in SEEDS:
        for st in steps:
            p, h = paths[sd, st]
            model = load_model(p)
            ev = evaluate(model, panel, weights=st == PRIMARY)
            red = reduce(panel, ev)
            cell = {"ckpt_sha256": h, "parity_max": ev["parity_max"],
                    "common": red, "independent": reduce(panel, ev, "independent"),
                    "raw": reduce(panel, ev, "raw"), "contrasts": contrasts(red)}
            if st == PRIMARY:
                cell["attention"] = attention_summary(ev)
                cell["cosine_W3_vs_W0"] = cosine_summary(ev)
                cell["f2_strata"] = f2_strata(panel, red)
                cell["descriptive_snapshot"] = "attention, cosine and F2 at 100k only"
            cell["word_count_means"] = word_count_means(red)
            for blob in ("common", "independent", "raw"):
                for r in cell[blob].values():
                    for k in ("pairs", "ok", "zab", "targets"):
                        r.pop(k, None)
            result[f"{sd}/{st}"] = cell
            print(sd, st, {k: v["label"] for k, v in cell["contrasts"].items()}, flush=True)
    rep = {"schema": SCHEMA, "mode": "smoke" if smoke else "formal", "seed": seed,
           "n_pairs": len(panel["contexts"]), "excluded": panel["excluded"],
           "variant_exclusions": panel["variant_exclusions"],
           "f6_eligible": sum(c["f6_eligible"] for c in panel["contexts"]),
           "manifest_sha256": MANIFEST_SHA, "source_sha256": _sha(Path(__file__)),
           "n_visible_fingerprints": len(fps), "init_seed": INIT_SEED, "cells": result}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exposure-log", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rep = run(a.out, exposure_log=a.exposure_log, smoke=a.smoke)
    print(json.dumps({"mode": rep["mode"], "n_pairs": rep["n_pairs"],
                      "excluded": len(rep["excluded"])}))


if __name__ == "__main__":
    main()
