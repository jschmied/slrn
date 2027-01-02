"""IG-2V. Visible-only, fixed checkpoints, natural first hits, no training."""

# isort: off
from . import reset_cpu as cpu
from . import ig_blind as b, ig_task as t, ig_scaling as scale
from .ig_cells import cat, planes
from pathlib import Path
from functools import partial
import gzip
import json
import time
from hashlib import sha256
import numpy as np
import torch

SOURCE = scale.SOURCE.parents[1] / "i065-2027-01-02/blind.json.gz"
HASH = "8f842029d257acc93af386902e5a5cf4e5188d24339375a2e9fa0942decddd16"
CAPS = (4, 8, 16, 32, 64)
SEED = 891904


def frozen():
    body = gzip.decompress(SOURCE.read_bytes())
    cpu.fs.check(sha256(body).hexdigest() == HASH, "I-065 receipt")
    raw = json.loads(body)
    cpu.fs.check(cpu.fs.sha(b.__file__) == raw["source_sha256"], "model drift")
    for f, h in raw["pins"].items():
        cpu.fs.check(cpu.fs.sha(Path(__file__).with_name(f)) == h, "dependency drift")
    models = {}
    for name in b.cells.ARMS:
        row = raw["arms"][name]
        model = b.Model(name).eval()
        model.load_state_dict(
            {
                k: torch.from_numpy(scale.decode(row["state"][k], v.shape))
                for k, v in model.state_dict().items()
            }
        )
        cpu.fs.check(b.array_hash(model) == row["weights_sha256"], "weight mismatch")
        models[name] = model
    return models


def panel(seed, i):
    rng = np.random.default_rng([seed, 211, i])
    w, aux = [t.system(seed, 2 * i + j) for j in (0, 1)]
    old, _ = t.support(w, False)
    other, _ = t.support(aux, False)
    raw = np.concatenate((old, other))
    packed = b.regression.augment(np.stack((raw, raw))[None])[0, 0]
    full = np.stack([b.regression.regress(r) for r in old])
    n = 256
    start = t.points(rng, n, 1.0)
    a, c = rng.uniform(-np.pi, np.pi, (2, n))
    lines = np.column_stack(
        (
            np.cos(a),
            np.sin(a),
            rng.uniform(-0.6, 0.6, n),
            np.cos(c),
            np.sin(c),
            rng.uniform(-0.6, 0.6, n),
        )
    )
    keep = (start * lines[:, 3:5]).sum(1) < lines[:, 5]
    start, lines = start[keep], lines[keep]
    cap = t.CAP
    try:
        t.CAP = 64
        truth = t.simulate(w, False, start, lines)
    finally:
        t.CAP = cap
    q = np.column_stack((start, lines, np.tile(w["perm"], (len(start), 1))))
    return (torch.Tensor(packed)[None], torch.Tensor(q), torch.Tensor(full)[None]), truth


def rollout(model, data, mode="live", shock=0):
    records, q, full = data
    ns = torch.zeros(len(q), dtype=torch.long)
    bank = model.bank(records).expand(len(q), -1, -1)
    selected = model.select(bank, ns)
    indexed = isinstance(model, b.Indexed)
    if indexed:
        ops = b.expand_basis(
            full.expand(len(q), -1, -1, -1) if mode == "full" else b.unpack(selected)
        )
        reject = model.abstain(selected, q)
    else:
        values, ops = model.read(selected)
        keys = model.key(model.ids).reshape(2, 2, 8)[0]
        reject = model.refuse(cat(values.flatten(1), q[:, 2:])).squeeze(-1)
        h = model.start(q[:, :2])
    visible = q[:, :2]
    states, routes, halts = [], [], []
    for tick in range(1, 65):
        if tick == 5 and shock:
            visible = visible + visible.new_tensor([0.05 * shock, 0])
        if indexed:
            tok = torch.where((visible * q[:, 2:4]).sum(1) >= q[:, 4], q[:, 9], q[:, 8])
            logits = torch.stack((1 - tok, tok), 1)
            pred = b.fitted(visible, b.pick(ops, logits))
            stop = b.goal_margin(pred, q)
        else:
            margin = b.oriented_margin(visible, q)
            logits = (keys * model.query(cat(h, 8 * margin[:, None], q[:, 3:]))[:, None]).sum(
                -1
            ) / (8**0.5)
            z = cat(h, b.pick(values, logits), q[:, 2:], planes(h))
            state = h + model.core(z) if model.name == "mlp" else model.core(h, z)
            pred = b.fitted(visible, b.pick(ops, logits))
            if mode != "off":
                pred = pred + 0.1 * model.decode(cat(state, planes(state))).tanh()
            stop = model.stop(
                cat(state, 8 * b.goal_margin(pred, q)[:, None], q[:, 3:], pred, logits.softmax(1))
            ).squeeze(-1)
            if mode in ("live", "off"):
                h = state
        if mode != "reset":
            visible = pred
        states.append(pred)
        routes.append(logits)
        halts.append(stop)
    return torch.stack(states, 1), torch.stack(routes, 1), torch.stack(halts, 1), reject


def direct(model, data):
    r, q, _ = data
    bank = model.bank(r).expand(len(q), -1, -1)
    ns = torch.zeros(len(q), dtype=torch.long)
    blocks = [model(bank, q, ns) for _ in range(16)]
    return (*(torch.cat([row[i] for row in blocks], 1) for i in (1, 2, 3)), blocks[0][-1])


def score(out, truth, clean=None):
    state, route, halt, reject = [x.detach().numpy() for x in out]
    depth = truth["depth"]
    ticks = np.arange(1, 65)
    valid = np.isfinite(state).all(2) & np.isfinite(route).all(2) & np.isfinite(halt)
    accepted = (reject < 0) & np.isfinite(reject)
    first = np.argmax(np.c_[(halt >= 0) & valid, np.ones(len(depth), bool)], 1) + 1
    dist = np.linalg.norm(state.astype(float) - truth["states"][:, 1:], axis=2)
    good = (dist <= 0.02) & valid
    routed = (route.argmax(2) == truth["actions"]) & valid
    active = ticks <= depth[:, None]
    rows = {}
    prev = 0
    for cap in CAPS:
        use = active & (ticks <= cap)
        states = (good | ~use).all(1)
        routes = (routed | ~use).all(1)
        correct = (first == depth) | ((first > cap) & (depth > cap))
        terminal = good[np.arange(len(depth)), np.minimum(depth, cap) - 1]
        solved = accepted & states & routes & correct
        hit = depth <= cap
        new = hit & (depth > prev)
        # Would the cap-limited state already give the later answer?
        earlier = (
            (
                np.linalg.norm(
                    state[:, prev - 1].astype(float)
                    - truth["states"][np.arange(len(depth)), np.minimum(depth, 64)],
                    axis=1,
                )
                <= 0.02
            )
            if prev
            else np.zeros(len(depth), bool)
        )
        stable = (
            np.linalg.norm(np.diff(state[:, cap - 4 : cap].astype(float), axis=1), axis=2) <= 0.002
        ).all(1)
        live = (first >= cap) & (depth >= cap) & accepted
        masks = {
            "total": np.ones_like(hit),
            "boundary": truth["boundary"],
            "accepted": accepted,
            "nonfinite": (~valid & use).any(1),
            "hit": hit,
            "state": states,
            "route": routes,
            "first": correct,
            "terminal": terminal,
            "joint": solved,
            "early": first < np.minimum(cap + 1, depth),
            "late": hit & (first > depth),
            "censored": ~hit,
            "false_stop": ~hit & (first <= cap),
            "censored_joint": ~hit & solved,
            "bin": new,
            "bin_joint": new & solved,
            "bin_first": new & correct,
            "bin_route": new & routes,
            "bin_state": new & states,
            "useful": new & solved & ~earlier,
            "live": live,
            "actual_ticks": accepted[:, None] & (ticks <= cap) & (ticks <= first[:, None]),
            "stable": live & stable,
            "wrong_stable": live & stable & ~terminal,
            "transitions": use,
            "correct_states": use & good,
            "correct_routes": use & routed,
        }
        if clean is not None and cap > 4:
            eligible = clean[cap] & (depth > 4)
            masks.update(
                eligible=eligible,
                recovered=eligible & terminal & correct & routes & accepted,
                recovered_path=eligible
                & terminal
                & correct
                & routes
                & accepted
                & (good[:, 7:] | ~use[:, 7:]).all(1),
            )
        rows[str(cap)] = {k: int(v.sum()) for k, v in masks.items()}
        prev = cap
    return rows, {
        c: accepted
        & ((good & routed) | ~(active & (ticks <= c))).all(1)
        & ((first == depth) | ((first > c) & (depth > c)))
        for c in CAPS
    }


@torch.no_grad()
def work(report, save):
    models = frozen()
    report.update(receipt=HASH, inventory={n: b.work(m) for n, m in models.items()}, parents=[])
    models["indexed"] = b.Indexed()
    for i in range(2 if report["mode"] == "smoke" else 32):
        data, truth = panel(report["seed"], i)
        parent = {"i": i, "draws": 256, "kept": len(data[1]), "arms": {}}

        def log(label, fn, baseline=None, truth=truth, parent=parent):
            begin = time.process_time()
            out = fn()
            elapsed = time.process_time() - begin
            rows, solved = score(out, truth, baseline)
            parent["arms"][label] = {"caps": rows, "cpu_s": elapsed}
            return out, solved

        for n, m in models.items():
            if n == "direct":
                log(n, partial(direct, m, data))
                continue
            for mode in (
                ["live", "full"] if n == "indexed" else ["live", "identity", "reset", "off"]
            ):
                name = n if mode == "live" else n + "-" + mode
                out, clean = log(name, partial(rollout, m, data, mode))
                if mode == "live":
                    r, q, _ = data
                    ref = m(
                        m.bank(r).expand(len(q), -1, -1), q, torch.zeros(len(q), dtype=torch.long)
                    )
                    for a, y in zip(out[:3], ref[1:4], strict=True):
                        torch.testing.assert_close(a[:, :4], y)
                    torch.testing.assert_close(out[3], ref[4])
                    log(
                        n + "-repeat",
                        lambda out=out: (out[0], out[1], out[2][:, :1].expand_as(out[2]), out[3]),
                    )
                if n != "indexed" and mode in ("live", "off"):
                    q = data[1]
                    margin = (out[0] * q[:, None, 5:7]).sum(2) - q[:, 7:8]
                    log(
                        name + "-goal",
                        lambda out=out, margin=margin: (out[0], out[1], margin, out[3]),
                    )
                if mode in ("live", "full"):
                    for sign in (-1, 1):
                        log(name + f"-shock{sign:+}", partial(rollout, m, data, mode, sign), clean)
        report["parents"].append(parent)
        if i % 8 == 7:
            save()
    return True


if __name__ == "__main__":
    raise SystemExit(
        cpu.start(
            __file__,
            "ig-2v",
            SEED,
            [
                b.__file__,
                b.cells.__file__,
                b.curriculum.__file__,
                b.regression.__file__,
                b.sh.__file__,
                t.__file__,
                t.j.__file__,
                scale.__file__,
            ],
            600,
            work,
        )
    )
