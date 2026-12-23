"""Separate acquisition and replay. Only a selected key crosses the hop boundary."""

import numpy as np
import torch

from ..bench import require
from ..stage2_slot_patch.inference import project, same, sha_tensor
from . import metrics as m
from .inference import (
    compare,
    donors,
    finish,
    hashes,
    kv_pass,
    prefix,
    score,
    splice,
    taps,
    validate,
)

DEST = ("direct", "matched", "kv_short", "kv_matched", "kv_replay", "empty")


def join(chunks):
    return {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}


def save_queries(store, name, vectors):
    sim, address = m.decode(vectors, **store.read("centroids"))
    store.save("query-" + name, vectors=vectors, sim=sim, address=address)


def text(model, p, store, sources, dest):
    store.begin("calibrate")
    h, pos = prefix(model, [s["T"] for s in p["proto"]], 44)
    vec, _ = taps(model, h, pos)
    labels = [s["address"] for s in p["proto"]]
    store.save("prototypes", vectors=vec, labels=labels)
    store.save("centroids", **m.calibrate(vec, labels))
    store.seal("calibration", {"count": len(labels), "taps": list(m.TAPS)})
    store.begin("text")
    xs, results = [], []
    for i in range(0, 512, 64):
        batch = sources[i : i + 64]
        h, pos = prefix(model, [s["T"] for s in batch], 44)
        x, z = taps(model, h, pos)
        xs.append(x)
        gold = [p["colors"][s["address"]] for s in batch]
        results.append(score(project(model, z), gold, p["colors"]))
    store.save("text-A", **join(results))
    save_queries(store, "text", np.concatenate(xs))
    scores = [[], []]
    for i in range(0, 512, 64):
        batch = dest[i : i + 64]
        y = finish(model, *prefix(model, [s["T"] for s in batch], 44))
        for j, task in enumerate(("copy", "category")):
            scores[j].append(score(y[j::2], [s["gold"] for s in batch[j::2]], p[task]))
    for j, task in enumerate(("copy", "category")):
        store.save("text-" + task, **join(scores[j]))


def load_b(store, p, dest, name):
    ys = []
    for j, task in enumerate(("copy", "category")):
        rows = store.read(name + "-" + task)
        validate(rows, [s["gold"] for s in dest[j::2]], p[task])
        ys.append(rows["top"])
    return np.stack(ys, -1).reshape(64, 4, 2)


def text_gate(p, store, sources, dest, targets):
    a = store.read("text-A")
    validate(a, [p["colors"][s["address"]] for s in sources], p["colors"])
    b = load_b(store, p, dest, "text")
    rate = float((a["top"] == a["gold"]).mean())
    rates = (b == targets).mean((0, 1))
    pred = store.read("query-text")["address"]
    correct = pred == np.array([s["address"] for s in sources])[:, None]
    require(correct[:, 0].mean() == 0.25, "pre-key text control")
    return {
        "color": rate,
        "text_centroid_accuracy": dict(zip(m.TAPS, correct.mean(0).tolist(), strict=True)),
        "tasks": rates.tolist(),
        "pass_A": rate >= 0.75,
        "pass_B": bool((rates >= 0.80).all()),
    }


def destination(model, p, store, dest):
    store.begin("B-interventions")
    v, k = donors(model, [x for f in p["families"] for x in f["donors"][2:]], True)
    before = [sha_tensor(v), sha_tensor(k)]
    store.save("B-donor", vectors=v.float().cpu().numpy(), kv=k.view(torch.int16).cpu().numpy())
    trace = []
    chunks = {name + "-" + task: [] for name in DEST for task in ("copy", "category")}
    comparisons = {"matched": [], "direct": []}
    text_sha = np.stack([store.read("text-" + t)["sha"] for t in ("copy", "category")], -1).ravel()
    for i in range(0, 512, 64):
        batch = dest[i : i + 64]
        h, pos = prefix(model, [s["N"] for s in batch], 44)
        ht, _ = prefix(model, [s["T"] for s in batch])
        require(same(h[:, :44], ht[:, :44]) and same(ht[::2, 44], ht[1::2, 44]), "B source drift")
        z, kn = kv_pass(model, h, pos, 44)
        n = project(model, z)
        zt, kt = kv_pass(model, ht, pos, 44)
        require(np.array_equal(hashes(project(model, zt)), text_sha[i : i + 64]), "B text replay")
        require(
            same(n, finish(model, splice(h, h[:, 44], 44, trace), pos))
            and same(n, project(model, kv_pass(model, h, pos, 44, kn)[0])),
            "B self-patch",
        )
        sl = slice(i // 2, i // 2 + 32)
        direct = splice(h, v[sl].repeat_interleave(2, 0), 44, trace)
        z, kd = kv_pass(model, direct, pos, 44)
        logits = {
            "empty": n,
            "direct": project(model, z),
            "matched": finish(model, splice(h, ht[:, 44], 44, trace), pos),
        }
        kvs = {"kv_short": k[sl].repeat_interleave(2, 0), "kv_replay": kd, "kv_matched": kt}
        for name, slots in kvs.items():
            pin = sha_tensor(slots)
            logits[name] = project(model, kv_pass(model, h, pos, 44, slots)[0])
            require(pin == sha_tensor(slots), "KV source mutation")
            trace.append({"name": name, "offset": i, "kv": pin})
        require(same(n, finish(model, h, pos)), "leaked KV patch")
        for a, b in (("matched", "kv_matched"), ("direct", "kv_replay")):
            comparisons[a].append(compare(logits[a], logits[b], p["copy"] + p["category"]))
        for name, y in logits.items():
            for j, task in enumerate(("copy", "category")):
                chunks[name + "-" + task].append(
                    score(y[j::2], [s["gold"] for s in batch[j::2]], p[task])
                )
    require(before == [sha_tensor(v), sha_tensor(k)], "mutated bank")
    for name, chunk in chunks.items():
        store.save(name, **join(chunk))
    for name, chunk in comparisons.items():
        store.save("compare-" + name, **join(chunk))
    store.seal(
        "B-splices", {"trace": trace, "donors": before, "self_patch": True, "hook_removal": True}
    )


def oracle(store, p, dest, targets, table):
    arms = {}
    for name in DEST:
        answers = load_b(store, p, dest, name)
        arms[name] = m.evaluate(table["gold"], answers, targets, **table)
        if name == "empty":
            require((answers == answers[:, :1]).all(), "erased route changed neutral answer")
            # No address or payload was selected when the route was erased.
            for field in ("pos", "pred", "selected"):
                arms[name][field] = np.full_like(arms[name][field], -1)
            for field in ("correct", "strict"):
                arms[name][field] = np.zeros_like(arms[name][field])
    parity = {}
    for name, other in (("matched", "kv_matched"), ("direct", "kv_replay")):
        d = store.read("compare-" + name)

        def shas(arm):
            return np.stack(
                [store.read(arm + "-" + t)["sha"] for t in ("copy", "category")], -1
            ).ravel()

        require(np.array_equal(d["equal"], shas(name) == shas(other)), "logit parity digest")
        parity[name] = {
            "exact": int(d["equal"].sum()),
            "max_gap": float(d["max_gap"].max()),
            "top": int(d["top"].sum()),
            "candidate": int(d["candidate"].sum()),
        }
    result = {
        "arms": {k: m.summarize(v) for k, v in arms.items()},
        "parity": parity,
        "diagnostic_ok": all(x["exact"] == 512 for x in parity.values()),
        "ci": m.diagnostic_ci(arms),
        "passed": bool(arms["direct"]["strict"].mean() >= 0.70),
    }
    return result, arms


def source_pass(model, p, store, sources):
    store.begin("A-routing")
    v, _ = donors(model, [x for f in p["families"] for x in f["donors"][:2]])
    pin = sha_tensor(v)
    store.save("A-donor", vectors=v.float().cpu().numpy())
    trace = []
    direct, empty = [], []
    for i in range(0, 512, 64):
        h, pos = prefix(model, [s["N"] for s in sources[i : i + 64]], 44)
        empty.append(taps(model, h, pos)[0])
        # Eight families per batch, four rules per pair, same short donors.
        x = v.reshape(64, 2, -1)[i // 8 : i // 8 + 8].repeat(1, 4, 1).reshape(64, -1)
        patched = splice(h, x, 44, trace)
        direct.append(taps(model, patched, pos)[0])
        require(
            np.array_equal(empty[-1], taps(model, splice(h, h[:, 44], 44, trace), pos)[0]),
            "query identity",
        )
    require(pin == sha_tensor(v), "source mutation")
    incoming = np.concatenate(direct)[:, 0]
    saved = store.read("A-donor")["vectors"].reshape(64, 2, -1)
    require(
        np.array_equal(incoming.reshape(64, 4, 2, -1), np.repeat(saved[:, None], 4, axis=1)),
        "donor indexing",
    )
    save_queries(store, "direct", np.concatenate(direct))
    save_queries(store, "empty", np.concatenate(empty))
    store.seal("A-splices", {"trace": trace, "donors": pin, "self_patch": True})


def replay(store, table, answers, targets, oracle_arms, save):
    proto = store.read("prototypes")
    centroids = m.calibrate(proto["vectors"], proto["labels"])
    saved = store.read("centroids")
    require(all(np.array_equal(v, saved[k]) for k, v in centroids.items()), "centroid drift")
    arms = {"oracle": oracle_arms["direct"]}
    for kind in ("text", "direct", "empty"):
        q = store.read("query-" + kind)
        sim, addr = m.decode(q["vectors"], **centroids)
        require(
            np.array_equal(sim, q["sim"]) and np.array_equal(addr, q["address"]), "decoder drift"
        )
        incoming = sim[:, 0].reshape(64, 4, 2, 4)
        require((incoming == incoming[:, :1]).all(), "rule leaked into slot")
        for name, pred in m.routes(q, table).items():
            d = m.evaluate(pred, answers, targets, **table)
            if name == "slot":
                require(d["correct"].mean() == 0.25, "pre-key accuracy")
            if name == "clamp":
                require((d["top"][..., 0, :] == d["top"][..., 1, :]).all(), "clamp changed")
            if name == "swap":
                require((d["selected"] == d["expected"][..., ::-1]).all(), "forced swap")
            key = kind + name
            artifact = "routes-" + key
            if save:
                store.save(artifact, **d)
            else:
                disk = store.read(artifact)
                require(all(np.array_equal(v, disk[k]) for k, v in d.items()), "route drift")
            arms[key] = d
    pred = arms["direct28"]["pred"]
    confusion = np.bincount((4 * table["gold"] + pred).ravel(), minlength=16).reshape(4, 4)
    return dict(
        **m.bounds(arms),
        confusion=confusion.tolist(),
        routes={k: m.summarize(v) for k, v in arms.items()},
        erased=m.summarize(oracle_arms["empty"]),
    )


@torch.no_grad()
def run(model, p, store):
    sources = [s for f in p["families"] for s in f["sources"]]
    dest = [s for f in p["families"] for s in f["dest"]]
    targets = np.array([s["gold"] for s in dest]).reshape(64, 4, 2)
    store.save("schedule", **m.schedule(p))
    table = store.read("schedule")
    m.audit_schedule(p, **table)
    text(model, p, store, sources, dest)
    gate = store.seal("text", text_gate(p, store, sources, dest, targets))
    result = {"screen": "B", "text": gate, "interpretation": "INCONCLUSIVE", "routing_run": False}
    if not gate["pass_B"]:
        return result
    destination(model, p, store, dest)
    report, arms = oracle(store, p, dest, targets, table)
    for k, d in arms.items():
        store.save("oracle-" + k, **d)
    result["oracle"] = store.seal("oracle", report)
    if not (gate["pass_A"] and report["passed"]):
        return result
    source_pass(model, p, store, sources)
    answers = load_b(store, p, dest, "direct")
    routes = replay(store, table, answers, targets, arms, True)
    require(routes == replay(store, table, answers, targets, arms, False), "disk recount")
    result.update(routes, routing_run=True)
    return result
