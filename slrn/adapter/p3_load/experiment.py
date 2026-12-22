"""One shared cache at a time. No fit, model selection or held-out splits."""

import time

import numpy as np
import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import PanelBridge
from ..h2_assignment.capture import Panel, rename
from ..h2_interference.experiment import arrays
from ..h2_interference.reads import replace_row
from ..h2_sensitivity.sensitivity import write
from ..lm_ranks.capture import store
from ..lm_read.experiment import frozen, load_projection
from ..p3_kv.capture import score
from ..p3_kv.reads import kv, lookup, queries, ridge, states
from ..selection.probes import oracle
from ..site_scale.capture import at_head, replay
from ..stage0 import save, sha
from .evidence import archive, join
from .inputs import LOADS, metadata
from .memory import describe, features, matrix, policies, search
from .metrics import decision, recount
from .protocol import STUDY


def addresses(bank, shared, beta):
    keys = bank.keys
    n = keys.size(1)
    target = torch.as_tensor(shared["target"], device=keys.device)
    q, runner = queries(keys, bank.query)
    data = {"runner": runner, **{mode + "/query": x for mode, x in q.items()}}
    lookup_table = {}
    for small in [False, True] if n > 64 else [False]:
        for p in policies(n, small):
            i = p.indices(n, shared["index"], keys.device)
            k = p.store(keys, i)
            data[p.name + "/index"] = i
            weights = {}
            for mode in ["clean"] if small else q:
                w = weights[mode] = search(k, q[mode], beta)
                stats = describe(i, w["own"], target)
                data[p.name + "/retained"] = stats.pop("retained")
                dots = q[mode] @ k.float().mT
                top = dots.topk(2).values
                stats["margin"] = top[..., 0] - top[..., 1]
                stats["donor_index"] = w["donor"]["hard"]
                data.update({p.name + "/" + mode + "/" + key: v for key, v in stats.items()})
            lookup_table[p] = (small, i, k, weights)
    return q, lookup_table, arrays(data)


def values_for(bank, head, mean, shared):
    rows = {k: head.value(x.float()) - mean for k, x in bank.values.items()}
    edit = shared["target"][np.arange(len(shared["change"])), shared["change"]]
    e = torch.as_tensor(edit, device=bank.keys.device)
    rows["row"] = replace_row(rows["original"], rows["edited"], e)
    return rows, states(bank.keys, rows)


def evaluate(ctx, arm, bridge, bank, rows, state, q, table, geometry, off, root, files):
    records = {"off": off}
    sizes = {"T": matrix(state["original"])[0].nbytes}
    errors = {}
    target = torch.as_tensor(ctx.shared["target"], device=bank.keys.device)

    def record(key, signals):
        name = arm + "-" + key
        raw = (
            score(ctx, name, bridge, signals)
            if isinstance(signals, dict)
            else ctx.score(name, "original", bridge, signals)
        )
        records[key] = archive(root, name, raw, ctx.shared, files)
        return raw

    reset = ctx.score(arm, "zero", bridge, bank.query @ torch.zeros_like(state["original"]))
    replay(rename(reset, "off"), ctx.shared)
    dd = record("DD", oracle(rows["original"], target))
    for mode, x in q.items():
        signals, errors[mode] = ridge(bank.keys, x, rows, state)
        record("T-" + mode, signals)
    if arm == "COMMON" and bank.keys.size(1) > 64:
        t = matrix(state["original"], True)
        sizes["T16"] = t[0].nbytes
        record("T16-clean", bank.query @ t.float())
    for p, (small, i, k, weights) in table.items():
        if small and arm != "COMMON":
            continue
        payload = {
            side: p.store(v, i) for side, v in rows.items() if not small or side == "original"
        }
        sizes[p.name] = p.payload(k, payload["original"])
        decoded = {side: v.float() for side, v in payload.items()}
        for mode, w in weights.items():
            for kind in ("hard", "soft"):
                key = p.name + "-" + kind + "-" + mode
                signal = (
                    kv(kind, w["own"][kind], decoded["original"])
                    if small
                    else lookup(kind, w, decoded)
                )
                actual = record(key, signal)
                if key == "all32-hard-clean":
                    same = geometry["all32/clean/selected"] == ctx.shared["target"]
                    replay({j: actual[j][same] for j in dd}, {j: v[same] for j, v in dd.items()})
    return join(records, ctx.shared["index"]), sizes, errors


def write_probe(keys, rows, state, table, arm, log):
    """Measure one original history batch after projection, including output storage."""
    device = keys.device
    if device.type != "cuda":
        return {}
    n = keys.size(1)

    def measure(name, fn, *args):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        result, seconds = log.measure("write_probe", fn, *args, arm=arm, facts=n, policy=name)
        return result, {
            "peak": peaks(device),
            "seconds": seconds,
            "increment_bytes": torch.cuda.max_memory_allocated(device) - before,
        }

    stats = {}
    t, stats["T"] = measure("T", write, keys, rows)
    require(torch.equal(t, state), "ridge write drift")
    del t

    def pack_pair(p, index):
        return p.store(keys, index), p.store(rows, index)

    for p, (small, index, k, _) in table.items():
        if small:
            continue
        pair, stats[p.name] = measure(p.name, pack_pair, p, index)
        require(torch.equal(pair[0], k), "key packing drift")
        p.payload(*pair)
        del pair
    return stats


def cache_load(model, probes, plans, n, log):
    cases, writers, _ = plans[n]
    bank, _ = log.measure("cache", features, model, probes["address"], cases, writers, log, facts=n)
    questions, _ = log.measure("prefix", at_head, model, bank.questions, facts=n)
    return bank, questions


def shard(model, heads, bridges, probes, values, cases, cache, beta, folder, log):
    bank, questions = cache
    root = folder / "raw"
    root.mkdir(parents=True)
    shared = metadata(cases, values)
    n = bank.keys.size(1)
    ctx = Panel(model, questions, cases, values, folder, log, shared, {}, [])
    raw = ctx.score("shared", "off")
    shared.update(raw)
    files = {}
    off = archive(root, "off", rename(raw, "original"), shared, files)

    def keep(name, data):
        ctx.files.append(name + ".npz")
        return store(folder / ctx.files[-1], data)

    shared = keep("shared", shared)
    (q, table, geometry), _ = log.measure("addresses", addresses, bank, shared, beta, facts=n)
    geometry = keep("address", {"index": shared["index"], **geometry})

    def evidence(name, data):
        path = root / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, index=shared["index"], **arrays(data))
        files[path.name] = sha(path)

    evidence("keys", {"C": bank.keys})
    results, checks = {}, {}
    high = peaks(model.device)

    def update_peak():
        for key, value in peaks(model.device).items():
            high[key] = max(value, high[key])

    for a in ARMS:
        (rows, state), elapsed = log.measure(
            "write", values_for, bank, heads[a], probes[a]["v_mean"], shared, arm=a, facts=n
        )
        evidence(a + "-rows", {k: v for k, v in rows.items() if k != "row"})
        update_peak()
        probe = write_probe(bank.keys, rows["original"], state["original"], table, a, log)
        for stats in probe.values():
            for k, v in stats.pop("peak").items():
                high[k] = max(high[k], v)
        scores, sizes, errors = evaluate(
            ctx, a, bridges[a], bank, rows, state, q, table, geometry, off, root, files
        )
        scores = keep(a, scores)
        checks[a] = {
            "write_probe": probe,
            "bytes": sizes,
            "expansion": errors,
            "projection_and_solve_s": elapsed,
        }
        results[a], _ = log.measure(
            "recount", recount, n, a, shared, geometry, scores, arm=a, facts=n
        )
    update_peak()
    expected = 7 + 45 * (5 if n <= 64 else 9) + (9 if n > 64 else 0)
    require(ctx.passes == expected and len(ctx.files) == 5, "incomplete load")
    return {
        "results": results,
        "checks": checks,
        "passes": ctx.passes,
        "facts": n,
        "cache_bytes": bank.nbytes(),
        "peak": high,
        "files": {k: sha(folder / k) for k in ctx.files},
        "raw": files,
        "raw_bytes": sum((root / k).stat().st_size for k in files),
    }


@torch.no_grad()
def generate(model, heads, probes, plans, values, out, log, site, prior):
    bridges = {}
    for a in ARMS:
        b = load_projection(site, a + "-H2", PanelBridge(model, "linear"))
        b.scale = prior["checks"][a]["scale"]
        bridges[a] = b
    modules = heads | {a + "-H2": b for a, b in bridges.items()}
    start = frozen(model, modules, probes)
    largest = max(LOADS)
    require(
        max(p[2]["max_context"] for p in plans.values()) <= model.config.max_position_embeddings,
        "context limit",
    )
    # Reuse the full longest-load cache. No development scores before preflight.
    cache, elapsed = log.measure("preflight", cache_load, model, probes, plans, largest, log)
    bank = cache[0]
    require(
        bank.keys.size(1) == largest and torch.isfinite(bank.keys).all().item(), "preflight keys"
    )
    width = bank.keys.size(-1)
    if model.device.type == "cuda":
        require(
            width == 128
            and model.config.hidden_size == 1536
            and all(head.value.out_features == 128 for head in heads.values()),
            "state width",
        )
    preflight = {
        "facts": largest,
        "seconds": elapsed,
        "peak": peaks(model.device),
        "cache_bytes": bank.nbytes(),
        "max_context": plans[largest][2]["max_context"],
    }
    del bank
    save(out / "preflight.json", preflight)
    begun = time.monotonic()
    grid, files, passes, raw_bytes = {}, {}, 0, 0
    for n in reversed(LOADS):
        if n != largest:
            if model.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(model.device)
            cache = cache_load(model, probes, plans, n, log)
        result, _ = log.measure(
            "shard",
            shard,
            model,
            heads,
            bridges,
            probes,
            values,
            plans[n][0],
            cache,
            prior["temperature"]["beta"],
            out / str(n),
            log,
            facts=n,
        )
        del cache
        require(frozen(model, modules, probes) == start, "frozen tensor drift")
        save(out / str(n) / "report.json", result)
        files[str(n) + "/report.json"] = sha(out / str(n) / "report.json")
        grid[n] = result["results"]["COMMON"]["primary"]
        passes += result["passes"]
        raw_bytes += result["raw_bytes"]
        require(time.monotonic() - begun < STUDY, "study deadline exceeded")
    require(passes == 1538, "missing scores")
    return {
        "files": files,
        "primary": grid,
        "positive_loads": decision(grid),
        "dev_passes": passes,
        "raw_bytes": raw_bytes,
        "study_s": time.monotonic() - begun,
        "preflight_sha256": sha(out / "preflight.json"),
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "train_passes": 0,
        "updates": 0,
        "frozen": True,
    }
