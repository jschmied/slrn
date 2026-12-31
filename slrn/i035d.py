"""I-035d. One dispatcher process per phase. See docs/exp-i035d.md."""

import argparse
import base64
import io
import json
import math
import platform
import resource
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i035o as o
from slrn import orth_validation as val
from slrn.frozen_study import check
from slrn.orth_validation import T1, T2, mv

SMOKE_SEED = 891823
FORMAL_SEED = 891835
TASKS = (T2, T1)
DEPTHS = (1, 16, 64, 256, 512)
WORK = ("fresh", "cold", "warm", "mixed", "unseen")
WARM = ("warm", "mixed", "unseen")
CAP = 256
E_REPORT = o.ROOT / "docs/results/i035e-2026-12-31/study.json"
E_SHA = "5abea6d97aaf54da5bfe097964f5f78ba0d552321a89b963e3b66f8f6b78d97b"
APPROX = ("linear", "linear_quat", "linear_bf16", "linear_fp16")
FAITHFUL = ("structured", "quat")
REF = ("simple", "law", "givens")


def batches(smoke):
    return (1, 4) if smoke else (1, 16, 128)


def keys(x):
    return [v.tobytes() for v in x.astype(np.float32, copy=False)]


def panel(task, rng, n):
    starts = val.starts(task, rng, n)
    fresh = val.draw(task, rng, (n, 512))
    # Keep the first unique fp32 keys, without filtering on model outputs.
    pool = {}
    length = 256
    want = CAP + n * length + n * (length // 4)
    while len(pool) < want:
        block = val.draw(task, rng, (want - len(pool),))
        for key, row in zip(keys(block), block, strict=True):
            pool.setdefault(key, row)
    unique = np.stack(list(pool.values()))
    book = unique[:CAP]
    stream = book[rng.integers(CAP, size=(n, length))]
    mixed = stream.copy()
    # Flatten in path-major order so every path has exactly 25% substitutions.
    mixed[:, 3::4] = unique[CAP : CAP + n * (length // 4)].reshape(n, length // 4, -1)
    return {
        "s": starts,
        "book": book,
        "fresh": fresh,
        "cold": stream,
        "warm": stream,
        "mixed": mixed,
        "unseen": unique[CAP + n * (length // 4) :].reshape(n, length, -1),
        "warmup": val.draw(task, rng, (n, 2)),
    }


def encode(data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode(value):
    with np.load(io.BytesIO(base64.b64decode(value, validate=True)), allow_pickle=False) as archive:
        return dict(archive)


def assemble(m, e):
    a = e.new_zeros((len(e), m.d, m.d))
    a[:, m._triu_r, m._triu_c] = e
    return a - a.transpose(1, 2)


def solve(a):
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    return torch.linalg.solve(eye - a * 0.5, eye + a * 0.5)


def operator(m, x, arm):
    a = assemble(m, m.op_enc(x))
    return solve(a) if arm == "cayley" else torch.linalg.matrix_exp(a)


class Cache:
    """One exact-key namespace per fixed model and device. No state across repeats."""

    def __init__(self, m, task, digest, device, audit=False):
        self.model = m
        self.scope = (task, digest, torch.float32, str(device))
        self.rows = OrderedDict()
        self.seen = set() if audit else None
        self.counts = {
            "hits": 0,
            "compulsory": 0,
            "repeat_misses": 0,
            "evictions": 0,
            "duplicates": 0,
        }
        self.hit = []

    def get(self, x):
        check((x.dtype, str(x.device)) == self.scope[2:], "cache namespace")
        ids = keys(x.detach().cpu().numpy())
        if self.seen is not None:
            self.counts["duplicates"] += len(ids) - len(set(ids))
        # Reserve slots in request order. Pending batch misses are integer references.
        pending = {}
        output = []
        self.hit = []
        for i, k in enumerate(ids):
            if k in self.rows:
                item = self.rows.pop(k)
                self.hit.append(True)
                self.counts["hits"] += 1
            else:
                self.hit.append(False)
                if self.seen is not None:
                    self.counts["repeat_misses" if k in self.seen else "compulsory"] += 1
                    self.seen.add(k)
                item = pending.setdefault(k, i)
                if len(self.rows) == CAP:
                    self.rows.popitem(last=False)
                    self.counts["evictions"] += 1
            self.rows[k] = item
            output.append(item)
        if pending:
            ix = torch.tensor(list(pending.values()), device=x.device)
            q = operator(self.model, x.index_select(0, ix), "exp")
            built = {i: v.clone() for i, v in zip(pending.values(), q.unbind(), strict=True)}
            for k, i in pending.items():
                if self.rows.get(k) is i:
                    self.rows[k] = built[i]
            output = [built[v] if isinstance(v, int) else v for v in output]
        return torch.stack(output)

    def prebuild(self, book):
        self.get(book)
        check(len(self.rows) == CAP, "dictionary collision")
        self.counts = dict.fromkeys(self.counts, 0)

    def memory(self):
        return {
            "entries": len(self.rows),
            "payload_bytes": len(self.rows) * 4 * self.model.d**2,
            "key_bytes": sum(map(len, self.rows)),
            "index_bytes": sys.getsizeof(self.rows),
            "wrapper_bytes": sum(
                sys.getsizeof(k) - len(k) + sys.getsizeof(v) for k, v in self.rows.items()
            ),
        }


def score(task, y, z):
    if task == T1:
        return {"SO2": o.pre.score_so2(y, z)["p95_deg"]}
    return {k: v["p95_deg"] for k, v in o.pre.score_su2_so3(y, z).items()}


def mul(a, b):
    s, x = a[:, :1], a[:, 1:]
    t, y = b[:, :1], b[:, 1:]
    return torch.cat(
        (s * t - (x * y).sum(1, keepdim=True), s * y + t * x + torch.linalg.cross(x, y)), 1
    )


def trig(r2):
    r = r2.sqrt()
    sinc = torch.where(r2 < 1e-6, 1 - r2 / 6 + r2.square() / 120, r.sin() / r.clamp_min(1e-12))
    return r.cos(), sinc


def unit(v):
    c, s = trig(v.square().sum(-1, keepdim=True))
    return torch.cat((c, s * v), -1)


def factors(a, basis):
    return unit((a.flatten(1) @ basis.T * 0.25).reshape(-1, 2, 3))


def closed(pair, basis, eye):
    x = pair[:, :, :1, None] * eye + (pair[:, :, None, 1:] @ basis.view(2, 3, 16)).reshape(
        -1, 2, 4, 4
    )
    return x[:, 0] @ x[:, 1]


def givens(a, eye):
    q = eye.expand_as(a).clone()
    for i in range(4):
        for j in range(i + 1, 4):
            t = a[:, i, j, None]
            x, y = q[:, i].clone(), q[:, j].clone()
            q[:, i] = t.cos() * x + t.sin() * y
            q[:, j] = t.cos() * y - t.sin() * x
    return q


class Pathways:
    def __init__(self, m, task, digest, fit, device):
        self.m, self.task, self.digest, self.device = m, task, digest, device
        self.eye = torch.eye(m.d, device=device)
        self.arms = ["native", "cache", "cayley"]
        if task == T2:
            self.basis = self.fp(np.vstack([o.E_L, o.E_R])).reshape(6, 16)
            self.map = self.fp(fit["packed"])
            self.M = self.fp(fit["M"])
            self.half = {"linear_bf16": self.map.bfloat16(), "linear_fp16": self.map.half()}
            self.arms.extend((*FAITHFUL, *APPROX, *REF))

    def fp(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def cache(self, audit=False):
        return Cache(self.m, self.task, self.digest, self.device, audit)

    def build(self, x, name, cache=None):
        if name == "cache":
            return cache.get(x)
        if name == "law":
            return unit(x * 0.5)
        if name.startswith("linear"):
            k = self.half.get(name, self.map)
            packed = (x.to(k.dtype) @ k).float()
        else:
            packed = self.m.op_enc(x)
        a = assemble(self.m, packed)
        if name == "native":
            return torch.linalg.matrix_exp(a)
        if name == "cayley":
            return solve(a)
        if name == "givens":
            return givens(a, self.eye)
        if name == "simple":
            c, s = trig(a.square().sum((1, 2), keepdim=True) * 0.25)
            return c * self.eye + s * a
        pair = factors(a, self.basis)
        return pair if name.endswith("quat") else closed(pair, self.basis, self.eye)

    def apply(self, q, h, name):
        if name.endswith("quat"):
            return mul(mul(q[:, 0], h), q[:, 1])
        if name == "law":
            return mul(q, h @ self.M) @ self.M.T
        return self.m._cast_state(mv(q, h))


def controls(device):
    # Synthetic operator identities only. No learned-model inputs outside validation.
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)

    eye = tensor(np.eye(4))
    basis = tensor(np.vstack([o.E_L, o.E_R])).reshape(6, 16)
    v = tensor([[0, 0, 0], [1e-10, 0, 0], [np.pi - 1e-8, 0, 0], [0.6, 0, 0], [0, 0.7, 0]])
    a = (v @ basis[:3]).reshape(-1, 4, 4)
    expected = torch.linalg.matrix_exp(a)
    q = unit(v)
    check(float(q[2, 0]) < -0.99999 and float(q[0, 0]) == 1, "antipodal sign")
    check(float((mul(q[3:4], q[4:]) - mul(q[4:], q[3:4])).abs().max()) > 0.1, "commutator")
    errors = {"inverse": float((mul(q, unit(-v)) - eye[0]).abs().max())}
    mixed = a + (0.31 * v.roll(1, 1) @ basis[3:]).reshape(-1, 4, 4)
    for label, b in (
        ("left", a),
        ("mixed", mixed),
        ("reflected", mixed),
    ):
        if label == "reflected":
            change = eye[[1, 0, 2, 3]]
            b = change @ mixed @ change.T
            errors["basis"] = float(
                (torch.linalg.matrix_exp(b) - change @ torch.linalg.matrix_exp(mixed) @ change.T)
                .abs()
                .max()
            )
        pair = factors(b, basis)
        mat = closed(pair, basis, eye)
        ref = torch.linalg.matrix_exp(b)
        errors[label] = float((mat - ref).abs().max())
        for j, h in enumerate(eye):
            direct = mul(mul(pair[:, 0], h.expand(len(v), -1)), pair[:, 1])
            errors[f"{label}_{j}"] = float((direct - ref[:, :, j]).abs().max())
    # The single-radius shortcut must fail on an actual mixed generator.
    c, s = trig(mixed.square().sum((1, 2), keepdim=True) / 4)
    gap = float((c * eye + s * mixed - torch.linalg.matrix_exp(mixed)).abs().max())
    check(gap > 0.01, "mixed negative control")
    check(
        max(errors.values()) < 1e-10 and float((expected[2] + eye).abs().max()) < 1e-6,
        "synthetic algebra",
    )
    return {**errors, "shortcut_mixed_gap": gap}


def gate(task, truth, native, z, name):
    check(np.isfinite(z).all() and np.isfinite(native).all(), "nonfinite decode")
    base = score(task, truth, native)
    actual = score(task, truth, z)
    gap = score(task, native, z)
    bar = 5 if task == T1 else 10
    zero = np.linalg.norm(z, axis=-1) < o.pre.ZERO_VEC_EPS
    prev = np.linalg.norm(native, axis=-1) < o.pre.ZERO_VEC_EPS
    err = float(abs(z - native).max())
    quality = not (zero & ~prev).any() and all(
        (base[k] > bar or v <= bar) and v - base[k] <= 0.1 for k, v in actual.items()
    )
    faithful = max(gap.values()) <= 0.1 and (name != "cache" or err <= 1e-5)
    return {
        "quality": bool(quality),
        "parity": bool(faithful),
        "truth_p95": actual,
        "native_p95": base,
        "vs_native_p95": gap,
        "max_abs": err,
        "bitwise": native.tobytes() == z.tobytes(),
        "zeros": int(zero.sum()),
        "native_zeros": int(prev.sum()),
    }


def distinguish(p, data, b):
    # Same validation operations, antipodal starts. Keep both signs through decode.
    s = p.fp(data["s"][:b])
    ops = p.fp(data["fresh"][:b, :64]).unbind(1)
    result = {}
    for name in p.arms:
        cache = p.cache()
        u, v = p.m.encode_init(s), p.m.encode_init(-s)
        initial = (u - v).norm(dim=1)
        for x in ops:
            q = p.build(x, name, cache)
            u, v = p.apply(q, u, name), p.apply(q, v, name)
        separation = (u - v).norm(dim=1)
        a, c = p.m.decode_state(u), p.m.decode_state(v)
        denom = a.norm(dim=1) * c.norm(dim=1)
        result[name] = {
            "min_initial": float(initial.min()),
            "min_final": float(separation.min()),
            "max_separation_drift": float((initial - separation).abs().max()),
            "max_antipode_cos": float(((a * c).sum(1) / denom.clamp_min(1e-12)).max()),
            "collapsed": int((separation < 1e-7).sum()),
        }
    return result


def audit(p, data, work, b, full):
    n = len(data["s"]) if full else b
    x = data[work][:n]
    s = data["s"][:n]
    truth = val.truth(p.task, s, x)
    cache = p.cache(True)
    if work in WARM:
        cache.prebuild(p.fp(data["book"]))
    ds = [d for d in DEPTHS if d <= x.shape[1]]
    paths = {d: {k: [] for k in p.arms} for d in ds}
    maxima = {}

    def track(name, x):
        maxima[name] = torch.maximum(maxima.get(name, x.new_zeros(())), x.abs().amax())

    for i in range(0, n, b):
        h = p.m.encode_init(p.fp(s[i : i + b]))
        state = dict.fromkeys(p.arms, h)
        for j, op in enumerate(p.fp(x[i : i + b]).unbind(1), 1):
            a = assemble(p.m, p.m.op_enc(op))
            q = torch.linalg.matrix_exp(a)
            track("skew", a + a.mT)
            track(
                "instrument",
                p.m.step_state(state["native"], op) - p.apply(q, state["native"], "native"),
            )
            state["native"] = p.apply(q, state["native"], "native")
            for name in p.arms[1:]:
                mat = p.build(op, name, cache)
                state[name] = p.apply(mat, state[name], name)
                if name == "law" or name.endswith("quat"):
                    track(name + "_unit", mat.norm(dim=-1) - 1)
                    continue
                track(name + "_orth", mat.mT @ mat - p.eye)
                track(name + "_gap", q - mat)
                if name == "cayley":
                    track("solve", (p.eye - a * 0.5) @ mat - (p.eye + a * 0.5))
                if name == "cache":
                    flags = torch.tensor(cache.hit, device=p.device)[:, None, None]
                    for label, mask in (("hit", flags), ("miss", ~flags)):
                        track(label, (q - mat) * mask)
            if j in ds:
                for name, h in state.items():
                    paths[j][name].append(p.m.decode_state(h))
    stats = {k: float(v) for k, v in maxima.items()}
    check(
        all(map(math.isfinite, stats.values()))
        and stats["instrument"] == stats["skew"] == 0
        and stats["solve"] <= 1e-4,
        "native/solve audit",
    )
    counts = cache.counts
    check(
        counts["hits"] + counts["compulsory"] + counts["repeat_misses"] == n * x.shape[1],
        "cache accounting",
    )
    if work == "warm":
        check(counts["hits"] == n * x.shape[1], "prebuilt miss")
    if work == "unseen":
        check(not counts["hits"], "unexpected repeat")
    rows = {}
    eligible = {k: True for k in p.arms}
    for d in ds:
        z = {k: torch.cat(v).double().cpu().numpy() for k, v in paths[d].items()}
        rows[str(d)] = {}
        for name in p.arms[1:]:
            g = gate(p.task, truth[d], z["native"], z[name], name)
            rows[str(d)][name] = g
            if d <= 256:
                ok = g["quality"] and (name not in (*FAITHFUL, "cache") or g["parity"])
                if name == "cache":
                    ok = ok and max(stats["hit"], stats["miss"]) <= 1e-5
                if name == "structured":
                    ok = ok and stats["structured_gap"] <= 1e-5
                ok = ok and max(stats.get(name + "_unit", 0), stats.get(name + "_orth", 0)) <= 1e-4
                eligible[name] = eligible[name] and ok
    separation = distinguish(p, data, b) if work == "fresh" and p.task == T2 else {}
    for name, metrics in separation.items():
        if metrics["collapsed"] > separation["native"]["collapsed"]:
            eligible[name] = False
    return {
        "distinguishability": separation,
        "metrics": rows,
        "pass": eligible,
        "maxima": stats,
        "counts": cache.counts,
        "memory": cache.memory(),
        "paths": n,
    }


def clocked(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = time.perf_counter()
    a.record()
    result = fn()
    b.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - start) * 1e3
    return {
        "wall_ms": wall,
        "event_ms": a.elapsed_time(b),
        "initial_bytes": initial,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(),
        "extra_bytes": torch.cuda.max_memory_allocated() - initial,
    }, result


def trace(p, s, ops, name, cache):
    h = p.m.encode_init(s)
    for x in ops:
        if name == "native":
            h = p.m.step_state(h, x)
        else:
            h = p.apply(p.build(x, name, cache), h, name)
    return p.m.decode_state(h)


def profile(p, s, x):
    record = torch.profiler.record_function

    def sections():
        with record("D.encode"):
            h = p.m.encode_init(s)
        with record("D.op_enc"):
            v = p.m.op_enc(x)
        with record("D.assemble"):
            a = assemble(p.m, v)
        with record("D.expm"):
            q = torch.linalg.matrix_exp(a)
        with record("D.update"):
            h = p.m._cast_state(mv(q, h))
        with record("D.decode"):
            return p.m.decode_state(h)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        profile_memory=True,
        with_flops=True,
        record_shapes=True,
    ) as prof:
        z = sections()
        torch.cuda.synchronize()
    check(torch.equal(z, trace(p, s, [x], "native", None)), "profile parity")
    rows = {}
    for ev in prof.key_averages():
        if ev.key.startswith("D.") or any(
            k in ev.key.lower() for k in ("launch", "synchronize", "malloc", "memcpy", "free")
        ):
            rows[ev.key] = {
                "count": ev.count,
                "cpu_us": ev.cpu_time_total,
                "device_us": ev.device_time_total,
                "device_bytes": ev.device_memory_usage,
                "cpu_bytes": ev.cpu_memory_usage,
            }
    check(
        all("D." + k in rows for k in ("encode", "decode", "assemble", "op_enc", "update", "expm")),
        "incomplete profile",
    )
    check(
        any("launch" in k.lower() for k in rows) and any(x["device_us"] > 0 for x in rows.values()),
        "missing CUDA profile",
    )
    return {
        "events": rows,
        "observed_flops": sum(ev.flops or 0 for ev in prof.key_averages()),
        "kernel_events": sum(
            ev.device_type == torch.autograd.DeviceType.CUDA for ev in prof.events()
        ),
    }


def summarize(native, arm, prebuild, idx):
    base = np.array([v["wall_ms"] for v in native])
    wall = np.array([v["wall_ms"] for v in arm])
    build = np.array([v["wall_ms"] for v in prebuild]) if prebuild else np.zeros_like(wall)
    delta = base - wall
    saving = float(np.median(delta))
    total = wall + build
    ci = np.quantile(np.median((base - total)[idx], axis=1), [0.025, 0.975])
    return {
        "median_ms": float(np.median(wall)),
        "p95_ms": float(np.quantile(wall, 0.95)),
        "speedup": float(np.median(base / wall)),
        "median_inclusive_ms": float(np.median(total)),
        "paired_saving_ms_ci95": ci.tolist(),
        "break_even_calls": math.floor(float(np.median(build)) / saving) + 1
        if saving > 0 and prebuild
        else None,
        "positive": bool(ci[0] > 0),
    }


def timed(p, data, work, b, eligible, smoke):
    s = p.fp(data["s"][:b])
    ops = p.fp(data[work][:b, :64]).unbind(1)
    warmup = p.fp(data["warmup"][:b]).unbind(1)
    book = p.fp(data["book"])
    check(len(ops) == 64, "timing trace length")
    names = [k for k in p.arms if eligible[k] and k not in (*REF, "cayley")]
    check("native" in names, "no baseline")
    first = {}
    cold = {}
    for name in names:
        first[name], _ = clocked(lambda name=name: trace(p, s, warmup, name, p.cache()))
        cold[name], _ = clocked(lambda name=name: trace(p, s, ops, name, p.cache()))
    repeats = 2 if smoke else 30
    idx = np.random.default_rng(42).integers(repeats, size=(2000, repeats))
    samples = {name: [] for name in names}
    prebuild = []
    for i in range(repeats):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            cache = p.cache()
            if name == "cache" and work in WARM:
                elapsed, _ = clocked(lambda cache=cache: cache.prebuild(book))
                prebuild.append(elapsed)
            elapsed, y = clocked(lambda name=name, cache=cache: trace(p, s, ops, name, cache))
            check(torch.isfinite(y).all(), "timing decode")
            if name == "cache":
                elapsed.update(hits=cache.counts["hits"], memory=cache.memory())
            samples[name].append(elapsed)
    result = {}
    for name, rows in samples.items():
        stats = summarize(samples["native"], rows, prebuild if name == "cache" else [], idx)
        stats.update(
            ops_per_sec=64000 * b / stats["median_ms"],
            samples=rows,
            warmup=first[name],
            first_empty=cold[name],
        )
        if name == "cache" and work == "warm" and stats["break_even_calls"] is not None:
            n = stats["break_even_calls"]
            if n <= 64:

                def repeat(arm, n=n):
                    c = p.cache()
                    if arm == "cache":
                        c.prebuild(book)
                    for _ in range(n):
                        trace(p, s, ops, arm, c)

                stats["break_even_check"] = {
                    k: clocked(lambda k=k: repeat(k))[0] for k in ("native", "cache")
                }
            else:
                stats["break_even_check"] = "above 64-call measurement budget"
        if work == "fresh":
            h = p.m.encode_init(s)

            def isolate(name=name, h=h):
                cache = p.cache()
                for x in ops:
                    q = p.build(x, name, cache)
                    h = p.apply(q, h, name)

            stats["operator_and_update"] = clocked(isolate)[0]
        if name == "cache" and work != "warm":
            stats["break_even_calls"] = None
        result[name] = stats
    return {"results": result, "prebuild": prebuild}


def provenance():
    check(fs.sha(E_REPORT) == E_SHA, "I-035e digest")
    r = json.loads(E_REPORT.read_text())
    models, pins = val.pinned(TASKS)
    check(
        r["complete"] and r["mode"] == "formal" and r["pins"][T2] == pins[T2], "I-035e checkpoints"
    )
    pins.update(
        extraction=E_SHA,
        models=fs.sha(o.mod.__file__),
        preflight=fs.sha(o.pre.__file__),
        runner=fs.sha(__file__),
        helper=fs.sha(fs.__file__),
    )
    return models, pins, r["models"]


def setup(smoke, cpu):
    check(not cpu or smoke, "CPU is smoke only")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if cpu:
        return "cpu"
    check(
        torch.cuda.is_available()
        and torch.cuda.get_device_name() == "NVIDIA GB10"
        and torch.cuda.is_bf16_supported(),
        "requires GB10",
    )
    torch.cuda.reset_peak_memory_stats()
    return str(torch.device("cuda", torch.cuda.current_device()))


def identity(pins, device):
    return {
        "pins": pins,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device != "cpu" else "cpu",
    }


def validate(path, digest, signature, smoke):
    check(path and digest and fs.sha(path) == digest, "accuracy SHA-256")
    r = json.loads(path.read_text())
    check(
        r["study"] == "I-035d"
        and r["phase"] == "accuracy"
        and r["complete"]
        and r["passed"]
        and r["identity"] == signature
        and r["mode"] == ("smoke" if smoke else "formal")
        and r["seed"] == (SMOKE_SEED if smoke else FORMAL_SEED),
        "accuracy receipt",
    )
    return r


@torch.inference_mode()
def run(
    out, phase, smoke=False, exposure_log=None, accuracy=None, accuracy_sha256=None, cpu_smoke=False
):
    check(not out.exists() and not out.is_symlink() and out.parent.is_dir(), "new output required")
    start = time.perf_counter()
    device = setup(smoke, cpu_smoke)
    models, pins, extracted = provenance()
    signature = identity(pins, device)
    checks = controls(device)
    print(
        "estimated peak 4 GB device, 4 GB host, single process, recheck with GB10 smoke", flush=True
    )
    if phase == "accuracy":
        check(not accuracy and not accuracy_sha256, "unexpected accuracy arguments")
        report = fs.start(
            out,
            smoke,
            exposure_log,
            study="I-035d",
            source=__file__,
            smoke_seed=SMOKE_SEED,
            formal_seed=FORMAL_SEED,
        )
        rng = np.random.default_rng(report["seed"])
        panels = {task: panel(task, rng, 4 if smoke else 512) for task in TASKS}
        report["panels"] = {k: encode(v) for k, v in panels.items()}
        fs.save(out, report)
        receipt = None
    else:
        check(
            phase == "timing" and not cpu_smoke and exposure_log is None,
            "timing uses only a GPU accuracy receipt",
        )
        receipt = validate(accuracy, accuracy_sha256, signature, smoke)
        panels = {task: decode(receipt["panels"][task]) for task in TASKS}
        report = {k: receipt[k] for k in ("study", "seed", "mode", "source_sha256")}
        report.update(complete=False, accuracy_sha256=accuracy_sha256)
        out.touch(exist_ok=False)
    report.update(
        identity=signature, controls=checks, phase=phase, cells={}, passed=True, profiles={}
    )
    fs.save(out, report)
    for task in TASKS:
        data = panels[task]
        for k, x in data.items():
            if k != "s":
                val.valid(task, x)
        for sd, m in models[task].items():
            if smoke and sd != min(models[task]):
                continue
            fit = extracted[str(sd)]["fit"] if task == T2 else None
            p = Pathways(m.eval().to(device), task, pins[task][str(sd)], fit, device)
            for b in batches(smoke):
                tag = f"{task}/{sd}/{b}"
                if receipt:
                    report["profiles"][tag] = profile(
                        p, p.fp(data["s"][:b]), p.fp(data["fresh"][:b, 0])
                    )
                for work in WORK:
                    key = tag + "/" + work
                    if receipt is None:
                        cell = audit(p, data, work, b, b == max(batches(smoke)))
                        if b != max(batches(smoke)):
                            check(cell["paths"] == b, "trace")
                    else:
                        full = receipt["cells"][f"{task}/{sd}/{max(batches(smoke))}/{work}"]["pass"]
                        local = receipt["cells"][key]["pass"]
                        allowed = {name: full[name] and local[name] for name in p.arms}
                        cell = timed(p, data, work, b, allowed, smoke)
                    report["cells"][key] = cell
            m.cpu()
            print(task, sd, round(time.perf_counter() - start, 2), "s", flush=True)
            fs.save(out, report)
    if receipt is None:
        # Only the faithful two-factor MLP implementations can open the T2 timing screen.
        report["passed"] = all(
            all(v["pass"][name] for name in FAITHFUL)
            for key, v in report["cells"].items()
            if key.startswith(T2 + "/")
        )
    check(
        signature == identity(pins, device) and fs.sha(__file__) == report["source_sha256"],
        "source drift",
    )
    report.update(
        complete=True,
        seconds=time.perf_counter() - start,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_device_bytes=max(
            [torch.cuda.max_memory_allocated() if device != "cpu" else 0]
            + [
                v["peak_bytes"]
                for cell in report["cells"].values()
                for arm in cell.get("results", {}).values()
                for v in arm["samples"]
            ]
        ),
    )
    fs.save(out, report)
    print(
        "sha256",
        fs.sha(out),
        "peak device bytes",
        report["peak_device_bytes"],
        "peak RSS",
        report["peak_rss"],
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["accuracy", "timing"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accuracy", type=Path)
    parser.add_argument("--accuracy-sha256")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--exposure-log", type=Path)
    if not run(**vars(parser.parse_args()))["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
