"""C. Compile verified finite generators to an I-032 frozen operation cartridge."""

# isort: off
from . import reset_cpu as cpu
from .reset_cpu import fs

import argparse
import hashlib
import io
import time
from itertools import product
from pathlib import Path
import numpy as np
import torch

from data import e1
from . import (
    ec2,
    ec4,
    routing,
    reset_as4 as e0,
    reset_generator_check as ck,
    reset_generators as models,
)
from .reset_generators import DOMAIN, require

PIN = "10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d"
LIMIT = 720
WORDS = tuple(w for d in range(8) for w in product((0, 1), repeat=d))
PROGRAMS = tuple(product(range(2), DOMAIN, WORDS))


def load_core(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PIN, "checkpoint digest")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        core = ec4.EC4CayleyCore(forced_start=True, tied_recurrence=True, keep_query_proj=False)
    core.load_state_dict(state, strict=True)
    core.requires_grad_(False).eval()
    require(sum(p.numel() for p in core.parameters()) == 220, "core")
    return core


def fingerprint(core):
    return fs.digest(*(v.detach().numpy() for v in core.state_dict().values()))


def acquire(rows):
    t = time.perf_counter_ns()
    complete = sorted(ck.completions(rows, "direct"))
    direct_ns = time.perf_counter_ns() - t
    record = {"observed": rows, "count": len(complete), "direct_ns": direct_ns}
    if len(complete) == 1:
        record["direct"] = complete[0]
    if len(complete) != 1:
        require(len(complete) > 1, "inconsistent")
        return None, dict(record, status="ambiguous", witnesses=complete[:2])
    t = time.perf_counter_ns()
    found, _ = models.fit(rows, "both")
    if not found:
        return None, dict(record, status="unsupported", fit_ns=time.perf_counter_ns() - t)
    require(set(found) == set(complete), "unrestricted check")
    (pair,) = complete
    wire = models.pack("both", found[pair])
    step = e0.validate(wire, "both", pair)
    decoded = tuple(tuple(step(a, x) for x in DOMAIN) for a in range(2))
    require(decoded == pair, "export")
    return decoded, dict(
        record, status="verified", wire=wire.hex(), fit_ns=time.perf_counter_ns() - t
    )


def cartridge(pair, other):
    # Three fixed XOR controls set any initial state from the forced zero slot.
    rows = pair + other + tuple(tuple(x ^ i for x in DOMAIN) for i in (1, 2, 4, 0))
    table = torch.tensor(rows, dtype=torch.int64).T
    keys = torch.tensor(np.eye(ec2.OP_WIDTH, dtype=np.float32)[:8])[None]
    values = torch.cat(
        (torch.nn.functional.one_hot(table, 8).float(), (table % 2).float().unsqueeze(-1)), 2
    )
    bank, _, _ = ec2.store_op_cartridge(keys, values[None], "slot-factored")
    return bank


def patch(bank, rows):
    # All ambiguity and schema checks precede mutation.
    if rows is None:
        return False
    require(len(rows) == 2 and all(tuple(sorted(row)) == DOMAIN for row in rows), "patch")
    table = torch.tensor(rows[1], dtype=torch.int64)
    values = torch.cat(
        (torch.nn.functional.one_hot(table, 8).float(), (table % 2).float()[:, None]), 1
    )
    require(torch.equal(bank[2][0, :, 0, :8].argmax(1), torch.tensor(rows[0])), "changed A")
    bank[2][0, :, 1, :].copy_(values)
    return True


def layout():
    # Fixed chain addresses. The query contains the start and word only.
    width = 10
    keys = torch.eye(e1.WIDTH)[:width]
    targets = keys[torch.arange(1, width + 1).clamp(max=width - 1)]
    codes = []
    lengths = []
    for group, x, word in PROGRAMS:
        prefix = [4 + i if x & (1 << i) else 7 for i in range(3)]
        codes.append(prefix + [2 * group + a for a in word] + [7] * (7 - len(word)))
        lengths.append(3 + len(word))
    n = len(codes)
    lengths = torch.tensor(lengths)
    stop = (torch.arange(width)[None, :] >= lengths[:, None] - 1).float()
    instructions = torch.eye(ec2.OP_WIDTH)[torch.tensor(codes)]
    payload = torch.cat(
        (targets.expand(n, -1, -1), targets.expand(n, -1, -1), instructions, stop[:, :, None]), 2
    )
    return keys, payload, lengths


def execute(core, bank, program):
    keys, payload, lengths = program
    result = []
    for i, chunk in enumerate(payload.split(512)):
        n = len(chunk)
        span = slice(512 * i, 512 * i + n)
        ops = (bank[0], bank[1].expand(n, -1, -1), bank[2].expand(n, -1, -1, -1), {})
        graph = (keys.expand(n, -1, -1), chunk, None)
        trace = core(graph, ops, keys[0].expand(n, -1))
        active = torch.arange(10)[None, :] < lengths[span, None]
        halts = trace.raw_halt_logits[:, :10] >= 0
        terminal = torch.arange(10)[None, :] == lengths[span, None] - 1
        require(bool(((halts == terminal) | ~active).all()), "halt")
        require(bool(((trace.address[:, :10] == torch.arange(10)) | ~active).all()), "address")
        labels = routing.unique(trace.raw_logits[:, :10])
        require(bool(((labels >= 0) | ~active).all()), "tied output")
        result.append(labels[torch.arange(n), lengths[span] - 1])
    return torch.cat(result).tolist()


def direct(pairs):
    out = []
    for group, start, word in PROGRAMS:
        y = start
        for a in word:
            y = pairs[group][a][y]
        out.append(y)
    return out


def witnesses(outputs):
    require(len(outputs) == len(PROGRAMS), "answer count")
    goals = [[[None] * 8 for _ in DOMAIN] for _ in range(2)]
    for (group, x, word), y in zip(PROGRAMS, outputs, strict=True):
        if goals[group][x][y] is None:
            goals[group][x][y] = word
    return goals


def verify(goals, pairs):
    missing = 0
    for paths, pair in zip(goals, pairs, strict=True):
        distances = ck.distances(pair)
        for x, y in product(DOMAIN, repeat=2):
            word = paths[x][y]
            if word is None:
                require(distances[x][y] == 99, "false impossibility")
                missing += 1
                continue
            end = x
            for a in word:
                require(a in (0, 1), "action")
                end = pair[a][end]
            require(end == y and len(word) == distances[x][y], "witness")
    return missing


def snapshot(bank):
    return fs.digest(bank[1].numpy(), bank[2].numpy())


def stage(core, bank, program, pairs):
    t = time.perf_counter_ns()
    answers = execute(core, bank, program)
    goals = witnesses(answers)
    native_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    baseline = direct(pairs)
    direct_goals = witnesses(baseline)
    direct_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    require(answers == baseline and goals == direct_goals, "direct mismatch")
    missing = verify(goals, pairs)
    return answers, {
        "memory": snapshot(bank),
        "answers": e0.digest(bytes(answers)),
        "goals": goals,
        "missing": missing,
        "native_ns": native_ns,
        "direct_ns": direct_ns,
        "verify_ns": time.perf_counter_ns() - t,
    }


def panel(core, g, program):
    worlds = e0.worlds(g)
    names = ("commuting", "dihedral", "two_orbits")
    info = {}
    rules = []
    for name in names:
        pair, info[name] = acquire(e0.prefix(worlds[name], 7))
        require(pair is not None, "missing record")
        rules.append(pair)
    direct_old, direct_new, direct_other = (info[n]["direct"] for n in names)
    require(all(info[n]["direct"] == worlds[n] for n in names), "source check")
    old, new, other = rules
    require(old[0] == new[0] and old[1] != new[1], "edit scope")
    t = time.perf_counter_ns()
    bank = cartridge(old, other)
    build_ns = time.perf_counter_ns() - t
    base = bank[2].clone()
    outputs, first = stage(core, bank, program, (direct_old, direct_other))
    for key, label, n, status in (
        ("twin", "impostor", 6, "ambiguous"),
        ("outside", "outside", 7, "unsupported"),
    ):
        rejected, info[key] = acquire(e0.prefix(worlds[label], n))
        require(info[key]["status"] == status and not patch(bank, rejected), "refusal")
        require(first["memory"] == snapshot(bank), "refused write")
    t = time.perf_counter_ns()
    require(patch(bank, new), "edit")
    edit_ns = time.perf_counter_ns() - t
    changed = (
        torch.any(bank[2].view(torch.int32) != base.view(torch.int32), dim=3)[0].nonzero().tolist()
    )
    require(changed == [[x, 1] for x in DOMAIN if old[1][x] != new[1][x]], "unrelated write")
    revised, middle = stage(core, bank, program, (direct_new, direct_other))
    half = len(outputs) // 2
    require(outputs[half:] == revised[half:] and outputs[:half] != revised[:half], "retention")
    t = time.perf_counter_ns()
    require(patch(bank, old), "restore")
    restore_ns = time.perf_counter_ns() - t
    restored, last = stage(core, bank, program, (direct_old, direct_other))
    require(first["memory"] == last["memory"] and restored == outputs, "round trip")
    return {
        "gauge": g,
        "records": info,
        "stages": [first, middle, last],
        "changed": changed,
        "changed_answers": sum(a != b for a, b in zip(outputs, revised, strict=True)),
        "build_ns": build_ns,
        "edit_ns": edit_ns,
        "restore_ns": restore_ns,
        "bank_bytes": sum(z.numel() * z.element_size() for z in bank[1:3]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--open", action="store_true")
    args = parser.parse_args()
    args.out.touch(exist_ok=False)
    report = {
        "study": "x2-x5-interface",
        "complete": False,
        "mode": "smoke" if args.smoke else "open",
        "checkpoint_sha256": PIN,
        "panels": [],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "programs_per_stage": len(PROGRAMS),
    }

    @torch.inference_mode()
    def work(r, save):
        core = load_core(args.checkpoint)
        r["frozen"] = fingerprint(core)
        t = time.perf_counter_ns()
        program = layout()
        r["layout_ns"] = time.perf_counter_ns() - t
        for g in (DOMAIN,) if args.smoke else e0.GAUGES:
            r["panels"].append(panel(core, g, program))
            require(fingerprint(core) == r["frozen"] and not core.training, "core drift")
            save()
        return True

    modules = (fs, ec2, ec4, routing, e1, models, ck, e0, ec4.c3, ec4.ec1)
    return cpu.run(args.out, report, LIMIT, [__file__, *(m.__file__ for m in modules)], work)


if __name__ == "__main__":
    raise SystemExit(main())
