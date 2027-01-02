"""ORL-3 untimed intervention checks. All normal answers use the timed binaries."""

import time
from hashlib import sha256

import numpy as np
import torch

from . import orl3_data as d
from .frozen_study import check
from .orl3_engines import install


def reject(fn, *args):
    try:
        fn(*args)
    except d.Invalid:
        return
    raise ValueError("invalid input accepted")


def check_result(record, a, output):
    expected = d.oracle(record, a)
    check(
        all(np.array_equal(x, y) for x, y in zip(expected, output, strict=True)), "answer or prefix"
    )


class Registry:
    def __init__(self, setting, libs, core, manifest):
        self.args = setting, libs, core
        self.manifest = manifest
        self.live = {}

    def publish(self, key, record):
        h, g = key
        d.require(g == (self.live[h][0] + 1 if h in self.live else 0))
        candidate = install(*self.args, record, key, self.manifest)
        if "-cuda-" in self.args[0]:
            torch.cuda.synchronize()
        self.live[h] = g, candidate

    def get(self, key):
        h, g = key
        d.require(h in self.live and self.live[h][0] == g)
        return self.live[h][1]


def challenge(bank, r, ambiguous, a):
    h, g = d.binding(r)
    reject(d.pack, b"", h)
    reject(d.pack, ambiguous, h)
    reject(d.allow, [r, r])
    reject(bank.publish, (h, g), r)
    reject(bank.get, (h, g + 1))
    reject(bank.get, (bytes(32), g))
    engine = bank.get((h, g))
    before = engine.snapshot()
    reject(d.decode, r[:-1], (h, g), bank.manifest)
    reject(d.decode, r, (h, g + 1), bank.manifest)
    reject(d.decode, r, (bytes(32), g), bank.manifest)
    for offset, value in ((5, 7), (48, 8), (48, r[51])):
        body = bytearray(r[:72])
        body[offset] = value
        bad = bytes(body) + sha256(body).digest()
        reject(d.allow, [bad])
    changed = d.pack(np.roll(d.table(r[48:72]), 1, axis=0).tobytes(), h, g)
    reject(d.decode, changed, (h, g), bank.manifest)
    # Attempt an unauthorized but internally well-formed next generation.
    reject(bank.publish, (h, g + 1), d.pack(r[48:72], h, g + 1))
    for j, value in enumerate((8, 9, 64, 3)):
        invalid = a[:1].copy()
        invalid[0, j] = value
        reject(engine.run, invalid)
    check(before == bank.get((h, g)).snapshot(), "partial mutation")


def controls(setting, libs, core, records, tiles, perms, aliases, ambiguous):
    native = setting.startswith("native")
    start = time.perf_counter()
    first = records[4]
    handle = d.binding(first)[0]
    changes = [d.pack(r[48:72], handle, i) for i, r in enumerate((records[5], first), 1)]
    manifest = d.allow([*records, *changes])
    bank = Registry(setting, libs, core, manifest)
    for r in records:
        bank.publish(d.binding(r), r)
    if native:
        bank.get(d.binding(first)).probe()
    installed = time.perf_counter()
    challenge(bank, first, ambiguous, tiles[0])
    base = d.probes()
    cases = []
    snapshots = []
    tests = []
    diffs = []
    evidence = []

    def audit(r, a, pair):
        evidence.append(sha256(pair[0].tobytes() + pair[1].tobytes()).hexdigest())
        check_result(r, a, pair)

    for i, r in enumerate(records):
        key = d.binding(r)
        obj = bank.get(key)
        snapshots.append(obj.snapshot())
        batch = np.concatenate((base, tiles[i]))
        tests.append(batch)
        out = obj.run(batch, True)
        audit(r, batch, out)
        cases.append(out)
        p, q = perms[i]
        alt = d.rename(r, p, q)
        query = d.remap(tiles[i], p, q)
        renamed = install(setting, libs, core, alt, d.binding(alt), d.allow([alt]))
        answer = renamed.run(query, True)
        audit(alt, query, answer)
        decoded = answer[0].copy()
        decoded[:, 0] = np.append(np.argsort(p), d.NONE)[decoded[:, 0]]
        check(np.array_equal(decoded, out[0][-64:]), "rename")
        bad = query[:1].copy()
        bad[0, 3] = 3
        reject(renamed.run, bad)
        for label in aliases[i]:
            ref = install(setting, libs, core, label, d.binding(label), d.allow([label]))
            audit(label, base, ref.run(base, True))
    # Every edge from all starts, with T1's endpoint as the one-step goal.
    targets = d.rows(
        d.request(x, [a], records[5][48 + 3 * x + a]) for x in range(8) for a in range(3)
    )
    old = d.oracle(first, targets)[0]
    new = d.oracle(records[5], targets)[0]
    changed = old[:, 1] != new[:, 1]
    check(changed.any() and (new[:, 1] == 1).all(), "distinguishing edge")
    previous = d.binding(first)
    audit(first, targets, bank.get(previous).run(targets, True))
    for replacement in changes:
        now = d.binding(replacement)
        tick = time.perf_counter()
        bank.publish(now, replacement)
        swap = time.perf_counter()
        reject(bank.get, previous)
        stale = time.perf_counter()
        actual = bank.get(now).run(targets, True)
        audit(replacement, targets, actual)
        check(np.array_equal(actual[0], new if now[1] == 1 else old), "HIT swap")
        for i, r in enumerate(records):
            obj = bank.get(now if i == 4 else d.binding(r))
            pair = obj.run(tests[i], True)
            audit(replacement if i == 4 else r, tests[i], pair)
            if i != 4 or now[1] == 2:
                check(
                    snapshots[i] == obj.snapshot()
                    and all(np.array_equal(a, b) for a, b in zip(pair, cases[i], strict=True)),
                    "retention",
                )
        diffs.append(
            {"swap": swap - tick, "invalidate": stale - swap, "replay": time.perf_counter() - stale}
        )
        previous = now
    # Deliberate substitution and a corrupted cell after installation.
    check(
        not np.array_equal(bank.get(d.binding(records[5])).run(targets)[0], old),
        "substitution undetected",
    )
    faulty = install(setting, libs, core, first, d.binding(first), manifest)
    faulty.corrupt()
    edge = d.rows([d.request(0, [0])])
    check(
        not np.array_equal(faulty.run(edge)[0], d.oracle(first, edge)[0]), "cell fault undetected"
    )
    if native:
        try:
            bank.get(previous).run(d.rows([d.request(0, [0, 0])]), True, True)
        except ValueError as exc:
            if "parity failure" not in str(exc):
                raise
        else:
            raise ValueError("forced selector fault undetected")
    return {
        "audit": evidence,
        "refusals": True,
        "substitution": True,
        "cell": True,
        "selector": native,
        "retained": 5,
        "transport": 6,
        "install": installed - start,
        "total": time.perf_counter() - start,
        "changes": diffs,
        "distinguishing": int(changed.sum()),
        "banks": [sha256(x).hexdigest() for x in snapshots],
        "probe_bytes": [a.tobytes().hex() for a, _ in cases],
        "traces": [p.tobytes().hex() for _, p in cases],
        "archived": sum(map(len, aliases)),
        "setting": setting,
    }
