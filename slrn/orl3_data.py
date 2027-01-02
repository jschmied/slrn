"""ORL-3 immutable wire format, provenance checks and independent test oracle."""

import gzip
import json
import re
import struct
import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from .frozen_study import check, sha

ROOT = Path(__file__).resolve().parents[1]
I38 = ROOT / "docs/results/orl-1-2027-01-01"
DESIGN = ROOT / "docs/plan/orl-3.md"
LOCK = "89bffa067c7c420dda8ae4b63ac1a49ba66d995825879370a103d8e65a66fb5e"
FORMAL = "e4296b7f4ffd7185316284ac73979f3728633a4adca621ad8c3262aaacfe0c9e"
RAW = "ce993c88ca8d55e4403b0106f03e994560654ead92444ba58e674a283237321a"
S1 = "c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a"
CASES = ("E3", "E2", "D4", "Q8", "T0", "T1")
LABELS = ("base", "action", "state")
LENGTHS = (9, 15, 31, 63)
SMOKE, DEV, TEST = 891823, 891852, 891855
HEADER = b"ORL3" + bytes((1, 8, 3, 0))
END = NONE = 8
U = np.uint8


class Invalid(ValueError):
    """Wire rejection, never a no-hit."""


def require(ok):
    if not ok:
        raise Invalid("INVALID")


def table(raw):
    require(len(raw) == 24)
    t = np.frombuffer(raw, U).reshape(8, 3)
    require(np.array_equal(np.sort(t, axis=0), np.arange(8)[:, None] + np.zeros((1, 3), int)))
    return t


def pack(raw, handle, generation=0):
    table(raw)
    require(len(handle) == 32)
    body = HEADER + struct.pack("<Q", generation) + handle + raw
    return body + sha256(body).digest()


def binding(record):
    require(
        len(record) == 104 and record[:8] == HEADER and sha256(record[:72]).digest() == record[72:]
    )
    return record[16:48], int.from_bytes(record[8:16], "little")


def allow(records):
    out = {}
    for record in records:
        key = binding(record)
        table(record[48:72])
        require(key not in out)
        out[key] = record[72:]
    return out


def decode(record, key, manifest):
    require(binding(record) == key and manifest.get(key) == record[72:])
    return table(record[48:72])


def identifier(*fields):
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()


def export(raw):
    check(
        sha(DESIGN) == LOCK and sha(I38 / "formal.json") == FORMAL and sha(raw) == RAW,
        "formal source",
    )
    subprocess.run(
        [sys.executable, "-B", str(I38 / "verify.py")], check=True, stdout=subprocess.DEVNULL
    )
    with gzip.open(I38 / "primary.jsonl.gz") as stream:
        scores = {
            (tuple(ids), m): detail
            for ids, m, y, detail, t in map(json.loads, stream)
            if m == "exact"
        }
    records = {}
    ambiguous = None
    with gzip.open(raw) as stream:
        for line in stream:
            ids, m, r, _, _ = json.loads(line)
            b, c, budget, v, l = ids
            if (m, budget, v) != ("exact", 64, "ordered"):
                continue
            rule = bytes.fromhex(r["rule"])
            if (b, c, l) == (0, "alias", "base"):
                check(
                    len(rule) > 24
                    and len(rule) % 24 == 0
                    and len({rule[j : j + 24] for j in range(0, len(rule), 24)}) > 1,
                    "alias",
                )
                ambiguous = rule
            if c not in CASES:
                continue
            detail = scores[tuple(ids), m]
            check(
                all(detail[k] for k in ("valid", "complete", "compatible"))
                and detail["defined"] == 24
                and not r["syntactic_reject"]
                and r["decoded_bytes"] == 24,
                "uncertified",
            )
            check(detail["map_stable"] and detail["truth_match"], "relabeling")
            key = b, CASES.index(c), l
            check(key not in records, "duplicate source")
            records[key] = pack(rule, identifier(RAW, ids, m))
    check(
        set(records) == set(product(range(8), range(6), LABELS)) and ambiguous is not None,
        "source coverage",
    )
    allow(records.values())
    return records, ambiguous


def reservations(path, seeds):
    """Match ORL-1's ledger digest without importing its CPU-only launcher."""
    rows = path.read_text().splitlines()
    result = {}
    for seed in seeds:
        matching = [line for line in rows if re.search(rf"\b{seed}\b", line)]
        check(
            any(re.search(r"\bRESERVED\b", line) for line in matching)
            and not any(re.search(r"\bDRAWN\b", line) for line in matching),
            "reservation missing or already drawn",
        )
        result[str(seed)] = sha256(
            json.dumps(matching, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    return result


def checkpoints(s1, s2, x1):
    from . import ec4_run

    check(sha(DESIGN) == LOCK, "design")
    pins = {
        int(k): v
        for k, v in re.findall(r"^(89160[1-8]) ([0-9a-f]{64})$", DESIGN.read_text(), re.MULTILINE)
    }
    check(len(pins) == 8, "core pins")
    for seed, digest in pins.items():
        name = f"ec5-x1-{seed}-B6b-A"
        plan = json.loads((x1 / name / "plan.json").read_text())
        report = json.loads((x1 / name / "report.json").read_text())
        check(
            plan == report["plan"]
            and plan["seed"] == seed
            and plan["core_arm"] == "B6b-A"
            and not plan["smoke"]
            and plan["stage1_manifest_sha256"] == S1
            and digest == plan["core_final_sha256"] == sha(s2 / f"ec4-s2-{seed}-B6b-A/final.pt"),
            name,
        )
    # None delegates to each validated EC4 plan's device in both stages.
    # Recomputing a CUDA SVD on CPU can cross the frozen absolute tolerance.
    eligible = ec4_run.verify_stage2_parity_eligibility(
        s2, ("B6b-A",), probe_device=None, stage1_root=s1
    )
    check(
        eligible["stage1_manifest_sha256"] == S1
        and all(eligible["final_shas"][seed, "B6b-A"] == h for seed, h in pins.items()),
        "eligibility",
    )
    return pins


def rng(root, b, c, tag):
    return np.random.default_rng(
        np.random.SeedSequence([root, 3, b, 4 if c == 5 and tag <= 5 else c, tag])
    )


def permutations(root, b, c, tag):
    g = rng(root, b, c, tag)

    def draw(n):
        while True:
            p = g.permutation(n)
            if (p != np.arange(n)).any():
                return p

    return draw(8), draw(3)


def rename(record, p, q):
    t = table(record[48:72])
    u = np.empty_like(t)
    u[np.ix_(p, q)] = p[t]
    check(np.array_equal(np.argsort(p)[u[np.ix_(p, q)]], t), "transport")
    return pack(u.tobytes(), identifier(record.hex(), p.tolist(), q.tolist()))


def request(x, w, goal=END):
    return bytes([x, goal, len(w), *w]) + bytes(63 - len(w))


def rows(seq):
    return np.frombuffer(b"".join(seq), U).reshape(-1, 66)


def validate(a):
    require(
        a.dtype == U
        and a.ndim == 2
        and a.shape[1] == 66
        and a.flags.c_contiguous
        and 0 < len(a) <= 65536
    )
    require(a[:, 0].max() < 8 and a[:, 1].max() <= 8 and a[:, 2].max() <= 63 and a[:, 3:].max() < 3)
    require(not np.any(a[:, 3:] * (np.arange(63) >= a[:, 2:3])))


def remap(a, p, q):
    return rows(
        request(p[x], q[r[3 : 3 + n]], p[g] if g < 8 else END)
        for r in a
        for x, g, n in [map(int, r[:3])]
    )


def oracle(record, a):
    """Scalar walk of original bytes. No derived bank or vector code."""
    validate(a)
    out = bytearray()
    path = bytearray()
    for r in a:
        x, g, n, *w = r.tolist()
        hit = 0
        count = 0
        for op in w[:n]:
            x = record[48 + 3 * x + op]
            path.append(x)
            count += 1
            if x == g:
                hit = count
                break
        path.extend(bytes([255]) * (63 - count))
        out.extend((x if hit or g == END else NONE, hit, count))
    return np.frombuffer(bytes(out), U).reshape(-1, 3), np.frombuffer(bytes(path), U).reshape(
        -1, 63
    )


def requests(root, b, c, exclude):
    goals, words, order = (rng(root, b, c, t) for t in (2, 3, 4))
    used = {(x, n): set() for x in range(8) for n in LENGTHS}
    tiles = []
    for _ in range(16):
        group = []
        for n in LENGTHS:
            for x, g in enumerate(goals.permutation(8)):
                for goal in (END, g):
                    while True:
                        w = words.integers(3, size=n, dtype=U).tobytes()
                        if w not in exclude and w not in used[x, n]:
                            used[x, n].add(w)
                            break
                    group.append(request(x, w, goal))
        order.shuffle(group)
        tiles.extend(group)
    return rows(tiles)


def make_split(records, root, development, exclude=None):
    ban = set() if exclude is None else exclude
    data = {}
    for b, c in product(range(4 if development else 8), range(6)):
        rec = records[b, c, "base"]
        a = requests(root, b, c, set() if development else ban)
        if development:
            p, q = permutations(root, b, c, 1)
            rec = rename(rec, p, q)
            for batch in (a, remap(a, np.argsort(p), np.argsort(q))):
                ban.update(r[3 : 3 + int(r[2])].tobytes() for r in batch)
        data[b, c] = rec, a
    return data, ban


def probes():
    seq = [request(x, w) for n in range(5) for x in range(8) for w in product(range(3), repeat=n)]
    seq.extend(
        request(x, (a,) * k, g) for x, a, g, k in product(range(8), range(3), range(8), range(5))
    )
    return rows(seq)
