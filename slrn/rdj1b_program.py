"""RD-J1B numeric deployment and blind compilers."""

import json
import struct
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np
import torch
from scipy import linalg

from . import rdj1a_fit as f
from . import rdj1b_net as net


class ByteBudget(ValueError):
    """An otherwise fitted program exceeds the deployment limit."""


def dump(spec, weights):
    fields = []
    payload = []
    for key, v in sorted(weights.items()):
        if not np.isfinite(v).all():
            raise FloatingPointError("nonfinite coefficients")
        if v.dtype not in (np.float32, np.uint8, np.uint16):
            raise ValueError(f"unpriced field {key}")
        fields.append((key, v.dtype.str, v.shape))
        payload.append(v.tobytes())
    header = json.dumps([spec, fields], separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + b"".join(payload)


def unpack(blob):
    end = 4 + struct.unpack("<I", blob[:4])[0]
    spec, fields = json.loads(blob[4:end])
    weights = {}
    for key, dtype, shape in fields:
        if dtype not in ("<f4", "|u1", "<u2"):
            raise ValueError("invalid dtype")
        v = np.frombuffer(blob, dtype=dtype, count=int(np.prod(shape)), offset=end).reshape(shape)
        weights[key] = v.copy()
        end += v.nbytes
    if end != len(blob) or end > f.LIMIT:
        raise ValueError("byte budget")
    return spec, weights


@lru_cache(None)
def grammar(n, expanded):
    if n == 10:
        return f.grammar(expanded)
    words = [("mul", p) for k in (1, 2, 3) for p in combinations_with_replacement(range(n), k)]
    if expanded:
        words.extend((op, p) for _, p in list(words) for op in ("sin", "cos"))
    else:
        for shift in range(n):
            for i, j in combinations(range(n), 2):
                words.extend((op, (i, j, (i + j + shift) % n)) for op in ("add", "sub"))
    # Complete the short dictionaries with affine shifts from the same
    # grammar. Their literals are fixed by the proposal index.
    for j in range(32):
        for i in range(n):
            for k in range(n):
                words.append(("add", (i, n + j, k)))
    return words[:512]


def expressions(x, words):
    if x.shape[1] < 10:
        shifts = np.arange(1, 33, dtype=np.float32) / 32
        x = np.column_stack([x, np.broadcast_to(shifts, (len(x), 32))])
    return f.expressions(x, words)


def symbolic(x, y, i):
    words = grammar(x.shape[1], bool(i // 2))
    cost = np.asarray([2 * len(p) + 1 + int(op in ("sin", "cos")) for op, p in words])
    phi = expressions(x, words)
    norm = np.maximum((phi * phi).sum(0), 1e-10)
    fitted = []
    for target in y.T:
        residual = target
        chosen = []
        nodes = 0
        coef = []
        while True:
            price = cost + int(bool(chosen))
            gain = ((phi.T @ residual) ** 2 / norm) / len(x) - 1e-6 * price
            gain[nodes + price > (8, 16)[i % 2]] = -np.inf
            gain[chosen] = -np.inf
            j = int(gain.argmax())
            if gain[j] <= 0:
                break
            nodes += int(price[j])
            chosen.append(j)
            coef = linalg.lstsq(phi[:, chosen], target, lapack_driver="gelsy")[0]
            residual = target - phi[:, chosen] @ coef
        fitted.append(dict(zip(chosen, coef, strict=True)))
    ids = sorted(set().union(*fitted))
    return {
        "indices": np.array(ids, dtype=np.uint16),
        "coef": np.array([[v.get(j, 0) for v in fitted] for j in ids], dtype=np.float32).reshape(
            -1, y.shape[1]
        ),
    }


def sparse(x, y, degree, threshold):
    phi = f.poly(x, degree)
    coef = f.ridge(phi, y, 1e-6).copy()
    for col, t in enumerate(y.T):
        v = coef[:, col]
        active = np.ones(len(v), bool)
        for _ in range(10):
            keep = active & (abs(v) >= threshold * np.max(abs(v))) & (v != 0)
            if np.array_equal(keep, active):
                break
            v.fill(0)
            if not keep.any():
                break
            active = keep
            v[active] = f.ridge(phi[:, active], t[:, None], 1e-6)[:, 0]
    return {"indices": np.packbits(coef != 0), "coef": coef[coef != 0]}


def affine(x, a, y, i):
    coef = f.ridge(f.cross(x, a, 3), y, f.RIDGES[i % 2])
    if i < 2:
        return {"coef": coef}
    # Factor the map from the ten action features into affine operators.
    w = x.shape[1]
    u, s, v = linalg.svd(
        coef.reshape(w + 1, 10, w).transpose(1, 0, 2).reshape(10, -1), full_matrices=False
    )
    rank = (w + 1) // 2
    return {"left": u[:, :rank] * s[:rank], "right": v[:rank]}


def static_map(k, w, x, seed):
    if k == "raw":
        return {}
    if k == "pca":
        lift = linalg.svd(x, full_matrices=False)[2][:w].T
    else:
        lift = linalg.qr(
            np.random.default_rng(seed).standard_normal((8, w), dtype=np.float32), mode="economic"
        )[0]
    return {"lift": lift, "read": f.ridge(f.aug(x @ lift), x, 1e-6)}


def subset(m, prefix):
    return {k[len(prefix) :]: v for k, v in m.items() if k.startswith(prefix)}


def functions(spec, m):
    k, w, head, i = spec
    mu, sd = m["mu"], m["sd"]
    if head == "joint":
        joint = net.load(net.model(k, w, i), subset(m, "net."))

        def enc(x):
            return joint.encode(torch.from_numpy(x)).numpy()

        def dec(x):
            return joint.decode(torch.from_numpy(x)).numpy()

        def step(h, a):
            return joint.step(torch.from_numpy(h), torch.from_numpy(a)).numpy()
    else:
        if k in net.ENC or k == "sindy":
            h = net.sizes(k, w, i // 2)["hidden"]
            encoder = net.load(net.mlp(8, h, w), subset(m, "enc."))
            decoder = net.load(net.mlp(w, h, 8), subset(m, "dec."))

            def enc(x):
                return encoder(torch.from_numpy(x)).numpy()

            def dec(x):
                return decoder(torch.from_numpy(x)).numpy()
        elif k == "raw":

            def enc(x):
                return x

            def dec(x):
                return x
        else:

            def enc(x):
                return x @ m["lift"]

            def dec(x):
                return f.aug(x) @ m["read"]

        if head == "generic":
            model = net.load(net.generic(w, i), subset(m, "head."))

            def step(h, a):
                return h + model(torch.from_numpy(np.column_stack([h, a]))).numpy()
        elif head == "affine":
            if "left" in m:

                def step(h, a):
                    op = (f.poly(a, 3) @ m["left"] @ m["right"]).reshape(len(h), w + 1, w)
                    return h + (f.aug(h)[:, None, :] @ op)[:, 0]
            else:

                def step(h, a):
                    return h + f.cross(h, a, 3) @ m["coef"]
        elif head == "sparse":
            degree = 2 + i // 2 if k != "sindy" else 2
            # Reconstruct the frozen support once. No dense coefficient matrix.
            row, col = np.divmod(np.flatnonzero(np.unpackbits(m["indices"])), w)
            groups = [(row[col == j], m["coef"][col == j]) for j in range(w)]

            def step(h, a):
                phi = f.poly(np.column_stack([h, a]), degree)
                return h + np.column_stack([phi[:, idx] @ coef for idx, coef in groups])
        else:
            assert head == "grammar"
            words = [grammar(w + 2, bool(i // 2))[j] for j in m["indices"]]

            def step(h, a):
                if not words:
                    return h
                return h + expressions(np.column_stack([h, a]), words) @ m["coef"]

    def encode(o):
        return enc((np.asarray(o, dtype=np.float32) - mu[:8]) / sd[:8])

    def decode(h):
        return dec(h) * sd[:8] + mu[:8]

    def advance(h, op):
        return step(h, (np.asarray(op, dtype=np.float32) - mu[8:]) / sd[8:])

    return encode, decode, advance


def restore(blob):
    return functions(*unpack(blob))


def replay(spec, m, rows):
    m = {k: np.ascontiguousarray(v) for k, v in m.items()}
    blob = dump(spec, m)
    if len(blob) > f.LIMIT:
        raise ByteBudget(len(blob))
    frozen = unpack(blob)
    if dump(*frozen) != blob:
        raise ValueError("serialization drift")
    original, restored = functions(spec, m), functions(*frozen)

    def forward(api):
        enc, dec, step = api
        z = enc(rows[:8, 0, :8])
        for a in rows[:8, :, 8:10].transpose(1, 0, 2):
            z = step(z, a)
        pred = dec(z)
        if z.dtype != np.float32 or z.shape[1] not in (2, 4, 8, 16) or pred.dtype != np.float32:
            raise ValueError("state tier")
        if not np.isfinite(pred).all():
            raise FloatingPointError("calibration replay")
        return pred, z.shape[1] * 4

    x, state = forward(original)
    y, _ = forward(restored)
    if not np.allclose(x, y, atol=1e-5, rtol=0):
        raise ValueError(f"prediction drift {spec}")
    return blob, restored, state
