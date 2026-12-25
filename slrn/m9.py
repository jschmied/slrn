"""M9. Exact blocked DeltaProduct, commuting SO(4) factors and bounded inference."""

import math

import torch

from .c3 import real_action
from .m3_bench import householder_seq


def blocked_solve(lower, rhs, tiled):
    """Solve L X = RHS by unit triangular solves, optionally in two diagonal tiles."""

    def solve(a, b):
        return torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)

    if not tiled or lower.size(-1) < 2:
        return solve(lower, rhs)
    mid = lower.size(-1) // 2
    top = solve(lower[..., :mid, :mid], rhs[..., :mid, :])
    bottom = solve(lower[..., mid:, mid:], rhs[..., mid:, :] - lower[..., mid:, :mid] @ top)
    return torch.cat((top, bottom), -2)


def prepare(k, v, beta, q, tiled):
    # [B,H,N,C*f,d] with all chunks independent.
    m = k.size(-2)
    c = q.size(-2)
    b = beta.unsqueeze(-1)
    kt = k.mT
    lower = torch.eye(m, dtype=k.dtype, device=k.device) + b * torch.tril(k @ kt, -1)
    sol = blocked_solve(lower, b * torch.cat((k, v), -1), tiled)
    w, u = sol.split((k.size(-1), v.size(-1)), -1)
    mask = torch.arange(m, device=k.device)[None, :] < (
        torch.arange(c, device=k.device)[:, None] + 1
    ) * (m // c)
    return w, u, (q @ kt) * mask


def advance(w, u, qk, k, q, h):
    residual = u - w @ h
    return q @ h + qk @ residual, h + k.mT @ residual


def kernels(compiled=False, backend="inductor"):
    if not compiled:
        return prepare, advance
    # Compile bounded pieces, never unroll the whole recurrent stream.
    return tuple(
        torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        for fn in (prepare, advance)
    )


def chunked(k, v, beta, h, q, c, tiled=False, ops=(prepare, advance)):
    b, heads, n, f, d = k.shape
    if n < 1 or c < 1:
        raise ValueError("nonempty")
    tail = (-n) % c

    def pad(z):
        if not tail:
            return z
        return torch.cat((z, z.new_zeros(b, heads, tail, *z.shape[3:])), 2)

    count = (n + tail) // c
    k = pad(k).reshape(b, heads, count, c * f, d)
    v = pad(v).reshape(b, heads, count, c * f, v.size(-1))
    beta = pad(beta).reshape(b, heads, count, c * f)
    q = pad(q).reshape(b, heads, count, c, d)
    w, u, qk = ops[0](k, v, beta, q, tiled)
    ys = []
    states = []
    for args in zip(*(z.unbind(2) for z in (w, u, qk, k, q)), strict=True):
        y, h = ops[1](*args, h)
        ys.append(y)
        states.append(h)
    return torch.cat(ys, 2)[:, :, :n], torch.stack(states, 2)


def serial(k, v, beta, h, q, c):
    """Unbind once for linear backward storage. Expose all chunk boundary states."""
    _b, _heads, n, f, _d = k.shape
    ys = []
    states = []
    queries = q.unbind(2)
    for i, (a, x, r) in enumerate(
        zip(
            k.flatten(2, 3).unbind(2),
            v.flatten(2, 3).unbind(2),
            beta.flatten(2, 3).unbind(2),
            strict=True,
        ),
        1,
    ):
        err = x - (a.unsqueeze(-2) @ h).squeeze(-2)
        h = h + a.unsqueeze(-1) * (r[..., None] * err).unsqueeze(-2)
        if i % f == 0:
            ys.append((queries[i // f - 1].unsqueeze(-2) @ h).squeeze(-2))
            if i % (f * c) == 0 or i == n * f:
                states.append(h)
    return torch.stack(ys, 2), torch.stack(states, 2)


def quaternion_exp(raw):
    """exp(L(u)+R(v)) = L(exp u) R(exp v) in the C3 skew convention."""
    a, b, c, d, e, f = raw.unbind(-1)

    def unit(x, y, z):
        r = torch.stack((x, y, z), -1) * 0.5
        angle = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
        return torch.cat((angle.cos(), torch.sinc(angle / math.pi) * r), -1)

    left = real_action(unit(a + f, b - e, c + d))
    right = unit(a - f, b + e, c - d)
    # Right multiplication by q is conjugation, then left multiplication
    # by its conjugate, then conjugation again.
    s = raw.new_tensor([1.0, -1.0, -1.0, -1.0])
    return left @ (s[:, None] * real_action(right * s) * s)


def mix(q, h, k, v):
    scores = (q.unsqueeze(-2) @ k.mT) / math.sqrt(k.size(-1))
    return ((q.unsqueeze(-2) @ h + scores.softmax(-1) @ v) * 0.5).squeeze(-2)


class Ring:
    """One Delta state plus a window of K,V. Cursor and size are host integers."""

    def __init__(self, h0, width):
        if width <= 0:
            raise ValueError("width")
        self.h = h0.clone()
        self.k = h0.new_empty(*h0.shape[:-2], width, h0.size(-2))
        self.v = h0.new_empty(*h0.shape[:-2], width, h0.size(-1))
        self.size = self.cursor = 0

    @property
    def resident(self):
        return sum(t.untyped_storage().nbytes() for t in (self.h, self.k, self.v))

    @torch.no_grad()
    def reset(self, h0):
        self.h.copy_(h0)
        self.size = self.cursor = 0

    @torch.no_grad()
    def step(self, k, v, beta, q):
        self.k[..., self.cursor, :].copy_(k)
        self.v[..., self.cursor, :].copy_(v)
        self.cursor = (self.cursor + 1) % self.k.size(-2)
        self.size = min(self.size + 1, self.k.size(-2))
        err = v - (k.unsqueeze(-2) @ self.h).squeeze(-2)
        self.h.add_(k.unsqueeze(-1) * (beta[..., None] * err).unsqueeze(-2))
        return mix(q, self.h, self.k[..., : self.size, :], self.v[..., : self.size, :])

    @torch.no_grad()
    def prefill(self, k, v, beta, q):
        return torch.stack(
            [self.step(*z) for z in zip(*(a.unbind(2) for a in (k, v, beta, q)), strict=True)], 2
        )


def window_reference(k, v, beta, h, q, width):
    """Explicit chronological last-W read with serial M3 recurrent outputs."""
    y = householder_seq(k.unsqueeze(-2), v.unsqueeze(-2), beta.unsqueeze(-1), h, q)
    local = []
    for i in range(q.size(2)):
        sl = slice(max(0, i + 1 - width), i + 1)
        logits = (q[:, :, i, None, :] * k[:, :, sl]).sum(-1) / math.sqrt(k.size(-1))
        local.append((logits.softmax(-1).unsqueeze(-1) * v[:, :, sl]).sum(-2))
    return 0.5 * (torch.stack(local, 2) + y)
