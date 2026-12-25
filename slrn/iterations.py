"""Frozen per-query snapshots and independent model starts for supplied routing."""

import torch
from torch import nn
from torch.nn import functional as F

from .dihedral import restricted

LEARNED = "S-learned"
PARAMS = {"S": 368, "U4": 704, "U2": 480, "G": 1471, LEARNED: 880, "F": 3694}
ARMS = tuple(PARAMS)
TIED = ("S", LEARNED)
HARD = ("S", "U2", "U4")


def settings(arm, d):
    if arm in TIED:
        return (0, 1, 2, 3, 4, 7, 8) if d == 7 else (0, 1, 2, 3, 4, 8)
    return {"U2": (2, 3, 4), "U4": (4,), "G": (4,), "F": (2,)}[arm]


def calibrated():
    noise = torch.randn(7, 4, 4, dtype=torch.float64)

    def displacement(scale):
        t = restricted(noise * scale)
        return float((t - torch.eye(4, dtype=t.dtype)).square().sum(-2).mean().sqrt())

    lo, hi = 0.0, 0.125
    while displacement(hi) < 0.1:
        hi *= 2
        if hi > 2:
            raise ValueError("calibration")
    for _ in range(32):
        mid = (lo + hi) / 2
        if displacement(mid) < 0.1:
            lo = mid
        else:
            hi = mid
    return (hi * noise).float()


def initial(seed):
    # Draw once on CPU, then clone only active arrays into each fit.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 1)
        value = torch.randn(8, 16) * 0.8
        head = nn.Linear(16, 8, bias=False).weight.detach()
        raw = torch.stack([calibrated() for _ in range(4)])
        address = torch.randn(16, 32) * 0.2
        q, r = torch.linalg.qr(torch.randn(9, 7), mode="reduced")
        h = (q * r.diag().sign()).T.contiguous()
        tables = restricted(raw[:2]).flatten(2)
        torch.random.default_generator.manual_seed(seed + 7)
        token = torch.randn(7, 2) * 0.2
        link = torch.randn(16, 2) * 0.2
        mixer = torch.randn(12, 80) / 80**0.5
        maps = torch.cat((tables, torch.zeros(2, 12, 64)), dim=1)
        extra = {
            "S": {"raw": raw[:1]},
            LEARNED: {"raw": raw[:1], "address": address},
            "U2": {"raw": raw[:2]},
            "U4": {"raw": raw},
            "G": {"embedding": h, "filters": h.T @ tables},
            "F": {"token": token, "link": link, "mixer": mixer, "maps": maps},
        }
        return {arm: dict(value=value, head=head, **specific) for arm, specific in extra.items()}


def apply_blocks(op, h):
    return (op @ h.reshape(-1, 4, 4, 1)).reshape(-1, 16)


def index_bank(triples):
    keys, s, t = triples.unbind(-1)
    # Unique keys make this a deterministic permutation.
    return tuple(torch.zeros_like(x).scatter_(1, keys, x) for x in (s, t))


def paired_features(s, t, query, embedding):
    jump = s.gather(1, s)
    x = torch.cat((embedding[t], embedding[t.gather(1, s)]), -1)
    pair = torch.stack((query, jump.gather(1, query[:, None]).squeeze(1)), 1)
    return torch.eye(16, device=x.device, dtype=x.dtype)[pair] @ x


class Iteration(nn.Module):
    def __init__(self, arm, weights):
        super().__init__()
        self.arm = arm
        for name, tensor in weights.items():
            self.register_parameter(name, nn.Parameter(tensor.clone()))
        if sum(x.numel() for x in self.parameters()) != PARAMS[arm]:
            raise ValueError("parameter drift")

    def tables(self):
        return (
            self.value.tanh() / 4,
            4 * F.normalize(self.head, dim=1),
            restricted(self.raw).flatten(2) if self.arm in HARD else None,
            F.normalize(self.address, dim=1, eps=1e-6) if self.arm == LEARNED else None,
        )

    def prepare(self, triples, query, start, tables):
        value, head, actions, address = tables
        s, t = index_bank(triples)
        h = value[start]
        eye = torch.eye(16, device=h.device, dtype=h.dtype)
        if self.arm in HARD:
            bank = torch.cat((eye[s], eye[:7, :7][t]), -1)
            p = eye[query]
        elif self.arm == LEARNED:
            payload = torch.cat((address[s], self.raw[0].flatten(1)[t]), -1)
            bank = address.T @ payload
            p = address[query]
        else:
            p = bank = None
        return s, t, query, h, head, actions, address, bank, p

    def graph(self, s, t, q, h):
        x = paired_features(s, t, q, self.embedding).reshape(-1, 2, 2, 9)
        b = torch.stack([x[:, :, j] @ self.filters[j] for j in range(2)], 2).reshape(
            -1, 2, 2, 4, 4, 4
        )
        pair = b[:, :, 1] @ b[:, :, 0]
        return apply_blocks(pair[:, 1], apply_blocks(pair[:, 0], h))

    def global_read(self, s, t, q, h, ablate):
        x = torch.cat((self.token[t], self.link[s]), -1).flatten(1)
        eye = torch.eye(16, device=h.device, dtype=h.dtype)
        z = F.linear(torch.cat((x, eye[q]), 1), self.mixer).relu()
        if ablate:
            z = torch.zeros_like(z)
        for j, key in enumerate((q, s.gather(1, q[:, None]).squeeze(1))):
            token = t.gather(1, key[:, None]).squeeze(1)
            b = torch.cat((eye[:7, :7][token], z), 1) @ self.maps[j]
            h = apply_blocks(b.reshape(-1, 4, 4, 4), h)
        return h

    def read(self, snapshot, k, *, forced=False, diagnostics=None):
        s, t, q, h, head, actions, address, bank, p = snapshot
        if self.arm == "G":
            h = self.graph(s, t, q, h)
        elif self.arm == "F":
            h = self.global_read(s, t, q, h, forced)
        else:
            for i in range(k):
                if self.arm in HARD:
                    out = (p[:, None] @ bank).squeeze(1)
                    p, r = out.split((16, 7), 1)
                    op = (r @ actions[i % len(actions)]).reshape(-1, 4, 4, 4)
                elif forced:
                    ids = t.gather(1, q[:, None]).squeeze(1)
                    op = restricted(self.raw[0][ids])
                    q = s.gather(1, q[:, None]).squeeze(1)
                else:
                    out = (p[:, None] @ bank).squeeze(1)
                    u, w = out.split((32, 16), 1)
                    norm = u.norm(dim=-1, keepdim=True)
                    p = u / norm.clamp_min(1e-6)
                    op = restricted(w.reshape(-1, 4, 4))
                    if diagnostics is not None:
                        err = (op.transpose(-1, -2) @ op - torch.eye(4, device=h.device)).abs()
                        diagnostics.append(
                            torch.cat((p @ address.T, norm, err.amax((1, 2, 3))[:, None]), 1)
                        )
                h = apply_blocks(op, h)
        return F.linear(h, head)

    def forward(self, triples, query, start, k):
        return self.read(self.prepare(triples, query, start, self.tables()), k)
