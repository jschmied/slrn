"""Frozen EC4 live-row implementation and independent stock-forward parity."""

import numpy as np
import torch
from torch.nn import functional as F

from . import ec2
from .frozen_study import check
from .orl3_data import END, NONE, require, validate
from .routing import bit, hard_select, unique


def swaps():
    p = np.tile(np.arange(8), (8, 1))
    for x in range(8):
        p[x, 0], p[x, x] = x, 0
    return p


def views(t):
    p = swaps()
    vals = np.zeros((8, 8, 8, 9), np.float32)
    for x, perm in enumerate(p):
        vals[x, perm, :3, :8] = np.eye(8, dtype=np.float32)[perm[t]]
    decoded = p[np.arange(8)[:, None, None], vals[np.arange(8)[:, None], p, :3, :8].argmax(-1)]
    check(np.all(decoded == t) and not vals[..., 8].any() and not vals[:, :, 3:].any(), "adapter")
    return p, vals


def straight(a):
    validate(a)
    k = max(2, int(a[:, 2].max()))
    lengths = a[:, 2:3]
    live = np.arange(k) < lengths
    link = np.minimum(np.arange(k) + 1, np.maximum(lengths.astype(int) - 1, 0))
    graph = np.zeros((len(a), k, 109), np.float32)
    graph[:, :, :48] = ec2.node_dictionary()[512 + link]
    graph[:, :, 48:96] = graph[:, :, :48]
    graph[:, :, 96:108] = ec2.op_dictionary()[512 + a[:, 3 : 3 + k].astype(int)]
    graph[~live] = 0
    return graph


def validate_graph(a, g):
    validate(a)
    k = max(2, int(a[:, 2].max()))
    require(g.shape == (len(a), k, 109) and g.dtype == np.float32 and not g[:, :, 108].any())
    i, j = np.where(np.arange(k) < a[:, 2:3])
    nxt = j + (j + 1 < a[i, 2])
    require(np.array_equal(g[i, j, :48], ec2.node_dictionary()[512 + nxt]))
    require(np.array_equal(g[:, :, :48], g[:, :, 48:96]))
    require(np.array_equal(g[i, j, 96:108], ec2.op_dictionary()[512 + a[i, 3 + j].astype(int)]))
    require(not g[np.arange(k) >= a[:, 2:3]].any())


class Native:
    def __init__(self, t, core, device, batch):
        self.core = core
        self.device = device
        self.batch = batch
        check(
            not core.training
            and core.forced_start
            and core.tied_recurrence
            and sum(p.numel() for p in core.parameters()) == 220
            and all(not p.requires_grad for p in core.parameters()),
            "unfrozen core",
        )
        p, vals = views(t)
        self.p = torch.as_tensor(p, device=device)
        self.v = torch.as_tensor(vals, device=device)
        self.keys = torch.tensor(ec2.op_dictionary()[512:520], device=device)
        self.bytes = sum(a.nbytes for a in (self.p, self.v, self.keys))

    def snapshot(self):
        return b"".join(x.cpu().numpy().tobytes() for x in (self.p, self.v, self.keys))

    def corrupt(self):
        self.v[0, 0, 0, :8] = self.v[0, 0, 0, :8].roll(1)

    @torch.inference_mode()
    def probe(self):
        proto = F.normalize(self.core.state_embed.weight.T, dim=1, eps=1e-6)
        for scores in (
            self.core._recurrent_logits(proto),
            self.core.decoder(proto),
            self.keys @ self.keys.T,
        ):
            check(
                bool(torch.isfinite(scores).all())
                and torch.equal(unique(scores), torch.arange(8, device=self.device)),
                "prototype or key",
            )

    @torch.inference_mode()
    def run(self, a, audit=False, fault=False):
        validate(a)
        chunks = [
            self.live(a[i : i + self.batch], audit, fault) for i in range(0, len(a), self.batch)
        ]
        return np.concatenate([r for r, p in chunks]), np.concatenate(
            [p for r, p in chunks]
        ) if audit else None

    def live(self, a, audit, fault):
        dev = self.device
        len(a)
        g = straight(a)
        if audit:
            validate_graph(a, g)
        k = g.shape[1]
        keys = torch.as_tensor(ec2.node_dictionary()[512 : 512 + k], device=dev)
        graph = torch.as_tensor(g, device=dev)
        start, goal, length = torch.tensor(a[:, :3].astype(np.int64), device=dev).T
        out, path = self.resident((keys, graph, start, goal, length), audit, fault)
        return out.cpu().numpy(), path.cpu().numpy() if audit else None

    def resident(self, inputs, audit=False, fault=False):
        keys, graph, start, goal, length = inputs
        n, k = graph.shape[:2]
        dev = self.device
        core = self.core
        labels = self.p[start]
        target = labels.gather(1, goal.clamp_max(7)[:, None]).flatten()
        q = keys[0].expand(n, -1).clone()
        h = core.start.expand(n, -1).clone()
        out = torch.zeros((n, 3), dtype=torch.uint8, device=dev)
        out[:, 0] = torch.where(goal == END, start, NONE).byte()
        bad = torch.zeros(n, device=dev, dtype=torch.bool)
        if audit:
            path = torch.full((n, 63), 255, dtype=torch.uint8, device=dev)
            stock = core(
                (keys.expand(n, -1, -1), graph, None),
                ("slot-factored", self.keys.expand(n, -1, -1), self.v[start], {}),
                q.clone(),
            )
        active = torch.nonzero(length > 0).flatten()
        for j in range(k):
            if not len(active):
                break
            addr = q[active] @ keys.T
            pos = unique(addr)
            left, right, op, _ = graph[active, pos.clamp_min(0)].split([48, 48, 12, 1], -1)
            if j == 0:
                sq = torch.zeros((len(active), 8), device=dev)
                sq[:, 0] = 1
            else:
                z = core._recurrent_logits(h[active])
                bad[active] |= (unique(z) < 0) | (~torch.isfinite(z).all(1))
                sq = hard_select(z, False)
                if fault and j == 1:
                    sq = sq.roll(1, 1)
                if audit:
                    expected = core._recurrent_logits(stock.raw_h[active, j - 1])
                    bad[active] |= sq.argmax(1) != unique(expected)
            bank = (
                "slot-factored",
                self.keys.expand(len(active), -1, -1),
                self.v[start[active]],
                {},
            )
            val = ec2.read_op_cartridge(bank, sq, op, False)
            next_h = F.normalize(core.state_embed(val[:, :8]), dim=1, eps=1e-6)
            logits = core.decoder(next_h)
            decoded = unique(logits)
            gate = core.branch_head(torch.cat((val[:, 8:], next_h), 1))[:, 0]
            select = bit(gate, False)[:, None]
            q[active] = left * (1 - select) + right * select
            h[active] = next_h
            invalid = (
                (pos != j)
                | (decoded < 0)
                | (~torch.isfinite(logits).all(1))
                | (~torch.isfinite(gate))
                | (val[:, 8] != 0)
                | (val[:, :8].sum(1) != 1)
            )
            bad[active] |= invalid
            state = labels[active, decoded.clamp_min(0)]
            if audit:
                path[active, j] = state.byte()
                bad[active] |= (
                    (stock.address[active, j] != pos)
                    | (unique(stock.raw_logits[active, j]) != decoded)
                    | (~torch.isclose(next_h, stock.raw_h[active, j], rtol=0, atol=1e-5).all(1))
                )
            end = goal[active] == END
            hit = (~end) & (decoded == target[active])
            out[active, 0] = torch.where(end | hit, state, NONE).byte()
            out[active, 1] = hit.byte() * (j + 1)
            out[active, 2] = j + 1
            active = active[(~hit) & (length[active] > j + 1)]
        check(not bool(bad.any()), "native address, selector, decode or parity failure")
        return out, path if audit else None
