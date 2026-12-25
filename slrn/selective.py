"""Selective C4 read-modify-write. Only M persists between events."""

import numpy as np
import torch

from .c4 import Bank

ARMS = ("SO4x3", "C")
PATHS = ("learned", "forced", "broadcast", "static", "zero")
AUX = ("after", "terminal", "norm", "indexed_error")


def act(table, h):
    return (table @ h.reshape(len(h), -1, 4, 1)).reshape_as(h)


def update(m, a, op):
    h = (a[:, None] @ m).squeeze(1)
    return torch.baddbmm(m, a.unsqueeze(2), (act(op, h) - h).unsqueeze(1))


def writes(address, values):
    # All writes precede all operations. Preserve their supplied order.
    return (address.unsqueeze(-1) * values.unsqueeze(-2)).sum(1)


class Selective(Bank):
    def forward(self, keys, values, targets, ops, query):
        a = self.addresses()
        memory = writes(a[keys], self.value.tanh()[values] / 4)
        for key, op in zip(a[targets].unbind(1), self.transitions()[ops].unbind(1), strict=True):
            memory = update(memory, key, op)
        return self.decode(a[query] @ memory)

    @torch.no_grad()
    def evaluate(self, keys, values, targets, ops, query, site):
        """Diagnostics read hidden sites only to snapshot the already computed bank."""
        a = self.addresses()
        exact = torch.eye(32, device=a.device, dtype=a.dtype)[:24]
        v = self.value.tanh()[values] / 4
        m = writes(a[keys], v)
        forced = writes(exact[keys], v)
        initial = broadcast = m
        base = m.norm(dim=(1, 2))
        drift = torch.zeros_like(base)
        after = a[query] @ m
        # Independently store values in query order for the indexed check.
        slots = (query[:, :, None] == keys[:, None, :]).long().argmax(2)
        indexed = v.gather(1, slots[..., None].expand_as(v))
        for i, (k, op) in enumerate(zip(targets.T, self.transitions()[ops].unbind(1), strict=True)):
            m = update(m, a[k], op)
            forced = update(forced, exact[k], op)
            broadcast = self.advance(broadcast, op)
            transformed = self.advance(indexed, op)
            indexed = torch.where((query == k[:, None])[..., None], transformed, indexed)
            after = torch.where((site == i - 1).view(-1, 1, 1), a[query] @ m, after)
            drift = torch.maximum(drift, (m.norm(dim=(1, 2)) - base).abs())
        h = a[query] @ m
        f = exact[query] @ forced
        error = (indexed - f).abs().amax(dim=(1, 2))
        torch.testing.assert_close(indexed, f, atol=1e-3, rtol=1e-3)
        return {
            "learned": self.decode(h),
            "forced": self.decode(f),
            "broadcast": self.decode(a[query] @ broadcast),
            "static": self.decode(a[query] @ initial),
            "zero": self.decode(torch.zeros_like(h)),
            "after": after,
            "terminal": h,
            "norm": torch.stack([base, drift], 1),
            "indexed_error": error,
        }

    @torch.no_grad()
    def review(self, inputs, site, indices, forced):
        """CPU double replay for apparent order successes of the commuting arm."""
        if self.arm != "C" or self.value.dtype != torch.float64:
            raise ValueError("Complex FP64 required")
        keys, values, targets, ops, query = inputs
        a = torch.eye(32, dtype=torch.float64)[:24] if forced else self.addresses()
        m = writes(a[keys], self.value.tanh()[values] / 4)
        table = self.transitions()

        def serial(seq):
            memory = m
            for k, op in zip(targets.T, table[seq].unbind(1), strict=True):
                memory = update(memory, a[k], op)
            return self.decode(a[query] @ memory)

        direct = serial(ops)
        if forced or keys.shape[1] == 1:
            # Matrix powers of I + aa^T ⊗ (T-I) also handle nonunit singleton addresses.
            records = []
            eye = torch.eye(self.d, dtype=torch.float64)
            for i, bank in enumerate(m):
                for key in keys[i]:
                    u = a[key]
                    for t, op in enumerate(table):
                        count = int(((targets[i] == key) & (ops[i] == t)).sum())
                        if not count:
                            continue
                        delta = torch.block_diag(*op.unbind()) - eye
                        # Sum geometric series via augmented action on the projected value.
                        aug = torch.eye(2 * self.d, dtype=eye.dtype)
                        aug[: self.d, : self.d] += u.dot(u) * delta
                        aug[self.d :, : self.d] = delta
                        total = torch.linalg.matrix_power(aug, count)[self.d :, : self.d]
                        bank = bank + torch.outer(u, total @ (bank.T @ u))
                records.append(self.decode(a[query[i]] @ bank))
            canonical = torch.stack(records)
        else:
            seq = ops.clone()
            ix = site[:, None] + torch.arange(2)
            seq.scatter_(1, ix, seq.gather(1, ix).sort(1).values)
            canonical = serial(seq)
        if not torch.equal(*canonical.chunk(2)):
            raise ValueError("canonical order")
        torch.testing.assert_close(direct, canonical, rtol=1e-10, atol=1e-10)
        return {
            "rows": indices.tolist(),
            "direct": direct.tolist(),
            "canonical": canonical.tolist(),
            "margins": (-direct.topk(2).values.diff(dim=-1).squeeze(-1)).tolist(),
        }


@torch.no_grad()
def address_stats(model, triples):
    model = model.double()
    raw = (model.symbol @ model.address_map).reshape(24, 32).norm(dim=1)
    a = model.addresses()
    gram = (a @ a.T).numpy()
    off = gram[~np.eye(24, dtype=bool)]
    if not torch.isfinite(model.transitions()).all():
        raise ValueError("transition table")

    def stats(x):
        return {"max_abs": float(np.abs(x).max()), "rms": float(np.mean(x * x) ** 0.5)}

    i, j = np.triu_indices(3, 1)
    return {
        "pre_norms": raw.tolist(),
        "floor": int((raw <= 1e-6).sum()),
        "all_keys": stats(off),
        "triples": {name: stats(gram[keys[:, i], keys[:, j]]) for name, keys in triples.items()},
    }
