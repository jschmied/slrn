"""Paired decisions and algebra diagnostics for the S5 endpoint task."""

import itertools

import numpy as np
import torch

from .m7 import GEN, INV, MUL, ODD


def relations(book, tables):
    """Complete missing elements by shortest generator paths solely for diagnostics."""
    matrices = []
    for t in tables:
        t = t.detach().cpu().double().numpy()
        matrices.extend(t.transpose(1, 0, 2, 3))
    out = []
    for lane in matrices:
        t = np.zeros((120, *lane.shape[1:]))
        t[book.ops] = lane
        seen = set(book.ops)
        todo = list(book.ops)
        for i in todo:
            for g in GEN:
                k = MUL[g, i]
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
                    t[k] = t[g] @ t[i]
        diff = t[:, None] @ t[None] - t[MUL]
        braid = [t[g] @ t[h] @ t[g] - t[h] @ t[g] @ t[h] for g, h in itertools.pairwise(GEN)]
        distant = [t[g] @ t[h] - t[h] @ t[g] for i, g in enumerate(GEN) for h in GEN[i + 2 :]]
        det = np.linalg.det(lane)
        out.append(
            {
                "product_max": float(abs(diff).max()),
                "product_rms": float(np.mean(diff**2) ** 0.5),
                "inverse_max": float(abs(t[INV] - t.transpose(0, 2, 1)).max()),
                "braid_max": float(np.abs(braid).max()),
                "distant_max": float(np.abs(distant).max()),
                "square_max": float(abs(t[GEN] @ t[GEN] - t[0]).max()),
                "negative_dets": int((det < 0).sum()),
                "orth_max": float(abs(lane @ lane.transpose(0, 2, 1) - t[0]).max()),
            }
        )
    return out


@torch.no_grad()
def rollout(net, book, x, tables):
    h = net.run(x, tables)
    mid = x.size(1) // 2
    padded = torch.cat([x[:, :mid], x.new_zeros(len(x), 1), x[:, mid:]], 1)
    noop = net.run(padded, tables)
    rev = x.flip(1)
    word_inv = torch.as_tensor(book.idx[INV[book.ops]], device=x.device)[rev]

    def err(z):
        return torch.linalg.vector_norm(z - net.start.to(z), dim=1)

    # True FP64 arithmetic from the same raw coordinates, not cast cached FP32.
    r = net.raw.double()
    wide = net.continuous(r)
    wide[0] = wide[0] * net.sign.unsqueeze(-2)
    wide = [torch.cat([t[:1].double(), v]) for t, v in zip(tables, wide, strict=True)]
    hd = net.run(x, wide, net.start.double().expand(len(x), -1))
    arr = {
        "h": h,
        "logits": net.head(h),
        "noop_max": (noop - h).abs().amax(1),
        "transpose32": err(net.run(rev, [t.mT for t in tables], h)),
        "transpose64": err(net.run(rev, [t.mT for t in wide], hd)),
        "inverse_token": err(net.run(word_inv, tables, h)),
    }
    return {k: v.cpu().numpy() for k, v in arr.items()}


def paired(a, b, seed, draws):
    win = int((a & ~b).sum())
    loss = int((~a & b).sum())
    n = len(a)
    w, l, _ = (
        np.random.default_rng(seed)
        .multinomial(n, np.array([win, loss, n - win - loss]) / n, draws)
        .T
    )
    low, high = np.quantile((w - l) / n, [0.025, 0.975])
    return {
        "n": n,
        "win": win,
        "loss": loss,
        "delta": (win - loss) / n,
        "low": float(low),
        "high": float(high),
    }


def score(arr, y, book):
    if any(not np.isfinite(a).all() for a in arr.values()):
        raise ValueError("nonfinite")
    pred = arr["logits"].argmax(1)
    ok = pred == y
    odd = ODD[book.decode[y]].astype(bool)
    strict = ok.reshape(-1, 2).all(1)
    h = arr["h"].astype(float)
    means = np.zeros((120, 12))
    np.add.at(means, y, h)
    means /= np.bincount(y)[:, None]
    row = {
        "n": len(y),
        "hits": int(ok.sum()),
        "accuracy": float(ok.mean()),
        "strict_hits": int(strict.sum()),
        "strict": float(strict.mean()),
        "even": float(ok[~odd].mean()),
        "odd": float(ok[odd].mean()),
        "parity": float((ODD[book.decode[pred]] == odd).mean()),
        "spread_rms": float(np.mean(((h - means[y]) ** 2).sum(1)) ** 0.5),
        "norm_drift": float(abs(np.linalg.norm(h, axis=1) - 1).max()),
    }
    for k in ("transpose32", "transpose64", "inverse_token", "noop_max"):
        row[k] = float(arr[k].max())
    row["pass"] = bool(row["accuracy"] >= 0.99 and row["strict"] >= 0.99 and row["noop_max"] == 0)
    return row, strict
