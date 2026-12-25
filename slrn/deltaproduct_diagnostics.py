"""Independent FP64 measurements on the trained affine actions."""

import torch

from data.dihedral import alphabet, multiply

from .deltaproduct import compose, readout


def summary(x):
    return (
        {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean())}
        if x.numel()
        else None
    )


def start_stats(model):
    table, q = model.double().transitions(True)
    return {
        "linear_rms": float((table[..., :3] - torch.eye(3)).square().sum(-2).mean().sqrt()),
        "write_rms": float(table[..., 3:].square().sum((-1, -2, -3)).mean().sqrt()),
        "read_norms": readout(model.start.expand(6, -1, -1, -1), q).norm(dim=1).tolist(),
    }


def relations(ops, n):
    eye = torch.zeros_like(ops[0])
    eye[..., :3] = torch.eye(3)
    r, ri, s = ops[:3]
    powers = [eye]
    for _ in range(n):
        powers.append(compose(r, powers[-1]))
    reps = torch.stack([b for a in powers[:-1] for b in (a, compose(a, s))])
    ids = torch.arange(2 * n)
    table = multiply(ids[:, None], ids[None, :], n)

    def errors(delta):
        return {
            key: summary(torch.linalg.matrix_norm(x))
            for key, x in (("linear", delta[..., :3]), ("write", delta[..., 3:]))
        }

    return {
        "product": errors(compose(reps[:, None], reps[None, :]) - reps[table]),
        "direct": [errors(a - reps[g]) for a, g in zip(ops, alphabet(n)[0], strict=True)],
        "r_n": errors(powers[n] - eye),
        "s_2": errors(compose(s, s) - eye),
        "r_ri": errors(compose(r, ri) - eye),
        "ri_r": errors(compose(ri, r) - eye),
        "srs": errors(compose(s, compose(r, s)) - ri),
    }


def panel_stats(table, q, start, panel):
    x = torch.as_tensor(panel["x"], dtype=torch.long)
    total = table[x[:, 0]]
    for ids in x[:, 1:].T:
        total = compose(table[ids], total)
    h = total[..., :3] @ start + total[..., 3:]
    read = readout(h, q[x[:, -1]])
    count = len(panel["site"])
    distance = (h[:count] - h[count : 2 * count]).flatten(1).norm(dim=1)
    early = torch.from_numpy(panel["site"] + 1 < x.shape[1] // 4)
    sv = torch.linalg.svdvals(total[..., :3])
    result = {
        "state_norm": summary(h.flatten(1).norm(dim=1)),
        "read_norm": summary(read.norm(dim=1)),
        "word_sigma_min": summary(sv[..., -1]),
        "word_sigma_max": summary(sv[..., 0]),
    }
    for key, mask in (("early", early), ("other", ~early)):
        both = torch.cat((mask, mask))
        result[key] = {
            "pairs": int(mask.sum()),
            "twin_distance": summary(distance[mask]),
            "sigma_min": summary(sv[: 2 * count][both, ..., -1]),
            "sigma_max": summary(sv[: 2 * count][both, ..., 0]),
        }
    return result


@torch.no_grad()
def diagnostics(model, initial, book, law, panels, gates):
    table, q = model.double().transitions(True)
    ops = table[torch.as_tensor(book["tokens"])]
    result = {
        "initial": start_stats(initial),
        "linear_singular_values": torch.linalg.svdvals(ops[..., :3]).tolist(),
        "write_norms": torch.linalg.matrix_norm(ops[..., 3:]).tolist(),
        "beta_final": gates[-1].tolist(),
        "beta_min": float(gates.min()),
        "beta_max": float(gates.max()),
        "saturation": int(((gates == 0) | (gates == 2)).sum()),
        "panels": {
            str(n): panel_stats(table, q, model.start, panel) for n, panel in panels.items()
        },
    }
    if law == "group":
        result["relations"] = relations(ops, len(book["group"]) // 2)
    return result
