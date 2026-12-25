"""E1a-3 scoring and promotion. The indexed fit is a privileged diagnostic only."""

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from data.dihedral import ORDERS, multiply
from data.e1 import WIDTH
from data.e1_floor import graphs, shortcuts, twins

from .e1 import Core, build, decision
from .e1_eval import correct, evaluate, tensors

CHECK = 250
LIMIT = 50000
THRESHOLD = 0.90
GATE_K = 16


RIDGE = 0.001
VARIANT_ARMS = ("SO4x3", "DeltaProduct")


class FloorCore(Core):
    """Only alter the bank load. Query addresses and the pointer payload stay raw."""

    def __init__(self, arm, classes, whitened, clean_encode):
        if arm not in VARIANT_ARMS:
            raise ValueError("unsupported floor variant")
        super().__init__(arm, classes)
        self.whitened = whitened
        self.clean_encode = clean_encode

    def load_bank(self, keys, raw):
        features = raw
        if self.clean_encode:
            features = torch.cat(
                (torch.zeros_like(raw[..., : 2 * WIDTH]), raw[..., 2 * WIDTH :]), -1
            )
        values = torch.cat((raw, self.encode(features)), -1)
        write = keys
        if self.whitened:
            # Solve on the fixed keys. Symmetry gives (G^-1 K)^T V = K^T G^-1 V.
            gram = keys @ keys.transpose(1, 2)
            ridge = RIDGE * torch.eye(keys.size(1), dtype=keys.dtype, device=keys.device)
            write = torch.linalg.solve(gram + ridge, keys)
        return write.transpose(1, 2) @ values, values


def load_overhead(k):
    # Per example. Gram, leading LU term and two triangular solves with WIDTH RHS.
    return 4 * k * k * WIDTH + round(2 * k**3 / 3)


@dataclass
class Gate:
    depth: int = 1
    streak: int = 0
    mastered: int = 0

    def observe(self, scores):
        required = {"current"}
        if self.depth >= 2:
            required.add("fork2")
        if self.depth >= 3:
            required.add("middle3")
        if set(scores) != required or not all(0 <= v <= 1 for v in scores.values()):
            raise ValueError("invalid promotion evidence")
        if self.mastered == 8:
            return False
        self.streak = self.streak + 1 if min(scores.values()) >= THRESHOLD else 0
        if self.streak < 2:
            return False
        self.streak = 0
        self.mastered = self.depth
        self.depth = min(8, self.depth + 1)
        return True


def exact_logits(model, batch, x, q):
    lengths = torch.as_tensor(batch.lengths, device=x.device)
    route = torch.as_tensor(batch.route, device=x.device)
    last = route.gather(1, lengths[:, None] - 1)
    trace = model(x, q, forced=torch.where(route >= 0, route, last))
    return trace.logits[torch.arange(len(x), device=x.device), lengths - 1]


def exact_step(model, opt, batch, device):
    model.train()
    opt.zero_grad(set_to_none=True)
    logits = exact_logits(model, batch, *tensors(batch, device))
    loss = F.cross_entropy(logits, torch.as_tensor(batch.answer, device=device))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return {"loss": loss.item(), "grad": norm.item()}


def exact_cost(arm, law, k):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(97)
        m = build(arm, 2 * ORDERS[law])
        batch = graphs(25, law, k, [1, 2])
        x, q = tensors(batch, "cpu")
        with FlopCounterMode(display=False) as counter:
            logits = exact_logits(m, batch, x, q)
            forward = counter.get_total_flops() // 2
            F.cross_entropy(logits, torch.from_numpy(batch.answer)).backward()
            return {"train": counter.get_total_flops() // 2, "forward": forward}


def pair_mean(prob):
    a, b = np.split(prob, 2)
    return float((a * b).mean())


def summarize(batch, law, hits, paired):
    out = {}
    for name, value in {**shortcuts(batch, law), **hits}.items():
        out[name] = float(value.mean())
        if paired:
            out[name + "_both"] = pair_mean(value)
    if np.all(batch.lengths == 2):
        op = batch.fields[np.arange(len(batch.start))[:, None], batch.route[:, :2], 0]
        reversed_order = multiply(op[:, 0], op[:, 1], ORDERS[law])
        mask = reversed_order != batch.answer
        out["noncommuting_n"] = int(mask.sum())
        for name, value in hits.items():
            out[name + "_noncommuting"] = float(value[mask].mean()) if mask.any() else None
    return out


@torch.no_grad()
def check(model, batch, law, device, exact=False, paired=False):
    model.eval()
    x, q = tensors(batch, device)
    if exact:
        logits = exact_logits(model, batch, x, q)
        step = None
    else:
        trace = model(x, q)
        if trace.hazard is not None and not torch.isfinite(trace.hazard).all():
            raise ValueError("nonfinite STOP")
        logits, step, _ = decision(trace)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    ok = correct(logits, torch.as_tensor(batch.answer, device=device)).cpu().numpy()
    result = summarize(batch, law, {"indexed" if exact else "auto": ok}, paired)
    result["n"] = len(ok)
    result["first_stop"] = None if step is None else float((step == 1).double().mean())
    return result


@torch.no_grad()
def promotion(model, law, seed, update, gate, device):
    # Independent namespaces for fresh advancement checks and sealed tests.
    depth = gate.depth
    prefix = [seed, 31, update, depth]
    current = graphs([*prefix, 0], law, GATE_K, np.full(96, depth))
    readings = {"current": check(model, current, law, device)}
    scores = {"current": readings["current"]["auto"]}
    for d, key in ((2, "fork2"), (3, "middle3")):
        if depth >= d:
            b = twins([*prefix, d], law, GATE_K, d)
            readings[key] = check(model, b, law, device, paired=True)
            scores[key] = readings[key]["auto_both"]
    advanced = gate.observe(scores)
    return {
        "tested": depth,
        "advanced": advanced,
        "next_depth": gate.depth,
        "mastered": gate.mastered,
        "streak": gate.streak,
        "scores": scores,
        "readings": readings,
    }


@torch.no_grad()
def final_panel(model, arm, batch, law, device, paired, exact):
    if exact:
        model.eval()
        logits = exact_logits(model, batch, *tensors(batch, device))
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite diagnostic")
        arrays = {**vars(batch), "exact_logits": logits.cpu().numpy()}
        ok = correct(logits, torch.as_tensor(batch.answer, device=device)).cpu().numpy()
        hits = {"indexed": ok}
        row = {"n": len(ok)}
    else:
        row, arrays = evaluate(arm, model, batch, device, paired)
        b = np.arange(len(batch.start))
        last = batch.lengths - 1
        if "hazard" in arrays:
            stop = arrays["hazard"] >= 0
            chosen = np.where(stop.any(1), stop.argmax(1), stop.shape[1] - 1)
            views = {
                "auto": arrays["logits"][b, chosen],
                "true_time": arrays["logits"][b, last],
                "indexed": arrays["indexed_logits"][b, last],
            }
            if "key_logits" in arrays:
                views["true_key"] = arrays["key_logits"][b, last]
        else:
            views = {"auto": arrays["logits"][:, 0], "path_only": arrays["path_only_logits"]}
        hits = {}
        for name, z in views.items():
            unique = (z == z.max(1, keepdims=True)).sum(1) == 1
            hits[name] = unique & (z.argmax(1) == batch.answer)
        if not np.isclose(hits["auto"].mean(), row["accuracy"]):
            raise ValueError("inconsistent decision")
        # Paired differences on the same examples, in intervention order.
        if "true_time" in hits:
            keys = [key for key in ("auto", "true_time", "true_key", "indexed") if key in hits]
            for a, c in itertools.pairwise(keys):
                row[f"{a}_to_{c}"] = {
                    "rescued": int((~hits[a] & hits[c]).sum()),
                    "lost": int((hits[a] & ~hits[c]).sum()),
                }
    arrays.update({"hit_" + name: v for name, v in hits.items()})
    row["scores"] = summarize(batch, law, hits, paired)
    return row, arrays
