"""256-step AdamW fits for activation reconstruction adapters (zero CE) and CE baseline."""

import json
import math
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..bench import require
from ..s1_model import Questions
from ..stage2.bridge import read as bridge_read
from ..stage2_h2.bridge import rate
from ..stage2_single_fact.inference import fence
from .adapters import fresh_ce_baseline, param_count, recon_loss, state_pin, verify_zero_init
from .protocol import BATCH, FIT_CAP_S, FIT_SEED, STEPS


def _optimizer(module):
    decay = []
    no_decay = []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith("b") or name.endswith("bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": 0.01})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=0.001, betas=(0.9, 0.999), eps=1e-8)


def _save_and_verify(module, path):
    tensors = {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}
    save_file(tensors, path)
    loaded = load_file(path, device="cpu")
    require(
        set(loaded) == set(tensors)
        and all(
            loaded[k].dtype == tensors[k].dtype and torch.equal(loaded[k], tensors[k])
            for k in tensors
        ),
        f"saved weights drift {path.name}",
    )


def fit_recon(
    name,
    module,
    donor_x,
    target_y,
    out,
    deadline,
    *,
    steps=STEPS,
    batch_size=BATCH,
    cap=FIT_CAP_S,
):
    """Fit ResidualRecon or KVRecon strictly by normalized MSE + (1 - cos); zero lm_head CE."""
    require(
        len(donor_x) == len(target_y) and len(donor_x) >= batch_size and len(donor_x) % batch_size == 0,
        f"invalid recon training size for {name}",
    )
    n_batches = len(donor_x) // batch_size
    verify_zero_init(module, donor_x[: min(8, len(donor_x))])
    initial_pin = state_pin(module)
    opt = _optimizer(module)
    device = donor_x.device
    cuda = device.type == "cuda"
    if cuda:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    rows = []
    log_path = out / f"{name}.jsonl"
    with log_path.open("x") as stream:
        fence(device)
        start = monotonic()
        if cuda:
            begin.record()
        for i in range(steps):
            j = i % n_batches
            lo, hi = j * batch_size, (j + 1) * batch_size
            lr = rate("C", i)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            pred = module(donor_x[lo:hi])
            loss = recon_loss(pred, target_y[lo:hi])
            require(torch.isfinite(loss), f"nonfinite recon loss {name}")
            loss.backward()
            grad_sq = sum(float(p.grad.detach().float().square().sum().item()) for p in module.parameters())
            grad = math.sqrt(grad_sq)
            require(math.isfinite(grad) and grad > 0, f"zero or invalid gradient {name} step {i + 1}")
            if i == 0:
                require(
                    module.B.grad.norm().item() > 0 and module.b.grad.norm().item() > 0,
                    f"lora step-1 gradient vanished for {name}",
                )
            elif i == 1:
                require(module.A.grad.norm().item() > 0, f"lora step-2 A gradient vanished for {name}")
            opt.step()
            for p in module.parameters():
                require(torch.isfinite(p).all(), f"nonfinite param {name}")
            fence(device)
            elapsed = monotonic() - start
            rec = {
                "step": i + 1,
                "pass_index": i // n_batches,
                "batch": j,
                "lr": lr,
                "loss": float(loss.item()),
                "gradient": grad,
                "examples": batch_size,
                "elapsed_s": elapsed,
            }
            rows.append(rec)
            print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
            require(elapsed <= cap and monotonic() < deadline, f"fit deadline {name}")
        if cuda:
            end.record()
        fence(device)
        seconds = monotonic() - start

    event_s = begin.elapsed_time(end) / 1000 if cuda else None
    if steps == STEPS:
        require(math.isclose(math.fsum(r["lr"] for r in rows), 0.130, abs_tol=1e-14), "lr mass")
    require(
        seconds <= cap and rows == list(map(json.loads, log_path.read_text().splitlines())),
        f"fit log drift {name}",
    )
    module.zero_grad(set_to_none=True)
    module.eval().requires_grad_(False)
    final_pin = state_pin(module)
    require(final_pin != initial_pin, f"unchanged recon fit {name}")

    weights_path = out / f"{name}.safetensors"
    _save_and_verify(module, weights_path)
    pass_loss = [
        math.fsum(r["loss"] for r in rows[k : k + n_batches]) / min(n_batches, len(rows) - k)
        for k in range(0, len(rows), n_batches)
    ]
    return module, {
        "arm": name,
        "objective": "norm_mse_plus_cos",
        "uses_lm_head_ce": False,
        "initial": initial_pin,
        "final": final_pin,
        "params": param_count(module),
        "steps": len(rows),
        "examples": sum(r["examples"] for r in rows),
        "initial_loss": rows[0]["loss"],
        "final_loss": rows[-1]["loss"],
        "pass_loss": pass_loss,
        "seconds": seconds,
        "cuda_event_s": event_s,
    }


def fit_ce_baseline(
    model,
    h26_neutrals,
    neutral_indices,
    ce_signals,
    golds,
    out,
    deadline,
    *,
    steps=STEPS,
    batch_size=BATCH,
    cap=FIT_CAP_S,
):
    """Fit V1 block-26 Relative linear readout with copy-only CE on N_train."""
    n = len(ce_signals)
    require(
        n == len(golds) == len(neutral_indices) and n >= batch_size and n % batch_size == 0,
        "invalid ce baseline batch size",
    )
    n_batches = n // batch_size
    torch.manual_seed(FIT_SEED)
    bridge = fresh_ce_baseline(model)
    initial_pin = state_pin(bridge)
    initial_w = bridge.weight.detach().clone()
    w = bridge.weight
    opt = _optimizer(bridge)
    device = model.device
    seq_len = h26_neutrals.size(1)
    pos = torch.arange(seq_len, device=device, dtype=torch.long).expand(batch_size, -1)
    ends = torch.full((batch_size,), seq_len - 1, device=device, dtype=torch.long)
    cuda = device.type == "cuda"
    if cuda:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    rows = []
    name = "CE-BASELINE"
    log_path = out / f"{name}.jsonl"
    with log_path.open("x") as stream:
        fence(device)
        start = monotonic()
        if cuda:
            begin.record()
        for i in range(steps):
            j = i % n_batches
            lo, hi = j * batch_size, (j + 1) * batch_size
            lr = rate("C", i)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            h_batch = h26_neutrals[neutral_indices[lo:hi]]
            q = Questions(h_batch, pos, ends)
            logits, _ = bridge_read(model, q, "L", bridge, ce_signals[lo:hi])
            ce = F.cross_entropy(logits, golds[lo:hi])
            require(torch.isfinite(ce), "nonfinite CE-BASELINE loss")
            ce.backward()
            grad = float(w.grad.norm().item())
            require(math.isfinite(grad) and grad > 0, "invalid CE-BASELINE gradient")
            opt.step()
            require(torch.isfinite(w).all(), "nonfinite CE-BASELINE weight")
            fence(device)
            elapsed = monotonic() - start
            rec = {
                "step": i + 1,
                "pass_index": i // n_batches,
                "batch": j,
                "lr": lr,
                "loss": float(ce.item()),
                "gradient": grad,
                "labels": batch_size,
                "elapsed_s": elapsed,
            }
            rows.append(rec)
            print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
            require(elapsed <= cap and monotonic() < deadline, "fit deadline CE-BASELINE")
        if cuda:
            end.record()
        fence(device)
        seconds = monotonic() - start

    event_s = begin.elapsed_time(end) / 1000 if cuda else None
    if steps == STEPS:
        require(math.isclose(math.fsum(r["lr"] for r in rows), 0.130, abs_tol=1e-14), "lr mass")
    require(
        seconds <= cap and rows == list(map(json.loads, log_path.read_text().splitlines())),
        "CE-BASELINE log drift",
    )
    bridge.zero_grad(set_to_none=True)
    bridge.eval().requires_grad_(False)
    require(not torch.equal(w, initial_w), "unchanged CE-BASELINE fit")
    weights_path = out / f"{name}.safetensors"
    _save_and_verify(bridge, weights_path)
    pass_loss = [
        math.fsum(r["loss"] for r in rows[k : k + n_batches]) / min(n_batches, len(rows) - k)
        for k in range(0, len(rows), n_batches)
    ]
    return bridge, {
        "arm": name,
        "objective": "copy_only_ce",
        "uses_lm_head_ce": True,
        "initial": initial_pin,
        "final": state_pin(bridge),
        "params": param_count(bridge),
        "steps": len(rows),
        "labels": sum(r["labels"] for r in rows),
        "initial_loss": rows[0]["loss"],
        "final_loss": rows[-1]["loss"],
        "pass_loss": pass_loss,
        "relative_l2": float((w - initial_w).norm() / initial_w.norm()),
        "seconds": seconds,
        "cuda_event_s": event_s,
    }
