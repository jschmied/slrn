"""Option D offline cache and downstream communication preflight. No fitting."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from .frozen_study import check, sha


def operator(bank):
    check(bank in (0, 1), "unknown bank")
    table = torch.eye(2).roll(bank, 0)
    for i in range(2):
        check((table @ torch.eye(2)[i]).argmax().item() == i ^ bank, "operator verification")
    return table @ torch.tensor([1.0, 0.0])


def fingerprint(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def load(folder):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2TokenizerFast

    if folder is None:
        torch.manual_seed(891823)
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
        )
        lm = Qwen2ForCausalLM(cfg)
        return lm, lambda s: [ord(c) for c in s]
    pins = json.loads(Path(__file__).with_name("adapter").joinpath("models.json").read_text())[
        "1.5"
    ]
    for file, h in pins["files"].items():
        check(sha(folder / file) == h["sha256"], "receiver pin mismatch")
    tok = Qwen2TokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    lm = Qwen2ForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    return lm, lambda s: tok.encode(s, add_special_tokens=False)


def inject(model, ids, site, marker, delta):
    def write(_module, _args, output):
        value = output.clone()
        value[:, marker] += delta
        return value

    handle = model.model.layers[site].register_forward_hook(write)
    try:
        return model(ids, use_cache=True)
    finally:
        handle.remove()


@torch.inference_mode()
def preflight(folder=None):
    lm, encode = load(folder)
    lm.eval().requires_grad_(False)
    before = fingerprint(lm)
    site = len(lm.model.layers) // 2 - 1
    check(site >= 0 and len(lm.model.layers) - site >= 3, "need two later blocks")
    ids = [encode(str(i)) for i in (0, 1)]
    check(all(len(x) == 1 for x in ids), "one token answers")
    ids = [x[0] for x in ids]
    embedding = lm.get_input_embeddings().weight
    projection = torch.stack([embedding[encode(word)].mean(0) for word in (" zero", " one")])
    rows = []

    def tokens(s):
        return torch.tensor([encode(s)])

    for bank in (0, 1):
        z = operator(bank)
        delta = z @ projection
        prefix = "A machine returns a bit. Read its result here:"
        x = tokens(prefix)
        native = lm(x, use_cache=True)
        for arm in ("zero", "latent", "swap", "text", "tool", "adapter", "head"):
            shift = torch.zeros_like(delta)
            extra = ""
            if arm == "latent":
                shift = delta
            if arm == "swap":
                shift = operator(1 - bank) @ projection
            if arm == "adapter":
                # Same two-row map. Dense read of the flattened public bank.
                shift = torch.eye(2).roll(bank, 0).flatten()[::2] @ projection
            if arm == "text":
                extra = " " + str(int(z.argmax()))
            if arm == "tool":
                extra = " Tool returned " + str(int(z.argmax()))
            pre = tokens(prefix + extra)
            marker = pre.size(1) - 1
            cached = inject(lm, pre, site, marker, shift)
            if arm == "zero":
                torch.testing.assert_close(cached.logits, native.logits, atol=0, rtol=0)
            for k in range(len(lm.model.layers)):
                for a, b in zip(native.past_key_values[k], cached.past_key_values[k], strict=True):
                    if not extra and (k <= site or arm == "zero"):
                        check(torch.equal(a, b), "upstream mutation")
                    if not extra and k > site:
                        torch.testing.assert_close(a[:, :, :-1], b[:, :, :-1], atol=0, rtol=0)
            if arm == "latent":
                check(
                    any(
                        not torch.equal(a, b)
                        for a, b in zip(
                            native.past_key_values[site + 1],
                            cached.past_key_values[site + 1],
                            strict=True,
                        )
                    ),
                    "no downstream effect",
                )
            # Cache sealed before either final instruction exists.
            for flip in (0, 1):
                suffix = tokens(
                    "\n"
                    + ("Invert" if flip else "Keep")
                    + " the bit. Reply with just the resulting digit:"
                )
                cache = copy.deepcopy(cached.past_key_values)
                incremental = lm(suffix, past_key_values=cache, use_cache=True)
                full = inject(lm, torch.cat((pre, suffix), 1), site, marker, shift)
                a = incremental.logits[0, -1]
                b = full.logits[0, -1]
                torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)
                check(a.argmax() == b.argmax(), "greedy mismatch")
                check(cached.past_key_values.get_seq_length() == pre.size(1), "cache alias")
                answer = (bank ^ int(arm == "swap")) ^ flip
                pair = a[ids].clone()
                if arm == "head":
                    pair += delta @ projection.T
                rows.append(
                    {
                        "arm": arm,
                        "bank": bank,
                        "flip": flip,
                        "answer": answer,
                        "choice": int(pair.argmax()),
                        "max_error": float(abs(a - b).max()),
                    }
                )
    check(
        fingerprint(lm) == before and all(p.grad is None for p in lm.parameters()),
        "receiver changed",
    )
    return {
        "model": "tiny-random" if folder is None else "pinned-1.5",
        "site": site,
        "hash": before,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    print(json.dumps(preflight(parser.parse_args().local), indent=1))
