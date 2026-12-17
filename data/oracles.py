"""Causal CPU references. Consume only public data, never sample metadata."""

from collections.abc import Mapping, Sequence

import torch

from .synthetic import FILLER, IGNORE, QUERY, TIME, WRITE


def _events(public: Mapping[str, torch.Tensor]):
    fields = [public[name].tolist() for name in ("kind", "key", "value", "lag")]
    for t, (kind, key, value, lag) in enumerate(zip(*fields, strict=True)):
        if kind not in (WRITE, QUERY, FILLER):
            raise ValueError("invalid event")
        if not (0 <= key <= TIME and 0 <= value < 256):
            raise ValueError("invalid payload")
        if (kind != WRITE and value) or (kind != QUERY and lag) or (kind == FILLER and key):
            raise ValueError("unexpected public payload")
        yield t, kind, key, value, lag


def dictionary_oracle(public: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Last write wins. A query before the first matching write is invalid."""
    memory = {}
    out = torch.full_like(public["kind"], IGNORE)
    for t, kind, key, value, lag in _events(public):
        if lag or key == TIME:
            raise ValueError("invalid A-K key or lag")
        if kind == WRITE:
            memory[key] = value
        elif kind == QUERY:
            if key not in memory:
                raise ValueError("unwritten key")
            out[t] = memory[key]
    return out


def temporal_oracle(public: Mapping[str, torch.Tensor]) -> torch.Tensor:
    history = [None] * len(public["kind"])
    out = torch.full_like(public["kind"], IGNORE)
    for t, kind, key, value, lag in _events(public):
        if kind != FILLER and key != TIME:
            raise ValueError("expected TIME")
        if kind == WRITE:
            history[t] = value
        elif kind == QUERY:
            if not 1 <= lag <= t or history[t - lag] is None:
                raise ValueError("offset does not address a past write")
            out[t] = history[t - lag]
    return out


# Raw B stream, with separate marker, key and value positions. No packed
# binding or synthetic event features reach the B adapter.
B_TOY = (
    "WRITE",
    5,
    0,
    "FILLER",
    "WRITE",
    17,
    255,
    "QUERY",
    5,
    "WRITE",
    5,
    23,
    "QUERY",
    17,
    "QUERY",
    5,
)


def b_oracle(tokens: Sequence[str | int]) -> torch.Tensor:
    out = torch.full((len(tokens),), IGNORE, dtype=torch.long, device="cpu")
    memory = {}
    pos = 0
    while pos < len(tokens):
        marker = tokens[pos]
        pos += 1
        if marker == "FILLER":
            continue
        if marker not in ("WRITE", "QUERY") or pos >= len(tokens):
            raise ValueError("invalid or truncated B event")
        key = tokens[pos]
        if not isinstance(key, int) or not 0 <= key < TIME:
            raise ValueError("invalid B key")
        if marker == "WRITE":
            pos += 1
            if pos >= len(tokens) or not isinstance(tokens[pos], int) or not 0 <= tokens[pos] < 256:
                raise ValueError("missing or invalid B value")
            memory[key] = tokens[pos]
        else:
            if key not in memory:
                raise ValueError("unwritten B key")
            out[pos] = memory[key]
        pos += 1
    return out
