"""Isolated records in physical order. No history or readout is needed."""

from dataclasses import dataclass

import torch

from ..bench import require
from ..s1_model import blocks, gather, norm, padded, tap
from ..selection.probes import unit


@dataclass(frozen=True)
class Record:
    stem: tuple[int, ...]
    value: int


@dataclass(frozen=True)
class Bank:
    start: int
    keys: torch.Tensor
    values: torch.Tensor

    def copy(self):
        return Bank(self.start, self.keys.clone(), self.values.clone())


@dataclass(frozen=True)
class Layout:
    header: tuple[int, ...]
    wrapper: tuple[int, ...]
    period: int
    labels: tuple[int, ...]

    def key(self, r):
        return self.wrapper + r.stem

    def value(self, r):
        return self.header + r.stem + (r.value, self.period)

    def changed(self, r):
        return Record(r.stem, self.labels[(self.labels.index(r.value) + 1) % len(self.labels)])


class Writer:
    def __init__(self, model, head, probes, layout):
        self.model = model
        self.head = head
        self.address = probes["address"]
        self.mean = probes["COMMON"]["v_mean"]
        self.layout = layout
        self.device = model.device
        self.width = head.value.out_features
        self.vocab = model.config.vocab_size
        self.labels = frozenset(layout.labels)
        require(
            not model.training
            and not head.training
            and self.width == self.address["query"].size(0),
            "writer configuration",
        )

    def validate(self, groups):
        require(bool(groups), "empty batch")
        for records, start in groups:
            require(
                type(start) is int and start >= 0 and bool(records), "empty bank or invalid start"
            )
            for r in records:
                require(
                    isinstance(r, Record)
                    and isinstance(r.stem, tuple)
                    and bool(r.stem)
                    and all(type(t) is int and 0 <= t < self.vocab for t in r.stem)
                    and type(r.value) is int
                    and r.value in self.labels
                    and start + len(self.layout.wrapper) + len(r.stem)
                    <= self.model.config.max_position_embeddings
                    and len(self.layout.header) + len(r.stem) + 2
                    <= self.model.config.max_position_embeddings,
                    "malformed record",
                )

    def _encode(self, rows, starts=None):
        base = self.model.model
        ids = padded(rows, self.device)
        offsets = torch.arange(ids.size(1), device=self.device)
        if starts is None:
            pos = offsets[None].expand(len(rows), -1)
        else:
            pos = torch.tensor(starts, device=self.device)[:, None] + offsets
        delta = 2 if starts is None else 1
        ends = torch.tensor([len(row) - delta for row in rows], device=self.device)
        h = blocks(
            base,
            base.layers[: tap(self.model)],
            base.embed_tokens(ids),
            pos,
            suffix=starts is not None,
        )
        return norm(self.model)(gather(h, ends))

    def _keys(self, groups):
        rows = [self.layout.key(r) for records, _ in groups for r in records]
        starts = [s for records, s in groups for _ in records]
        x = self._encode(rows, starts)
        return unit(x, self.address["query_mean"], self.address["query"]).bfloat16()

    def _values(self, groups):
        rows = [self.layout.value(r) for records, _ in groups for r in records]
        x = self._encode(rows)
        return (self.head.value(x.float()) - self.mean).bfloat16()

    def check_bank(self, bank):
        require(
            isinstance(bank, Bank) and type(bank.start) is int and bank.start >= 0, "invalid bank"
        )
        k, v = bank.keys, bank.values
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.layout == torch.strided
                and t.ndim == 2
                and t.size(0) > 0
                and t.size(1) == self.width
                and t.dtype == torch.bfloat16
                and t.device == self.device
                and t.is_contiguous()
                and not t.requires_grad
                and t.untyped_storage().nbytes() == t.nbytes
                for t in (k, v)
            )
            and k.shape == v.shape
            and k.data_ptr() != v.data_ptr(),
            "invalid bank layout",
        )

    def pack(self, groups, keys, values):
        banks = []
        offset = 0
        for records, start in groups:
            end = offset + len(records)
            # A returned bank must never keep another bank's allocation alive.
            banks.append(Bank(start, keys[offset:end].clone(), values[offset:end].clone()))
            offset = end
        require(offset == len(keys) == len(values), "offset drift")
        return banks

    @torch.no_grad()
    def write_batch(self, groups):
        """Encode a sequence of (records, address start) pairs."""
        self.validate(groups)
        return self.pack(groups, self._keys(groups), self._values(groups))

    def write_many(self, records, start):
        return self.write_batch([(records, start)])[0]

    def write(self, record, start):
        bank = self.write_many((record,), start)
        return bank.keys[0], bank.values[0]

    @torch.no_grad()
    def replace(self, bank, index, record):
        self.check_bank(bank)
        require(type(index) is int and 0 <= index < len(bank.keys), "invalid index")
        k, v = self.write(record, bank.start)
        require(
            all(
                x.shape == (self.width,)
                and x.device == self.device
                and x.dtype == torch.bfloat16
                and torch.isfinite(x).all()
                and x.any()
                for x in (k, v)
            ),
            "invalid replacement",
        )
        bank.keys[index].copy_(k)
        bank.values[index].copy_(v)
        return bank
