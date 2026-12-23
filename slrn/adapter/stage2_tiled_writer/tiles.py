"""Private module shells share only frozen parameters and untouched submodules."""

from collections import Counter
from copy import copy

import torch
import torch.nn.functional as F

from ..bench import require
from ..s1_model import tap
from ..stage2_batched_writer.writer import Writer

TOKEN = 512
HEAD = 256
PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


class Ledger:
    def __init__(self):
        self.stream = None
        self.calls = Counter()

    def drain(self):
        names = (
            "stream",
            "operation",
            "shape",
            "stride",
            "dtype",
            "tile",
            "in_features",
            "out_features",
            "bias",
            "alignment_residue",
            "tiles",
            "unused",
            "scratch_bytes",
        )
        rows = [dict(zip(names, values, strict=True), count=n) for values, n in self.calls.items()]
        self.calls.clear()
        for row in rows:
            for field in ("shape", "stride", "alignment_residue"):
                row[field] = list(row[field])
        return rows


def tiled(x, weight, bias, tile, ledger, name):
    """Padding exists only inside a single linear operation."""
    d = x.size(-1)
    flat = x.contiguous().view(-1, d)
    n = len(flat)
    require(n > 0 and d == weight.size(1), "invalid linear input")
    parts = []
    align = set()
    unused = (-n) % tile
    for start in range(0, n, tile):
        piece = flat[start : start + tile]
        real = len(piece)
        if real < tile:
            scratch = flat.new_zeros((tile, d))
            scratch[:real].copy_(piece)
            piece = scratch
        align.add(piece.data_ptr() % 256)
        require(piece.shape == (tile, d) and piece.stride() == (d, 1), "linear tile layout")
        y = F.linear(piece, weight, bias)
        parts.append(y[:real] if real == tile else y[:real].clone())
    if x.is_cuda:
        require(align == {0}, "unaligned CUDA linear input")
    ledger.calls[
        (
            ledger.stream,
            name,
            tuple(x.shape),
            tuple(x.stride()),
            str(x.dtype),
            tile,
            d,
            weight.size(0),
            bias is not None,
            tuple(sorted(align)),
            len(parts),
            unused,
            tile * d * x.element_size() if unused else 0,
        )
    ] += 1
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return out.view(*x.shape[:-1], weight.size(0))


class TileLinear(torch.nn.Module):
    def __init__(self, source, ledger, name):
        super().__init__()
        require(isinstance(source, torch.nn.Linear), "unexpected decoder projection")
        self.weight = source.weight
        self.bias = source.bias
        self.ledger = ledger
        self.name = name
        self.eval()

    def forward(self, x):
        return tiled(x, self.weight, self.bias, TOKEN, self.ledger, self.name)


def shell(src):
    dst = copy(src)
    dst._modules = src._modules.copy()
    dst._forward_hooks = src._forward_hooks.copy()
    return dst


def private_model(model, ledger):
    private = shell(model)
    private.model = shell(model.model)
    layers = list(model.model.layers)
    for i in range(tap(model)):
        layer = shell(layers[i])
        for group, names in PROJECTIONS.items():
            block = shell(getattr(layer, group))
            for name in names:
                op = TileLinear(getattr(block, name), ledger, f"L{i}/{name}")
                setattr(block, name, op)
            setattr(layer, group, block)
        layers[i] = layer
    private.model.layers = torch.nn.ModuleList(layers)
    return private


class TiledWriter(Writer):
    def __init__(self, model, head, probes, layout):
        super().__init__(model, head, probes, layout)
        self.ledger = Ledger()
        # The reference helpers still see the original model and value head.
        self.encoder = Writer(private_model(model, self.ledger), head, probes, layout)

    def _keys(self, groups):
        self.ledger.stream = "key"
        rows = [self.layout.key(r) for records, _ in groups for r in records]
        starts = [s for records, s in groups for _ in records]
        x = self.encoder._encode(rows, starts)
        y = tiled(
            x.float() - self.address["query_mean"],
            self.address["query"],
            None,
            HEAD,
            self.ledger,
            "head",
        )
        return F.normalize(y, dim=-1, eps=1e-6).bfloat16()

    def _values(self, groups):
        self.ledger.stream = "value"
        rows = [self.layout.value(r) for records, _ in groups for r in records]
        x = self.encoder._encode(rows)
        op = self.head.value
        y = tiled(x.float(), op.weight, op.bias, HEAD, self.ledger, "head")
        return (y - self.mean).bfloat16()

    @torch.no_grad()
    def replace(self, bank, index, record):
        self.check_bank(bank)
        identity = bank.start, bank.keys.data_ptr(), bank.values.data_ptr(), len(bank.keys)
        result = super().replace(bank, index, record)
        require(
            result is bank
            and identity
            == (bank.start, bank.keys.data_ptr(), bank.values.data_ptr(), len(bank.keys)),
            "replacement storage drift",
        )
        return result


def accounting(rows, layers, expected=None):
    """Check all seven decoder sites per layer against both gathered projections."""
    totals = Counter()
    census = Counter()
    for r in rows:
        stream, op = r["stream"], r["operation"]
        head = op == "head"
        size = HEAD if head else TOKEN
        shape = r["shape"]
        n = shape[0] if head else shape[0] * shape[1]
        times = r["count"]
        require(
            times > 0
            and stream in ("key", "value")
            and len(shape) == (2 if head else 3)
            and shape[-1] == r["in_features"]
            and r["tile"] == size
            and r["tiles"] * size == n + r["unused"]
            and r["unused"] == (-n) % size
            and r["dtype"] == ("torch.float32" if head else "torch.bfloat16")
            and r["scratch_bytes"] == (size * shape[-1] * (4 if head else 2) if r["unused"] else 0),
            "tile accounting",
        )
        census[(stream, op, tuple(shape[:-1]))] += times
        for field in ("tiles", "unused", "scratch_bytes"):
            totals[field] += r[field] * times
    ops = {
        f"L{i}/{name}" for i in range(layers) for names in PROJECTIONS.values() for name in names
    }
    for stream in ("key", "value"):
        shapes = Counter(
            {s: n for (k, o, s), n in census.items() if k == stream and o == "L0/q_proj"}
        )
        require(bool(shapes), "missing decoder calls")
        if expected is not None:
            require(shapes == Counter(map(tuple, expected[stream])), "call shape drift")
        for shape, times in shapes.items():
            for op in ops:
                census[stream, op, shape] -= times
            census[stream, "head", shape[:1]] -= times
    require(not any(census.values()), "missing or extra operations")
    return dict(totals)
