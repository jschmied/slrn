"""Keep a compact per-question record beside the separate raw archives."""

import numpy as np

from ..bench import require
from ..p3_kv.capture import pack
from ..stage0 import sha


def take(x, j):
    return np.take_along_axis(x, j[..., None], -1)[..., 0]


def compact(raw, shared):
    record = {}
    for side in sorted({k.split("/")[0] for k in raw if k.endswith("/logits")}):
        prefix = side + "/"
        label = {"edited": "edited", "row": "edited", "wrong": "z"}.get(side, "y")
        j = shared[label]
        x = raw[prefix + "logits"].astype(float)
        val = take(x, j)
        peak = x.max(-1)
        log_z = peak + np.log(np.exp(x - peak[..., None]).sum(-1))
        top = raw[prefix + "top"]
        require(
            np.array_equal(top == shared["values"][j], raw[prefix + "rank"] == 1), "full rank drift"
        )
        record.update(
            {
                prefix + k: v
                for k, v in {
                    "full": top.astype(np.int32),
                    "list": x.argmax(-1).astype(np.int16),
                    "full_loss": raw[prefix + "log_z"] - val,
                    "list_loss": log_z - val,
                    "preference": np.sign(take(x, shared["y"]) - take(x, shared["z"])).astype(
                        np.int8
                    ),
                }.items()
            }
        )
    return record


def archive(root, name, raw, shared, files):
    path = root / (name + ".npz")
    packed = pack(raw)
    with path.open("xb") as f:
        np.savez(f, index=shared["index"], **packed)
    files[path.name] = sha(path)
    return compact(raw, shared)


def join(records, index):
    return {
        "index": index,
        **{name + "/" + k: v for name, rec in records.items() for k, v in rec.items()},
    }


def split(data, index):
    require(np.array_equal(index, data["index"]), "order drift")
    records = {}
    for key, v in data.items():
        if key == "index":
            continue
        name, field = key.split("/", 1)
        require(v.shape == (len(index), 8) and np.isfinite(v).all(), "score shape")
        records.setdefault(name, {})[field] = v
    return records
