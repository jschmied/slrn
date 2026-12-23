"""Cache one actual retrieval and reuse it across the crossed readouts."""

import numpy as np
import torch

from ..bench import require
from ..s1_model import gather
from ..stage2.bridge import read
from ..stage2_intermediate.trace import relative
from ..stage2_single_fact.inference import store
from ..stage2_trace.capture import project
from ..stage2_value_position.inference import digest_arrays, prefix_hash

CELLS = tuple(f"{fit}/{v}" for fit in "AIJP" for v in "AI")


@torch.no_grad()
def evaluate(model, batch, readers, values, row):
    gold = batch.gold
    site = "L"
    q = batch.paths[site]
    for cell in CELLS:
        source, v = cell.split("/")
        signal = batch.signals[v]
        bridge = readers[f"L/{source}"]
        key = f"L/{cell}/"
        row[key + "prefix"] = prefix_hash(q)
        row[key + "input"] = digest_arrays(store(signal))
        row[key + "weight"] = digest_arrays(store(bridge.weight))
        logits, _ = read(model, q, site, bridge, signal)
        if v == "A":
            live = logits
        else:
            same = (batch.signals["A"] == signal).all(-1).flatten()
            require(torch.equal(live[same], logits[same]), "equal signal logits drift")
        row[key + "logits"] = digest_arrays(store(logits))
        fields = project(logits, gold.flatten(), values)
        top = logits.amax(1)
        fields["ties"] = (logits == top[:, None]).sum(1)
        fields["top_logit"] = top
        other, idx = logits.scatter(1, gold.reshape(-1, 1), -torch.inf).max(1)
        fields["other"] = other
        fields["other_id"] = idx
        fields["margin"] = fields["gold"] - other
        changed = bridge(q.hidden, None, (signal, q.ends))
        fields["relative"] = relative(gather(changed, q.ends), gather(q.hidden, q.ends))
        for k, t in fields.items():
            row[key + k] = store(t.reshape_as(gold))
    for site, q in batch.paths.items():
        require(np.array_equal(prefix_hash(q), row[site + "/clean"]), "mutated prefix")
