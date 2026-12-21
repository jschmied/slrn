# SLRN-Adapter stage 0 · frozen Qwen development gate

> **Version note.** This is the original protocol at `20fa335`. See the
> [revision 5 results](adapter-stage0-r5-results.md) and the [revision 6
> amendment](adapter-r6.md) for the current renderer, costs and interpretation.
> The commands below use the renderer of the checked-out revision. Use a
> fresh output root for each revision.

This implements revision 5, SHA-256
`e1cbaf01369d35ed3a063c458eab7172722e07d581ef4d7df3cc7f340a021ebe`,
sections 3, 4.7, 6 and 11. The question is whether a frozen full-context
reference can retrieve and revise these randomized bindings. No training,
optimizer, adapter selection, test split, confirmation split or stage 1 runs.

## Locked decision

Run Qwen2.5-0.5B-Instruct first. Both cells use G = 512 and 512 dev
histories. **Each** of N = 16 (primary) and N = 32 must meet **both** floors
on the restricted 512-word score space, using unrounded counts.

- Original accuracy ≥ 80%, at least 3,277 of 4,096 answers per cell.
- Strict switches ≥ 80%, at least 410 of 512 histories per cell. For
  the changed key only, require the original top-1 to equal the original
  value and the edited top-1 to equal the replacement in the same history.
  Seven unchanged answers cannot earn a switch.

A complete primary miss yields `try_1.5`. Only then acquire and try the
1.5B fallback once on the same histories and thresholds. The loader
rechecks the primary manifest, evidence hashes, indices and both decisions.
Two misses yield `stop_simplify`. Stop and revisit benchmark design before
any adapter work. A passing candidate must also pass every wiring check
to yield `keep_0.5` or `keep_1.5`. Stop there. A timeout, missing evidence,
invalid score, hash mismatch, wiring failure or other exception is
inconclusive. Preserve the partial directory. It cannot authorize a larger
model. A zero process status alone says nothing about either threshold.

## Histories and scoring

The seed string is `slrn-adapter-r5/dev/{N}/{index}` for indices 0–511.
Every two-word name uses the dev consonant pool. Other splits reserve
disjoint pools. Draw groups of two names × two of sixteen code relations,
then shuffle all facts. Each key occurs once, with exactly one same-name
foil and one same-relation foil. Draw labels independently with replacement
from `slrn/adapter/values.txt`. Ask two distinct questions per write-age
quarter in shuffled order. Change one queried value to a different word,
128 edits per quarter per cell. Use the same filler, gap, positions and
questions in each pair. The generator is independent of model predictions.

The renderer checks every leading-space label ID in context, fact offsets,
template text, whole-prompt tokenization, the 512-token gap, the one-ID
edit and the appended answer boundary without truncation. The assistant
prefill ends in `Answer:`. The gold label is used for validation and scoring
only. The longest isolated inputs were 803 and 1,046 tokens. Both tokenizer
snapshots produced the same digest over ordered value IDs and rendered rows,
`f5a22654a795926754c1922566e1befee5dd5df61f8d8bf08c81aeeb32888a59`.

For the full-context reference, process both versions in a batch with
separate causal KV, including the gap. Reuse each prefix once for its eight
questions. A packed suffix pass resets position IDs to the end of that
prefix for each question. Each row sees the prefix and only its own causal
branch. Project just the eight final delimiters per variant. No generated
answers or attention between questions. Tests compare all sixteen logits
vectors against isolated forwards on a tiny Qwen2 and perturb one branch.

Report restricted and full-vocabulary original accuracy, switches, flips on
the other seven keys and mean answer NLL on both versions. Restricted chance
is 1/512. Under independence, full-vocabulary accuracy is at most 1/512.
An unchanged prediction cannot switch to a distinct replacement. Restricted
recall alone does not demonstrate free generation.

## Wiring after a pass

Use the first N = 16 dev pair and its changed question. Use frozen BF16
Qwen in eval mode, no drafts or generation. Tap after one-based layer 12
(14 for 1.5B), with the next layer's input RMSNorm. The write forward stops
there. Read only the value positions into FP32 projections and one zeroed
64 × 64 state per history (128 × 128 for 1.5B). The fallback changes the
state budget. Skip gap computation for this probe and shift suffix positions
by the full write and gap length. Only state and positional metadata cross
into a clean suffix forward. No prefix KV enters that path.

Use random linear initialization with seed 3883 per arm, alpha and scale
one, normalized keys and queries with epsilon 1e-6. ADD0 shares the key
projection and writes tanh(value)/4 without a value bias. GADD and GDELTA
start identically with separate queries, biased values and sigmoid gate
0.1. GDELTA subtracts the current prediction before its gated outer product.
There is no head-copy initialization or fitted calibration in this probe.

- Require empty scans to reset to zero, stock, bypass and active zero-state
  final logits to match byte for byte, and a nonzero state to change logits.
  Changing the previous batch row must change that row and leave the fixed
  row bit-identical.
- Compare batched states to an independent per-history serial scan for
  every arm. Reverse already-extracted tuples with the same query. ADD0
  and GADD reads must agree. Use worst per-history Frobenius difference
  divided by reference norm floored at 1e-12, maximum 1e-5. Record the
  GDELTA read difference as a diagnostic with no directional requirement.
- Backpropagate one full-vocabulary answer cross-entropy per arm. Every
  adapter tensor must have finite positive gradient norm. Backbone gradients
  must remain absent. No step or weight update.

## Pinned inputs and cost before execution

Use Python 3.12, torch 2.15.0 (GB10 CUDA build), transformers 4.57.3,
tokenizers 0.22.1, huggingface-hub 0.36.0, safetensors 0.7.0 and Jinja2
3.1.6. Install the project's `adapter,test` extras in the queue environment.
Use only these four files in a local snapshot directory per candidate,
`config.json`, `tokenizer.json`, `tokenizer_config.json` and
`model.safetensors`. The tokenizer shares the model revision.
`slrn/adapter/models.json` pins every length and SHA-256. The runner is offline.

| Qwen/Qwen2.5 candidate | HF revision | Download bytes | Estimated GB10 minutes |
| --- | --- | ---: | ---: |
| 0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` | 995,137,433 | 6–18 |
| 1.5B-Instruct, conditional | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 3,094,506,754 | 12–36 |

Per candidate, 957,168 + 1,203,876 = 2,161,044 reference token positions
and 16,384 scored answers. A pass adds 986 probe forward positions including
partial layers and three 20-token suffix backwards. Planning assumes
2–6k and 1–3k effective positions/s respectively, excluding setup.
These are estimates. Cap combined GPU occupancy at 78 minutes through the
dispatcher. Keep the existing queue guards and external co-residency logs.

## Commands and receipts

Run the offline checks first. The plan needs only the three small files.

```sh
python -m pytest -q tests/test_adapter_stage0.py
python -m slrn.adapter.stage0 --size 0.5 --snapshot "$SMALL" --out "$RUN/plan" --plan
```

Submit the primary command through the guarded GB10 queue. Use a fresh
output directory. Inspect `report.json` before scheduling anything else.

```sh
python -m slrn.adapter.stage0 --size 0.5 --snapshot "$SMALL" --out "$RUN/primary"
```

Only for a verified `try_1.5` within the remaining budget, submit separately.

```sh
python -m slrn.adapter.stage0 --size 1.5 --snapshot "$LARGE" --primary "$RUN/primary" --out "$RUN/fallback"
```

Keep `plan.json`, both `dev-N.jsonl` files, both `cell-N.json` summaries,
the final `report.json`, command, source commit, logs, status and queue
telemetry. Records include both versions' predictions and NLLs in each
score space. Join the index to the deterministic draw to recover labels.
The report includes source hashes, library versions, torch commit,
per-cell positions/s including scoring and logging, and CUDA peak allocated
and reserved bytes. These allocator counters exclude other processes.
