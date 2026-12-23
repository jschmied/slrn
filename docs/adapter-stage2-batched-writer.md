# Stage 2 · Can one batched pass replace the independent value writer?

Register on `3055376aecb3c230e461912a06de0f022caaede1` before
implementation or candidate measurements. One private engineering
comparison on the frozen GB10. No fit, reader, answer scoring, new
draw, teacher, editing study, capacity study or composition. Stop
for review after the parity and cost report.

The [independent writer](adapter-stage2-independent-writer.md) computes
each of 16 values in a separate pass over a batch of histories. It pads
isolated records to history width. The address path already batches the
pre-value stems. Test a single short value pass and retain a separate
batched key pass. The two paths have different inputs and positions.
Measure both the value cost and the cost of a complete key/value write.

## Evidence and scope

Re-admit both completed receipts, their plans, manifests, linked files,
source pins and upstream dependencies. Check the original model and
tokenizer, COMMON head, address probes and value mean before execution.
The new module may add files. Preserve every pinned source.

| Receipt | Report SHA256 | Linked files |
| --- | --- | ---: |
| iw1 | `8a0cedd2c37bd178eeabaf773e2919fe7fde6689ea42912cf125bc7be11d2a1b` | 21 |
| rf1 | `3dc3a9758957e09af91db4af52bd49d6d5d0cce2c5e24247664d68b41a1fbf54` | 52 |

Require the canonical manifest digests in the same order.

- `08186e086c35a247f92d514b543f3723b1e860ae92837376a0fc4d8a1de24ce6`
- `fd1441a2485747b2fa27e0f3219f91d91ae600916f7b44f56f0f7b6d1e2b6a25`

Use all three panels below in order. Preserve manifest order, including
the original shuffles. Each panel has 16 batches of 16 backgrounds,
16 entries per background and eight queries per background.

| Panel | Archive batches | Reference value padding | Entries | Queries |
| --- | --- | --- | ---: | ---: |
| iw1 items | writer-0…15 | batch maximum nested 64-record width | 4,096 | 2,048 |
| rf1 train | train-0…15 | batch maximum short 16-record width | 4,096 | 2,048 |
| rf1 dev | dev-0…15 | batch maximum short 16-record width | 4,096 | 2,048 |

Use the original I bank only. Keep all unqueried rows. No shifted bank,
fitted projection, optimized reader or filtering by correctness. Keep
test and confirmation closed. The 12,288 entries and 6,144 lookups
measure engineering equivalence on existing inputs.

Use the same offline BF16 SDPA Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, GB10, CUDA and library
versions as the receipts. Use eval mode, no gradients or cache and
highest FP32 matmul precision. Pin code, registration, environment,
weights, manifests, batch order, thresholds and benchmark schedule
before the first forward. Fingerprint frozen state before and after.

## Writer interface

Use validated, tokenized records comprising a stem and a single value
token. The writer owns the fixed header, wrapper and period. For each
bank retain its explicit address start, the original short token count
plus 512 on these panels. A caller supplies this metadata once. Keep
it fixed across writes and replacements. It affects keys only. This
stage makes no claim of invariance to a change in address start.

- `write_many(records, start)` emits an ordered bank for any positive
  count that fits memory. Support batching unequal bank sizes by
  flattening records in bank and slot order and restoring boundaries
  from offsets. Use the same path for a single bank. Never fill unused
  slots with dummy records. Do not specialize the implementation to 16.
- `write(record, start)` encodes one entry through the same path and
  returns its key and value. No history, query, target index or readout
  is an input.
- `replace(bank, index, record)` validates the request, encodes one
  entry using the bank's start and updates only that slot in place.
  Validate both outputs before mutation. Preserve count, order, start,
  storage and all other bits. Reject invalid indices including negative
  ones, empty banks, malformed records and incompatible layouts without
  modifying the bank. No full-bank re-encoding or stored history.

Each bank owns two contiguous BF16 tensors of shape (count, 128).
Require 512 payload bytes per entry, 8,192 for 16. Report auxiliary
metadata and temporary allocations separately. Do not retain padded
buffers, token histories or model caches through views.

## Frozen reference and candidate

Reconstruct both input streams from the saved isolated records and
verified renderer constants. Check all stems against the original
pre-value spans, all value IDs and periods against the writes, and
all independent IDs, lengths and slot order against the archives.
Check iw1's nested correspondence and short writer digest and rf1's
explicit writer sequences. Keep queries, gold answers, target indices
and reference vectors outside the writer.

**Values.** The reference is the existing
`stage2_independent_writer.inference.write_alone` with its exact
saved IDs, positions and slots. It runs each slot across 16 backgrounds
with `suffix=False`. In the candidate, flatten the same records into
one row per entry. Each row is the header through `Records:`, its
own stem, value and period. Reset positions to zero independently.
Right pad with token zero only to the longest isolated row in the
current call. Perform exactly one embedding and causal pass through
blocks 1–14 over all rows, with the same `suffix=False` path. Gather
each row at its own length minus two. Apply the same next-block input
RMSNorm, FP32 COMMON value projection, subtraction of the frozen
COMMON value mean and BF16 cast. Preserve physical order. Verify
the actual shapes and call counts. No inter-record attention.

**Keys.** Use the original wrapped stem ending before the value,
right padded to the longest wrapped stem in the call. Use each
bank's address start plus consecutive offsets. Preserve the
`stable_address.inputs.encode` causal suffix path through block 14,
last real token, RMSNorm, query mean and query projection, FP32 unit
normalization with epsilon 1e-6 and BF16 storage. Generalize the final
reshape to offsets. This is one additional forward for keys. Compare
against the original 16-entry encoder and archived keys. Keep the
reference's reverse-order control outside cost measurements.

## Preregistered parity checks

First require the live reference to reproduce the archived BF16 key
and I value bits in every original batch. Verify the archived arrays,
query and lookup bindings. Reference drift makes the affected evidence
inconclusive. Never silently change the reference to match a candidate.

For every key and value separately report exact bit matches, unequal
component and row counts, maximum absolute component error, relative
L2 error and cosine similarity. Compute diagnostics in FP64 on decoded
BF16. With reference r, candidate c and nonzero norms, define relative
error as `norm(c-r) / norm(r)`. Reject nonfinite or zero-norm rows.
Use these fixed limits for each row, including untouched-by-query rows.

| Quantity | Key | Value |
| --- | ---: | ---: |
| Maximum relative L2 error | 0.01 | 0.01 |
| Minimum cosine similarity | 0.99995 | 0.99995 |
| Maximum absolute component error divided by max(abs(r)) | 0.02 | 0.02 |

Report bitwise parity only on complete bit equality. Otherwise require
every bound above for numerical parity. The tolerances allow small BF16
shape-dependent changes while bounding both whole-vector and localized
drift. They are engineering limits, with no implied guarantee about
downstream logits. Give maxima, quantiles (50th, 95th, 99th), worst
row identities and failures by panel and stream. No averaging away
outliers or widening thresholds after inspection.

**Retrieval is an independent hard gate.** Reuse each archived clean
FP32 query unchanged. Compute FP32 dot products against each bank's
decoded keys and take the first maximum in physical order. Check
reference dots against the archive within 1e-5 absolute error and
reference indices and gathered signals exactly. For every candidate
lookup require the same selected index and top tie set as reference,
the same target correctness, and gathered value parity under the
value limits above. Verify gathers from the selected rows, never
the targets. Report maximum dot drift, minimum top-two margins, ties,
misses and disagreements. Require all 6,144 original selections
correct, untied and unchanged. Keep all reference and candidate
failures visible.

## Interface and isolation checks

On CPU fixtures cover variable counts, padding, offsets, order,
invalid requests, rejected mutation, storage ownership and call
counts. Include counts 1, 3, 16, 17 and a ragged batch. Assert that
changing one record cannot alter another record's inputs.

On the first batch of each panel, check all 256 entries via individual
`write` calls against their reference and batched rows. Reassemble
the banks and check all 128 lookups per panel. Reverse processing
order within each bank, restore slot order and recheck all rows
and selections. Check a ragged batch using the first 1, 3, 7
and 16 rows of the first four backgrounds respectively. Compare each
output with the corresponding reference slice. Check a 17-entry
single bank from the first background plus the first record of the
second background, all at the first start, against single writes. Apply the numerical limits above to each path.
Check nominal batches of one 16-record bank as well as the flattened
256-row calls.

For each panel use a private copy of its first candidate bank. Replace
the first, middle (index 8) and last entry on separate copies, using
the same stem and the next token in the pinned 512-value list with
wraparound. Verify one record encoded, original key within tolerance,
new value matching a fresh single write and differing from the old
value, and byte-identical bystanders. These are interface checks only.
Reserve semantic editing, repeated edits and capacity tests for later.

## Cost and decision

One idle offline GB10, one worker, a 600 s parent deadline through
output. No simultaneous workload. Synchronize before and after each
measurement. Record monotonic wall and CUDA event times, actual
nonpadding and padded token counts, rows, calls, peak allocated and
reserved bytes. Use identical input order and a common timing boundary.
Exclude model loading, tokenization, disk I/O, correctness checks,
extra control forwards and logging. Include layout construction from
the same validated token records, device transfer, positions, gathers,
projections, centering, BF16 conversion and materialization. For the
reference build its actual padded layout inside the measurement and
check it against the archive outside. No result or activation reuse.

Warm up each path once per panel on batch zero. Record warm-ups
separately and exclude them from cost estimates. For each of the 48 full batches measure one complete
reference write and one complete candidate write. Alternate which
goes first by zero-based batch parity, reference first on even
batches. Time the value and key phases separately within each write
and also record synchronized whole-write wall time. Use one key pass
on each side, followed by the value pass. Include any packing in the complete write. Count all
256 entries in each paired batch. Retain every measured pair.

Additionally measure the candidate's single-bank, single-entry and
one-entry replacement paths on the first bank of each batch. Use
slot 8 for single entry and for the replacement defined above. Warm
each path once per panel and take one synchronized sample per batch
in that order. Prepare replacement copies outside the timer. Divide
by 16, 1 and 1 written entries respectively. Keep these latency
measurements separate from multi-bank throughput.

Report total wall time divided by total written entries, median and
range of batch costs per record, records per second, and the ratio
of summed reference to summed candidate wall time. Give per-panel
and pooled results for value-only and complete writes, with raw
measurements and CUDA times. Distinguish faster measured writing
from parity. Claim a measured reduction for a scope only when its
paired total decreases. Do not extrapolate to other hardware or
downstream generation.

Archived reference value phases totaled about 216.32 s across the
48 batches. These times inform feasibility only. Reserve 30 s for
packaging. Log remaining time after every batch and stop before
starting another if the reserve would be consumed by the slowest
observed pair in that panel, including its warm-up pair. Enforce the parent deadline throughout.
Retain partial evidence on timeout, resource failure or failed
controls. Do not shrink the panel, omit slow pairs or tune on failures.

Require complete evidence, numerical and retrieval parity and all API
controls for a pass. A valid candidate violation is a failed check.
Missing evidence, invalid reference or interrupted execution prevents
a pass. Report each failed check even if a later interruption occurs.
Return the plan, pins, manifests or their verified references,
layouts, reference and candidate bank bits, queries, dots, selected
rows, signals, diagnostics, control receipts, raw timing and memory
logs, progress, report or interruption, stdout, stderr and exit code
privately. Recount from saved arrays and verify linked files before
handoff. Stop for review.
