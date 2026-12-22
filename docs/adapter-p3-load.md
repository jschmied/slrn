# Stage 1 · Does the matrix help as history grows?

At 16 facts [P3](adapter-p3-kv.md) found that hard KV led on exact
answers, strict edits and exact binding with just 16 KiB per history.
When a directed perturbation changed the selected slot, hard KV was
often confidently wrong. Keep log loss and exact recall separate.

**Primary question.** At which of 16, 32, 64, 96 and 128 facts does
ridge beat every capped explicit reader on COMMON clean full-vocabulary
top-1? Freeze the projection, scalar, value heads, addresses, λ = 1/256
and P3 calibration β = 12.882740614470094. Use the original P3 report
from `2fcd5d0` with SHA-256
`941d512c65f9725d19aabc56d5627ab92ce564c32c6a952c112b5dd4e56d5e06`.
Use development data only. No updates, selection, test or confirmation.

## Histories and alignment

Generate 128 fresh histories for each load, using independent seed-84
streams for construction, wrong assignments, pairing and retention.
Use the development name pool and N distinct name components for N/2
two-part names. Each block contains two names crossed with two
different relations. Shuffle a deck of 16 relation words for every
eight blocks. The relation multiplicity per used word is 2, 2, 4,
6 and 8 across loads. Shuffle all facts. Increased foil counts and
longer contexts can both affect accuracy. Use paired reader differences
within each load. The fresh 16-fact anchor has different data from P3.

Sample labels with replacement. Keep two questions per quartile,
randomize question order and rotate the edit quartile with history
index. Force a different replacement. Use a length-N derangement for
wrong assignments. Exclude unchanged labels from binding. The renderer
checks the chat template, cue and answer token boundaries, one-token
edit, 512-position gap and context limit. The longest verified context
including the answer is 2499 tokens. Pin the complete case and writer
manifests before scoring. Their combined SHA-256 is
`818aa012559bf642c15ed01b0b4d8fc865135901f3583c0e24f2d5835ed354bd`.

Encode isolated keys in groups of 16 independent stems and check
reversed batch order. Extract causal contextual values from the whole
write. Use only the isolated suffix for the question. Apply the same
P3 rotations to all readers, including T. Use one seed-83 isotropic
direction at 0.10 rad and the full-key runner-up at 0.40 rad before
eviction. The directed case is a stress test. The noise draws reuse
the seed across loads. Keep adjacent shuffled histories together as
donors and bootstrap units. For donor scores swap both keys and values
and search with the recipient's query.

## Payload accounting

The cap covers the stored per-history reader payload. Model parameters,
temporary conversions and solves, and audit data are separate. A key
or value is 128 components. Compute with FP32 after decoding a BF16
payload. T uses the P3 FP64 dual solve with an independent feature-axis
expansion check at relative tolerance 1e−5.

| Reader | Stored payload | Role at 64 KiB |
| --- | --- | --- |
| T | FP32 128 × 128 matrix | 64 KiB at all loads |
| all32 | All FP32 pairs | N KiB, uncapped diagnostic above 64 |
| all16 | All BF16 pairs | N/2 KiB, fits through 128 |
| last64 | Last 64 FP32 pairs | 64 KiB above 64 |
| sample64 | Uniform 64 FP32 pairs | 64 KiB above 64 |
| DD | True slot, original direct value | Diagnostic only |
| off | No injection | Bypass and zero reference |

Run hard dot and finite softmax on each explicit payload. Draw a
uniform subset without replacement, equivalent in distribution to a
uniform reservoir, then store it in chronological order. Fix positions
across edits, assignments, heads and perturbations. No per-row indices
or labels are needed at read time. Retention and target indices remain
in the audit trail. DD checks whether performance falls even with the
correct slot. Compare retained and evicted positions, address accuracy,
true-slot mass, margins, and position quartiles.

Score original, donor, wrong, row-only and full edit for every main
reader and mode on GADD, GDELTA and COMMON. Only the edited row changes
in row-only. All earlier writes must agree. Check zero against off and
clean FP32 hard fields against DD on matching slots. Retain list and
full top-1, NLL, strict edits, exact binding, pairwise switches, edit
paths, noise flips, losses, gains and changes between misses.

## Decision and secondary comparison

Use 64 intact adjacent pairs per load and 100000 bootstrap draws, seed
65. For each capped comparator take the 0.05/24 quantile of T minus KV
accuracy as the one-sided Bonferroni lower bound. Four comparisons
at each of 16, 32 and 64 plus six each at 96 and 128 give 24. Include
a load in `positive_loads` only if **all** its bounds exceed zero.
This is a simultaneous bootstrap criterion on this development grid.
A nonpositive bound leaves a win unproven. Report descriptive 95%
paired intervals elsewhere using 10000 draws. A gain over FIFO alone
does not establish an advantage over all-row KV.

**Exploratory 32 KiB comparison.** At 96 and 128 only, reuse the same
writes and score COMMON clean original. Round T to BF16 after solving
(`T16`). Compare hard and soft on last or uniform 32 FP32 pairs
(`last32x`, `sample32x`) and last or uniform 64 BF16 pairs
(`last64x`, `sample64x`). Every such KV reader evicts. The extra 18
scores cost about 2 s at prior throughput plus checks and I/O. This
changes matrix precision and cap together. Keep the results out of
the primary family. Behavior above 128 facts remains open.

## Running and reviewing

Use one idle GB10 worker in the pinned offline environment. Reserve
4 GiB free. Expect roughly 10–25 minutes, subject to the largest
cache and local I/O. The full wall guard is 2100 s including setup
and preflight. Preflight materializes the 128-fact cache and suffix
prefixes before scoring, saves context, time and memory, then reuses
that cache. The post-preflight budget is 1500 s within the wall guard.
Allow the outer queue enough time for both phases. Keep interrupted
outputs. Use a fresh directory.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.p3_load --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --h2-ridge "$RUN2/h2-ridge" \
  --h2-assignment "$RUN2/h2-assignment" \
  --h2-interference "$RUN2/h2-interference" \
  --h2-sensitivity "$RUN2/h2-sensitivity" \
  --p3-kv "$RUN2/p3-kv" \
  --out "$RUN2/p3-load" >"$RUN2/p3-load.out" 2>"$RUN2/p3-load.log"
```

1. Expect exit 0, `stop_for_review`, the printed report SHA, an empty
   stack log and no interruption. Check sources, parent, plan,
   preflight, completed, all five load reports and their file hashes.
   The worker processes 128, 96, 64, 32, 16 sequentially with
   421, 421, 232, 232, 232 score passes. In total expect 1485 main
   scores, 18 exploratory scores, 15 DD, five off and 15 resets.
2. Keep the 355 raw archives privately on the worker, about 3.2 GiB.
   Each load's `raw/` holds keys, projected rows, off, DD and raw
   prediction fields. A list logit stores the upper BF16 bits after
   checking the lower bits are zero. Expand with P3 `unpack`.
   Reset checks reuse off. The compact return can omit just the
   `raw/` subdirectories and include both external logs. Keep the
   raw hashes and verify them locally before transfer.
3. For each load, use `np.load(..., allow_pickle=False)` on shared,
   address and three head archives. Call
   `slrn.adapter.p3_load.metrics.recount(n, arm, shared, address, scores)`
   on the resulting dictionaries. Check assignment and retention
   masks, upper and lower precision choices, and raw-to-compact
   agreement via `evidence.compact` where raw files are available.
   Rebuild the primary family with integer load keys for `decision`.
4. Each CUDA write probe reports one synchronized original batch of
   128 histories, measured after projection with retention positions
   prepared. Allocation increments include output and temporary tensors.
   These single measurements describe the implementation and omit
   encoder cost and reservoir sampling. The full cache and shard peak
   include other diagnostic data. No streaming or latency claim follows.
