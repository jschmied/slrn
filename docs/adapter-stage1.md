# Stage 1 proposal · can a frozen Qwen read an edited binding through state alone?

See the [500k results and 2M amendment](adapter-stage1-2m.md) for the next screen.

**Cost first.** Estimate **13–50 GB10 minutes for the seed-1 screen**, plus setup and preflight. No
new download with the pinned 1.5B snapshot cached. The six-fit upper budget covers 1,394,889
lower-layer forward positions, 2,192,910 upper-layer training positions with backward and 2,464,950
upper-layer evaluation positions. Only full-context inference has been measured. Reprice from a
short preflight before committing to the screen.

## 1. Decision and scope

Use the stage 0 winner Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
[revision 6 exact-stem completion](adapter-r6.md), N16 and G512 with gap computation off. Keep the
[stage 0 model and library pins](adapter-stage0.md) and the renderer and dev draws from `ee33945`.
For stage 1 the trainable memory is the only content path from the records to the suffix. No
teacher, distillation, LoRA, learned write locations or full-context KV in this path.

The [full-context restricted dev ceiling](adapter-stage0-r6-results.md) was 3,540/4,096 original and
425/512 strict at N16. The repeated stem allows induction-style copying. Read and write also share
the same stem, which makes the adapter task easier. Retain both foils. At N16 same-relation errors
fell from 685 to 169 but same-name errors rose from 182 to 311. Track both. Passing would establish
functional recall in this oracle-write, exact-stem setting only. It would leave paraphrase transfer,
learned gating under dense writes, KV savings and the original K64 recency claim open.

## 2. Data and boundaries

- Preserve the locked 512 N16 dev histories, the 512-word list, two-field keys, both foils, order
  and all eight isolated questions. Check the stage 0 digest before subsetting. Never train or
  calibrate on dev. The 512 gap tokens shift positions only. No gap KV or forward. The full-context
  dev receipt stays separate.
- Extend the deterministic generator with disjoint train, calibration and test seed streams. Reserve
  64 train-pool histories for calibration outside the fits. Keep the split-specific syllable pools.
  For a fit seed use the same ordered train draws in all arms, independent draws across seeds.
  Record the exact seeds, digests and lengths in the preflight manifest. Use training seed 61,
  calibration seed 60 and disposable probe seed 59. Reserve 62 and 63 for later fits. Use one fresh,
  common test stream only after locking the winner. Leave confirmation untouched.
- Train on original histories only. Verify each fact value and its following period occupy separate
  single tokens in the rendered context, each answer ID matches the written value in context, the
  exact stem IDs agree and edits change just one ID. No truncation. No label-dependent padding,
  offsets, masks or query IDs. No preceding answers, cross-question attention or query writes.
- Form a fresh zero FP32 128 × 128 matrix (64 KiB) per history. Compute through layer 14 once for
  writes. Query suffixes start afresh at every layer with only their own IDs, positions and causal
  masks. The same immutable matrix serves all eight. Recompute the full causal write sequence after
  an edit or token derangement. A changed value can change downstream keys.

## 3. Arms and initialization

Tap after one-based layer 14 and inject before layer 15 at each suffix position. Use frozen layer 15
input RMSNorm on the residual. Keep the backbone BF16 in eval mode and adapter parameters, state,
reductions and optimizer in FP32. Freeze backbone weights while retaining gradients through upper
layers to the injected activations.

Use revision 5 sections 4.2–4.6. Replace the stage 0 random wiring initialization with independent
trainable copies from layer 15. Take rows 0–127 of K, Q and V and their matching biases, and columns
0–127 of O. No output bias. Use unit-normalized keys and queries with norm floor 1e-6. Set alpha to
1. The gated arms share identical starting tensors, zero gate weight and logit log(1/9). Check a
single write into zero state gives identical GADD and GDELTA updates.

| Candidate | Update and read | Scale |
|---|---|---|
| ADD0 | Shared K for reads and writes, no V bias, tanh(Vx)/4, additive | Own |
| GADD | Separate Q, gated additive, biased V | Own |
| GDELTA | As GADD, subtract the current prediction before writing | Own |
| GDELTA common-c (`COMMON`) | Identical delta rule | Frozen GADD scale |

Write at the value token. Measure the unscaled injection-to-residual RMS ratio as the square root of
the ratio of summed squared norms over the 512 calibration answer delimiters. Reject nonfinite or
below 1e-4. Freeze c = 0.1 / raw ratio per independently calibrated arm. Report raw and resulting
ratios, including the actual ratio for common-c. GADD vs common-c GDELTA isolates the update rule at
initialization.

Fit two matched diagnostics for the selected candidate using the same data and budget. MARK writes
at the period after each value. BLIND uses a single learned normalized read vector initialized from
the mean train-calibration query direction, with a nonzero norm check. Remove unused query-only
parameters and retain any shared write key. The upper model still sees the question. Apply each
diagnostic's actual mask and read rule during calibration. For a common-c winner take the
corresponding GADD diagnostic's scale. Report MARK and BLIND separately from the acceptance gates.

## 4. Work and cost accounting

For each candidate, take the longest common prefix of whole 16-history batches within 500,000
unpadded write positions. Never truncate a history. Eight labels per history, 128 per update. Lock
the exact number of updates before the first step. Seed 61 fits 118 updates, 1,888 histories,
498,832 write positions and 15,104 labels. The next batch adds 4,206 write positions. Check dev at
updates 59 and 118. Use full-vocabulary next-token cross-entropy only at each answer delimiter,
averaged across labels. AdamW on adapter parameters only, LR 0.001 cosine to zero across the fit,
betas 0.9/0.999, epsilon 1e-8, weight decay 0.01 on matrices only, no warmup. Use LR = 0.0005 × (1 +
cos(π i / 118)) at zero-based update i. Freeze this schedule and batch size across fits. Record
gradient norms, updates and all nonfinite checks.

- Share invariant lower-layer work. Cache detached BF16 layer-14 residuals after frozen RMSNorm for
  16 values and 16 markers. Keep pre-normalization residuals for every clean suffix position. Keep
  write and suffix storage separate. Never feed cached write features to a suffix. Apply trainable
  projections and memory recurrence anew on each step. Share no trainable outputs. Verify cached vs
  direct results with the same shapes and positions before use.
- The lower count includes training, 64 calibration histories and development with three write
  variants (original, edited and wrong key) and one clean suffix set. Right-pad each 16-history
  batch independently. The six-fit padded counts are 1,442,240 lower, 2,340,096 upper training and
  2,582,400 upper evaluation. Retained features and suffix indices cost 1,903,049,728 bytes (1.77
  GiB), excluding labels, weights, workspaces and optimizer. Keep them on device. Gather only scored
  hidden rows before the vocabulary projection. Group the eight reads per history for the matrix
  multiply.
- Dev upper work at most 25 passes × 98,598 suffix positions. Four candidates each need one halfway
  original and four final passes (original, edited, shuffled, wrong key). MARK and BLIND each get
  original and edited. Off is shared once. Skip diagnostics if no candidate qualifies. No
  full-context rerun.
- Planning rates in positions/s are 8–20k lower, 1–4k upper training including backward and 4–14k
  upper evaluation. These are assumptions. First do a guarded preflight on train-only samples,
  including all arm paths and a few disposable updates on a separate seed. Cap at five minutes.
  Reset weights, optimizer and RNG before fitting. Return measured rates, cache bytes, peak
  allocated/reserved memory, padding, co-residency and revised total.
- Additional seeds, retries and final test are separate. If the seed-1 screen qualifies, two more
  seeds × winner, MARK and BLIND add six fits. Fresh test evaluation at 2,048 histories is roughly
  25 × 394k upper positions across three seeds if off is shared, plus about 2M shared lower
  positions. Price them from measurements before scheduling.

## 5. Checks and locked decision

Preflight must repeat the exact bypass, zero-state, reset and predecessor checks with the real
initialization. Verify finite nonzero gradients for all active tensors, no backbone gradients or
changes, correct frozen slices, independent serial state agreement and additive reversal agreement
within relative 1e-5. Record delta order sensitivity. Require identical cached and direct logits and
loss and a per-tensor gradient relative error ≤1e-4. Use the same Qwen causal mask on both suffix
paths. An implicit causal mask changed the tiny BF16 model's backward result despite equal logits.
Check the suffix input boundary and label-only perturbations. Fail closed on missing provenance,
leaks, nonfinite results, incomplete history coverage or resource interruption. Preserve adverse
results.

Evaluate original, edited, off, shuffled and wrong-key predictions at the same suffix positions.
Permute dev indices once with Python seed 64. Swap adjacent matrices in that order to form disjoint
A↔B pairs, fixed across arms and seeds. Shuffle write indices from the seed string
`slrn-s1/wrong/{index}` until no fixed points remain, re-encode, and report hits against both
original and reassigned labels. Record accidental unchanged labels and exclude them from both sides
of that paired contrast. Report counts, NLL and accuracy for both score spaces, strict switches,
collateral flips and same-name and same-relation errors by quarter and foil order. Retain
per-history predictions and receipts.

Following revision 5 section 8.2, use 10,000 paired percentile bootstrap draws with NumPy seed 65,
resampling whole donor pairs and recomputing ratios from counts. Use one-sided 95% limits for
directional checks. Report denominators and flag degenerate intervals. Check off and shuffled
restricted accuracy upper bounds ≤1% first. A failed leakage check disqualifies that arm. A failed
shared off check disqualifies all arms. Report every failed check. Require lower bounds of at least
+20 percentage points against each of off, shuffled and wrong key, restricted NLL difference upper
bound below zero against off, strict-switch lower bound ≥30%, and collateral-flip upper bound ≤5%.
Strict counts only the edited key with both versions correct. MARK and BLIND remain diagnostics.

Use these checks for screening on dev. Among qualifying candidates pick highest strict lower bound,
then lowest restricted NLL, then table order. Lock one candidate. Train its two further seeds and
matched diagnostics before any test look. If none qualifies, keep test sealed. A lower final than
halfway dev NLL on a leakage-clean candidate motivates separately priced extension to 2M write
positions. Otherwise revisit layers 8 and 16 on dev. No new run follows automatically.

The current implementation stops at the seed-61 dev decision. Only after all dev decisions, evaluate
the locked setting once on 2,048 fresh N16 histories shared across seeds. Require each seed to pass
independently. Never average away a failed seed or use test to choose a retry. Preserve the existing
revision 5 rule for any later independent confirmation.

## 6. Offline execution

Use Python 3.12 and the stage 0 adapter environment with the pinned 1.5B snapshot at
`$LARGE`. Set `$RUN` to a new private directory. Each command needs a fresh output
path. The optional CPU plan needs only the three tokenizer/configuration files.
Every mode regenerates and checks the plan before any GPU work. The sorted JSON
manifest SHA-256 is `463df316f3d355cf7ef65d5c23f6a3c539bc8d4907b0f1952a3d2677a588442a`.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m pytest -q tests/test_adapter_stage0.py tests/test_adapter_stage1.py
python -m slrn.adapter.stage1 plan --snapshot "$LARGE" --out "$RUN/plan"
python -m slrn.adapter.stage1 preflight --snapshot "$LARGE" --out "$RUN/probe"
```

**Stop for repricing.** The 300-second watchdog covers the spawned GPU worker
including checkpoint validation and loading. CPU rendering precedes that deadline.
Only the calibration set and 32 disposable histories reach this worker. It checks
all four candidates at VALUE, MARK and BLIND, runs two disposable updates per
combination and never saves fitted weights. The cost projection uses the slowest
observed train and evaluation rates across the twelve paths plus one shared lower
rate. Two batches include optimizer startup. Setup, bootstrap and file I/O can
change the total. Preflight does not allocate the full screen cache.

Keep the run log, `plan.json`, per-arm JSON, `report.json`, printed hash and external
device occupancy evidence. The report includes initial free memory and CUDA peaks.
Device contention needs the queue log. Require exit zero, a complete report and
`stop_for_repricing`. Missing completion, a watchdog kill or `interrupted.json`
means inconclusive. Keep partial files. No command resumes or overwrites a run.

### Diagnosing an incomplete probe

Keep both original attempts. Use a fresh directory, an idle host and GPU and
the same 300-second worker limit. The first attempt left no phase evidence.
On the second, the worker was still inside the CUDA move at 240 seconds.
A direct transfer from a contiguous, file-backed embedding timed out.
A cloned embedding transferred in 0.2 s, excluding the CPU copy. These
observations isolate a transfer path. The underlying cause remains open.

Preflight and screen both verify the pinned snapshot, load on CPU and clone
each unique frozen parameter and registered buffer into fresh CPU storage
before the CUDA move. This adds one host copy of about 2.88 GiB per process.
The embedding and output projection share one parameter. Check the
`materialize_cpu` and `to_cuda` timings separately in `progress.jsonl`.
The transfer start records the tensor count and payload bytes. The completed
report includes them and both durations under `staging`. Budget for the
temporary host allocation separately from the training feature cache.

Keep `progress.jsonl` even on failure. Each start and completion is appended and
synced separately. The parent records plan time, spawn and exit. The worker logs
entry, CUDA setup, weight verification, model loading, transfer, cache batches,
input checks and per-arm calibration, checks, optimizer creation, each disposable
update and evaluation. Read the last unmatched start to locate interrupted work.
Use only completed durations for estimates. The timestamps use Unix and monotonic
seconds. Compute timings exclude journal I/O and synchronize initialized CUDA
around each measurement. Each arm's train time sums both step durations.
The watchdog still includes logging overhead. At 240 seconds after worker entry,
a still-running worker attempts one Python stack dump to `worker-stack.log`.
An empty stack log is normal for a shorter probe. Preserve it privately.

An interruption gives no decision. Neither partial events nor a completed arm can
admit a screen. Reassess the deadline only with measured forward progress and
a projection for the remaining work.

### Separate screen

Only after reviewing the receipts and updating the cost, use a separate invocation
with the printed hash in `$SHA` on the same sources and environment.

```sh
python -m slrn.adapter.stage1 screen --snapshot "$LARGE" --out "$RUN/screen" \
  --preflight "$RUN/probe/report.json" --receipt-sha256 "$SHA"
```

The screen emits shared off scores, per-arm step logs, weights with scale metadata,
indexed predictions, midpoint scores for candidates, and the decision with receipt
hashes. The wrong-key rows use the reassigned answer for `nll` and also store
`original_nll`. The two foil tables slice the same queries. Count unique foil
errors only when the incorrect predicted value appears exactly once in the facts.
A dev winner warrants further seeds. Dev selection alone cannot establish the
three-seed claim or justify advancing to learned writes.
