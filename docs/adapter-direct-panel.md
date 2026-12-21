# Stage 1 · Can the frozen decoder use a known value?

**Start with one fixed batch and four linear injection sites.** At the
measured layer-14 rate those four fits cost about 136 seconds with
features resident. They test whether the existing path can memorize
128 answers and whether moving the same signal downstream helps. The
complete proposal adds initialization, scale, nonlinearity and a longer
training comparison. Budget **16–20 minutes on one idle GB10**, including
planning. The runner implements the protocol registered at `30ba4fb`.
GB10 results remain open.

The [previous fit](adapter-direct-fit.md) scored at most 53/4096 in
full vocabulary even with the true slot. Between steps 59 and 118 the
three direct dev losses fell by 0.782, 0.740 and 0.895 nats. These
checkpoints leave the slope near step 118 unknown. More training alone
cannot tell us whether the existing interface can fit even a tiny set.

## What stays fixed

- Pin the direct-fit report
  `2cd14df13dbb5af3b12e60e427f5e5ff34455c3841d0078490065959e1612dbd`
  and its checked parents, including the tokenizer, data manifest, model,
  heads, training means, numerical environment and code versions.
  Rebuild only the registered train, calibration and development inputs.
  Keep the original question wording, positions and causal masking.
- Use the original **privileged direct** signal throughout. For each
  assignment gather the train-mean-centered 128-dimensional value at
  the known query slot from the frozen contextual writes after block 14.
  Moving the injection never moves the value extraction. Freeze the
  memory mechanism, Qwen2.5-1.5B-Instruct, value heads, embeddings,
  normalization and vocabulary head. Supply no answer ID, classifier
  output or ridge read to the bridge. Only the scorer and training loss
  receive targets. Follow the [direct-fit protocol](adapter-direct-fit.md)
  for baseline replay and [LM screen](adapter-lm-read.md) for the
  original initialization and suffix path.
- Use FP32 bridge computation, cast the additive delta once
  to BF16, and touch only the last real token of each independent cue.
  Optimize full-vocabulary cross-entropy with the prior AdamW groups,
  seed 61, 128 answers per update and learning rate
  `0.0005 × (1 + cos(π i / T))` for zero-based update i. Reset weights,
  optimizer and schedule for every fit. No checkpoint selection.
- Primary endpoints are unadjusted full-vocabulary top-1 count and mean
  negative log likelihood (NLL) on the same questions. Also retain
  512-way scores, target ranks including the 90th and 99th percentiles,
  best-rival margins, and mean log list mass (restricted minus full NLL).
  A better conditional rank can coexist with less mass on the list.

## A · Can the interface memorize one batch?

Take training histories 0–15 in their original order, with all eight
questions each. The `s1_data.counts` digest of those 16 cases is
`fbd0fe5639d0b3f70b9245885671c54ca529872d934ecf2d9a7a41d79ff1b8fc`.
There are 128 distinct cues, 113 distinct target words, and no original
answer collisions with either the deranged or adjacent donor control.
Assert these counts before training. Repeat exactly this batch for 118
updates per fit. These are **in-sample** results. Never add them to the
4096 dev answers or treat repeated exposures as independent samples.

Use GADD, the first head in the registered order, for all 12 fits.
This portion makes no claim across heads. Use the same W initialization
at every site, the first 128 columns of block 15's attention output
projection. Keep all clean prefix computations frozen. Cache each clean
suffix up to the injection boundary once. Recompute the downstream path
with gradients to the bridge. Block numbering below is one-based.

| Site | Injection boundary | Frozen path downstream of the addition |
|---|---|---|
| M | After block 14, before block 15 | Backpropagate through 14 frozen blocks, final RMSNorm and vocabulary head |
| L | After block 26, before block 27 | Two frozen blocks, RMSNorm and head |
| N | After block 28, before final RMSNorm | RMSNorm and head |
| H | Immediately after final RMSNorm | Frozen vocabulary head only |

Order the fits as follows. Finish all twelve regardless of quality.
A failed integrity check stops the run and retains the evidence.

| Fits | Sites | Bridge and intervention | Purpose |
|---|---|---|---|
| 1–4 | M, L, N, H | Original linear W | Overfit anchor and depth comparison |
| 5–6 | M | Random W only, then copied W with twice the initial norm ratio only | Separate initialization and magnitude sensitivities |
| 7–8 | M | Factored linear control, then nonlinear | Match parameter count at current depth |
| 9–10 | L | Same pair | Compare near the end of the stack |
| 11–12 | H | Same pair | Compare immediately before the vocabulary head |

**Match injection scale.** Let v be the direct value. Reuse the saved
GADD scalar c exactly at M for fit 1. Measure the resulting ratio
`r = ||c Wv|| / ||h_M||` on all 512 original calibration delimiters
using FP32 Frobenius norms over all examples and features. Expect about
0.11337. At each other site set the initial scalar once to
`r ||h_site|| / ||Wv||` on that same calibration set. For the random
control use a CPU FP32 Xavier-uniform W with a dedicated seed 71 and
rematch r. Fit 6 alone uses twice the saved c. Freeze every scalar after
calibration. Log raw and scaled norms, the fraction of unchanged BF16
delimiter vectors after addition, gradient norms and final ratios.
Equal initial ratios cannot equalize feature directions or subsequent
optimizer dynamics.

**Match the nonlinear comparison.** Use the residual map
`c W [v + B g(A v)]` without biases. A is 32 × 128, B is 128 × 32.
Train W, A and B. Use identical CPU FP32 Xavier-uniform A with a separate
seed 72 and zero B for both members of each pair. The control has
`g(x) = x`. The intervention has `g(x) = SiLU(x)`. Both start with
the same output as the local linear W and have 204,800 parameters
versus 196,608 for W alone. Verify initial output equality. A zero
gradient on A at the first step follows from zero B. Require a live
gradient on W and B and check A after B moves.

**Readouts.** Score original at 0, 59, 102 and 118, plus donor, wrong
and edited at 118. Include one shared off pass. For donor swap whole
adjacent original value banks before gathering the recipient's numeric
slots. For wrong and edited recompute causal values and gather at the
unchanged slots. Score both the original and the reassigned answer on
wrong. Log both-correct two-answer switches out of 128, strict edits out
of 16 and collateral flips out of 112. Require donor original hits at
most 6/128 for every proposed memorization rescue. To claim sensitivity
to reassignment also require at least 122/128 preferences to switch
correctly in both directions. Keep ties separate. Use the same controls in B with
its registered donor order and denominators. No tiny-sample bootstraps.

## B · Does a longer schedule help on the same histories?

Independently of A's outcomes, use only the original M linear bridge
and all three heads in GADD, GDELTA, COMMON order. Reproduce the old
final original direct predictions with the stored W for each head and
the shared off output against the pinned receipt. Verify scales,
indices, targets, raw logits, full ranks, top IDs and log normalizers
before any new fit. Reuse these old results as the 118-step comparator.

Train each fresh W for 236 updates over two identical ordered passes of
the original 1888 train histories, 15,104 answers per pass. Use one
236-step cosine schedule with the saved per-head c. This changes both
the horizon and early learning rates. Step 118 in this run is a
midpoint and cannot stand in for the old endpoint. No new histories,
alternate wording, changed memory, ridge evaluation or oracle-free
claims enter this panel.

On the same 512 dev histories score original at 59, 118, 177, 220
and 236. Score donor, wrong and edited at 236. Compare 236 against
the pinned 118 endpoint, and separately 236 against 220 within the
new fit. Report paired accuracy gains and NLL reductions, each positive
for improvement. Resample 256 intact adjacent history pairs 10,000
times with seed 65 for descriptive two-sided 95% percentile intervals.
Use 4088 changed labels for wrong-original and switches, 512 for strict
edits and 3584 for collateral. Check both endpoints for strict success.
Preserve per-step losses and compare identical batches across passes.

## Read these outcomes before running

Use the following descriptive rules to prevent choosing a story after
seeing the panel. They do not authorize a promotion or a second search.

| Observation | Reading and next discriminator |
|---|---|
| A reaches at least 122/128 full top-1 at the fixed endpoint and donor original hits are at most 6/128 | The interface can nearly memorize this batch and relies on its input. Check wrong and edited behavior before calling it assignment-sensitive. This says nothing about unseen histories. |
| High training recall survives donor substitution | Investigate cue or slot shortcuts, state leakage and the donor implementation. Withhold an interface success claim. |
| M misses, a later linear site clears the same bar and lowers NLL | Depth matters under these matched initial ratios. M vs L changes the remaining stack, L vs N removes two blocks, N vs H crosses final RMSNorm. This alone cannot identify suppression by a particular block. |
| Only a different initialization or doubled scale rescues M | Prioritize conditioning or scale. Check realized update norms and BF16 rounding. One alternate seed gives a sensitivity check only. |
| Nonlinear clears the bar with lower NLL where its paired linear control misses | Evidence for a nonlinear interface on this batch. If both improve over W, extra parameters or optimization geometry remain explanations. |
| All sites miss, even H | Inspect frozen vocabulary margins, input collisions, gradient flow and loss trajectories. A finite optimizer run cannot prove insufficient capacity. |
| B improves full NLL and top-1, with both paired intervals above zero for a head | Evidence for a schedule benefit for that head. Check controls and collateral. Report disagreement across heads. |
| B improves NLL alone, increases collateral or only improves restricted rank | Exact recall remains unresolved. Check list mass and deep rank errors before expanding the bridge. |
| B shows little late progress and weak recall | Compare the matched train batches against dev. If A succeeds, prioritize generalization or scale across histories. If A fails too, investigate the interface before a larger budget. |

Report raw counts and continuous changes even near a threshold.
The 122 and 6 counts implement a proposed 95% / 5% memorization check,
separate from Stage 1 gates. A late interval crossing zero alone cannot
establish convergence. Present all cells, including null and adverse
results. These histories have informed prior designs.

## Price and audit contract

Use one sequential worker and one immutable plan. Share feature caches,
release downstream activations between fits and retain only compact
statistics. The previous direct-fit journal measured 79.36 s planning,
79.64 s lower caches and 3.914 s per 4096-question dev pass. Removing
the nine nested midpoint passes from the three training phases gives
99.29 s for 354 updates, or 0.2805 s per batch. The remaining 33.22 s
of that run included staging, checks and output.

| Work | Count | Estimate |
|---|---:|---:|
| Shared plan and lower features | Once | 159 s |
| A, all 12 fits | 1416 updates | 397 s |
| A, original and controls | 85 single-batch scores | 10 s |
| B, three fits | 708 updates | 199 s |
| B, off, three old replays and 3 × 8 new scores | 28 dev passes | 110 s |
| Core total before overhead | 2124 updates | 875 s rounded from unrounded terms |

The first four A fits are a subset of this price. At the reference rate
they cost 472 updates and 29 single-batch scores, about 136 s excluding
shared setup. Extending all three original fits from scratch costs about
308 s with replay and scoring. **The complete A grid costs more than B**
at this rate. Later sites can skip frozen blocks, while the vocabulary
projection and its gradient remain. The estimate uses the M rate for
all sites and 1/32 of a dev pass per small-batch score. Neither is a
measured late-site rate. Allow for extra depth caches, changed history
encodes on the tiny batch, scale and gradient checks, and serialization.
Use a 1500 s worker limit including planning. Log time and peak allocated
and reserved bytes per site. Record interruption evidence on timeout.

Reserve 600 MiB for compact artifacts. The 113 scores occupy 245.25 MiB
for raw FP32 word-list logits before compression. Save full-vocabulary
top IDs, ranks, tie counts, best rivals and log normalizers alongside
them. Omit dense full-vocabulary dumps. Retain all final bridge weights,
step logs, assignment indices, sample digests, calibration scales,
controls, bootstrap settings, elapsed times and artifact hashes.

Before training each route, check cached versus stock forward and
gradient agreement (relative gradient error at most 1e−4 against the
uncached path), exact zero and bypass behavior, untouched earlier
positions and independence of cue inputs from labels. Keep the saved
model and means frozen. Check old and new receipts against the same
case IDs. A successful worker must record all 15 fits, counts above,
a clean exit and a diagnostic-only stop for review. A failed validation
invalidates the affected comparison. Preserve the log and partial files.
No split release, checkpoint choice or publication follows this proposal.

## Run and verify

Use the pinned offline environment, one idle GB10 and the same snapshot
and run root as the direct fit. Keep the three original per-head NPZs
in the direct-fit directory along with all other parent artifacts.
Use a fresh output directory and keep both logs. Only the original
train, calibration and dev cases are materialized. Parent writer plans
are checked via pinned receipts. Direct injection needs contextual
values only, so there is no new stem-address pass or ridge solve.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.direct_panel --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --out "$RUN2/direct-panel" \
  >"$RUN2/direct-panel.out" 2>"$RUN2/direct-panel.log"
```

Check exit zero and printed `stop_for_review` plus SHA-256 of
`report.json`. Check the following before interpreting results.

- Inspect `plan.json`, `completed.json`, their hashes, `worker-stack.log`
  and `progress.jsonl`. A successful run has no `interrupted.json`.
  Preserve any failed attempt separately. Check the baseline verified
  event precedes the first fit. Count 113 completed score events, 15
  fits, 15 recounts and worker exit 0. Fit time includes nested scores.
- The report must have true `diagnostic_only`, `baseline_verified` and
  `frozen`, with no winner or pass list. Check `direct_sha256` against
  the pin above, parent hashes and source, `updates=2124`,
  `tiny_passes=85`, `dev_passes=28`, `tiny_questions=128`,
  `train_questions=15104` per pass, `calibration_questions=512`,
  `questions=4096` and `changed=4088`. Check `total_s`, overall and
  per-fit memory peaks, `cache_bytes` for the four input banks and
  `artifact_bytes`.
- Verify all 47 hashes in `files`. The two shared archives `tiny.npz`
  and `dev.npz` contain indices, assignments, token IDs and off. Each
  key in `fits` has a matching JSONL step log, safetensors weights and
  NPZ. Expect 118 rows with batch 0 for each small fit and 236 rows
  with batches 0–117 repeated twice for each long fit. Inspect gradients,
  post-update ratios, initial and final calibration, scale, checks and
  the long fits' matched batch loss reductions. Only factor and SiLU
  weights include A and B in addition to weight.
- Small NPZs have the index and six arrays per key for 0, 59, 102, 118,
  shuffle, wrong and edited (43 arrays). Long NPZs have 55 arrays
  covering old118, 59, 118, 177, 220, 236 and the three controls. Each
  set contains logits, log_z, top, rank, ties and rival. Only logits
  are restricted. The 118 key belongs to the new cosine schedule.
- Load archives with `allow_pickle=False`. Use
  `slrn.adapter.direct_panel.metrics.summarize(shared, raw, tiny)`
  with dictionaries from the corresponding shared and per-fit NPZs.
  Check the returned fields against that fit, allowing floating reduction
  roundoff. Review `full`, `restricted`, `switch`, `mean_log_list_mass`,
  the two descriptive small-sample checks and the long `paired` entries
  for old118 and 220. The switch is common to both raw score spaces.
  Strict and collateral estimates include their denominators. Only
  development comparisons have bootstrap intervals.
