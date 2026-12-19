# A-T control proposal — align query rotation with the requested timestamp

## Confirmation amendment for at-shift-v2

**Fixed before generating any v2 data.** The 18 December decision allows
one independent confirmation of the shifted controls. The sections below
record the original v1 design. For v2 the following changes take precedence.
The [v1 result](results/at-shift-2026-12-18/README.md) remains **STOP**.

The v1 rule gave ten cells separate chances to stop the screen. Under
independent uniform guessing the post-hoc calculation put the probability
of at least one miss at **37.16–37.18%**. That estimate uses the actual
discrete gate, including offset counts. Ten nominal 95% intervals alone
do not imply it. Pooling v1 would give **47/10,000 (0.47%)**. Those data
motivate the change and provide no confirmation of it.

- Use `at-shift-v2` and **seed 12** for every data domain and matched
  initialization. Freeze new manifests before training. No v1 stream,
  checkpoint, receipt or result enters v2. Retain the read-only native
  v0.11 failure replay as a separate CPU diagnostic.
- Keep steps 1–3 and all positive gates per cell, including T1 near N=4
  ≥90% on edited labels. Both controls lock together at 977 or continue
  together to 2,442. Never select by screen results.
- Retain the step 4 edit veto in **each** T1 seen cell. Increment only the
  target value modulo 256. Require maximum absolute change across all
  query logits and rows ≤1e−5 in every cell. Stop immediately on any
  violation, even if the winning class stays unchanged.
- Replace the v1 per-cell interval rule with **both** a pooled bound
  and a per-cell excess veto. Use the original T1 seen response on each
  of 10,000 histories from eight seen sweep loads and two distinct
  replications (N=2,4).
  Exclude edits, validation, near and intervention rows. Keep independent
  draws even when prefixes coincide. Report per-cell and per-offset
  accuracy. Their bootstrap intervals remain descriptive.
- Within each (stream, numeric load, original offset) stratum resample
  250 histories with replacement. Combine all 40 strata in each of
  10,000 draws. Use [the existing estimator](../eval/decision.py) on
  binary hit counts in sorted tuple order, retaining bootstrap seed 11
  independently of data and weights. Require the 97.5th percentile
  (upper endpoint of the two-sided 95% interval) **≤1/256 + 0.01**.
  For zero total hits use `1 − 0.025^(1/10000)`. Missing, duplicate-ID
  or unbalanced evidence invalidates the run.
- For **each of the ten cells** count k correct original answers out
  of 1,000. Stop if the exact one-sided binomial tail
  `P(X ≥ k | n=1000, p0=1/256) < 0.05/10` (Bonferroni). Derive the
  first stopping count from the inclusive tail. At 10 hits the tail
  is 0.00684624 and at 11 it is 0.00232305. Thus **10 hits pass this
  veto and 11 or more stop the screen**. Record every count and tail and name
  each failing stream and load. The pooled bound still applies.

The 19 December review added this veto before any v2 data. A pooled
average can hide a localized excess. In a synthetic example, 48 hits
in one replication and four in each other cell pass the pooled bound
at 84/10,000 but stop on that replication. The v1 maximum of eight
has a tail of 0.04541 under the new null. This comparison is post-hoc.

Conditional on a fixed blind predictor, targets must be independent
and uniform over 256 values given what T1 sees. Then even predictions
concentrated on classes 135 and 3, as observed in v1, give 3.90625
expected hits per 1,000. Under this null the ten excess vetoes alone
have a family-wise false-stop probability at most 2.3231% by the union
bound, about 2.299% if cells are independent. This calculation excludes
the pooled bound, edit veto and positive gates. Passing cannot establish
independence or exclude smaller leaks. Keep checking every target edit.

Charge the same per-run ceiling against remaining G2a. A-T has used
28,008,448 positions including v1. At the cap it would reach 48,013,312.
Enforce external TERM at 350 s and KILL by 360 s including startup and
cleanup, earlier if less time remains. Any final miss, integrity failure,
timeout or interruption means **STOP, no retry**. A pass closes only this
control test. H2-T memory comparison needs a separate decision. Holdout
and spacing remain sealed. See the [v2 runbook](at-shift-runbook.md).

## Original v1 proposal at `4a6e787`

Test whether a public offset can steer ordinary attention to the right
write. Keep the task and loss fixed. Change just the rotary position of the query in two new controls,
global **T0-shift** and local **T1-shift**. Start on CPU. After review and
merge, require the CPU checks to pass before scheduling the controls.

This change contains no runs. The [v0.11 pilot under plan v0.12](plan/README.md),
its failed A-T screen and G2b remain unchanged. A-K is closed. Keep native
D0, its learned gate and fixed decoder frozen. No 41/42 repeat, read changes,
memory training, H2-T decision or release of test offsets follows from a pass.

## What failed

The [seed-11 record](history.md#2026-12-17--g2a-on-the-gb10) and
[run summary](results/g2a-2026-12-17/A-K-A-T-auto.csv) cover validation
only for A-T. At 977 updates T0 seen and T1 near reached 16.8% and 13.0%
at N=4. Both missed 90% again at 2,442. The last three columns below use
the subsequent frozen-checkpoint replay on N=4 histories with three distinct
candidate values, asking for each in turn.

| Control | N=1 | N=2 | N=4 | Top-1 in candidate set | Winner changed | All three right |
|---|---:|---:|---:|---:|---:|---:|
| T0 seen | 100% | 51.1% | 34.3% | 94.31% | 172/990 | 0/990 |
| T1 near | 100% | 53.5% | 39.1% | 97.09% | 205/986 | 1/986 |

All writes use TIME. Given the prefix, the requested write is uniform among
`m = min(N,3)` admissible writes. The fourth write at N=4 is off the active
grid. With distinct values and no use of Δ, even perfect identification of
the set buys only `1/m`. With iid labels, picking one candidate gives
`1/m + (1−1/m)/256` (50.20% or 33.59%). Picking the modal value on the
actual triples gives 33.7% seen and 33.8% near. The blind 256-class rate
of 0.391% applies to T1 far, where the target is invisible.

The controls can copy a lone value and usually name a plausible one under
competition. Their mean probability mass on the set was only 38.1% / 29.0%.
The correct Δ raised target log probability by 0.216 / 0.337 nat versus the
other two requests. That weak dependence seldom reverses the ranking.
The failure is **binding the requested age to its value**. These measurements
alone cannot locate it in the projection, attention or downstream decoding.

The [historical audit](history.md#exploratory-follow-up--a-t-timestamp-selection)
reproduced both prefixes and validation hashes, checked labels and found
250 queries per offset per N=4 cell. Lag 31 is visible even in one local
block. A longer window or fewer candidates would miss the observed problem.
There are only 19,536 supervised queries at the cap, about 305 per
load × bin × offset. More updates, extra labels or a curriculum would change
the learning budget before testing the addressing mechanism.

## One change and a constructive check

In [the model](../slrn/model.py), Δ enters the residual through a bias-free
projection of `(1, Δ/512, log1p(Δ)/log(513))` on queries alone. In
[attention](../slrn/attention.py), a head compares a query at t to a key
at s using relative rotation. For age `d = t − s`, with unrotated q and k,

```text
native    (R(t) q)ᵀ     R(s) k / 8 = qᵀ R(−d) k / 8
shift     (R(t−Δ) q)ᵀ   R(s) k / 8 = qᵀ R(Δ−d) k / 8
```

Native attention must learn to turn small feature differences into a
different preferred relative phase. Shifting makes zero phase the same
matching problem at every requested age. This is a hypothesis about sample
efficiency. Learned q and k can still prefer another phase.

Pass the already masked public `Features.lag` into both attention blocks
of the two controls only. Use `rope(q, pos − lag)` for all heads. Keep
`rope(k, pos)`, V, W_off, chronology, reset, padding, KV positions and
causal masks unchanged. T1 still allows only `0 ≤ d < 32` per block,
at most 62 steps through both. Never recenter its window. Use no write
marker beyond existing fields, candidate list, target metadata, gather,
extra loss, new parameters or persistent state. Off-query lag is zero.
Leave native model names and defaults intact.

**Can this represent a solution?** Consider one 64-dimensional head with
each of its 32 rotary pairs equal to (3, 0) in q and every k, independent of
content. For integer error e the score loss from perfect alignment is

```text
g(e) = (9/8) Σ[j=0..31] (1 − cos(e · 10000^(−2j/64)))
p(target) ≥ 1 / (1 + 2 Σ[e=1..511] exp(−g(e))) ≈ 0.615456
```

There is at most one position on either side at each error magnitude.
The bound includes fillers, the query itself and arbitrary distractors,
provided the target is visible. Encode the two hexadecimal digits of
each value as two 16-way one-hot vectors in V, with zero filler/query V.
The target wins both digits even if all other mass backs one rival. A
linear class score adding the two corresponding coordinates recovers
every label. Reserve those channels for the read at the query and let
the other paths pass it through. This is an existence argument with
chosen projections. It supplies neither initialization nor a measured
success rate. Native equal-content attention would peak at age zero.

The price is an explicit alignment rule in the controls. The model still
has to learn which keys to favor and how to copy their values. Hard
selection at t−Δ would bypass the competition we want to measure.
A pass establishes feasibility with the rotary prior. It cannot rescue
the native result or establish an advantage over a memory model.
A fresh stream also precludes attributing a historical score difference
solely to the shift.

## Before any training

All checks below are proposed work. Use one CPU thread, FP32 evaluation,
no optimization. Fail closed on missing evidence, nonfinite results or
any failed invariant. Record source, config, environment and input hashes.

1. **Check the old failure on its own inputs.** On the two pinned 2,442
   checkpoints from the [original screen](screening.md#original-v011-budget),
   replay only the audited near/seen validation rows. Verify hashes, counts,
   the table's N=4 accuracies and the exact changed/all-right counts. For
   each distinct triple, change only Δ, replay from zero and record per
   block and head the target attention weight and target minus strongest
   rival score. Log the final correct-class margin. Repeat with just the
   query shift on the same weights. Compare paired changes descriptively.
   These weights were trained in the old coordinates, so a failed transplant
   cannot decide learnability.

   As an offline diagnostic only, start from native again and force each
   query head in both blocks to return its visible target V before output
   projection, leaving residuals and classifier intact. Never do this for
   T1 far or include the override in the training or screening interface.
   Report forced-routing accuracy separately for T0 seen and T1 near.
   At ≥90% the frozen value paths suffice under this intervention. Below
   90%, inspect where the correct-class margin falls. Forcing every head
   can disrupt decoding, so this diagnostic cannot rule out a learned
   solution. The replay, geometry and isolation checks determine whether
   the proposed screen may proceed.
2. **Verify the geometry without fitted weights.** Recompute the bound in
   binary64 over relative errors and require >0.61. Check the actual
   split-half rotary layout (coordinates j and j+32) against the scalar
   formula and explicit masked softmax on hand-built near/seen fixtures.
   Require absolute probability error ≤1e−5 and 100% digit decoding for
   every visible request, including adjacent distractors, zero, 255,
   duplicates and swaps. Include t=384 and 511, lag 31 and all grid pairs
   and triples. Reversing the sign or removing the shift must break
   the target peak on at least one global fixture each. With Δ fixed,
   swapping distinct target and rival values must swap the answer. With
   writes fixed, changing Δ must follow the new target. Never supply the
   oracle address to the shifted forward.
3. **Check isolation.** Compare full and chunked/cached logits, reset and
   padding cases within `2e−5 + 2e−5 × |reference|`. Require identical
   native outputs with the option disabled and identical pre-query states
   under Δ changes. Check masks and stored positions exactly. Changing a
   future token or a preceding document must have no effect. Changing
   only the distant target value must move no T1 query logit by more than
   1e−5. Test the lag-31 positive path with the constructed head. Check
   finite gradients through Q/K/V and the head on a separate random
   initialization, without an optimizer step.
4. **Audit the new streams** as specified below. Test rejection of unknown
   phase, forbidden query, mismatched digest, missing row and incompatible
   resume using synthetic metadata only for forbidden cases. Review the
   CPU report before requesting a dispatcher slot. Missing original
   checkpoints leave step 1 unresolved. Do not retrain to reconstruct them.

## Fresh data boundary

Use a dedicated **`at-shift-v1`** runner, manifest registry, checkpoint
root and report schema. The original auto driver can proceed into the full
matrix on success. Never call it, the full manifest freezer, or unrestricted
test collection here. Do not change any v0.11 record.

- Allow only near (8, 16, 24, 31) and seen (128, 160, 192, 224) queries.
  Reject other requests before stream construction. Keep the untouched
  holdout and AT-Spacing sealed through every stage, including smoke,
  diagnostics, hashing and success. No opening, generation, replay or
  selection on them. Incidental unqueried distractor ages remain legal.
- Retain [generate_at](../data/synthetic.py), one query at t uniform in
  384–511, length 512, iid uniform 256-way values, symmetric candidates
  and all eight loads 1 through 128 by powers of two. Preserve the
  [mixed schedule](../data/manifests.py) of shuffled 16-history blocks
  and balanced offsets within load and bin. Keep collisions in main cells.
- Prefix every RNG domain and case ID with the namespace before SHA-256
  derivation, including balance shuffles. Bind seed 11, phase, stream,
  cell and ordinal as applicable. Separate train, validation, screen
  (near sweep, seen sweep, seen N=2/4 replication) and intervention.
  Exclude model and budget from data IDs. Pair controls on identical rows.
  Stop on reused stream seeds or case IDs across independent groups.
  Verify separation from old train/validation derivations. Count repeated
  public prefixes excluding Δ separately from ID reuse. Independent draws
  can coincide, especially at N=1 with only 128 × 4 × 256 possibilities
  per bin. Retain such draws and report overlap by load.
- Before fitting, freeze recipes, counts and ordered per-cell and total
  [fingerprints](../data/manifests.py) for both train prefixes and all
  permitted evaluations. Check every sample against the independent
  [temporal oracle](../data/oracles.py), masks, actual write positions
  and balance. Verify the short stream is the exact long prefix. Recheck
  digests during consumption and bind checkpoints to code, config, stream
  and cursor. Keep screening outcomes inaccessible until budget lock.

## Proposed decision sequence

**After the CPU checks pass.** Use fresh seed-11 weights, matched
initialization, FP32, 8 × 512 positions per update, query-only cross-entropy,
AdamW, decay 0.1, clipping 1, 122-step warmup then constant 0.0003
([schedule](../slrn/budget.py)). Steps 62, 123 and 245 are smoke logs only.
No sweep, seed substitution or best-checkpoint selection. Below, T0 and
T1 refer only to the shifted controls. The additional N=2, intervention
and edited-label gates belong to this proposal alone.

1. At 977 updates (4,001,792 positions per control), evaluate 1,000 fresh
   validation histories per load and bin, 250 per offset. Lock here if
   **both T0-shift seen and T1-shift near reach ≥90% at N=4**. Otherwise
   continue both once to 2,442 (10,002,432 positions each), restoring
   optimizer, schedule, RNG and data cursor. Verify step-978 parity on a
   restart fixture. Use the same validation rows. Either miss at the cap
   stops A-T. No other metric selects the budget.
2. At the locked budget evaluate once on independent near and seen sweeps
   plus separate seen N=2/4 cells, 1,000 histories per cell, 250 per
   offset. Require ≥90% exact top-1 in **each** N=2 and N=4 cell for T0
   near and seen and T1 near, including T0's separate seen cells. Report
   all loads, per-offset accuracy, NLL, candidate hit and mass, wrong
   stored versus unstored answers and K90/K50. Never pool splits or loads.
3. Independently sample 1,000 histories per bin and N=2/4 with distinct
   candidate values, balancing the original request as above. Reject
   collisions only here. Ask every candidate on the identical prefix,
   preserving the original and a uniformly chosen different request as
   the diagnostic pair. Report winner change, both correct, all correct
   and mean within-history log-probability lift for the correct request
   over the alternatives. For T0 near, T0 seen and T1 near at each load
   in this diagnostic require ≥90% per-request accuracy averaged within
   history, ≥80% both correct on the pair and ≥70% all three at N=4.
   These joint floors allow disjoint 10% errors on two or three requests
   by the union bound. A changed but wrong answer earns no credit. Use
   one history as the sampling unit throughout.
4. Require the [chapter 6](plan/06-stages-budget-go-no-go.md) negative
   control in **every** T1 seen sweep and separate seen cell. The upper
   endpoint of the two-sided 95% interval must be ≤1/256 + 0.01
   (1.390625%). Use [the existing rule](../eval/decision.py), 10,000
   offset-stratified history draws, seed 11 and its zero-hit fallback.
   Replay each such history with just the target value incremented modulo
   256. Maximum absolute logit change must be ≤1e−5 on every row. On T1
   near N=4 repeat the edit and require ≥90% accuracy on the new labels.

Report raw numerators, denominators, paired rows and descriptive 95%
intervals using the same stratified resampling, grouping all variants of
each history by its original offset. Any missing cell, integrity or leakage
failure invalidates the run immediately. Any other missed final threshold
stops the proposal for review, without a retry. Even a clean pass ends at
a one-seed control report. A later decision would have to address backbone
parity and the full ten-configuration design before any memory comparison.

## Dispatcher cost and ceiling

Request one exclusive GB10 through the Spark dispatcher after the CPU checks.
Use the [measured A-T rows](results/g2a-2026-12-17/A-K-A-T-auto.csv) as
planning proxies. T0/T1 trained at 265,095 / 261,635 positions/s and
evaluated 16k histories in 14.47 / 14.51 s. Charge each control 16k per
validation attempt. A pass adds 18k main and 10k intervention forwards
per control, plus 10k far and 1k near target edits for T1.

| Path through screen | New training positions, both | Eval forwards, both | Train + eval | With 25% reserve |
|---|---:|---:|---:|---:|
| Lock at 977 | 8,003,584 | 99,000 | 30 + 90 s | 0.042 GPU h |
| Continue to 2,442 and pass | 20,004,864 | 131,000 | 76 + 119 s | 0.068 GPU h |

These are projections. Count the previous 20,004,864 A-T positions too.
At most 40,009,728 combined would be spent against the G2a A-T maximum
of 100,024,320. This consumes capacity otherwise available to the full
matrix. It grants no additional budget. Check the remaining allocation
with the dispatcher before scheduling. Propose a hard **0.10 GPU h**
total including parity, preflight, checkpoints, I/O and interruptions,
subject to the smaller remaining G2a allowance. Verify FP32 device
parity (≤1e−4 absolute logit error and identical scored classes) and
refresh the estimate using synchronized per-control rates. Log device,
peak memory, timing and dispatcher receipt. Stop on failed parity,
nonfinite state, insufficient allocation or projected overrun. Never
shorten the common budget, drop cells or start an unqueued job to fit.
