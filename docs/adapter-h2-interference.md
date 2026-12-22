# Stage 1 · Why does one edit change earlier answers?

In the [assignment panel](adapter-h2-assignment.md) at `1cb9446`,
106 of 155 GADD, 117 of 175 GDELTA and 115 of 173 COMMON earlier RR
flips fell in the highest quarter of absolute edited-slot coefficient
among 1774 earlier dev questions. Later contextual rows also change.
**Replace just the edited row first.** Then compare that prediction
to the one from the full re-encoded history.

## Frozen experiment

Pin the assignment report
`89c86cf22b480ea5389c20557fa204703530dc93351a6c8f0a397679aaff4d1c`
and all its ancestors. Regenerate 64 original calibration histories
and 512 dev histories. Keep the supervised addresses, contextual heads,
H2 projections after final RMSNorm and vocabulary head fixed. No training,
selection or tuning. Test and confirmation stay sealed.

With isolated keys C, queries q, centered value rows U and ridge penalty λ,
the read is A U with

    A = (1 + λ) q Cᵀ (C Cᵀ + λ I)⁻¹
    Δread = A[:, e] ΔU[e] + A[:, >e] ΔU[>e]

Check exact equality before edited write e. Hold all rows except e fixed
for the first intervention. For the second, restore the edited history's
later rows. The edit index specifies the intervention. Only the audit uses
target slots to interpret coefficients. No answer or target slot enters
the ridge reader. Shuffle swaps entire states between adjacent histories
before querying. Wrong re-encodes the prior value reassignment.

| Path | Frozen projection trained on | Global scalar |
| --- | --- | --- |
| DR, LDR | Direct | H2 |
| RR, LRR | Ridge at 1/16 | H2 |
| DRM, LDRM | Direct | Match original DD additive norm |

The L prefix changes λ from 1/16 to 1/64. Keep the old DRM multiplier.
For LDRM use the ratio of DD scaled norm to unscaled LDR norm on original
calibration alone. Compare RR with DR at fixed scale and DRM with DR at
fixed projection under each penalty. Compare each L path with its parent.
The matched comparison includes recalibration. DD and RD replay their
direct controls. No new direct intervention is needed to read a fixed
earlier row by its known slot.

## Precision and interpretation

On archived dev keys the maximum query to target distance was 3e−7
or less. The 95th percentile absolute cross cosine was 0.658.
Reducing λ lowered median off-target coefficient L2 from 0.325 to 0.198
and raised the worst regularized Gram condition number from 99 to 297.
These are exploratory diagnostics on the same histories.

At 1/16 preserve the parent FP32 Cholesky writer exactly. At 1/64 use a
fixed FP64 16-slot Cholesky solve and matrix construction, then cast the
state to FP32 before the query. A small CPU rehearsal exceeded 1e−5
with an FP32 lower-penalty solve. There is no adaptive fallback. Audit
against an independent feature-axis FP64 solve at per-history relative
Frobenius tolerance 1e−5, denominator floored at 1e−8. Report numerical
sensitivity alongside the penalty change. Small logit differences can
cross BF16 rounding and top-ID boundaries.

For each query inspect the two FP64 read terms, norms and inner product,
then the corresponding norms and inner product after the scaled linear
projection in FP32 before BF16 injection. The squared total norm includes
twice the inner product. The coefficients stay fixed under edits. The
bridge and scale can amplify a changed read. Top-ID changes are nonlinear
and the following partition depends on intervention order.

| Path through original, row, full predictions | Meaning |
| --- | --- |
| stable | All agree |
| row_only | First transition changes ID and second retains it |
| tail_only | Only the second transition changes ID |
| cancelled | Second transition returns to the original ID |
| both_changed | All three differ |

Report earlier and later positions separately, including lost hits,
gained hits and changed misses on both edit conditions. Strict edits
require correct original and replacement on the changed question.
Inspect original full and 512-list recall, NLL, donor, wrong-answer
binding on 4088 changed labels and strict preference switches beside
any reduction in collateral flips. Paired intervals use 10000 common
bootstrap draws of 256 intact adjacent history pairs, seed 65,
percentiles 2.5 and 97.5. Rates use the eligible questions each draw.
Contrasts are first minus second. The suffix `_tail` counts row to full
changes and `_net` subtracts row flip rate from full flip rate.
Intervals are descriptive on reused dev data.

## Budget and invocation

One idle GB10 worker, estimated **3–6 minutes**. Allow 59 s planning
and cache, 133 scores at 0.39 s each and 65–200 s for checks, staging,
archives and recount. Guard at 900 s. The 54 new list arrays occupy
432 MiB raw. Keep the 22 hashed artifacts below 600 MiB. Preserve
all parents and use a fresh output directory in the same pinned offline
environment.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.h2_interference --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --h2-ridge "$RUN2/h2-ridge" \
  --h2-assignment "$RUN2/h2-assignment" \
  --out "$RUN2/h2-interference" >"$RUN2/h2-interference.out" 2>"$RUN2/h2-interference.log"
```

## Receipt checks

1. Require worker and command exit 0, `stop_for_review`, report SHA,
   plan and completion hashes, source and ancestor pins, no interruption
   and true `diagnostic_only`, `baseline_verified`, `frozen`. Preserve
   progress, stack and both external logs, including interrupted attempts.
   Check zero updates and train passes, 512 calibration questions and
   4096 dev questions. Check time, memory, scales and expansion errors.
2. Expect the 61 prior baseline scores and nine matched controls before
   the baseline event. Verify 462 array hashes here, including original
   C, q, U, reads and indices. Then expect nine row scores, 45 lower
   scores and nine lower zero replays against off, giving 133 passes
   and 516 replay hashes. Recheck all file digests.
3. Load archives with `allow_pickle=False` and align indices against
   direct-panel/dev.npz. Use `h2-assignment/address.npz` and the original U
   from `h2-assignment/<head>-reads.npz`. Check edit slots, eigenvalues and
   both A matrices in geometry.npz. Each new reads file contains edited
   and wrong U, base row and edited reads, five lower reads, split terms
   and norm diagnostics. The 18 cell files contain seven arrays each at
   base and 31 each at lower λ, including the shared index.
4. For each head call `slrn.adapter.h2_interference.metrics.recount(shared,
   archived, new)` with shared dev arrays, DR and RR from h2-ridge and
   DRM from h2-assignment in archived, and the six new cell dictionaries.
   Compare both spaces, path partitions, binding and all seven contrasts
   against `results[head]`, allowing reduction roundoff.
