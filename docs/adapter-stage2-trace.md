# Stage 2 · Where does the correct value lose the lead?

**One frozen development diagnostic.** Estimate 2–5 GB10 minutes including
input checks, one shared feature cache and two read paths per reader.
Time the first 16 histories, keep their results and require 1.25 times the
projected remaining batch time plus 30 seconds to fit. Cap the entire
worker at 600 seconds. Stop on failure. No training, teacher, new histories,
held-out data, tuning or checkpoint choice.

## Lock the comparison

Use the [screen](adapter-stage2.md) at `b7d1c94`, report SHA256
`2f4cdebe831da0fb575ca8bce1e4c9f85d578e140816cdcc3bccfbe4a744968f`.
Reconstruct just its 256 development histories and isolated writers.
Verify their digests, order, targets, selected slots, zero baseline and
clean step-64 full-vocabulary predictions and per-query CE before accepting
the trace. Replay frozen A/B/C and the prior COMMON-H2 explicit BF16 KV
reference. Keep KV in every reader table. Freeze these strata from the
original answers, including for all counterfactual comparisons.

- 1018 KV hits with A, B and C all wrong (recoverable).
- 793 misses shared by all four.
- 57 hits shared by all four.
- 180 other answer patterns. Include all 2048 in the overall summary.

The strata depend on outcomes. Differences within them are descriptive.
Use exact counts and per-question transitions. No significance or model
selection claims.

## Questions and measurements

1. **Did storage or addressing lose the value?** Verify the BF16 hard
   read against an independent gather at the true slot, after retrieval.
   Compare its vector with the original centered FP32 COMMON projection
   before BF16 storage. Record relative L2, cosine, max absolute error
   and FP32 versus BF16 key winners. Hold the selected slot fixed and
   replay all four readers with the unrounded value. Count prediction
   flips, rescues and losses by group. This isolates value rounding.
   The source activations were already BF16. A faithful copy can still
   carry an inadequate contextual encoding.
2. **Where does a margin change sign?** At the answer delimiter record
   block 26 before and after the late injection, blocks 27 and 28,
   final RMSNorm before H2, and the actual vocabulary output. B and C
   inject only after 26. A and KV receive no signal until after final
   norm. Their injection-site projection is their output. For B and C
   the final normalized projection and output coincide. Count identical
   boundaries only once when interpreting changes.
3. Apply the frozen vocabulary head directly at each boundary, and also
   apply final RMSNorm before projecting each pre-norm residual as a
   common diagnostic lens. Never feed these probes back into the model.
   Record gold, standalone space (ID 220), strongest other listed value
   excluding gold, full winner and CE. Report gold minus space and gold
   minus strongest listed rival, strict wins, ties and sign transitions.
   Use the same frozen output head and BF16 arithmetic with FP32 logit
   differences. Distinguish an outside-list winner from a binding error.
   Compare like-normalized projections across blocks and raw block 28
   against final norm. An intermediate projection is a diagnostic proxy.

## What changes the next step

Report each pattern separately. Do not select the best arm or combine
overlapping counts into one cause.

- Wrong slots or failed replay invalidate the run. Investigate provenance
  or addressing first. If unrounded values recover a strict majority of
  a reader's misses in a stratum, prioritize write/storage precision there.
  Otherwise report the actual recoveries and keep other paths open.
- For B/C misses, count strict leads over **both** rivals at the normalized
  injection site and the first subsequent loss of that joint lead at
  block 27 or 28. Also count regained leads. A majority of misses losing
  the lead at one transition motivates a frozen intervention at that block.
  If the lead is absent from the outset on most recoverable misses, examine
  bridge scale, site and optimization first. A KV success demonstrates
  usable content on that question.
- Count raw block-28 joint leads lost at final norm before any H2 addition.
  If this dominates misses, inspect normalization and relative scale.
  For output misses with gold ahead of all listed rivals but space winning
  the vocabulary, inspect output bias and calibration. If a listed rival
  ties or beats gold, inspect value discrimination instead. Record all
  other cases. Use a strict majority of the same reader's misses for a
  dominant pattern and report mixed or empty groups explicitly.
- On shared misses with faithful values and weak listed margins throughout,
  compare contextual writes to isolated value features before blaming
  storage. A failed projection alone cannot identify write loss. There is
  no recurrent gap computation here. The screen cannot estimate an
  asymptotic ceiling or authorize further training. Stop for review.
