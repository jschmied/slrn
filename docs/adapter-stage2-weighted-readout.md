# Stage 2 · Can more weight on contextual loss protect late answers at L?

Register on `dc36a1eb4b12e5a1a7a247068da4a6fad7466a29` before any
new draw, implementation, optimization or scoring. One private Track A
development comparison at L only. Stop for review on every outcome.

In the [paired study](adapter-stage2-paired-readout.md), equal pairing
cleared both overall margins. Its contextual advantage of 64 hits
included 139 extra hits at slot zero, where writer signals coincided,
and 75 fewer across slots 1–15. In slots 12–15 the lower bound was
−7.13 percentage points against a −5 margin.

Test one fixed weighting, two parts contextual to one part independent.
Compare it with equal pairing on identical examples at the same steps.
This isolates the effect of loss weighting for this training panel and
seed. A change in the relative importance of contextual errors could
also hurt independent answers. Keep both specialist comparisons.

## Decision at L

A writes the whole contextual history. I writes each complete record
alone. In projection/input notation A/A and I/I use fresh specialists.
P is a fresh equal paired projection. W is the weighted paired projection
and the sole candidate for retention. Both P and W use a single matrix
across writers. Fit all four from the same frozen L start.

Measure full-vocabulary top-1 hit differences on the same questions in
percentage points. Positive favors W. Retain all questions, including ties.

| Required comparison | Questions | Lower bound must exceed |
| --- | ---: | ---: |
| W/A − A/A overall | 4,096 | −3 pp |
| W/I − I/I overall | 4,096 | −3 pp |
| W/A − A/A on physical slots 12–15 | 1,024 | −5 pp |

Both overall checks must pass for overall non-inferiority. Require all
three to claim retention with late contextual protection. Equality
fails. Report each estimate, bound and clearance, the worse overall
estimate and the smallest clearance. A miss leaves retention unproven.
Do not infer inferiority from a missed lower bound, average across
writers to decide, or substitute a control for W.

Average paired hit differences over the eight or two questions per
background. Use one shared table from
`default_rng(146).integers(0, 512, size=(100000, 512), dtype=np.int32)`.
Resample entire backgrounds with replacement, keeping both inputs and
each common label together. Use linear percentiles throughout. Each
primary lower bound uses probability 0.05/3.

## Direct effects and position

Always give four paired W minus P differences on this panel. Compare
contextual overall, independent overall, contextual slots 12–15 and
the overall percentage correct under both inputs. For the last measure
subtract P's per-question conjunction from W's. Give simultaneous
two-sided intervals using tails 0.05/8 and 1 − 0.05/8. As in the
paired study, only if all three primary checks pass may an interval
strictly above or below zero support a formal gain or loss. An interval
touching zero is unresolved. When a primary check fails, keep all four
contrasts descriptive. Retention and improvement over P are separate
claims. Give P against the fresh specialists descriptively.

Report **nonzero-slot contextual accuracy and mean natural-log NLL**
for A/A, P/A and W/A on the same questions targeting physical slots
1–15. Give the denominator, hits, accuracy, NLL, gains and losses,
and paired differences W−A, W−P and P−A. Positive NLL differences
indicate worse log loss. Show slot zero separately and reconcile net
hits with the overall result. Use observed target slots, regardless
of retrieval or signal equality. Give descriptive 95% intervals for
rates, NLL and differences. Divide each resampled sum by that draw's
question count, exclude and count zero-denominator draws and flag
empty subsets as unavailable. These diagnostics add no decision gates.
Keep comparisons within this run.

## Admission and fresh panels

Verify the completed pr1 evidence before training.

| Artifact | SHA256 |
| --- | --- |
| Report | `26cd0309488485b76ce8672dad1761aae29e421de811031c6f16d4737b4d04cc` |
| L seal | `8ef988ba5bbf604d08d0bfcdb9c88fffa711ef4a527c0fa643732e7dcbe10ba8` |
| L report | `f3c470a6fd70906e22e1b0f73ab0bf3f28f083131ad4df277a93971cf87c15ce` |
| Run plan | `93b2ed2d5e93c127a71fe482277fd01aefc42f754d0344f3a129e3b25c816a40` |

Check completion, all 65 linked files, source hashes, training and fit
seals, timings, exact lookup and the prior chain through jr1 and rf1.
Verify prior source files individually while allowing the new module.
Keep historical examples, fitted matrices, caches and scores out of
training and scoring. Reuse the frozen L start and COMMON constants.

Reconstruct the exclusion ledger through pr1 seeds 139 and 140.
Require 19,024 distinct unordered key sets and sorted digest
`de303ee165f797ecf3b36e867821caadc1c5a150821e4a8c37fd777deac30365`.
Use the revision 6 renderer. Draw each background with
`_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))`.

| Split | Seed | Indices | Processing order |
| --- | ---: | --- | --- |
| train | 143 | 0–255 | increasing |
| dev | 144 | 0–511 | shuffle index list once with Random(145) |

Use split plus index for identity. Require 19,792 distinct sets after
both panels. Reject reuse within or across panels or with the ledger.
Require disjoint train and dev name pools and zero shared names, keys,
rendered stems, complete records or question sequences. Report within-panel
repeats and coverage of the shared 512 answer tokens. Retain every row.
Stop on collision. Only construction and separation checks may access
dev before all four fits are sealed. Keep confirmation, test and
composition closed. Pin code, registration, environment, model, input
manifest, schedule and loss coefficients before optimization.

## Frozen path

Inherit pr1's offline GB10 environment and BF16 SDPA Qwen2.5-1.5B-Instruct
at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Keep the short
16-record layout, both foils, 512-position jump, eight isolated questions
and two per physical quarter. Right pad A and all 16 I passes with zeros
to the batch maximum short length, positions from zero. Keep the causal
tap, frozen COMMON projection, centering, physical order, isolated
pre-value keys and clean suffix path. Store 16 pairs of 128-component
BF16 keys and values, 8,192 bytes per active bank. Use FP32 dot products
on decoded keys, first maximum and the actual gathered row, shared
across projections. Use target slots only for construction and audit.
Never correct misses or condition weights on slot, sequence or label.

Keep L after block 26 with relative multiplier 0.5345966219902039.
Differentiate through normalization, add the BF16 delta once, and use
the frozen remaining blocks, final RMSNorm and head. Require exact
zero bypass. Frozen F comes from the original L artifact SHA256
`322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b`.
F serves for initialization and parity checks. Only one bias-free
1,536 × 128 FP32 matrix learns per fit, 196,608 parameters or 786,432
bytes. No writer tag, routed weights, source-dependent preprocessing,
additional bias, learned scale, teacher or changes to writing, retrieval
or backbone. No H or KV fits or scoring.

## Four training runs

In 16 ordered batches of 16 backgrounds, cache the detached clean L
prefix, both raw gathered signals and 128 labels once per batch. Seal
before fitting. Fit A, I, P and W sequentially. Start each from an
independent copy of F. Reuse torch seed 137 and reset AdamW each time,
betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, no clipping.
At zero-based step t = 0…63 use batch t mod 16, pass floor(t / 16),
LR 0.0005 × (1 + cos(π t / 64)). Never restart within a fit.

Each CE is the mean full-vocabulary next-token cross-entropy over 128
labels for that input. Use fixed normalized coefficients at every step.

| Fit | Inputs per step | Objective | Labels per fit | Each question sees A / I |
| --- | --- | --- | ---: | ---: |
| A | 128 A | CE_A | 8,192 | 4 / 0 |
| I | 128 I | CE_I | 8,192 | 0 / 4 |
| P | 128 A and 128 I | (CE_A + CE_I) / 2 | 16,384 | 4 / 4 |
| W | 128 A and 128 I | (2 × CE_A + CE_I) / 3 | 16,384 | 4 / 4 |

For both paired fits clear gradients once. Use the same ordered batch,
labels, clean prefix and pre-update matrix for both forwards within a
step. Backpropagate A then I with coefficients (1/2, 1/2) for P and
(2/3, 1/3) for W. Accumulate in FP32 without clearing gradients between
them. Apply one AdamW update including one weight decay and one LR
step. Include both forwards and backwards in the step time. Keep
presentations identical for P and W. No duplication of A, separate
updates, adaptive weighting or averaging logits, signals or matrices.
Check each paired gradient and one optimizer step against the explicit
scalar objective on a tiny synthetic CPU fixture outside the experiment.

Verify 256 updates and 49,152 label presentations against saved training
arrays. Record each source's coefficient, input and label hashes, counts,
component means, combined loss, accumulated gradient norm, batch and pass,
LR, elapsed times, losses by pass and relative matrix displacement.
Check matching P and W source bindings at every step, exact warm starts,
A and I logit parity with F on the first training batch, separate storage,
optimizer scope, finite positive gradient norms, finite weights, frozen
fingerprints and cache integrity. Save and reload each FP32 matrix
exactly. Seal all fits and training evidence before any dev forward.
No checkpoint or weight selection.

## Scoring and evidence

Score A, I, P and W on raw A then I for each projection. Eight cells
on the same 512 dev backgrounds give 32,768 full-vocabulary predictions.
Record FP32 logits hashes, first maximum by token ID, ties, margins,
natural-log NLL, realized injection ratios, clean prefix, input and
weight hashes. Verify the same matrix hash on both inputs for each fit.
Preserve banks, lengths or masks, tokens, positions, keys, queries,
lookup scores, selected rows, targets and labels. Replay A writes and
reversed I processing on each split's first batch. Check F zero bypass
on the first training batch and all four fitted bypasses on the first
dev batch. Check all dots, maxima, BF16 gathers and bindings. Require
first-record equality for every background and identical fixed-reader
scores for identical signals on the same question. Reverify frozen
state, fitted weights and every linked file after scoring.

Report hits and accuracy, NLL, gain and loss counts, changed misses
and NLL differences. For every projection and the A/A plus I/I pair
give both correct, A only, I only and neither on the same questions,
the both-correct rate and worse marginal accuracy. Compare W and P
against the specialist pair and each other. Include overall, physical
quarters, slot zero, slots 1–3, nonzero slots, identical signals and
correct lookups. Use the descriptive interval method above. Give
retrieval misses, margins and ties separately for train and dev.

Recount from saved arrays. Failed controls, drift, wrong lookup in
either split, missing L evidence or an untimely L seal make the
decision inconclusive. Keep failed thresholds in valid results.
Atomically write and verify a standalone L report and seal binding
the decision, timing, shared evidence and report digest. Record the
seal digest and completion time durably before final packaging. On
later failure independently verify and retain the timely L seal and
report any exit or interruption separately. Keep mutable logs outside
the seal. Return the plan, pins, manifest, cache checks, arrays, four
matrices, seals, step and progress logs, controls, timings, peak memory,
report or interruption, stdout, stderr and exit code privately.
Stop for review.

## Budget

One idle offline GB10. One 600 s parent deadline through output.
Run one fit at a time. Cap each synchronized optimizer loop at
15 wall seconds, 60 total. Synchronize before and after each loop and
at each step. Include the forward, backward and optimizer work. Record
wall and CUDA event times. In pr1, L sealed in 220.62 s, P took 6.56 s
and the slowest train and dev batches took 6.06 and 6.21 s. Plan
16 × 6.5 s for train, 32 × 8.5 s for dev, 4 × 15 s for fits and
100 s for other work. Total 536 s. W timing is unverified.

Use the larger of first and running mean batch time in each phase.
Record measured remaining time, reserve and admission at every check.

- After each train batch reserve estimated remaining train work plus
  60 s for fits, 272 s for dev and 60 s for remaining overhead.
- Before fitting and after each fit reserve 15 s per unfinished fit,
  272 s for dev and 60 s for remaining overhead.
- After each dev batch reserve 1.25 × (estimated remaining dev work
  + 45 s). Enforce the parent deadline throughout.

Stop on insufficient time or a failed control, retain partial evidence
and report the cause. No reduced fallback.
