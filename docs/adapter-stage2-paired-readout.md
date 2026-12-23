# Stage 2 · Does training on both writes at every update recover L accuracy?

Register on `ded578fc42a0c8768da9a45c99d0691a4c82a488` before any
new draw, implementation, optimization or scoring. One private Track A
development comparison at L only. Stop for review on every outcome.

In the [balanced study](adapter-stage2-joint-readout.md), J passed
the contextual check overall and missed the independent and late
contextual checks. Each specialist saw four presentations of every
question on its own writer. J saw two per writer. Here the new paired
fit P sees four per writer at the same 64 optimizer updates. Compare
P directly with a fresh J as well as both fresh specialists. The change
also doubles labels per update and changes gradient averaging. It tests
the whole training change. A gain cannot isolate exposure as the cause,
and a miss cannot establish a capacity limit.

## Primary decision

A writes the whole contextual history. I writes each complete record
alone. In projection/input notation A/A and I/I use specialists fitted
to their own writer. J and P each use one untagged matrix for both
inputs. P is the sole candidate for the retention decision.

Use full-vocabulary top-1 hit differences in percentage points on the
same questions. Positive favors P. Carry forward all three L margins
and the original one-sided adjustment.

| Required comparison | Questions | Lower bound must exceed |
| --- | ---: | ---: |
| P/A − A/A overall | 4,096 | −3 pp |
| P/I − I/I overall | 4,096 | −3 pp |
| P/A − A/A on physical slots 12–15 | 1,024 | −5 pp |

Both overall checks must pass for overall non-inferiority. Require the
late check as well to claim retention with late contextual protection.
Equality fails. Give each estimate, bound and clearance, the worse
overall estimate and the smallest clearance. Keep a failure to
demonstrate retention distinct from evidence of inferiority. Never
select a winner by pooling inputs or replacing P with a control.

For each required contrast average paired hit differences over the eight
or two questions per background. Draw one shared NumPy table with
`default_rng(142).integers(0, 512, size=(100000, 512), dtype=np.int32)`.
Resample entire backgrounds with replacement, using the same indices
for every statistic. Use the linear percentile at probability 0.05/3
for each lower bound. Keep all questions including ties. These bounds
condition on one training panel, seed and assignment schedule.

## Direct comparison with the current method

Always report four paired P minus J differences, including if P misses
a specialist check. Use P/A − J/A overall, P/I − J/I overall, P/A − J/A
on slots 12–15, and the overall difference in the fraction of questions
answered correctly under **both** inputs. The last measure subtracts
J's per-question conjunction from P's. Preserve both inputs and their
common label together in every draw.

Give two-sided simultaneous bootstrap intervals for these four differences
using linear percentile tails 0.05/8 and 1 − 0.05/8. Keep the primary
three-bound family unchanged. Use serial gatekeeping for formal claims.
Only if all three primary checks pass may a direct contrast be called
a gain or loss when its adjusted interval lies entirely above or below
zero. Otherwise these four comparisons remain descriptive. A gain over
J cannot substitute for retention against either specialist. Report
J against the same specialists descriptively on this panel. Do not
subtract results across runs.

## Admission, panels and frozen path

Verify the completed jr1 report SHA256
`b4373f97e8f91055bd12cbc6e46f314e851a669a3407fd9779ff9b898565a579`,
L seal `486532961db2b4092c5d280ccb0e32c18e9d4c3cbe1fcc8c446ac5e53682b982`
and L report `5a74c691fbb608f73fb736e1aa21a3a20890f9dd92539f9a766562b9c3235823`.
Check completion, plan, 112 linked files, source pins, training and fit
seals, timings, exact lookup and the prior receipt chain through rf1.
Verify prior source files individually while allowing the new module.
Keep historical panels, adapted matrices, caches and scores out of
training and scoring. Reuse the frozen L start and COMMON constants.
Use the ledger solely for exclusions. Pin current code, plan, model, environment,
manifest and assignment before optimization.

Reconstruct the ledger through jr1 train seed 133 and dev seed 134.
Require 18,256 distinct unordered key sets and sorted digest
`fc21ab77621e71760534cef43bfcedd9d3884bf446c6a534061bbdad6144277d`.
Use the revision 6 renderer. Draw each background with
`_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))`.

| Split | Seed | Indices | Processing order |
| --- | ---: | --- | --- |
| train | 139 | 0–255 | increasing |
| dev | 140 | 0–511 | shuffle index list once with Random(141) |

Use split plus index for identity. Require 19,024 distinct sets after
both panels. Reject reuse within or across panels or with the ledger.
Require disjoint train and dev name pools and zero shared names, keys,
rendered stems, complete records or question sequences. Report within-panel
repeats and coverage of the shared 512 answer tokens. Retain every row.
No replacement, redraw on collision or exclusion of hard cases.
Only construction and separation checks may access dev before all
four fits are sealed. Keep confirmation, test and composition closed.

Inherit jr1's offline GB10 environment and BF16 SDPA Qwen2.5-1.5B-Instruct
at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Keep the short
16-record layout, both foils, 512-position jump, eight isolated questions
and two per physical quarter. Right pad A and all 16 I passes with zeros
to the batch maximum short length, positions from zero. Keep the causal
tap, frozen COMMON projection, centering and physical order. Use the
same isolated pre-value keys and clean suffix path. Store 16 pairs
of 128-component BF16 keys and values, 8,192 bytes per active bank.
Use FP32 dot products on decoded keys, first maximum and the actual
gathered row, shared across every projection. Target slots serve only
for balancing and audit. No correction of misses.

Keep L after block 26 with relative multiplier 0.5345966219902039.
Differentiate through normalization, add the BF16 delta once, and use
the frozen remaining blocks, final RMSNorm and head. Require exact
zero bypass. The frozen projection F comes from the original L artifact
SHA256 `322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b`.
F serves for initialization and parity checks. Only one bias-free
1,536 × 128 FP32 matrix learns per fit, 196,608 parameters or 786,432
bytes. No writer tag, routed weights, source-dependent preprocessing,
additional bias, learned scale, teacher or changes to writing, retrieval
or backbone. No H or KV fits or scoring.

## Four training runs

In 16 ordered batches of 16 backgrounds, cache the detached clean L
prefix, both raw gathered signals and 128 labels once per batch. Seal
before fitting. Fit A, I, J, P sequentially. Start each from an
independent copy of F. Reuse jr1 torch seed 137 and reset AdamW
each time, betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01,
no clipping. Use mean full-vocabulary next-token cross-entropy.
At zero-based step t = 0…63 use batch t mod 16, pass floor(t / 16),
LR 0.0005 × (1 + cos(π t / 64)). Never restart within a fit.

| Fit | Inputs for each step | Labels per fit | Each question sees A / I |
| --- | --- | ---: | ---: |
| A | 128 A | 8,192 | 4 / 0 |
| I | 128 I | 8,192 | 0 / 4 |
| J | 64 A and 64 I, one input per question | 8,192 | 2 / 2 |
| P | 128 A and 128 I, both inputs per question | 16,384 | 4 / 4 |

For J apply the unchanged jr1 assignment to the new questions. In
each batch b and quarter q, shuffle background indices 0…15 with
`Random(f"slrn-s2/136/{b}/{q}")`. In original suffix order assign
the two questions in that quarter A then I for the first eight shuffled
indices and I then A for the rest. Reverse on odd passes. Verify one
per source in each background-quarter and two per source per question
over four passes. Only the gathered signal enters W.

For P clear gradients once. Use the same ordered batch, labels, clean
prefix and pre-update W for both forwards. Backpropagate half the
128-label A mean, then half the 128-label I mean, accumulating in
FP32 without clearing gradients between them. The objective is
`(CE_A + CE_I) / 2`. Apply exactly one AdamW update including one
weight decay and one LR step. No intermediate update, clipping,
adaptive weighting or averaging of logits, input signals or matrices.
Log both component means, their average and the accumulated gradient
norm. Include both forwards and backwards in the step time. Check this
accumulation against a single mean on a tiny synthetic CPU fixture
outside the experiment. No extra optimizer steps on the real panel.

Verify all 256 updates and 40,960 label presentations from step logs
and training data. Preserve assignment masks, input and label hashes
for each contributing source, batch and pass indices, LR, losses,
finite positive gradient norms, elapsed times, losses by pass and
relative matrix displacement. Check exact warm-start equality, raw A
and I logit parity with F on the first training batch, separate storage,
optimizer scope, finite weights, frozen fingerprints and cache integrity.
Save and reload each FP32 matrix exactly. Seal the four fits and all
training evidence before any dev forward. No checkpoint selection.

## Scoring and receipts

Score A, I, J, P on raw A then I for each projection. Eight cells on
the same 512 dev backgrounds give 32,768 full-vocabulary predictions.
Record FP32 logits hashes, first maximum by token ID, ties, margins,
natural-log NLL, realized injection ratios, clean prefix, input and
weight hashes. For J and P require the same matrix hash on both inputs.
Preserve banks, masks or lengths, tokens, positions, keys, queries,
lookup scores, selected rows, targets and labels. Replay A writes and
reversed I processing on each split's first batch. Check F zero bypass
on the first training batch and all four fitted bypasses on the first
dev batch. Check all dots, maxima, BF16 gathers and bindings. Require
first-record equality for every background and identical fixed-reader
scores for identical signals on the same question. Reverify frozen
state, fitted weights and every linked file after scoring.

Report hits and accuracy, NLL, gain and loss counts, changed misses
and NLL differences. For every projection and the A/A plus I/I
specialist pair report both correct, A only, I only and neither on
the same questions, the both-correct rate and worse marginal accuracy.
Report P and J against the specialist pair and each other. Include
overall, physical quarters, slot zero, slots 1–3, nonzero slots,
identical signals and correct lookups. Keep all questions in primary
comparisons. Provide descriptive 95% paired percentile intervals for
rates, NLL and differences. Divide resampled totals by resampled counts
for variable subsets, count and exclude zero-denominator draws and
mark empty subsets unavailable. Report retrieval misses, margins and
ties separately for train and dev.

Recount from saved arrays. Failed controls, drift, wrong lookup in
either split, missing L evidence or an untimely L seal make the
decision inconclusive. Keep failed thresholds in valid results.
Atomically write and verify a standalone L report and L seal binding
the decision, timing, shared evidence and report digest. Record its
digest and completion time durably **before** final packaging. On a
later failure independently verify and retain the timely L seal and
report any exit or interruption separately. Keep mutable logs outside
the seal. Return the plan, pins, manifest, cache checks,
arrays, four matrices, seals, step and progress logs, controls, timings,
peak memory, report or interruption, stdout, stderr and exit code
privately. No subsequent stage in this run.

## Budget

One idle offline GB10. One 600 s parent deadline through output.
Run only one fit at a time. Cap each synchronized optimizer loop at
15 wall seconds, 60 total. Synchronize before and after each loop and
at each step. Include the forward, backward and optimizer work. Record
wall and CUDA event times. In jr1, L sealed in 213.86 s, the slowest
L fit took 3.42 s and the slowest train and dev batches took 6.01 and
6.21 s. Plan 16 × 6.5 s for train, 32 × 8.5 s for dev, 4 × 15 s for
fits and 100 s for other work. Total 536 s. P timing is unverified.

Use the larger of first and running mean batch time in each phase.
Record measured remaining time, reserve and admission at every check.

- After each train batch reserve estimated remaining train work plus
  60 s for fits, 272 s for dev and 60 s for remaining overhead.
- Before fitting and after each fit reserve 15 s per unfinished fit,
  272 s for dev and 60 s for remaining overhead.
- After each dev batch reserve 1.25 × (estimated remaining dev work
  + 45 s). Enforce the parent deadline throughout.

Stop on insufficient time or a failed control, retain partial evidence
and report the cause. No reduced fallback. Stop for review.
