# Stage 2 · Can fixed moment correction restore independent recall?

Register on `9439df5782bd1a6a3b52365e72da19847aa66811` before drawing,
coding or scoring. One frozen development diagnostic. In the
[independent writer comparison](adapter-stage2-independent-writer.md)
all three readers lost accuracy. The large shared component of I and
value clustering were exploratory observations. Test a mean correction
and the additional effect of coordinate scaling separately. Do not fit
any weights, tune on answers, select a reader or change the writer.

## Parent and draw

Require #92 report SHA256
`8a0cedd2c37bd178eeabaf773e2919fe7fde6689ea42912cf125bc7be11d2a1b`,
completion, linked files, source pins, controls, 16 budget admissions,
exact lookup, and parent chain through #91 and #81. No historical
scores or vectors enter calibration or evaluation.

Rebuild the exclusion ledger through #92, including all 32-row draws.
Require 15,920 distinct unordered key sets and sorted digest
`ae491a1b0c109270d046fc33405dba9f5e5ff88b8f6d1075d5f7ed941218f203`.
Repeat the #92 nested 16, 32, 64 development draw and input rendering,
replacing seed component 112 by 115 in the dev and both growth streams.
Reserve indices 0…63 in natural order for calibration only. Shuffle
indices 64…319 once with Random(116) for evaluation. Reject any
background key-set collision, including across splits. Require 16,880
distinct sets. Individual stems and values can recur. Report cross-split
overlap of individual retained stems and complete retained records.
Seal all cases, token IDs, independent inputs, slots, targets, orders,
model and source hashes before calibration. Keep test and confirmation
sealed. No scoring at 32.

## Unscored calibration

Keep #92's frozen BF16 Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, tokenizer, libraries,
SDPA path, COMMON projection and existing centering. Use batches of 16
backgrounds padded to the batch maximum long width, positions from zero.
For each calibration batch compute only the short contextual A values and
the isolated I values, with the same 16 independent passes and projection
shapes as #92. Require identical first rows. No queries, lookup, logits
or reader calls on this panel. Every stored row contributes, irrespective
of which keys a question would target.

Use only the two arrays of decoded BF16 bank values. Compute a single
128-component mean and population standard deviation per bank across
all 1,024 rows, in fixed background then slot order with NumPy float64.
No paired regression, regularizer, clipping or choice of statistics.
Reject nonfinite values or any nonpositive standard deviation. Save
the calibration bank bits, costs, means and standard deviations and
seal their hashes before the first scored batch. Check them again by
reloading the calibration arrays.

## Fresh comparison

Use these five arms in order on all 256 scored backgrounds.

| Arm | Value placed in each retained row |
| --- | --- |
| A | #92 original 16-record context |
| D | #92 full 64-record context, same 16 retained rows |
| I | #92 each record alone with the original header |
| M | (I − mean_I) + mean_A |
| S | (I − mean_I) × (sd_A / sd_I) + mean_A |

Apply M and S row by row to the same stored I values, using only
the sealed global constants. Compute on CPU in float64, cast through
FP32 to contiguous BF16 once per output. No evaluation moments or
matched contextual information in either transform. The map acts on
all 16 rows before any gather from that bank. It cannot change an
address. A and D serve only as evaluation baselines. No per-history
centering, re-normalization of stored values or reader recalibration.

Follow #92 for one isolated short query path, one FP32 first-maximum
dot lookup and hard gather using the same decoded BF16 keys in every
arm. Never use targets to choose a slot. Every reader gets the same
actual signal for an arm. Retain the same 8 KiB bank, plus four global
FP64 vectors shared across backgrounds (4 KiB). L remains primary
after block 26, H diagnostic after final RMSNorm with L's norm ratio,
KV the explicit reference. Preserve #81 weights, scales and clean
prefixes. Use all eight questions, two per physical quarter.

Preserve #92 first-batch checks for original A and D rewrite parity,
reverse I order and zero versus bypass. Require first-row A/I equality
throughout. Retain the #92 inputs and receipts, all bank bits, maps,
queries, dots, selected slots, actual signals, prefix and input hashes,
logit digests, scores, top IDs and margins. Recompute the moment map
from the sealed calibration values and verify exact BF16 bits for M
and S, including unused rows. Independently validate gathers, reader
bindings and unchanged frozen state. Exercise identity, known shift
and scale, invalid variance, row isolation, corruption and wrong
lookup on CPU. Drift, failed controls and nonfinite evidence are
inconclusive. Show all rows and correctly retrieved rows separately.
Withhold attribution on any wrong slot.

## Decisions

Score full-vocabulary hits, 2,048 questions per reader per arm, 30,720
predictions. Primary comparison S − I for L overall. Positive differences
mean more hits in the first named arm. Use all rows for decisions.
Report these eight percentage-point contrasts per reader.

| Contrast | Question |
| --- | --- |
| A − I | Does the short contextual advantage replicate? |
| M − I | Does the mean shift help? |
| S − I | Does matching both moments help? |
| S − M | Does scaling add anything after the shift? |
| S − A | What remains relative to short context? |
| S − D | How does S compare with long context? |
| 2M − A − I | Does M close more than half of the short-context deficit? |
| 2S − A − I | Does S close more than half of that deficit? |

Compute per-question differences then average within background for
overall, first quarter, last quarter and last minus first quarter.
Use one shared NumPy default_rng(117) draw of 100,000 paired resamples
of 256 backgrounds with replacement, int32 indices, linear percentile
intervals. Adjust all 96 intervals with two-sided Bonferroni tails
0.05/192. Intervals condition on one sealed calibration panel.

Call gains or losses only when the corresponding adjusted interval
excludes zero. For M or S to recover most of the deficit require
positive adjusted lower bounds for A − I, the arm minus I and its
twice-arm contrast in the same subset. Apply this rule to overall,
early and late separately. Report harm and recovery explicitly. The
last-minus-first contrast measures change only. An interval crossing
zero cannot establish parity or that the scale step is unnecessary.

Give descriptive 95% paired intervals for hits and NLL overall and
by quarter, including M versus A and D, L versus H and KV. Report
gains, losses, changed misses, cosine and relative L2 change with
the second arm as baseline for all ten arm pairs. Include first-slot
counts. Moment correction cannot test every possible change of basis,
identify a unique cause or establish whether a refit is needed.

## Return

One idle offline GB10, fresh output, parent limit **600 s** including
calibration, input checks, controls and recount. Estimate 260–400 s
from #92's 211 s plus four calibration batches, six more reads per
scored batch and more contrasts. Retain every completed batch. After
each calibration batch reserve 20 s per remaining calibration or scored
batch plus 75 s for controls and output. During scoring use #92's
1.25 × (remaining batches × larger of first and running mean synchronized
batch seconds + 45 s). Record timings separately for calibration,
writers, transformations and controls, plus peak memory. Preserve
partial evidence. Return the plan, pins, manifest, calibration seal,
arrays, controls, timings, report, completion or interruption, stdout,
stderr and exit code privately. Stop for review on every outcome.
