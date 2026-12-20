# Wider keys bring A-K retention within margin at 32 writes

**Stop at 64×16 for this load.** The b10 accuracy gap against M0 on
the oldest eight writes moved from −2.307 to +0.038 percentage points.
Widening the keys improved b10 accuracy by 9.162 points on those queries
and 4.796 points overall. All ten
[prespecified checks](../../ak-capacity.md) passed. There is no trigger
for a hybrid fit.

Doubling the key dimension K from 32 to 64 costs 4,096 extra state
bytes per sequence across two blocks. Each matrix grows from 2,048 to 4,096 bytes in FP32.
Both families gain 16,384 trainable parameters. For a fixed 32×16 budget,
the [previous retention result](../ak-retention-2026-12-20/README.md)
still applies.

## Matched confirmation

All twelve models saw the same 16,384 fresh A1 far/32 histories on seed
196, with eight queries per history and lags of 128–255 tokens.
Of 131,072 queries per fit, 14,927 in 8,054 histories targeted
chronological writes 1–8. Each such write has 24–31 later writes.
A strict switch requires unique first place on both the original and
replacement answers for one assigned edit per history. Each of the
eight query slots received 2,048 edits. All twelve models reported
zero memory-off leakage and no ties at the target margin.

M0 sums outer products. Calibrated b10 starts its learned write gate
at 0.1 and subtracts the current prediction before writing. Both
families use 16 value channels. The table gives equal means over three
matched initializations. Lower negative log likelihood (NLL) is better.

| Model | All accuracy | Oldest accuracy | All NLL | Oldest NLL | Strict switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32×16 M0 | 92.257% | 92.300% | 0.5270 | 0.5281 | 86.025% |
| 32×16 b10 | 94.808% | 89.994% | 0.4119 | 0.6288 | 90.540% |
| 64×16 M0 | 99.113% | 99.118% | 0.1363 | 0.1368 | 98.301% |
| 64×16 b10 | 99.604% | 99.156% | 0.0908 | 0.1357 | 99.247% |

## Decision

Each gap is b10 minus M0 at the stated width. The interaction measures
how that gap changes when K doubles. Within each family, change means
the score at K = 64 minus the score at K = 32. Units
are percentage points (pp) and nats. Brackets give paired 95% intervals.

| Contrast | Oldest accuracy (pp) | Oldest NLL (nats) | All accuracy (pp) | Strict switches (pp) |
| --- | ---: | ---: | ---: | ---: |
| K = 32 gap | −2.307 [−2.524, −2.097] | +0.1006 [+0.0974, +0.1039] | +2.551 [+2.480, +2.622] | +4.515 [+4.250, +4.783] |
| K = 64 gap | +0.038 [−0.042, +0.118] | −0.0011 [−0.0025, +0.0003] | +0.491 [+0.464, +0.518] | +0.946 [+0.840, +1.050] |
| Interaction | +2.345 [+2.118, +2.573] | −0.1017 [−0.1051, −0.0983] | −2.060 [−2.137, −1.984] | −3.569 [−3.851, −3.284] |
| b10 change | +9.162 [+8.866, +9.457] | −0.4930 [−0.5009, −0.4849] | +4.796 [+4.724, +4.869] | +8.708 [+8.435, +8.976] |
| M0 change | +6.818 [+6.553, +7.080] | −0.3913 [−0.3982, −0.3843] | +6.857 [+6.769, +6.946] | +12.276 [+11.945, +12.600] |

- The original deficit reproduced on both endpoints. The interaction
  favored widening for accuracy and NLL, including both point estimates
  in each of the three pairs. Wider b10 also improved on both measures
  against its own baseline.
- At K = 64 the accuracy lower bound exceeded −0.5 pp and the NLL upper
  bound stayed below +0.02 nats. These margins define an acceptable residual
  gap. They do not prove exact equality or oldest-write superiority.
- Against both K = 64 M0 and K = 32 b10, lower bounds cleared −0.5 pp on
  all-query accuracy and −1 pp on strict switches.

For each of 10,000 PCG64(3726) draws we resampled histories together
across arms, queries and edits, divided totals by eligible counts, and
averaged the three paired effects equally. The linear percentile
intervals condition on these fits. The pairs below show variation
with initialization and training stream. Gains and losses count
oldest answers correct only for b10 or only for M0, respectively.

| Pair | K | Gains | Losses | Oldest pp | Oldest NLL | All pp | Strict pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25/125 | 32 | 247 | 549 | −2.023 | +0.0877 | +2.582 | +4.364 |
| 25/125 | 64 | 31 | 63 | −0.214 | +0.0064 | +0.360 | +0.604 |
| 26/126 | 32 | 250 | 581 | −2.217 | +0.0997 | +2.682 | +5.182 |
| 26/126 | 64 | 81 | 56 | +0.167 | −0.0059 | +0.583 | +1.117 |
| 27/127 | 32 | 240 | 640 | −2.680 | +0.1145 | +2.390 | +3.998 |
| 27/127 | 64 | 67 | 43 | +0.161 | −0.0037 | +0.529 | +1.117 |

## What the accuracy ceiling hides

At K = 64 both families average over 99% accuracy. The b10 lead shrank
from 2.551 to 0.491 pp, yet its relative reduction in M0 errors grew
from 32.95% to 55.36%. On the oldest writes, b10 gained 179 answers and lost
162 compared with M0. Net counts by pair were −32, +25 and +24.

Here the error reduction is one minus b10 errors divided by M0 errors, pooling
equal-sized pairs. Counts are model–query outcomes. Each bootstrap
draw keeps repeated observations of one history together. These
additional summaries are exploratory.

| Scope | M0 errors | b10 errors | Relative reduction (%) |
| --- | ---: | ---: | ---: |
| K = 32, all | 30,447 | 20,415 | +32.95 [+32.18, +33.72] |
| K = 64, all | 3,486 | 1,556 | +55.36 [+53.29, +57.39] |
| K = 64, oldest | 395 | 378 | +4.30 [−5.06, +12.83] |

| Write ranks | Queries per fit | K = 32 gap (pp) | K = 64 gap (pp) | K = 64 NLL gap (nats) |
| --- | ---: | ---: | ---: | ---: |
| 1–8 | 14,927 | −2.307 | +0.038 | −0.0011 |
| 9–16 | 33,329 | +1.048 | +0.364 | −0.0302 |
| 17–24 | 47,461 | +3.306 | +0.569 | −0.0519 |
| 25–32 | 35,355 | +5.006 | +0.697 | −0.0699 |

At K = 64, compare each model’s error rate on writes 1–8 with
its rate on writes 25–32. The older writes cost b10
+0.668 [+0.580, +0.758] pp and M0
+0.009 [−0.094, +0.113] pp. The excess age
penalty for b10 is +0.659 [+0.560, +0.756] pp
and +0.0688 [+0.0671, +0.0705] nats. Matching M0
on the oldest writes can coexist with a larger b10 advantage on recent
writes. Natural age groups also differ in lag and query composition.

## Removing later distractors at fixed width

The six archived 32×16 fits replayed all 4,096 open seed-193 histories.
All original predictions and NLL vectors matched the prior study.
We masked 16 unqueried writes after rank eight at both memory inputs.
Events, labels, lags, query order and original age groups stayed fixed.
There were 3,834 oldest queries in 2,096 histories. Baseline intervals
use the new resampling seed.

| 32×16 contrast | Oldest pp | Oldest NLL (nats) | All pp |
| --- | ---: | ---: | ---: |
| Intact gap | −1.904 [−2.338, −1.467] | +0.0981 [+0.0916, +0.1044] | +2.536 [+2.396, +2.677] |
| Reduced-load gap | +0.191 [+0.044, +0.343] | −0.0151 [−0.0177, −0.0125] | +0.399 [+0.352, +0.446] |
| Interaction | +2.095 [+1.641, +2.549] | −0.1132 [−0.1185, −0.1078] | −2.137 [−2.284, −1.993] |
| b10 change | +9.146 [+8.612, +9.677] | −0.4912 [−0.5040, −0.4783] | +4.838 [+4.699, +4.975] |
| M0 change | +7.051 [+6.560, +7.541] | −0.3780 [−0.3885, −0.3674] | +6.975 [+6.806, +7.135] |

On writes 1–8, the net b10 hit differences for pairs 25–27 moved from
−60, −62, −97 to +8, +15, −1. Both models benefited.
The mask uses future knowledge of which keys will be queried. It
measures interference from distractors and cannot be used online.

On the intact b10 pass, each later write transforms an earlier key
direction by `u ← u − β k (kᵀu)`. The trace starts with the original
unit key. Its initial query projection was approximately 1. The table
averages squared norm and final query projection over eligible queries
and the three fits, in block 1 / block 2 order.

| Write ranks | Retained squared norm | Final query projection |
| --- | ---: | ---: |
| 1–8 | 0.8147 / 0.8073 | 0.8964 / 0.8917 |
| 9–16 | 0.8665 / 0.8607 | 0.9264 / 0.9228 |
| 17–24 | 0.9169 / 0.9130 | 0.9548 / 0.9524 |
| 25–32 | 0.9711 / 0.9696 | 0.9845 / 0.9836 |

The trace isolates one linear contribution given the realized keys
and gates. It does not measure total recall or show what changed in
the K = 64 projections. The control and the widening test together
support sensitivity to memory load. Key geometry, parameter count and
b10 calibration also changed with width. This experiment cannot
isolate the contribution of state size alone.

A harder test could reuse the frozen fits at 64 writes without spending
training positions. Compare both widths on the same natural histories.
At K = 64 and 64 writes the oldest quarter is ranks 1–16, with 48–63
later writes. That roughly restores the original ratio of subsequent
writes to key width. Also report ranks 1–8 separately for the original
absolute cutoff, and check lag and query-slot balance. This comparison
remains open.

## Run evidence

The [capacity protocol](../../ak-capacity.md) paired initializations
25, 26 and 27 with training streams 125, 126 and 127. The initial
backbone and ordered stream matched the corresponding earlier fit.
Each new M0 model had 2,935,552 trainable parameters and each b10 had
2,936,066. One seed-11 pilot supplied read gains of 10.21449 and
10.32837 to all three b10 fits. Each probe reported gradient, cache,
mask, memory-off and exact restart checks passing.

Each fit completed 977 updates of 4,096 positions. The table gives
recorded wall seconds and final step loss for M0 / b10. Final step
loss is a training diagnostic.

| Pair | Training queries per fit | Wall seconds | Final loss |
| --- | ---: | ---: | ---: |
| 25/125 | 45,913 | 20.81 / 48.48 | 0.2128 / 0.2374 |
| 26/126 | 45,919 | 20.05 / 48.17 | 0.3690 / 0.3129 |
| 27/127 | 45,910 | 19.99 / 48.59 | 0.1088 / 0.0582 |

The dispatcher reported exit code 0 on one GB10 for preflight
(54.77 s), fit (216.04 s) and screen (607.85 s).
No interruption appears in the supplied logs. Both inventories
of the 34 original wide files agree with the archived receipts.
Preflight and fit logged Triton 3.9’s default of enabled FP fusion.

The audit checked report chaining, supplied file digests, calibration
bits and all 5,862 logged updates. Reconstructing the three training
streams confirmed the ordered IDs, fingerprints and per-update query
counts for both arms. The audit independently regenerated the two
sets of histories, suppression masks and confirmation edits. It checked
the original seed-193 replay, both sets of hit transitions and all 580
paired effects and intervals. All ten checks agreed. The maximum
absolute change from independent recomputation was below 1e−10.
Strict Mac replay failed exact JSON equality on 189 control and 396
confirmation floating-point values. The maximum absolute differences
were 1.00 × 10⁻¹⁵ and 3.33 × 10⁻¹⁶ respectively. Only the numerical
effects differed. No decision changed.

Checkpoint weights, optimizer state and full logits were unavailable
for independent inference. The audit checks the supplied scores,
ranks, leakage summaries and traces. It cannot reconstruct them from
the models.

The six probes reserved 122,880 positions and the shared pilot
reserved 98,304. Fits consumed 24,010,752. Both the suppression
control and confirmation used zero training positions. The total of
24,231,936 leaves **2,432 positions** from 234,368 carried forward
plus 24,000,000 added.

| Evidence | Git commit or SHA-256 |
| --- | ---: |
| Runner | `fa6ec6f72f21048fed16e2f2f6de3d51f0793110` |
| Plan | `b13a530128ef066da140c3778a77940e1ac914f680842f861501ff17ffa46025` |
| preflight/report.json | `1ffc615066e0ec6f4551f09b82ea1b041935c8f0a780a478121745d918229c10` |
| preflight/control.jsonl | `7d0cbc07ed99debde628ee97ff550653faac628497e2de66c47ba7a3a7461cf1` |
| fit/report.json | `e9aeece611ca8834fa62b038820670bfb0e5a8a7bc4e95941373952376affa0a` |
| screen/report.json | `a086185edbc33c7b9341287121d8892fb575db8cb0314ad7ddc85bbcbd054f3a` |
| screen/natural.jsonl | `2e3def9ca1ed4df9db23298c4d97d336e2b819b18644311210edb498c59f00e7` |
