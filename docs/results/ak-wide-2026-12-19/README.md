# Wide A-K results on three fresh training streams

At 32 far writes, calibrated Delta-b10 beat M0 on all three pairs.
Mean accuracy rose from **92.43% to 94.95%** and the strict joint
switch rate rose from **85.6% to 89.7%**. The aggregate for the older
half remains unresolved. An exploratory split shows why that matters.
The oldest eight writes lost 42 net correct answers across the three
pairs, while the next eight gained 53.

## What was compared

The [frozen study](../../ak-wide.md) used 32×16 matrices with 2,048
state bytes per block and 977 updates per fit. Initializations 25, 26
and 27 used respective training streams 125, 126 and 127. Within a pair,
the models shared initial backbone and projection weights and the same
ordered examples. Delta-b10 used 2,919,682 trainable parameters, 514
more than M0, an initial write gate of 0.1 and the archived wide seed-11
read gains. These results apply to the full configurations. They cannot
isolate the effects of width, gating or calibration.

All six fits saw the same 1,000 fresh seed-192 evaluation histories.
Each history contained eight queries at distances of 128–255 tokens.
The screen randomly assigned one query per history for a payload edit,
with 125 edits per slot. Each model saw the same target and edit.
A strict switch requires the original target to win outright before
the edit and the replacement to win outright after it. This endpoint
combines baseline recall and response to the edit. The
[previous screen](../ak-replication-2026-12-19/README.md) edited only
Q1 on different histories, so the two switch estimates answer
different questions.

## Prespecified outcomes

Differences subtract M0 from b10. Positive percentage points favor b10
for accuracy and switches. Negative differences favor b10 for negative
log likelihood (NLL). Brackets give nominal 95% paired intervals.

Each pair contributes 8,000 original queries, including 2,999 targeting
writes 1–16, and 1,000 edits. The mean rows sum counts across the three
pairs and give equal weight to each pair's effect. The number of
distinct histories remains 1,000.

| Init | Outcome | b10 / M0 hits | Gained / lost | Difference in pp [95% interval] |
| --- | --- | ---: | ---: | ---: |
| 25 | All queries | 7,598 / 7,420 | 289 / 111 | +2.2250 [+1.7500, +2.7125] |
| 25 | Writes 1–16 | 2,764 / 2,766 | 75 / 77 | −0.0667 [−0.8678, +0.7049] |
| 25 | Joint switches | 895 / 869 | 56 / 30 | +2.6000 [+0.8000, +4.4000] |
| 26 | All queries | 7,602 / 7,357 | 329 / 84 | +3.0625 [+2.5750, +3.5625] |
| 26 | Writes 1–16 | 2,776 / 2,761 | 81 / 66 | +0.5002 [−0.3082, +1.3128] |
| 26 | Joint switches | 892 / 839 | 69 / 16 | +5.3000 [+3.5000, +7.1000] |
| 27 | All queries | 7,587 / 7,407 | 274 / 94 | +2.2500 [+1.7750, +2.7250] |
| 27 | Writes 1–16 | 2,773 / 2,775 | 69 / 71 | −0.0667 [−0.8240, +0.7173] |
| 27 | Joint switches | 904 / 860 | 66 / 22 | +4.4000 [+2.6000, +6.2000] |
| Mean | All queries | 22,787 / 22,184 | 892 / 289 | +2.5125 [+2.2333, +2.7958] |
| Mean | Writes 1–16 | 8,313 / 8,302 | 225 / 214 | +0.1223 [−0.3225, +0.5707] |
| Mean | Joint switches | 2,691 / 2,568 | 191 / 68 | +4.1000 [+3.0333, +5.1667] |

Mean original-query NLL fell from 0.5245 to 0.4144 nats. The following
table gives differences in nats. Every slot has 1,000 observations per pair.

| Query | Init 25 | Init 26 | Init 27 | Equal mean |
| --- | ---: | ---: | ---: | ---: |
| All | −0.1107 [−0.1185, −0.1030] | −0.1202 [−0.1280, −0.1124] | −0.0993 [−0.1068, −0.0919] | −0.1100 [−0.1150, −0.1050] |
| Q1 | −0.0191 [−0.0421, +0.0047] | −0.0157 [−0.0369, +0.0051] | −0.0245 [−0.0443, −0.0044] | −0.0198 [−0.0332, −0.0062] |
| Q2 | −0.0478 [−0.0692, −0.0269] | −0.0441 [−0.0652, −0.0233] | −0.0551 [−0.0783, −0.0319] | −0.0490 [−0.0628, −0.0357] |
| Q3 | −0.0816 [−0.1030, −0.0605] | −0.0860 [−0.1083, −0.0640] | −0.0558 [−0.0748, −0.0366] | −0.0745 [−0.0877, −0.0614] |
| Q4 | −0.0928 [−0.1150, −0.0714] | −0.1124 [−0.1364, −0.0902] | −0.0961 [−0.1168, −0.0764] | −0.1004 [−0.1144, −0.0872] |
| Q5 | −0.1175 [−0.1394, −0.0967] | −0.1524 [−0.1749, −0.1308] | −0.1191 [−0.1405, −0.0975] | −0.1297 [−0.1432, −0.1163] |
| Q6 | −0.1484 [−0.1692, −0.1283] | −0.1475 [−0.1708, −0.1243] | −0.1239 [−0.1462, −0.1017] | −0.1399 [−0.1536, −0.1264] |
| Q7 | −0.1746 [−0.1970, −0.1530] | −0.1800 [−0.2036, −0.1564] | −0.1429 [−0.1638, −0.1230] | −0.1658 [−0.1793, −0.1528] |
| Q8 | −0.2036 [−0.2274, −0.1809] | −0.2235 [−0.2479, −0.2002] | −0.1767 [−0.1996, −0.1547] | −0.2013 [−0.2152, −0.1873] |

All estimates use the same 10,000 bootstrap draws of 1,000 whole
histories with replacement (NumPy PCG64 seed 3645). Each draw uses
ratios of summed counts and then averages the paired effects. Intervals
use the 2.5th and 97.5th percentiles and condition on the six fits.
Across-pair variation combines initialization and training data.
The intervals omit training uncertainty and multiplicity adjustments.
The protocol specified no model quality threshold or equivalence margin.

## Exploratory analysis of write age

Writes 17–32 supplied 592 of 603 net gains (98.2%). Their accuracy
difference was +3.95 pp [+3.60, +4.30]. For writes 1–16 the interval
allows either sign. Averaging the older half hides a deficit on the
oldest targets. Writes 1–8 lost 16, 18 and 8 net hits respectively,
and NLL worsened in each pair.

| Write number | Queries per pair | Gained / lost across pairs | Accuracy difference (pp) | NLL difference (nats) |
| --- | ---: | ---: | ---: | ---: |
| 1–8 | 902 | 44 / 86 | −1.552 [−2.370, −0.730] | +0.0979 [+0.0853, +0.1105] |
| 9–16 | 2,097 | 181 / 128 | +0.842 [+0.307, +1.394] | −0.0319 [−0.0398, −0.0243] |
| 17–24 | 2,927 | 355 / 65 | +3.303 [+2.863, +3.750] | −0.1387 [−0.1456, −0.1321] |
| 25–32 | 2,074 | 312 / 10 | +4.854 [+4.309, +5.410] | −0.2390 [−0.2483, −0.2295] |

Among 387 histories with edits targeting older writes, the joint switch
difference was +0.43 pp [−1.31, +2.18]. For the other 613 it was +6.42
[+5.11, +7.74]. Of the 123 net joint gains, 64 occurred among the
2,729 pair-history observations where both models already ranked the
original target strictly first. The remaining 59 reflect differences in
which model cleared the original-target requirement. Conditioning on
common successes changes the population.

## Exploratory analysis of query position

The average NLL benefit increased monotonically from Q1 to Q8. The
target mix also changed sharply. Out of 1,000 histories per slot, the
counts targeting older writes were **757, 625, 517, 389, 275, 213,
148 and 75**. Randomization selected the edit slot. Query order and
write age remained correlated.

For each query, average its three paired NLL differences. Fit a straight
line against slot number, then repeat after subtracting the within-cell
means of both variables. Cells cross exact intervening write counts
(0–31) with lag bands 128–159, 160–191, 192–223 and 224–255. Refit in
each paired history draw. Cells with varying slot numbers covered 7,961
of 8,000 queries.

| Adjustment | NLL difference slope in nats per slot |
| --- | ---: |
| None | −0.02476 [−0.02700, −0.02250] |
| Write age only | +0.00254 [+0.00035, +0.00481] |
| Write age and lag band | +0.00255 [−0.00014, +0.00527] |

As a second check, the Q8 minus Q1 difference in paired NLL changed
from −0.1815 [−0.2012, −0.1621] to +0.0356 [−0.0009, +0.0725] on
common support. For Q1 and Q8 counts a and b, use the same cell weights
proportional to a × b / (a + b) for both slots, recomputing them in
each draw. Only 38 cells contained both slots, covering 313 Q1 and
264 Q8 observations. The change in target population limits the
comparison. Write-age mix accounts for much of the raw gradient.
A causal effect of query order remains untested.

## Evidence and accounting

The three linked reports for commit
`48b282306d2b3aaa0bcee8ca94472512d9900136` passed. No interruption
appears in the supplied stage output. All 6,000 recorded memory-off
comparisons showed zero change. Independent checks reproduced the
ordered training IDs and query counts (45,913, 45,919 and 45,910),
all evaluation events, assigned edits, primary estimates and intervals
from the paired rows. The audit package omitted the fit checkpoints
and per-arm files, separate preflight attempt and candidate files,
stderr and outer scheduler exit logs. It supports a paired-score audit.
Weights, optimizer state and logits were outside the independent replay.

| Evidence | SHA-256 |
| --- | --- |
| Frozen plan | `274c50a1ee3f689b31fab01bd6282a0f2baefea46219458c8a4d79a3fc3f8c47` |
| Preflight | `6644298c9963d6ea59d7fafd5e808dc4518c17e1693bd8326775f8858f2ac213` |
| Fit | `7c038bd1842f0036ce0c0cbebd9a1c630b41af3a070ea8094bee0c0ed2a9c70a` |
| Screen | `4c8d3e2ce2ecdaa32205a03ec917e551f5e299b2577417c100629002ea9a7070` |
| Paired rows | `10604fac6ade50f609f66e0933f915d66e33b8c1d2b2e8e93e857826bde8a48c` |
| Ordered evaluation IDs | `e428d451b904f0ccec2a433395d32d1022c0080e74c17baebef8c7084272923b` |

The six probes reserved 122,880 positions. The six fits used 24,010,752.
The screen and reused calibration added zero training positions.
This leaves 301,184 of the 24,434,816 available positions.
