# H2-T · fixed read gain at frozen weights · 19 December 2026

**This H2-T line is closed at G2a as inconclusive.** Only D1-L P1
at four writes met the preregistered direction rule.
Amplifying both projected reads by 256 gave two new replacement wins
there. One of those replacements already won on the edited input at
unity. That leaves **one additional edited hit**. Across all four
models and both gains, no effective swap had both answers correct.

The cost appeared on near requests. At 128 writes P1 fell from
999 to 497 correct per 1,000, P2 from 999 to 181 and D0-L from
999 to 160. The [original comparison](../at-h2t-2026-12-19/README.md)
remains inconclusive. This diagnostic gives no basis for choosing a
permutation or deploying the gain.

## What counts as a win

The [preregistration](../../at-h2t-gain.md) fixed one common gain from
the [one-write read scales](../at-h2t-frozen-2026-12-19/README.md).
In each block it scaled the projected memory read immediately before
residual addition. All four models used the same checkpoint weights
as in the earlier diagnostic. Each comparison starts from empty state.

On distant histories, swap the requested byte with the candidate at
the smallest other eligible lag. Keep the timing and request fixed.
The replacement margin is its logit minus the largest of the other
255. Three distinct counts matter.

- A **new win** occurs within one gain when the replacement margin
  crosses from nonpositive before the swap to positive after it.
- An **edited hit** means the replacement wins after the swap,
  regardless of its position beforehand.
- A **joint hit** requires a correct original answer and a correct
  edited answer. Ties fail on this test.

Each row below compares 256× with unity on the same effective histories.
Δ margin is the median paired change in the **post-swap** replacement
margin in logits. Each gain/loss column counts histories that changed
status in either direction between gains. Favorable requires positive
Δ margin and more new wins gained than lost, separately for each model
and load. M0 is the order-insensitive control.

| Model | N | Effective | Δ margin | New wins gained / lost | Edited hits gained / lost | Joint hits gained / lost | Favorable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D0-L | 2 | 127 | -0.004618 | 0 / 0 | 0 / 0 | 0 / 0 | No |
| D0-L | 4 | 128 | -0.05998 | 0 / 0 | 0 / 1 | 0 / 0 | No |
| D1-L-P1 | 2 | 127 | 0.07988 | 0 / 0 | 0 / 0 | 0 / 0 | No |
| D1-L-P1 | 4 | 128 | 0.0962 | 2 / 0 | 1 / 0 | 0 / 0 | **Yes** |
| D1-L-P2 | 2 | 127 | 0.05 | 0 / 0 | 0 / 0 | 0 / 0 | No |
| D1-L-P2 | 4 | 128 | 0.05048 | 0 / 0 | 0 / 1 | 0 / 0 | No |
| M0 | 2 | 127 | 1.935 | 0 / 0 | 25 / 1 | 0 / 0 | Control |
| M0 | 4 | 128 | 1.51 | 0 / 0 | 5 / 2 | 0 / 0 | Control |

P1's two crossings were at lags 128 and 192. At lag 128 the
replacement already won after editing at unity. Lag 192 accounts
for the additional edited hit. Both original answers at 256× were
wrong. P1 gained no new wins at two writes, and P2 gained none at
either load despite small positive median margin changes.

M0 illustrates the risk of counting edited hits alone. Across loads
it went from 5 to 32 edited hits out of 255, yet gained no new wins.
Its largest absolute swap-induced logit change at 256× was zero at
two writes and 9.54e-7 at four. The amplified model can favor a stored
value on both inputs without identifying its time.

## Within each gain

The pair shift is the swap-induced change in replacement minus
original logits. The old and replacement margin changes compare each
label against its strongest alternative, after minus before the swap.
All four effect columns are medians in logits. The last column gives
the replacement margin after the swap. M0 differences at rounding
scale have no directional interpretation.

| Model | N | Gain | Pair shift | Δ old margin | Δ replacement margin | Replacement margin after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0-L | 2 | 1 | -4.47e-8 | 6.08e-6 | 2.325e-6 | -1.433 |
| D0-L | 2 | 256 | 8.58e-5 | 0.0008564 | 0.001108 | -1.452 |
| D0-L | 4 | 1 | -1.12e-5 | -2.816e-6 | -3.889e-6 | -1.494 |
| D0-L | 4 | 256 | -0.002883 | -0.0001385 | -0.002985 | -1.525 |
| D1-L-P1 | 2 | 1 | 0.001659 | -0.0009061 | 0.0006734 | -1.426 |
| D1-L-P1 | 2 | 256 | 0.4124 | -0.2035 | 0.1893 | -1.363 |
| D1-L-P1 | 4 | 1 | 0.00142 | -0.0005325 | 0.0009433 | -1.509 |
| D1-L-P1 | 4 | 256 | 0.3281 | -0.1499 | 0.1857 | -1.478 |
| D1-L-P2 | 2 | 1 | 0.0007246 | -0.0003597 | 0.0002837 | -1.445 |
| D1-L-P2 | 2 | 256 | 0.1841 | -0.08959 | 0.05177 | -1.43 |
| D1-L-P2 | 4 | 1 | 0.0004649 | -0.0002925 | 0.000194 | -1.514 |
| D1-L-P2 | 4 | 256 | 0.1229 | -0.07159 | 0.09036 | -1.411 |
| M0 | 2 | 1 | 0 | 0 | 0 | -2.675 |
| M0 | 2 | 256 | 0 | 0 | 0 | -0.5478 |
| M0 | 4 | 1 | -7.451e-9 | 0 | 0 | -2.414 |
| M0 | 4 | 256 | 0 | 0 | 0 | -1.003 |

Pooling the 255 effective swaps for context, the median pair shift
rose from 0.001444 to 0.3428 for P1 and from 0.000595 to 0.1484
for P2, about 237× and 249×. D0-L went from −0.00000575 to
−0.00146. Two settings cannot establish a linear response. Beating
the old label also leaves 254 other alternatives. The spectral
models' median edited replacement margins at 256× remained between
−1.53 and −1.36 logits.

## Near regression across all loads

Each row covers 1,000 paired original histories, 250 per lag at
8, 16, 24 and 31. Near accuracy uses the matrix argmax convention.
Every nonzero loss is flagged. Changes use 256× minus unity.
Accuracy is in percentage points, mean negative log-likelihood
(NLL) in nats and mean true-versus-best-other margin in logits.

| Model | N | Unity hits | 256× hits | Gained | Lost | Δ pp | Δ NLL | Δ margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0-L | 1 | 1000 | 1000 | 0 | 0 | 0.0 | 0.181 | -1.524 |
| D0-L | 2 | 1000 | 1000 | 0 | 0 | 0.0 | 0.527 | -2.420 |
| D0-L | 4 | 1000 | 988 | 0 | 12 | **-1.2** | 1.034 | -3.342 |
| D0-L | 8 | 1000 | 946 | 0 | 54 | **-5.4** | 1.484 | -4.023 |
| D0-L | 16 | 1000 | 830 | 0 | 170 | **-17.0** | 2.191 | -4.982 |
| D0-L | 32 | 1000 | 643 | 0 | 357 | **-35.7** | 3.040 | -6.043 |
| D0-L | 64 | 1000 | 431 | 0 | 569 | **-56.9** | 3.970 | -7.028 |
| D0-L | 128 | 999 | 160 | 0 | 839 | **-83.9** | 4.746 | -7.818 |
| D1-L-P1 | 1 | 1000 | 1000 | 0 | 0 | 0.0 | 0.104 | -1.068 |
| D1-L-P1 | 2 | 1000 | 1000 | 0 | 0 | 0.0 | 0.353 | -1.904 |
| D1-L-P1 | 4 | 1000 | 998 | 0 | 2 | **-0.2** | 0.679 | -2.578 |
| D1-L-P1 | 8 | 1000 | 991 | 0 | 9 | **-0.9** | 0.943 | -3.112 |
| D1-L-P1 | 16 | 1000 | 951 | 0 | 49 | **-4.9** | 1.460 | -3.920 |
| D1-L-P1 | 32 | 1000 | 836 | 0 | 164 | **-16.4** | 2.138 | -4.904 |
| D1-L-P1 | 64 | 1000 | 697 | 0 | 303 | **-30.3** | 2.943 | -5.866 |
| D1-L-P1 | 128 | 999 | 497 | 0 | 502 | **-50.2** | 3.753 | -6.759 |
| D1-L-P2 | 1 | 1000 | 1000 | 0 | 0 | 0.0 | 0.595 | -2.750 |
| D1-L-P2 | 2 | 1000 | 996 | 0 | 4 | **-0.4** | 1.244 | -3.888 |
| D1-L-P2 | 4 | 1000 | 962 | 0 | 38 | **-3.8** | 1.889 | -4.744 |
| D1-L-P2 | 8 | 1000 | 919 | 0 | 81 | **-8.1** | 2.309 | -5.235 |
| D1-L-P2 | 16 | 1000 | 819 | 0 | 181 | **-18.1** | 2.854 | -5.809 |
| D1-L-P2 | 32 | 1000 | 614 | 0 | 386 | **-38.6** | 3.460 | -6.436 |
| D1-L-P2 | 64 | 1000 | 363 | 0 | 637 | **-63.7** | 4.160 | -7.123 |
| D1-L-P2 | 128 | 999 | 181 | 0 | 818 | **-81.8** | 4.649 | -7.621 |
| M0 | 1 | 1000 | 554 | 0 | 446 | **-44.6** | 3.606 | -4.618 |
| M0 | 2 | 1000 | 209 | 0 | 791 | **-79.1** | 4.146 | -5.161 |
| M0 | 4 | 1000 | 83 | 0 | 917 | **-91.7** | 4.546 | -5.510 |
| M0 | 8 | 999 | 41 | 0 | 958 | **-95.8** | 4.766 | -5.586 |
| M0 | 16 | 997 | 22 | 0 | 975 | **-97.5** | 4.783 | -5.376 |
| M0 | 32 | 991 | 16 | 0 | 975 | **-97.5** | 4.639 | -4.908 |
| M0 | 64 | 970 | 7 | 0 | 963 | **-96.3** | 4.126 | -4.046 |
| M0 | 128 | 876 | 13 | 0 | 863 | **-86.3** | 3.245 | -3.030 |

Across 8,000 near histories per model there were no gains. Losses
totaled 2,001 for D0-L, 1,029 for P1, 2,145 for P2 and 6,888 for
M0. Mean NLL increased and mean margin fell in every model/load
cell, including the five with unchanged accuracy. Losses increased
with load for the spectral models. Scaling the whole read magnifies
competing contributions too, and can change the next block's
residual. This experiment cannot isolate those mechanisms.

## G2a decision

Testing stops here. The fixed 256× gain exposed a small directional
effect at high near cost.
Other gains, training with a gain and other read directions remain
untested. No gain sweep or escalation follows from this result.

The six-arm 245-update comparison stays deferred. It would spend
6,021,120 of the 23,584,768 remaining G2a training positions (25.5%) and
change exposure to distant targets, load and competition together.
One-write success would allow order-blind value recognition, and
an early failure would leave later learning open. Reopening requires
a distinct, prespecified question about time binding with a decision
tied to joint distant wins and near costs.

## Scope and audit

The same 256 distant histories per model cover N=2 and N=4 at
lags 128, 160, 192 and 224, 32 per cell. Both duplicate-candidate
histories were retained. One N=2 lag-192 swap exchanged equal values
and was excluded from directional statistics. The N=4 lag-192
duplicate left the selected swap effective. The sample is reused
and conditional on a single training seed.

The [receipt summary](summary.json) records the successful GB10 job at
`8c40df4`, elapsed 212.35 seconds under the 540-second cap. It used
35,979,264 forward positions, zero updates and zero training positions.
The cumulative A-T charge remains 76,439,552 of 100,024,320.
**Remaining G2a budget is 23,584,768 A-T training positions.** The passing
receipt indicates completion of the checks. The direction rule is
evaluated separately above.

The audit matched the report and eight JSONL hashes, checkpoint
references, prior model state hashes, ordered swap identities and
near baseline cells. It recomputed paired outcomes and aggregate
statistics from 1,024 swap rows and 32,000 near rows. The worker
checked native versus unity logits. The offline audit used saved
margins and scores without checkpoint replay, full logit vectors,
independent timing logs or a fresh hash of the matrix directory.

Full aggregate tables include each lag, both directions of paired
changes, per-load scores and control deviations. The raw histories,
private identifiers and device files stay outside this report.

[D0-L](D0-L.json) · [D1-L P1](D1-L-P1.json) ·
[D1-L P2](D1-L-P2.json) · [M0](M0.json)
