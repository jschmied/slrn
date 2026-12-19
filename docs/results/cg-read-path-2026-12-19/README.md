# CG-K · frozen read path · 19 December 2026

**Review decoder separation on frozen states first.** At update 245 the
first block lost 28.71 percentage points of cross-key byte accuracy in
C2-0 and 22.27 in Q4-0 between gate and output projection. Both exceed
the [protocol](../../cg-read-path.md) threshold of 10 points. The loss
was already present at initialization. No saturation flag fired.

Fixed scaling met its numerical criteria in both arms, but the decoder
check takes priority. Scaling left C2-0 at 2 correct far answers out of
384 and moved Q4-0 from 2 to 5. The conditional pilot was **not
promoted**. The [v2 stop](../cg-k-v2-2026-12-19/README.md) stands.
The [next frozen review](../../cg-decoder.md) tests whether the
two-key result generalizes and whether changing the decoder metric
helps the vocabulary head at matched read norms.

## Where separation changes

For each block and key 0 or 1, the diagnostic constructed 256 isolated
byte reads at lag 192. Each byte had to match its counterpart under the
other key more closely by cosine than all 255 alternatives. Ties missed.
Entries are percentages averaged over both directions, in order from
gated input through `W_read_a` and `W_read_b`. M0 goes directly from
its matrix read through `W_out`.

| Arm | Block | Initialization | Update 245 |
| --- | ---: | ---: | ---: |
| C2-0 | 0 | 100 → 73.63 → 67.38 | 100 → 77.54 → 71.29 |
| Q4-0 | 0 | 100 → 73.63 → 67.38 | 100 → 83.20 → 77.73 |
| C2-0 and Q4-0 | 1 | 100 → 100 → 100 | 100 → 100 → 100 |
| D0 | 0 | 100 → 29.49 → 28.91 | 100 → 35.94 → 32.23 |
| D0 | 1 | 100 → 66.02 → 58.01 | 100 → 68.55 → 62.30 |
| M0 | 0 and 1 | 100 → 100 | 100 → 100 |

Most of the block 0 loss occurs at the first linear map. Both primary
arms improved over their initial projected accuracy. This measures a
change in geometry along the read path, independently of the vocabulary
head. It cannot establish that the decoder caused the recall failure.
Block 1 retained perfect separation even with low far accuracy.
[Dictionary measurements](geometry.csv) include both directions and
centered effective ranks by key. No dictionary had zero rank. At 245, the C2-0 block 0
ranks for keys 0 and 1 fell from 26.13 and 18.77 at the gate to
13.61 and 12.27 after projection. M0 retained perfect matching with
final ranks near 14.5, so rank alone does not determine separation.

## Read amplitude and competition

The comparison reused initialization 61, data 62 and the same first
128 validation histories per near and far cell at N=1, 4 and 16.
Only the first query counted. These are native far N=1 medians at 245,
in block 0 / block 1 order.

| Arm | Matched RMS | Gated RMS | Projected read RMS |
| --- | ---: | ---: | ---: |
| C2-0 | 0.02214 / 0.02278 | 0.00175 / 0.00178 | 0.00178 / 0.00184 |
| Q4-0 | 0.02214 / 0.02272 | 0.00175 / 0.00180 | 0.00182 / 0.00185 |
| D0 | 0.01111 / 0.01136 | 0.00087 / 0.00087 | 0.00088 / 0.00088 |
| M0 | 0.16848 / 0.16443 | — | 0.16744 / 0.16497 |

The vector reads distribute the match over 256 coordinates versus
16 for M0. The gate then weights disjoint mode slices. Median RMS
fell sharply at the gate and changed little across the projections,
even where byte separation fell. From initialization to 245, median
isolated read RMS grew only 1.92% / 6.17% for C2-0 and 3.75% / 7.05%
for Q4-0.

At far N=16, the median projected norm of the **sum** of competing
writes ranged from 0.118 to 0.127 across the two primary arms and
blocks, versus 0.028 to 0.033 for the target. Median cosines ranged
from −0.040 to 0.005. Scaling multiplies both contributions together.
[Native path measurements](path.csv) include both milestones, target
and other components, gate effective mode counts and residual ratios.
Fields are medians unless marked `mean_` or `_defined`. The latter
counts valid observations when a quantity was undefined for some or
all histories. Blank metrics are undefined or inapplicable.

## Calibration and frozen replays

At initialization each byte b used one matching write with key
17b modulo 4096, lag 192 and zero public lag features. S divides
M0's midpoint median projected RMS by the corresponding arm median
and applies that fixed multiplier once per block at 245.

| Arm | Calibration RMS, block 0 / 1 | S, block 0 / 1 |
| --- | ---: | ---: |
| C2-0 | 0.001730 / 0.001773 | 90.079 / 86.013 |
| Q4-0 | 0.001730 / 0.001773 | 90.079 / 86.013 |
| D0 | 0.000885 / 0.000897 | 176.044 / 169.898 |
| M0 | 0.155835 / 0.152467 | Reference only |

Benefit is native minus scaled mean NLL in nats. The two higher loads
receive equal weight. Hit counts cover 384 first queries per distance.

| Arm | Far N=1 benefit | Far N=4,16 benefit | Far N=1 margin change | Far hits native → S | Near hits native → S |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-0 | 0.0781 | 0.1206 | +0.0988 | 2 → 2 | 195 → 205 |
| Q4-0 | 0.0797 | 0.1095 | +0.1004 | 2 → 5 | 195 → 207 |
| D0 | 0.0534 | 0.1186 | +0.0686 | 2 → 4 | 195 → 207 |
| M0 | — | — | — | 184 | 347 |

S cleared both 0.05-nat thresholds and improved isolated margins.
Both primary arms had positive NLL benefits in both lag strata at
each far load.
The mean far margin after scaling remained negative for both primary
arms (−1.44 and −1.43). Neither gained an isolated far hit. Q4-0 gained one at
N=4 and two at N=16 with no far losses. Near gains and losses were
27 and 17 for C2-0 and 27 and 15 for Q4-0. Every near cell stayed
within the 0.10-nat and five-point cost limits. C2-0 lost one net
near hit at N=16.

U makes the gate uniform and D removes decay. Each restores the native
projected norm per block and history. SU scales U and uses S as its
reference. Against native, U and D each changed zero hits and improved
mean far NLL by less than 0.0003 nat in either primary arm. SU improved
on S by 0.0165 and 0.0186 nat respectively. All three met the 0.05-nat
near cost limit but missed the 0.05-nat far benefit threshold.

[Scores and paired changes](scores.csv) include equal-weight means,
all cells and far lag strata below 192 and at least 192. Counts remain
totals. Accuracy is a fraction, net change is in percentage points and
margin is the target logit minus the largest competing logit.

## Gradients and arithmetic

On the first eight histories per cell, the largest [saturated fraction](saturation.csv)
at 245 was 1.76% for C2-0 and 1.46% for Q4-0, well below the 50% flag.
The test counted active tanh coordinates with absolute value above 0.99.
For block 0, the [mean NLL gradient](gradients.csv) norm on `U_k1`
was 1.41e−9 and 1.18e−9 at far N=1 versus 0.0624 and 0.0398 at N=16.
The isolated result is consistent with cancellation of a tied unit
key at zero phase. Competing writes break that identity.

[Reconstructed AdamW updates](updates.csv) at 245 ranged from 0.043%
to 0.137% of previous weight norms across primary memory factors.
They reflect the original mixed batch. All gradient and update ratios
had nonzero denominators. On the first far N=16 history, dense, serial
and analytic target and other-write derivatives agreed within 5.49e−7
relative L2 error (limit 1e−4). The largest absolute difference from
the FP64 central difference for the other write was 3.70e−7. This
checks one contraction per block and arm.

## Evidence and limits

[Summary](summary.json) retains all decision flags, calibration values,
derivative checks and reported state, checkpoint and row-file hashes.
Arrays use block order 0, 1.

| Commitment | Revision or SHA-256 |
| --- | --- |
| Diagnostic revision | `66962629bc950aa5243b615a74832959cb52a082` |
| Diagnostic report | `2d5ca984a237296fdc4f2ba6b8b2d320216977272c89f75d5866fa97db361620` |
| V2 fit revision | `2151c41cdb1268b43d870d0a9031a2b2fc23dcfa` |
| V2 signal report | `2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051` |

The [diagnostic](../../../eval/cg_read_path.py) used deterministic
single-thread CPU FP32 and zero training positions. It checked the
stopped v2 evidence chain, frozen states, native replay and additive
reconstruction. It reported no prediction disagreements at 245.
Local review verified the report digest, matched checkpoint metadata,
recomputed the decision and checked the exported aggregates. Native
cell hits matched v2 throughout. Maximum absolute differences in cell
mean NLL and margin were below 1.1e−7 and 1.8e−7 respectively.

Raw rows and checkpoint binaries remain on the execution host and
were not independently rehashed here. These are exploratory results
on previously observed histories from one seed pair. They cannot
establish a benefit from training with scale or a preference between
complex and quaternion binding.
