# CG-K · frozen width test · 19 December 2026

**Trace alignment with the residual stream and vocabulary head before
widening.** On far single writes, both C2-0 and Q4-0 recovered all 128
answers by matching the projected read to byte templates. The vocabulary
head got **one of 128** in each arm, both at native scale and with the
fixed read multiplier S. Under competition, the wider template comparison
beat the learned 32-dimensional baseline but missed the required advantage
over uniform gating. The [fixed rule](../../cg-width.md) keeps fits closed.
The [proposed alignment trace](../../cg-alignment.md) tests whether
changing the written byte changes its preference over a rival.

## What the read recovers

The [earlier decoder test](../cg-decoder-2026-12-19/README.md) compared
dictionaries across different keys. Here each block used the actual
query key for both its intact read and 256 isolated byte templates.
Every template aged 192 steps, including on near histories. The combined
score averaged the two block cosines **for each byte** before ranking.
A tie with any rival missed. The vocabulary head scored the same first
queries separately.

Each cell has 128 histories. **Pre** is the match before gating in the
vector arms and the matrix match in M0. **Output** is the template score
after the learned projection BA or M0's W_out. S uses the
[frozen calibration](../cg-read-path-2026-12-19/README.md) in both
blocks. Positive scaling cancels in cosine. M0 had no S replay.

| Arm | Far writes | Pre hits | Output hits | Native head | S head |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-0 | 1 | 128 | 128 | 1 | 1 |
| Q4-0 | 1 | 128 | 128 | 1 | 1 |
| M0 | 1 | 128 | 128 | 76 | — |
| C2-0 | 4 | 128 | 76 | 1 | 1 |
| Q4-0 | 4 | 128 | 74 | 1 | 2 |
| M0 | 4 | 128 | 128 | 69 | — |
| C2-0 | 16 | 84 | 13 | 0 | 0 |
| Q4-0 | 16 | 84 | 8 | 0 | 2 |
| M0 | 16 | 124 | 119 | 39 | — |

At far N=1, **each block alone** also recovered 128/128 after projection
in all three arms. At N=16, even the pre-gate comparisons missed 44
answers per vector arm. The isolated result shows that this fixed rule
can recover a byte from the projected read. It does not show how the
network uses that direction after addition to the residual stream.

## Does widening beat the fixed-width control?

Competition equally weights far N=4 and N=16. V32 expresses gated x in
the learned row space of the first decoder factor. U32 uses the same
space with uniform gating on both read and templates. Each V64 retains
V32 and appends 32 orthogonal directions from one of four fixed draws
shared across arms and blocks. V64 means average four accuracies.
No draw votes on another draw's prediction.

| Arm | Load | Gated x | V32 | U32 | Mean V64 | V64 − V32 (pp) | V64 − U32 (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-0 | 4 | 87.50% | 64.06% | 82.03% | 79.49% | +15.43 | −2.54 |
| C2-0 | 16 | 20.31% | 9.38% | 19.53% | 12.11% | +2.73 | −7.42 |
| C2-0 | Competition | 53.91% | 36.72% | 50.78% | 45.80% | +9.08 | −4.98 |
| Q4-0 | 4 | 88.28% | 60.16% | 72.66% | 77.54% | +17.38 | +4.88 |
| Q4-0 | 16 | 24.22% | 9.38% | 13.28% | 16.99% | +7.62 | +3.71 |
| Q4-0 | Competition | 56.25% | 34.77% | 42.97% | 47.27% | +12.50 | +4.30 |

All eight draws beat V32 by at least five competition points. In
draw order 0–3 the hit counts out of 256 were 123, 115, 112 and 119
for C2-0, and 128, 121, 114 and 121 for Q4-0. V32 scored 94 and 89.
U32 scored 130 and 110, gaining 46 and losing 10 answers relative to
V32 in C2-0, gaining 34 and losing 13 in Q4-0.

The **only failed qualification check** in either arm was the required
five-point competition advantage of mean V64 over U32. Neither arm
lost accuracy versus V32 on far N=1 or any near cell when averaged over
draws. U32 matched or beat mean V64 only in C2-0, so the two-arm gate
rule also missed. Both arms cleared 90% at BA and stayed at or below
5% with the S head at far N=1. This selected the alignment rule.
M0 was descriptive throughout.

## Where competition first cost an answer

For each history the diagnostic reconstructed the target contribution
offline. It counted the first stage where that contribution alone won
and the intact read missed. The combined counts below are mutually
exclusive. None means no such loss along the chain. A later stage can
restore a hit. U32 and V64 are alternatives outside the chain.

| Arm | Far writes | Pre | x | V32 | A | BA | W_out | None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-0 | 4 | 0 | 16 | 30 | 5 | 5 | — | 72 |
| Q4-0 | 4 | 0 | 15 | 39 | 5 | 4 | — | 65 |
| M0 | 4 | 0 | — | — | — | — | 0 | 128 |
| C2-0 | 16 | 44 | 62 | 16 | 0 | 1 | — | 5 |
| Q4-0 | 16 | 44 | 58 | 21 | 1 | 1 | — | 3 |
| M0 | 16 | 4 | — | — | — | — | 5 | 119 |

At four writes V32 was the most frequent first loss in both vector
arms. At 16 writes, 106 C2-0 and 102 Q4-0 histories first lost the
answer by the end of gating. Mean target-minus-best-rival cosine
gaps at BA fell from +0.452 target-only to −0.241 intact for C2-0 and
from +0.449 to −0.224 for Q4-0. M0's W_out gap fell from +0.498 to
+0.199. These comparisons locate interference under this scoring rule.
They cannot isolate a causal training bottleneck.

## Data and evidence

The [diagnostic](../../../eval/cg_width.py) used deterministic one-thread
CPU execution, native FP32 operations and FP64 offline bases and cosines.
It reused the stopped [v2](../cg-k-v2-2026-12-19/README.md) update-245
states, initialization 61 and the first 128 seed-62 validation histories
in each of six cells. It added **zero training positions**. Only combined
intact scores and the specified head check entered the decision.

Far histories exposed all nominal writes. In near N=16, only one to
six writes preceded the query. Three far N=16 histories and one near
N=16 history contained another visible copy of the target byte. All
were retained. Fixed-lag mismatch can contribute to misses. These
are repeated observations on one seed pair. The extensions have no
trained mapping into the residual stream. This test establishes
neither an information bound nor the benefit of fitting a wider model.

- [Scores](scores.csv) include both blocks and their combination,
  intact and target-only, all stages and draws, ranks, gaps and paired
  changes. References are V32 for vector arms and pre for M0 within
  each view and mode. V64 means have no individual hit or flip counts.
- [First losses](first_loss.csv) cover N=4 and 16 for every view.
  [Head results](heads.csv) give hits and accuracy by cell.
- [Far lag strata](lag_strata.csv) split head and combined intact
  results at 192 steps. Accuracies in the files are fractions.
- [Summary](summary.json) retains all decision flags, draw outcomes,
  causal loads, duplicate counts, numerical checks, state hashes and
  six reported file hashes with row counts or array shapes.

| Commitment | Revision or SHA-256 |
| --- | --- |
| Width revision | `229cfd0b9a0e5dd04f68a269fc238f8423035dca` |
| Width report | `fe6692f051b2fbc16b42d4d43a2d2f1d9c702c037090afdfe3f50d7e786d1021` |
| Decoder report | `f1c8f95a69ad9e391e2558bd77d8fa1ea4136d71b6df2bac9c310c30db4745df` |
| Read-path report | `2d5ca984a237296fdc4f2ba6b8b2d320216977272c89f75d5866fa97db361620` |
| V2 signal report | `2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051` |

Local checks verified the report digest, reconstructed the arm summaries
from the exports, matched prior head counts and reproduced the decision.
The three score arrays, three files of individual results and checkpoint
binaries remain on the execution host. They were not independently
rehashed here.
