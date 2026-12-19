# H2-T · crossed lag and value order · 19 December 2026

**Stop at the frozen diagnostic.** Amplifying the read by 256 gave
both D1-L permutations a consistent preference for the requested byte
when the scorer supplied the two alternatives. Every memory arm scored
zero complete histories against all 256 labels at both gains. Both
permutations lost near hits. The [matrix](../at-h2t-2026-12-19/README.md)
remains inconclusive. Keep training, holdout and spacing closed.

## Four answers per history

The [protocol](../../at-h2t-crossed.md) crosses both public requests
with both orders of the two written bytes. A quartet win requires
all four answers. A reversal prefers the competing byte all four times.
Robust scoring requires a positive margin after subtracting both logit
allowances. The pairwise score compares only the two written bytes.
The full score compares the answer with every other class.

All cases came from the earlier seen sweep. Of 1,000 two-write
histories, 128 belonged to the exploratory replay. Two primary and
one replay history had equal bytes and served only as integrity checks.
Native T0 won all 870 primary and 127 replay quartets on both scores.

### Robust primary pairwise results at 256×

Each entry gives correct / reversed quartet counts. D0-L and M0
each returned 0 / 0 for every pair. At unity all four memory arms did
so as well. The last row averages the six rates equally.

| Lags | Histories | D1-L P1 | D1-L P2 |
| --- | ---: | ---: | ---: |
| 128, 160 | 173 | 29 / 1 | 1 / 0 |
| 128, 192 | 137 | 18 / 1 | 8 / 1 |
| 128, 224 | 133 | 53 / 2 | 24 / 0 |
| 160, 192 | 147 | 34 / 1 | 8 / 0 |
| 160, 224 | 133 | 27 / 0 | 13 / 0 |
| 192, 224 | 147 | 22 / 0 | 5 / 0 |
| Total | 870 | 183 / 5 | 59 / 1 |
| Equal weight | | 21.36% / 0.58% | 7.18% / 0.12% |

P1 preferred the same byte throughout 523 quartets and the same lag
throughout three. P2 did so in 688 and nine. P2's first pair cleared
the rule by just one history. On the separate replay at 256×, P1
scored 25 / 1 and P2 scored 5 / 0. Both controls scored 0 / 0.
No memory arm gained or lost a full quartet in any pair.

### Competition from the remaining 254 labels

This additional calculation uses only saved margins and leaves the
decision unchanged. Let p be target minus paired competitor and m
target minus strongest alternative. An outside label strictly beats
both written bytes exactly when `m < min(0, p)`. This uses raw scores
and leaves ties unresolved.

Among the 183 robust P1 pairwise wins, an outside label beat both
bytes on **729 of 732 rows**. For P2 it did so on **235 of 236**.
Across all 870 histories, only two for P1 and three for P2 escaped
that failure on all four rows at 256×. Even perfect reordering of the
two candidate scores with the larger score fixed could recover at most
those counts. The margins cannot identify the winning outside label
or the exact target rank.

## Near costs

Each cell gives unity → amplified hits per 1,000. Of 32 comparisons,
27 lost hits on balance and five tied. T0 scored 1,000 at every load
at native scale. The two T0 near fields in the data repeat that one
measurement for compatibility.

| Writes | D0-L | D1-L P1 | D1-L P2 | M0 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1000 → 1000 | 1000 → 1000 | 1000 → 1000 | 1000 → 554 |
| 2 | 1000 → 1000 | 1000 → 1000 | 1000 → 996 | 1000 → 209 |
| 4 | 1000 → 988 | 1000 → 998 | 1000 → 962 | 1000 → 83 |
| 8 | 1000 → 946 | 1000 → 991 | 1000 → 919 | 999 → 41 |
| 16 | 1000 → 830 | 1000 → 951 | 1000 → 819 | 997 → 22 |
| 32 | 1000 → 643 | 1000 → 836 | 1000 → 614 | 991 → 16 |
| 64 | 1000 → 431 | 1000 → 697 | 1000 → 363 | 970 → 7 |
| 128 | 999 → 160 | 999 → 497 | 999 → 181 | 876 → 13 |

## Evidence and limits

The [runner](../../at-h2t-crossed-run.md) passed its integrity checks.
The operator reported one clean exit in 557.17 s of 1,320 including
cleanup. The [summary](summary.json) records 124,128 sequence forwards,
63,553,536 positions and zero training. The audit regenerated both
streams, matched the checkpoint receipts, recomputed counts from
private margins and reproduced all four [prior near files](../at-h2t-gain-2026-12-19/README.md)
byte for byte. It did not rerun checkpoints or independently reconstruct
logits and their error bands.

[T0](T0.json), [D0-L](D0-L.json), [P1](D1-L-P1.json),
[P2](D1-L-P2.json) and [M0](M0.json) give raw and robust counts,
paired full gains and losses, replay, and near changes in hits,
percentage points, mean NLL and mean margin. Histograms run from
zero through four rows per history. The exploratory histograms count
outside wins on all primary histories and full hits within robust
pairwise winners, respectively. No result selects a gain or permutation.
