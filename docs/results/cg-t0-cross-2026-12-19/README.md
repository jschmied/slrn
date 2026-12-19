# A-K · frozen T0 validation cross · 19 December 2026

**The failure follows the fitted model across both validation streams.**
Pilot T0 passed the 90% far threshold on CG-K data at 16 writes.
CG-K T0 failed on pilot data. Under the [prespecified decision table](../../cg-t0-cross.md)
this calls for reviewing optimization and training exposure together.
CG-K v1 stays closed before any memory fit. This comparison says
nothing about the relative merits of complex and quaternion binding.

## What the models predicted

Each row covers 8,000 far queries from 1,000 histories with 16 writes.
The pilot used initialization and training data seed 11 for 977 updates.
CG-K used initialization 51 and training data 52 for 971 updates.
Only the validation stream changes within a fit.

| Fit | Validation seed | Correct | Accuracy | Any written byte | Wrong written byte | Outside writes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 11 | 7894 | 98.675% | 7997 | 103 | 3 |
| CG-K | 11 | 826 | 10.325% | 6692 | 5866 | 1308 |
| Pilot | 52 | 7882 | 98.525% | 7997 | 115 | 3 |
| CG-K | 52 | 838 | 10.475% | 6655 | 5817 | 1345 |

On seed 11, only the pilot answered correctly on 7,076 queries and
only CG-K on eight. On seed 52 those counts were 7,055 and 11. The
pilot led by 88.35 and 88.05 percentage points respectively. Switching
from validation seed 11 to 52 changed the pilot by −0.15 points and
CG-K by +0.15 points. Queries in a history share its writes.

Both fits answered all 1,000 single-write far queries on each stream.
At two writes the pilot scored 1,996 and 1,998 out of 2,000, versus
1,312 and 1,300 for CG-K, in validation seed order 11 then 52.
At 16 near writes the pilot scored 7,969 on each stream, versus
5,081 and 5,078 for CG-K. Competition exposes a deficit even at
short distances. Most far errors at 16 writes select a different
written byte.

## Where the correct write ranks

Restrict this table to queries whose target byte occurs once among
preceding writes. The denominator is the number of such queries.
Each head column counts how often the correct write ranked strictly
first among visible writes. Block and head indices start at zero.

| Fit | Seed | Denominator | B0 H0 | B0 H1 | B0 H2 | B0 H3 | B1 H0 | B1 H1 | B1 H2 | B1 H3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 11 | 7546 | 605 | 764 | 900 | 957 | 6967 | 6987 | 7361 | 7378 |
| CG-K | 11 | 7546 | 759 | 973 | 781 | 888 | 329 | 265 | 651 | 328 |
| Pilot | 52 | 7544 | 610 | 729 | 870 | 1004 | 6985 | 6987 | 7355 | 7368 |
| CG-K | 52 | 7544 | 802 | 933 | 838 | 886 | 277 | 246 | 608 | 360 |

First-block rates overlap. In the second block the pilot heads rank
the correct write first on 92.33–97.77% of these queries, versus
3.26–8.63% for CG-K. This supports investigating how queries select
a write under competition. The ranks omit attention to other positions,
weight magnitudes and downstream use. They cannot establish a causal
role for a particular head or block. Initialization, training stream
and training length changed together. The cross cannot isolate any
one of them or predict whether a longer fit will succeed.

## Receipts and limits

Both original diagonals reproduced all 16 cell counts and mean query
NLLs within the fixed tolerance before the six cells on each opposite
stream were scored. The [summary](summary.json) records the digests,
paired far counts, environment and run status. Checkpoint keys use
the original training data seed. The guarded GB10 job exited zero
in 39.96 seconds of 1,200. The operator confirmed cleanup. It used
44,000 sequence forwards, 22,528,000 positions and zero training
updates. No interruption was reported.

The independent audit regenerated both streams and checked every
query against its history, all four private file hashes, 232,000
query records and 192 head histograms. It matched checkpoint digests
to the original receipts and recomputed counts from the saved
predictions and ranks. Checkpoint bytes and raw query-key scores
were unavailable for independent recomputation.

| Fit | Validation 11 | Validation 52 |
| --- | --- | --- |
| Pilot | [Original](pilot-s11-data11.json) | [Cross](pilot-s11-data52.json) |
| CG-K | [Cross](cg-s51-data11.json) | [Original](cg-s51-data52.json) |

The tables cover near and far loads 1, 2 and 16 for all four pairs,
plus the remaining accuracy and NLL cells on the original diagonals.
Any-write counts include correct answers. Rank histograms start at
one and use the unique-target subset. Ties take the worst tied rank.
Each head's top1_correct counts queries where both the rank was one
and the answer was correct. With one visible write rank one is automatic.
