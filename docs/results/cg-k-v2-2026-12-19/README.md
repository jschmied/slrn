# CG-K v2 · 19 December 2026

**Both attention controls passed. Both primary memory arms met the stop
rule at update 245.** On isolated distant writes, the median projected
read relative to the local residual was below 1% of M0 in both blocks
for C2-0 and Q4-0. All four memory fits ended there. The
[protocol](../../cg-k-v2.md) question about quaternion versus complex
binding under competition remains unanswered.

## Memory signal at 245

Each arm saw the same first 128 validation histories per distance and
load (N=1, 4, 16). Only the first query counted. The table shows far
N=1. Each block entry is the median of per-history projected read RMS
divided by pre-addition residual RMS at unity. Percentages compare
those medians with the corresponding positive M0 medians.

| Arm | Block 0 | Block 1 | % of M0, block 0 | % of M0, block 1 | Correct 1× → 256× | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-0 | 0.001489 | 0.001278 | 0.748 | 0.516 | 1 → 1 | 1 | 1 |
| Q4-0 | 0.001494 | 0.001285 | 0.751 | 0.519 | 1 → 2 | 2 | 1 |
| D0 | 0.000733 | 0.000604 | 0.368 | 0.244 | 1 → 1 | 0 | 0 |
| M0 | 0.199070 | 0.247704 | 100 | 100 | 76 → 67 | 22 | 31 |

D0 also fell below both thresholds. Only C2-0 and Q4-0 determined the
decision. The fixed 256× replay multiplied both reads at frozen weights.
A rescue means **any** previously missed isolated answer became correct.
The net changes were 0, +1, 0 and −9 hits respectively. Both primary
arms lost near accuracy at every tested load. Replay could not change
the gate. Native and unity logits matched and no denominator used the
1e−12 floor.

[First-query scores](signal.csv) cover all 24 cells. Changes are 256×
minus unity, with net accuracy in percentage points, mean NLL in nats
and mean target logit margin over the best other byte.
[Block measurements](blocks.csv) give separate read and residual RMS
medians, ratio percentiles (10, 50, 90), floor counts at both gains and
unity medians relative to M0 as fractions.

## Attention controls at 1,220

Both validation results were locked before screening. Each required
N=16 cell cleared 90% over 8,000 queries from 1,000 histories.

| Arm | Validation | A-Near | A1 far |
| --- | ---: | ---: | ---: |
| T0 | 7,988 far | 7,994 | 7,992 |
| T1 | 7,999 near | 7,985 | 29 |

The largest T1 far upper 95% bound across eight A1 and two A2-H2-K
cells was 0.010 at A1 N=1, below the 1/256 + 0.01 ceiling of 0.01390625.
All 3,000 paired T1 leakage checks had zero maximum absolute change
(tolerance 1e−5). The control report recorded no integrity issues.
[All 92 control cells](controls.csv) include counts and mean query NLL.
Blank bounds and leakage fields indicate inapplicable checks.

### T0 on the fixed far N=16 validation prefix

All eight queries on each of the first 128 histories counted. Unique
means the target byte occurred once among preceding writes. Any write
includes correct predictions. Head columns count rank-one target writes
in the second block, with ties assigned the worst rank.

| Update | Subset | Queries | Correct | Any write | H0 | H1 | H2 | H3 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 245 | All | 1,024 | 50 | 420 | 113 | 116 | 114 | 101 |
| 245 | Unique | 974 | 46 | 398 | 110 | 111 | 110 | 97 |
| 971 | All | 1,024 | 1,022 | 1,024 | 1,003 | 1,010 | 1,011 | 1,011 |
| 971 | Unique | 974 | 972 | 974 | 953 | 960 | 962 | 963 |
| 1,220 | All | 1,024 | 1,022 | 1,024 | 1,021 | 1,017 | 1,020 | 1,014 |
| 1,220 | Unique | 974 | 972 | 974 | 971 | 967 | 970 | 964 |

[All four heads](attention.csv) include complete rank histograms,
rank-one counts with correct answers and mean causal softmax mass on
the target write, other writes and remaining positions including self.
The partitions summed to one within 2e−6 per head and query. The 971
snapshot was descriptive. These observations cannot establish which
heads caused correct predictions or isolate training length from the
seed changes since [v1](../cg-t0-cross-2026-12-19/README.md).

## Fits and accounting

One FP32 fit per arm used initialization 61 and data 62 on NVIDIA GB10.
T0 and T1 each completed 1,220 updates. Each memory arm completed 245.
Across fits this totals 3,420 updates, 27,360 sequences, 160,740 training
queries and 14,008,320 positions, counting shared histories per arm.
[Resources and gradients](resources.json) separate disposable preflight
measurements from fits. They include parameters, buffers, per-block
cache and state bytes, [logical fixture FLOPs](../../cg-k-run.md),
throughput, memory peaks, maximum gradient norms before clipping,
key fallbacks and last-update loss. All six exact-resume checks passed.
No fit recorded a key fallback.

| Stage | Cap (s) | Client elapsed (s) | Client rc | Positions charged | Report |
| --- | ---: | ---: | ---: | ---: | --- |
| Preflight | 1,200 | 78.38 | 0 | 122,880 | Pass |
| Controls | 1,500 | 122.80 | 0 | 9,994,240 | Pass |
| Signal | 1,500 | 45.00 | 1 | 4,014,080 | Stop |

Preflight used 105,026 fixture positions and charged the full five
update equivalents per arm. The [runner](../../cg-k-v2-run.md) returned
1 for the recorded signal stop. V2 charged 14,131,200 positions. With
8,159,232 previously charged, 22,290,432 of 40,000,000 were spent and
**17,709,568 remain**. No final stage ran. There is no memory screen,
exchange endpoint, primary contrast or bootstrap interval. Early read
size cannot establish eventual solvability or superiority across fits.

## Evidence and limits

| Commitment | Revision or SHA-256 |
| --- | --- |
| Executed revision | `2151c41cdb1268b43d870d0a9031a2b2fc23dcfa` |
| Pinned audit, canonical digest | `b233ff8e2a6a742cc3ed259e84e73a8aa53d77962e2cf8c9fa7804c83f85f868` |
| Preflight report.json | `55dbe1c9b9220d7a6b7b4ced138f3b6b35cb62e49c3e340617aa802be9c8d27b` |
| Controls report.json | `12607b3974ca1cb89d0c124db4d854951c068a6753b33025e2214c7d49b02d7f` |
| Signal report.json | `2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051` |

The execution host reported independent inventory rehashes of 2/2,
37/37 and 22/22 files in stage order. Local review checked the report
chain, audit, checkpoint metadata and available inventory files
(2/2, 27/37 and 14/22). Only the T0 attention rows and compact signal
rows were independently re-tabulated against regenerated inputs.
Checkpoint binaries, full control prediction files and full signal
files including reconstructions were rehashed on the execution host
only. Local review did not reproduce model outputs or reconstructions.
