# A-K read gain v1 · D0 replication · 18 December 2026

**D0 reproduced the gain at 16 writes.** With initialization 21 and data
22, the shared gain raised far A1 accuracy from 0.30% to 23.80%. The
paired difference was **+23.50 percentage points** with a 95% interval
of **[22.525, 24.4375]**. The controls passed and the lower endpoint
exceeded zero, satisfying the [rule fixed before the run](../../ak-read-gain-replication.md).

The benefit has a limit. D0 fell below 50% at eight writes and trailed
both matrix memories at 16. Even when only the target entered memory,
D0's first-query loss exceeded that of either matrix model.

## Primary comparison

Far A1 places all writes before the first query and uses lags of 128–255
positions. At N=16 both D0 arms answered eight queries in each of the
same 1,000 histories. Each arm trained from scratch. D0-unit used unit
gains throughout. The last column shows a separate replay of each trained
model with memory reads disabled from the start.

| D0 arm | Correct / 8,000 | Accuracy | Mean query NLL (nats) | Accuracy with reads off |
| --- | ---: | ---: | ---: | ---: |
| Shared gain | 1,904 | 23.80% | 3.4645 | 0.3000% |
| Unit gain | 24 | 0.30% | 5.6367 | 0.3125% |

D0 beat D0-unit on 880 histories, tied on 118 and lost on two. The
[first screen](../ak-read-gain-v1-2026-12-18/README.md) at initialization
11 and data 12 gave +24.925 pp [24.025, 25.850]. Each interval describes
variation across histories for its own pair of trained models. We keep
the pairs separate. Two pairs give little information about variation
across training seeds, and both initialization and data changed together.

### Reproduce the paired interval

Run this in the results directory with NumPy 2.5.5. The [counts](paired-d0.csv)
follow shared-gain history order after matching case IDs and ordered queries.
Each draw resamples whole histories, so the eight answers stay together.

```python
import csv
import numpy as np

with open("paired-d0.csv") as f:
    hits = np.array([int(r["d0_correct"]) - int(r["unit_correct"])
                     for r in csv.DictReader(f)])
assert hits.shape == (1000,)
rng = np.random.default_rng(11)
draws = [rng.choice(hits, size=len(hits), replace=True).mean() * 12.5
         for _ in range(10_000)]
print(hits.mean() * 12.5, np.percentile(draws, [2.5, 97.5]))
```

## Load and capacity

Far A1 accuracy in percent. K90 and K50 give the last tested load before
accuracy first falls below 90% and 50%, respectively. The [capacity
curves](capacity.csv) cover all five sweeps per arm.

| Arm | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | K90 | K50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 100 | 100 | 99.875 | 99.775 | 99.675 | 99.05 | 98.425 | 96.4875 | ≥128 | ≥128 |
| T1 | 0.2 | 0.65 | 0.25 | 0.4875 | 0.2875 | 0.475 | 0.525 | 0.4875 | &lt;1 | &lt;1 |
| A0 | 0.5 | 0.35 | 0.425 | 0.35 | 0.3375 | 0.375 | 0.475 | 0.4125 | &lt;1 | &lt;1 |
| D0 | 90.4 | 85.5 | 69.15 | 44.6375 | 23.8 | 11.2625 | 5.65 | 3.125 | 1 | 4 |
| D1 | 0.3 | 0.6 | 0.375 | 0.475 | 0.425 | 0.4 | 0.325 | 0.35 | &lt;1 | &lt;1 |
| M0 | 100 | 100 | 99.9 | 98.9875 | 93.15 | 67.6 | 35.7625 | 15.5 | 16 | 32 |
| M0-d | 99.9 | 99.7 | 97.875 | 87.45 | 65.0625 | 34.4 | 15.2375 | 7.225 | 4 | 16 |
| D0-unit | 0.4 | 0.8 | 0.325 | 0.5 | 0.3 | 0.425 | 0.4625 | 0.45 | &lt;1 | &lt;1 |

## What the other 15 writes cost

The [target-only replay](../../../eval/gain_diagnostics.py) keeps all local
inputs and allows only the first query's target write into both memory
blocks. It scores that query alone, before earlier reads can affect the
attention cache. The table uses 1,000 matched far A1 histories at N=16
per arm. A positive difference means that removing the other writes
reduced negative log likelihood (NLL). The last column counts histories
where it did so. Differences use the unrounded [first-query means](first-query.csv).

| Arm | Intact NLL | Target-only NLL | Intact minus target-only (nats) | Lower NLL with target only |
| --- | ---: | ---: | ---: | ---: |
| A0 | 5.78952 | 5.81604 | -0.02652 | 490 |
| D0 | 3.61440 | 1.32998 | 2.28442 | 968 |
| D1 | 5.78828 | 5.80686 | -0.01858 | 507 |
| M0 | 0.64653 | 0.04826 | 0.59827 | 999 |
| M0-d | 1.95512 | 0.28024 | 1.67488 | 998 |
| D0-unit | 5.67640 | 5.67631 | 0.00009 | 493 |

D0's mean penalty was **3.82 times M0's**. D0 improved on 968 histories
when the other writes were suppressed, yet its target-only NLL remained
1.3300 nats against 0.0483 for M0 and 0.2802 for M0-d. Of the 2.9679-nat
intact gap between D0 and M0, 1.2817 nats remained in the target-only
replay. The rest reflects their different responses to the other writes.
This comparison measures the whole memory path. It cannot isolate binding,
gating or the learned projections.

A0 and D1 had slightly higher mean NLL after removing the other writes.
Their far retrieval also failed at N=1, where there are no competing
writes. Both reached 100% on A-Near at N=1, but only 0.5% and 0.3% on
far A1. Their far NLLs of 5.6150 and 5.6099 exceeded the uniform
predictor's ln(256) ≈ 5.545. The [single-write probe](../ak-single-write-2026-12-18/README.md)
examined sign and rotation on the earlier 11/12 checkpoints only.

### Read magnitude

The ratios below pool squared coordinates over intact far A1 queries
before taking the square root. Each pair shows blocks 1 and 2.

| Arm | N=1 read/local RMS | N=16 read/local RMS |
| --- | ---: | ---: |
| A0 | 0.0527 / 0.0275 | 0.1970 / 0.1111 |
| D0 | 0.4472 / 0.4308 | 0.9120 / 0.6671 |
| D1 | 0.0440 / 0.0265 | 0.1526 / 0.0953 |
| M0 | 0.2909 / 0.4450 | 0.4121 / 0.5459 |
| M0-d | 0.2382 / 0.3541 | 0.3983 / 0.5010 |
| D0-unit | 0.0008 / 0.0005 | 0.0022 / 0.0015 |

D0's read was larger relative to its local residual than M0's in both
blocks at N=16, even as M0 reached 93.15% accuracy. Read amplitude alone
cannot tell how much of a read identifies the target.

## Chapter 6 controls and contrasts

**Both validation gates passed at 977 updates.** T0 far reached 99.6125%
and T1 near 99.8875% at N=16. Neither required the extension. A-Near
at N=16 gave 99.3625% for T0 and 98.9125% for T1. The largest of ten
T1 far upper bounds was 1.0000%, below the 1.390625% limit. Every
reported leakage check gave zero maximum absolute logit change.

| Descriptive contrast | Cell | Difference (pp) | Floor | Ceiling |
| --- | --- | ---: | --- | --- |
| H1, D1 minus T0 | A1, N=16 | −99.250 | No | No |
| H2-K, D1 minus D0 | A2-H2-K, N=4 | −68.475 | No | No |
| H2-K, D1 minus D0 | A2-H2-K, N=16 | −23.650 | No | No |

H2-K averaged **−46.0625 pp**. Neither comparison shows a D1 advantage.
The [paired floor rule](../../../eval/decision.py) requires both arms
at or below 10%. D1 alone being near chance leaves that flag clear.
The chapter 6 decision was `screen_pass`. This run addresses one D0
replication (`d0_replication: true`). The broader G2b comparison remains
open (`confirmatory: false`). A-T and the held-out offsets remain closed.

## Evidence and scope

The run used clean revision `94921e926c545d1f8488464e049ea87f10e5e1e0`,
FP32 on GB10, PyTorch 2.15.0+cu132, Python 3.12.3 and NumPy 2.5.5.
All eight arms trained on 4,001,792 positions and 45,923 queries.
The 7,816 training histories comprised 3,907 near and 3,909 far,
including 979 long-lag examples. The last batch consumed half of a
shuffled 16-history block.

- [Training counts](training.csv) give sequences and queries per bin,
  batches touching each bin and effective updates (sequences divided by eight).
  The [audit](gain-audit.json) covers the original seed-12 histories through
  2,442 updates and the new seed-22 streams. Only the 977-update prefix
  was trained in this run.
- [Run receipts](runs.csv) include resource counts, times in seconds and
  hashes. A0, D0 and D1 reused the [frozen calibration](../../../slrn/ak-read-gain-v1.json)
  from initialization 11 with FP32 bits `432a9a3e` and `431900b1`. Each
  spectral arm used eight static gain bytes. Each memory arm used 1,024
  recurrent bytes per block per sequence.
- [All 368 cells](cells.csv) include accuracy as a fraction and NLL in
  nats. Blank entries mark inapplicable or unscheduled diagnostics.
  The [summary](gain-summary.json) omits the two report location maps.
  It records unit parity, zero off-query reads, exact restart and state size.
- All eight reports matched the audited manifests, training prefix and
  calibration digest. Both validation reports matched their final checkpoint
  hashes and cells. The [T1 histograms](t1-hist.json) reproduced all ten
  upper bounds. The two D0 extracts matched on 1,000 IDs and 8,000 ordered
  queries. We recomputed the counts, memory-off results, NLLs and interval
  from those extracts and checked all 6,000 first-query differences against
  the six intervention summaries.

This review used saved outputs. The overlap and device checks rely on the
runner's records. Checkpoints, individual predictions and raw histories
remain outside this package. No training or evaluation was repeated.
