# A-K read gain v1 · 18 December 2026

**D0 improved by 24.925 percentage points at 16 writes** on the
[predefined comparison](../../ak-read-gain-proposal.md). Its accuracy still
fell below 50% at eight writes. A0 and D1 stayed close to chance even at
one write. This is a one-seed exploratory result requiring independent
confirmation.

## Primary comparison

Far A1 uses lags 128–255 and all N writes precede the first query. At N=16
the two D0 arms answered the same eight queries in each of 1,000 histories.
Both trained from scratch. D0-unit kept unit gains throughout training and
evaluation. Switching off a trained model's reads is a separate intervention.

| D0 arm | Correct / 8,000 | Accuracy | Mean query NLL (nats) | Accuracy with reads off |
| --- | ---: | ---: | ---: | ---: |
| Shared gain | 2,036 | 25.450% | 3.3963 | 0.325% |
| Unit gain | 42 | 0.525% | 5.6458 | 0.525% |

D0 had more correct answers in 911 histories, tied in 87 and had fewer in
two. The paired 95% interval was **[24.025, 25.850] percentage points**.
Both the estimate and lower endpoint exceed zero. The interval quantifies
variation across histories conditional on this pair of trained models.
It does not cover variation across training seeds.

### Reproduce the primary interval

[Paired counts](paired-d0.csv) preserve the calibrated arm's order. Each row
holds the two correct counts out of eight after matching case ID and ordered
query metadata. This calculation uses the saved counts only.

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

Far A1 accuracy in percent, rounded for display. K90 and K50 give the last
tested load before the first miss at each threshold. The [curves](capacity.csv)
include unrounded fractions for every sweep.

| Arm | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | K90 | K50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 100.00 | 99.35 | 97.88 | 95.69 | 92.96 | 87.94 | 81.63 | 71.69 | 16 | ≥128 |
| T1 | 0.40 | 0.40 | 0.48 | 0.40 | 0.54 | 0.45 | 0.43 | 0.41 | &lt;1 | &lt;1 |
| A0 | 0.20 | 0.45 | 0.40 | 0.39 | 0.51 | 0.38 | 0.38 | 0.36 | &lt;1 | &lt;1 |
| D0 | 94.90 | 87.80 | 73.53 | 48.06 | 25.45 | 11.83 | 5.51 | 2.83 | 1 | 4 |
| D1 | 0.30 | 0.45 | 0.40 | 0.39 | 0.54 | 0.39 | 0.34 | 0.43 | &lt;1 | &lt;1 |
| M0 | 100.00 | 100.00 | 99.95 | 99.19 | 92.71 | 67.99 | 36.56 | 15.80 | 16 | 32 |
| M0-d | 99.80 | 99.55 | 97.30 | 88.85 | 65.31 | 36.33 | 15.39 | 7.59 | 4 | 16 |
| D0-unit | 0.40 | 0.40 | 0.48 | 0.41 | 0.53 | 0.45 | 0.44 | 0.41 | &lt;1 | &lt;1 |

## What the interventions show

At N=16 the target-only replay keeps every local input and allows only the
first query's target write into both memories. It scores just that query,
before any earlier read can enter the attention cache. The difference
measures how the other 15 writes affect the entire memory path. It cannot
separate changes to binding, gating and readout.

| Arm | Intact NLL | Target-only NLL | Intact minus target-only (nats) |
| --- | ---: | ---: | ---: |
| A0 | 6.0030 | 6.1345 | -0.1314 |
| D0 | 3.6658 | 1.2012 | 2.4646 |
| D1 | 5.9408 | 6.0415 | -0.1006 |
| M0 | 0.5822 | 0.0337 | 0.5485 |
| M0-d | 1.9017 | 0.2441 | 1.6576 |
| D0-unit | 5.7065 | 5.7065 | -0.0001 |

The D0 penalty was 4.49 times M0's. Even with the other writes suppressed,
D0 had higher NLL than M0 (1.201 vs 0.034). Both interference and the
quality of the isolated target read matter. At the same dynamic state size
and with matched decay, M0-d reached 65.3125% at N=16. Its write and
readout also differ from D0's.

### Why the shared gain did not rescue A0 or D1

At N=1 there is no competing write. A0 and D1 each reached 100% on A-Near
but only 0.2% and 0.3% on far A1. Their far NLLs (5.643 and 5.615 nats)
exceeded the uniform predictor's ln(256) ≈ 5.545. Their negative first-query
differences at N=16 also give no evidence of rescue by removing distractors.

| Far A1 | N=1 read/local RMS, blocks 1 / 2 | N=16 read/local RMS, blocks 1 / 2 |
| --- | ---: | ---: |
| A0 | 0.0493 / 0.0346 | 0.1847 / 0.1224 |
| D0 | 0.4164 / 0.4578 | 0.8880 / 0.6790 |
| D1 | 0.0489 / 0.0318 | 0.1744 / 0.1147 |
| M0 | 0.2997 / 0.4608 | 0.4212 / 0.5502 |
| M0-d | 0.2307 / 0.3510 | 0.3920 / 0.4891 |
| D0-unit | 0.0010 / 0.0007 | 0.0029 / 0.0018 |

The [calibration](../../../slrn/ak-read-gain-v1.json) matched D0 to M0 at
initialization. Sharing its two constants left very different ratios after
training. At N=16 D0 had larger ratios than M0 in both blocks and much
lower accuracy. Read magnitude alone cannot identify useful target signal.

The [write and read equations](../../../slrn/spectral_state.py) suggest
two different risks. Let `a` and `b` denote one key and value coordinate
after projection. Omit common normalization, decay and gating.

- **A0** adds the key and value. Reading the target with the same key gives
  `(a² + a·b)/2`. The value term retains a key-dependent sign and the
  `a²` term carries no value. D0 writes a product, giving `a²·b` on a
  matched read. This gives D0 a structural advantage for learning a common
  value decoder. A0's failure with a single write goes beyond confusion
  between multiple keys.
- **D1** rotates pairs of bound coordinates before the tied key read.
  The rotation itself preserves length. Its angle depends on age, which
  A-K never supplies to the readout. A fixed scalar cannot undo that
  mixing. Under [P1](../../../slrn/filters.py) the longest-lived mode
  has period about 101.6 steps, so the far lag range spans 1.25 turns
  in that mode. Other modes rotate much less across the same range.

These mechanisms are hypotheses about the learned solutions. The screen
shows that the shared recipe failed for far retrieval in A0 and D1. It
cannot determine whether another optimization regime would recover the
signal. A useful distinction for future work is where value information
first becomes inaccessible, in the stored state, in the matched read or
after projection. Neither a rotation implementation defect nor a need for
separate fitted gains follows from these results.

## Chapter 6 controls and contrasts

**The controls passed at 977 updates.** Validation T0 far reached 92.8375%
and T1 near reached 99.7375% at N=16. Both cleared 90% on the first budget.
A-Near at N=16 gave 94.1125% for T0 and 97.1000% for T1. The largest of
the ten T1 far upper bounds was 0.8000%, below the 1.390625% limit.
Every reported leakage check gave a maximum absolute logit change of zero.

| Descriptive contrast | Cell | Difference (pp) | Floor | Ceiling |
| --- | --- | ---: | --- | --- |
| H1, D1 minus T0 | A1, N=16 | −92.425 | No | No |
| H2-K, D1 minus D0 | A2-H2-K, N=4 | −73.050 | No | No |
| H2-K, D1 minus D0 | A2-H2-K, N=16 | −24.800 | No | No |

H2-K averages **−48.925 pp** across its two separate A2 cells. The
[paired floor flag](../../../eval/decision.py) requires both arms to be
at or below 10%. D1 alone being near chance does not trigger it.
The chapter 6 `screen_pass` concerns the controls. Neither H1 nor H2-K
shows a D1 advantage here. A-T and its held-out offsets remain closed.

## Evidence and scope

The GB10 run used clean revision `2a05f6605c1541a3147613f5c2cb78dc5b8944d5`,
FP32, PyTorch 2.15.0+cu132, Python 3.12.3 and NumPy 2.5.5. All eight arms
used initialization seed 11, data seed 12, 4,001,792 positions and 45,916
training queries. The 7,816 training histories split into 3,908 near and
3,908 far, including 977 long-lag examples in the far half.

- [Training counts](training.csv) give the shared counts per bin. Updates
  count batches touching a bin. Effective updates equal sequences divided by eight.
- [Run receipts](runs.csv) include resource counts, times in seconds and
  hashes. A0, D0 and D1 used FP32 bits `432a9a3e` and `431900b1`. Each
  spectral arm used eight static gain bytes. All memory arms retained
  1,024 bytes of recurrent state per block per sequence.
- [Cell results](cells.csv) contain all 368 cells. Accuracy is a fraction,
  NLL is in nats, and the two read/local ratios pool squared query
  coordinates by block. Blank fields mean the diagnostic did not apply
  or was outside the prescribed replay cells. Memory-off replays start
  from position zero. [First-query results](first-query.csv) use 1,000
  histories for each memory arm.
- The [runner summary](gain-summary.json) includes the device fixture checks
  for unit parity, zero off-query reads, exact restart and state size.
  Its paths are relative to the original run directory. The [audit](gain-audit.json)
  records the generator hashes, prior streams, calibration digest and both
  training prefixes. Only the first prefix was trained.
- Both validation reports matched the corresponding final checkpoint hashes
  and validation cells. The [T1 histograms](t1-hist.json) reproduced all ten
  upper bounds using the chapter 6 sequence bootstrap. All eight reports
  matched the audited manifests, training prefix and calibration digest.
  The D0 extracts matched on all 1,000 IDs and 8,000 ordered queries.
  The reported hit counts, NLLs, replays and primary interval were
  recomputed from those extracts.

This review used existing outputs only. The disjointness and device checks
rely on the runner's receipts. Checkpoints, full prediction logs and raw
histories are outside this results package. No training or evaluation was
repeated.
