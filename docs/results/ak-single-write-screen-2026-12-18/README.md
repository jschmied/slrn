# A-K single-write screen · 18 December 2026

**Neither candidate qualified for the 41/42 repeat.** The controls passed
at 977 updates. With one distant write, A0-abs answered 25 of 1,000
queries correctly, up from four for A0. D1-relative and D1 each answered
six. The [frozen rule](../../ak-single-write-proposal.md) ends this
screen here. Keep the native arms for the registered comparisons.

## What decided the screen

All ten arms trained from scratch with initialization seed 31 and data
seed 32. Each candidate shared its parent's initialization and training
order. Far A1 places all writes before the queries at lags of 128–255
positions. The primary endpoint was accuracy with **one write**. A pass
required valid controls, accuracy above 10%, a gain of at least three
percentage points (pp) and a positive lower interval endpoint.

| Candidate vs parent | Writes | Candidate | Parent | Difference (pp) | Paired 97.5% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0-abs vs A0 | 1 | 2.5% | 0.4% | +2.10 | [1.10, 3.10] |
| D1-relative vs D1 | 1 | 0.6% | 0.6% | 0.00 | [−0.30, 0.30] |
| A0-abs vs A0 | 16 | 1.525% | 0.525% | +1.00 | [0.6875, 1.3375] |
| D1-relative vs D1 | 16 | 0.525% | 0.575% | −0.05 | [−0.225, 0.125] |

At N=1, A0-abs gained 21 correct answers and lost none. Its lower
endpoint cleared zero, but both its accuracy and its point gain missed
their thresholds. D1-relative gained one answer and lost one. At N=16
the eight queries per history gave 122 vs 42 hits for A0-abs and 42 vs
46 for D1-relative. These secondary results cannot trigger a repeat.
The [summary](single-write-summary.json) records `chapter6.decision`
as `screen_pass` for the controls and `comparison.passed` as `[]` for
the candidates. The runner produced no pass record.

### Reproduce the paired intervals

The [N=1](paired-n1.csv) and [N=16](paired-n16.csv) tables give correct
counts per arm in zero-based A1 manifest order. Each file has 1,000
histories. Run this in the results directory with NumPy 2.5.5.
Each draw keeps a history's answers together. Both candidate comparisons
use the same draws and Bonferroni-adjusted linear percentiles. The
intervals describe history variation for these trained models. They do
not estimate variation across training seeds.

```python
import csv
import numpy as np

rng = np.random.Generator(np.random.PCG64(11))
indices = rng.integers(1000, size=(10_000, 1000))
for n in (1, 16):
    with open(f"paired-n{n}.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["history"]) for r in rows] == list(range(1000))
    pairs = [("A0-abs", "A0"), ("D1-relative", "D1")]
    if n == 16:
        pairs += [("D0", "D0-unit"), ("D1", "T0"), ("D1-relative", "T0")]
    for left, right in pairs:
        delta = np.array([int(r[left]) - int(r[right]) for r in rows])
        total = len(rows) * min(n, 8)
        draws = 100 * delta[indices].sum(axis=1) / total
        tail = 1.25 if right in ("A0", "D1") else 2.5
        ci = np.percentile(draws, [tail, 100 - tail], method="linear")
        print(n, left, right, 100 * delta.sum() / total, ci)
```

## Load and retrieval

Far A1 accuracy in percent. K90 and K50 give the last tested load
before accuracy first falls below 90% and 50%, respectively. The [capacity table](capacity.csv) includes all five sweeps
per arm. The [460 cells](cells.csv) give accuracy as a fraction, query
negative log likelihood (NLL) in nats, read/local RMS by block, reads-off
results and leakage checks. Blank fields mark unscheduled measurements.

| Arm | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | K90 | K50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 100 | 100 | 99.975 | 99.8125 | 99.55 | 98.7125 | 97.75 | 95.875 | ≥128 | ≥128 |
| T1 | 0.4 | 0.55 | 0.45 | 0.3375 | 0.525 | 0.3375 | 0.375 | 0.5 | &lt;1 | &lt;1 |
| A0 | 0.4 | 0.25 | 0.4 | 0.4375 | 0.525 | 0.45 | 0.3125 | 0.4125 | &lt;1 | &lt;1 |
| A0-abs | 2.5 | 1.75 | 1.8 | 1.6 | 1.525 | 0.975 | 0.9 | 0.8625 | &lt;1 | &lt;1 |
| D1 | 0.6 | 0.5 | 0.475 | 0.4625 | 0.575 | 0.5 | 0.35 | 0.5875 | &lt;1 | &lt;1 |
| D1-relative | 0.6 | 0.45 | 0.375 | 0.3125 | 0.525 | 0.3875 | 0.325 | 0.425 | &lt;1 | &lt;1 |
| D0 | 87.8 | 82.7 | 68.225 | 42.675 | 23.8625 | 10.925 | 5.275 | 2.6375 | &lt;1 | 4 |
| D0-unit | 0.6 | 0.5 | 0.375 | 0.3 | 0.5125 | 0.3625 | 0.3125 | 0.5 | &lt;1 | &lt;1 |
| M0 | 100 | 100 | 100 | 99.0125 | 92.475 | 67.6875 | 35.825 | 15.2125 | 16 | 32 |
| M0-d | 100 | 99.6 | 97.55 | 87.7625 | 64.2625 | 34.9375 | 16.2875 | 7.25 | 4 | 16 |

The near results show a trade-off. At N=16 on A-Near (lags 1–31),
A0-abs scored **33.2875%** against **72.9875%** for A0, a 39.70 pp
drop alongside the 1.00 pp far gain. D1-relative scored 89.525%
against 84.3375% for D1, a 5.1875 pp near gain. These are descriptive
comparisons. Near queries can use the local attention window.

### What changed in the read

The RMS ratios pool squared coordinates over intact far A1 queries.
For N=16 the [first-query replay](first-query.csv) keeps local inputs
fixed while allowing only the first target write into both memory blocks.
Positive differences mean that removing other writes reduced NLL.
The replay and the one-write task have different inputs.

| Arm | N=1 NLL | N=1 RMS, blocks 1 / 2 | N=16 first NLL | Target only | Intact − target only |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 5.65726 | 0.0561 / 0.0314 | 5.81336 | 5.86345 | -0.05010 |
| A0-abs | 5.27032 | 0.1467 / 0.1351 | 5.67574 | 5.56414 | 0.11160 |
| D1 | 5.65340 | 0.0545 / 0.0313 | 5.73525 | 5.75049 | -0.01524 |
| D1-relative | 5.65610 | 0.0442 / 0.0246 | 5.75990 | 5.77359 | -0.01369 |
| D0 | 1.09657 | 0.4506 / 0.4386 | 3.62106 | 1.20410 | 2.41696 |
| D0-unit | 5.63351 | 0.0011 / 0.0006 | 5.67887 | 5.67873 | 0.00014 |
| M0 | 0.03032 | 0.3387 / 0.4649 | 0.66129 | 0.03349 | 0.62780 |
| M0-d | 0.26287 | 0.2130 / 0.3404 | 2.07156 | 0.27440 | 1.79716 |

A0-abs increased read magnitude in both blocks and reduced N=1 NLL
below the uniform predictor's ln(256) ≈ 5.545. Even with competing
writes removed at N=16, its first-query NLL remained 5.564. D1-relative
also remained above the uniform reference in that replay. By contrast,
D0 improved by 2.417 nats when other writes were removed and still
trailed M0 by 1.171 nats with only the target present.

## Controls and registered comparisons

At N=16, validation gave 99.45% for T0 far and 99.8625% for T1 near.
On the frozen tests T0 scored 99.3375% near and 99.55% far. T1 scored
98.375% near. The largest of ten T1 far upper bounds was 0.9%, below
the 1.390625% limit. All 27 reported leakage checks gave zero maximum
absolute logit change.

| Contrast | Test | Native difference (pp) | With changed reader (pp) |
| --- | --- | ---: | ---: |
| H1, D1 − T0 | A1, N=16 | −98.975 | −99.025 |
| H2-K, D1 − D0 | A2-H2-K, N=4 | −66.225 | −66.225 |
| H2-K, D1 − D0 | A2-H2-K, N=16 | −22.825 | −22.8625 |
| H2-K, equal mean | A2-H2-K | −44.525 | −44.54375 |
| H-Bind, D0 − A0 | A1, N=4 | +67.825 | +66.425 |
| H-Bind, D0 − A0 | A1, N=16 | +23.3375 | +22.3375 |

The last column substitutes D1-relative or A0-abs and is descriptive
only. All paired floor and ceiling flags in these comparisons were
clear. H1's paired 95% interval was [−99.20, −98.7375] pp and the
D1-relative comparison gave [−99.2375, −98.8125] pp. Both miss the
−2 pp lower-bound requirement despite using 68,096 cache bytes per
sequence against 1,056,768 for T0 at length 512.

D0 with the shared gains reached 1,909/8,000 far A1 hits at N=16.
D0-unit reached 41/8,000. The paired difference of **+23.35 pp** with
a 95% interval of **[22.45, 24.2625]** agrees with the separate
[21/22 result](../ak-read-gain-replication-2026-12-18/README.md)
of +23.50 pp. The 31/32 screen remains exploratory for G2b.

## Implications

Stop these two read changes under the current budget. The
[earlier probe](../ak-single-write-2026-12-18/README.md) measured
alignment with a value factor. The trained screen measures recovery
of the correct value token. Better alignment alone was insufficient
grounds to predict useful retrieval.

- A0-abs keeps a sum of separately transformed keys and values. With
  write positions fixed, swapping two values changes the memory state
  by an amount independent of their keys in exact arithmetic. The
  absolute query factor cannot add a key–value product at write time.
  Distinct decays can still encode position. Other additive models
  remain an open question.
- D1-relative removes a common phase per mode. It also erases any
  common sign, and a zero channel mean maps the entire mode to zero.
  The result gives no evidence that this reference recovers useful
  distant information. It leaves other encodings open.

A new proposal would need evidence that a different mechanism preserves
the target across keys and unknown lags. A more informative next step, subject
to a separate decision, would be to trace where D0 loses target information
relative to M0 with just the target write active. The A-T stop and G2b
rules remain in force.

## Evidence and limits

All ten final reports identify clean revision
`f5f647aecabdd6312608d2ea71fc4b0adcfdabf8`, FP32, P1, CUDA 13.2,
PyTorch 2.15.0+cu132, Python 3.12.3 and NumPy 2.5.5. Each arm saw
7,816 training histories, 4,001,792 positions and 45,913 queries.
The [training counts](training.csv) cover the shared prefix. The
[audit](single-write-audit.json) includes the longer 2,442-update
prefix and all six evaluation groups, totaling 46,000 evaluation
histories for seed 32. Only the 977-update prefix was trained.

- The [run receipts](runs.csv) give report, checkpoint, configuration
  and paired-file hashes, training and evaluation times in seconds and
  peak allocated training bytes. Both candidates keep 2,992,992
  parameters, 264 static tensor bytes and 1,024 recurrent bytes per
  block. The summary separates logical per-query work and temporary
  tensor sizes from measured storage. No speed claim follows.
- All ten report hashes, configuration hashes, manifests, training
  prefix, [derivation](../../../slrn/ak-single-write-v1.json) and
  [gain record](../../../slrn/ak-read-gain-v1.json) matched. We checked
  20,000 extracted rows against their manifest IDs, query counts and
  reported totals and reproduced all seven paired intervals. The
  extracts also reproduced the T1 far upper bounds at A1 N=1 and 16.
- The other eight T1 bounds, device and overlap checks, ordered query
  matching within histories and checkpoint integrity rely on the
  runner's records. The extracts contain counts only. We did not
  independently replay individual predictions, training or evaluation.
