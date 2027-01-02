# X5-G0 / I-035g · Blind transition harness

**Measured outcome — HARNESS_PASS. This releases only a G1 design for one
nonorthogonal challenger.** No G1 run, training, induction claim, cross-family
claim or efficiency promotion follows. A nonorthogonal change of coordinates
still describes the same underlying rotation and reflection.

[Protocol](../../exp-x5g0.md) · [R-014](../../research/ideas/r-014.md) ·
[formal report](study.json) · [checksum](SHA256SUMS). GB10 CPU, 2026-12-31,
runner `6560d1b`, one synthetic draw 891838, world digest `1557913c…`.
The extractor received serialized transition samples in-process. Code, thresholds
and all submissions were frozen before scoring. The evaluator kept the action
mapping, gauges, 32 independent starts and oracle. Four calibration starts
and two reflection-frame states were also included in the main schedules.

## What passed

A knows the joint family up to similarity. B selects from orthogonal and
diagonal fits. C applies affine least squares separately to the two observed
tokens. It has no family dispatch and no way to infer an unseen action.
Each of 12 case/gauge packets supplies eight observations shared across arms.

Each cell shows the orthogonal gauge followed by the condition-3 gauge.
**Pass** means certified, **skip** means abstention, **copy** means faithful
with failed truth, and **truth** means correct against the oracle with failed
teacher fidelity. Only the five positive passes were certified. All 30 negative
arm/gauge cases and all 10 planted negatives went uncertified.

| Case | A · supplied family | B · closed library | C · affine |
|---|---|---|---|
| Positive | pass / pass | pass / skip | pass / pass |
| Ambiguous | skip / skip | skip / skip | skip / skip |
| Random | skip / skip | skip / skip | skip / skip |
| Collapsed | skip / skip | copy / skip | copy / copy |
| Biased | copy / copy | copy / skip | copy / copy |
| Nonlinear | truth / truth | truth / skip | truth / truth |

- **Positive.** All five passes had maximum truth error <1.53e−13 at depths
  1, 2, 16, 64 and 256 across both repeated actions and both alternating orders.
  Identity and inverse gaps were <1.87e−15. Reversing order separated the
  predictions by 1.176. B abstained in the second gauge despite full rank and
  condition 3 because its library missed the residual tolerance.
- **Ambiguity and random maps.** All arms abstained in both gauges. Identity
  and reflection agree on the calibration axis but differ by 2 on its hidden
  unit normal. The evaluator rejected a planted single continuation. The
  norm-matched random maps also failed the planted check.
- **Faithful errors.** The collapsed teacher aliases both tokens. Another
  teacher adds 0.1° per turn. Its repeated-turn error from calibration starts
  is 0.1° at d1, 1.6° at d16 and 6.4° at d64, crossing the 1° truth bar.
  Faithful copies therefore failed certification.
- **Correct prediction with failed fidelity.** The state-dependent teacher
  emits exactly the positive calibration bytes. From those starts its repeated
  turns accumulate 0°, 7.5° and 31.5° at the same depths. The fitted positive
  law follows truth while diverging from that teacher. Independent probes
  reveal this distinction. Calibration alone cannot decide it.

## Accounting and scope

Positive submissions only. Byte counts use JSON including opaque token keys.
Combined sizes include the evaluator's coordinate adapters. Single-run times
are descriptive, with no speed comparison.

| Gauge condition | Arm | Program bytes | Combined bytes | Fit ms | Core rollout ms |
|---:|---|---:|---:|---:|---:|
| 1 | A | 228 | 422 | 0.218 | 1.472 |
| 1 | B | 229 | 423 | 0.107 | 1.459 |
| 1 | C | 306 | 500 | 0.046 | 1.448 |
| 3 | A | 227 | 423 | 0.054 | 1.476 |
| 3 | C | 303 | 499 | 0.037 | 1.578 |

Each scored program used 38,912 main-schedule transitions, 311,296 affine
FLOPs, 5,472 wrapper FLOPs and 16 bytes of state. Verification includes
additional probes. The report records 2.53 ms build, 202 ms verification,
306 ms total inside the runner and 630,829,056 bytes peak RSS. The operator
reported 1.05 s for the process.

The offline check matched all eight checkpoint pairs across
[I-035c](../i035c-2026-12-31/README.md), [I-035e](../i035e-2026-12-31/README.md)
and [I-035d](../i035d-2026-12-31/README.md). Those receipts retain T1 drift,
eight compact parity misses and 120 structured passes. No new learned model
was queried. T1 remains a negative control and structured T2 remains the
execution reference. Kernel, cache and precision tuning stay deferred.
