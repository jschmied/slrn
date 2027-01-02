# I-042 · Representation ladder on open fixtures

**Measured · DIAGNOSTIC · 2027-01-02.** All eight controls behaved
as specified. The five realizable references passed the full task.
None of the 40 learned alternatives passed, including after replacing
just the decoder or just the operator. A decoder refit recovered initial
observations for seven of eight maps on the hidden linear frame.
That success ended at the nonlinear sensors.

[Rank 1 / D6](../../plan/reset-ranking.md) · [Runner](../../plan/reset-ladder-run.md)
· [Controls](controls.csv) · [All 45 map slots](maps.csv)

## What failed

**Measured.** The table shows the joint fit. C is continuous rotation.
D uses discrete turns and reflection. Square and fifth refer to the
sensor feature. All errors are p95. Training covers the predecessors
of the calibration snippets. Native and refitted initial errors use the
same d1 starts. The state probe uses a Gaussian kernel on frozen codes,
then the known renderer for the re-render column. Probe rows pool
validation and evaluation starts, including repeated inputs.

| Cell | Reference loss | Joint loss | Training initial | Native initial | Refit initial | State | Re-render |
|---|---:|---:|---:|---:|---:|---:|---:|
| hiddenD | 2.66e−31 | .000132 | .01416 | .01270 | .00228 | .00265 | .00261 |
| squareD | 2.99e−31 | .001832 | .1012 | .1048 | .00634 | .00431 | .00618 |
| fifthD | 3.91e−31 | .002530 | .1300 | .1062 | .01451 | .01216 | .01610 |
| squareC | 6.20e−31 | .001870 | .1265 | .1093 | .00799 | .00391 | .00601 |
| fifthC | 1.02e−30 | .005527 | .1615 | .1520 | .01831 | .00976 | .01511 |

- **Readout.** On hiddenD seven learned maps cleared .005 on the
  re-render and direct probes and the decoder-only d1 initial check.
  SLRN missed. No learned map cleared that combination on rung 2.
  The exploratory action-conditioned squareC map reached .00477
  re-rendered but .00598 with the independent decoder on d1 starts.
  Even the privileged references missed the decoder-only d1 check on
  all four nonlinear cells. Zero sampled exact code conflicts and a
  failed finite probe leave information loss unresolved.
- **Optimization.** In all five cells a same-capacity reference attained
  near-zero common training loss. Joint training missed that loss and
  the training tail already exceeded .005. This supports an optimization
  gap. A poor validation tail alone would be weaker evidence. We cannot
  isolate a mismatch between the objective and the task threshold here.
- **Head dependence.** Joint beat separate on d64 p95 in every cell
  before and after the common operator refit. Against blocked gradients
  the squareD comparison changed from .314 vs .388 to .198 vs .116.
  FifthD changed from .393 vs .403 to .307 vs .148. These local reversals
  do not establish a general dependence on co-adaptation.
- **Harness.** Exact inverse, oracle rollout and quadratic positives
  passed throughout. Linear recovery failed only on the two fifth-power
  sensors as anticipated. Broken transforms and shuffled actions failed.
  Classical blind arms passed on rungs 0 and 1 only.

**Recommendation.** Before training an active learner, test whether the
optimizer can approach the realizable solution on these same open cells.
Separate training loss and raw tails. If loss matches while training tails
miss, prioritize the objective. Validate a stronger independent decoder
on the realizable nonlinear references before claiming lost information.
This is engineering evidence on a single open fixture. No attribution
to [I-037](../rd-j1-2027-01-01/README.md), held confirmation or new run
authorization follows.

## Receipt

Commit `2dfe73f`, engineering seed 891871, one CPU core, 4 GiB unit.
The first Batch B cell took 8.25 s. All cells fit within the 1,200 s
budget without omissions. Wall 43.50 s, CPU 43.42 s, peak 788,467,712
bytes. Tables extract `A.*.checks`, `A.*.arms` and `B.<cell>.<arm>`
from the complete receipt. Empty numeric fields indicate unavailable
quantiles. The receipt and runner SHA-256 digests are respectively

```text
78cc8b3d37d013470ad17f471036c42ae2c237883be44407b287ac840d07f952
3700f930647c3f20d38a911f7616b88f011eb22f734f22f9597d1d6e83a80641
```
