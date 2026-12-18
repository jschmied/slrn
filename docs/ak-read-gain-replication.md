# A-K read gain v1 · one independent D0 replication

**Fixed before generating any new histories.** Use initialization seed
**21** and data seed **22** once. These advance both original seed IDs
by ten, change both sources of variation, and leave the planned 11, 23
and 47 comparisons in [G2b](plan/06-stages-budget-go-no-go.md) separate.
The question is whether the [first D0 result](results/ak-read-gain-v1-2026-12-18/README.md)
recurs on this pair. One pair cannot estimate training-seed variability.

Apply the [approved v1 rule](ak-read-gain-proposal.md) with only the
following changes to the screen.

- Initialize every arm from scratch at 21. Use 22 for the common training,
  validation and screening streams with the existing phase separation.
  Retain the A-K screening matrix of seven P1 configurations and D0-unit.
  Keep A-T closed.
- Before opening seed 22, replay the original audit, verify its
  [receipt](results/ak-read-gain-v1-2026-12-18/gain-audit.json) by digest,
  and retain all seed-12 histories for the overlap check. This includes
  the unused training suffix through 2,442 updates and all six evaluation
  groups. Keep calibration, earlier runs and within-stream checks in force.
  Stop on mismatch or overlap and retain the reason. No replacement seed.

Use the same [record](../slrn/ak-read-gain-v1.json), calibrated at
initialization 11, with FP32 bits `432a9a3e` and `431900b1`. No recalibration.
T0 far and T1 near at N=16 must both reach 90% validation accuracy.
Use 977 updates or the shared extension to 2,442 under the same stop rules.
Keep all load, intervention, leakage, restart, parity and state checks.

Compute calibrated minus unit D0 far A1 accuracy at N=16 using 1,000
paired histories, eight queries per history. Keep bootstrap seed **11**,
10,000 whole-history draws and the 2.5th and 97.5th percentiles. Report
this pair separately from 11/12. For passing controls, record replication
only for a positive difference and a strictly positive lower endpoint.
Otherwise record no clear improvement at load. A control review blocks
interpretation. Report the estimate and interval regardless of sign if
the matrix completes. Keep chapter 6 comparisons and floor flags separate.

The summary labels this run `d0_replication: true`. The broader G2b
`confirmatory` flag remains false. Use a fresh output root and reuse that
root only for resuming this pair.

```sh
python -m slrn.gain_screen --root runs/ak-gain-v1-init21-data22 --device cuda --eval-batch 32 --init-seed 21 --data-seed 22
```
