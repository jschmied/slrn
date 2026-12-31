# I-036 · RD-J0 passed the identifiability and falsification checks

**Measured on one paired CPU fixture.** The harness recovered the oracle
trajectories, refused the planted ambiguous queries and rejected contradictory
observations. A classical fit given the two possible renderer classes also
predicted all tested trajectories to tolerance. It fitted each cell separately.
Blind representation discovery, transfer and autonomous planning remain open.

[Design](../../plan/rd-j0.md) · [runner](../../../slrn/rdj0.py) ·
[formal report](study.json) · [SHA-256](SHA256SUMS) · [R-030](../../research/ideas/r-030.md)

## What passed

The 1,024 observable calibration transitions per cell cross 64 action coordinates
with 16 starts. Rotation and the noncommuting shear/translation use the same
inputs and action frame. The square and sine sensors use different hidden
orthogonal mixing and nonlinear shifts. These cells share the split. They
are four checks of one fixture, so there is no independent-world interval.

- **Privileged oracle.** The cumulative and scalar laws agreed within 2e−12.
  Maximum state inversion error was below 1.1e−15. Zero actions and inverse
  pairs returned the start. Swapping AB and BA gave the same endpoint for
  rotation and at least 0.02418 separation for the affine law.
- **Known inverse plus identification.** After inversion, a free affine fit per
  action and interpolation in public action coordinates passed in the original
  and a random linear frame. Every cell passed all 32 rows on each of five
  panels (fresh 16-step paths, identity, inverse, AB and BA). Each arm matched
  96/96 witness sets per cell, comparing both orders against two reachable
  endpoints and one unreachable goal per start. This is a two-order check.
- **Disclosed class.** Given the feature dictionary and both warp alternatives,
  the solver estimated projections, mixing and warp parameters from calibration.
  It also passed 160/160 panel rows and 96/96 witness sets in every cell.
  Its sine fit used sine calibration rows. The unknown coefficients were
  estimated anew. This is a strong prior for future comparisons.

Maximum absolute observable errors over all panels and prefixes, rounded.
The tolerance was 1e−8. The class, raw and persistence columns are predictive
diagnostics. The harness gate required the oracle and the two inverse-based fits.

| Sensor | Law | Known inverse | Random frame | Disclosed class | Raw affine | Persistence |
|---|---|---:|---:|---:|---:|---:|
| Square | Rotation | 3.93e−12 | 3.93e−12 | 3.94e−12 | 0.290 | 0.341 |
| Square | Affine | 1.49e−14 | 2.29e−14 | 2.42e−14 | 0.299 | 0.453 |
| Sine | Rotation | 2.62e−12 | 2.61e−12 | 2.62e−12 | 0.385 | 0.360 |
| Sine | Affine | 8.44e−15 | 1.32e−14 | 7.99e−15 | 0.438 | 0.444 |

Raw affine and persistence each passed 0/32 fresh paths and matched only
32/96 goal sets per cell. These misses concern the fitted predictors.
They do not establish that the observable inputs lack sufficient information.

## Refusals and leakage probes

For each finite two-candidate fixture, the evaluator checked both enumeration
orders. The following outcomes held in all four cells.

| Planted evidence | Required and observed response |
|---|---|
| A sensor folds the sign of x, hiding which successor and goal answer applies | Refuse both the future and the branch decision. One permitted preceding observation and action resolve both branches correctly. |
| Two action rules agree on a calibration line but diverge off it | Refuse the held prediction. A distinguishing transition resolves the subsequent query for either rule. |
| No matching candidate | Reject as inconsistent. |
| Reflected encoder and decoder with an unchanged operator | Reject despite calibration error below 7e−16. Held error exceeded 0.14 in every cell. |
| Rank-deficient calibration | The reused X5-G0 identifier refused both collinear cases and fitted both full-span cases. |

Each cell rejected conflicting duplicate inputs under random replies, reversed
action labels, collapsed state, action-only, state-only and format-only views.
The two laws had byte-identical input/action columns and matching format for
each sensor. Consistently relabeling actions and reversing the rows preserved
raw predictions within tolerance. These checks cover specific shortcuts.
They cannot exclude every leak. Refusal comes from explicit consistency and
finite-candidate checks, not a learned uncertainty estimate.

## Decision and accounting

**HARNESS_PASS** clears the engineering prerequisite for RD-J1 design.
A future blind comparison must withhold the renderer dictionary and use
independent worlds. No neural model, frozen I-032 executor, cross-world
transfer, cost advantage or unique latent coordinates were demonstrated.
Keep the earlier X5-G and X4-R dispositions.

Formal 891844 ran on GB10 CPU after smoke 891823 locked a 60 s cap. The operator
reported merge `9c036f7` and 1.1 s wall including Python startup. The timed harness region after imports
recorded 0.183 s process time, 0.199 s wall and 608,530,432 bytes peak RSS.
The report pins the smoke digest, sources, splits and programs. Checks here
used the archived metrics and source digests from `5f28f66`. The archive
contains summaries, so it cannot independently replay every trajectory from
stored predictions. No second formal draw was made.
