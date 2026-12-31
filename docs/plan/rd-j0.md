# RD-J0 · What can the observations determine?

Design for [R-030](../research/ideas/r-030.md), revision `efd0f54`.
CPU harness only. A pass establishes that the controls work on these fixtures.
It grants no discovery, generalization, efficiency, J1 or frozen-executor claim.

## Why these controls

**Measured in SLRN.** [I-035h](../results/x5g1-2026-12-31/README.md) supplied
affine state coordinates and a joint affine fit matched quality. [I-035i](../results/x5op-2026-12-31/README.md)
had no faithful replacement. Here the observation map is hidden. Retain the
[I-035g](../results/x5g0-2026-12-31/README.md) distinction between insufficient span,
contradiction and a held prediction error.

**Reported externally.** [EDMD](https://arxiv.org/abs/1408.4408) fits dynamics in a
dictionary of observables. [DMDc](https://arxiv.org/abs/1409.6358) treats controlled
dynamics. Our classical check lets actions change the state matrix as well as
the intercept. [SINDy-AE](https://arxiv.org/abs/1904.02107) jointly searches for
coordinates and sparse dynamics. [HAE](https://proceedings.mlr.press/v202/keurti23a.html)
uses a structured latent action. Their learned comparisons belong to J1.
[Nonlinear ICA with auxiliary variables](https://arxiv.org/abs/1805.08651)
and [latent dynamics with mechanism sparsity](https://arxiv.org/abs/2401.04890)
use assumptions about the data-generating process for identifiability. We make
no such general inference from a finite fit. See [S-025](../research/sources/s-025.md)
and [S-027](../research/sources/s-027.md).

## Locked interface and split

One paired development fixture per seed. Two laws × two renderer families share
the same starts and public actions. These four cells are dependent. The runner
writes source, frame, calibration, packet and panel hashes before fitting.
Use NumPy streams `[seed, 1700..1703]` for private parameters, calibration,
evaluation and corruption. The learner-facing array is a fresh, shuffled
1,024 × 18 float64 buffer of eight observed inputs, two action coordinates and
eight observed successors. No index, family, RNG, renderer, equation or oracle
label enters the calibration-only module. Ordinary prediction takes just an
observed start and an action word. Separation is in-process, with separate
privileged controls. There is no model training.

- Calibration crosses 16 uniform starts in [−1,1]² with the product of eight
  Chebyshev roots per action axis scaled by 0.8. The hidden action frame is
  orthogonal and constant. For transformed action divided by four `(u,v)`,
  rotate by `(u+v)/√2` or apply `(x+u y+u v/2, y+v)`. Reuse I-035h's
  cumulative oracle and check every prefix against its scalar recurrence
  to 2e−12. Require absolute state coordinates below four.
- The private renderer uses `t=(x, y+αx²)`. The held family uses
  `t=(x, y+α sin(βx))`. Draw signed |α| in [0.25,0.55], β in [1.6,2.4] and
  a hidden orthogonal Q by Gaussian QR per renderer. Mix
  `(t₁,t₂,t₁²,t₁t₂,t₂²,sin(t₁),sin(t₂),t₁³)` by Q. Inversion follows
  by unmixing and subtracting the shift. Sine cells have independent fits
  on their own observable calibration, no parameter transfer or tuning from
  square cells. This tests a second sensor family with calibration.
- Evaluation uses 4 smoke or 32 formal starts per panel, uniform in [−0.9,0.9]².
  Check all 16 fresh prefixes (differences of waypoints in [−0.35,0.35]²),
  identity, inverse pairs and AB/BA twins. A and B have orthogonal public
  directions and lengths in [0.60,0.72]. Check split uniqueness except
  deliberate repeats and twins. No clipping or teacher feedback.
- Require the analytic commutator gap for shear/translation and equality for
  rotation. For each start compare the full set of two-step witnesses among
  AB and BA for each endpoint and an unreachable goal (rendered [3,3]).

## Decision before learned work

Absolute tolerance 1e−8 unless specified. The following are mandatory.

1. Oracle inverse, re-rendering, identity, composition, inverse, order and goal
   checks pass in every cell. Require G0 arm C to recover full-span translations
   and refuse collinear inputs.
2. Enumerate both completions of each planted finite class in both orders.
   Retain candidates matching the allowed evidence. Refuse an empty set or a
   disagreement, and require the unique determined answer after disambiguation.
   Folding x to |x| aliases ±0.5 at y=0.55. A shared action gives distinct
   observable futures and opposite feasibility for the same one-action goal.
   A permitted preceding observation and action must resolve both branches.
   Separately, reversing the hidden first action axis leaves calibration on
   the second axis unchanged but changes a held answer. Require abstention,
   rejection of incompatible evidence and recovery on another start after
   one distinguishing transition.
3. Reject the reflected latent with exact reconstruction and norm but an
   unconjugated operator. Its fixed-set calibration fits and its held error
   must exceed 0.01. Reject conflicts on repeated inputs with shuffled
   responses or reversed labels. Collapsing state, supplying only action,
   removing action or supplying only format must leave conflicting targets.
   Verify identical input/action bytes and schema across laws. A consistent
   signed action permutation with reversed row order must preserve raw predictions
   (absolute and relative tolerance 1e−8). These are targeted leakage checks.
4. Require the known inverse plus generic identifier, also in a random
   condition-two linear frame, to recover all prefixes and goal sets. Check
   observable error, private state error and distance to the re-rendered
   prediction. Never feed these scores back. A failed ceiling invalidates
   the harness. A contradictory packet, ambiguous query and inaccurate model
   are distinct outcomes. Correctness is up to equivalent observable behavior.

**Predictive diagnostics.** Freeze all fits and record coefficient digests
before scoring. Fit an unrestricted affine map per action by least squares,
then interpolate each coefficient with a tensor Chebyshev basis of degree
seven per axis. Use the same identifier on raw observations. Include
persistence. Neither raw fit nor persistence must win or lose.

The disclosed-class control is privileged only by its prior. Give it both
feature/warp alternatives, no true class choice, Q, α or β. Fit two projections
by matching the feature Gram matrix of 48 calibration successors from four
fixed initial orientations, then estimate orthogonal mixing by Procrustes.
Select square or sine corrections by affine calibration residual with |α| ≤1
and β in [1.4,2.6]. Refuse reconstruction error above 1e−6 or residual above
1e−7. Report abstention or held errors, including any failure. A successful fit
is conditional on this disclosed class. It cannot certify unique hidden truth.
No baseline matrix, nuisance tier, J2 acquisition or I-032 execution here.

## Operator procedure

Run with the same source and environment for both invocations, fresh output
paths and one CPU thread. CLI disables CUDA. No GPU or network is needed.

```sh
python -m slrn.rdj0 --smoke --out NEW_SMOKE
python -m slrn.rdj0 --smoke-report NEW_SMOKE --exposure-log LEDGER --out NEW_FORMAL
```

Smoke 891823 uses all arms. The successful preflight locks a formal cap of
`max(60, ceil(8 × max(cpu_s, wall_s) + 15))` seconds. Reject above 900 seconds.
Check the preflight and source/runtime pins before claiming reserved 891844.
Use the frozen-study exposure lock, record DRAWN once before generation, and
preserve partial reports. CPU and wall timers cover the harness after imports.
No retries, overrides or fresh split selection. Only a complete formal
`HARNESS_PASS` clears this engineering check. J1 needs a separate design.
