# IG-4F · Matched restarts and sensor transfer

**Locked before both formal runs.** These independent development checks
follow [I-069](../results/i069-2027-01-02/README.md) and its exploratory
effort grid. Its formal nonqualification stands. The [cost proposal](ig-priorities.md)
sets the order and budgets. No automatic expansion or training.

| Run | Module | Reservation | Systems | Wall limit |
| --- | --- | ---: | --- | ---: |
| Matched restarts | `slrn.ig_restarts` | 891907 | 64 original | 600 s |
| Sensor transfer | `slrn.ig_transfer` | 891908 | 64 fresh, each original and twisted | 900 s |

Run serially with one CPU and an outer 4 GiB limit. For each module
use `python -B -m "$MODULE" --smoke --out "$NEW"` to check one disposable
parent before exposure. For a formal run replace `--smoke` with
`--exposure-log "$LEDGER"` and use a new path. Archive the raw JSON and
its compressed copy. A partial run stays incomplete. Verify source hashes,
all caps and completion status. No blind fit sees a world, sensor,
query, refit batch, held word, edit or target beyond its own public pairs.

## Common design

Retain [IG-4F](ig-factor.md) scores, float32 support, disjoint operator
refits, edit and exact restoration checks. Each parent supplies a single
unseen 64-token word shared by 32 independent-of-fit starts. Use identical
words, points and operations across conditions. Retain all six direct
estimators and the separately labelled supplied inverse and known-family
controls. Fit every method from scratch at 32, 64 and 128 pairs per
operation. The three support levels are nested.

Classical, neural, cubic, joint and geometric each use **9 starts × 80**
L-BFGS-B iterations per start at most. Keep each estimator's original
bounds, tolerances and loss. For each original start use that start and
then two fixed perturbations in the exact order of [effort.py](../results/i069-2027-01-02/effort.py).
Rank by penalized support objective even if the solver exhausts its
budget. Keep all finite outcomes and report convergence failures. Stop
on invalid fits. Indices 0, 3 and 6 are the old starts. Rescore their
best cached solution through the same independent fit and edit pipeline.
This nested comparison consumes no rerun of the optimizer. Order matters
for ties. The receipt stores zero-based selection and nine rows of loss,
function evaluations, iterations, status, success and solver CPU seconds.

The full nine-start `fit_s` includes every attempt. For `-3` the reported
`solver_s` is the subset already charged and `rebuild_s` is additional
reconstruction time. Keep refit, edit, evaluation including scoring and
whole-process timing separate. Count float32 input bytes for acquisition
and the same again for refit plus half for replacement, along with chart,
bank and backup slot storage. Equal starts do not imply equal FLOPs.

## Decisions and uncertainty

Both jobs designate nine-start cubic at 32 as primary. For each arm and
support require ≥95% pooled success on **each** of inside, outside,
independent refit, changed probes, untouched probes and 64-step original,
refitted and edited all-prefix survival. No rounding. Report full curves
at 1/4/8/16/32/64, training fit, failure parent indices and worst rates.
The inverse must pass every probe and word gate perfectly. Invalid
restoration or ceiling invalidates interpretation. Controls and nested
three-start diagnostics cannot qualify as primary candidates.

Use one NumPy default RNG stream seeded with `[run_seed, 9071]` to draw
10,000 multinomial parent weight vectors, each with 64 draws over 64
parents. Reuse across views, sizes and arms. Recompute pooled ratios
within each resample, including varying edit denominators. Report paired
rate differences as estimate and linear percentile 2.5% and 97.5% limits,
in gate order. Contrast each nine-start fit with its nested three-start
version and with degree ten and Chebyshev ten at matched and 128 support.
Report twisted minus original for all arms in job two. Intervals are
descriptive and unadjusted. No pooling across jobs. A minimum support
or CPU advantage requires a qualifying comparator. A replicated score
on the original family supports only in-class identification.

## Separate transfer check

Use the identical frozen comparisons regardless of job one. Change
only the observation map within each paired parent. The alternative
is a smooth nonlinear rotation whose angle is a signed amplitude times
`sin(1.7 radius²)`. Draw the amplitude magnitude uniformly from [.35,.80)
with independent equiprobable sign using stream `[run_seed, 9081, parent]`.
This preserves radius and has a closed inverse but the coordinate map
is outside the finite polynomial family. The strength is unavailable
to blind methods. The known-family control fits one scalar by profiled
least squares from four fixed starts (−.75, −.25, .25, .75), bounds
[−1,1], at most 80 evaluations per start. The supplied inverse uses
the actual amplitude. Keep the original privileged controls unchanged.

Verify latent trajectories by independent real-matrix and complex
evaluation, both directions of the coordinate round trip, identical
token permutations and exact replacement of one slot. Record radius,
change from latent coordinates, distance distortion on adjacent probes,
local Jacobian condition (centered differences at 1e-6), observed
operation displacement and changed-probe counts for both views.
Geometry summaries give minimum, median and maximum. Round trips give
maximum absolute errors in latent and observed space.
The >.040 change filter acts in each observed space. Report the overlap.
This test alters conditioning and can interact with particular operations.
Success on the original view alone confines the claim to its prior.
Success on both motivates independent replication. Failure on both ends
the fixed comparison. Never tune on job one for job two.
