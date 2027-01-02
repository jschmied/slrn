# B · Joint acquisition in composed polynomial sensors

**[Completed · I-058](../results/i058-2027-01-02/README.md).** Joint fitting solved 16/16 open worlds after a fresh action fit.
Conservation solved 13. An exploratory validation choice between
conservation and kernel solved 15. The sensor family was supplied.

[Owner decision](owner-decision-2027-01-02.md) · [Ladder](active-structure.md#representation-ladder)
· [R-033](../research/ideas/r-033.md) · [R-030](../research/ideas/r-030.md)
· [S-030](../research/sources/s-030.md) · [Runner](../../slrn/reset_joint.py)

**Open engineering pilot.** [I-042](../results/i042-2027-01-02/README.md)
left joint training sensitive to the head. [I-050](../results/i050-2027-01-02/README.md)
solved the old square fixture in supplied coordinates. Here the two
observations are invertible, with no auxiliary channel revealing x².
Does dynamics supervision help a density fit learn useful coordinates
after all action matrices are replaced?

## Inputs and controls

Use 16 new open worlds from one reserved seed. Each applies a quadratic
vertical shear, a cubic horizontal shear and a rotation, in order.
Balance the four shear sign combinations. Sample magnitudes uniformly
in [.20,.52] and [.15,.43] and angle in [−.85,.85] radians.
Fitters know the class. They see only observations and permuted action
codes. The I-042 discrete generator supplies both quarter turns and a
reflection. Each world has 64 four-transition training snippets and
16 disjoint validation snippets. Charge 256 training and 64 validation
transitions per method. Do not select worlds or configurations by test
performance. No held maps or families are opened.

Before any blind fit, verify that opposite signs folded to one view
stay ambiguous under all axis sign changes and separate after a paid
quarter turn. Check the known inverse and fitted action reference on
every world, plus wrong action and broken inverse controls. A control
failure invalidates the run. The analytic sensor uses complex arithmetic
and the inverse uses real operations.

## Comparisons

- **Separate.** Fit a unit-determinant flow by Gaussian density alone
  on the 256 predecessors, with fixed standard deviation 1/2.
  This is a working density model for disk data.
- **Joint.** At each trial chart, eliminate the action matrices by
  least squares on latent transitions. Minimize sums of squares for
  latent consistency, one-step observation error, four-step observation
  error (weight 4), and the same density objective (weight .001).
  The inverse decoder is exact by construction.
- **Structured identification.** Fit the identical flow by conservation
  of squared radius across transitions. This classical method receives
  the same sensor class and rotation/reflection prior.
- **Direct prediction and retrieval.** Fit Gaussian kernel ridge per
  action with median distance bandwidth and ridge 1e−11, 1e−8, 1e−5
  or 1e−3. Separately retrieve same-action successors with inverse
  squared distance weights and 1, 3, 7 or 15 neighbors. Select each
  by validation rollout MSE summed over steps one to four.

The three flow fits start at zero with angle bound ±1.2 and coefficient
bounds ±.8, using SciPy least squares with at most 100 objective
evaluations as counted by the solver. Freeze the map, discard any
profiled head and freshly refit one unconstrained 2 × 2 matrix per
action by the same least squares procedure. Only this refit counts.
Record timings, parameters, fit status and privileged state diagnostics.
A state probe cannot select a fit or change the verdict.

## Decision and reproduction

Use the I-042 evaluation gate per world. Require ≥122/128 hits on
each test panel, including initial (.005), free depths 1, 4, 16, 64
(.005, .01, .02, .05), inverse and both orders (.01), and repeated
actions at depth 16 (.02). Require radius and common-word inner-product
residuals within .01, state round trip within .005 and ≥95% paired
order success. Last-step restarts are diagnostic. Count an invalid
prediction as a miss. Compare solved-world totals with the strongest
single baseline. Advance to consideration of independent confirmation
only for ≥5 percentage points and ≥1 additional solved world.
One world is 6.25 points. This pilot establishes no general claim.

Use Python 3.12 with the reset environment, one CPU core, 4 GiB and
1,500 s external limit per invocation. Use fresh output paths. Smoke
uses 891823 and two small worlds without a decision. Formal uses
891875 once via the locked exposure ledger. A partial matrix is
incomplete. No automatic retries or sweeps.

```sh
python -m slrn.reset_joint --smoke --out joint-smoke.json
python -m slrn.reset_joint --exposure-log "$LEDGER" --out joint.json
```
