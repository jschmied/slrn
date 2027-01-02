# Frozen square transitions and a calibration radius

**Prepared · 2027-01-02.** [R-033](../research/ideas/r-033.md) ·
[R-030](../research/ideas/r-030.md) · [I-048](../results/i048-2027-01-02/README.md).

**Measured · I-048.** On squareD and squareC the polynomial reader
passed all 20 fresh hybrid panels. All 1,305 new misses after the last
transition already crossed tolerance in the first-order approximation.
The hiddenD hybrid recovered with a radius estimated from observation
pairs. These two diagnostics ask whether a decoder cycle reduces the
displacement and how far a scalar correction can go on square sensors.

## Execution

Use the [original replay environment](reset-local.md) and uncompressed
[I-042](../results/i042-2027-01-02/README.md) and
[I-045](../results/i045-2027-01-02/README.md) inputs. Use fresh output
paths. Each invocation gets one CPU core, 4 GiB MemoryMax and 900 s
outer wall time including startup. No held data, new seed, fifth-power
cells, training beyond pinned replay or selection against evaluation.

```sh
python -m slrn.reset_cycle --smoke --out cycle-smoke.json
python -m slrn.reset_square_metric --smoke --out square-metric-smoke.json
python -m slrn.reset_cycle --ladder "$I042_JSON" --opt "$I045_JSON" --out cycle.json
python -m slrn.reset_square_metric --ladder "$I042_JSON" --opt "$I045_JSON" --out square-metric.json
```

Both runners use the unchanged [replay helper](../../slrn/reset_replay.py).
Each reconstructs both optimizer arms on both cells (2,400 gradient
evaluations total per runner) and repeats the four original degree-five
least-squares readouts. All other operations are frozen inference,
scoring and calibration linear algebra. Use hybrid with the polynomial
reader as primary. Keep Adam as a contrast. Require exit zero, complete
DIAGNOSTIC on open 891871, matching pins, input hashes, weight hashes,
reader hashes and control scores. Compare plain restarts and code hashes
where available with I-048 and plain rollouts with I-047. No redraw.

Evaluate 8 discrete and 12 continuous panels separately, including the
four outside-angle panels. Each last-step restart uses the true observed
predecessor and public last action. Require ≥122/128 within .005 on
**every** evaluation panel of a law for local recovery. Free rollouts
use only the start and public actions. Require the unchanged ladder
evaluator's full pass for full recovery. Calibration and validation
are diagnostic only. Paired rows share starts across comparisons.

## 1. Does a decode/encode cycle correct the update?

[reset_cycle](../../slrn/reset_cycle.py) compares three paths. Write E
for the frozen encoder, D for the polynomial reader, F for the original
transition and C = E ∘ D.

- `plain` advances with F and reads with D.
- `last` advances with F and reads with D ∘ C. This applies the cycle
  at readout, including when scoring initial reconstruction.
- `every` advances with C ∘ F and reads with D. Each step costs one
  extra decoding and encoding. No parameters or state are added.

The last two must agree on one-step predictions. Check both against
the all-calibration restart and the depth-one endpoint. The original
divergence guard counts rejected rollout rows as misses. Inspect
coverage as well as within counts.

For true target y and predicted code h, set g = D(h) − D(E(y)) and
c = D(C(h)) − D(h), both divided by the original observation unit.
Verify mean squared remaining displacement equals mean squared g plus
twice the mean inner product plus mean squared c. A negative cross term
helps only when it offsets the extra movement. Report the count of
reduced displacements, paired misses rescued and lost, and the same
cycle applied to fresh target codes as a distortion control. Targets
enter scoring only. Compare `local_passes` and `scores.every.pass`
separately. Improvement from a final cycle alone does not demonstrate
a gain from feeding back corrected codes.

## 2. Can observations supply the radius on a square sensor?

[reset_square_metric](../../slrn/reset_square_metric.py) separates
the original unrestricted identification question from a narrower
test using the declared square feature family. The two diagnoses
must remain distinct even if a corrected rollout passes.

**Raw identification.** Build all 36 homogeneous quadratic monomials
in eight whitened coordinates. Record nullity of paired differences,
the number of independent forms vanishing on all observed rows, and
their difference. Use relative singular threshold 1e−11. Multiple
null directions prevent the unique-null-vector method from I-048
from fixing an ambient form. Even a single observable invariant may
have different extensions to decoded points off the observation
surface. Do not select an arbitrary null vector.

**Restricted hypothesis.** Supply the polynomial degree pattern of
the square family. Assume a linear mixture of two degree-one features,
their three quadratics, one pure cube and two additional features
outside these relations. Assume the required radius is the norm of
a rank-two linear projection of the two degree-one coordinates and
the square of the cubed direction. No orientation, shear coefficient,
action labels, sensor, hidden states, encoder weights or evaluation
observations are supplied to identification.

1. Whiten both sides of the calibration pairs together without
   centering. Find nine independent identities among linear and
   quadratic monomials. Their gradients must span six directions.
   Project to that support and recover the identities there.
2. Solve for 6 × 6 matrices B whose vector fields wB annihilate the
   gradients in the directional derivative. Require three independent
   generators. Within their span find the unique direction commuting
   with all three. Scale to trace 11 and require degree eigenspaces
   1, 2 and 3 of dimensions 2, 3 and 1.
3. Express the cubic in the degree-one basis with binomial weights.
   For a pure cube the two overlapping triples of four coefficients
   are proportional. Check rank one and recover the axis up to sign.
   Express its square in the quadratic space. Restrict the paired
   homogeneous solve to these three coordinates. Require one null
   direction and a rank-two positive semidefinite form. Normalize
   the resulting 8 × 2 factor to unit RMS length across paired rows.

**Mathematical motivation.** For coordinates x,t the scaling field
x∂x + t∂t multiplies each homogeneous monomial by its degree and
commutes with linear changes preserving the feature space. The trace
is 2 + 6 + 3. In the square family a shear t = y + αx² makes
x² + (t − αx²)² a quadratic form in x,t,x². This gives a candidate
under the stated assumptions. Numerical rank checks on a finite sample
do not establish unique chart discovery outside that class.

**Controls.** Use only 256 adjacent training observation pairs, record
their digest and freeze all variants before scoring. Require the
specified null spaces with a gap of at least 10⁶, retained singular
values above 1e−11 of the leading value and pair length residual below
1e−6. Refuse identity and shifted targets. Reverse pair order and
direction, independently fit the first 128 pairs, and refit under a
fixed nonorthogonal mixing. Require length differences below 1e−6
and relative matrix drift below 1e−4 after transport and normalization.
Check projected observations commute with mixing within 1e−5 using
mismatched radii. These tolerances reflect conditioning of the
eight-coordinate lift. Require `independent_half` on formal receipts.
The short synthetic 891823 smoke reuses the full support for its
24-pair half. Tests exercise full identification on synthetic halves.

**Numerical correction · 2027-01-02.** The original x86_64 metric
replay at `66aa228` was INVALID at the quadratic relation check.
Keep that receipt separate. The follow-up computes null vectors and
singular values together with LAPACK GESVD (QR iteration). GESDD
inflated a numerical zero enough to fail the gap check on x86_64.
Both original rank thresholds and all downstream controls stand.
Use new output paths for replay.

**Mathematical check.** In square coordinates the six polynomial
features and their products span 18 distinct monomials. The two
sines, their 12 products with polynomial features and their three
pairwise products add 17 functions. Thus the 44-column design has
35 independent functions on an open domain and nine identities.
This count follows by expanding the sines into exponentials with
distinct frequencies and collecting polynomial coefficients.
A finite sample can be less informative. In a synthetic 891823
range check, tripling the state radius raised the weakest retained
singular value relative to the leading value from about 2e−9 to
2e−6 on both laws. The nine discarded values stayed below 1e−15.
This check used synthetic observations only and does not change
calibration or evaluation in either runner.

**Decision.** For each reader compare plain, Euclidean, inverse
second moment and restricted length. Store one FP64 scalar from the
decoded start. Multiply the decoded output by the stored length over
its current length. The restricted factor stores 16 FP64 numbers
(128 bytes). Verify unchanged latent paths and constant scalar carriage.
Scaling in ambient space can leave the observation surface. The original
evaluator still scores the actual corrected vector. Read
`hybrid.variants.poly5.full_rescue` and inspect the native contrast.
Report raw ambiguity even if the restricted procedure succeeds.

**Mathematical bound.** For prediction p and target y the closest
point on its nonnegative ray uses max(0, p·y / ‖p‖²), or zero for
a zero prediction. This target-aware score appears only as `oracle_ray`.
If it misses an endpoint or restart gate, no nonnegative rescaling of
those same predictions can clear that gate. It says nothing about a
change of direction, a different decoder or corrected transitions.
