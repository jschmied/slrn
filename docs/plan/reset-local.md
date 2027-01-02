# Follow-ups to I-047 · Local errors and a blind observation metric

**Prepared · 2027-01-02.** [R-033](../research/ideas/r-033.md)
· [R-030](../research/ideas/r-030.md) · [S-030](../research/sources/s-030.md).
These engineering checks address two distinct limits from
[I-047](../results/i047-2027-01-02/README.md). The square-sensor hybrid
passed fresh polynomial readout on all 20 evaluation panels but missed
every last-step restart gate. The hiddenD hybrid passed with the true
sensor and one radius scalar. No new task family, seed, held data,
J1 replay, active learner or AS-2 through AS-4 run.

## Common contract

Keep the [I-047 replay helper](../../slrn/reset_replay.py) unchanged.
It checks both original uncompressed [I-042](../results/i042-2027-01-02/README.md)
and [I-045](../results/i045-2027-01-02/README.md) receipts and their
source and environment pins. Recreate open 891871 weights exactly.
Require matching input, prefix and final hashes, native panel scores
and degree-five direct summaries before comparison. Use the same
training predecessors and existing evaluation paths. Hybrid is primary,
Adam a contrast. No model selection, target-informed fitting or new
exposure. The previous I-047 outputs are audit comparators only.

Use fresh paths. Each formal command runs in the original environment
with a single CPU core, 4 GiB MemoryMax and 900 s outer wall cap.
The local runner uses 2,400 gradient evaluations for replay, four
decoder fits and four linear action refits. The metric runner uses
1,200 replay evaluations, two decoder fits and tiny three-column
SVDs. Include all controls and evaluation within each cap.

```sh
python -m slrn.reset_local --smoke --out local-smoke.json
python -m slrn.reset_metric --smoke --out metric-smoke.json
python -m slrn.reset_local --ladder "$I042_JSON" --opt "$I045_JSON" --out local.json
python -m slrn.reset_metric --ladder "$I042_JSON" --opt "$I045_JSON" --out metric.json
```

Smoke uses synthetic 891823. Require complete DIAGNOSTIC, exit zero
and matching pins. A failed control, unidentifiable metric, replay
drift or incomplete output precludes the affected claim. No redraw.

## 1. Which part of the one-step error crosses the gate?

[reset_local](../../slrn/reset_local.py) evaluates the final transition
on every original panel and separately all 256 calibration transitions.
For observed predecessor x, action a and true observation y, let
z = E(y) and δ = F(E(x),a) − z. Use the frozen polynomial reader D′.
In observation units divided by the calibration RMS radius, decompose
the restart residual into three vectors.

1. Fresh reconstruction error D′(z) − y.
2. First-order transport through the reader, J(z)δ.
3. The remaining nonlinear change D′(z+δ) − D′(z) − J(z)δ.

**Mathematical identity.** The sum is D′(F(E(x),a)) − y.
Along this line the reader is a polynomial of degree at most five.
The centered derivative using offsets ±1, ±2, ±3 and positive-side
weights (45, −9, 1)/60 is exact in real arithmetic. Check it again
at half spacing. The mean Gram matrix in the order above includes
all cross terms. Its entries sum to mean squared error. The diagonal
alone misses cancellation and reinforcement. Verify vector and energy
closure. Compute scores with the original norm-then-scale convention.

**Decision.** Read `comparisons.<panel>.learned` separately for squareD
and squareC. Confirm I-047 fresh and restart counts first. For rows
passing fresh and failing restart, count how many already miss with
the fresh error plus tangent (`linear_already_misses`) and how many
first miss with the remainder (`remainder_crossings`). Also count how
often the decoded change alone exceeds .005. Inspect code error and
decoded changes, including outside angles separately. A dominant
tangent contribution is consistent with sensitivity to a local update.
This decomposition alone cannot distinguish encoder distortion from
a poor transition fit. Treat rows as paired, with overlapping starts.

**Controlled refit.** Replace only F by the original ladder's bilinear
least-squares fit on augmented frozen codes crossed with observed
actions. Targets are encoded next observations from calibration.
Use exactly the same E, D′, actions and final predecessors. Compare
per-row differences, changed hit counts and the unchanged full rollout
evaluator. Require all evaluation restart panels of a law to reach
≥95% within .005 for a local recovery claim. Claim a full recovery only
on `refit_rollout.pass`. A miss leaves richer transition classes open.
A refit improvement establishes sensitivity to the operator choice.

## 2. Can calibration pairs supply the missing radius?

[reset_metric](../../slrn/reset_metric.py) tests hiddenD. The primary
comparison is plain versus estimated with the native hybrid decoder.
Cross the same interventions with the polynomial reader and Adam.
The only added per-trajectory state is one FP64 scalar. Each 2 × 2 FP64 matrix stores four entries (32 bytes),
three distinct coefficients with scale fixed. Charge it as a static parameter and include fitting time.

**Observation-only fit.** Copy the 256 adjacent row pairs (x,y) from
calibration observations. Solve the homogeneous system with rows
φ(x) − φ(y), where φ(x) = (x₁², 2x₁x₂, x₂²). The right null vector
defines a symmetric matrix M. Require a single null direction and
positive definiteness after scaling to trace two. Require leading
singular value above 1e−12, second above 1e−8 times the first, third
at most 1e−10 times the first, minimum eigenvalue ≥1e−8 and maximum
absolute radius discrepancy ≤1e−9. Refuse on failure.

**Mathematical guarantee.** For an origin-preserving invertible linear
sensor and norm-preserving true dynamics, a positive invariant form
exists. Rank two determines it up to scale on the paired data. Scale
cancels when rescaling a vector by the ratio of two metric lengths.
This argument assumes noiseless pairs and the stated chart class.

**Frame boundary and controls.**

- Fit from the paired observations alone. The fitter receives no
  renderer, states, action labels, evaluation arrays, prior scores or
  frame. Freeze the model variants before evaluation. The evaluator
  alone uses the known sensor for the original task metrics.
- Reverse pair order and direction and separately use the first half.
  Require the same normalized metric within 1e−10. Apply a fixed
  nonorthogonal change of observation basis and transport the metric
  back. Check the same tolerance and that rescaling commutes with the
  change within 1e−9 on deliberately mismatched radii. Refuse identity
  pairs and cyclically shifted targets. Tests also cover indefinite
  forms, insufficient rank and inference after removing fit data.
- Carry the metric length of the **decoded start**, matching I-047.
  Multiply each decoded observation by the stored length divided by
  its current metric length. No corrected output feeds the transition.
  Check bitwise equality of latent paths and constant scalar carriage.
  Use identity and inverse uncentered training second moment as two
  comparison metrics with the same scalar budget.

**Decision.** Require `cells.hiddenD.hybrid.variants.native.full_rescue`,
all controls, and recovery of the original repeated endpoint and
repeated/d64 radius failures without a new failed gate. Check the
native, polynomial and Adam controls separately against I-047. If a
simpler metric also succeeds, the fitted form is sufficient but its
necessity remains open. Any success is scoped to the open linear frame,
fixed original fits and known quadratic invariant family. It supplies
no general claim of blind representation discovery or transfer.
