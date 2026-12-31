# I-035e · Can a smaller generator reproduce the T2 operation network?

Draft for review. Frozen CPU extraction only. No timing, kernel, refit of model
weights, training or test exposure. Preserve all eight fits and the X5 verdict.

## Evidence and question

**Measured, [I-035o](results/i035o-2026-12-31/README.md).** All eight T2 fits
met the representation criterion. Generator linearity residuals were
0.0021–0.0026. I-035o already estimated three coefficients, a common bracket
scale and a conjugating basis. Here the new test actually replaces the operation
network during held-out rollouts. A good fit to single matrices may still drift.
This follows [R-005](research/ideas/r-005.md) and [S-027](research/sources/s-027.md).
I-009 and I-015 motivate real-matrix controls. No closed lane sweep is reopened.

**Reported prior art.** [Dehmamy et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/148148d62be67e0916a833931bd32b26-Paper.pdf)
learn infinitesimal symmetries with Lie algebra convolutions.
[Yang et al., LieGAN](https://proceedings.mlr.press/v202/yang23n.html) use
adversarial training to discover continuous symmetries. Here the trained
model exposes its skew matrices directly. Calibration is a post-hoc measurement
of their span, closure and predictive fidelity. The Rodrigues and quaternion
exponential formulas are standard [Solà, 2017](https://arxiv.org/abs/1711.02508).
The empirical question concerns this model's agreement with the algebra.

## Inputs and exposure

Use `python -m slrn.i035e --smoke --out smoke.json` with the Stage 1 artifacts.
Smoke uses 891823 and n=16, for controls only. Before a formal run, review the
draft, reserve a distinct seed and pin it in source. Then replace `--smoke` with
`--exposure-log PATH`. The runner verifies I-035o manifest, code, selection
and file pins and loads all eight deciding T2_SU2 L-orth a1 fits, 891701–891708,
d=4 with fp32 state, encoder and decoder biases. Require a new report, append
DRAWN under lock before sampling and preserve any failure. No redraw.

Use a single NumPy default RNG and n=512 formally. In order sample 4n independent
V_val calibration operations, n held-out V_val singles, n Haar starts and n×64
independent V_val operations in path-major order. Verify membership at original
and fp32 precision. Reject calibration overlap with any held operation by exact
fp32 vector bytes. Record separate calibration and evaluation fingerprints.
No identity, inverse, composite or test input is fed to the network. All models
see identical rows. Truth composes original unrounded operations on the left.
Estimate under one CPU-hour, to be checked by smoke.

## Calibration only

1. Use the native fp32 MLP and skew assembly. Analyze A in float64 using the
   fp32 input coordinates. Flatten each matrix into 16 entries. Take the top
   three right singular vectors without centering, since a Lie algebra includes
   zero. Record the spectrum, directions, energy and held projection residual.
   A gap σ₃−σ₄ ≤ 1e-6 σ₁ leaves the span unresolved. Signs and rotations within
   tied subspaces are arbitrary.
2. Fit Â(v) = Σ vᵢGᵢ by unregularized least squares through zero. Require full
   input rank. Store the 3×6 strict upper triangles in row-major order and
   reconstruct by antisymmetry. Fit an affine diagnostic separately. Never
   choose between maps on evaluation rows.
3. For each of the principal and fitted bases solve [Gᵢ,Gⱼ] = Σ cᵢⱼₖGₖ + ε
   by Frobenius least squares for cyclic pairs 12, 23, 31. Report constants,
   closure residual and deviation from the unit-scale cyclic relation. The
   last comparison depends on coordinates. With relative rank cutoff 1e-8,
   suppress constants on rank failure. Small closure alone can describe a
   commuting algebra.
4. Fit orthogonal M with the [I-035o](exp-i035o.md) singular-vector polar
   estimator using native Q and Hamilton left multiplication. Retain det M
   and degeneracy diagnostics. Allow the usual right-action gauge freedom.
   Require rank three in the fitted basis, unique principal span and no
   rank or identifiability failure of M to interpret the compact-map screen.

## Held diagnostics and controls

**Mathematical guarantees.** In oriented (w,x,y,z) coordinates the three
left pure quaternion matrices span the self-dual ideal and right matrices
span the anti-self-dual ideal. Each basis matrix has squared Frobenius norm
four. Project by inner product divided by four. A reflection exchanges ideals.
Report both raw energy fractions and the residual outside the left ideal in
MᵀAM. Compare its left projection with L(v)/2. Report held linear, affine,
principal, quadratic and matrix errors separately. Relative RMS is the ratio
of pooled Frobenius norms, undefined at denominator ≤1e-12. Include absolute
median, p95 and maximum.

For r² = −tr(A²)/4, if A² = −r²I then exp(A) = cos(r)I + sin(r)/r A by
the power series, with the coefficient one at zero. Measure failure of this
identity and the actual single-factor approximation error. Each ideal alone
satisfies the identity and the two commute. Multiplying their exponentials
therefore gives the full exponential even when the shortcut fails.

Require decomposition and commutator errors <1e-9. A reflected planted action
must recover the opposite raw ideal (share >0.999999) and aligned residual,
linearity, cyclic bracket and conjugated action errors <1e-8. Add a commuting
second component of scale 0.25 to the reflected generator. Require maximum
structured error <1e-10 versus double matrix exp and shortcut error >0.01.
Require exact native state replay, finite predictions and independent left
matrix product agreement with quaternion truth <1e-10. Abort on failure.

## Three levels and reading

Use the native fp32 state, initialization and decoder. Evaluate analytic
matrices in float64 and cast them to fp32 before the same batched matvec.
Report depths 1, 16 and 64 separately for every model.

- **Faithful reproduction.** Keep the MLP and exponentiate both commuting
  factors. Require held maximum Frobenius error ≤1e-4 versus native exp.
- **Smaller operator.** Replace the MLP with the 18 calibrated scalars.
  Exponentiate both factors. Require an identified fit and held relative
  generator RMS ≤0.01. Count coefficients separately from the MLP parameters.
- **Known law, reference only.** Evaluate M L(lift(v)) Mᵀ through the learned
  interfaces. Also report direct exact products without learned interfaces.
  Neither is evidence that the smaller learned map reproduces the MLP.

For each replacement report truth and native-discrepancy p95 in signed SU(2)
and unsigned SO(3), maximum decoded vector difference and zero counts. Use
EC7's 180° zero penalty. For either screen require at every depth and view
no new zero, native discrepancy ≤0.1°, truth regression ≤0.1° and no loss of
an already met 10° bar. Require all eight seeds for a general follow-up.
Record misses without recalibration. Report mixed
results separately. These are prospective diagnostic thresholds. No speed or
deployment claim follows, and D needs its own validation and review.
