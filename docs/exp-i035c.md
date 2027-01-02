# I-035c · Restart and projection audit of T1 drift

Draft for review. Freeze the [section C design and prior evidence](plan/x4r-layer1-x5-cd.md)
and [I-035o estimator](exp-i035o.md). This validation-only diagnostic leaves the
Stage 1 labels unchanged. No training, test exposure or new adoption decision.

## Inputs and exposure

Run `python -m slrn.i035c --smoke --out smoke.json` on CPU with the original
Stage 1 artifact tree. Smoke uses 891823, 16 paths and 16 single turns, all
depths, 32 bootstrap replicates. Formal mode is disabled pending review and
a source change pinning a separately reserved seed. Then substitute
`--exposure-log PATH` for `--smoke`. Claim a fresh output and append DRAWN under
the ledger lock before sampling. Retain any failure and never redraw.

Use I-035o manifest, selection, code and checkpoint checks for all eight T1
L-orth a3 fits 891701–891708. Require d=8, 16-bit state rounding, encoder
and decoder biases. Use one NumPy default RNG stream in this order

1. 512 independent uniform circle starts.
2. 512 × 64 independent B_val turns in path-major order.
3. 512 independent B_val turns for the plane, first 256 fit and last 256 check.
4. 2,000 resamples of 512 complete path indices shared across all comparisons.

Verify validation membership before and after fp32 conversion. Hash starts and
both operation arrays. Use the same panel for every model. Truth uses float64
left rotations by 2πt. Only single validation operations enter the models.

## Measurements and invalidation

Cache the fp32 matrices by step. Run both native and fp32 shadow with the same
weights and operations. Use the actual encoder, decoder and casting functions.
At every depth record full and reconstruction, and all available suffixes of
length 1 (restart), 2, 4, 8, 16 and 32 starting from encoded truth. Require exact
native latent replay at every step before the common decoder and equality when
a suffix covers the full path. Follow the plan's float64 local and numerical
defect identity. Report norms of transported sums, sums of local norms, and
decoded vector norms with bias cancelled. Require latent and decoded accounting
closure below 1e-8. Never add angular quantiles.

On these paths check analytic embedded rotations, +0.1° per step and 0.01 rad
per step of mixing into a second equally rotating plane. Require exact-plane
error, bias error in degrees and deviation of off-plane norm from sin(0.01j)
below 1e-9. Abort on control, parity, closure or finiteness failure.

Freeze the singular-vector polar plane M before looking at drift. Report held
residual, leakage, centered decoder explained fraction E on native initial and
one-step states, both singular values of the compressed map and signed polar
phase error by turn. Flag a nonpositive determinant or minimum singular value
below 1e-6. Require identifiable full rank, no flag, residual p95 ≤0.05 and
E ≥0.95 to pursue a plane explanation. Keep failures in the report.

In the shadow compare full, identity sham after every step, projected start
only, projection after each update from that start and ideal action MR(t)Mᵀ
from that start. Require sham decoded max error <1e-5. Track initialization
shift, latent and decoded norms, occupancy, both flux directions on the full
path and cumulative signed local phase. Keep the unnormalized latent.

## Reading

Show depths 0–64 and summarize 0, 1, 4, 16, 32, 64. Use median signed wrapped
degrees over nonzero predictions and median and p95 absolute degrees with
norm <1e-6 scored 180°. At d64 report baseline minus alternative p95 and paired
percentile 95% intervals. Material means ≥2° and lower bound >0. Use 5° only
as a descriptive reference. Report all fits separately.

Read reconstruction and restart before attributing drift. Use projected start
versus repeated projection for cross-plane accumulation, then repeated projection
versus ideal action for in-plane defects. Check contraction, signed phase,
initialization and precision separately. Leave mixed effects, near-zero outputs
and unreliable planes unresolved. The runner reports contrasts for review and
makes no automated causal assignment. Estimate 0.25–1 CPU-hour.
