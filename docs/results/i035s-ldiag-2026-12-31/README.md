# I-035s-L: frozen CPU diagnostic of L-bil-n_a1 and R_a1, 2026-12-31

Code `slrn/i035s_ldiag.py` at `5ce0022` (cleared at `15dfdf6`, #6847; `5ce0022` adds only the requested filter of undefined
fits from the rotation-angle summary and a regression test). One CPU call, 3 s, panel seed 891811 drawn once (reserved, then
logged DRAWN under a ledger lock before the draw). No training. Inputs: the four published I-035s checkpoints of L-bil-n_a1 and
R_a1 (seeds 891775/891776, `a66caed`), bound to the published manifest (sha256 `a9d11587...`), spec and code hashes and every
cell identity before the draw. V_val operations plus derived hg inputs only; strata kept separate. File: `ldiag.json`
(sha256 `a641b253...`; draw fingerprints, source and manifest hashes inside). Signed SU(2) shown, p95 unless stated.

## F: decoded left-quaternion fit per operation (256 fit starts, 256 disjoint test starts, 128 operations per stratum)

| cell | stratum | held-out fit residual | actual vs truth | fitted factor vs truth p50 / p95 | rotation-angle err p50 / p95 | axis err p95 |
|---|---|---|---|---|---|---|
| L-bil-n 75 | val_single | 0.75 | 2.16 | 0.80 / 2.09 | 1.21 / 4.08 | 1.90 |
| L-bil-n 75 | main_hg | 1.00 | 3.91 | 0.96 / 3.76 | 1.64 / 5.99 | 2.80 |
| L-bil-n 75 | same_axis_hg | 0.98 | 10.53 | 1.40 / 10.50 | 1.97 / 20.99 | 7.23 |
| L-bil-n 75 | neg_inverse_hg | 1.63 | 10.19 | 9.59 / 9.59 | 19.18 / 19.18 | masked (128) |
| L-bil-n 76 | val_single | 0.83 | 2.53 | 0.85 / 2.44 | 1.43 / 4.51 | 2.51 |
| L-bil-n 76 | main_hg | 1.06 | 4.05 | 1.08 / 3.75 | 1.78 / 7.20 | 4.50 |
| L-bil-n 76 | same_axis_hg | 1.13 | 10.41 | 1.45 / 10.32 | 2.48 / 20.63 | 6.79 |
| L-bil-n 76 | neg_inverse_hg | 1.09 | 8.59 | 8.12 / 8.12 | 16.23 / 16.23 | masked (128) |
| R 75 / 76 | all strata | 0.00 / 0.00 | <= 1.28 / 1.25 | <= 0.36 / 1.28 | <= 0.50 / 2.15 | <= 1.29 |

No undefined fits; no zero-norm outputs. Fitted-factor error vs operation angle |v| (L-bil-n, p50 per bin): 0.3-2.0 deg
for |v| < 1.75 pi in every stratum, 2.8-4.2 deg at [1.75, 1.91) pi, 8.1-10.0 deg at >= 1.91 pi (same_axis_hg n = 22,
neg_inverse_hg n = 128, where hg = -1). Sampled val_single operations do not reach 1.91 pi on this panel. R stays at or
below 0.8 deg in every bin.

## W: L-bil-n weights (hidden basis is arbitrary)

Bias norm 2.1e-4 / 1.4e-4; pre-normalisation norm 0.30-0.65, no clamp hits on either sign; antipodal break 0 through
`step_state` and end to end for every arm and stratum. W(v) itself is anisotropic (sigma1/sigma4 p50 1.41-1.52, 1.09-1.12 on
neg_inverse_hg), as are init_enc and dec (sigma1/sigma4 1.31-1.34). The decoded-frame linear approximation
Q(v) = dec_W W(v) init_W (omits biases and normalisation) has sigma1/sigma4 1.01-1.05 and relative distance to the
left-quaternion subspace p95 <= 0.02 in every stratum.

## C: composition from independently fitted factors (per sample on the test starts)

| cell | pair | predicted law err p50 / p95 | actual law err p50 / p95 | abs(actual - predicted) p95 | actual seq vs truth | actual direct (hg) vs truth |
|---|---|---|---|---|---|---|
| L-bil-n 75 | main | 2.05 / 4.64 | 2.08 / 5.19 | 0.79 | 3.68 | 3.91 |
| L-bil-n 75 | same_axis | 2.95 / 12.73 | 3.02 / 12.52 | 0.82 | 4.30 | 10.53 |
| L-bil-n 75 | neg_inverse | 9.53 / 11.76 | 9.59 / 12.01 | 0.95 | 3.54 | 10.19 |
| L-bil-n 76 | main | 2.01 / 4.66 | 2.08 / 4.90 | 0.89 | 3.70 | 4.05 |
| L-bil-n 76 | same_axis | 3.21 / 12.71 | 3.33 / 12.64 | 0.92 | 4.74 | 10.41 |
| L-bil-n 76 | neg_inverse | 8.04 / 10.86 | 8.14 / 10.86 | 0.88 | 4.32 | 8.59 |
| R 75 / 76 | all | <= 0.51 / 1.61 | <= 0.51 / 1.61 | 0.00 | <= 1.34 | <= 1.28 |

Decode/unit/re-encode between the two steps moves the L-bil-n sequential output by 0.07-0.08 deg p95 (R 0.00); its error
vs truth stays at 3.55-4.75 deg.
Observed same_axis angles (signed SU(2) norm / pi, p50): g 0.94, h 0.40, hg 1.32.

## D: drift (512 sequences x 18 val operations), full / one-step restart p95

L-bil-n 75: step 1 2.21 / 2.21, step 2 3.44 / 2.14, step 6 5.86 / 2.18, step 18 9.44 / 2.20. L-bil-n 76: 2.66 / 2.66,
3.82 / 2.39, 6.70 / 2.62, 10.26 / 2.45. R: 0.63-0.70 at step 1, 2.33-2.38 / 0.62-0.63 at step 18. Marginal per-step
summaries only; no within-trajectory association is inferred.

## Reading (descriptive; selects the next intervention only)

- On this panel the L-bil-n decoded map is close to an exact left product for every operation (held-out residual about 1 deg,
  Q(v) within 2 % of the left-quaternion subspace, no clamp hits, negligible bias, exact antipodal symmetry). Normalisation,
  bias and non-orthogonality are not where its error sits.
- Its error is in the operation-to-rotation map, mainly the rotation angle, and it grows with |v|: about 1 deg below
  1.75 pi, 8-10 deg at |v| >= 1.91 pi. The derived controls feed hg inputs in that range (neg_inverse hg = -1 at 2 pi; 22 of
  128 same_axis hg), which the sampled val operations on this panel do not reach.
- Predicted law error from independently fitted single-operation factors matches the actual law error per sample to within
  1 deg p95 in every pair stratum, so the composition failure is accounted for by single-operation factor errors on this panel,
  with no measurable extra interaction term. The large same_axis / neg_inverse law errors come from the direct hg step
  (8.6-10.5 deg) rather than the two-step sequence (3.5-4.7 deg).
- Full-rollout error grows while one-step restarts stay at 2.1-2.7 deg, consistent with per-step factor errors accumulating.
- Candidate next intervention (not run, needs its own registration): operation-encoder coverage near |v| = 2 pi, for example the
  training operation range or the operation input parametrisation, rather than normalisation or the bilinear form. These are
  four frozen checkpoints on one panel; they do not show why training reached these maps or that such a change would fix them.
