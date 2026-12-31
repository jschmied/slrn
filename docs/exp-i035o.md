# I-035o · Frozen audit of the X5 Stage 1 L-orth checkpoints

**Frozen CPU diagnostic, no training.** Owner steering 2026-12-31 ("SLRN Research Steering — X4-R and X5 L-orth", P2 Stage A;
GB10 ledger GO.md). Scope cleared #6894, #6899. Atlas: R-005, I-035, I-035s, I-035s-L. The I-035 Stage 1 verdicts (V1 and V2
inconclusive) stand; nothing here changes a status or verdict.

## Question

Did L-orth learn a representation of the operation group (up to a change of basis), or does it approximate the sampled
trajectories? "Consistency is not correctness": every law check is also scored against ground truth, and collapse is tested.

## Inputs (pinned before the panel draw)

The 16 Stage 1 deciding L-orth checkpoints (runner `1326e94`, seeds 891701-891708): `C_mid_T2_SU2_L-orth_*` (val_selected
a1: d = 4, h_op = 64, fp32, lr 3e-3) and `C_mid_T1_SO2_L-orth_*` (a3: d = 8, state_bits 16, i.e. fp16 STE state, lr 3e-3),
plus the 16 Stage 1 R checkpoints of the same seeds as controls. Before 891821 is drawn, `slrn/i035o.py` pins every
checkpoint's sha256, spec and selection to the published Stage 1 manifests (`docs/results/ec7-x5-stage1-2026-12-31/
manifest-t2su2.json` sha 45e6cc3a..., `manifest-t1so2.json` sha dbb46c86...) and `cont_C_mid_*.json`, and refuses on any
mismatch. Checkpoints are reloaded through the same validation as `ec7_run._load_and_check_ckpt`, but built with the explicit
init seed 891823 (weights are overwritten by the load; never the hard-coded 891701). Every check runs the real `init_enc`,
`step_state` and `dec` path including biases and, for T1, the fp16 cast at init and every step; a T1 fp32 shadow (same
weights, no cast) is reported separately. R has no continuous init_enc/dec or linear generator: it enters the decoded-truth,
law and collapse checks only.

Panel 891821 draws V_val operations (`sample_t2_ops(rng, "val")`, `sample_t1_ops(rng, "val")`) and derived probes from
`default_rng([891821, tag])` with fixed tags single 1, main 2, identity 3, inverse 4, neg_inverse 5, order_sensitive 6,
same_axis 7, triple 8, starts 9, d64 10, axes 11, pairs 12; no V_test sampling. Smoke and tests use 891823. Sizes per
checkpoint: T2 val_single n = 512 (fit half = rows 0-255, held-out half = rows 256-511, by draw order), and n = 512 pairs or
triples per held-out family: main (h, g), same_axis, neg_inverse (g, h = -g^-1: hg = -1 in SU(2)), order_sensitive, inverse
(h, h^-1), identity; T1 n = 512 turns from the val bands with the same halves; start states n = 256 per checkpoint, reused in fixed order
(row j uses start j mod 256) so every one of the 512 rows of a family is scored. p95 is `np.quantile(x, 0.95)` (linear) over
rows. For the intertwiner and plane families one statistic per row: the maximum of the g, h and composite residuals (so a
composite failure is not diluted); n is the row count and the per-component p95 values are reported beside it. A family or bin with fewer than 32 items is reported with its n and
read as unsupported. No threshold below was tuned on 891821.

## Normalisations (fixed)

- SU(2) law residuals in the 4-dim real representation: r = ||X - Y||_F / 2 per item (for pure left-quaternion factors
  r = 0.05 is a 2.865 deg signed SU(2) error); T1 plane residuals: ||X - Y||_F / sqrt(2) (same angle meaning per plane).
- Generator linearity: fit G_1..3 by least squares A(v) ~ sum v_i G_i on the fit half; held-out pooled residual
  sqrt(sum_i ||A(v_i) - sum_k v_ik G_k||_F^2 / sum_i max(||A(v_i)||_F^2, 1e-8)).
- Brackets: one fitted scale c; residual sqrt(sum_{ij} ||[G_i, G_j] - c eps_ijk G_k||_F^2 / sum_{ij} max(||[G_i, G_j]||_F^2,
  1e-8)); ||c| - 1| (and |c - 1|, which shows a sign flip) and the generator scale ||G_i||_F (1 for the exact left-quaternion generators G_i = L(e_i) / 2) reported
  beside it. A(0) reported as ||A(0)||_F. Singular values of the G span are descriptive only.
- Orthogonality, det(Q) and pre-decode distance preservation follow from exp(skew) and are reported only as rounding checks.

## Intertwiner solver (fixed, deterministic, fit half only)

T2: minimise sum_i ||Q(v_i) M - M L(lift(v_i))||_F^2 over M in O(4) (reflections allowed, which also covers su(2)_R).
Solution: stack K = [I kron Q_i - L_i^T kron I] over the fit half, take the right singular vector of the smallest singular
value, reshape column-major to 4 x 4, project to O(4) by the polar factor of its SVD. If the two smallest singular values
differ by at most 1e-6 times the largest singular value (a degenerate commutant, expected for an exact representation since right-quaternion multiples
also intertwine), every unit vector in that space is an equally good M: the first is used and the degeneracy is reported.
Tie rule: the fit-half objective only. The generic null dimension of an exact representation is 4 (T2, right-quaternion
multiples) and 2 (T1, aI + bJ); a larger null space (`nonidentifiable`, e.g. several equivalent frequency-1 planes) makes
T1 decoder use non-identifiable and the T1 operator label UNRESOLVED. A pre-polar matrix with singular-value ratio below 1e-6
(`rank_deficient`) has no well-defined polar factor: T2 is then labelled OPERATOR_MISS only if the Hoffman-Wielandt
spectral lower bound (best eigenvalue matching of Q_i and L_i, valid for every orthogonal M) already exceeds 0.05 at p95
on the held-out val_single half, otherwise UNRESOLVED; T1 is UNRESOLVED. T1: the same with an orthonormal 8 x 2 M and L_i replaced by R(2 pi t_i). Solver
recovery is a unit test on known conjugated operators (random orthogonal M, with and without reflection, plus a rank-
degenerate case and an exact oracle); a solver that fails its unit test blocks the run.

## T2_SU2 measurements (per checkpoint)

Generators (above); the canonical so(4) = su(2)_L + su(2)_R split of M^T A(v) M (fraction of norm in each part); held-out
intertwiner residual Q(v) M - M L(lift(v)) per family with the SU(2) sign retained; several axes to -1 (descriptive, not gated): for 8 fixed unit
axes u_k, Q(2 pi u_k) against -I and against each other (max and pairwise spread, no canonical log). Operator group law
with composites encoded separately as inputs: |Q(hg) - Q(h) Q(g)| and |Q(hg) Q(f) - Q(h) Q(gf)| (rebracketing three
matrices alone is automatic and not reported as evidence), each beside the decoded truth error of the same items. Rare
|v| >= 6 rad items (val_single and the composites of every pair family) counted and reported separately; axis-dependent quantities suppressed where |cos(|v|/2)| > 0.999.
Decoded: d = 0 reconstruction, one-step and composite truth error per held-out family, the triple family as [f, hg] and
[gf, h] against hgf acting on the same starts (both gated), zero-vector rate, finiteness; d64:
truth error at steps 1, 4, 16, 64, one-step restart vs full rollout, and matched start pairs under identical op suffixes
(p95 absolute error of the decoded pair distance against the true pair distance, with a zero output counted as a
180 deg error; collapse shows as pair distance -> 0).
Descriptive: singular values of the generator span, det(Q) range, and pre-decode pair drift
|s_a(t) - s_b(t)| / |s_a(0) - s_b(0)| - 1 at steps 1, 4, 16, 64.

## T1_SO2 measurements (per checkpoint; inputs are turns t)

Shared invariant plane M (8 x 2) from the solver above; held-out plane residual; decoder use of the plane: on the pooled
init and one-step states of the held-out turns
s with decoder y = W s + b and P = M M^T, decoder use E = 1 - sum ||W (I - P)(s - s_bar)||^2 / sum ||W (s - s_bar)||^2
(centred, so the bias counts once; E can be negative; a zero denominator is UNRESOLVED); geometric leakage
||(I - P) Q(t) M||_F / sqrt(2) reported separately; the T1 operator law (full 8 x 8 with ||.||_F / sqrt(8), and restricted to the plane) is
descriptive; the other conjugate pairs of A(t) and their frequencies described
separately; fp16 path vs fp32 shadow drift through 64 steps. Inputs cover only the disconnected val bands, so a full-winding
claim is marked unresolved.

## Controls

Exact SU(2) oracle (Q = L, M = I, exact decoder) and an exact SO(2) plane must pass every check. Identity map (Q = I) must
pass the internal operator laws (Q(hg) = Q(h) Q(g) holds trivially) and fail the intertwiner and every nontrivial decoded-truth
check. Negated exact decoder must pass every operator check, preserve decoded pair distances, and fail every absolute
decoded-truth check (180 deg). R checkpoints for decoded truth, law and collapse. The four constructed controls run on the same panel with
their metrics and pass flags saved. Control expectations are checked per entry (d0, val_single, each family's seq and
comp, the triple): exact controls correct on every entry; negated decoder near 180 deg on every entry (p95 >= 179) with
preserved pair distances; identity map correct on the identity-valued entries (d0, inverse) and failing every other entry,
laws holding, intertwiner failing. All four records must be present and pass; otherwise every label, note and console
verdict is suppressed and only raw metrics are written. Before the ledger
lock, a solver self-test on known conjugated operators (smoke stream) must pass or nothing is drawn.

## Pre-locked per-seed reading (two separate parts, both reported)

**Operator part.** Insufficient evidence comes first: a missing required family (exact key sets: intertwiner val_single +
the six pair families; law the six + assoc_triple; T1 plane val_single + main, identity, inverse), n < 32, a non-finite value
or solver failure gives UNRESOLVED before any threshold or the rank fallback. Non-finite evidence is written as null with its
path listed. Then OPERATOR_MATCH if held-out intertwiner residual p95 <= 0.05 in every supported held-out family, held-out
linearity <= 0.05, bracket residual <= 0.05, and operator law residual p95 <= 0.05 on every supported family;
OPERATOR_MISS if any of these exceeds its bound; UNRESOLVED if the solver unit test fails, a required family is unsupported
or a quantity is non-finite. T1: PLANE_MATCH if the plane residual p95 <= 0.05 (sqrt(2) normalisation) in every gated family
(held-out val_single, main g + h, identity, inverse; each item's g, h and composite) and E >= 0.95; PLANE_MISS otherwise; UNRESOLVED as above.

**Decoded part** (anchored to TASK_CEILING_DEG). DECODED_CORRECT if finite, zero-vector rate 0, and decoded truth p95 <= 10 deg
(SU(2)) / <= 5 deg (SO(2)) at d = 0 and in every supported held-out one-step and composite family; DECODED_MISS otherwise.
d64 truth and pair-distance error are reported beside it, not part of the label.

**Combined.** REPRESENTATION_EVIDENCE only for OPERATOR_MATCH + DECODED_CORRECT (T1: PLANE_MATCH + DECODED_CORRECT). A seed
whose Stage 1 V2 composition passed but whose operator part is OPERATOR_MISS is reported as "V2 pass / intertwiner threshold
missed" if the intertwiner (T1: plane) itself failed, else "V2 pass / operator threshold missed", with no inference that
no other representation exists. Seed counts per label; no pooled verdict, no change to I-035.
The recommendation on L-orth as the SLRN latent core is a separate note that cites these counts and the steering criteria
(parameter bytes, state bytes, compute).

## Operation

Code `slrn/i035o.py` + tests on 891823, reviewed before the single CPU draw of 891821 (exposure ledger lock as in I-035s-L).
Results in `docs/results/i035o-<date>/`. On merge, I-035o is linked from `ideas/r-005.md`.
