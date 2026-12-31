# I-035o · Frozen audit of the X5 Stage 1 L-orth checkpoints

**Frozen CPU diagnostic, no training.** Owner steering 2026-12-31 ("SLRN Research Steering — X4-R and X5 L-orth", P2 Stage A;
GB10 ledger GO.md). Scope cleared #6894, #6899. Atlas: R-005, I-035, I-035s, I-035s-L. The I-035 Stage 1 verdicts (V1 and V2
inconclusive) stand; nothing here changes a status or verdict.

## Question

Did L-orth learn a representation of the operation group (up to a change of basis), or does it approximate the sampled
trajectories? "Consistency is not correctness": every law check is also scored against ground truth, and collapse is tested.

## Inputs (pinned before the panel draw)

The 16 Stage 1 deciding checkpoints (runner `1326e94`, seeds 891701-891708): `C_mid_T2_SU2_L-orth_*` (val_selected a1:
d = 4, fp32, lr 3e-3) and `C_mid_T1_SO2_L-orth_*` (a3: d = 8, state_bits 16, i.e. fp16 STE state, lr 3e-3), bound to the
Stage 1 manifests (`docs/results/ec7-x5-stage1-2026-12-31/manifest-t2su2.json`, `manifest-t1so2.json`), the
`cont_C_mid_*.json` selections and code hashes, and reloaded with `ec7_run._load_and_check_ckpt`. Reference controls: the
Stage 1 R checkpoints of the same seeds and an identity map (Q = I). Panel seed 891821 (V_val operations and derived probes
only, tagged; no V_test sampling); smoke / tests 891823. Every check uses the real `init_enc`, `step_state` and `dec` path
including biases and, for T1, the fp16 cast at init and every step; a T1 fp32 shadow is reported separately.

## T2_SU2 measurements (per checkpoint)

- **Generators.** A(v) = skew(op_enc(v)) and Q(v) = exp(A(v)). A(0); generator scale; held-out linearity of v -> A(v)
  (least-squares G_1..3 on the fit half, relative residual on the held-out half); bracket closure [G_i, G_j] vs
  c eps_ijk G_k (one fitted scale c, relative residual); noncollapse (smallest singular value of the G span). Orthogonality and
  det of Q follow from exp(skew) and are reported only as rounding checks.
- **Intertwiner.** One orthogonal 4 x 4 M per checkpoint (reflections allowed) fitted by Procrustes on the fit half of
  val_single operations; held-out on whole families (remaining val_single, main hg, same_axis hg, neg_inverse hg = -1,
  order_sensitive hg, inverse hg = identity): relative residual |Q(v) M - M L(lift(v))|_F / 2 with the SU(2) sign retained,
  and the decoded truth error of the full path. Multiple axes mapping to -1 (|v| = 2 pi along several directions) are tested
  for a common image. Rare |v| >= 6 rad support is counted and reported with its n; axis errors near +-1 suppressed.
- **Group law in the operator.** |Q(hg) - Q(h) Q(g)| and |Q(hg) Q(f) - Q(h) Q(gf)| with hg, gf encoded as separate composite
  inputs (rebracketing three matrices alone is automatic and is not reported as evidence), each beside the truth error of the
  decoded output.
- **Trajectories.** d = 0 decoding; one-step restart vs full rollout through 64 steps; across-start decoded spread vs truth
  through 64 steps (collapse test); pre-decode distance preservation reported as a rounding check.

## T1_SO2 measurements (per checkpoint; inputs are turns t)

A shared invariant plane: orthonormal 8 x 2 M with Q(t) M ~ M R(2 pi t) (fit / held-out halves), its residual, the decoder's
use of the plane (fraction of decoded variance explained) and leakage into the orthogonal complement; other harmonics of A(t)
characterised separately; fp16 state drift vs the fp32 shadow through 64 steps. A full-winding claim needs coverage beyond
the disconnected validation bands and is marked unresolved where it lacks it.

## Pre-locked per-seed reading

T2 **REPRESENTATION_EVIDENCE** if all hold on that seed: intertwiner held-out residual p95 <= 0.05 in every held-out family;
generator linearity and bracket residuals <= 0.05; operator group-law residual p95 <= 0.05 on held-out families; across-start
decoded spread at step 64 within 5 deg of truth (no collapse). **TRAJECTORY_FIT** if the intertwiner fails on any family
while Stage 1 V2 composition passed for that seed. Otherwise **UNRESOLVED**. T1 **PLANE_EVIDENCE** if the plane residual p95
<= 0.05 and the plane explains >= 0.95 of decoded variance; otherwise UNRESOLVED (winding separately). Counts of seeds per
label are reported; no pooled verdict, no change to I-035. The recommendation on L-orth as the SLRN latent core is a separate,
reasoned note that cites these counts and the steering criteria (parameter bytes, state bytes, compute).

## Operation

Code `slrn/i035o.py` + tests on 891823, reviewed before the single CPU draw of 891821 (exposure ledger lock as in I-035s-L).
Results in `docs/results/i035o-<date>/`.
