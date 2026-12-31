# I-035o: frozen audit of the X5 Stage 1 L-orth checkpoints, 2026-12-31

Registration: [docs/exp-i035o.md](../../exp-i035o.md). Runner `slrn/i035o.py` at `f4c9eb4`, GB10 CPU, single draw of panel 891821
at 10:47 (V_val operations and tagged derived probes; no V_test). Inputs: the 16 Stage 1 L-orth and 16 R deciding checkpoints,
seeds 891701-891708, each pinned by sha256 to the published Stage 1 manifests before the draw. `audit.json` is the full report;
`SHA256SUMS` binds it. No I-035 status or verdict changes.

**Controls.** All four controls pass every per-entry expectation on this panel: exact T2, identity map, negated decoder and exact
T1 (fp16). The solver self-test passes. No non-finite fields.

## Per-seed labels (pre-locked)

| task | REPRESENTATION_EVIDENCE | PLANE_MISS / DECODED_CORRECT | other |
|---|---|---|---|
| T2_SU2 (a1, d = 4, fp32) | 8 / 8 | - | - |
| T1_SO2 (a3, d = 8, fp16 state) | 6 / 8 | 2 / 8 (891703, 891704) | - |

## T2_SU2: L-orth carries a conjugated SU(2) left action

Ranges over the 8 seeds:
- held-out intertwiner p95 (worst family, per-row max over g, h, composite): 0.008-0.014 (the bar is 0.05, i.e. 2.9 deg);
- operator law p95, including associativity with separately encoded composites: 0.011-0.017;
- generator linearity: 0.0021-0.0026; bracket residual: 0.0008-0.0018;
- bracket scale c: 0.9997-1.0003; generator norms about 1, as for the exact L(e_i)/2;
- su(2)_L share of M^T A M: 1.0000 on every seed (det M is -1 on 4 seeds and +1 on 4; the reflection changes the basis, not the
  representation);
- eight axes at 2 pi map to -I within 0.015-0.047, which is descriptive;
- the neg_inverse composites at |v| = 2 pi are 512 of 512 rare >= 6 rad rows, p95 0.003-0.014; same_axis has 81 rare rows,
  p95 0.009-0.016;
- decoded truth: d0 p95 0.020-0.030 deg; worst one-step, two-step or triple family p95 0.50-1.01 deg (the ceiling is 10);
- 64-step rollout p95 2.0-3.4 deg; decoded pair-distance error p95 0.020-0.027 deg (no collapse).

The R controls decode correctly (d64 p95 1.5-2.2 deg).

## T1_SO2: a frequency-1 plane on 6 seeds, long rollouts drift

- **Six seeds** have held-out plane residual p95 0.016-0.038 in every family and decoder use E = 0.999-1.000. Their decoded
  one-step and two-step truth is 0.17-0.91 deg p95.
- **891703** misses the plane bar (0.096; geometric leakage 0.076) but still decodes correctly at short depth. Its Stage 1 V2
  passed, so it is reported as "V2 pass / intertwiner threshold missed".
- **891704** misses badly (plane 0.296, E 0.79).
- **The 64-step decoded truth error is large on every T1 seed,** including the six with plane evidence. p95 at 16 steps is
  1.8-46 deg and at 64 steps 4.9-35 deg; on 891704 it is 177 and 178 deg. One-step restart error is 0.06-0.37 deg.
- **The drift is not fp16 rounding.** The fp32 shadow reproduces it, and fp16 and fp32 differ by 0.08-0.16 deg at 64 steps.
- **It matches the plane residual compounding:** per-step geometric leakage of 0.012-0.036 out of the plane. The in-plane law
  holds (p95 0.002-0.014). The full 8 x 8 law does not (0.49-1.11), because the other conjugate pairs of A(t) rotate at non-integer
  frequencies.
- The R controls fail T1 at one step (val_single p95 88-139 deg), as already seen in Stage 1.

## Reading

- **T2.** On every seed, L-orth learned an SU(2) left action up to an orthogonal change of basis, and its decoded output is
  correct. The match holds on held-out operation families, with composites encoded as separate inputs and checked against
  ground truth. This goes beyond trajectory fitting, at the 0.05 relative tolerance on the V_val support.
- **T1.** Six of eight seeds carry a frequency-1 invariant plane that the decoder uses. They are correct at short depth.
- **Consistency is not correctness at depth (T1).** The small per-step leakage out of the plane compounds, and the 64-step truth
  is outside the 5 deg ceiling on every T1 seed. The six T1 labels are therefore one-step and two-step evidence only.
- **Winding** beyond the val bands is unresolved.
- **Not shown here:** no claim about V_test, other groups, or whether matrix_exp is needed at inference. Those are the steering
  Stage B to D questions. The L-orth recommendation is written separately.
