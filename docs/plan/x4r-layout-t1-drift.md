# Frozen follow-ups for X4-R layout and T1 drift

Design drafts for [recovery items 1 and 2](recovery-2026-12-31.md) on `3d51766`.
All screens and budgets below are proposals. No registration, seed assignment, training,
test exposure or change to I-034b, B2 or X5. Each study uses a separate fresh draw after
protocol and implementation review. Before sampling, verify pins, smoke and synthetic
controls, reserve a new output and record the draw under the exposure lock. Preserve
aborts and partial outputs. No automatic redraw or selection among fits.

## 1. X4-R · Does reaching slot 20 matter, and where does the effect travel?

**Measured.** [I-034h](../results/i034h-2026-12-31/README.md) moved one filler from slot
14 to 20 and gained 20.25 and 31 of 32 pairs on offq W3. The spaced core also succeeded
without fillers. Both manipulations changed spacing. [I-034g](../results/i034g-2026-12-31/README.md)
exchanged formats at fixed layouts on different fits. Here exchange layouts within format.
Follow [R-030](../research/ideas/r-030.md) and the [interchange rationale](x4r-layer1-x5-cd.md).

**Panel.** Pin the [I-034h inputs and safeguards](../exp-i034h.md) and its archived
report. Use I-034d 100k base and offq for each of 891815 and 891816, evaluation mode.
Use one train-family suite, all 32 binding pairs, both sides, four common orders and
both W3 and its W0 direct rewrite. Hold query, target, key identities and relative core
order fixed within a contrast. Recheck solver, masking, non-disclosure and fingerprints
against history through I-034h and across pairs. No optional exclusions for any arm
below. Identical layouts within a pair are aliases, never extra observations.

### A. Endpoint and span

Number slots 1–20 after the fixed query. Use the same first certified filler throughout.
For each endpoint E in {18, 19, 20} evaluate both families below, padding all unused slots.

- **Move one record.** Keep core slots 1–13 fixed, place the filler at E. Also score the
  compact filler at 14 (`add0`). E=20 recovers `tail14`.
- **Translate intact layouts.** Cross E with occupied span L in {14, 16, 18}. Start at
  E−L+1, place six core records, leave L−14 pads, then place seven core records and the
  filler. Within L this fixes every relative offset. At fixed E the span contrast changes
  the internal gap too.

For each family and span report 20−19, 19−18 and their difference. At each E show
16−14 and 18−16 across spans. A special endpoint predicts a larger last jump even under
translation. A smooth trend or an effect restricted to moving the filler weakens that
reading. Translation also shifts other absolute positions. No contrast proves a unique trigger.

### B. Gap topology at fixed endpoints

Hold 14 visible records, first slot 1 and last slot 20. The six internal holes are fixed
in number by span minus count. Use these exact sets, filling remaining slots in order.

| Pattern | Empty slots |
|---|---|
| One early run | 2–7 |
| One late run | 14–19 |
| Two runs | 2–4 and 17–19 |
| Six isolated gaps | 3, 6, 9, 12, 15, 18 |

Cross each with filler last and filler first, preserving core order. The late run with
filler last must reproduce `tail14`. Contrast early minus late and each split pattern
minus the mean of both single runs within filler order. A difference here establishes
layout sensitivity at fixed span and endpoint. Filler order also changes core positions.

### C. Cross-layout patching

Use `tail14` → `add0` and `F3gap` → compact 13 (`M0` for W3, `M7` for W0).
Use the original [I-034e](../exp-i034e.md) spaced slots. Verify equal ordered real
records by key and payload within fit, pair, side, order and format. Reverse each swap.
For each direction replay the layer-2 query with recipient mask, record keys and values
and self-value fixed. Exchange donor query plus self-key (S), incoming query residual
(R), both, or neither. Recompute attention. Record SR−S−R+neither on both-exact scores.

Include same-input sham, a cyclic next-pair donor in fixed panel order (same side, order,
format and layout) and full donor replay with its own mask. The rotated donor breaks
content matching but retains layout. Similar rescue suggests a shared layout cue.
Require matching native, replay and sham decisions including forced choices in fp32, float64
identity errors <1e−6, attention row error <1e−5 and zero pad mass. Abort on any
failed identity, input check or nonfinite output.

### Readout and decision

Score both sides exact per pair averaged across orders, summed /32. Report forced
choices, wrong commitments, abstentions, margins and gains/losses separately. Show every
fit, W0/W3 and within-seed offq minus base. Use 2,000 common paired bootstrap samples of
whole pairs for descriptive percentile 95% intervals. No multiplicity or population claim.

For each layout pair separately, define forward gain as patched minus compact and
reverse loss as spaced minus reverse-patched. Screen offq W3 in **both** seeds.
Require a positive native donor advantage, forward SR gain and reverse SR loss each
≥4/32 with positive lower bounds. Report matched minus rotated gains and losses.
Call transfer content-specific only with positive lower bounds on both differences.
Otherwise leave specificity open. Report ceiling and floor limits. A null SR result leaves
record-side routes open. No inference of failed binding or composition from readout alone.
Donors are diagnostic only. Any subsequent suppression must preserve every native exact
and forced success on the I-034h d2_hop1 and changed-record guards in each arm and seed.
Budget one CPU thread for 6–12 min, 2 GB host, zero GPU min and one panel draw.

## 2. T1 · Can a small decoded error become visible without latent growth?

**Measured.** [I-035c](../results/i035c-2026-12-31/README.md) found accurate restarts
and d64 drift that persisted in fp32. Its accounting transported a sum of largely
cancelling defects. Repeated projection also moved the initial prediction. Follow
[R-005](../research/ideas/r-005.md), [R-014](../research/ideas/r-014.md) and
[S-027](../research/sources/s-027.md) by separating one defect from the sum and testing
cross-plane coupling without changing the start. Keep T1 as a negative control for X5-G.

**Panel.** Follow [I-035c](../exp-i035c.md) and [I-035o](../exp-i035o.md) pins for
all eight a3 fits 891701–891708, native state rounding and identical-weight fp32 shadow.
Use the same fresh 512 uniform starts × 64 B_val steps for every fit, 512 separate
B_val turns split 256/256 for fitting and checking the plane, then 2,000 shared whole-path
bootstrap resamples. Follow I-035c draw order, split checks before and after casting,
hashes, float64 truth and decoder conventions. No composed inputs. Use only a single
CPU thread, estimated 2–5 min, 2 GB host, zero GPU min and one validation draw.

### Distinguish matrix conditioning from readout sensitivity

Let Q_j be the cached fp32 step promoted to float64, e_j the encoding of truth,
h_j the actual state and D(h) = Wh+b the pre-normalization decoder. Start h_0 = e_0.
Form prefix products in application order Q_j … Q_1. Evaluate steps and prefixes.

- **Identity.** Exact orthogonal maps and products have all singular values one and
  commute with their transpose. Report extreme singular values, condition number,
  ‖QᵀQ−I‖₂ and ‖QᵀQ−QQᵀ‖₂. Flag any singular value outside 1±1e−4 for audit.
  A nonzero commutator alone cannot establish amplification. Check actual gains.
  These matrices exclude the nonlinear state cast.
- **Transport.** Define δ_j = Q_j e_{j−1} − e_j and ρ_j = h_j − Q_j h_{j−1}.
  Carry δ_1 alone (u_1 = δ_1, u_j = Q_j u_{j−1}), and separately accumulate
  L_j = Q_j L_{j−1} + δ_j and N_j = Q_j N_{j−1} + ρ_j from zero. Require
  h_j−e_j = L_j+N_j in latent and decoded differences to max absolute error <1e−8.
  Compare ‖u_j‖/‖δ_1‖, ‖Wu_j‖, ‖WL_j‖ and ‖WN_j‖. Count zero denominators.
- **Readout.** For y = D(e_j) and v = Wu_j or WL_j report ‖y‖, ‖y+v‖, the component
  of v transverse to y and its magnitude divided by ‖y‖. Compare the exact wrapped
  angle between y and y+v with this local sensitivity in radians. Also score each
  against truth. Bias enters once. Below norm 1e−6 flag the row, omit undefined
  sensitivities and score the affected prediction 180° against truth. Keep the full
  rollout alongside these diagnostic vectors. Never sum angular errors.

### Matched paths through and outside the plane

Freeze the I-035c plane M and reliability screen before looking at drift. Require
identifiability, full rank, positive compressed determinants, minimum singular value
≥1e−6, held residual p95 ≤0.05 and E ≥0.95. Only interpret fits passing both the
original and fresh screens. Keep 891703 and 891704 in every plane-independent table.

Set P = MMᵀ and H = I−P. Transport Pδ_1 and Hδ_1 separately with the **full** steps.
Project each endpoint by P and H. Report latent and decoded norms of all four paths
and require vector recombination to u_j within 1e−8. The endpoint split cannot count
excursions that return to the same subspace.

For the whole sequence use the same unprojected e_0 and float64 products in all arms.
Let B_j = MᵀQ_jM, U_j its proper polar rotation, R_j the true plane rotation.
Compare decoded truth error with the same fixed decoder and no latent normalization.

| Arm | Step | Contrast with preceding row |
|---|---|---|
| Full | Q_j | Compare with fp32 shadow for arithmetic effects |
| Decoupled | MB_jMᵀ + HQ_jH | Remove both cross blocks, retain within-block contraction |
| Polar | MU_jMᵀ + HQ_jH | Remove plane stretch/contraction |
| True phase | MR_jMᵀ + HQ_jH | Replace the learned plane phase |

**Controls and decision.** Require native step replay, I-035c exact rotation, +0.1°/step
bias and 0.01 rad/step two-plane mixing checks. A planted unit shear on two coordinates
must trigger the singular-value flag. With W selecting the first two coordinates, send
a unit third-axis defect into the second axis by a quarter turn. Require unit latent
norm and decoded defect norm changing from zero to one within 1e−9. Abort on failed
controls, replay, closure or nonfinite model output.

Report all depths through 64 by fit, median and p95, and paired d64 differences of
p95 with 95% percentile intervals. Follow I-035c's ≥2° reduction with lower bound >0
as a descriptive screen. A full-to-decoupled gain supports a coupling contribution
with the learned plane block fixed. Compare polar-to-true for phase and report
contraction separately. Contrasts depend on order. If both help, retain both.
If isolated latent gain stays near one while transverse error grows, investigate
rotation into decoder-visible directions and small output norms before changing
dynamics. Leave conflicting or unreliable results open. No remedy or adoption gate.
