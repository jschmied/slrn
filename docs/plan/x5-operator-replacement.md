# X5-G · Does learning the action features buy faithful execution?

**Proposal for review on I-035h. Design only.** No registration, seed reservation,
draw, training or release. Address the Atlas goal of generalizable execution with
one narrower prerequisite. Can a simple identifier replace the learned action
map of a working frozen model without changing its long compositions?

**Recommendation.** Test one part of (b) on the existing T2 checkpoints. Keep
the state, encoder, decoder and orthogonal update fixed. Vary only whether the
action features are fitted. I expect classical identification to be competitive.
A classical pass would settle this replacement question even if the learned fit had lower residual.
A learned-only pass could justify testing feature learning away from its own
teacher class. Neither outcome establishes a new architecture.

## Why this test

**Reported prior art.** [Hybrid identification](https://www.cis.jhu.edu/~rvidal/publications/ECC07_1285_FI.pdf)
covers algebraic, clustering, Bayesian and bounded-error methods for switched
and piecewise affine models. [Hybrid-SINDy](https://arxiv.org/abs/1808.03251)
identifies distinct regimes and characterizes switching. A branch would need
a blind switching-regression control and an oracle partition with local fits.
I would expect classical methods to match on a clean two-region example. A
global affine failure there would establish little. [HAE](https://proceedings.mlr.press/v202/keurti23a.html)
already learns latent actions from transitions. [Physics-informed DMD](https://arxiv.org/abs/2112.04307)
motivates constrained Procrustes identification. [Random hidden features with
analytic readout](https://www.sciencedirect.com/science/article/pii/S0925231206000385)
give a same-shape control. Learning a latent operator alone cannot distinguish
SLRN from this literature.

**Mathematical checks.** Noninvertibility alone does not defeat linear fitting.
A projection `P²=P` can be linear. A finite transformation semigroup on m states
acts by m-by-m one-hot transition matrices, possibly singular. Count that lift
and table if testing it. Also, the T2 decoder is affine. If its square weight D
is invertible, decoded states satisfy
`y_next = D Q(z) D⁻¹ (y − b) + b` in exact arithmetic. A hidden change of basis
alone adds no expressivity here. Do not select a family by assuming all
classical identifiers fail.

**Measured boundary.** [I-035h](../results/x5g1-2026-12-31/README.md)
had no SLRN-specific intervention. Joint affine, joint SVD and both two-stage
fits passed 8/8 packets. [I-035o](../results/i035o-2026-12-31/README.md)
found a usable T2 representation in all eight fits. [I-035e](../results/i035e-2026-12-31/README.md)
used internal generators. Its 18 coefficients improved validation truth but
missed native parity on all eight. [I-035d](../results/i035d-2026-12-31/README.md)
retained the learned MLP for parity. The missing comparison is a richer
transition-only replacement with the same operator budget. Keep
[I-035f](../results/i035f-2026-12-31/README.md) as the T1 warning and
[I-035g](../results/x5g0-2026-12-31/README.md) as the refusal precedent.
See [R-014](../research/ideas/r-014.md), [R-005](../research/ideas/r-005.md)
and [S-027](../research/sources/s-027.md).

## One paired replacement

**Proposed interface.** Use all eight existing `T2_SU2` L-orth a1 fits
891701–891708, pinned by `orth_validation.pinned`. Use only a later authorized
fresh validation draw. No sealed panels, new teachers or training of the
checkpoints. Freeze code, caps, splits and thresholds first. Share one sampled
schedule across fits and arms. These are eight fits on one validation task.

1. The evaluator draws 256 fit and 64 internal-check actions from `V_val`.
   For each action supply four one-step transitions from a random orthonormal
   frame of 4D latent probes. Use fresh frames per action. Randomly rotate
   action and latent coordinates once per checkpoint. Share the same masked
   triples `(z,h,h_next)` across arms. This is **privileged latent access**,
   an orthogonality prior and a supplied update class. No arm sees weights,
   generator targets from the model, task labels, truths, decoder, seed or
   query access. The hypothesis concerns the operation MLP alone. Verify that
   the unchanged native update produces the observed columns. Use independent
   substreams for split generation, masking, probes and random features.
2. With states as columns recover each action by proper orthogonal Procrustes
   on `H_next Hᵀ`. Four independent input vectors determine the linear action
   in exact arithmetic. Fit the six upper entries of its principal skew log.
   Use float64 for fitting. Require full rank at relative cutoff 1e−10,
   input condition ≤1e4, relative transition residual ≤1e−5, distance of every
   eigenvalue to −1 >1e−4, imaginary and symmetric log Frobenius norms ≤1e−7 and
   exponential round trip within 1e−7 Frobenius. Otherwise abstain on the
   packet. [Logarithms can alias](https://arxiv.org/abs/1605.06973). The
   principal chart defines a predictor, with no claim to recover a unique
   physical generator.
3. The **paired control** uses `3 → 64 GELU → 6` with one frozen random first
   layer and ridge readout. Use independent N(0,0.5²) weights and biases on
   `z/π`. The **intervention** starts at that exact solution and permits the
   first layer to move. Both use the same ridge objective and the same exact
   readout solver at each feature setting. Optimize only the 256 first-layer entries in the
   intervention by full-batch L-BFGS for at most 200 iterations. Both store
   646 scalars including biases. This tests the value of adapting the feature
   basis with extra fitting work. Charge that work.
4. The **classical controls** also include total-degree 1, 3 and 6 polynomials
   of `z/π` to the same six coordinates (up to 84 × 6 = 504 scalars). Include
   a chart-free control regressing all 16 matrix entries on degree ≤4
   (35 × 16 = 560), followed by nearest proper orthogonal projection. It uses
   the same probes and can diagnose a log-chart failure. Report the exact
   per-action Procrustes reconstruction as a calibration ceiling only.
   A common probe failure invalidates the comparison. On a log failure retain
   the chart-free diagnostic and mark the paired comparison unresolved.
5. For each fixed basis minimize summed squared loss plus λ times squared
   readout weights, excluding the intercept, λ in {1e−10, 1e−6, 1e−2}.
   Rank fixed fits by p95 one-step Euclidean transition gap on the 64 check
   actions, breaking ties by bytes then larger λ. Adapt from the selected
   frozen-feature solution with λ unchanged. Keep the final finite iterate
   and log termination. A failed line search invalidates adaptation. Retain all
   trials, no refit on check rows.
   Require check p95 ≤0.005 and finite outputs for submission. Freeze every
   submission before scoring. The two primary classical competitors are
   (i) frozen features and (ii) one regression procedure choosing among all
   polynomial and projected-matrix candidates by that same check rule.
   Also score every fixed basis at its selected λ, crediting any single
   passing method. No best-of-test switching across checkpoints.

**Falsification before real queries.** Require the linear-log control to
recover a planted full-rank probe case with a linear skew map safely inside
the principal chart (held operator error ≤1e−6). Require abstention on
rank-deficient probes with indistinguishable actions on their span, on
independent Haar actions unrelated to z, and for log arms on a cut-locus
fixture. Require all procedures to copy a fixed nonidentity proper rotation
independent of z with held Frobenius error ≤1e−6. A faithful copy of a systematically biased teacher
must fail independent truth. Use a constant 1° plane rotation on starts in
that plane against identity truth, repeated 16 times. A false certificate or missing positive invalidates the
screen. Hide packet provenance until scoring.

## What changes the decision

**Proposed scoring.** Reserve 512 independent Haar starts and 512 × 64 fresh
`V_val` operations. Check membership before and after fp32 rounding and
disjoint fp32 action bytes across splits. Also score the first two actions of
each path in both orders from the same start. Decode only for scoring. Never
reset, normalize state or refit. Use fp32 deployed weights, the same native
matrix exponential and matvec for skew arms and the same 16-byte recurrent
state. The harness changes frames at the boundary, counts those costs and
checks native replay. Independent Hamilton products supply truth. Native
and the known law are references only.

Apply [I-035e](../exp-i035e.md) at d1/16/64 and separately on both orders,
signed SU(2) and unsigned SO(3). Require native truth p95 ≤10° everywhere
before interpreting a replacement. For a pass require full coverage,
no zeros or nonfinites, native-gap p95 ≤0.1°, truth p95 ≤10° and truth
regression ≤0.1° in every cell of every fit. Report worst cases and each
fit separately. A truth gain cannot repair a fidelity miss.

- **Classical match.** Any one frozen classical procedure passing all eight
  removes the need to posit learned action features for this fidelity target.
  Retain the cheapest passing implementation only where total costs agree.
  Keep trade-offs open. Stop this branch.
- **Change of direction.** Require adaptation to pass 8/8. Both primary
  competitors must pass all d1 gates on all eight. Require each to exceed
  0.2° signed d64 native-gap p95 on at least 7/8 fits under the same caps.
  A different fixed classical basis passing 8/8 still vetoes this conclusion.
  Only this separation warrants asking whether learned features transfer to
  a teacher outside the GELU family. It would show a budget-specific fidelity
  benefit. Teacher-class matching and extra optimization remain explanations.
- **Otherwise unresolved.** Stop on weak native, invalid controls, mixed
  margins, ambiguous probes, optimization failure or budget overrun. No
  rescue by tuning. Even a clean separation leaves representation acquisition,
  blind law discovery and SLRN-specific superiority untested. No automatic
  breadth, G2, X2, LLM or kernel release.

## Cost ceiling

**Planning estimate.** One CPU thread, 0 GPU, ≤2 GiB RSS, target 5–15 min,
hard stop 30 min including verification. The budget is 8 × 320 × 4 = 10,240
teacher transitions shared across replacement procedures and
8 × 512 × (64 + 2) = 270,336 held native steps, reusing the forward prefix
for the first order. Each submitted procedure adds the same held steps.
Cap each procedure at 30 s per checkpoint including shared preprocessing
and search (charge the full basis search to the selected regression and
initialization to adaptation), 3 KiB serialized including constants, metadata and adapters.
A cap hit is unfinished. Shared interfaces and evaluator gauges are listed
separately. Reuse an identical submission's timing. Log actual queries, preparation, fitting, verification, peak
memory, serialized bytes, state, per-step arithmetic, special functions,
projection and end-to-end rollout time. Show build plus 1, 100 and 10,000
batches of 512 d64 paths, with native and checkpoint acquisition itemized
separately. The checkpoint cost is sunk for replacement and cannot be
waived for a claim about learning from scratch.
