# Conditional mechanisms · IG-3 to IG-5

**Proposed, E0.** Use the [IG-1 interface and IG-2 scoring](integrated-reasoning.md)
and [roadmap](roadmap-ig.md). Each contrast depends on a working cell
or a specific, localized failure. Freeze the task, reader and controls
before changing one mechanism. [External precedents](../research/sources/s-032.md)
supply competitors. No allocation or change to prior RFCs.

## IG-3 · Does a persistent mode compute anything?

**Measured constraints.** [I-012](../research/DASHBOARD.md#i-012)
showed no timing advantage over learned Fourier. [I-026](../research/DASHBOARD.md#i-026)
failed the speed comparison with explicit lookup. [I-049](../results/i049-2027-01-02/README.md)
showed a limit to output rescaling. [I-059](../results/i059-2027-01-02/README.md)
makes static slot recall a mandatory control. Reopen only for a
compositional failure after a correct read, with a reliable amplitude
or mode-coupling diagnostic. See [spectral addressing #148](https://github.com/jschmied/slrn/issues/148)
and [protected writes #153](https://github.com/jschmied/slrn/issues/153).
A correct payload read is a prerequisite.

**Proposed contrast.** Add a split with two independent visible
subsystems. Each has a fresh learned rotation and a small drive from
the selected action. In coupled worlds the second drive also receives
a signed product of the two pre-step first coordinates. Use the same
randomized unary dynamics, starts and read schedules in twins with
opposite coupling. Balance sign combinations and reserve unseen
cross-compositions. Separately use sum-only drives. The mixed finite
difference of the product across a 2 × 2 input rectangle is nonzero
for distinct coordinates and nonzero coupling. This rules out a sum of
independent unary effects for that update. It does not exclude a generic
MLP, real bilinear update or direct multistep approximation. Give all
arms paired support covering both signs. Include an exact real product
solver and a sensor-matched fitted control. Evaluate first entry and
long free composition, including swapped order and destructive edits.

Represent a complex mode by **two real coordinates**. Use four pairs,
four log amplitudes and eight other reals as in IG-1. For the diagnostic
reserve four of the residual slots for two driven traces $p$, taking
the same slots away from every control. One candidate update is

$$
p'=\lambda R_\omega p + Bm,\qquad
u_i=R_{\theta_i}x_i + (Cp')_i +
\sum_{jk} T_{ijk}(x_j\overline{x_k}),
$$

$$
x'_i = u_i\,\exp\{g_i\,\mathrm{clip}
(\hat l_i-\log\max(\|u_i\|,\epsilon),-0.25,0.25)\}.
$$

Here $0<\lambda<1$, $R_\omega$ is block diagonal, $T$ uses a
rank-four real projection of real and imaginary parts. $g_i$ is a
sigmoid gate and $\hat l_i$ a predicted target from pre-step state and
read only. Carry new direction and log radius using the IG-1 floor and
clip, count floor events. A zero mode cannot be restored by scaling.
Bounded forcing and fixed decay bound the isolated linear trace by a
geometric series. They do not stabilize the coupled system.

| Switch | Replacement | Evidence needed |
| --- | --- | --- |
| Product | Parameter-matched additive drive, then unrestricted real bilinear | Coupled-world gain and correct sign reversal when one operand changes |
| Restoration | No gain, global normalization, learned real scalar gate | Recover injected attenuation on informative modes while preserving genuine changes in scale |
| Persistence | Reset trace each tick with the same current drive | Benefit at long gaps after matching current reads and total state |
| Phase | Independent phase scrambling preserving amplitudes, plus a consistent change of basis as a sham | Selective disruption of relative-phase tasks with basis invariance where expected |
| Resonance | Detune drive frequency or oscillator at matched energy and decay, plus a real damped two-state filter | A reproducible frequency-dependent response **and** causal change in verified success |

Run product, restoration and persistence alone, pairwise and together
(full 2³ with all-off baseline). Report paired main effects and
interactions by depth. Isolate persistence from frequency selectivity
by keeping decay when detuning. Compare a gated real recurrence,
bilinear real system and an algebraically identical real implementation.
A realification mismatch is a harness failure. Accept a mechanism for
further study only with ≥5 points over the strongest matched control on
its declared target, loss on removal and ≤2 points collateral on
uncoupled tasks. If a real bilinear model ties, retain the cheaper
implementation and record evidence for interaction alone.

## IG-4 · Which operator, under what evidence?

**Proposed.** Start from the shared support summary, before any query
or outcome. Use a small router to score experts per record, train a
soft mixture, then evaluate hard top-one and a development-locked
top-two mixture. A top-two result receives no group guarantee. Penalize
active cost with one development-selected coefficient including a zero
control. Charge stored experts, router, dispatch and calibration. Report
actual utilization, entropy, collapse, routing stability under renaming,
frozen-route edit damage and full re-routing. Refuse on ambiguous support.

| Expert | Check on a frozen extracted operator |
| --- | --- |
| Linear or affine real | Coefficients, rank, translation and composition in homogeneous form |
| Complex phases | Real 2 × 2 rotation parity, inverse and phase addition |
| Unit quaternion left action | Unit norm, independent Hamilton product, sign and multiplication order |
| Two-sided SO(4) | $x\mapsto l x\bar r$, unit factors, simultaneous sign equivalence, left-only restriction |
| Clifford product | Specify signature and grade basis, verify multiplication table, compare scalar plus wedge and ordinary grouped bilinear terms |
| Sparse bilinear | Nonzero list, independent contractions, rank sweep and removal |
| Small residual | Export executable MLP, measure local error and composition as an unrestricted fallback |

**Guarantee and limit.** A unit two-sided quaternion action is
orthogonal. In Euclidean Clifford algebra the product of two vectors
contains a scalar inner product and a bivector. A raw geometric product
need not act as a rotation. An orthogonal action alone cannot translate.
See [R-034](../research/ideas/r-034.md), [S-031](../research/sources/s-031.md)
and [#161](https://github.com/jschmied/slrn/issues/161).
Compare matched real skew/Cayley maps. Allow identical channel counts
and include real basis transforms in the price.

**Discriminator.** Lift the task to four real physical coordinates to
exercise genuinely two-sided actions. Mix rotations, contractions,
translations, local bilinear couplings and nonlinear exceptions.
Hold out entire systems, conjugating bases and compositions, then one
family absent from the library. Prevent label leakage through support
lengths or renderers. Compare best fixed family chosen on development,
ordinary equal-capacity MLP mixture with identical router and active
budget, random routing, direct identification, no router, and privileged
best per-system expert as an upper reference. Give all trainable arms
equal optimizer care and multiple initializations. Compare pre- and
post-pruning under the same test protocol. Remove experts one at a time
by development utility, refit survivors with fixed budget and test
the smallest set within one point of the full development score.

For selection credit require ≥5 points over both the conventional
mixture and best fixed family on unseen systems plus preservation on
edits. Track which simple alternative suffices. Score out-of-library
transfer and rejection separately. A supplied library can demonstrate
selection only. A blind discovery claim requires an independently
executable new law on withheld interventions and compositions with
no target family supplied, checked against generic identification.

## IG-5 · Can the process be replaced?

**Measured constraints.** [I-035e](../results/i035e-2026-12-31/README.md)
separated teacher fidelity from truth. The short map improved validation
truth while missing native parity. [I-035i](../research/DASHBOARD.md#i-035i)
left replacement unresolved. [I-052](../results/i052-2027-01-02/README.md)
and I-059 exercise a supplied finite interface. Avoid rerunning them as
a discovery test. [R-014](../research/ideas/r-014.md), [#147](https://github.com/jschmied/slrn/issues/147)
and [#166](https://github.com/jschmied/slrn/issues/166) motivate the
following new target, the **whole closed loop**.

1. **Freeze a successful teacher.** Require IG-2 success. Split systems
   for basis fitting, model selection, independent testing and new-family
   replication. Log pre/post states including pre-normalization norms,
   retrieval scores, reads, write deltas, goal scores and latch. Include
   failed and censored examples. Collect matched perturbations, off-policy
   reads, edits and one-step interventions, charging teacher calls.
2. **Find coordinates.** Fit a centered SVD on calibration states and
   on increments. Inspect principal angles across splits after training-only
   alignment. Estimate local Jacobians by symmetric differences at
   multiple scales. Screen common invariant subspaces via off-block
   residuals on held actions. Search for conserved linear and quadratic
   forms by near-null increments, excluding constants, frozen slots and
   trivial scale. Break candidates with interventions and gauge changes.
   Report residual tails and counterexamples. Finite tests cannot prove
   global invariance.
3. **Fit rival programs.** At equal data and search cost compare direct
   affine fits, low-rank SVD, constrained skew generators and block maps,
   discrete SINDy on constants, linear, quadratic and selected cross-read
   terms, bounded symbolic regression and a small generic neural student.
   Sweep retained dimensions 2, 4, 8, 12, 16, 20. Fit differences for
   discrete steps. Only infer a continuous generator with a declared
   step size, logarithm branch and checks at multiple durations. Test
   composition, inverse when defined, bracket closure and order dependence.
   Keep the learned router or writer explicit in any partial replacement.
4. **Extract stop and memory separately.** Fit goal thresholds, sparse
   inequalities and small trees on available signals only. Preserve
   first-hit semantics, refusal and latch. Replay certificates from
   executable serialized bytes with a separate interpreter. No hidden
   teacher, oracle stop or weight-dependent sidecar may be omitted from
   the cost. Run identity serialization, wrong-generator, shuffled-stop,
   equivalent-basis and corrupted-record checks.
5. **Replace in stages.** Substitute update, then reader, writer and
   stop, then the combined system. Compare teacher-forced local errors,
   closed-loop trajectory deviations at 1/4/8/16/32, true success,
   halting, edits, novel compositions, and recovery off the original
   trajectory. Remove coordinates and search for states identical in the
   reduced code with different required futures. A verified collision
   refutes sufficiency. Call the smallest passing code empirically
   sufficient on the tested distribution only.
6. **Decision.** Report all attempted substitutions, refusals and
   teacher failures. A proposed faithful replacement needs ≥99% paired
   route, refusal and stop agreement, p95 visible disagreement ≤.005 at
   every reported depth and ≤1 point true-score loss per split with
   paired lower bound above −1 point. Require exact protected-byte
   restoration and no false verified claim. A more accurate but divergent
   student competes on truth separately. For compression require at least
   2× smaller total serialized size including bases, dictionaries, heads,
   residual weights and per-system storage at 64 queries per rule.
   Report acquisition, break-even reuse and runtime separately. Use the
   [IG confirmation blocks](integrated-reasoning.md#ig-2--productive-depth-and-stopping)
   before advancing any generalization claim.
