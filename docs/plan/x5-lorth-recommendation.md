# X5: is L-orth the primary core? (recommendation, 2026-12-31)

Owner steering 2026-12-31, P2 deliverable 6. Documentation only: no status, verdict or registration changes. Inputs:
[I-035 Stage 1](../results/ec7-x5-stage1-2026-12-31/README.md), [I-035s](../results/ec7s-i035s-2026-12-31/README.md) with
I-035s-d and I-035s-L, [I-035o](../results/i035o-2026-12-31/README.md), [I-035t](../results/i035t-2026-12-31/README.md).

## Recommendation

**Adopt L-orth as the primary learned-law candidate core for non-abelian X5 work (T2), not as a demonstrated winner.** Keep R
as the reference ceiling and L-bil-n as the main learned comparator. Do not make L-orth the primary core on T1 (SO(2)) until its
long-depth drift is explained. Do not claim superiority over any learned alternative: no comparison that could show it has
been resolved.

## Evidence

| question | finding | source |
|---|---|---|
| Does L-orth compose on T2? | Absolute V2 target met on 8/8 seeds for both SU(2) and SO(3); law consistency vs R mean -0.43 deg (SU(2)) and -0.85 deg (SO(3)), L-orth lower, CI upper bound below 0 (descriptive only) | Stage 1 |
| Is it the right structure, or only consistent? | 8/8 T2_SU2 seeds carry an O(4)-conjugated SU(2) left action on the sampled V_val families with correct decoding (d64 p95 2.0-3.4 deg) | I-035o |
| T1 (SO(2))? | Absolute pass 4/8; 6/8 carry an approximate frequency-1 plane, correct at short depth; 64-step error > 5 deg on 7/8 seeds (891705 is the exception at 4.85 deg); it persists in fp32, which rules out fp16 precision alone; cause not isolated | Stage 1, I-035o |
| Is there a competent unconstrained or discrete competitor? | No. On T2, U and D-best pass seen-d4 on 0/8 Stage 1 seeds (on T1, D-best 1/8, U 0/8), and no setting of the tested I-035t grid is competent (best worst-seed SU(2) p95 134.2 / 126.0 deg; bar 25 deg) | Stage 1, I-035t |
| Other learned laws? | No other L arm passed the Stage 1 absolute gate except L-bil (1 seed, SU(2)). At equal 128 bits, the SU(2) k16 law-consistency gap between R and L-bil-n is 2.7 / 3.5 deg (< 5, unresolved) and SO(3) separates; L-bil-n failed the absolute composition target. Its map is near a left product, and its error concentrates at op angles near 2 pi (descriptive) | I-035s, I-035s-L |

## Why the paired V2 win was missed here (new reading of existing data)

V2 counts a seed as a win only if L-orth meets the absolute target and beats U by at least 5 deg (T2) on **both** truth
(`e_truth_seq`) and law consistency, on `main` at k = 16 (exp-ec7.md). Recomputed from the published per-seed p95s, SU(2) /
SO(3): the truth gap is -141.23 / -171.03 deg and clears 5 deg on 8/8 seeds in each view; the law-consistency gap is only
-1.52 / -3.05 deg. Both paired 95 % CIs are below zero, but the joint per-seed win count is 0/8 and 2/8, against the required
>= 7/8.

The Stage 1 data show that U's sequential and composed rollouts agree closely while both are far from the truth. Example, seed
891701, SO(3) identity subset: U law consistency p95 36.07 deg at k = 0 and 1.80 deg at k = 16, with `e_truth_seq` 175.65 deg.
This is compatible with the start washout seen separately in I-035s-d, but that was a different U (U_a1, lr 1e-3, seeds
891775/776, validation); Stage 1's U is a3, lr 3e-3, seeds 891701-708, test. Stage 1 alone does not measure sensitivity to
different starts or show why the two paths agree.

Either way, a k = 16 law-consistency criterion can fail to separate a correct model from a competitor whose rollouts agree
while wrong: the steering's "consistency is not correctness" case inside a registered rule. Stage 1's INCONCLUSIVE labels stand.
Retrospectively, at `main` k = 0 both margins clear on 8/8 seeds in each view; that tests immediate composition, a different
question. A future paired test needs a fresh registration that specifies independent competitor eligibility (truth competence)
and an ineligible outcome in advance, and states at which k the law comparison is taken.

## What would make L-orth the primary core

1. **A competent unconstrained competitor**, needed before any paired claim. I-035t shows the current recipe family does not
   produce one; a different recipe or architecture needs its own registration.
2. **A matched learned-law comparison** against L-bil-n, a parameter-matched orthogonal arm, and a Cayley or Givens
   parameterization (steering Stage B), on fresh seeds with the eligibility rule above.
3. **T1 drift explained** (steering Stage C, extrapolation): the 64-step error on T1_SO2 persists in fp32, which rules out
   fp16 precision alone; a frozen diagnosis on the existing checkpoints comes first.
4. **Inference cost** (steering Stage D): L-orth evaluates `exp(skew(MLP(op)))` per step. Timing alone cannot decide whether
   the exponential is needed: a Cayley substitution changes the map and needs its own accuracy checks, and a per-op cache
   must report build time, memory and misses on unseen operations alongside warm latency.

## Cost and information gain

| step | cost | what it decides |
|---|---|---|
| T1 drift frozen diagnosis (existing 8 checkpoints, CPU) | < 1 CPU-h | whether T1 is a learned-map or rollout problem; gates T1 adoption |
| Inference-cost micro-benchmark (exp vs Cayley vs cached, with accuracy, cache build, memory and unseen-op misses) | minutes to an hour (estimate) | what matrix_exp costs at inference, and whether a cheaper map keeps accuracy |
| Matched learned-law comparison (L-orth, L-bil-n, orthogonal, Cayley; 2 dev seeds, T2) | about 0.25 GPU-h at 10k updates, about 1 GPU-h at 40k (estimate: I-035s ran 8 fits at 10k in 14 min, without L-orth) | whether L-orth's T2 result is specific to its parameterization |
| Competent-U recipe screen | unknown; needs design | precondition for any claim over unconstrained recurrence |

The first two are cheap and frozen or near-frozen and go first. The third and fourth need registrations and codex review.
