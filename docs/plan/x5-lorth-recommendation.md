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
| T1 (SO(2))? | Absolute pass 4/8; 6/8 carry an approximate frequency-1 plane, correct at short depth only; 64-step error > 5 deg on 7/8 seeds, cause not isolated | Stage 1, I-035o |
| Is there a competent unconstrained or discrete competitor? | No. U and D-best miss seen-d4 competence at Stage 1 and in every setting of the I-035t grid (best worst-seed SU(2) p95 134.2 / 126.0 deg; bar 25 deg) | Stage 1, I-035t |
| Other learned laws? | No other L arm passed the Stage 1 absolute gate except L-bil (1 seed, SU(2)). At equal 128 bits, L-bil-n is close to R on SU(2) (k16 law-consistency margin 2.7 / 3.5 deg, < 5, unresolved), its map is near a left product, and its error concentrates at op angles near 2 pi | I-035s, I-035s-L |

## Why the paired V2 test could not be won (new reading of existing data)

V2 counts a paired win only if L-orth beats U by at least 5 deg (T2) on **both** truth and law consistency, on `main` at
k = 16. On T2 the truth gap is large (mean -141.2 deg SU(2), -171.0 deg SO(3)), but the law-consistency gap is only -1.52 and
-3.05 deg. U's law consistency is small for the wrong reason: a 16-step suffix washes out its start state (I-035s-d: across-start
spread 0.1-0.2 deg at k = 16), so the sequential and composed rollouts end in the same wrong state. Example, seed 891701,
SO(3) identity subset: U law consistency p95 36.1 deg at k = 0 but 1.8 deg at k = 16, with truth error 175.6 deg.

So against a start-forgetting competitor, the k = 16 law-consistency criterion cannot separate a correct model from a wrong
one. This is the steering's "consistency is not correctness" case inside a registered rule. Stage 1's INCONCLUSIVE labels stand;
any future paired test should gate the law-consistency comparison on the competitor's truth competence, or take it at k = 0,
under its own registration.

## What would make L-orth the primary core

1. **A competent unconstrained competitor**, needed before any paired claim. I-035t shows the current recipe family does not
   produce one; a different recipe or architecture needs its own registration.
2. **A matched learned-law comparison** against L-bil-n, a parameter-matched orthogonal arm, and a Cayley or Givens
   parameterization (steering Stage B), on fresh seeds with the gating fix above.
3. **T1 drift explained** (steering Stage C, extrapolation): the 64-step error on T1_SO2 persists in fp32, so it is not a
   precision artifact; a frozen diagnosis on the existing checkpoints comes first.
4. **Inference cost** (steering Stage D): L-orth evaluates `exp(skew(MLP(op)))` per step. Measure whether a Cayley map or a
   cached per-op matrix matches it, before any efficiency claim.

## Cost and information gain

| step | cost | what it decides |
|---|---|---|
| T1 drift frozen diagnosis (existing 8 checkpoints, CPU) | < 1 CPU-h | whether T1 is a learned-map or rollout problem; gates T1 adoption |
| Inference-cost micro-benchmark (exp vs Cayley vs cached) | minutes | whether matrix_exp is needed at inference |
| Matched learned-law comparison (L-orth, L-bil-n, orthogonal, Cayley; 2 dev seeds, T2) | about 0.25 GPU-h at 10k updates, about 1 GPU-h at 40k (I-035s ran 8 fits at 10k in 14 min) | whether L-orth's T2 result is specific to its parameterization |
| Competent-U recipe screen | unknown; needs design | precondition for any claim over unconstrained recurrence |

The first two are cheap and frozen or near-frozen and go first. The third and fourth need registrations and codex review.
