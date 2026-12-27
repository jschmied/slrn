# Research frontier and cross-research synthesis

As of 2026-12-27, after Exp 2+3, 4 and 5 results and with Exp 6 running. This page is rewritten when evidence
changes; the history stays in [HISTORY_INDEX.md](HISTORY_INDEX.md) and the records it links.

Evidence classes used below: **[measured]** controlled SLRN result (E4, with record ID); **[guarantee]** mathematical
property; **[reported]** external claim (E1-E3, source ID); **[speculation]** untested idea.

## Where the evidence stands

1. **Routing is learnable, but only with local supervision.** [measured] With op, branch and HALT supervised, the
   SO4 core + M8b executes graph programs from d1-2 to d8 on novel identities and fresh topologies in 12/12 D4 seeds,
   replayed independently (I-023). From the answer alone: 2/12 D4 seeds (I-023). *The core can represent the
   algorithm; it cannot reliably discover the factorisation by itself.*
2. **M8b has no efficiency edge on small clean tables.** [measured] Slots dominate at K<=32 (I-024). Its remaining
   claims are capability claims: continuous reads, interference control, K>=33. Exp 6 (I-026) tests the first.
3. **HALT is solved for these tasks.** [measured] Hard absorption at the first halt_logit>=0; drift without it
   flips 98 % of answers (I-025).
4. **The missing control.** No result so far compares the SLRN core with a *classical* executor (GRU/LSTM, a small
   Transformer, a Universal Transformer with ACT) under the *same* factorised supervision. Exp 1's GRU arms (I-022)
   predate the supervision that made routing work. Until that exists, I-023 shows that the supervision works, not that
   the architecture is needed.

## Cross-research synthesis: combinations nobody has tested

Each line names the mechanism, where its pieces come from, and why the combination is new.

- **Program-in-memory: swappable operation semantics.** Store the group's operation table in M8b records instead of
  the core's weights, so the core learns to *apply what it reads* (R-011 cartridges + R-012 protected edits + I-018
  M8b learned ops). Swapping the table (D4 -> S3 -> a new group) would then change the computation without any
  gradient step: gradient-free continual learning in its cleanest form. [speculation] Nobody here or in the sources
  (S-004 continual editing, S-010 plasticity, S-005 product keys) separates *what to do* from *how to execute* this
  way and tests a swap across algebras. M8b's continuous associative read [guarantee: exact recall of linearly
  independent keys] is exactly what makes a dense op table readable mid-traversal.
- **Self-supervised factorisation instead of privileged labels.** Replace op/branch/HALT labels with a latent
  predictive loss (JEPA-style, S-009/R-017): predict the next latent state of an EMA target under intervention
  (swap one record, keep the rest). The factorisation that labels provided would have to emerge because only a
  factored state predicts interventions well. [speculation] Combines R-017 with the I-023 finding; untested anywhere
  on algorithmic extrapolation.
- **Fast/slow states for answer-only learning.** R-001's slow state is a natural home for "which program am I in"
  and the fast state for "where am I"; the answer-only lottery may be the core mixing both in one state.
  [speculation] Cheap to add as one arm next to the self-supervised loss.
- **Hard reflections as a discrete structure prior.** R-005 (Householder b∈{0,2}) and R-024 (Cayley) give exact
  group elements [guarantee: orthogonality, determinant]. Used as the *action* parameterisation in answer-only
  training they remove the continuous search over SO(4) that may cause the lottery. [speculation]
- **Analytic extraction of the learned executor.** scalar-B has 283 parameters (I-023). R-014's reduction applied to
  lucky vs unlucky answer-only seeds shows *what* differs, for free, before any new training. [measured inputs exist]
- **Certified selection for large memories.** If memories grow past what M8b holds, HKV's certified INT8 screen
  (R-009, S-006, merged upstream) gives exact top-k over an external archive with a resident index. [reported +
  guarantee] Only relevant once a task needs K in the thousands.
- **Beyond next-token Transformers.** The I-023 executor already is a non-attention recurrent machine with adaptive
  depth. The decisive comparison is against the strongest classical alternatives at equal supervision, not against
  next-token LMs. [speculation until the baseline in E-A exists]

## The three highest-value experiments

Scored 1-3 (3 = best) on expected information gain (IG), architectural consequence (Arch), how directly it settles a
contradiction (Contra), cost (3 = cheapest) and falsifiability (Fals).

| | Experiment | IG | Arch | Contra | Cost | Fals |
|---|---|---|---|---|---|---|
| E-A | Classical executors under identical factorised supervision | 3 | 3 | 3 | 3 | 3 |
| E-B | Answer-only lottery: forensics, then self-supervised factorisation | 3 | 3 | 2 | 2 | 3 |
| E-C | Program-in-memory: swap operation semantics without gradients | 3 | 3 | 2 | 2 | 3 |

**E-A. Is the architecture needed?** Train GRU, LSTM, a 2-4 layer Transformer and a Universal Transformer with ACT,
parameter- and update-matched, on the exact Exp 2+3 long-grid data with both B (op/branch/HALT) and A (answer-only)
supervision, same gate (joint answer + route + exact STOP, d1-8, novel identities, >=3/4 D4 seeds), plus the
fresh-topology replay. *Falsifies* "the SLRN core is needed for depth extrapolation" if a classical executor passes
with B. If none passes, the SLRN result becomes an architectural one. ~1-2 GPU hours.

**E-B. Why does answer-only training fail on 10/12 seeds?** Step 1 (free): R-014 reduction and representation
probes on the existing checkpoints and training curves (891101/891113 lucky vs the rest): when do op, branch and HALT
become linearly decodable, and from which state component. Step 2: on 8 fresh D4 seeds, answer-only plus one of:
latent predictive loss under record interventions; fast/slow state split; hard-reflection actions. *Gate:* >=6/8
seeds pass the full long-grid gate (baseline 2/12). An arm that does not beat 2/12 is closed.

**E-C. Can memory carry the program?** Train the core with the op table supplied as M8b records (keys = op IDs,
values = group action), on D4 only. Test: (1) D4 with permuted op IDs, (2) S3 and a third group by swapping the table,
no gradient steps. Controls: the I-023 core with semantics in weights (expected to fail the swap), an explicit-slot
table with equal information, and the same core with a frozen random table. *Gate:* >=95 % joint on the swapped
algebra at d1-8 in >=3/4 seeds. This is the first test of "swappable semantic memory independent of the reasoning
core" and of gradient-free continual learning.

**Running now:** Exp 6 (I-026). If M8b shows no edge over the fastest distinct slot and explicit controls, R-003's
efficiency claim retires and M8b's case rests on E-C.

Order: E-A first (cheapest, and it decides how to read everything else), E-B step 1 in parallel (CPU, free),
then E-B step 2 and E-C.
