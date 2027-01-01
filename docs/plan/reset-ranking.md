# Steering 2027-01-02 · ranking and smallest decisive next experiment (D4, D6)

[Owner steering](steering-2027-01-02.md) · [RD-J1 analysis, D1](rd-j1-causal-analysis.md)
· [Prior art, S-030, D2](../research/sources/s-030.md) · [AS plan, D3](active-structure.md)
· [R-033, D5](../research/ideas/r-033.md)

**Proposal, 2027-01-02.** Rankings are judgements about expected
information, not results. Costs are the unmeasured ceilings from the
[AS plan](active-structure.md#gates-and-price). No seed, run or training
allocation follows from this page.

## D4 · Ranked by expected information per cost

The ranking asks one question per candidate: how many plausible outcomes
would change what we do next, and how cheaply do we learn which one holds?

| Rank | Experiment | CPU ceiling | Why this rank | Outcomes that change the plan |
|---:|---|---:|---|---|
| 1 | [Representation ladder](active-structure.md#representation-ladder), rungs 0–2, with the joint vs separate arms (a)–(d) at rung 2 | 20 min | Rung 2 rebuilds J1's sensor (triangular warp, eight-channel view with x²) on an **open** fixture with privileged state diagnostics. This lets it separate most of the six D1 hypotheses, which the archive cannot do. A realizable reference at equal capacity separates optimisation from objective and principle. | (i) Explicit inversion and linear recovery pass but learned encoders miss initial reconstruction → recipe/objective failure, not principle; fix the recipe before any AS learner. (ii) Rung 2 passes, then rung 3 fails → identifiability of unknown maps is the wall; AS-2 interventions become the main lever. (iii) Joint beats separate only before the common refit → co-adaptation only. (iv) Rung 0–1 fail → engineering fault; stop and fix. |
| 2 | [AS-1](active-structure.md#as-1--observation-efficiency) headroom screen: exact nine-call null, two-call adaptive positive control, memoized minimax vs best fixed order vs greedy EIG/EC² on the coupled 4-cycle/transposition prior | 15 min | Purely classical. It bounds the gain that **any** learned or SLRN query policy could get on this family before anything is trained. | Less than 20 % headroom of optimal adaptive over the best fixed order → no learned-policy claim on this family; move AS-1 to noisy or continuous observations. Clear headroom → price a DAD-style and an SLRN policy against EC²/minimax. |
| 3 | D1 frozen-map probes on the archived I-037 E2 maps | 15 min | Directly attributes the I-037 miss, but only for one closed recipe on two worlds. It needs an exact replay of the I-037 **development** split, which requires a separate permission. | Retained-but-undecodable vs lost information for that specific map. It is useful mainly as a cross-check of rank 1. |
| 4 | [AS-2](active-structure.md#as-2--discovery-through-intervention) intervention twins and unidentifiable fixtures | 10 min | It reuses the AS-1 machinery. The first pass is an engineering check of refusals and witnesses against equivalence-class baselines (S-030). | Whether the checker and baselines already refuse correctly; this sets the bar a learned policy must beat. |
| 5 | [AS-4](active-structure.md#as-4--analytical-model-extraction) extraction arms on ladder-verified charts | 12 min | Only meaningful on a chart that rank 1 shows is correct. SINDy-AE and PySR are the mandatory comparators. | Whether X5-style certified generators beat sparse/symbolic extraction on the same chart, at total cost. |
| 6 | [AS-3](active-structure.md#as-3--representation-transfer) family transfer | 25 min (pilot) | Most expensive and depends on a working acquisition mechanism from ranks 1–2. | Discovery versus recognition; only interpretable once ranks 1–2 establish that acquisition works at all. |
| – | P1 X2 × X5 demonstrator | — | Gated by the steering on independently verified acquisition. | — |
| – | P1 LLM bridge redesign | docs only | It can be designed in parallel, because a design costs no compute. It needs a task the frozen LLM provably lacks, with the seven comparators from the steering. It is kept separate from P0 so that it does not compete for the same evidence. | — |

**Why not the others first.** AS-3 and AS-4 measure the use of a
representation and presuppose that acquisition works. I-037 says it did
not in J1, and rank 1 is the cheapest way to learn why. AS-1's policy
question is independent of representation, so rank 2 can run in parallel
without confounding rank 1.

## D6 · Smallest decisive next experiment

**Representation ladder, rungs 0–2, one CPU core, ≤20 minutes, no GPU and
no training beyond the small fits in the ladder.**

- **Fixture.** The two-dimensional disk state, the noncommuting
  quarter-turn/reflection pair and the controls in the
  [ladder](active-structure.md#representation-ladder). Rung 2 includes the
  J1-style eight-channel sensor with the x² channel and its ablation.
- **Arms.** Raw, PCA, kernel ridge (the I-037 winner), EDMD/DMDc with the
  disclosed dictionary, sparse SINDy, a reconstruction-only autoencoder,
  the E2-style dynamics-aware autoencoder, a Quessard-style group encoder
  (S-030) and the SLRN geometric encoder. At rung 2, also the joint vs
  separate arms (a)–(d), the realizable reference at equal capacity,
  shuffled actions and a broken transform.
- **Decisive because.** Each of the four outcome classes under rank 1
  leads to a different next step, and none of them needs held data.
  It is an engineering-tier diagnostic on open fixtures. It makes no
  capability claim and gives no held confirmation.
- **Needs.**
  1. codex implements it to the AS plan's common contract, with tests.
  2. One new engineering seed, reserved and collision-checked before use.
  3. The owner's go to run it.

  The AS-1 headroom screen (rank 2) is the natural second run in the same
  CPU session if the owner approves both.
