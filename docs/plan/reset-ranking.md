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
| 1 | [Representation ladder](active-structure.md#representation-ladder), rungs 0–2, open engineering screen | 20 min | It tests mechanisms on a new open fixture, with its own law, support and fits. **It cannot attribute I-037.** It can show whether the J1-style failure recurs under full control. Privileged linear and kernel state probes and a decoder-only refit on frozen E separate accessible information from a composite E/D miss on that support. A same-class realizable reference with achieved training objective and task tails separates optimisation from objective mismatch. | (i) State probes and the decoder-only refit succeed where the learned D failed → information is accessible on that support; this is a readout/recipe problem, so fix it before any AS learner. Probe failure alone leaves loss open unless an equal-code pair needs incompatible answers. (ii) The realizable reference fits but the learned arm's achieved training objective is worse → optimisation. Matched training loss with bad **training** tails → objective mismatch. Bad **validation** tails alone → generalisation is still possible, so no attribution. (iii) Joint beats separate only before the common refit → co-adaptation only. (iv) Exact rung-0 checks fail → engineering fault; stop and fix. A learned hidden-frame fit failing at rung 1 is a result, not a harness fault. |
| 2 | [AS-1](active-structure.md#as-1--observation-efficiency) headroom screen: exact nine-call null, two-call adaptive positive control, then the optimal adaptive policy (posterior-weighted successor costs) vs the best fixed ordering with early stopping, on mean calls at matched recovery (unsolved = cap+1), with EC² and greedy EIG and minimax as a separate worst-case control | 15 min | Purely classical. Where the optimal adaptive policy is computable, it is the ceiling that **any** learned or SLRN policy can at most tie on the matched objective. | Less than 20 % gain of adaptive over the best fixed order → adaptation is worth little on this family; move AS-1 to noisy or continuous observations where the optimum is not computable. A clear gain shows the value of adaptation only. A learned-policy claim then needs headroom against the strongest **feasible** comparator (a priced table/TTT adaptation, EC²) on a family where the optimum cannot be computed. |
| 3 | D1 frozen-map probes on the archived I-037 E2 maps | 15 min | **The only direct J1 attribution.** It covers one closed recipe on two worlds and is conditional on the saved inputs or separate permission for an exact replay of the **development** split. | Retained-but-undecodable versus composite E/D miss for that specific map, with the same limits as rank 1 (i). |
| 4 | [AS-2](active-structure.md#as-2--discovery-through-intervention) intervention twins and unidentifiable fixtures | 10 min | It reuses the AS-1 machinery. The first pass is an engineering check of refusals and witnesses against equivalence-class baselines (S-030). | Whether the checker and baselines already refuse correctly; this sets the bar a learned policy must beat. |
| 5 | [AS-4](active-structure.md#as-4--analytical-model-extraction) extraction arms on ladder-verified charts | 12 min | Only meaningful on a chart that rank 1 shows is correct. SINDy-AE and PySR are the mandatory comparators. | Whether X5-style certified generators beat sparse/symbolic extraction on the same chart, at total cost. |
| 6 | [AS-3](active-structure.md#as-3--representation-transfer) family transfer | 25 min (pilot) | Most expensive and depends on a working acquisition mechanism from ranks 1–2. | Discovery versus recognition; only interpretable once ranks 1–2 establish that acquisition works at all. |
| – | P1 X2 × X5 demonstrator | — | Gated by the steering on independently verified acquisition. | — |
| – | P1 LLM bridge redesign | docs only | It can be designed in parallel, because a design costs no compute. It needs a task the frozen LLM provably lacks, with the seven comparators from the steering. It is kept separate from P0 so that it does not compete for the same evidence. | — |

**Why not the others first.** AS-3 and AS-4 measure the use of a
representation and presuppose that acquisition works. I-037 says it did
not in J1, and rank 1 is the cheapest controlled look at why such a
pipeline fails. AS-1's policy question is independent of representation,
so rank 2 can run in parallel without confounding rank 1.

**Conditional follow-up, not part of D6.** Rung 3 (unknown smooth map)
comes only after rungs 0–2 are read. A rung-3 failure alone cannot
establish non-identifiability. That needs transcript-equivalent
alternative models that disagree on a query. If rung 3 produces such a
pair, AS-2 interventions become the lever.

## D6 · Smallest decisive next experiment

**Representation ladder, rungs 0–2, one CPU core, ≤20 minutes, no GPU and
no training beyond the small fits in the ladder.**

- **Fixture.** The two-dimensional disk state, the noncommuting
  quarter-turn/reflection pair and the controls in the
  [ladder](active-structure.md#representation-ladder). For the x² contrast
  keep the **same eight-feature renderer and mixing Q**, and replace only
  the pre-mixing x² feature by x⁵. This preserves x and t, so width,
  redundancy and mixing are unchanged.
- **Cells (eight).**
  - Rung 0: two laws (continuous rotation; discrete quarter-turn/reflection).
  - Rung 1: the discrete law × two disclosures (frame supplied; frame
    hidden). Both disclosures share one law so they can be compared.
  - Rung 2: two laws × two sensors (x², x⁵).
- **Batch A: pilot controls and closed-form arms** (all eight cells, one fit
  each, expected to take seconds):
  - exact inverse and rollout checker on every cell and both sensors;
  - linear state recovery as the positive control on rungs 0/1 and the
    raw x² sensor only. On x⁵ it is a **diagnostic**: y = t − αx², and
    on the slice t = 0 near the origin the modified features are zero or
    odd in x. So no affine readout can equal −αx² there for nonzero α, and
    an orthogonal Q preserves that obstruction. The realizable positive
    control on x⁵ is a quadratic readout;
  - probe failures on learned codes are reported descriptively;
  - shuffled actions and a broken transform as negatives;
  - raw, PCA, whitened ICA, kernel PCA, kernel ridge (the I-037 winner),
    DMDc, EDMD with the disclosed dictionary, sparse SINDy.
- **Batch B: learned encoders** (the rung-1 hidden-frame cell and the four
  rung-2 cells, one fit each at the AS plan's ≈5 s):
  - reconstruction-only AE;
  - the E2-style AE in arms (a) reconstruct-then-freeze, (b) joint and
    (c) transition gradients blocked at the encoder;
  - an action-conditioned iVAE/TCL-style encoder, **exploratory** only
    (the required assumptions have not been established for this fixture,
    S-030);
  - a Koopman AE;
  - an **O(2)** group encoder, because at width two a quarter turn and a
    reflection cannot both be SO(2) rotations, which commute. A rotation-only
    failure counts as a model-class control (Quessard et al. §4.1);
  - the SLRN geometric encoder with a scale channel;
  - the same-class realizable reference at equal capacity.

  That is 5 cells × 9 learned fits = 45 fits, about 4 min at the assumed
  rate. The closed-form refits are counted separately, once per frozen map
  (45 each): arm (d), the common fresh operator fit; the decoder-only
  refit; and the privileged state probes.
- **Timing rule.** Time the first Batch-B cell (rung 2, discrete law, x²,
  which is always retained) end to end before the rest. If the projection
  exceeds the remaining budget, drop the rung-1 hidden-frame cell first,
  then the x⁵ cells, and record the omissions. If an x⁵ cell is dropped,
  mark the x²/x⁵ contrast for that law **unavailable**. Hard cap: 20 minutes
  wall on one core, 4 GiB. Anything unfinished at the cap is reported
  **INCOMPLETE**, not extrapolated.
- **Decisive because.** Each of the four outcome classes under rank 1
  leads to a different next step, and none of them needs held data. It
  says nothing directly about I-037 (rank 3 does).
  It is an engineering-tier diagnostic on open fixtures. It makes no
  capability claim and gives no held confirmation.
- **Needs.**
  1. codex implements it to the AS plan's common contract, with tests.
  2. One new engineering seed, reserved and collision-checked before use.
  3. The owner's go to run it.

  The AS-1 headroom screen (rank 2) is the natural second run in the same
  CPU session if the owner approves both.
