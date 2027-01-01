# ORL · Certified rule acquisition: research plan (G3)

Owner go 2027-01-01 for the G3 line, starting with ORL-1 from
[RFC #166](https://github.com/jschmied/slrn/issues/166). Base: main `2488164`.
This file is the roadmap. Each stage still needs its own locked design, a codex
review and the seed ledger before it runs. The X4-R and X5-G holds and the I-037
closure stand.

## The question

Can a compact system learn a rule from sparse observations, know when the rule is
determined and when it is not, and hand it to a frozen executor that then does more
than the observations showed? G1 (I-032) executed supplied tables. I-037 found no
blind learner that passes. No validated acquisition result exists yet.

The claim needs three parts, in this order:
1. **Acquisition:** the observations fix the answer, or the system abstains.
2. **Transfer:** the acquired rule runs in the frozen SLRN executor without gold rows.
3. **Advantage:** better capability at matched cost, or at least 2× lower total work,
   than the strongest competent alternative.

Exact classical methods are controls and ceilings, never the mechanism
(owner rule, 2026-12-29). If one dominates, record it and stop
the SLRN-specific claim at that stage.

## Prior art (the baselines each stage must beat)

| Area | Method | Used as |
|---|---|---|
| Finite-group / permutation identification | constrained enumeration, Schreier–Sims, GF(2) rank | exact ceiling ORL-1, RD-2 |
| Passive automaton inference | RPNI state merging, table completion | ORL-1 passive control |
| Active automaton learning | Angluin L*, version-space information gain | ORL-2 control (missing in #166) |
| Learned dynamics | EDMD/DMDc, kernel ridge, SINDy-AE, HAE, GRU | ORL-1 learned controls (I-037 harness) |
| Adaptive halting | ACT, PonderNet | ORL-4 controls |

What would be new is the joint result: certified acquisition, then transfer into a
frozen compact executor, then measured advantage. No single ingredient is new.

## Stages and decision points

### S0 · ORL-1 design (codex, design only)

[ORL-1 design lock](orl-1.md) merges ORL-1 with R-030 RD-1 and reuses
the I-036 refusal checks. S0 contains no draw. The lock separates exact
mask agreement, independent acquisition and comparative advantage.

- **Worlds:** order-8 states with opaque labels and 2–3 opaque actions. Three families:
  elementary abelian (the RD-1 tier), D4 and Q8 permutation actions, and **twin pairs**.
  Twins agree on each action's individual cycle type but differ on mixed words
  (AB vs BA, ABA⁻¹). Planted cases: unidentifiable, contradictory, out-of-family.
- **Preflight:** verify offline that every twin pair exists and is nontrivial, and build
  the identifiability mask from the exact version space. The mask is used for scoring only.
- **Arms at equal observation budget (32/64/128):**
  - observation table;
  - scalar return signatures;
  - signatures plus ordered return probes;
  - duplicate-view and shuffled-probe controls.

  Solvers: exact enumeration/GF(2), RPNI/table completion, kernel ridge, HAE/GRU.
  Complete-table oracle as the ceiling only.
- **Splits:** 4 development worlds, then ≥8 independent held-out worlds. Splits, costs and
  gates are locked before evaluation.
- **Gate (from #166):**
  - ≥95 % of identifiable d1–8 answers and ≥90 % of identifiable d16–64 answers, on ≥7/8 worlds;
  - zero false certainty on the ambiguous or contradictory plants;
  - correct action relabelling.
- **Cost:** CPU only, minutes to about 1 h. No GPU.

### S1 · ORL-1 run (standing order once codex clears it)

Seeds from the ledger after the collision check. One chat line per push or merge.

**Decision after S1:**
- **A.** A learned arm passes the gate on its own, not only through the exact solver → go to S2 and S3.
- **B.** Only exact or classical methods pass (expected) → record the harness as the G3
  acquisition certificate. The SLRN acquisition claim stops. Ask the owner whether S3 may
  continue with the certified rule as input, as a transfer-only test.
- **C.** Nothing passes, or the twins break the harness → fix the observation design
  once, with a new hypothesis, or close.

### S2 · RD-2 / ORL-2: choosing actions (conditional on A)

- **RD-2:** goal solving over GF(2) with a witness or an infeasibility certificate,
  against BFS and the exact solver. Cost C(Q) for Q = 1, 4, 16, 64; report break-even.
- **ORL-2:** active queries at budgets 0/1/2/4/8 against random, balanced, entropy,
  exact version-space gain and L*. Gate: ≥25 % fewer paid observations at equal coverage
  on ≥7/8 worlds. Fold into #159 if the designs are equivalent.

### S3 · ORL-3: transfer into the frozen executor (after A, or B with owner go)

[ORL-3 transfer-only design](orl-3.md) follows the owner-approved B path
after [I-038](../results/orl-1-2027-01-01/README.md). Only enumeration
passed. S2 and the tested acquisition claim stay closed. S3 uses the
exact-certified submissions and the frozen I-032 B6b-A checkpoints.

Serialise the certified rule into an I-032 cartridge (order 8). No gold rows and no branch
labels; a materialised table is charged in bytes and build time. Verify:
- encode/decode, one step and unseen compositions;
- first HIT, a cartridge swap, and retention of untouched rules.

Competitors are the best own-tuned external pipeline and an exact interpreter. Gate:
≥2× total cost at 64 and 1,024 queries at equal risk. Without a native runtime, SLRN gets
no credit. GPU only through the dispatcher, with a separate go.
Gate on total cost C = F + D. Report deployment cost D separately without gating on it.

**[I-039 result](../results/orl-3-2027-01-01/README.md) · TRANSFER_ONLY.**
The owner-approved S3 run passed all execution controls. Both direct
interpreters cost less for every case at both workloads on every block.
Neither C nor D produced a qualifying block. Section 6 leaves 36 external
settings unmeasured. Stop S3 without a speed claim.

### S4 · ORL-4: symmetry-aware HALT (deferred)

S3 established correct transfer. S4 stays closed until a need beyond
clean X1 (I-033) appears and the owner makes a new decision.

### Deferred, not reopened

X4-R, X5-G, RD-J1 variants and kernels: all need a new hypothesis first. R-018 is a
separate owner decision.

## Order and cost

| Stage | Compute | Who | Go needed |
|---|---|---|---|
| S0 | none | codex design, main reviews | covered by the owner's go |
| S1 | CPU ≤ 1 h | main runs | standing order |
| S2 | CPU | codex + main | standing order if the S1 outcome is A |
| S3 | GPU ≤ ~1 h | main | completed under owner go, transfer only |
| S4 | — | — | new owner decision |
