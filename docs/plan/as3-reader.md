# AS-3 · What survives a rule edit when the reader transfers?

**Completed · [I-056 open result](../results/i056-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · open engineering control.** [Ranking](reset-ranking.md) ·
[AS-3 gates](active-structure.md#as-3--representation-transfer) ·
[Runner](../../slrn/reset_as3_reader.py)

[R-033](../research/ideas/r-033.md) · [R-030](../research/ideas/r-030.md)
· [R-014](../research/ideas/r-014.md) · [S-030](../research/sources/s-030.md)

**Measured.** I-054 supplied a sensor with exact ties. In I-055 even arbitrary words
could leave distinct named rules indistinguishable.

**Hypothesis.** A new measurement
can resolve ambiguity. Does a reusable calibration reduce how often we
need it? Can a stale readout or a familiar law look convincing anyway?
This tests one prerequisite for transfer. There are no source dynamics,
held families, neural fits or claims about a full AS-3 learner.

## Matched inputs

- An observation is Uᵢ + Vⱼ for two slots in an unknown common frame of
  16 mutually orthogonal vectors with squared norm 16. The simulator uses
  Walsh columns 0–7 and 8–15. Solvers may use the geometry. They receive
  neither columns nor the layout, law, phase, channel choice or simulator.
  The admissible frame includes independent exchanges of Uᵢ and Vᵢ.
- For each source name i give two labeled resets (i,i) and (i,i+1 mod 8).
  Freeze the I-054 rational least squares reader and a separate classical
  contrast reader. Charge each 16 source resets once. The bipartite graph
  of calibration pairs is connected, so the 16 sums span the 15-dimensional
  space of all pair sums. An exact linear solution for the first name
  extends to the whole grid. For the other reader the dot product with
  Vₖ₊₁ − Vₖ has unique minimum at k=j. Check all 64 inputs after fitting.
- Each target pays eight diagonal named anchors under a fresh relabeling.
  The nearest anchors give the unordered set of the two names, since
  all norms match. Align a frozen reader on the anchors and recover the
  other name by elimination. Source-free fitting sees only target inputs.
- For each of the three open I-052 layouts use two layers of four.
  A advances the position by one. Both B choices exchange layers.
  One keeps position, the other sends x to phase − x modulo four.
  Cross all four phases with both orders of the B choices in the slots.
  Both actions have matched individual cycle types across the edit.
  Either slot can be the true channel for the entire episode. This makes
  24 passive logs and 48 scored worlds. These are paired diagnostics.
  No statistical independence is assumed.
- The common passive log contains A on all eight starts then B on all
  eight, in public order. Both slot tables must be permutations per
  action. Admit arbitrary such tables, with no law restriction. Prefixes
  0 and 4 leave (8!)² and 4!·8! named models because the first four A
  readings are diagonal. At 16 even knowing the ordered slots cannot
  reveal which is true. Both worlds have byte-identical passive evidence.
  The runner scores both against one shared fit.

## What counts as evidence?

After the fixed log, one paid synchronized repeat executes one named
transition and forces both slots to its true output. The reading then
matches one anchor exactly. This is a stronger sensor operation. Count
it separately, with one transition per repeat. No composition query
or family feedback is available. The only post-log policy takes the
first disagreement in public order and filters exactly.

**Primary diagnostic.** Compare exact named coverage at 16 and 17 calls,
then repeats until unique per log. Record the conventional 0, 4, 16, 64
ladder with early stopping, plus calls 17–20. A frozen calibration and
an unknown global swap leave two models. One repeat should suffice.
A blind first-slot prediction and a commuting-only selector over scratch
candidates are conditional guesses. Record errors even for unique guesses.
The selector abstains unless exactly one model commutes.

**Mathematical guarantee for scratch certification.** Enumerate orientations of each
unordered reading per action. Keep permutations with a permutation
complement. Check the complete Gram matrix of anchors and readings
against 16 times the number of matching ordered slots. This is necessary
and sufficient because equal Gram matrices induce an isometry between
the spans, extendible to an orthogonal map on the full frame.

As a second check, connect the two names of each discordant reading.
Edges meeting at a name must agree on whether to flip relative to the
true slots. Otherwise their dot product changes. Conversely swapping
both columns at every name of a connected component preserves all
readings and permutations. Each component with an edge gives one bit.
Enumerate all 256 name masks, deduplicate named tables and require exact
agreement with scratch. One synchronized repeat fixes just one such bit.
Thus two or four components here predict two or four repeats. This
second check has access to the simulator slots only for verification.

**Edit and refusal controls.** Compare opposite slot orders at fixed
orientation, layout and phase. Require the submitted A to stay fixed,
B to follow the edit and both mixed orders to follow the new table.
Separately toggle orientation at fixed evidence. Refuse certification
while more than one candidate survives. After all three solvers agree
with truth, verify their common direct export once per world, including
all 992 word/start checks at lengths 2–6, all 64 shortest-path questions
and the I-052 cached workloads. Any inconsistency invalidates the run.

## Decision and cost

Report the competing explanations, target calls, source and target
resets and conditional errors together. At equal unit prices a single
transfer target costs 16 + 8 + 17 observations versus 8 + 16 + c for
scratch with c components. On an evenly balanced stream the expected
saving is two repeats per target before source cost, breaking even at
eight targets. With reset price r and synchronized price s compare 16r
to the sum of (c−1)s. This calculation assumes a shared frame across
targets. It gives no measured speed claim. Timings share passive fits
across twins and checks across identical submissions.

A tie with source contrasts credits calibration reuse. A gain over
scratch alone cannot justify learning. A mismatch with either proof
stops progression. If the checks pass, preserve the paired ambiguity
test for a changed observation map where the cheap contrast can fail,
keeping a feasible independent solver. Reserve the six-state holdout.

## Reproduction

Python 3.12 standard library, one CPU thread, 4 GiB, 720 seconds per
invocation, fresh output paths. No seed. Smoke uses only the identity
layout. Resource interruption leaves an incomplete receipt.

```sh
python -m slrn.reset_as3_reader --smoke --out reader-smoke.json
python -m slrn.reset_as3_reader --open --out reader.json
```
