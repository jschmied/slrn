# X4-R Stage B: minimal next-stage design (draft, 2026-12-31)

Owner steering 2026-12-31, P1 deliverables 3-4. Design only: nothing here is registered, drawn or queued. Inputs:
[X4-R pilot](../results/x4r-pilot-2026-12-30/README.md), [I-034c](../results/i034c-2026-12-31/README.md),
[I-034d](../results/i034d-2026-12-31/README.md), [I-034e](../results/i034e-2026-12-31/README.md); RFC triage carried in from
#158 and #159 (Atlas RFC table). The I-034 verdict and the I-034b confirmation hold stand. Train families only; the I-034
held-out panel stays sealed.

## What is known

- The untouched 7-of-8 query in d2 binding-swap pairs fails when three two-operation words are present (W3), and is solved
  when the same facts are direct records (W0) (I-034c).
- Training on off-query words does not fix it at 13 records and costs W0 performance (I-034d).
- Blocking only the **query row's** attention to the three word slots, in both layers, restores it at 100k (0 -> 32 and
  6 -> 32 of 32 pairs at 13 records; 0 / 7.5 -> 32 at 20). Matched anchor and filler masks do not (I-034e). Blocking direct
  query-to-word attention was sufficient to restore the answer on that panel, so direct access is necessary for the failure
  there; whether it is sufficient with relay removed is untested. Relay through other records is not excluded, and count and
  visible fillers still change together.
- Model: the 2-layer transformer-inducer (d 32, 4 heads, one slot per record, query at position 0).

The mechanism is localized to an access channel, not yet to a layer, a head or a failure type (selection, binding,
composition or readout). The steering asks for the mechanism before any intervention, so Stage B has a frozen step B1 and,
depending on its outcome, a single training change B2.

## B1: frozen localization (existing I-034c checkpoints 891691/891692, CPU, no training)

Fresh train-family panel seed, reserved and collision-checked as for I-034e. Primary snapshot 100k; every other snapshot
descriptive.

| id | test | separates |
|---|---|---|
| B1a | Query-row word-slot mask in layer 1 only vs layer 2 only (I-034e masked both) | which layer's read carries the failure |
| B1b | Per-head query-row mask in the responsible layer (4 heads, one at a time and leave-one-in) | single head vs distributed |
| B1c | Linear probe on the query state after layer 1 and after layer 2, for the target value; fit on W0 contexts of a disjoint dev split, calibrated on held-out W0 and scored on W3. A W3 drop is read only at layers where the held-out W0 probe is accurate (from #159; a first screen only, nonlinear decodability stays open) | value present but overwritten (readout) vs not linearly decodable at the query |
| B1d | Wrong-commit accounting: for W3 errors, how often the committed value equals a word's output y or an anchor's output t | copying a word endpoint (selection) vs other errors |
| B1e | Query attention mass on the 7 line records per layer, W0 vs W3 vs W3 masked | whether word slots draw mass away from the relevant records |
| B1f | Joint masks word slots x fillers at 20 records, interaction contrast (from #159) | whether the word-slot effect depends on filler access; count and filler content still vary jointly |

Controls as in I-034e: unmasked replay parity < 1e-6, masked-filler parity, exact solver on both pair sides, attention mass
sums to 1. Labels stay descriptive (ASSOCIATED / SMALL / MIXED / UNRESOLVED); B1 assigns no causal label on its own.

## B2: one training change, chosen by B1 (two fresh dev seeds, train families)

| B1 outcome | reading | B2 intervention (one arm vs the unchanged recipe) |
|---|---|---|
| One layer, few heads; probe shows the value before that layer's read; wrong commits copy word endpoints | selection: the query reads the wrong records | **Sparse query read**: sparsemax/entmax on the query row of that layer only (no new parameters) |
| As above, but no endpoint copying and the value is lost after the read | readout interference | **Relevance-gated update**: a scalar gate on the query's attention update in that layer, from (query, attended mean); about 2d + 1 = 65 parameters, reported |
| Neither a layer-2-only word mask (B1a) restores the answer nor the calibrated probe decodes it on W3 | possibly not assembled (a failed linear probe leaves nonlinear decodability open) | No routing change. Report it and return to design: a structured-binding change needs its own review |
| Distributed over both layers and all heads | unresolved | No B2; report the frozen result |

Constraints from the steering, all binding: no added capacity beyond the stated gate, no change in training exposure or data,
no reduction in abstention, the same 100k recipe, the same checks.

**Evaluation of B2** (fresh panel, train families):
1. Independent distractor configurations: word counts 0-3, 13 / 14 / 20 records, word positions early and late, fillers
   visible or masked.
2. Preserved capability: every train-family check slice of the pilot, including the d2 queries that need the words, and the
   ambiguous slices' abstention.
3. Held-out compositions within train families: word combinations never seen in training.
4. Proposed decision (to be locked at registration): untouched-query gain >= 8 of 32 pairs at both 13 and 20 records on both
   seeds; W0 not more than 2 below the unchanged recipe (I-034d's off-query arm fell from 32 to 20.5 and from 30.25 to 0);
   the unchanged recipe meets the I-034d baseline competence checks; d2 slices within 2 points of the unchanged recipe;
   ambiguous abstention not lower than the unchanged recipe.

## Prior art

Attention routing by dedicated heads in symbolic variable binding (Wu, Geiger and Millière, ICML 2025); binding heads that
attend to distractors about as much as to the bound value (2026 preprint, single model); mis-attention as the main source of
in-context errors (2025 preprint); sparse attention normalizers (sparsemax, Martins and Astudillo 2016; entmax, Peters et al.
2019); learned information gating against distractors (InfoGating, 2023). What would be new: localizing the distractor failure
in a small fully controlled rule-induction model with exact solver labels, then testing one parameter-free routing change
against matched distractor configurations and preserved word-dependent queries.

## Cost and information gain

| step | cost | information |
|---|---|---|
| B1 (6 frozen tests, 2 seeds x 12 snapshots) | under 0.5 CPU-h (I-034e's frozen study ran all 24 snapshots in 96 s on CPU; the probe fits add to that) | names the layer and head, and separates selection, readout and binding; decides whether B2 is a routing change at all |
| B2 (2 seeds x 2 arms, 100k updates) | about 1 GPU-h (I-034d's comparable run took 40 min) | whether one minimal change fixes the failure without losing word-dependent queries; a positive result is the precondition for lifting the I-034b hold |

B1 alone can end the line cheaply: if the value is never assembled, no routing change is justified.
