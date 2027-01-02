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
descriptive. All variants are grouped by base pair, as in I-034e.

Architecture constraint: before layer 1 the query state is only `q_proj(query) + pos[0]`; it has read no record. A "value
present before the read" test is therefore only possible for the **layer-2** read. If B1a implicates layer 1, B1 reports it and
B2 does not apply (a layer-1 design needs its own test).

| id | test | separates |
|---|---|---|
| B1a | Query-row word-slot mask in layer 1 only vs layer 2 only (I-034e masked both) | which layer's read is needed for the failure |
| B1b | Per-head query-row mask in the implicated layer (4 heads, one at a time and leave-one-in) | single head vs distributed |
| B1c | Linear probe for the target value on the query state at three points: after the layer-1 block (the input to the layer-2 read), after the layer-2 attention sublayer, after the layer-2 block. Fit on a disjoint dev split; report W0 -> W0, W3 -> W3 (both held out) and W0 -> W3. A drop is read only where the matching held-out probe is accurate; W0 -> W3 alone can reflect a change of code, not a loss of information (from #159; a first screen, nonlinear decodability stays open) | value available before the layer-2 read, lost in its attention sublayer or in its FFN, or not linearly decodable |
| B1d | Wrong-commit accounting: for W3 errors, how often the committed value equals a word's output y or an anchor's output t, against a conditional chance baseline (the distinct non-target y / t values among the 7 wrong symbols, with overlaps and abstentions counted) | copying a word endpoint vs other errors |
| B1e | Query attention mass on the 7 line records per layer, W0 vs W3, unmasked only. Mass after masking is renormalized and can rise mechanically, so it is descriptive | whether word slots draw mass away from the relevant records |
| B1f | Joint masks word slots x fillers at 20 records, interaction contrast (from #159) | whether the word-slot effect depends on filler access; count and filler content still vary jointly |

Controls as in I-034e: unmasked replay parity < 1e-6, masked-filler parity, exact solver on both pair sides, attention mass
sums to 1. Labels stay descriptive (ASSOCIATED / SMALL / MIXED / UNRESOLVED); B1 assigns no causal label on its own.

## B2: one training change, if B1 supports one (two fresh dev seeds, train families)

The rows below are **intervention hypotheses**, not diagnoses. Any B1 outcome not covered by a row, conflicting between B1
tests, or differing between the two seeds defaults to UNRESOLVED and no B2.

| B1 outcome (both seeds) | hypothesis | B2 arm (one arm vs the unchanged recipe) |
|---|---|---|
| Layer 2 implicated (B1a), few heads (B1b); probe accurate before the layer-2 read and lost after its attention sublayer (B1c); endpoint copying above chance (B1d) | the layer-2 query read selects the wrong records | **Sparse query read**: sparsemax on the query row of layer 2 only (no new parameters) |
| As above, but endpoint copying at chance | the layer-2 read mixes in word content that interferes with readout | **Relevance-gated update**: a scalar gate on the query's layer-2 attention update, from (query, attended mean); 2 x 32 + 1 = 65 added parameters, reported |
| Neither a layer-2-only word mask (B1a) restores the answer nor the held-out probes decode it | possibly not assembled (a failed linear probe leaves nonlinear decodability open) | No routing change; return to design. A structured-binding change needs its own review |
| Layer 1 implicated, or distributed over both layers and all heads | unresolved | No B2; report the frozen result |

Constraints from the steering, all binding: no added capacity except the 65 gate parameters in the gated branch, no change in
training exposure or data, no reduction in abstention, the same 100k recipe, the same checks.

**Evaluation of B2** (fresh panel, train families):
1. Independent distractor configurations: word counts 0-3, 13 / 14 / 20 records, word positions early and late, fillers
   visible or masked.
2. Preserved capability: every train-family check slice of the pilot, including the d2 queries that need the words, and the
   ambiguous slices' abstention.
3. Held-out compositions within train families: word combinations never seen in training, verified as held out after
   relabeling.

**To be locked at registration** (proposals only): one normalizer (sparsemax); quantitative criteria for implicating a layer,
a head and a probe drop; the primary metric as W3 both-correct gain in common orders, out of 32 pairs, per record count (13, 20)
and per seed, with a gain of >= 8; W0 not more than 2 pairs below the unchanged recipe (I-034d's off-query arm fell from 32 to
20.5 and from 30.25 to 0); the unchanged recipe meeting the I-034d baseline competence checks; absolute d2 floors set from the
pilot at 100k (d2_hop1 exact 128/128 and 127/128, forced 128/128 on both seeds; the floor names exact or forced), not only "no worse than the unchanged recipe" (I-034d's base 891816 scored 1/128 on
d2_hop1 exact); ambiguous abstention not lower than the unchanged recipe.

## Prior art

- Attention routing by dedicated heads in symbolic variable binding: Wu, Geiger and Millière, "How Do Transformers Learn
  Variable Binding in Symbolic Programs?" (ICML 2025, [arXiv 2505.20896](https://arxiv.org/abs/2505.20896)).
- Causal head screens for composed tasks differ across 1B-class model families: Xu, "Pattern Selectivity is Not Task-Causal
  Structure" (2026 preprint, [arXiv 2606.05378](https://arxiv.org/abs/2606.05378)).
- In-context prior knowledge interferes through attentional mis-routing (72.7 % recency bias) rather than output competition:
  Kim, "Task Schema and Binding" (2025 preprint, [arXiv 2512.17325](https://arxiv.org/abs/2512.17325)).
- Sparse attention normalizers: sparsemax (Martins and Astudillo 2016); entmax (Peters et al. 2019).
- Learned information gating against distractors: InfoGating (2023, [arXiv 2303.06121](https://arxiv.org/abs/2303.06121)).

What would be new: localizing the distractor failure in a small fully controlled rule-induction model with exact solver labels,
then testing one minimal routing change (parameter-free sparse read, or a 65-parameter gate) against matched distractor
configurations and preserved word-dependent queries.

## Cost and information gain (estimates)

| step | cost | information |
|---|---|---|
| B1 (6 frozen tests, 2 seeds x 12 snapshots) | under 0.5 CPU-h (I-034e's frozen study ran all 24 snapshots in 96 s on CPU; the probe fits add to that) | which layer and head the failure needs, whether the value is available before the layer-2 read, and whether B2 has a supported hypothesis at all |
| B2 (2 seeds x 2 arms, 100k updates) | about 1 GPU-h (I-034d's comparable run took 40 min plus 1 min verify) | whether one minimal change fixes the failure without losing word-dependent queries; a positive result is the precondition for lifting the I-034b hold |

B1 alone can end the line cheaply: if it supports no hypothesis, no routing change is justified.
