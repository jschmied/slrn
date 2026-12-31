# I-034g · Which path carries the first query read?

Draft for review. The [paired design, section A](plan/x4r-layer1-x5-cd.md)
defines the hypotheses, prior art, interventions and interpretation. The rules below
fix the screen before exposure. I-034b stays on hold and I-034f stays unresolved.
No training, held-out families, checkpoint selection or B2 authorization.

## Inputs and run

Use one CPU thread and the frozen I-034c 100k models 891691 and 891692.
Verify the I-034e manifest and checkpoint pins, I-034f historical inputs and the
published I-034f report digest before drawing. Use the unchanged I-034e builder
and exact validation. Require 32 complete train-family 7-of-8 A/B pairs and
reject historical or cross-pair visible collisions. Use all four common orders
per size (13 and 20). Pair W3 and W0 by base pair, order, original key and side.

Run `python -m slrn.i034g --smoke --out smoke.json` with the pinned artifacts.
Smoke uses four pairs from 891826 and cannot nominate a path. Formal execution
requires a reviewed source change pinning a fresh reserved seed. Replace `--smoke`
with `--exposure-log PATH`. The runner claims a new file and records DRAWN under
the ledger lock before panel construction. Preserve partial reports on failure.
Never redraw. Estimated 0.25–0.75 CPU-hours.

## Interventions and checks

In each direction patch the projected first query update and separately its
post-FFN state. Cross all eight combinations of layer-2 query and self-key (S),
self-value (V) and residual input (R). Split S into Q alone and self-key alone.
Keep recipient record projections fixed. Exchange records alone and then all rows.
Exchange individual first-layer head outputs before projection, heads 2+3 together
and all four. Repeat single-head, leave-one-in and all-head direct masks on the
three affected slots and the I-034f anchor or filler controls. Cross all-head direct
blocking with each relay block separately. Incoming retains query and self at the
affected rows. Outgoing blocks other record rows from reading affected keys.

Abort on nonfinite logits, nonzero blocked mass, attention sum error ≥1e-5,
mismatched masked-filler inputs, or max absolute error ≥1e-6 in a separate float64 audit (double model copy,
double floating inputs, boolean masks) for native forward and replay,
same-input sham, update/state/all-head/SVR equivalence, full recovery,
V/R/VR weight invariance or relay-only first query invariance.

Use fp32 for all measurements. At every logit identity above require identical
eight-class forced predictions, nine-class argmax and per-pair both-correct
counts within fp32. Preserve the absolute bound for non-logit identities.
Report baseline max absolute differences in fp32 and float64 separately.
A trained-model smoke check showed fp32 summation differences above 1e-6 on
logits near 20. The double audit tests the wiring independently of that rounding.

## Report and decision

Archive both-correct indicators by pair and order, raw rescues and harms,
side forced counts, wrong commits, abstentions, mean target margins and headwise
mean slot weights, seven-line sum, self and conditional line share. Undefined
conditional shares cannot support selection. Sum order averages over pairs.
Orient gains and forced deltas toward W0 in both directions. Use 2,000 shared
paired bootstrap draws of base pairs (100 smoke), percentile 95% intervals.
Report factorial marginal gains on every background and SR and head 2+3 interactions.

Require the same label in both directions at both sizes on both models.
Require W0 ≥26, W3 ≤24 and gap ≥8. Require W3 direct single-head gain and
all-minus-leave-one-in gain ≥8 for head 1 on 891691 and head 2 on 891692,
and head exchange ≥8 in each direction. Require quiet W0 masks and all matched
controls (each of rescues and harms ≤2). Absolute relay gain or relay × direct
interaction ≥8 vetoes. SVR must gain ≥8 with positive forced changes on both sides.
A candidate gains ≥8, within 2 of SVR, with every marginal positive and range <8.

- Residual requires quiet S, V and SV.
- Selection requires quiet R, V and RV. Head-mean line mass must move ≥0.05 toward
  the donor given separation ≥0.10 and conditional share must move toward it too.
- Otherwise report unresolved. Inspect V, joint, relay and record-only effects
  descriptively. A hybrid state can be off distribution.

Log pre-softmax first-layer best word and self ranks (strictly higher valid logits
plus one), self and best-line win rates, and the fraction of line logits above
the best word per head. For a future sparsemax proposal require selection and all
seven lines strictly above all three words on ≥75% of W3 rows in each implicated
head and size. This prospective screen cannot establish that sparsemax will help.

## Four descriptive readings

Report all four side by side for each recipient, checkpoint and size in fp32.
W3 receives W0 and W0 receives W3. These readings can coexist and add no gates.
Report SV, SR and VR differences of differences with the third switch off and
the three-way interaction SVR − SV − SR − VR + S + V + R relative to baseline.
Read them alongside the switch marginals, head interaction and relay contrasts.

1. **Layer 1 selects the wrong information.** Compare direct and matched masks,
   head exchanges and pre-softmax rankings. A mask changes normalization too.
2. **Layer 1 encodes the wrong information.** Compare V, R, VR and whole-query
   effects with the record exchange. These identify content paths without
   establishing which fact the representation encodes.
3. **Layer 1 destroys a distinction.** Reuse [I-034f B1c](exp-i034f.md) exactly
   on post-block-1 query rows. Fit and scale leaving out the whole pair.
   Report recipient on original and on patch, donor on patch, and patch on patch.
   Retain absent-class flags. A whole query patch copies the donor row by
   construction, so the last two agree. Transfer failure can reflect different
   codes. The pre-read query has no records, and weaker linear decodability
   alone cannot establish destruction of previously available information.
4. **Layer 1 interferes with layer-2 selection.** Compare S, Q and K alone,
   joint gains and per-head line, conditional and self shares. A changed self
   weight alone leaves record reranking unresolved.
