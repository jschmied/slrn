# I-034f · X4-R Stage B1 frozen localization

**Proposed registration for review before the single draw.** CPU only, train families only.
The inducer is frozen. Only closed-form diagnostic probes are fitted. No B2 run, change
to the I-034 verdict, reopening of the I-034b hold or access to held-out families.

## Question and evidence

[Measured, I-034c](results/i034c-2026-12-31/README.md) found sensitivity to the format of
off-query facts. [I-034d](results/i034d-2026-12-31/README.md) found that adding off-query
words in training failed its 13-record test and hurt W0. [I-034e](results/i034e-2026-12-31/README.md)
restored both sides of all 32 pairs at 100k on both seeds and sizes by masking query-to-word
access in both layers. The direct read alone has not been shown sufficient for failure.

[Hypothesis, R-030](research/ideas/r-030.md). A small subset of layer-2 query heads may
interfere with an already decodable value. This extends I-034e by isolating layers and heads,
probing the two residual updates separately, controlling for accidental endpoint matches and
testing filler interaction. See [Stage B](plan/x4r-stage-b.md), R-011, R-012, S-026 and the
Atlas triage of #158/#159. External results motivate screens only. For example,
[Kim, Table 8](https://arxiv.org/pdf/2512.17325#page=12) reports recency bias in 8 of 11
OPT-1.3B failures. No external percentage sets a threshold here.

## Locked inputs and validation

- Reuse the [I-034e](exp-i034e.md) loader and panel builder. Before exposure verify the
  published I-034c manifest and all 24 SHA-256 pins, strict CPU state keys, shapes, dtypes
  and finiteness. Reuse its construction seed 891823 solely for overwritten weights.
  Run both 891691 and 891692 at steps 1, 4000, 12000, 20000, 28000, 40000, 50000, 60000,
  70000, 80000, 90000 and **100000**. Only 100000 enters the decision.
- Seed **891825** once under the exposure ledger lock. Smoke/tests use **891826** only.
  Check I-034c and I-034d historical input sets as in I-034e. Also require the separately
  logged I-034e file `~/notes/ledger/slrn/i034e/fingerprints-891822.json`, SHA-256
  `26b5da11aa0907789ea7f3202cb183c384d6f4632130cac1058497f7356a2df3`,
  with provenance and 864 distinct sorted hashes. Never regenerate that panel here.
- Use all 32 pilot binding pairs, the untouched query on both sides. Each pair shares a
  query, target and original key set. Preserve I-034e's solver certification, no disclosure,
  table agreement, unique keys and record cap. Hash the visible inputs of **all** constructed
  variants, including padding-aware views. Refuse historical overlap and any overlap
  between base pairs. Save hashes and exclusions. Optional unused I-034e variants may be
  excluded. Any missing primary pair, bad pin, parity failure or collision stops the study.
  Only a report with `complete=true` is usable. No replacement or reroll.
- W3 is M0 with three two-operation words. W0 is M7 with their direct rewrites.
  Each side has seven line records and three anchors. At size 20 append the same seven
  certified fillers to the 13 slots. Use four common orders aligned by original keys
  within each pair at both sizes. All variants, sides and orders stay in their base pair.
  Raw and independent orders are additional unmasked attention descriptions only.
- CPU, deterministic PyTorch, one thread. The unmasked replay with per-head weights
  must reproduce model logits with maximum absolute error below 1e-6. Padded fillers
  must reproduce 13-record logits exactly. Each query head's mass sums to one within
  1e-5. Check every both-layer word and matched control mask against the original
  I-034e query-row replay to below 1e-6. Reject nonfinite logits and probe states.

## Per-seed battery at every snapshot

For each size separately, compare matched A/B draws. A success requires both nine-class
argmaxes equal to the forced target on that draw. Average over orders within pair, then
sum over pairs (out of 32). Count rescues and harms on matched draws before averaging.
For each side also report change in forced eight-way accuracy in pair units and the
two-side mean change in target logit minus best other value logit. Ties use first argmax.

**B1a and B1b.** Mask only the query row, preserving self and all other rows. At W3 block
the three word keys, at W0 their rewritten keys. Matched three-key controls block anchors
at 13 and filler slots 14–16 at 20. Run all heads in both layers, all heads in each single
layer, then each single head and each complement of one head in that layer. Leave the other
layer untouched in every single-layer test. Head indices run from 0 to 3. Report all
screens including discordant ones. The base is the same unmasked format and size.

Use the I-034e contrast labels, including ONE-SIDED at a floor or ceiling, and the same-size
W3 vs W0 margin span. ASSOCIATED requires an absolute both-correct change of at least 8
and both nonzero forced-side changes in its direction. SMALL OBSERVED EFFECT requires
absolute change at most 2 and absolute margin change below 10% of the absolute span,
after the I-034e one-sided check. Other complete contrasts are MIXED. Below 32 is UNRESOLVED.

**B1c.** At the query take the residual after block 1, after adding layer-2 attention
(before its FFN normalization), and after block 2 before final normalization. A layer-1
pre-read query has seen no observations. Fit separate leave-one-base-pair-out linear
probes on the remaining 31 pairs, eight rows per pair (four orders × two sides).
Each held-out prediction uses only other pairs for fitting and scaling. For each point,
size, seed and snapshot report W0→W0, W3→W3 and W0→W3, per-pair and mean top-1 accuracy.
Retain and flag held-out classes absent in the fit. Use float64 training-column z-scores
(population SD floored at 1e-6), centered eight-class one-hot responses, ridge penalty 1
on the summed squared loss, and unpenalized intercept. No tuning. A transfer drop alone
can reflect a code change. Failed linear decoding leaves nonlinear information open.

**B1d.** For unmasked W3 retain correct, abstention and wrong-commit counts separately
per side. On wrong commits compare the value with the distinct word outputs y, anchor
outputs t, their union (primary) and intersection. Remove the target from each set.
For each side the conditional uniform-wrong reference is set size divided by seven.
This is a descriptive benchmark and assumes exchangeable wrong labels. In each pair
sum hits minus expected hits across sides and divide by that pair's wrong-commit count.
Give equal weight to all pairs with at least one wrong commit. Exclude abstentions from
the denominator. Record the support and per-side counts even when every draw abstains.

Require at least 16 informative pairs. On their mean excess use a two-sided 90% Student
interval (sample SD, n−1 degrees of freedom), an approximate pair-level screen. Lock a
practical equivalence margin of **±0.15** in hit probability, about one wrong symbol's
chance mass. ABOVE requires the lower bound strictly above +0.15. EQUIVALENT requires
the entire interval strictly inside (−0.15, +0.15). All other outcomes, including low
support and contact within 1e-12 of a boundary, are UNRESOLVED. Only the union drives the choice.
These are exploratory thresholds with limited power, without a population or
multiple-comparison claim.

**B1e.** Report unmasked W0 and W3 query attention by layer, head and order type,
including total mass on the seven line records, role means per slot and self. Absent
roles are null. Mass can rise mechanically after masking. No mass criterion selects B2.

**B1f.** At 20 records block all seven filler slots, all three word slots, both sets or
neither on the query row in both layers. Also report the W0 rewrite control. Interaction
in pair units is (joint − fillers only) − (words only − neither), computed within pairs
then summed. This tests access at fixed length. Visible count and content still covary.

## Decision at 100k

The following thresholds are design choices for a conservative intervention screen.
They make no causal diagnosis. Apply the full rule independently at each size and seed.

1. Require W0 at least 26/32 and W3 at most 24/32. A quiet mask has at most 2 rescues
   and at most 2 harms. A clean schedule has quiet W3 controls, W0 rewritten masks and
   W0 controls. Require clean both-layer, layer-1 and layer-2 schedules. Both-layer and
   layer-2 word masks must each be positively ASSOCIATED. Layer 1 must be quiet.
2. Require clean single and complement schedules for every layer-2 head. Implicate a head
   if its single mask is positively ASSOCIATED and leaving it enabled loses at least 8
   successes relative to masking all layer-2 heads. Each remaining head needs a quiet
   single mask and absolute leave-enabled loss at most 2. Require one or two implicated
   heads, the same set across sizes within a seed. Head indices may permute across seeds.
3. Require W0→W0 accuracy at least 75% at all three points and W3→W3 at least 75% after
   block 1, at most 50% after layer-2 attention and at most 50% after block 2.
   Require absolute W3 filler interaction below 8 at size 20.
4. Only if all checks pass and both seeds at both sizes agree, ABOVE suggests **SPARSEMAX**
   on the layer-2 query row, EQUIVALENT suggests **GATE_65** on its attention update.
   Every other result, including an inconclusive copy test, means **UNRESOLVED / no B2**.
   A smoke report always returns UNRESOLVED.

## Boundary for a future B2 registration

B1 authorizes no training. A separate registration must lock a single arm versus the
unchanged 100k recipe on two fresh dev seeds. Sparsemax has no added parameters.
The scalar gate from query and attended mean needs an **explicit exception** for
2 × 32 + 1 = 65 added parameters. Without the exception the gated branch cannot run.
Keep exposure, data and abstention requirements unchanged. Use the independent
configurations in the [plan](plan/x4r-stage-b.md) and verify compositional holdout
after relabeling. At each size 13 and 20 on each seed require W3 common-order
both-correct gain ≥8/32, W0 loss ≤2/32 and the I-034d baseline competence and ceiling
checks. Retain all pilot slices, no loss in ambiguous abstention and lock absolute
d2 floors before B2, naming exact vs forced. [Pilot](results/x4r-pilot-2026-12-30/README.md)
100k d2_hop1 exact was 128/128 and 127/128, forced 128/128 on both. The I-034d baseline
891816 reached just 1/128 exact. B1 never lifts the I-034b hold.

## Operation

Run `python -m pytest -q tests/test_i034f.py tests/test_research_atlas.py` first.
On the checkpoint host, `python -m slrn.i034f --smoke --out <new-smoke-file>` uses
four pairs and all checkpoints. After review only, the owner runs
`python -m slrn.i034f --exposure-log <shared-exposure-ledger> --out <new-study-file>`.
The exclusive lock covers the reservation and prior-draw checks, exclusive output
creation, append and fsync of the DRAWN line before panel construction. A later
failure consumes the exposure. Retain any partial file and report the failure.
