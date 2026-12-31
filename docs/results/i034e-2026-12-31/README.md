# I-034e: frozen paired sensitivity study of the X4-R distractor failure, 2026-12-31

Registration: [docs/exp-i034e.md](../../exp-i034e.md). Runner `slrn/i034e.py` at `e1523c3`, GB10 CPU, single draw of panel 891822
at 11:04 under the exposure ledger. Inputs: the I-034c checkpoints of seeds 891691 and 891692, all 12 snapshots each, pinned by
sha256 to the I-034c manifest; init seed 891823. 32 binding pairs, 0 excluded, 0 variant exclusions, F6 eligible on all 32. Replay
parity against `model()` is 0.0 on every snapshot (bar 1e-6), and the masked-filler controls reproduce the 13-record logits bit
for bit. `study.json` is the full report; `SHA256SUMS` binds it. This study changes no verdict or status; it is a paired
sensitivity study, so the labels below say which input changes move the outputs and assign no causal failure label.

## Primary snapshot (100k, common orders, untouched query; both-correct of 32)

SMALL = SMALL OBSERVED EFFECT.

| contrast | 891691 ref -> var | label | 891692 ref -> var | label |
|---|---|---|---|---|
| F1 format (W0 -> W3) | 32 -> 0 | ASSOCIATED | 32 -> 6 | ASSOCIATED |
| F3a fillers visible, W3 (20 records) | 0 -> 0 | ONE-SIDED | 6 -> 7.5 | SMALL |
| F3b gapped placement, W3 | 0 -> 0 | ONE-SIDED | 6 -> 6.25 | SMALL |
| F4 words in slots 1-3, W3 | 0 -> 0 | ONE-SIDED | 6 -> 5.75 | SMALL |
| F4 pos_emb zeroed, W3 | 0 -> 0 | ONE-SIDED | 6 -> 5 | SMALL |
| F6 final op (B b_j -> A q_op) | 0 -> 0 | ONE-SIDED | 24 -> 18.25 | MIXED |
| word slots masked, query row only, 13 (W3) | 0 -> 32 | ASSOCIATED | 6 -> 32 | ASSOCIATED |
| word slots masked, all rows, 13 (W3) | 0 -> 32 | ASSOCIATED | 6 -> 32 | ASSOCIATED |
| anchor control, query row only, 13 (W3) | 0 -> 0 | ONE-SIDED | 6 -> 6.25 | SMALL |
| anchor control, all rows, 13 (W3) | 0 -> 0 | ONE-SIDED | 6 -> 8.5 | MIXED |
| word slots masked, query row only, 20 (W3) | 0 -> 32 | ASSOCIATED | 7.5 -> 32 | ASSOCIATED |
| word slots masked, all rows, 20 (W3) | 0 -> 32 | ASSOCIATED | 7.5 -> 32 | ASSOCIATED |
| filler control (slots 14-16), query / all, 20 (W3) | 0 -> 0 | ONE-SIDED | 7.5 -> 7.25 / 7 | SMALL |

Every W0 contrast (F3a, F3b, F4 slots and positions, all eight W0 access masks) stays at 32 -> 32 (ONE-SIDED) on both seeds.
Rescues and harms are matched-draw counts: the word-slot masks rescue 32 / 26 pairs (13 records) and 32 / 24.5 (20 records) with
0 harms; F1 harms 32 / 26 with 0 rescues. Independent and raw orders give the same word-mask result (0 -> 32 and 6 -> 32 in
both); the 13-record query-only anchor control on 891692 is 6 -> 6.25 (common), 6 -> 6.5 (independent), 6 -> 7 (raw).

By the registration's rule this is **word-slot access sensitive** on both seeds, at 13 and 20 records, on the 100k panel:
blocking the query token's direct attention to the three word slots (both layers) restores every pair, and no matched control
(three anchors at 13, filler slots 14-16 at 20) reaches ASSOCIATED or comes near the full restoration. The control masks are
not inert: on 891692 the query-only anchor mask has 0.5 rescues and 0.25 harms, and the all-row anchor mask 2.5 rescues and 0
harms (MIXED). Record count and visible filler content change jointly in F3a, so they are not separated here. F3a, F3b and F4
(slots, positions) show no net gain on 891691, where W3 is at the floor, and changes of -1 to +1.5 of 32 on 891692.

## Snapshot trajectory (descriptive; word mask at 13 records)

The query-only word-slot mask broadly follows W0 through training: 891691 W0 17.8 / 28.8 / 32 at 12k / 20k / 28k, the masked
W3 17.2 / 28.2 / 30.2, the unmasked W3 at most 1.0 from 12k on. On 891692 it lags in places (24.25 vs W0 30.75 at 50k) and
reaches 30.5 at 40k, 31.75-32 from 60k on, while the unmasked W3 stays at 0-6.
Across snapshots, W3 query-only controls (anchors at 13 records, fillers at 20) changed both-correct by -1.75 to +0.25 of 32 (the -1.75 is the 891691 filler control at 12k: 0.5 rescues, 2.25
harms; at 100k alone the range is -0.25 to +0.25).

## Descriptive readouts at 100k

- Output pattern at W3: 891691 side A has 8.25 forced, 22 abstentions, 10 wrong commits (all high-confidence), target margin -7.3;
  891692 side A has 13 forced, 18.5 abstentions, 7 wrong commits, margin -0.4. At W0 every side is forced with margin about +21.
- Word count (means over the masks with that count): 891691 W0 32, W1 0.3, W2 0, W3 0; 891692 W0 32, W1 23.0, W2 11.6, W3 6.0.
  On 891691 one redundant word added to W0 (14 records, F6) gives 0 of 32 with either arm, mostly by abstention (31-32 of 32
  on side A). The F6 arms change the word's final operation and its output value together.
- Line only (the seven query-operation directs alone): 32 of 32 on both seeds.
- F5 (three-operation words in place of the two-operation words; an input channel unseen in training, so out of distribution):
  891691 2 of 32, 891692 26 of 32.
- F2 field strata (W3 - W0): every stratum is negative on both seeds (891691 -10 to -22, 891692 -7.5 to -18.5); none is spared.
- Query attention, layer 2, common orders (mass per record of the role): 891691 W3 word 0.171, line 0.015, anchor 0.082 vs W0 line
  0.116, rewritten 0.018; 891692 W3 word 0.169, line 0.044 vs W0 line 0.072, rewritten 0.057. The three words take about half of
  the layer-2 query mass at W3. The cosine of the query state W3 vs W0 is 0.67 / 0.45 (layers 1 / 2) on 891691 and 0.62 / 0.45 on
  891692. Attention and cosine are descriptive only.

## What this does and does not show

On the 100k panel of the I-034c checkpoints, the untouched-query failure depends on the query token's direct attention to the
two-operation word records: removing that access restores the answer on every pair, and the matched controls do not. Other
records can still read the words, so a relay through them is not excluded; blocking direct query-to-word attention was enough to
restore every pair on this panel. Record count and visible fillers are not separated (they change together in F3a),
and the other separated properties (placement, slot position, positions) give no net gain at the 891691 floor and at most 1.5 of 32 on 891692. The study
does not say why the words are read (selection, binding or readout), and it does not test the I-034d checkpoints, whose 13-vs-20
record difference stays a separate observation. The result feeds the Stage B design (owner steering deliverable 3); no
intervention is chosen here.
