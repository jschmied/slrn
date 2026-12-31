# I-034d: off-query two-operation words in X4-R training, 2026-12-31

Registration: [docs/exp-i034d.md](../../exp-i034d.md). Runner `slrn/i034d.py` at `dc841e2`, GB10 CUDA, 09:55-10:36 (run 40 min,
verify 1 min, both rc 0; the verify pass reproduced the decision). Development seeds 891815/891816, fresh panel 891817; train
families only. The I-034 verdict, the I-034b hold and the I-034c results stand. Files: `report.json`, `manifest.json` (binds every
artifact by SHA-256); `SHA256SUMS` covers the whole output root, including checkpoints and logits kept in the ledger.

## Decision: NOT SUPPORTED

Primary read at 100k, common orders, untouched query correct on both sides of the binding pair (mean of 32):

| seed | arm | 13 records W0 | 13 records W3 | 20 records W0 | 20 records W3 |
|---|---|---|---|---|---|
| 891815 | base | 32.00 | 0.00 | 32.00 | 0.00 |
| 891815 | offq | 20.50 | 1.00 | 29.00 | 29.25 |
| 891816 | base | 30.25 | 0.00 | 29.00 | 0.00 |
| 891816 | offq | 0.00 | 0.00 | 32.00 | 32.00 |

Registered criteria per seed: gain W3(offq) - W3(base) = +1.00 (891815) and 0.00 (891816), against >= 8. The gain fails on
both seeds. Baseline competence and ceiling hold on both (base d1_7of8 exact 128 and 125 of 128; W0(base) 32.00 and 30.25;
W3(base) 0.00 on both). That is the registered **NOT SUPPORTED**.

Both seeds also fail zero-word non-regression: W0(offq) is 20.50 against 32.00 and 0.00 against 30.25. The gap criterion holds
on both. Guards: 891815 fails the ambiguity guard (d1_partial_ambig wrong commits 11 for offq against 0 for base); 891816 passes
every guard.

## Descriptive

- **Record count.** The offq models answer the binding contexts at 20 records, words or no words (29.25 and 32.00 of 32 at W3),
  and fail them at 13 records even without words (891816 W0: 0 of 32, abstaining on all 128 queries per side; 891815 W0 20.50).
  The base models show no such dependence: W3 is 0.00 at both sizes and W0 is 29-32 at both sizes. At 13 records, three words
  still cost offq 891815 19.5 of its 20.5 pairs.
- **Side counts at 13 records, W3** (forced / abstain / wrong of 128 per side): base 891815 9-15 / 60 / 68; offq 891815 53-62 / 60 /
  59-64; base 891816 8-17 / 126-128 / 0-2; offq 891816 5-11 / 60-61 / 67-68. The offq models' W3 errors at 13 records are mostly
  wrong commits, not abstentions.
- **Singles at 100k** (original fresh panel, of 128): d1_7of8 exact base 128 / 125, offq 122 / 128; d2_hop1 forced/exact base 128/128
  and 38/1, offq 128/127 and 127/127. The base 891816 model had not acquired d2_hop1 at 100k; its offq twin had.
  Ambiguous abstentions d1_partial_ambig: base 128 / 123, offq 117 / 125.
- **Offq-format singles** (in-distribution for offq only): d1_7of8 exact base 0 / 1 (they abstain on 128 / 127 of 128), offq 115 /
  128.
- **Trajectory** (13-record W0 / W3, then 20-record W0 / W3, both-correct of 32), offq 891816: 2/0/8/6 at 80k, 2/0/24/24 at 90k,
  0/0/32/32 at 100k. offq 891815 peaks at 50k (30/5/30/27). Base 891816 reaches W0 28-30 only from 90k.

**Reading.** In this setup, training on fact-preserving off-query words does not make 13-record binding contexts robust to the
words, and it costs zero-word performance at 13 records. The same models solve the 20-record contexts almost perfectly, with or
without words. The registered hypothesis (off-query words teach that a word is not evidence about the query) is not supported.
The strong dependence on visible record count in the offq models is a new observation from two seeds. This run does not explain
it. It goes to the frozen I-034e study (F3: record count, filler content and slot position separated) as a descriptive input.
I-034d itself makes no further claim.
