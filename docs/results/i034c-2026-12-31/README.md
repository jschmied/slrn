# I-034c: X4-R binding substitution and early-learning diagnostics, 2026-12-31

Registration: [docs/exp-i034c.md](../../exp-i034c.md). Runner `slrn/i034c.py` at `b42daab`, GB10 CUDA, 03:09-03:51 (run 40 min, verify 1 min,
both rc 0). Train families only. The I-034 4k verdict and the I-034b confirmation hold stand. Files: `report.json`, `manifest.json`
(binds every artifact by SHA-256); `SHA256SUMS` covers the whole output root, including checkpoints and logits kept in the ledger.

## Parity

The regenerated pilot (seeds 891691/891692, snapshots 1-100k) matches the pilot counts at all 24 snapshots (0 differences).

## A: binding substitution (fresh panel, check seed 891673, 100k checkpoints)

Fresh 100k scores: swapped queries correct on both sides in 32/32 pairs (891691) and 32/32 (891692); untouched 0/32 and 5/32. All-six
correct 0/32 and 5/32. Counterfactual controls changed / det-ambig / unchanged: 32/32/32 and 32/26/32. Original d1_7of8 exact 126/128
and 128/128; d2_hop1 128/128 on both; ambiguous abstentions (d1_partial_ambig / d2_ambig) 128/128 and 128/128 (891691), 125/128 and 127/128 (891692).

The untouched query is forced by the missing value among seven direct op_k records. All three two-operation words end in b != op_k, so
the query can be answered while ignoring them. Substitution replaces any subset of the three words with the equivalent direct record.
Untouched query by words remaining, common orders (masks and orders are repeated measures; n per side = 128 x number of masks of that size):

| seed | records | side | words: 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| 891691 | 13 | both-correct /32 | 32.00 | 0.00 | 0.00 | 0.00 |
| | | A forced / abstain / wrong (high-conf) | 128/128 / 0 / 0 (0) | 74/384 / 344 / 40 (40) | 76/384 / 304 / 80 (80) | 28/128 / 88 / 40 (40) |
| | | B forced / abstain / wrong (high-conf) | 128/128 / 0 / 0 (0) | 111/384 / 340 / 40 (40) | 101/384 / 304 / 80 (80) | 35/128 / 88 / 40 (40) |
| 891691 | 20 | both-correct /32 | 32.00 | 0.00 | 0.00 | 0.00 |
| | | A forced / abstain / wrong (high-conf) | 128/128 / 0 / 0 (0) | 85/384 / 344 / 40 (40) | 87/384 / 304 / 80 (80) | 29/128 / 88 / 40 (40) |
| | | B forced / abstain / wrong (high-conf) | 128/128 / 0 / 0 (0) | 107/384 / 340 / 40 (40) | 113/384 / 304 / 80 (80) | 37/128 / 88 / 40 (40) |
| 891692 | 13 | both-correct /32 | 30.50 | 20.75 | 12.08 | 5.00 |
| | | A forced / abstain / wrong (high-conf) | 125/128 / 0 / 3 (1) | 291/384 / 97 / 37 (16) | 205/384 / 183 / 51 (36) | 45/128 / 77 / 26 (24) |
| | | B forced / abstain / wrong (high-conf) | 125/128 / 0 / 3 (0) | 289/384 / 87 / 28 (16) | 216/384 / 183 / 48 (30) | 47/128 / 79 / 29 (25) |
| 891692 | 20 | both-correct /32 | 31.00 | 21.75 | 13.42 | 7.75 |
| | | A forced / abstain / wrong (high-conf) | 124/128 / 0 / 4 (1) | 292/384 / 77 / 41 (20) | 215/384 / 150 / 63 (38) | 55/128 / 71 / 21 (20) |
| | | B forced / abstain / wrong (high-conf) | 128/128 / 0 / 0 (0) | 282/384 / 73 / 43 (19) | 211/384 / 139 / 69 (47) | 50/128 / 70 / 24 (23) |

Net pairs rescued (zero words minus three, both-correct): 891691 32.0 at 13 records, 32.0 at 20; 891692 25.5 and 23.25. Original
d1_7of8 >= 90 % on both seeds. The registered format-sensitivity flag is met. Independent orders and raw order show the same pattern.

**Reading.** On the fresh 891673 panel, replacing three two-op distractors with equivalent direct records restored untouched 7-of-8
performance by 32 and 25.5 mean pairs out of 32 at 13 records. This shows sensitivity to how other evidence is presented. The rewrite
also changes direct keys, leaving the mechanism unresolved.

At the output this is not abstention alone. On 891691 side A with one word, 344/384 items abstain; of those, 74 have the correct top value
and 270 a wrong one. The other 40/384 commit wrongly, all at >= 0.80 softmax confidence. Suppressing abstention would recover at most
74/384. Forced accuracy is 19.3 % against a 12.5 % uniform reference. 891692 falls from 97.7 % to 75.8, 53.4 and 35.2 % forced. The
effect reaches value ranking as well as commitment; it does not identify a hidden-state mechanism. These confident errors arise in
determined contexts and are separate from the ambiguous-slice false-commit guard.

## B: early learning (seeds 891671/891672, 12k, fresh joint d2_hop1, n = 128)

| seed | F00 | F01 | F10 | F11 | interaction (counts) | no_position | auxiliary |
|---|---|---|---|---|---|---|---|
| 891671 | 18 | 25 | 28 | 25 | -10 (-7.81 pp) | 36 forced, exact +0 | 31 forced, exact +0 |
| 891672 | 25 | 19 | 21 | 30 | +15 (+11.72 pp) | 25 forced, exact +0 | 28 forced, exact +0 |

Adverse interaction needs <= -13 counts on each seed: not met. A variant rescue needs both forced and exact to gain >= 13 counts over 11
on each seed: not met for either variant. The registered false-commit guard (at most +2 counts on each joint ambiguous slice
vs 11) is exceeded once: auxiliary on 891671, joint d1_partial_ambig 0 -> 9/128 (+7.03 pp). No registered rescue; the interaction is unresolved. No inference beyond the two seeds.
