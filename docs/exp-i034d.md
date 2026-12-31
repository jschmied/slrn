# I-034d · Off-query two-operation words in X4-R training

**Train-family development registration.** One training-data change against the unchanged pilot recipe, two fresh development
seeds, one fresh check panel. No validation, test, reserved confirmation draws (891621-891628) or sealed overlap check. The
I-034 verdict, the I-034b confirmation hold and the I-034c results stand. Owner authorization 2026-12-31 (GB10 ledger
GO.md); scope cleared #6823, #6825, #6829.

## Motivation

[Measured, I-034c] On a fresh panel, replacing the three two-operation words of a binding pair (all ending in b != op_k) with
equivalent direct records restored the untouched 7-of-8 query from 0/32 to 32/32 (891691) and 5/32 to 30.5/32 (891692) at
13 records. [Measured, CPU audit, codex #6823/#6825] The pilot train pool (`ec6.generate_train_pool`, 400 per slice) has
3,200 two-operation words and none ends in an operation other than the query operation; no determined direct-record query is
ever shown next to any word. The untouched query in I-034c is therefore outside the training support. [Hypothesis] The model
treats any word as evidence about the query. A different final operation alone does not make a word irrelevant, so every
added word is certified irrelevant to the label (below).

## Arms (per seed, matched)

- **base**: the pilot recipe unchanged: transformer-inducer, mixed 400-per-slice pool, batch 64, AdamW 0.003, weight decay
  1e-4, clip 1, nine-way CE, `relabel_episode` per draw, 100k updates, snapshots at the 12 pilot checkpoints.
- **offq**: identical except the pool. In `d1_7of8` and `d1_partial_ambig` every even row index (200 of 400 each) is replaced
  by a transformed copy of the same row: k background direct records (never a line, row or column record of the query
  structure) are replaced by k two-operation words (x, [a, b], y) with b != q_op, y = t[b, t[a, x]], whose anchor (x, [a]) is a
  remaining direct record, keys distinct; k cycles 1, 2, 3 over transformed rows within each slice (balanced across forced
  and ambiguous, and across target values). Record count (20), query, label and target are unchanged. Each transformed row is
  exact-solver certified: satisfies the table, the same forced value (d1_7of8, derivation depth still 1) or still ambiguous
  (d1_partial_ambig), and no record discloses the query. Transform stream `default_rng([seed, 6151, slice_index, row])`,
  up to 200 attempts per row, failure aborts the run.

Both arms share the per-seed initialisation, the batch index stream and the relabel stream (pool sizes and record counts are
equal, so the streams are identical; checked by the recorded index digest).

## Seeds and draws

Development seeds 891815 and 891816 (pool + init + stream). Fresh check panel 891817 via the pilot check builder (128 singles
per slice, 32 pairs per type) and the I-034c binding battery (13 and 20 records, raw / 4 common / 4 independent orders, all 8
masks). Smoke, tests and CPU timing/projection use 891818 only. All are reserved in the GB10 exposure log after a word-level
collision check. Fingerprints: no input of either pool may collide with the panel, the pilot check (891695), the I-034c panel
(891673) or the other seed's pools; any collision aborts.

## Primary read at 100k (common orders, 13 records, both-correct untouched query, mean out of 32)

Per seed s, with W0 / W3 the zero- and three-word cells:
1. gain: W3(offq) - W3(base) >= 8;
2. gap: W0(offq) - W3(offq) < W0(base) - W3(base);
3. zero-word non-regression: W0(offq) >= W0(base) - 2.

Guards (each seed): 20-record W3(offq) >= W3(base); d1_7of8 exact >= 90 % (offq); false commits on each ambiguous slice
(d1_partial_ambig, d2_ambig) offq <= base + 2 of 128; d2_hop1 forced and exact reported for both arms, with "ignores words"
flagged if offq is more than 13 of 128 below base on either. Binding-pair changed queries (relevant words) reported for both arms.

**SUPPORTED** if 1-3 and every guard hold on both seeds. **NOT SUPPORTED** if 1 fails on both seeds. Otherwise
**UNRESOLVED**. Descriptive: all 12 snapshots, 1/2-word cells, independent and raw orders, offq-format singles built from
the panel seed (in-distribution for offq only), abstain / wrong / high-confidence wrong counts. Masks and orders are repeated
measures. No inference beyond the two seeds; no confirmation draw.

## Operation

Code `slrn/i034d.py` (reuses `i034c_probe`), reviewed before any formal draw; runs only through the GB10 dispatcher after a
CPU projection on 891818. A separate verify pass re-reads every artifact. Results in `docs/results/i034d-<date>/`.
