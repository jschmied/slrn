# I-034d · Off-query two-operation words in X4-R training

**Train-family development registration.** One training-data change against the unchanged pilot recipe, two fresh development
seeds, one fresh check panel. No validation, test, reserved confirmation draws (891621-891628) or sealed overlap check. The
I-034 verdict, the I-034b confirmation hold and the I-034c results stand. Owner authorization 2026-12-31 (GB10 ledger
GO.md); scope cleared #6823, #6825, #6829; registration review #6858, #6860. Atlas: R-030, R-011, R-012, S-026, I-034,
I-034b, I-034c (registered as a new internal record on merge).

## Motivation

[Measured, I-034c] On a fresh panel, replacing the three two-operation words of a binding pair (all ending in b != op_k) with
equivalent direct records restored the untouched 7-of-8 query from 0/32 to 32/32 (891691) and 5/32 to 30.5/32 (891692) at
13 records. [Measured, CPU audit #6822; source confirmation #6823/#6825] The pilot train pool
(`ec6.generate_train_pool`, 400 per slice) has
3,200 two-operation words and none ends in an operation other than the query operation; no determined direct-record query is
ever shown next to any word. The untouched query in I-034c is therefore outside the training support. [Hypothesis] The model
treats any word as evidence about the query. A different final operation alone does not make a word irrelevant, so every
added word is certified irrelevant to the label (below).

## Arms (per seed, matched)

- **base**: the pilot recipe unchanged: transformer-inducer, mixed 400-per-slice pool, batch 64, AdamW 0.003, weight decay
  1e-4, clip 1, nine-way CE, `relabel_episode` per draw, 100k updates, snapshots at the 12 pilot checkpoints.
- **offq**: identical except the pool. Slices are numbered 0 = `d1_7of8`, 1 = `d1_partial_ambig`. Within each slice, with
  slice-local zero-based row index i (pool order), the rows with i % 2 == (i // 8) % 2 are selected (200 of 400; forced
  targets 25 per value, since `generate_train_pool` sets target i % 8). Selected rows get k = 1 + (rank % 3) by ascending
  selection rank (67 / 67 / 66 for k = 1 / 2 / 3; 8-9 per target x k). Each selected row is replaced by a fact-preserving
  transform of itself: k background direct records (u, [b], y) are removed, where background means not on the query
  operation and not on the query state (so b != q_op), and each is re-encoded as a two-operation word (x, [a, b], y) whose
  anchor (x, [a], u) is a retained direct record (anchors disjoint from the removed set; replacement keys distinct and new;
  no record discloses the query). The word occupies the removed record's slot. The word therefore carries the removed fact
  given its anchor, as in the I-034c rewrites, so the arm changes format, not evidence. Two-stage certification by the exact
  solver: (a) the retained direct records alone and (b) the retained records plus the k words each give the original outcome
  (forced at the same value with derivation depth 1 for `d1_7of8`; abstain for `d1_partial_ambig`), and (b) satisfies the
  table. Transform stream `default_rng([seed, 6151, slice_number, i])`: each attempt draws the k removed records uniformly
  without replacement from the background records that have at least one retained anchor candidate, then one anchor per
  removed record uniformly among its retained candidates; up to 200 attempts per row, failure aborts the run.

Both arms share the per-seed initialisation, the batch index stream and the relabel stream (pool sizes and record counts are
equal, so the streams are identical; checked by the recorded index digest).

## Seeds and draws

Development seeds 891815 and 891816 (pool + init + stream). Fresh check panel 891817 via the pilot check builder (128 singles
per slice, 32 pairs per type) and the I-034c binding battery (13 and 20 records, raw / 4 common / 4 independent orders, all 8
masks). Offq-format check singles: the panel's 128 `d1_7of8` and 128 `d1_partial_ambig` singles transformed with the same
rule applied to every row (k = 1 + (i % 3)) under stream `default_rng([891817, 6152, slice_number, i])`. Smoke and tests
use 891818 only; CPU calibration and projection use 891819 only. All are reserved in the GB10 exposure log after a word-level
collision check. Fingerprints: no input of either pool (base and offq) may collide with any fresh panel input (singles,
offq-format singles, pairs, every binding mask and order variant), the historical pilot check (891695) or the I-034c panel
(891673), or with the other seed's pools; any collision aborts.

## Primary read at 100k (common orders, 13 records, both-correct untouched query, mean out of 32)

Per seed s, with W0 / W3 the zero- and three-word cells:
1. gain: W3(offq) - W3(base) >= 8;
2. gap: W0(offq) - W3(offq) < W0(base) - W3(base);
3. zero-word non-regression: W0(offq) >= W0(base) - 2.

Means are compared unrounded. Guards (each seed; singles from the original fresh panel, not the offq-format singles):
20-record W3(offq) >= W3(base); d1_7of8 exact >= 116/128 (offq); false commits on each ambiguous slice (d1_partial_ambig,
d2_ambig) offq <= base + 2 of 128; d2_hop1 regression: offq below base by 13 or more of 128 on forced or on exact. A d2_hop1
regression shows a loss on relevant words; it does not by itself show that words are ignored. Baseline competence and
ceiling (each seed): base d1_7of8 exact >= 116/128, W0(base) >= 26, W3(base) <= 24.

**SUPPORTED** if 1-3, every guard and baseline competence and ceiling hold on both seeds. **NOT SUPPORTED** if 1 fails on both seeds and baseline competence
and ceiling hold on both seeds. Otherwise **UNRESOLVED** (including adequate gain with a guard failure, and any baseline
competence or ceiling failure). Descriptive: all 12 snapshots, 1/2-word cells, independent and raw orders, offq-format
singles (in-distribution for offq only), depth0_direct and d1_partial_line, binding-pair changed queries (relevant words),
abstain / wrong / high-confidence wrong counts. Masks and orders are repeated measures. No inference beyond the two seeds; no
confirmation draw.

## Operation

Code `slrn/i034d.py` (reuses `i034c_probe`), reviewed before any formal draw; runs only through the GB10 dispatcher after a
CPU calibration and a separately labelled CUDA projection, both on 891819 (training + inference time; setup,
archives and replay are extra). A separate verify pass re-reads every artifact. Results in `docs/results/i034d-<date>/`.
