# Exp 1 · What fails first on middle3?

Replayed four answer-only SO4×3 E1a-3 floor fits (D4 and S3, seeds
841301 and 841302) without training. Hypothesis: the learned gate, copy or
STOP fails before memory. Changing only storage had little effect, but
forcing both route and time still left the execution/readout path near
chance. A single routing fault cannot account for the failures.

## Strict pairs

Each column has 1,200 pairs, pooling six familiar/novel × K=8,12,16 panels
per fit. Each D4 panel has 64 pairs and each S3 panel 36. Read each cell
in matrix / streaming M8b / hard slot order. All changes to the first row
are privileged diagnostics or storage substitutions on frozen weights.

| Queries | Output | Time | fork2 | middle3 |
|---|---|---|---|---|
| native | head | STOP | 205 / 210 / 210 | 19 / 14 / 14 |
| native | head | true | 209 / 224 / 224 | 20 / 12 / 15 |
| native | exact | STOP | 147 / 143 / 143 | 14 / 16 / 16 |
| native | exact | true | 617 / 648 / 648 | 101 / 92 / 88 |
| supplied | head | STOP | 207 / 210 / 210 | 25 / 20 / 20 |
| supplied | head | true | 157 / 156 / 156 | 7 / 8 / 8 |
| supplied | exact | STOP | 158 / 158 / 158 | 17 / 18 / 18 |
| supplied | exact | true | 1200 / 1200 / 1200 | 1200 / 1200 / 1200 |

Swapping the matrix for M8b in the native middle3 view rescued 8 pairs
and lost 13. On M8b, 2,303/2,400 items stop early, 82 on time and 15 late.
With time supplied, 1,296 reach the correct middle record and 617 finish
the correct path (47.6% conditional). Exact composition on reached rows
leaves 1,622 wrong answers. The first wrong branch is at the root on 943
and at the middle on 679. Only 14 pairs follow both paths correctly,
despite 92 correct answer pairs. A wrong route can yield the same product.
With route and time supplied, M8b and slots each leave 2,094 wrong
learned outputs. This test cannot separate op mapping, composition and
decoding, or predict performance after retraining.

## Interventions and evidence

Use the original E1a-3 matched twins, identical inputs across all views.
The native soft query and the hard slot's nearest-row index use unit keys.
M8b uses dual streaming writes, threshold 0.999 and K slots. Check that
every row was inserted once. All stores hold 105 raw fields and the frozen
24 encoder features. Supplied queries address the correct row at each
hop and repeat the terminal query after true time, as in E1a-3. Supplied
time changes scoring only. The exact output oracle composes the discrete
operators at the nearest addressed rows with a separate permutation table,
including any wrong addresses. It bypasses payload decode. It never feeds
state to the learned controller. The all-supplied ceiling checks the
interpreter, and by construction bypasses memory errors.

Per-panel NPZ files include raw inputs, per-step addresses, soft weights,
copied addresses, payload errors, retrieved op/HALT, logits, hazards and
the oracle products. The first axis of the score arrays follows plan.views.
The first divergence is recorded even on lucky answers. hop is one-based,
kind indexes plan.events, zero means none. flags packs all same-step events
in low-bit order. Priority is retrieval (wrong or tied row, or decoded
op/HALT error on learned output), execution (wrong terminal readout vs
reached product), halt (early or missing at terminal), branch (gate disagrees
with true updated parity), pointer (next address differs from selected
child). Only continuing paths incur gate/copy events. Supplied choices
bypass their diagnostics. probe_kind and probe_hop additionally test the
head at intermediate prefixes, where it had no direct supervision.
First divergence describes observed discrepancies and need not be causal.
Missing hops count as incorrect in full-route and all-branch scores.

Report counts are per panel and view. kind and probe_kind histograms cover
wrong answers only. Each pair_edges entry gives view indices x,y followed
by strict rescues and losses going from x to y. CPU logits and hazards
match the native, forced-query and indexed reference implementations
exactly. All 528 archived reference counts match. No checkpoint selection,
new fits or GPU measurements. Report SHA-256
`e9974a45f532a46da0575ca3323df8febded8133bd5f7f03e903ad48fd3ac585`.

Use the four floor-* directories from the corrected archive (#5847,
SHA-256 `45bddfb09b6b128100525bf4fb72f33a1eb3017bb099d8172c5e17c916bf80a9`).
The runner checks each original report, plan and weight digest before use.
The current floor runner includes the M1 optional ablation, unused here.

```sh
python -m slrn.e1_factorial_run /path/to/inputs /tmp/exp1-new
python -m pytest -q tests/test_e1*.py tests/test_m8b.py
```
