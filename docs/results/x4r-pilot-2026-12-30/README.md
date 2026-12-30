# X4-R (I-034b) train-family pilot, runner 2623097

`transformer-inducer` only, original recipe (plain CE, AdamW lr 3e-3, batch 64, relabel per episode), dev seeds
891691/891692, check seed 891695, CUDA on GB10, 1,232 s. Train families only: no held-out family was sampled or scored.
Receipt: `pilot-2623097.json` (sha256 `97ac0197db318574c6d4c005022710696fd61feecda58064c09e315914071c39`).

**Decision: lock, `H_final = 100000`, locked interval `[90000, 100000]`.** An independent replay of
`decide_pilot_step` over all 12 checkpoints and an integer recount agree (codex-reviewer, chat #6614).

Forced 8-way value accuracy / abstain rate per check slice (128 items each):

| step | 891691 d1_7of8 | 891691 d2_hop1 | 891692 d1_7of8 | 891692 d2_hop1 |
|---|---|---|---|---|
| 4k | 0.27 / 0.98 | 0.22 / 1.00 | 0.22 / 1.00 | 0.24 / 1.00 |
| 12k | 0.84 / 0.09 | 0.36 / 0.75 | 0.34 / 0.87 | 0.29 / 1.00 |
| 20k | 0.94 / 0.04 | 1.00 / 0.00 | 0.72 / 0.12 | 0.30 / 1.00 |
| 40k | 1.00 / 0.00 | 1.00 / 0.00 | 0.95 / 0.05 | 0.28 / 0.97 |
| 50k | 1.00 / 0.00 | 1.00 / 0.02 | 0.90 / 0.04 | 0.95 / 0.09 |
| 70k | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.02 | 1.00 / 0.01 |
| 100k | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.02 | 1.00 / 0.01 |

At 100k both seeds abstain on 99–100 % of the ambiguous slices, `pair_cf_changed` is 32/32 on each, and `pair_cf_det_ambig` is
30/32 and 32/32. The d2 binding-swap pairs are **not** solved: the swapped queries are right on 31/32 and 32/32, but the untouched third query (a
`d1_7of8` missing-symbol query inside an episode with composition observations) is right on 0/32 and 6/32, so whole pairs
pass on 0/32 and 6/32. 891691 gets the untouched query right at no checkpoint. A plausible but unconfirmed cause: training
never mixes `d1` missing-symbol queries with composition observations in one episode, so the model may have learned to
skip `d1` deduction when such observations are present. On 891692, `d2_hop1` forced accuracy and exact accuracy over all 128 items differ slightly (50k: 122 vs 114;
100k: 128 vs 127).

Reading: the abstain-dominated plateau seen in the X4 CPU diagnostic is a delay, not a dead end, on the train family;
its length varies by seed (`d2_hop1`, one join on a two-operation word, escapes at about 12k–20k on 891691, 40k–50k on 891692). 891691 passes the lock
rule from 40k onward; 891692 is held back through 80k by `d1_partial_ambig` high-confidence errors (5 at 70k, 3 at
80k, limit 1).

Not shown: held-out generalization, deeper chains, or the confirmation grid. The confirmation (seeds 891621–28) has
not run and is on hold by user direction.
