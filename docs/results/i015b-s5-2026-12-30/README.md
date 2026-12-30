# I-015b results: S5 spinor tracker ablations and M7 rerun, 2026-12-30

Plan: [docs/plan/i015b-s5-ablation.md](../../plan/i015b-s5-ablation.md). Code at `06e5eab`, GB10 CUDA, runs
14:07-14:25. Part 2 reports were replayed on CPU with `python -m slrn.m7_spinor verify` at `47d110c`
(4/4 verified). `SHA256SUMS-ledger` lists every produced file, including the `.npz` arrays kept out of
the repo.

## Part 1: one-factor ablations on the challenge task (seeds 1-3)

| arm | params | 128 / 512 / 2,048 | coherent-cycle fuzz at 2,048 | pass |
|---|---:|---|---|---|
| base (reference) | 3,193 | 100 / 100 / 100 on 3/3 | 90.7-93.1 % | 3/3 |
| exp (`matrix_exp`, N(0,1) init) | 4,153 | 100 / 100 / 100 on 3/3 | 79.8-93.6 % | 3/3 |
| dim5 | 2,665 | 100 / 100 / 100 on 3/3 | 92.6-97.8 % | 3/3 |
| free_readout | 3,193 | 100 / 100 / 100 on 3/3 | 88.7-93.8 % | 3/3 |
| heads1 | 421 | 100 / 100 / 99.6-99.9 | 58.8-61.5 % | 3/3, final loss 0.598 |

No single ingredient (reflection construction, dimension 6, fixed-norm readout) is needed at this
budget. With one head the official lengths still pass although the training loss stays at 0.6 and the
fuzz test drops to about 60 %, so the official lengths do not separate it.

## Part 2: M7 harness with the reflection construction (M7 data, recipe, panels, rule)

Accuracy (individual) per length; reps 1 / 2:

| set | arm | state | rep 1 | rep 2 |
|---|---|---|---|---|
| full | SO4 | 48 B | chance (~0.8 %) | chance |
| full | PS6x2 | 48 B | chance | chance |
| full | PS6x8 | 192 B | 99.1-99.6 % at 8-512 | 1.4-2.0 % |
| gen | SO4 | 48 B | 0.48 at 12, 0.010 at 512 | 0.46 at 12, 0.010 at 512 |
| gen | PS6x2 | 48 B | 0.59 at 12, 0.010 at 512 | 0.97 at 12, 0.46 at 512 |
| gen | PS6x8 | 192 B | 0.94 at 12, 0.11 at 512 | 1.00 at 12, 0.65 at 512 |

No arm meets M7's retention rule in both reps. `report.json` records M7's constant `state_bytes: 48` for
every arm; the true sizes are above (`m7_spinor` verify recomputes them). I-015's verdict is unchanged.
Follow-up: I-015c.
