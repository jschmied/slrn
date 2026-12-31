# I-035t: fixed-budget competence screen for U_a1 and D-best_s128, 2026-12-31

Registration: [docs/exp-i035t.md](../../exp-i035t.md). Runner `slrn/i035t.py` at `89839e4`, GB10 CUDA, 10:38-13:51 (run 193
min, verify 2 min, both rc 0). Fit seeds 891813/891814, V_val only; V_test and every I-035 / I-035s / I-035s-d seed unused.
Files: `report.json` (per-fit status and outcome), `manifest.json` (SHA-256 of every cell JSON and checkpoint; checkpoints
stay in the ledger), `cells/` (all 48 cell reports), `SHA256SUMS` over this directory. No I-035 or I-035s status, verdict or
pair separation changes.

## Outcome: NONE_COMPETENT_IN_GRID for both arms

All 48 fits completed valid (finite, zero-vector rate 0 everywhere) and all 48 replays verified. A setting is competent if
seen-d4 SU(2) p95 <= 25 deg on both seeds. No setting of either arm comes near it:

| arm | seen-d4 SU(2) p95, all 24 fits | best setting (max over both seeds) | seen-d4 SO(3) p95 |
|---|---|---|---|
| U_a1 (7,072 B, 128 bits) | 127.8-146.6 deg | 134.2 deg (40k, lr 3e-3, aux none) | 174.2-175.8 deg |
| D-best_s128 (15,884 B, 128 bits) | 104.0-143.8 deg | 126.0 deg (10k, lr 3e-3, aux d0) | 172.4-176.1 deg |

The lowest single fit is 104.0 deg (D-best, 40k, lr 3e-3, aux d0, seed 891813; 126.6 deg on 891814). The null applies to this
grid only: updates {10k, 40k}, lr {3e-4, 1e-3, 3e-3}, aux {none, d0}, at the registered I-035s specs and recipe.

## Descriptive

- **d0 reconstruction loss fixes the start, not composition.** With aux d0 the d = 0 reconstruction SU(2) p95 is 9.6-15.5 deg
  (D-best) and 8.4-60.8 deg (U; the outlier is 10k, lr 3e-4, seed 891813). Without it, it is 26.3-142.8 deg. Seen-d4 SU(2)
  p95 stays at or above 104 deg in every fit, with or without it.
- **Updates and learning rate.** lr 3e-3 gives the lowest p95 for both arms; 40k does not consistently beat 10k. Final main
  train loss spans 0.75-1.70 (D-best) and 1.04-1.84 (U).
- SO(3) p95 stays at 172-176 deg in every fit.

Per-depth tables, the V2 law-consistency table, full vs restart drift and the CPU start-washout readout are in `cells/`.

## What this changes

Under this recipe family, neither U_a1 nor D-best_s128 reaches seen-d4 competence. Their I-035 / I-035s comparisons therefore
stay UNRESOLVED, and the registered selection rule for a later paired test has no setting to select. A further paired test
of these arms would need a different training recipe or architecture under its own registration, not a larger grid of this
one.
