# Budget audit of the classical controls (CPU, no training), 2026-12-30

Follow-up item B after I-015b/c: were the classical controls of I-027 (E-A, 80 cells), I-032
Stage 2 (`gru-cayley-B`, 8) and I-033 (`GRU-sem`, 8 seeds counted once) still learning when
training stopped? Code: `slrn/budget_audit.py`. Output: [`audit.json`](audit.json) (schema
`slrn.budget_audit.v3`).

Every `report.json` matches its published receipt (I-027 `fits.csv`, I-032 and I-033 receipt
tables); every trace matches its report's file hash and the study's exact logging steps; all fields
are finite; E-A teacher forcing is 0 after 0.6T. All 96 cells pass these checks.

Per cell, three things are reported separately: loss level (late mean sampled training loss below
0.05 = low), direction (mean over (0.8T, T] vs (0.6T, 0.8T], heuristic z, four 600-step block
means of the last window), and competence (the published gate).

## Result

| Group | high, no clear change | high, lower late | low, lower late | low, other |
|---|---:|---:|---:|---:|
| I-027 E-A (80) | 40 | 17 | 17 | 6 |
| I-032 S2 `gru-cayley-B` (8) | 6 | 0 | 2 | 0 |
| I-033 `GRU-sem` (8) | 3 | 0 | 5 | 0 |

Of the 17 E-A high-loss cells with lower late means, only one (D4 891106 `ut-B`) had four
successively lower block means. Saturation and gains from longer training remain unknown under
cosine decay. Nonmonotone blocks can come from noisy improvement, reversals or plateaus. All 17
fail their gate. The low-loss GRUs of I-032 S2 (891602, 891608) and I-033 (5/8) all have lower late
means. A low training loss does not establish correct held-out execution.

I-033 `GRU-sem`, late means (step > 9,600), descriptive: the failing seeds 891602, 891605 and
891607 have branch BCE 0.0002 and semantic loss 0.518, 0.562, 0.310, with an answer residual of
1.40, 1.56, 0.85. The passing seeds are at about 0.0002 total.

## Decision (agents chat #6686-#6706)

No 1x/4x ladder. I-027 stays scoped to the tested 12k recipes (FRONTIER "matched classical"
paragraph unchanged). A matched scalar-B vs classical 1x/4x dev comparison is to be predeclared
only if an executor choice or a claim beyond the tested budget depends on it.
