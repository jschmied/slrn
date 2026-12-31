# I-015c stage B: M7 unchanged at 47x its schedule, full alphabet, 2026-12-31

Plan: [docs/plan/i015c-recipe-cross.md](../../plan/i015c-recipe-cross.md), stage B registration. Runner `slrn/m7_long.py` at `3b0cb05`, GB10 CUDA, reps 1-2,
02:16-03:09. 58,750 updates per arm (1,250 x 47), cosine schedule stretched to match. `gen` is out of scope (dropped at `82607e5`: panel
disjointness is infeasible at 47x).

Files: `full-1-report.json`, `full-2-report.json`, `across-full.json` (output of `python -m slrn.m7_long across-full <root> --hashes <full-1> <full-2>`,
which verifies each rep against the registered CUDA protocol). `SHA256SUMS` covers both reports, plans and the arm state files (`*.npz`, kept in the ledger,
not committed).

Decision rule, unchanged from M7: >= 99 % individual and strict plus exact no-op at every length 8-256 in both reps; 512 is descriptive.

| arm | rep | lengths passed (8-256) | min individual hits (8-256) | min strict hits (8-256) | 512 individual / strict |
|---|---|---|---|---|---|
| HH4 | 1 | 0/8 | 57/3840 | 2/1920 | 65/3840 / 1/1920 |
| HH4 | 2 | 0/8 | 77/3840 | 1/1920 | 71/3840 / 3/1920 |
| O4 | 1 | 8/8 | 3840/3840 | 1920/1920 | 3840/3840 / 1920/1920 |
| O4 | 2 | 8/8 | 3840/3840 | 1920/1920 | 3840/3840 / 1920/1920 |
| O5 | 1 | 8/8 | 3840/3840 | 1920/1920 | 3840/3840 / 1920/1920 |
| O5 | 2 | 0/8 | 56/3840 | 0/1920 | 74/3840 / 1/1920 |
| SO4 | 1 | 0/8 | 22/3840 | 0/1920 | 37/3840 / 0/1920 |
| SO4 | 2 | 0/8 | 27/3840 | 0/1920 | 33/3840 / 0/1920 |
| SO4bit | 1 | 0/8 | 48/3840 | 0/1920 | 73/3840 / 1/1920 |
| SO4bit | 2 | 0/8 | 54/3840 | 0/1920 | 63/3840 / 0/1920 |
| SO5 | 1 | 0/8 | 22/3840 | 0/1920 | 33/3840 / 1/1920 |
| SO5 | 2 | 0/8 | 32/3840 | 0/1920 | 28/3840 / 0/1920 |

`across-full`: O4 true; HH4, O5, SO4, SO4bit, SO5 false. O4 no-op max 0.0 in both reps.

## Reading

On the full alphabet, parity-supplied O4 failed the original 1,250-update M7 test and met retention in both 58,750-update runs. The
longer schedule sufficed for this tracker on these panels. SO5 failed retention in both long runs despite the existence of a faithful S5
action in SO(5) via standard + sign (the determinants multiply to +1 and the standard representation is faithful). This distinguishes
realizability from learning under this recipe.

Limits:
- The 47x intervention stretches the cosine schedule and increases exposure together. It does not isolate a cause, a minimum budget or
  a need for parity.
- O5 (parity-supplied) passed in rep 1 and stayed near chance in rep 2: 1/2.
- HH4 failed in both reps even with parity supplied.
- SO4 and SO4bit cannot realize a faithful S5 homomorphism in these lanes ([docs/m7.md](../../m7.md)). Both failed the tested
  finite-panel criterion at 47x.
- No unprivileged (no-parity) arm passed. SO5's failure means "not learned under M7's recipe at 47x", not impossible.
- The claim is endpoint tracking on these panels. O4's reported lane relation maxima (product, braid, inverse) include errors
  above 1 in both runs, so the learned lanes are not an exact group representation.
- Two reps, one schedule, these panels only.
