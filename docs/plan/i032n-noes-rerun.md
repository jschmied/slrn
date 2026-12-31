# I-032n: Phase B Stage 1 cells stopped by the 1k plateau rule, rerun without early stop

Registered 2026-12-30 before any run. Follow-up to I-032 (E-C Phase B); the I-032 verdict is not revised.

## Why

I-032 Stage 1 stopped eight `B`-tier cells at step 1,000 under the pre-registered plateau rule
(`stop_reason = early_stopped_plateau_1k`): `B0-B` 891502–04, `B6r-B` 891502–04, `B1-Urand-B` 891502 and
891504. The results README says Stage 1 "does not claim full-12k failure for those cells". The I-034b
pilot then showed a train-family plateau that ends only after 20k–50k updates, so a 1k plateau stop may
cut off learning that comes later. Whether recurrent-only (`B6r`) and unforced (`B0`) arms fail
for lack of a start prior or for lack of updates bears directly on architectural necessity.

## What runs

`slrn/ec4_noes.py`: the unchanged `ec4_run.stage1_cell_plan` + `run_stage1_cell` + `recount_stage1_cell`
path with `early_stop_enabled = False`, the same seeds, arms, batch streams, schedule (12,000) and
fresh d1/d2 evaluation. Two tiers, each into its own fresh root:

| tier | steps | role |
|---|---|---|
| `s3k` | 3,000 | the registered Stage 1 length; the cell is scored with the locked `stage1_seed_qualifies` rule |
| `x12k` | 12,000 | the Stage 2 schedule length; descriptive only |

Verification recounts every cell and checks that the first 1,000 trace rows match the original
early-stopped traces (a determinism check, reported, not a gate).

## Reading rule (fixed now)

- Per arm, report qualifying seeds at `s3k` and `x12k` beside the I-032 per-arm totals, using the
  original seed sets (the five non-stopped seeds of these arms keep their I-032 results).
- An arm whose `s3k` count reaches the registered `>= 3/4` only through these reruns is reported as
  "would have qualified without the plateau stop"; it is not added to I-032's ranking or Stage 2.
- If no rerun cell qualifies at `x12k`, the 1k stop is recorded as harmless for these cells.
- No tuning, no new arms or seeds, no held-out data. Cost: about 8 x 55 s (`s3k`) and 8 x 230 s
  (`x12k`) on GB10, about 40 GPU-min with evaluation.

## Amendment (12-30 ~23:30, codex #6666, before results are read into the record)

- Trace parity is claimed only with complete evidence: the original cell's plan matches seed and arm,
  it stopped on the 1k plateau at the early-stop step, its report lies in the verified 64-cell I-032
  Stage 1 manifest (`c3e837e5...`), and both traces log exactly the expected steps through the stop.
  Otherwise the cell is reported `incomplete`; a real mismatch stays descriptive.
- Counts: at `s3k`, combined per arm = the I-032 cells of these arms that were not early-stopped
  (B0-B 0/1, B6r-B 1/1, B1-Urand-B 1/2) plus the rerun cells, each out of 4. `x12k` is reported
  rerun-only. Both endpoints are reported; the I-032 verdict is preserved.
- `run` refuses a non-empty root (no silent resume).
