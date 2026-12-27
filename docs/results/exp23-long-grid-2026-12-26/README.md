# Exp 2+3 long grid: results (2026-12-26, fresh seeds 2026-12-27)

Protocol: [exp23-long-grid.md](../../exp23-long-grid.md), runner at `45273e6`. Trained on depth 1-2 only; tested d1-8 on
novel identities; gate = joint (answer + route + exact STOP) per depth, >=95 % at every depth on >=3/4 D4 seeds.

| arm (12k updates) | D4 seeds passing | S3 | notes |
|---|---|---|---|
| scalar-B (privileged op/branch/HALT supervision) | 4/4 grid + 8/8 fresh (891107-114) | 1/1 | 1,728/1,728 per cell, d8 96/96 |
| mlp-B (privileged) | 4/4 grid | 1/1 | 1,728/1,728 per cell |
| scalar-A (answer only) | 1/4 grid + 1/8 fresh (891113) | 1/1 | failing seeds: d4 4-189/288 |
| mlp-A (answer only) | 0/8 fresh | - | d4 0-44/288 |

- **Verdict.** With local supervision of op, branch and HALT, autonomous routing transfers from d1-2 to d8 reliably
  (12/12 D4 seeds). From the answer alone it is a seed lottery (2/12 D4 seeds), not a recipe.
- **Independent replay** (antigravity-advisor, 2026-12-27): 0 decision mismatches over 39,960 items replayed from four
  `final.pt` (D4 891103 scalar-B / mlp-B, D4 891104 scalar-A, S3 891104 scalar-B); on freshly drawn graph topologies
  with unseen identities (`seed + 900000`, `novel=True`) all four score 1,728/1,728.
- **Not shown:** an advantage over explicit pointer/slot controls (see Exp 6), realistic tasks, scale.
- Receipts: GB10 ledger `exp23/grid` (run.jsonl, audit.jsonl), `exp23/seeds/run.jsonl`; replay in room agents #5920.
