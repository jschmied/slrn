# I-015c stage A: eight-switch cross between the passing S5 recipe and M7's, 2026-12-30

Plan: [docs/plan/i015c-recipe-cross.md](../../plan/i015c-recipe-cross.md). Code `48e9b8c`, GB10 CUDA, 19:33-20:32.
Hashes of the runner at 48e9b8c and both outputs: `SHA256SUMS`. Outputs: `his-48e9b8c.json` (reference side), `m7-48e9b8c.json` (M7 side). Seeds 1-3; pass = >= 99 % at
128, 512 and 2,048.

| switch | `his` with M7's value | `m7` with the reference's value |
|---|---|---|
| none (anchor) | 3/3 | 0/3 (chance) |
| alphabet | 0/3 (chance even at 32) | **3/3** |
| target | 3/3 | 0/3 |
| scale | 3/3 | 0/3 |
| heads | 3/3 | 0/3 |
| construct | 3/3 | 0/3 |
| start | 3/3 | 0/3 |
| budget | 0/3 (chance) | **3/3** (min 99.23 % at 2,048) |
| optim | 3/3 | 0/3 |
| `his-adj4` | 3/3 | |

Necessary: `alphabet`, `budget`. Sufficient: `alphabet`, `budget`.

Read these limits before any conclusion:
- Stage A is a proxy of M7, not M7. Its alphabets lack M7's no-op letter (119 / 4 letters vs 120 / 5;
  with `adj4`, even lengths reach only even permutations). `exp_nearid` starts farther from identity
  (about 0.06 per coordinate vs M7's 0.01). There are no twin panels and no product-conditioned
  sampling. Sufficiency holds within the proxy. Conclusions about M7 wait for stage B (`3b0cb05`, `full`
  only, reps 1-2).
- `final_loss` of `optim=m` cells divides the last partial window by the full width. Multiply by 17/9
  (1,250 steps) or 839/20 (58,750 steps). Accuracy and pass are unaffected; fixed in `f94b9c3`.
