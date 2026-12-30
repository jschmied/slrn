# I-015b: S5 tracking after an external pass, which ingredient matters and does it fix M7

Registered 2026-12-30 before any full run. Follow-up to I-015 (M7, "no learned tracker promoted"); I-015 stays as
recorded. Trigger: AndrewPawlowski's answer to our spinor challenge tier 3
(https://gist.github.com/AndrewPawlowski/7f4e0c21f727e66e00394c17efd5977d, rev 72adab31), a pure SO(6) spinor tracker
that passes S5 position tracking at 128/512/2,048 on 3/3 seeds; reproduced on GB10 CPU (seeds 1 and 2 at 100.00 %
on all lengths). Code from that gist is used verbatim with the author's submission (user go 2026-12-30).

## Part 1: one-factor ablations on the challenge task (`slrn/i015b.py`)

Reference recipe unchanged (200k sequences of length 1-32, Adam 3e-2, cosine to 1e-4, 70 epochs, batch 2048, test
seeds 100+L, 10,000 per length), seeds 1-3. Arms, each changing one thing from `base`:

| arm | change |
|---|---|
| `base` | the reference: 8 heads x SO(6), 4 reflections per token, readout rows fixed at norm 8 |
| `exp` | rotation = `matrix_exp` of a learned skew matrix (M7's construction) |
| `dim5` | 5 dimensions instead of 6 |
| `heads1` | 1 head instead of 8 |
| `free_readout` | unnormalised readout weights |

Report per arm and seed: accuracy at 128/512/2,048, orthogonality and determinant error, norm drift, and the
coherent-cycle fuzz at 2,048 (a 2-5 token word repeated). An ingredient "matters" if removing it drops the arm below
the 99 % pass on at least 2 of 3 seeds; otherwise it is not needed at this budget.

## Part 2: M7 rerun with the reflection construction (`slrn/m7_spinor.py`)

M7's data, panels (strict twin pairs), training recipe, cosine head and SO4 reference unchanged; new arms `PS6x2`
(12 coordinates, M7's state budget) and `PS6x8` (48 coordinates, the reference's). Both alphabets (`full`, `gen`),
reps 1 and 2, CUDA. M7's own retention rule applies: at least 99 % individual and 99 % strict with exact no-op on
every panel through 256 in both reps. A pass by `PS6x2` would reverse I-015's "no learned tracker" at M7's budget; a
pass only by `PS6x8` says state width was the limit. If neither passes under M7's recipe, the difference lies in
task/recipe (5-way query vs 120-way endpoint, Adam 3e-2), which a follow-up may test.

No held-out data or reserved seeds of any registered study are touched. Cost: minutes per arm on GB10.
