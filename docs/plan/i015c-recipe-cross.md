# I-015c: why the external S5 tracker passes and M7 does not

Registered 2026-12-30 before any full run, after I-015b (results in the ledger, not yet reviewed). I-015b showed
that the rotation construction, dimension and readout norm are not what separates the external pass from M7, and
that the reference's reflection construction inside M7's harness passes the full alphabet in 1 of 2 reps only. The
two setups still differ in eight ways at once. This study flips each one alone.

Correction (2026-12-30 ~22:45, codex #6712; registration text above kept): "passes the full alphabet in 1
of 2 reps" holds for M7's individual-accuracy threshold only. Under M7's per-rep gate (individual and
strict) `PS6x8` passes 0 of 2 reps: rep 1 passes strict only at length 24 and has 1,884/1,920 strict
pairs at lengths 32 and 64 against 1,901 required.

## Switches (`slrn/i015c.py`)

| switch | reference value (`his`) | M7 value (`m7`) |
|---|---|---|
| `alphabet` | the 10 transpositions | the 119 non-identity permutations (M7 `full`) |
| `target` | entry at a queried position (5-way, per-query bias) | the whole endpoint permutation (120-way) |
| `scale` | readout rows fixed at norm 8 | 4 (M7 `CosineHead`) |
| `heads` | 8 x SO(6) (48 coordinates) | 2 x SO(6) (12 coordinates, M7's budget) |
| `construct` | product of 4 reflections, random init | `matrix_exp` of a skew matrix, M7 near-identity init (mean square R - I = 0.01) |
| `start` | learned, normalised per head | fixed random unit vector (M7) |
| `budget` | 14.0M sequences seen | 0.30M (M7) |
| `optim` | fixed set of lengths 1-32, Adam 3e-2, cosine to 1e-4 per epoch, batch 2048 | fresh batches of 240 at one length, warm-up 1-4 then 8-32, AdamW, M7 cosine, clip 1 |

`budget` under each optimizer: reference loop 200k x 70 epochs vs 150k x 2; M7 loop its schedule x 47 vs x 1.

Cells: the two anchors, `his-<s>` (reference with switch s set to M7's value) and `m7-<s>` (M7 with s set to the
reference's), and `his-adj4` (reference on M7's `gen` alphabet): 19 cells, seeds 1-3, CUDA.

Not varied, recorded here: block dimension 6 everywhere (M7 used 3 x SO(4); I-015b `dim5` shows dimension is not
the limit); M7's product-conditioned sampling (with IID letters the endpoint is uniform already for the full
alphabet); M7's twin panels, strict pairing and exact no-op test (stage B).

## Evaluation and decision

10,000 test words per length at 32, 128, 512, 2,048, test seed 100 + L (the reference's), stepwise rollout. Pass:
>= 99 % at 128, 512 and 2,048 (the reference's rule); 32 is reported to separate fitting from length holding.

- Switch s is **necessary** if `his-<s>` passes on at most 1 of 3 seeds.
- Switch s is **sufficient** if `m7-<s>` passes on at least 2 of 3 seeds.
- Anchors must reproduce: `his` 3/3 (else the harness is wrong and nothing is concluded), `m7` at most 1/3 (if it
  passes, M7's harness differences in stage B are the cause).
- If no single switch is sufficient: stage A2 flips every pair of necessary switches from `m7` (at most 6 pairs,
  same seeds and rule), and if none passes, all necessary switches together.

## Stage A outcome (runs 12-30 19:33-20:32, 48e9b8c, before stage B was written)

Anchors reproduced (`his` 3/3 at 100 %, `m7` 0/3 at chance). Necessary (`his-<s>` <= 1/3): `alphabet`, `budget`.
Sufficient (`m7-<s>` >= 2/3): `alphabet` (3/3, M7's own budget and optimizer) and `budget` (3/3, M7's 119-letter
alphabet, 47x the training). All other switches neither necessary nor sufficient. Stage A2 is not needed.

Reporting corrections (codex #6671, advisor #6670), read before any conclusion:
- Stage A is a proxy of M7, not M7. It differs in three ways beyond the switches: its alphabets omit M7's
  no-op letter (119 / 4 letters, M7 has 120 / 5; with `adj4`, even lengths reach only even permutations);
  `exp_nearid` starts farther from identity than M7 (mean square displacement 0.01 per matrix entry,
  about 0.06 per coordinate, vs M7's 0.01); and it has no twin panels or product-conditioned sampling.
  "Sufficient" above holds within this proxy. Conclusions about M7 itself wait for stage B.
- `final_loss` for `optim=m` cells in the 48e9b8c logs divided the last partial window by the full window
  width (9/17 of the true mean at 1,250 steps, 20/839 at 58,750). Multiply by 17/9 or 839/20 to read
  them. Accuracy and pass are unaffected. Fixed for future runs.

## Stage B (registered 12-30 ~21:45, before it runs)

The smallest sufficient change that keeps M7's question (its alphabets) is `budget`. `slrn/m7_long.py` runs M7
unchanged except that its step schedule is repeated 47 times (warm-up and main cycles each x47, cosine stretched):
all six M7 arms, both alphabets, reps 1 and 2, CUDA, M7's verifier and M7's retention rule (>= 99 % individual and
strict with exact no-op on every panel through 256, both reps). Outcomes:

- an arm retained on `full`: I-015's "no learned tracker" was undertraining at M7's budget, not a limit of the arms;
- no arm retained on `full`: the stage A harness differs from M7 in something that matters (panels, strict pairs,
  product-conditioned sampling); named as the open difference, not resolved here;
- `gen` reported the same way (stage A's `his-adj4` passed in the stage A harness; M7 `gen` decayed with length).

Amendment (12-30 ~23:00, before any stage B run; codex #6669): `gen` is dropped from stage B. At 47x the
schedule M7's `gen` alphabet (no-op + 4 adjacent swaps) puts 1.69M training words at length 12 into a space of
5^12 = 244M, and M7's panel
builder (rejects a whole 3,840-word panel on any overlap, 100 tries) fails before training: CPU preflight of the
8f439a4 protocol raised `overlap` for `gen` and built `full` in 5 s. M7's disjointness rule is kept unchanged;
a `gen` variant would need a new panel rule and is not part of this study. Stage B is `full`, reps 1 and 2.
Stage B runs from the commit that seals `slrn/m7_long.py` in the protocol's sources (advisor #6670); the
schedule and every M7 rule are unchanged from 8f439a4.

No held-out data or reserved seeds of any registered study are touched. Cost: about 1-2 GPU hours.
