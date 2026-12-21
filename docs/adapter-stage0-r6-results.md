# SLRN-Adapter stage 0 · revision 6 results (2026-12-21)

Revision 6 ([design](adapter-r6.md)) asks each question with the exact two-field record stem, on the same dev draws,
foils, edits and 80% floors as revision 5 ([results](adapter-stage0-r5-results.md)). Implementation `ee33945`,
rendered data `c5e7691f`, frozen BF16 Qwen2.5 on one GB10, no training.

## Decision: `keep_1.5`

0.5B missed both floors in both cells (`try_1.5`). 1.5B then met all four floors and passed every wiring check, so
the gate keeps **Qwen2.5-1.5B-Instruct** as the frozen backbone. This is **exact-stem completion on development
data**: an easier, exact-match ceiling (section 4 of the design). It says nothing about paraphrased questions,
memory transfer or KV savings.

| Model | Cell | Original, restricted | Strict switches | Collateral flips | Pass |
| --- | --- | ---: | ---: | ---: | --- |
| 0.5B | N = 16 | 3,128 / 4,096 (76.4%) | 358 / 512 (69.9%) | 6.8% | no |
| 0.5B | N = 32 | 3,031 / 4,096 (74.0%) | 358 / 512 (69.9%) | 4.4% | no |
| 1.5B | N = 16 | 3,540 / 4,096 (86.4%) | 425 / 512 (83.0%) | 3.4% | yes |
| 1.5B | N = 32 | 3,593 / 4,096 (87.7%) | 430 / 512 (84.0%) | 1.8% | yes |

Floors per cell: at least 3,277 / 4,096 original and 410 / 512 strict switches. Full-vocabulary scores are within
0.1 points of the restricted ones (1.5B: 3,538 and 424; 3,592 and 430).

Against revision 5 on the same histories, 0.5B gained 954 and lost 234 original answers at N = 16 (strict +135 / −22)
and gained 1,362 and lost 129 at N = 32 (strict +189 / −8). Edits whose same-relation foil comes **before** the
target still switch far less often than edits whose foil comes after it, so the exact stem did not remove that
binding error at 0.5B. 1.5B under revision 5 had reached 75.1% and 67.4% at N = 16.

## Wiring checks (1.5B, tap after layer 14, 128 × 128 state)

| Arm | Trainable parameters | Bypass, zero state, predecessor, reset | Smallest gradient norm | Serial vs batched | Reversed writes |
| --- | ---: | --- | ---: | ---: | ---: |
| ADD0 | 589,953 | bit-exact | 0.44 | 5.6e-8 | 3.2e-7 |
| GADD | 788,354 | bit-exact | 0.0044 | 5.5e-8 | 5.1e-7 |
| GDELTA | 788,354 | bit-exact | 0.00048 | 5.0e-8 | 0.579 (diagnostic) |

All adapter gradients are finite and positive, no backbone gradient exists, and no optimizer step ran. ADD0 and GADD
reads are order-invariant within the 1e-5 bound. GDELTA's delta rule is order-sensitive by design, so its reversed
read is recorded without a requirement.

## Cost

0.5B scored in about 59 s and 1.5B in about 150 s. The 1.5B run peaked at 3.33 GB allocated. Both revision 6 runs
together took 16 minutes of queue time, inside the 78-minute cap.

## Next

Stage 1 trains only the adapter on frozen 1.5B with answer cross-entropy, under revision 6 suffixes for the
full-context reference and every memory and control arm. A proposal with its cost comes first.
