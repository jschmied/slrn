# A-K replication at 32 far writes

**Delta-b10 gained 503 and 527 correct answers over M0** at
initializations 23 and 24. Targets from writes 1–16 lost 90 and 78
hits. Targets from writes 17–32 gained 593 and 605 hits across 5,008
queries. Both nominal intervals for joint switches include zero.

## Three frozen endpoints

The [replication](../../../configs/replication.json) paired b10 with M0
at 977 updates on A1 far/32. Initialization 23 used the archived M0
fit and initialization 24 used a fresh M0 fit. The denominators
are 8,000 queries (eight per history), 2,992 queries targeting the first
16 writes in original order and 1,000 histories for joint switches.
A switch requires the full model to rank the correct first answer
strictly first both before and after the payload edit.

Gains and losses count discordant pairs. Differences and nominal
two-sided 95% intervals are in percentage points, b10 minus M0.

| Init | Endpoint | b10 | M0 | Gained / lost | Difference | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| 23 | All queries | 5,835 | 5,332 | 820 / 317 | +6.2875 | [+5.45, +7.1125] |
| 23 | Writes 1–16 | 1,885 | 1,975 | 137 / 227 | −3.008 | [−4.2978, −1.7555] |
| 23 | Joint switches | 445 | 437 | 87 / 79 | +0.8 | [−1.7, +3.3025] |
| 24 | All queries | 5,814 | 5,287 | 865 / 338 | +6.5875 | [+5.725, +7.4125] |
| 24 | Writes 1–16 | 1,873 | 1,951 | 162 / 240 | −2.607 | [−3.9659, −1.2383] |
| 24 | Joint switches | 445 | 435 | 98 / 88 | +1 | [−1.7, +3.6] |

The [sweep](../ak-sweep-2026-12-19/README.md) selected b10 on
initialization 21. That pair scored 5,866 vs 5,419 overall, 1,885 vs
2,037 on first-half targets and 453 vs 482 switches. All fits shared
**one training stream (22) and one evaluation stream (92)**.

Each of 10,000 bootstrap draws sampled 1,000 whole histories with
replacement (NumPy PCG64 seed 3628). All models and endpoints shared
the draws. Each draw divided summed hit differences by summed eligible
counts. The 2.5th and 97.5th percentiles describe history variation
conditional on these fits. They omit training variation and carry no
adjustment for selection or multiple comparisons. The protocol set
no model quality threshold.

## First-query loss

At 16×16 and 977 updates, b10 had lower mean loss across all queries
and higher first-query loss on both sides of the edit for all three
initializations. Each cell gives b10 / M0 mean NLL in nats at 32 writes.

| Init and setting | All queries | First before edit | First after edit |
| --- | --- | --- | --- |
| 23 | 1.3536 / 1.5516 | 1.7187 / 1.6447 | 1.7054 / 1.6448 |
| 24 | 1.3607 / 1.5647 | 1.7435 / 1.6787 | 1.7233 / 1.6446 |
| 21 selection | 1.3494 / 1.5521 | 1.6347 / 1.5421 | 1.6936 / 1.6424 |
| 21 wide | 0.4255 / 0.5443 | 0.5531 / 0.5827 | 0.5299 / 0.5403 |
| 21 long | 1.0420 / 1.2521 | 1.4127 / 1.2694 | 1.5009 / 1.3763 |

## Matched comparisons on initialization 21

- **Long, 16×16 at 1,954 updates.** b10 scored 6,125 vs M0's 5,609
  (+6.45 points), 1,974 vs 2,089 on first-half targets (−3.84 points)
  and 485 vs 484 switches. At 977 updates the fresh b10 fit matched
  archived b10 on every paired outcome for all three endpoints.
  Continuing added 259 hits, including 89 on first-half targets, and
  32 switches.
- **Wide, 32×16 at 977 updates.** b10 scored 7,580 vs M0's 7,364
  (+2.70 points) and 851 vs 837 switches. Both scored 2,765 on
  first-half targets, with 77 gains and 77 losses. All 216 net extra
  hits came from second-half targets.
- **Shape at 977 updates.** M0-16×32 scored 7,232 vs M0-32×16's
  7,364 (−1.65 points), 2,681 vs 2,765 on first-half targets and
  837 switches each. Both hold 512 elements (2,048 bytes per block).
  They add 16,384 and 8,192 parameters over M0 respectively, so
  projection cost also varies with shape.

The same paired bootstrap gave these nominal 95% intervals in points
for the three secondary comparisons, first model minus second.

| Comparison | All queries | Writes 1–16 | Joint switches |
| --- | --- | --- | --- |
| Long b10 vs long M0 | [5.525, 7.375] | [−5.2141, −2.4193] | [−2.8, 3.1] |
| Wide b10 vs wide M0 | [2.225, 3.175] | [−0.785, 0.7771] | [−0.5, 3.4] |
| M0-16×32 vs M0-32×16 | [−2.525, −0.7625] | [−4.2467, −1.3671] | [−3.2, 3.3] |

At 16×16 each model uses 1,024 matrix bytes per block. Across both
blocks b10 has 2,911,490 trainable parameters vs M0's 2,910,976
(**+514**). The same difference holds at 32×16. The three 16×16 b10
fits reused the seed-11 pilot. Wide b10 calibrated to the common A-K
M0 read/local RMS target. Gain stayed active in training and evaluation.

## Accounting and provenance

At `32ae983f7145eaf5036c352eb1dd58108a3c84cc`, six fits produced
seven snapshots. The screen reused 18 scores from the sweep, paired
predictions by history and query and repeated the M0 reversal control
(zero changed predictions at 16 and 32 writes). All stages passed
with no reported leakage failures.

| Charge | Positions |
| --- | ---: |
| Six disposable probes | 122,880 |
| One new three-pass wide Delta calibration | 98,304 |
| Seven 977-update intervals at 4,096 positions per update | 28,012,544 |
| **Replication total** | **28,233,728** |

Screening added zero charged positions. The remaining charged budget
was **2,434,816 positions** after replication.

| Historical report | SHA-256 |
| --- | --- |
| Previous screen | `bfee011ffc10daf1e23b7d344ea24d0a5f88689d7d6548a0fc7fc0b44280253b` |
| Preflight | `15e81e319c09d72127b7058deb5fa0051e61783249c7c672fe62254685ace69d` |
| Fit | `a463fd7b078d538c2b7c40f8245011ad9758dd84712098b7bd67ae3c6342941c` |
| Screen | `3ba322e01a4c48573b761a6c31b583886f4ad064ff0566721b44855028908503` |

## Retrospective query comparison

Run the [CPU script](../../../eval/ak_query_mix.py) with Python and NumPy
from the repository root. Each argument points to a completed run directory
containing `screen/report.json`. Keep the output outside those directories.

```sh
python eval/ak_query_mix.py --c2-root "$C2" --sweep-root "$SWEEP" \
    --replication-root "$REPLICATION" > query-mix.json
```

The script verifies three screen report hashes and ten paired file hashes,
matches histories and queries, and checks archived hit counts, discordances
and overall accuracy intervals. It reads each paired file once. The five
contrasts correspond to the five rows in the first-query loss table.
Only the original, unedited queries have outcomes at all eight positions.

- `all` and `raw` summarize all queries and the separate Q1 and Q2–8 groups.
  Model accuracies are fractions. Effects subtract M0 from b10 in percentage
  points for accuracy and nats for NLL. Lower loss favors b10.
- `cells` crosses each intervening write count (0–31) with inclusive lag
  bands 128–159, 160–191, 192–223 and 224–255. Each group reports queries,
  distinct histories, gains and losses where observed. Empty groups have
  no effect estimate.
- `standardized` applies the same mix to both groups. A cell with `a` first
  queries and `b` later queries gets weight proportional to a × b / (a + b),
  zero if either group is absent. This limits the influence of sparsely
  matched cells. `eligible` gives unweighted summaries on the overlap.
  `q1_minus_q2_8` subtracts the later effect from the first effect.
- The same paired history draws as above recompute denominators, overlap
  weights and differences together. `usable_draws` counts defined estimates.
  Intervals are omitted below ten contributing histories or 99% usable
  draws. No missing outcomes are filled in. With no overlap there is no
  standardized estimate.

The comparison is descriptive. Position can still covary with exact lag,
history layout and previous queries. It cannot identify a causal effect of
query position or recover later payload switches from first-query edits.
