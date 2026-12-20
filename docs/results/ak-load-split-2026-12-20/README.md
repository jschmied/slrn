# A-K at 64 writes and the frozen channel split

**At 64 writes, K=64 loses the oldest quarter against M0 despite gaining overall.**
Keep the [32-write capacity decision](../ak-capacity-2026-12-20/README.md)
at its tested load. The frozen split gives no reason to spend on a trained
8+8 variant at the original 2,048 bytes per block.

## Where the gain comes from

The [load test](../../ak-load64.md) used 16,384 fresh seed-198 histories,
131,072 queries and one edit per history. K=64 has 12,582 queries on
chronological writes 1–16. All three b10 fits lost accuracy and increased
negative log likelihood (NLL) there against their paired M0. For seeds
25, 26 and 27 the gains/losses in correct answers were 233/560, 324/503
and 276/542. Both intervals clear the adverse margins of −0.5 percentage
points and +0.02 nats. The deficit is detectable and practically large.

Rates are percentages. Differences are b10 minus M0 in percentage points
(pp) or nats per query. Brackets give nominal 95% history bootstrap
intervals. Strict switch requires both original and edited answers.

| K=64 | M0 | b10 | Difference [95%] |
| --- | --- | --- | --- |
| All | 90.420 | 94.133 | +3.713 [+3.633, +3.793] |
| Writes 1–8 | 90.550 | 87.436 | -3.114 [-3.506, -2.721] |
| Oldest quarter | 90.415 | 88.370 | -2.045 [-2.305, -1.789] |
| Second | 90.597 | 92.281 | +1.684 [+1.527, +1.843] |
| Third | 90.344 | 94.722 | +4.378 [+4.260, +4.496] |
| Newest | 90.391 | 96.780 | +6.389 [+6.241, +6.543] |
| Strict switch | 82.841 | 89.345 | +6.504 [+6.222, +6.793] |
| Oldest NLL | 0.55351 | 0.65478 | +0.10127 [+0.09746, +0.10516] |
| All NLL | 0.55491 | 0.40943 | -0.14548 [-0.14692, -0.14405] |

Widening still improves the oldest accuracy gap by 8.027 pp at 64 writes.
The newest minus oldest accuracy gap exceeds M0's by 8.434 pp
[8.149, 8.731]. A high average hides that age dependence.

### Does writes per key dimension explain the curve?

Each row subtracts the seed-196 32-write b10 minus M0 gap from its
64-write counterpart. The old quarter covers 1–8 then 1–16, while the
absolute cut holds ranks 1–8 fixed. The histories are independent.

| K before → after | Cut | Accuracy change (pp) | NLL change (nats) |
| --- | --- | --- | --- |
| 32 → 64 | Quarter | +0.262 [−0.073, +0.599] | +0.00062 [−0.00449, +0.00565] |
| 32 → 32 | Quarter | −7.766 [−8.191, −7.324] | +0.32874 [+0.32188, +0.33578] |
| 64 → 64 | Quarter | −2.083 [−2.353, −1.814] | +0.10234 [+0.09815, +0.10649] |
| 32 → 64 | Absolute | −0.807 [−1.263, −0.348] | +0.04096 [+0.03395, +0.04786] |
| 32 → 32 | Absolute | −10.227 [−10.846, −9.604] | +0.43196 [+0.42228, +0.44193] |
| 64 → 64 | Absolute | −3.152 [−3.557, −2.754] | +0.14268 [+0.13643, +0.14881] |

At equal ratios the quarter change is unresolved, yet the newest quarter
gains +1.382 pp [1.177, 1.588] and the excess age penalty grows +1.121 pp
[0.733, 1.521]. The ratio alone misses the curve. Standardizing by common
lag-band and slot mass gives +0.278 pp and +0.00021 nats for the quarter
(22 cells, mass 0.9594, total variation 0.0380, mean lag shift −0.29).
For ranks 1–8 the estimates are −0.778 pp and +0.03994 nats (18 cells,
mass 0.8978, total variation 0.0907, shift −0.38). Within-band layout,
projections and calibration can still differ.

## Frozen 8+8 split

The [split diagnostic](../../ak-split.md) reuses both open samples.
Full b10 subtracts the entire prediction, half subtracts half in every
column, and add keeps the gate but subtracts zero. Left turns subtraction
off in columns 1–8, right in 9–16. Each uses the frozen b10 weights in both
blocks. M0 was fitted separately. A single FP32 matrix costs 2,048 bytes
per block at K=32 and 4,096 at K=64.

| Writes / K | Mode | All % | Oldest % | Oldest NLL | Newest % | Strict % | All NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32/32 | M0 | 92.26 | 92.30 | 0.5281 | 92.33 | 86.02 | 0.5270 |
| 32/32 | Full | 94.81 | 89.99 | 0.6288 | 97.34 | 90.54 | 0.4119 |
| 32/32 | Add | 92.82 | 92.67 | 0.5116 | 92.82 | 87.11 | 0.5111 |
| 32/32 | Half | 94.09 | 91.59 | 0.5636 | 95.54 | 89.26 | 0.4518 |
| 32/32 | Left | 93.87 | 91.43 | 0.5678 | 95.31 | 88.91 | 0.4611 |
| 32/32 | Right | 93.89 | 91.53 | 0.5685 | 95.31 | 88.95 | 0.4617 |
| 32/64 | M0 | 99.11 | 99.12 | 0.1368 | 99.13 | 98.30 | 0.1363 |
| 32/64 | Full | 99.60 | 99.16 | 0.1357 | 99.82 | 99.25 | 0.0908 |
| 32/64 | Add | 99.35 | 99.34 | 0.1193 | 99.39 | 98.77 | 0.1186 |
| 32/64 | Half | 99.52 | 99.27 | 0.1265 | 99.68 | 99.07 | 0.1023 |
| 32/64 | Left | 99.49 | 99.25 | 0.1274 | 99.65 | 99.05 | 0.1043 |
| 32/64 | Right | 99.51 | 99.27 | 0.1273 | 99.67 | 99.05 | 0.1035 |
| 64/32 | M0 | 66.44 | 66.68 | 1.4907 | 66.65 | 47.59 | 1.4916 |
| 64/32 | Full | 73.66 | 56.61 | 1.9201 | 83.59 | 58.19 | 1.2627 |
| 64/32 | Add | 67.37 | 67.37 | 1.5026 | 67.56 | 48.73 | 1.5001 |
| 64/32 | Half | 71.17 | 62.49 | 1.6901 | 76.40 | 54.14 | 1.3553 |
| 64/32 | Left | 70.20 | 62.14 | 1.7015 | 75.20 | 52.81 | 1.3941 |
| 64/32 | Right | 70.20 | 62.08 | 1.7039 | 75.18 | 52.83 | 1.3951 |
| 64/64 | M0 | 90.42 | 90.41 | 0.5535 | 90.39 | 82.84 | 0.5549 |
| 64/64 | Full | 94.13 | 88.37 | 0.6548 | 96.78 | 89.35 | 0.4094 |
| 64/64 | Add | 91.37 | 91.32 | 0.5364 | 91.38 | 84.52 | 0.5363 |
| 64/64 | Half | 93.03 | 89.95 | 0.5884 | 94.58 | 87.45 | 0.4614 |
| 64/64 | Left | 92.75 | 89.91 | 0.5939 | 94.23 | 86.91 | 0.4751 |
| 64/64 | Right | 92.88 | 89.92 | 0.5937 | 94.41 | 87.26 | 0.4706 |

Both orientations lose overall to half at each load and width. Oldest
accuracy differences sometimes include zero. Oldest NLL consistently
worsens. The table gives split minus half, with both orientations retained.

| Writes / K | Split | All (pp) | Oldest (pp) | Oldest NLL | Newest (pp) | Strict (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 32/32 | Left | -0.214 [-0.246, -0.183] | -0.161 [-0.258, -0.066] | +0.0042 [+0.0036, +0.0048] | -0.229 [-0.288, -0.171] | -0.358 [-0.474, -0.242] |
| 32/32 | Right | -0.201 [-0.233, -0.169] | -0.065 [-0.157, +0.029] | +0.0049 [+0.0043, +0.0054] | -0.237 [-0.297, -0.176] | -0.311 [-0.433, -0.189] |
| 32/64 | Left | -0.025 [-0.034, -0.016] | -0.020 [-0.049, +0.009] | +0.0009 [+0.0007, +0.0011] | -0.025 [-0.041, -0.009] | -0.024 [-0.059, +0.010] |
| 32/64 | Right | -0.012 [-0.021, -0.003] | -0.007 [-0.032, +0.018] | +0.0008 [+0.0006, +0.0010] | -0.004 [-0.021, +0.013] | -0.016 [-0.053, +0.020] |
| 64/32 | Left | -0.974 [-1.039, -0.908] | -0.347 [-0.562, -0.135] | +0.0114 [+0.0096, +0.0132] | -1.205 [-1.333, -1.077] | -1.331 [-1.548, -1.115] |
| 64/32 | Right | -0.974 [-1.040, -0.906] | -0.411 [-0.615, -0.202] | +0.0137 [+0.0119, +0.0156] | -1.219 [-1.343, -1.093] | -1.310 [-1.530, -1.090] |
| 64/64 | Left | -0.279 [-0.314, -0.245] | -0.032 [-0.142, +0.077] | +0.0055 [+0.0047, +0.0062] | -0.356 [-0.421, -0.292] | -0.533 [-0.663, -0.403] |
| 64/64 | Right | -0.153 [-0.188, -0.118] | -0.026 [-0.149, +0.094] | +0.0053 [+0.0045, +0.0060] | -0.177 [-0.242, -0.113] | -0.185 [-0.311, -0.059] |

At 64/K64 the right split gains +0.175 pp [−0.006, +0.359] on ranks
1–8 against half. At 64/K32 add improves oldest accuracy against M0
while worsening oldest NLL by 0.012 nats. Accuracy alone misses this cost.

**Gross recoveries and losses differ.** Counts below pool three fits
at 64 writes. A rescue fixes a full b10 miss. A loss erases a full b10
hit. There are 37,746 oldest and 106,767 newest fit-query opportunities.

| K | Mode | Oldest rescues | Oldest losses | Newest rescues | Newest losses |
| --- | --- | --- | --- | --- | --- |
| 32 | Half | 2283 | 64 | 50 | 7730 |
| 32 | Left | 2419 | 331 | 278 | 9245 |
| 32 | Right | 2408 | 344 | 236 | 9218 |
| 64 | Half | 647 | 52 | 4 | 2350 |
| 64 | Left | 699 | 116 | 24 | 2750 |
| 64 | Right | 718 | 133 | 29 | 2564 |

Both splits rescue more oldest misses and erase more hits. At K=64 the
oldest net differences against half are just −12 and −10 hits. Individual
queries can favor either split. There is no evidence for preserving more
recent hits in aggregate.

## Decision and limits

At K=32 both splits miss all four [retention margins](../../ak-retention.md)
at both loads even at the favorable interval endpoints. These benchmarks
compare oldest accuracy and NLL to M0 and overall accuracy and strict
switches to full b10. They are descriptive here. A post hoc oracle taking
the smaller target NLL of the two splits per oldest query at 64/K32 still
trails M0 by +0.0887 [0.0839, 0.0936] nats against +0.02 allowed. Even
a convex mixture of those probabilities cannot exceed the larger target
probability. Combining features or logits and learning dedicated channels
remain open. Close the current fixed-budget split proposal. Neither screen
trained a model or authorized another fit. The 2,432 positions remain.

## Evidence and uncertainty

Each load has 16,384 histories. We resampled whole histories 10,000 times,
recomputed eligible counts, weighted the three fits equally and used linear
percentiles. Within a load the comparisons share PCG64(3726) draws.
Cross-load changes use separate streams from SeedSequence(3745). Intervals
condition on these fits. Secondary and split comparisons are exploratory.

Both preflights and screens exited 0. All 69 load and 76 split input
hashes matched before and after. Independent reconstruction checked 420
within-load and 48 cross-load effects, then 1,920 split effects with
intervals and 780 transitions. Both preflights replayed exactly. Strict
Mac screen replay differed on 486 and 1,346 floating values respectively
(maximum absolute differences 1.78e−15 and 5.56e−16). This audit used
archived scores without rerunning GPU inference.

| Revision | Artifact | SHA-256 |
| --- | --- | --- |
| acc09f7 | preflight/report.json | a29a344d8a8e42d516081dbb23a0723d581cebaf12da5906554a7ac7bdaaa82f |
| acc09f7 | screen/report.json | e3ba7492290a580c8d5be1b1ded0b39fcbdb61196ba62420c1a423e9995fec30 |
| acc09f7 | screen/natural.jsonl | 172f8bdb619b58fe3f48426eaded3d2597f4af09d349caea0a03bdc3b66b02ad |
| c43e696 | preflight/report.json | e8edee910e73f74c7a9fffc67113e5184f9365af5a2e3125664f37d2f25c8d0b |
| c43e696 | screen/report.json | 80951cfa03e636b7755ce14f95eba662f0bb63abe244606c1043f84db7e8c4b9 |
| c43e696 | screen/split-32.jsonl | f7cebbf55815c3e0a1e287019fdfab69627ed29a12552bb7ae7322b6592bacc0 |
| c43e696 | screen/split-64.jsonl | 544cbf6c31a13001f3861fd0d36cdb3bfbf5d2802c80b6797c8eb260fcfcdb8f |
