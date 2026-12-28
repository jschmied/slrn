# I-026 · Exp 6 · No CPU speed advantage for static M8b at K = 40

**Measured on 2026-12-28.** All twelve arms cleared quality on all four seeds.
The candidate took 2,146 ns per request, 8.4% longer than scalar-B with hard slots
and 75.6% longer than the hard-slot D4 interpreter. Both comparisons failed
the [registered](../../exp6.md) 20% saving requirement. Retire this speed claim
for static noisy lookup on this host. Streaming updates and other hardware remain open.

| Mixed comparator | Candidate / comparator | One-sided 95% upper bound | Required for both |
| --- | ---: | ---: | ---: |
| Fastest eligible scalar lookup, hard | 1.0844 | 1.0867 | ≤0.80 |
| Fastest explicit executor, hard | 1.7556 | 1.7589 | ≤0.80 |

The distinct-slot diagnostic gives the same hard winner and ratio. Static M8b and
compiled lookup share a kernel. The small timing difference between those aliases
cannot establish a mechanism advantage. Each of 10,000 paired bootstrap draws
resampled eight blocks within each seed and reselected the fastest eligible comparator.

## Online traversal

Frozen scalar-B fits 891103–106 paired in order with tests 891201–204. Each test
used eight dictionaries of 40 keys, 128 requests per dictionary, and both clean
and mixed queries on the same graphs. Dev 891200 selected soft inverse temperature
32. The mixed table gives ordinary successes out of 3,072 per column. Joint
requires answer, full route and exact STOP together. Clean joint was 3,072/3,072
throughout. All arms on both conditions had exact ordinary STOP, no ties or
cap misses and 512/512 strict twins with both trajectories joint. The threshold
was 92/96 at each d1–8 and 122/128 pairs in both conditions in ≥3/4 seeds.

| Arm | Mean ns/request | Answer | Route | Joint |
| --- | ---: | ---: | ---: | ---: |
| explicit-hard | 1222.1 | 3068 | 3070 | 3067 |
| explicit-compiled | 1407.0 | 3071 | 3072 | 3071 |
| explicit-m8b | 1407.4 | 3071 | 3072 | 3071 |
| explicit-demix | 1652.9 | 3071 | 3072 | 3071 |
| explicit-soft | 1695.2 | 3064 | 3066 | 3063 |
| scalar-hard | 1978.6 | 3068 | 3070 | 3067 |
| scalar-m8b | 2145.6 | 3071 | 3072 | 3071 |
| scalar-compiled | 2147.2 | 3071 | 3072 | 3071 |
| scalar-demix | 2397.5 | 3071 | 3072 | 3071 |
| scalar-soft | 2436.7 | 3064 | 3066 | 3063 |
| explicit-pair | 15062.4 | 3072 | 3072 | 3072 |
| scalar-pair | 15844.7 | 3072 | 3072 | 3072 |

## Audit

- [Seed and depth counts, timing and verdict](report.json) reproduce the sealed report.
  [Mixed rounds](rounds.csv) contain all 640 measured batches, in ns per 128 requests,
  grouped by seed, dictionary and repeat. [Resources](resources.csv) gives per-arm
  bytes and estimated work per mixed block, including builds. Whole-process peak
  RSS was 780,365,824 bytes. Traced workspace may miss native BLAS scratch.
- One aarch64 CPU thread, three warmups and 20 shuffled rounds per block.
  Timings include a build, online reads and execution through STOP. See the
  [runbook](../../exp6-run.md) for profiling limits, work estimates and exclusions.
- Registration `5bde2e9`, runner `7d48868`. The original run verified both
  manifests. A separate cross-host replay checked file seals, sources, checkpoint
  hashes, inputs, all decision arrays, counts, work and bootstrap verdict for dev
  and all 32 test blocks. Host metadata differed. The dev streaming/static maximum
  gap changed from 2.80e-6 to 2.38e-6, both below 1e-4. Timing and peak memory
  are original observations.

| Manifest | SHA-256 |
| --- | --- |
| Dev | `f3d9b1660b21eac707dc5557f0aaf96e30bc626c76827722b9cfb2094544f6d7` |
| Full | `740adb1700809688bdc9fad2d1d06f39ee1c2e8c391216f13fc0f554489f8254` |
