# I-035d • Analytical execution of frozen X5 operators

**Measured on GB10, 2026-12-31. Both phases passed.** The T2 two-factor matrix exponential
(`structured`) kept the learned operation MLP and passed the native accuracy screen in every
cell. Its paired wall saving over native was positive in **120/120** comparisons. On fresh inputs
the median speedups were **1.86×, 1.79× and 1.75×** at B1, B16 and B128. The direct quaternion
action also passed throughout but took longer. For faithful T2 execution on these traces, use
`structured` as the general comparison point. Cache has narrower wins below.

**B1, B16 and B128 mean batch size. Every timed rollout has 64 steps.** The third field in
`cells[task/fit/B/workload]` is B. Accuracy depths are stored **inside** that cell at
`metrics["1"]`, `["16"]`, `["64"]`, `["256"]` and, on fresh inputs only, `["512"]`.
The 512-step extension is descriptive. There is no 256-step timing.

**Scope and decision.** [Registered study](../../exp-i035d.md), seed 891835, runner `86d534f`.
Eight frozen L-orth fits per task (891701–891708, T2 a1 and diagnostic T1 a3), validation families
only. No new training, architecture selection or held-out result. Keep T1 native here. The X5 verdict
and the open [T1 drift question](../i035c-2026-12-31/README.md) stand. The profile does not justify
a custom kernel yet.

## Accuracy and eligibility

The accuracy run evaluated 512 paths in batches of 128 and audited the first 1 and 16 paths separately.
For each fit and workload the timing gate requires the full-panel pass **and** the matching batch's pass.
B1 failure leaves B16 and B128 eligible if their checks pass. The local B128 row is the full-panel row.
There are 40 full panels and 120 fit × batch × workload cells per task.

Through depth 256 the truth p95 must regress by at most 0.1° and retain any previously met
10° T2 or 5° T1 bar. There were no decoded zeros. T2 checks sign-sensitive SU(2) and SO(3)
separately. Faithful implementations also require ≤0.1° p95 discrepancy from native. Cache has
additional matrix and decoded tolerances of 10⁻⁵. The compact maps can qualify for timing on
truth accuracy alone, subject to the operator and separation checks.

| T2 path | Full pass /40 | Local pass /120 | Timed /120 | Positive vs native |
|---|---:|---:|---:|---:|
| Structured matrix | 40 | 120 | 120 | 120 |
| Quaternion action | 40 | 120 | 120 | 120 |
| Linear matrix, fp32 | 40 | 116 | 116 | 116 |
| Linear quaternion, fp32 | 40 | 116 | 116 | 116 |
| Linear matrix, fp16 multiply | 40 | 113 | 113 | 113 |
| Linear matrix, bf16 multiply | 0 | 5 | 0 | — |
| Exact-key cache | 32 | 110 | 96 | 24 |

- **Faithful paths.** Both retain the MLP and exponentiate the two commuting parts of the
  same skew generator. The largest p95 discrepancy across both metrics and all recorded depths
  was below 0.00137°. Structured matrix error was below 3.70 × 10⁻⁶, orthogonality error below
  5.37 × 10⁻⁷ and quaternion unit error below 2.39 × 10⁻⁷. Decodes passed the numerical tolerance
  without being byte-identical. Neither path introduced a collapsed antipodal pair at depth 64.
- **Compact paths.** The [I-035e](../i035e-2026-12-31/README.md) 18-coefficient map replaces the
  646-parameter MLP. No compact variant passed native parity across scored depths in any cell.
  At B1, both fp32 variants missed truth quality for 891701 mixed, 891706 fresh and 891707 cold
  and warm. The fp16 multiply also missed 891701 cold and warm and 891703 mixed. All three passed
  every B16 and B128 screen. Only the compact multiply and its input conversion used reduced
  precision. The bf16 version missed every full panel already at depth 1.
- **Excluded references.** The known law in the recovered basis passed all T2 quality screens
  with privileged information. The unsplit shortcut failed orthogonality in every cell
  (each cell had peak error >0.0018). Cayley failed the truth screen on both tasks and Givens
  failed on T2. None of these references entered the timing comparison.

### Fresh full-panel truth p95 in degrees

Ranges span eight per-fit p95 values, rounded. The sign of a quaternion matters in SU(2).
The last column measures departure from the learned model, even when truth error improves.

| Depth | Native SU(2) | Structured SU(2) | Structured SO(3) | Linear SU(2) | Linear SO(3) | Linear vs native SU(2) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.23–0.30 | 0.23–0.30 | 0.45–0.61 | 0.08–0.12 | 0.15–0.23 | 0.20–0.31 |
| 16 | 0.93–1.21 | 0.93–1.21 | 1.85–2.42 | 0.24–0.39 | 0.48–0.78 | 0.89–1.22 |
| 64 | 2.01–3.31 | 2.01–3.31 | 4.02–6.62 | 0.50–0.77 | 1.00–1.53 | 1.94–3.27 |
| 256 | 4.20–10.34 | 4.20–10.34 | 8.39–20.69 | 1.00–1.50 | 2.00–2.99 | 3.97–10.30 |
| 512 | 6.40–19.33 | 6.40–19.33 | 12.81–38.67 | 1.42–2.12 | 2.84–4.24 | 6.24–19.35 |

At depth 64 the fp16 and bf16 compact multiplies give SU(2) ranges of 0.62–0.88° and
2.78–3.50°. T1 native SO(2) p95 spans 0.06–0.38° at depth 1 and 4.71–178.7° at depth 64.
Successful execution of a learned operator does not establish that the learned law remains accurate.

## Timing on the same saved operations

Each timed call encodes the first B starts, executes 64 chained updates on device-resident inputs
and decodes once. The runner recorded a separate two-step warmup and first empty-cache pass.
It then rotated arm order across 30 paired blocks with synchronized wall and CUDA event times.
A positive comparison requires a strictly positive lower endpoint for median paired wall savings
including build, using 2,000 block resamples within that fit. These intervals describe repeat
timing variation. They do not measure uncertainty across models or multiple systems.

### Fresh T2 rollouts

Entries are medians across eligible fits of each fit's median wall ms and paired speedup.
The three compact B1 columns each have seven fits. All other entries use eight.

| B | Native ms | Structured | Quat | Linear | Linear fp16 | Linear quat | Cache |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23.94 | 12.90 / 1.86× | 16.43 / 1.46× | 11.77 / 2.04× | 12.47 / 1.92× | 15.32 / 1.57× | 26.88 / 0.89× |
| 16 | 23.86 | 13.31 / 1.79× | 16.44 / 1.45× | 12.17 / 1.96× | 12.92 / 1.85× | 15.37 / 1.55× | 32.98 / 0.72× |
| 128 | 25.77 | 14.71 / 1.75× | 17.92 / 1.44× | 12.84 / 2.00× | 13.35 / 1.93× | 16.09 / 1.60× | 77.38 / 0.33× |

Across all workloads, structured speedups span 1.74–1.89× and every lower saving bound exceeds
9.92 ms. The fp32 linear matrix was faster on the fresh trace than its fp16 variant.
A kernel-count or precision argument alone would not have predicted the measured ordering.

| B | Native / structured p95 ms | Native / structured median event ms | Native / structured updates per second | Isolated native / structured ms |
|---:|---:|---:|---:|---:|
| 1 | 24.19 / 12.94 | 23.92 / 12.88 | 2,673 / 4,963 | 24.04 / 13.04 |
| 16 | 24.02 / 13.42 | 23.84 / 13.30 | 42,924 / 76,940 | 23.95 / 13.41 |
| 128 | 26.04 / 14.84 | 25.75 / 14.69 | 317,950 / 557,082 | 25.86 / 14.76 |

Throughput counts 64 × B updates per call. The isolated transition includes operator construction
and 64 chained updates. It was timed once per fit, separately from the repeated end-to-end blocks.
It is close to total latency and sometimes slightly above it. Subtraction cannot resolve the small
encode/decode contribution.

## Where the cache pays

Keys are exact fp32 operation bytes. Each 256-entry LRU is scoped to the task, fit, device
and dtype. Key transfer to host, lookup, batched unique misses, insertion, eviction and gather
are inside the call. Cold starts empty with dictionary draws. Warm prebuilds that same dictionary.
Mixed prebuilds and substitutes unseen keys every fourth step. Unseen prebuilds but never reuses a key.
Fresh uses continuous operations without prebuild.

T2 times below are median wall ms per 64-step call across eight fit medians. **Cache includes
any prebuild**. Hits are measured requests in the timed trace. The final column spans the lowest
lower and highest upper endpoint of eight separate 95% saving intervals in ms, rounded.
It is a range across fits, without a pooled confidence claim.

| Workload | B | Hits / requests | Native | Cache | Positive /8 | Saving bounds across fits |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 1 | 0/64 | 23.941 | 26.883 | 0 | −3.03 to −2.86 |
| Fresh | 16 | 0/1,024 | 23.857 | 32.982 | 0 | −9.35 to −8.99 |
| Fresh | 128 | 0/8,192 | 25.766 | 77.378 | 0 | −52.87 to −51.20 |
| Cold | 1 | 5/64 | 24.145 | 24.946 | 0 | −0.90 to −0.71 |
| **Cold** | **16** | 774/1,024 | 23.896 | 23.254 | **8** | +0.50 to +1.00 |
| **Cold** | **128** | 7,936/8,192 | 25.751 | 11.275 | **8** | +14.36 to +14.61 |
| **Mixed** | **1** | 48/64 | 23.952 | 9.495 | **8** | +14.21 to +14.82 |
| Mixed | 16 | 565/1,024 | 23.869 | 29.676 | 0 | −6.73 to −5.60 |
| Mixed | 128 | 3,723/8,192 | 25.777 | 59.345 | 0 | −34.05 to −33.13 |
| Unseen | 1 | 0/64 | 23.397 | 28.309 | 0 | −5.10 to −4.79 |
| Unseen | 16 | 0/1,024 | 23.852 | 35.198 | 0 | −11.60 to −11.14 |
| Unseen | 128 | 0/8,192 | 25.809 | 79.821 | 0 | −57.01 to −53.29 |

- **Single-call savings.** Cold B16 and B128 and mixed B1 all beat native within one complete call
  on all eight fits. Only cold B128 and mixed B1 also had lower median latency than structured
  on all eight. The registered intervals compare against native only. For mixed B1 the trace alone
  took 7.620 ms, build 1.867 ms and the median of paired totals 9.495 ms (2.535× median paired
  speedup including build). Medians need not add. The reset policy measures a new build each block.
  A 256-key dictionary does not guarantee 75% hits on larger mixed batches because new keys evict
  old ones. On the full B128 mixed audit, 32,768 compulsory misses led to 40,442 repeat misses and
  73,210 evictions over 131,072 requests.
- **Stable warm break-even is unmeasured.** The planned formula was floor(median build / positive
  median saving per warm call) + 1, with a direct check through 64 calls. Every full-panel warm cache
  failed accuracy on both tasks. All 48 warm cache timings are absent, all `break_even_calls` are null
  and no repeat check ran. This gives no numeric warm threshold. The mixed B1 result concerns one
  build-inclusive call with misses.
- **Why warm failed.** T2 full warm hit every request. Cached hit and miss matrices across T2 stayed
  within 2.39 × 10⁻⁶ of native. Yet at depth 256 the maximum absolute decoded-vector error per warm
  fit reached 1.04–1.41 × 10⁻⁵, above 10⁻⁵ on all eight. Warm B1 passed locally on eight and B16 on
  six. Exact key matching does not imply identical floating-point execution at different build batch
  sizes. The report does not isolate the source of the small numerical differences.
- **T1 diagnostic.** Cache passed 66/120 local checks. The intersection allowed 45 timings, seven
  fits per batch on fresh (891703 excluded) and eight on unseen. Zero positive intervals. On fresh
  B1/B16/B128, cache medians were 33.52/36.89/80.84 ms against native 30.41/27.65/29.18 ms
  across all native fits. Full-panel cold, warm and mixed all failed the decoded tolerance.
  The maximum warm depth-256 error reached 0.01011. T1 retains fp16 state rounding.

## Native profiler and kernel decision

**Measured.** Each profile covers **one instrumented native step** including encode and decode.
The table reports per-section medians in device µs across eight fits. The share is the median
of each profile's exponential time divided by the sum of its six named section times.
It describes these profiler ranges only.

| Task | B | Encode | Op MLP | Assemble | Matrix exp | Update | Decode | Exp share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T2 | 1 | 1.74 | 43.25 | 105.58 | 915.99 | 1.50 | 1.73 | 85.7% |
| T2 | 16 | 1.89 | 32.93 | 78.22 | 618.11 | 1.47 | 1.86 | 84.1% |
| T2 | 128 | 36.56 | 64.03 | 88.51 | 689.71 | 1.50 | 12.86 | 76.8% |
| T1 | 1 | 183.09 | 73.63 | 110.09 | 929.93 | 78.80 | 1.73 | 67.8% |
| T1 | 16 | 121.28 | 50.96 | 80.51 | 669.18 | 67.51 | 1.86 | 67.6% |
| T1 | 128 | 123.42 | 77.24 | 81.39 | 694.24 | 68.54 | 13.76 | 65.3% |

Median runtime event counts per profile and profiler-visible FLOPs follow. Launch counts use
`cudaLaunchKernel` only. T1 B128 also has one `cuLaunchKernel` event per profile.
Each profile records two device synchronizations, including profiling instrumentation.

| Task | B | Launch | Async copy | Stream sync | Visible FLOPs |
|---|---:|---:|---:|---:|---:|
| T2 | 1 | 53 | 17 | 8 | 2,037 |
| T2 | 16 | 52 | 13 | 5 | 31,104 |
| T2 | 128 | 60 | 13 | 5 | 247,040 |
| T1 | 1 | 62 | 20 | 8 | 11,141 |
| T1 | 16 | 62 | 15 | 5 | 167,936 |
| T1 | 128 | 65 | 15 | 5 | 1,348,096 |

The exponential dominates the typical native step. FLOP coverage is partial. Named ranges can
include gaps and profiler overhead. Their CPU fields report zero and there are no explicit
malloc/free rows in the retained events. Neither observation establishes zero cost. The single-step
range times cannot be divided by 64-step wall latency to estimate a host fraction. CUDA event
latency can include device idle gaps. The archive has no clock or throttle telemetry, so small
differences such as cold B16 are specific to this run.

**Judgment.** The measured speedup already comes from avoiding general matrix exponentiation.
The profile does not locate a residual bottleneck in structured execution. B128 costs only about
14% more than B1 for fresh structured calls despite 128 times the paths. Dispatch and repeated small
operations are plausible contributors. Before proposing a custom kernel, measure a warmed complete
structured rollout with a host/device timeline and compare eager execution with a launch-reducing
control at unchanged precision and accuracy. No fused kernel or system-wide speedup is established.

## Archive and verification

- [Accuracy](accuracy.json) and [timing](timing.json) are byte-identical to the formal reports.
  [SHA256SUMS](SHA256SUMS) covers both and the derived [comparisons CSV](comparisons.csv).
  Timing pins the accuracy digest `a18e6553cad02462f7c23e48b6a210c02d2e95ad04f7d18422bc28179616a7db`.
  Both phases used NVIDIA GB10, PyTorch 2.15.0+cu132, CUDA 13.2, Python 3.12.3 and NumPy 2.5.5.
- Accuracy took 406.77 s and timing 659.78 s. Reported device peaks were 35.32 and 34.07 MB.
  Peak RSS was 3,104,168 and 2,830,476 KiB respectively. The largest timed block reservation
  was 35,651,584 bytes. At 256 entries the cache retains 16 KiB of T2 or 64 KiB of T1 matrices
  plus 3 KiB or 1 KiB of keys. Full warm audits report 34,960 index bytes and 26,880 wrapper
  bytes per cache, shallow Python estimates. Per-block initial, extra and peak bytes are in timing.
- Review verified all five part hash prefixes, the combined archive and its three internal hashes,
  matching phase identities, source and checkpoint pins against I-035c/e, and the saved controls.
  Synthetic double errors were below 7.67 × 10⁻¹⁶ with mixed shortcut error 0.7836. Native
  instrumentation and skew residuals were zero. The maximum Cayley solve residual was below 8.35 × 10⁻⁷.
- Review replayed LRU counts from the saved inputs and recomputed eligibility from recorded metrics,
  the summaries and paired intervals for 966 timed rows from 28,980 block measurements. The CSV includes 1,200
  candidate and native rows, keeping excluded cells blank for timing. Parity columns summarize the
  decoded checks through depth 256. The full and local pass columns also use operator and collapse
  checks as applicable. Positive flags use paired **build-inclusive** savings. Raw `speedup` and
  `ops_per_sec` in the timing report exclude prebuild. The CSV adds paired inclusive speedup.
  No new panel, model evaluation or GPU run was used in this recount.
