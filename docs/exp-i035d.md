# I-035d • Validation accuracy and cost of analytical latent execution

Review draft. One new reserved seed is required. No training, held-out tests, architecture
selection, kernel development or X5 verdict change. Extends [plan D](plan/x4r-layer1-x5-cd.md)
after [I-035e](results/i035e-2026-12-31/README.md). I-035c leaves T1 adoption open.

## What is compared

The I-035e result separates faithful exponentiation of an existing generator from
approximating the operation MLP. A smaller map improved validation accuracy despite
missing native parity. Compare both claims separately. Reuse all eight T2 a1 and
eight diagnostic T1 a3 L-orth checkpoints through orth_validation. Verify the SHA-256
of the published I-035e report and the T2 checkpoint mapping. Consume each fixed
3×6 upper-triangle map and recovered orthogonal basis M. No new extraction.

* Native is the original model step including its state cast. Check reconstructed
  fp32 generator assembly, matrix_exp and update against that step on every path.
* Faithful T2 candidates retain the MLP. Project onto the fixed Hamilton left and right
  bases by Frobenius products divided by four. Exponentiate both commuting parts
  and either multiply their 4×4 matrices or apply qL h qR directly. The factors
  use cos r and sinc r with the series through fourth order below r² = 1e-6.
  The two-factor identity applies to any given so(4) generator.
* The 18-coefficient T2 approximation uses the same two update choices. Additional
  bf16 and fp16 trials lower only the compact matrix multiply, including input
  conversion. Restore fp32 for assembly, trigonometry and state updates. Keep
  native precision for the MLP, solve and exponential. T1 retains fp16 state rounding.
* Report the unsplit cos r I + sinc r A shortcut error with r² = ||A||²/4.
  Its identity requires A² = −r²I. Direct known-law multiplication through M is a
  reference. Cayley solves (I−A/2)Q = I+A/2 on both tasks. Givens rotates T2
  coordinate planes in lexicographic order. These last two change the law.
  All four references are excluded from speed claims.
* Cache native fp32 matrices by exact operation bytes, scoped to task, checkpoint,
  device and dtype. Use a 256-entry LRU in request order. Batch unique misses.
  Include device-to-host keys, lookup, synchronization, transfers, insertion,
  eviction and gathering. Log hit and miss errors, retained bytes, Python overhead
  estimates, compulsory and repeat misses, duplicates and evictions.

## Phase 1 • Accuracy

Before claiming the draw, check fixed double-precision synthetic controls for identity,
inverse, noncommutation, tiny angles, a near-2π input reaching the SU(2) antipode,
reflected basis, mixed generators and action on every basis vector. Require <1e-10
agreement and >0.01 shortcut error on the mixed control. These are operator tests.
All learned-model operations come from V_val with both original and fp32 split checks.

Store losslessly compressed arrays in the accuracy report. Each task has 512 paths,
shared starts, fresh continuous operations, a 256-key dictionary sampled with replacement
(cold or prebuilt), the warm stream with every fourth key replaced by a distinct new
one and an all-unseen stream after prebuild. Evaluate at 1, 16, 64 and 256 steps.
Extend the fresh stream to 512 for descriptive drift. Use batch 128 on the full panel.
Also audit the first batch of 1 and 16 separately for the corresponding timing traces.
Use independent cache instances per workload and batch size. At d64 on the first
fresh batch, track latent separation and decoded cosine from antipodal starts.
No new collapsed pairs (latent distance <1e-7).

Report per checkpoint and workload the truth and native p95 angular distances,
max absolute decoded error, byte equality and zeros. Score SU(2) and SO(3)
separately. Keep quaternion signs. Require finite values and exact skew and native
step reconstruction, with Cayley solve residual ≤1e-4. At each scored depth through
256 require no new zero, ≤0.1° truth p95 regression and retention of any previously
met 10° T2 or 5° T1 bar. Require orthogonality or quaternion unit error ≤1e-4.
Operator maxima include the long diagnostic.

Faithful candidates additionally need ≤0.1° p95 native discrepancy. The structured
matrix also needs elementwise error ≤1e-5. Cache needs that discrepancy bound and
≤1e-5 on hit and miss matrix errors and decoded vectors. Log parity independently
for the compact approximations. They can qualify on truth without qualifying as
native replacements. Exclude a failed candidate in its workload and batch size.
Both faithful T2 candidates must pass throughout for phase 2 to open. A failed
mandatory check exits nonzero. No substitution or reroll.

## Phase 2 • GB10 profile and timing

Require the exact phase-1 file digest, complete passing status, matching mode, seed,
sources, checkpoint pins, device and library identity. Decode its saved arrays only.
Intersect the full-panel and matching trace screens. Use one process, fixed eval mode,
highest fp32 matmul precision, inference mode and device-resident inputs.
Profile one native step separately for each seed and batch, including encode, MLP,
skew assembly, expm, update and decode. Require native identity, launches and device
time. Report profiler-visible FLOPs, runtime calls, synchronization, copies, allocation
events and device memory. FLOP coverage depends on operator support.

For 1, 16 and 128, use the same first 64 steps per workload. Record a separate
two-step warmup, first empty-cache pass and 30 paired blocks with rotating arm
order and reset cache. Synchronize before and after each block. Measure wall and
device event time, peak allocated and reserved bytes, throughput, median and p95
latency, and paired speedup. Isolate operator plus update on the fresh trace.
For prebuilt cache report build separately and included. For stable warm hits estimate
strict break-even calls from median build cost divided by positive median savings,
rounded down plus one. Check with complete calls through 64, otherwise mark unverified.
Report the 95% percentile interval for median paired wall savings including build
over 2,000 resampled blocks. Retain native unless its competitor qualifies on accuracy
and the interval lies above zero. Restrict conclusions to the measured checkpoint,
batch, workload and precision. No fused kernel until a separate reviewed proposal.

## Dispatcher

Use the GB10 correct lane first and exclusive timing lane second. Start with a
4 GB device and 4 GB host estimate. Verify headroom and project runtime from smoke.
Use new files in existing directories. Smoke uses 891823, four paths, batches 1 and 4,
the first pinned model per task and two timing blocks. Add `--smoke` to each phase
and omit the ledger. Optional `--smoke --cpu-smoke` is accuracy-only and cannot
authorize GPU timing. Only the formal accuracy process marks a reservation DRAWN.

```sh
python -m slrn.i035d --phase accuracy --exposure-log LEDGER --out accuracy.json
python -m slrn.i035d --phase timing --accuracy accuracy.json --accuracy-sha256 DIGEST --out timing.json
```

Preserve incomplete reports for review. Timing uses the digest printed on successful
completion of accuracy. Compare performance only from a complete formal timing report.
