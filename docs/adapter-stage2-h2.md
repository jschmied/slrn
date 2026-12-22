# Stage 2 · Can more H2 updates or a fixed relative norm improve discrimination?

**Development screen only.** This is the fourth use of these 256 dev
histories. Any favored comparison must be pinned and confirmed on a
fresh, disjoint dev draw before it counts as an advance toward multi-fact
or paraphrase. No fresh draw here. Keep test and confirmation sealed.
Always stop for review. No automatic continuation or checkpoint choice.

## Freeze the inputs and intervention

Use the [screen](adapter-stage2.md), [trace](adapter-stage2-trace.md)
and [swap](adapter-stage2-swap.md) receipts through 8cd2e92. Require
the swap report SHA256
`e1cb4903173d8b3a9e155004f4d5c2a9f3f06b1c746d2ea945ec3bce99278097`.
Reproduce Stage 2 input and writer digests, native slot selections,
and the frozen KV reference. Same 512 ordered training histories,
64 train-pool calibration histories, and 256 paired dev histories.
Keep Qwen, COMMON, retrieval, keys and stored BF16 values frozen.
Use one linear H2 projection per fit. No teacher or new data.

Before training record **one scalar**. On the 512 calibration questions
compute the FP32 norm of the frozen KV projected delta including its
native scale divided by the FP32 norm of the clean post-RMSNorm delimiter.
Take the midpoint of the two central sorted ratios in FP64. Save all
ratios, the median and its digest. Never derive a scalar from dev.

- N uses the native H2 scale and A parameterization.
- F uses that same projection initialization. Normalize its FP32 output
  to a unit vector and multiply by the clean delimiter norm and the fixed
  calibration scalar. Differentiate through the norm. Preserve zero-signal
  bypass. Reject nonfinite or degenerate nonzero projections. Apply the
  chosen delta in one BF16 addition at the delimiter after final RMSNorm.
- R evaluates each N matrix frozen under the F rule. It has no updates.
  Rotate, derange or replace the memory before computing any projection.
  Keep KV as the frozen prior-budget reference in every comparison.

## Four sequential fits

Cross N and F with two schedules. Each starts from seed 61, the same
copied matrix, a fresh Stage 2 AdamW and full-vocabulary CE. Run 256
updates per fit, eight ordered passes of 32 batches of 16 histories ×
eight questions. For zero-based i use these rates.

- Cyclic C uses 0.0005 × (1 + cos(π (i mod 64) / 64)). Never reset
  optimizer state inside a fit.
- Long L uses 0.0005 × (260/257) × (1 + cos(π i / 256)).
  Summed learning rate is 0.130 for each schedule.

Run NC, FC, NL, FL. At NC step 64 require exact original A matrix,
clean and edited predictions and CE, and all four substitution scores.
Check the native loss trajectory. Stop on any replay drift. Retain all
1,024 measured updates and both checkpoints for every fit. No extra
optimization in preflight. Estimate 2–5 GB10 minutes. Enforce a 600 s
parent deadline including setup. Measure cached scoring and gradient
costs, reserve a 25% margin and verify the remaining budget with measured
optimizer steps. Keep partial evidence on failure.

## Read the result

**Step 256 is primary.** Step 64 checks replay and early behavior.
At both steps report N, F and R under both schedules beside KV. Record
clean train and dev top-1, CE, gold margins against space and strongest
other listed value, edited results, strict before-and-after hits on the
changed query, earlier and later unchanged flips and losses by write
order, plus wrong, shuffled, zero and other-history substitutions.
Save per-question data, realized relative norms and per-update logs.
Show paired dev top-1 and strict changes with descriptive 95% percentile
intervals from 10,000 shared draws of 128 intact adjacent history pairs,
seed 65. No multiplicity or confirmation claims.

Compare F−N, F−R and R−N within each schedule, L−C within each rule,
every row against KV and step 256 against 64. Use both higher clean
dev hits and lower clean CE for a gain. Require clean above all four
substitutions and flag any increase of a substitution hit rate by more
than 1 percentage point versus the comparator. Report adverse strict
and collateral changes for review. Do not select a best cell.

- NC gains from 64 to 256 isolate extra cycles under the same prefix.
  Check NL against NC at 256 for schedule dependence. The first 64
  long steps differ in learning rate. Extra passes do not add diversity.
- F gains over both N and R under both schedules motivate testing norm
  constraints during learning. Consistent R gains over N alone motivate
  calibration first. Fixed norm changes initialization magnitude and
  gradients. It cannot reproduce KV's varying per-query strengths.
- Train-only gains suggest testing diversity. Mixed effects, schedule
  reversals or adverse controls require review. KV had 1,888 distinct
  training histories. This screen cannot attribute its advantage solely
  to schedule or exposure. No outcome bypasses fresh-dev confirmation.
