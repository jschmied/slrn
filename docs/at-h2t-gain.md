# H2-T projected read gain · frozen diagnostic preregistration

**Question.** Does a larger read at the same weights turn the weak
[distant swap response](results/at-h2t-frozen-2026-12-19/README.md)
into replacement wins? What happens to near retrieval at each load?
This is a descriptive intervention on reused examples. Even a positive
result at large gain only shows that the read points in a useful
direction in this test. It gives no H2-T verdict, evidence of learning
at that gain or basis for choosing a model, permutation or operating gain.

## Fix the intervention before execution

Compare **g = 256** with **g = 1**. Use one common scalar for both
blocks of D0-L, D1-L P1, D1-L P2 and M0. The value comes from the
original N=1 subset of the previous diagnostic. This avoids using swap
wins or near accuracy to tune the intervention.

1. For each model and block take the median projected read RMS divided
   by the local pre-read residual RMS, using per-history ratios.
2. The median of the six spectral medians is 0.00058327324. The median
   of the two M0 medians is 0.12077390. Their ratio is 207.0623.
3. Round log2 of this ratio to the nearest integer and exponentiate
   base two. This yields 256. The test suite checks the calculation
   against the committed aggregates. No sweep or model-specific tuning.

Use the existing block multiplication immediately after the final
projection and before residual addition. The first amplified read can
change the second block's local residual. This is a complete forward
from an empty cache on each pass. State transitions, gate, decoder,
parameters and checkpoint files stay fixed. M0 already has a large
read. Applying the same gain deliberately stresses its invariance and
can overwhelm the residual. M0 is an order-insensitive control.

## Inputs, pairing and checks

Use the original [matrix](at-h2t-matrix.md) directory, including
summary.json. Reuse the [frozen loader](at-h2t-frozen.md) with its
pinned report, manifest and checkpoint checks. Verify the matrix
summary hash, full seen and near stream digests and the ordered
(load, lag, case ID) commitment from the four previous swap files.
No new histories, redraws, holdout, replication or spacing.

- **Distant.** Take the same first 32 seen histories for each combination
  of N=2/4 and lag 128/160/192/224, in the prior groups of eight.
  Swap the requested byte with the candidate at the smallest other
  eligible lag. Keep the public request, keys, times and remaining
  values fixed. Record both candidate collisions. Keep the equal-byte
  swap for the exact no-op check, excluding it from directional scores.
  This leaves 127 and 128 effective histories respectively per model.
- **Near.** Replay all 8,000 committed near histories in order, 32 per
  batch. Each of N=1, 2, 4, 8, 16, 32, 64, 128 has 250 histories for
  each lag 8, 16, 24 and 31. Use only the original requests.
- **Identity.** Require exact equality of native and unity query logits
  on every distant original and swap and the first near batch. Require
  unity near correct counts to match the original matrix at every load
  and load-by-lag cell. Require finite outputs, identical no-op logits
  at both gains and M0 swap agreement within absolute 1e-4 plus relative
  1e-5. Check parameter and buffer hashes before and after each model.

## Interpretation fixed in advance

Report each spectral model and each load separately. Retain all lags
and both permutations, including unfavorable results. Use the pooled
counts only as context.

- At each gain the replacement margin is its logit minus the largest
  of the other 255. A **new win** crosses from nonpositive before the
  swap to strictly positive after it. Record the original-label margins
  as well. A **joint win** requires the original to win before the swap
  and the replacement to win after. Distant ties are failures.
- Compare g=256 and unity on the same histories. Count gained and lost
  new wins, edited wins and joint wins. Report the median paired change
  in the edited replacement margin across gains. Within each gain also
  report the median edit effect on both margins and the change in
  replacement minus original logits. That pair shift alone cannot
  establish a win against the other classes.
- Call the direction favorable for a model at a load only if the
  median paired change in the edited replacement margin is positive
  and new wins gained exceed new wins lost. Report joint wins separately
  so a change that sacrifices the original answer remains visible.
  A miss at 256 leaves other gains and read directions unresolved.
  No second gain follows from the outcome.
- Report near correct counts, gains, losses and net accuracy change
  in percentage points at **every** load, with mean paired NLL and
  true-label margin changes. Use the matrix argmax tie convention.
  Flag every net accuracy loss, including one hit. Keep near costs
  separate from the distant result. There is no combined selection score.
- Treat M0 swap deviations within tolerance as numerical noise. If a
  control or integrity check fails, retain the failure and stop.
  A passing job receipt only establishes successful measurement.

## Budget and launch after review

One exclusive GB10. Allow **330 seconds estimated, 540 seconds
whole-job cap** including setup and 20 seconds for cleanup. The earlier
B32 forward rates of 349, 348, 344 and 562 sequences/s imply about
167 seconds for 16,032 near sequences per model. At equal batch
latency, B8 costs four times as much per sequence as B32. Using that proxy for 1,536
distant sequences per model adds 64 seconds. Allow about 99 seconds
more for startup, verification, transfers, scoring and output. These
are planning estimates. No gain run informed them.

Each model has 8,512 sequences per gain plus 544 native parity
sequences. Four models total 70,272 forwards or 35,979,264 positions.
FP32 inference only with TF32 off, zero backward passes, optimizer
updates or training positions. The cumulative training charge stays
at 76,439,552 of 100,024,320. The 245-update experiment stays deferred.

Use a clean reviewed checkout and pinned Python 3.12 environment under
the dispatcher guard. Check entry using /proc/uptime and bound the
whole process tree with a cgroup deadline measured from external
start. The client must outlive cleanup. After setup pass the smaller
remaining allocation or job time, rounded down in seconds. Use a fresh
private output outside the checkout and the read-only matrix directory.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m slrn.at_h2t_gain --matrix-root "$MATRIX" \
  --root "$WORK/h2t-gain" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

Require exit 0, on-time cleanup, matching revision and dispatcher,
report.json with passed=true and all eight verified JSONL files.
Check the recorded state hashes against the previous diagnostic.
Keep the attempt, progress, candidate, final or interruption receipts,
per-model swaps and near files and guard logs private. A partial
candidate alone cannot establish completion.
