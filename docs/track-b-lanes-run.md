# Track B · Lane and group ablation runbook

[Draft B v2](track-b-lanes.md) is frozen byte for byte on bc20efd
(SHA-256 404877833622300c3cebdef1221f374eaeecc40490968d6afd9f5eb431bed2d9).
The source pin covers the iteration dependency set, this implementation,
tests, registration and runbook. All tasks use that reviewed code pin.
Each task has a distinct sealed protocol and requires its own reviewed
probe digest. Use the Python 3.12 transfer environment. Set PIN to the
reviewed value after comparing the printed pin. Use fresh directories
under OUT outside the checkout. Preserve stdout, stderr, status, dispatch
time and interrupted attempts separately. Keep every seed and miss.

## CPU verification

Run once per TASK in D4, S3, Q8. Use each original printed report hash
when verifying or replaying. Run the tests once for all three tasks.

```sh
python -B -m pytest -q tests/test_lanes.py tests/test_dihedral.py tests/test_c3.py
python -B -m slrn.lanes_run pin
python -B -m slrn.lanes_run smoke --task "$TASK" --source-sha256 "$PIN" --out "$OUT/smoke-$TASK"
python -B -m slrn.lanes_run verify --out "$OUT/smoke-$TASK" --report-sha256 "$SMOKE_SHA"
python -B -m slrn.lanes_run replay --out "$OUT/smoke-$TASK" --report-sha256 "$SMOKE_SHA"
```

Smoke uses the registered fixture seed, one warm and two main cycles,
diagnostic-sized test panels, one timing repeat and 100 bootstrap draws.
It forces expansion after recording the actual gate. Ignore smoke scores
and projections. The tests also exercise a closed gate on a disposable
CPU fixture. The only successful smoke verdict is smoke_only.

## After implementation review and authorization for disposable probes

Use each TASK again in a separate GB10 invocation. Verify before cost review.

```sh
python -B -m slrn.lanes_run probe --task "$TASK" --source-sha256 "$PIN" --out "$OUT/probe-$TASK"
python -B -m slrn.lanes_run verify --out "$OUT/probe-$TASK" --report-sha256 "$PROBE_SHA"
```

Review measurements.json and scores.json for all tasks before scoring.
Use C3 timing on the cyclic law. Each arm uses nine disposable batches
with cosine schedule over nine steps, warming the optimizer, counting
one update, warming the timer and taking five synchronized measurements
per length. The probe trace records the nine counted updates. Record
median times and peak allocation. For the first 192 words of each final
length, save serial, tree and inclusive prefix logits. Check both
alternatives against serial at absolute and relative tolerances 1e−3.
Read times include the head. Report its isolated time separately.
The streaming state excludes scratch, parameter storage and materialized
operators. Counted FLOPs omit unsupported operations.

The cost estimate uses 125 warm and 150 main cycles per fit and either
36 (D4/S3) or 32 (Q8) batches at each of nine lengths per full evaluation.
Report four initial fits or twelve fits and twelve evaluations per cell,
two cells per task. Sum projections across tasks. Add diagnostic panels,
staging, CPU work, dispatch and actual verification times separately.
The probe cannot establish accuracy. Its verdict is timing_only.

## Only after cost review and separate screen authorization

Run each TASK for both REP slots 1 and 2 independently with the matching
PROBE_SHA. No other seed selection is supported. Preserve the probe
directory. Each screen revalidates the probe before generating its own
bank. Verification binds the embedded probe receipt to the supplied hash.

```sh
python -B -m slrn.lanes_run screen --task "$TASK" --rep "$REP" --source-sha256 "$PIN" \
  --probe "$OUT/probe-$TASK" --probe-sha256 "$PROBE_SHA" --out "$OUT/$TASK-$REP"
python -B -m slrn.lanes_run verify --out "$OUT/$TASK-$REP" --report-sha256 "$SCREEN_SHA" \
  --probe-sha256 "$PROBE_SHA"
python -B -m slrn.lanes_run replay --out "$OUT/$TASK-$REP" --report-sha256 "$SCREEN_SHA"
```

Use the four printed primary screen digests and their two matching probe
digests. The comparator verifies all four cells and rejects duplicates,
missing cells, mismatched probes and Q8. Report both Q8 cells separately.

```sh
python -B -m slrn.lanes_run compare \
  --cell "$OUT/D4-1" "$D4_FIRST" "$D4_PROBE" --cell "$OUT/D4-2" "$D4_SECOND" "$D4_PROBE" \
  --cell "$OUT/S3-1" "$S3_FIRST" "$S3_PROBE" --cell "$OUT/S3-2" "$S3_SECOND" "$S3_PROBE"
```

## Interpretation

* A failed diagnostic or apparent commuting success closes that scored
  cell before final scoring. Review any C group success against its
  FP64 count replay and both serial margins. Other cells remain independent.
* The final contrast keys name candidate then reference. Counts 10 and
  01 are candidate-only and reference-only wins. At a joint ceiling,
  extra_losses_to_margin counts additional reference-only wins needed
  to reach the one-point margin in the observed gap. Report control
  qualification alongside each interval. Only the width-12 contrast
  at 256 enters retention. A failed reference leaves it inconclusive.
  Stress remains descriptive. A false aggregate can include unresolved
  cells. Inspect individual verdicts before interpreting a miss.
* Operator diagnostics use CPU FP64 on saved parameters, including the
  first 64 diagnostic length-32 words and opened length-512 words.
  Q8 reports all-pair sign relation and sign_among_errors separately
  from accuracy. Check Q's cyclic and group status alongside the Q8
  diagnostics. Each commuting review or integrity failure requires
  resolution before making claims.
* Verification requires exact starts on a compatible CPU platform,
  regenerated streams and a sealed recount. Replay diagnoses start
  drift, logit differences, ties and argmax changes without issuing a
  verdict. Neither authenticates hardware time or retrains checkpoints.
