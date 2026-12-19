# Running the shared A-K comparison

Use the [frozen protocol](shared-retrieval.md). Keep the original
v2 directory read-only. Point V2 at its root containing preflight,
controls and signal. The stopped signal is part of the archive.
Use a separate new ROOT outside both the checkout and V2. The
runner creates ROOT on first admission. It never writes to V2.

Use one clean reviewed revision throughout in the original environment
with a single visible NVIDIA GB10. Each invocation needs an exclusive
dispatcher allocation, an external cgroup deadline, descendant cleanup
and retained start and exit receipts. The CLI cannot verify external
isolation. Keep console logs, dispatcher receipts and temporary files
outside both evidence directories. No concurrent builds or timing jobs.

| Stage | Minimum estimate (s) | Whole cap (s) | Positions reserved | Cumulative |
| --- | ---: | ---: | ---: | ---: |
| preflight | 900 | 1,200 | 81,920 | 81,920 |
| controls | 1,000 | 1,500 | 0 | 81,920 |
| signal | 900 | 1,500 | 2,007,040 | 2,088,960 |
| final | 2,400 | 3,600 | 7,987,200 | 10,076,160 |

Set JOB_ID from the current allocation and REMAINING to whole seconds
remaining after setup, bounded by the whole cap. The guard subtracts
30 seconds for cleanup and requires more than the estimate plus two
seconds after checking the chain. For later stages it also requires
1.35 times the projected device seconds plus 300 seconds if larger.
It uses one preflight step and one forward per eight sequences for
each arm. The control forecast has **zero optimizer steps**. Forecasts
cannot guarantee completion. Never extend a job to finish a stage.

## Preflight allocation

Set WORK to the private parent. Repeat the exports and directory
settings in each allocation, adjusting V2 if the archive lives elsewhere.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
V2="$WORK/cg-k-v2"
ROOT="$WORK/ak-shared-32x12-v1"
python -m slrn.shared_run --stage preflight --v2-root "$V2" --root "$ROOT" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

Check the [original host commitments](results/cg-k-v2-2026-12-19/README.md)
and all six attention checkpoint hashes. The fresh audit's canonical
`slrn.train.digest` must be
`623a172d130ae1b470b7739b26b52bd57642e52cf06ba1fd852ad6d4f63f6968`.
Verify training seed 62 at 245, 971 and 1,220, evaluation seed 82,
16,000 validation and 30,000 screening histories, 3,000 leakage edits,
2,000 exchanges including six equal-byte pairs and the prior 512
alignment edits. Reject any discrepancy. Seed 61 initialization must
match the original host. Review parity, gradient, cache, measured
resources, position charges and exact restart for all four fixtures.
None of their trained weights may enter another stage.

## One later allocation at a time

Require exit zero, a verified report with passed true and verified
external cleanup before considering the next stage. Independently
check the immediate predecessor's report.json SHA-256 against its
dispatcher log. Set PREVIOUS to that digest and STAGE to just one of
controls, signal or final. Use a new JOB_ID and REMAINING every time.

```sh
python -m slrn.shared_run --stage "$STAGE" --v2-root "$V2" --root "$ROOT" \
  --prior-sha256 "$PREVIOUS" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

1. **Controls** load the two archived 1,220 states, lock both fresh
   validations and re-score the v2 control gates. Inspect
   `controls/controls/decision.json`. A failed gate stops the study.
2. **Signal** fits S32 and native M0 from scratch through update 245.
   Check the paired 768 first-query records per arm, both checkpoints
   and all four checks in `signal/report.json`. Any weak result stops
   both arms. Never resume the old v2 memory checkpoints.
3. **Final** resumes the new 245 checkpoints in place, writes 971 and
   1,220 to the final stage and compares the six validation subsets
   with the signal inputs. Inspect `final/screen/validation.json`,
   both byte probes, paired rows and `final/screen/decision.json`.
   A valid completed measurement may have `flag_followup=false`.
   Only the decision table determines the research outcome.

Preserve all private receipts, raw rows, failed checks and interruptions.
A candidate file alone never suffices. Charge an interrupted attempt
in full. Stop on missing evidence or a failed allocation. No automatic
successor, retry, replacement root or transfer to a different study.
