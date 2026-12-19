# H2-T · one guarded G2a matrix

**One attempt, capped at 4,200 seconds for the entire job.** The
[amendment](at-h2t-proposal.md) fixes seed 13 and 977 updates per
model. Both controls must clear validation and the complete v2 screen
before any hybrid can fit. A STOP is final. No continuation, escalation,
selection, alternate permutation, holdout, spacing or G2b decision.

## Budget and provenance

The [GB10 preflight](at-h2t-preflight.md) at `3538e3b` passed the 12
FP32 comparisons per configuration. Preserve its original private
report.json bytes. The runner checks SHA-256
`1939b46dfbb195ce55498773cbdb86d0ad6c05fa73f50c76ca26428d9ea76962`
and computes the forecast before starting a worker.

| Configuration | Training s | Forward only s | Evaluation allowance s |
| --- | ---: | ---: | ---: |
| T0 | 15.82 | 28.78 | 40 |
| T1 | 15.61 | 37.17 | 50 |
| A0 | 205.41 | 208.24 | 220 |
| D0 | 205.79 | 207.26 | 220 |
| D0-L | 205.97 | 206.29 | 220 |
| D1-L-P1 | 206.04 | 207.03 | 220 |
| D1-L-P2 | 206.31 | 209.19 | 220 |
| L16-L | 140.75 | 145.29 | 220 |
| M0 | 120.47 | 128.12 | 143 |
| M0-d | 121.10 | 129.33 | 142 |

Training divides 4,001,792 positions by each measured rate. Forward-only
time scales one 32-sequence forward to 44k, 55k or 72k sequences. Use
the larger of that time and the proposal estimate for each model.
Generation, host work, edits, transfers and scoring can change the rates.
Five timed updates and one forward provide limited evidence.

Using unrounded rates gives 1,443.26 s training plus 1,695 s evaluation.
With 25% reserve this needs 3,922.83 s rounded up to hundredths.
Budget for startup, CPU audit, checkpoints, bootstrap, verification,
descendants and cleanup inside the same 4,200 s. The parent reserves
30 s from min(remaining, 4,200) and includes worker imports in its
limit. It requires the reserved forecast plus 2 s before dispatch.
The worker rechecks the full forecast after the audit and the remaining
forecast before each hybrid. It checks the deadline throughout.

The earlier 36,012,032 A-T training positions plus 409,600 for the
device preflight gives 36,421,632 at entry. Both controls add 8,003,584.
All ten add 40,017,920 for a cumulative **76,439,552 of 100,024,320**.
An interruption may leave uncheckpointed work. Retain the full attempt
reservation pending reconciliation.

## Launch once

Use the reviewed clean checkout with pinned Python 3.12 dependencies
and one exclusive visible GB10. Run only inside the dispatcher guard.
It owns the /proc/uptime entry check, cgroup runtime and termination
of descendants, and client deadline. Enforce the whole-job cap from
the external start, with the client outliving the cgroup. Pass the
smaller of the actual remaining job and allocation seconds rounded
down after setup. Refuse an unguarded or underfunded launch.

Set PREFLIGHT to the original report, JOB_ID to the allocation ID,
REMAINING as above, and WORK to a private directory outside the
checkout. The job directory must be new.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m slrn.at_h2t_matrix --preflight "$PREFLIGHT" \
  --root "$WORK/h2t-matrix" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

## Audit the result

- Match attempt.json, the reviewed commit and the external exit and
  cleanup receipts. A successful job needs exit 0 and report.json
  with `passed=true` and `stop=complete`. A performance miss emits
  report.json with exit 1 and stop `validation` or `controls`. Any other
  failure, missing evidence or late cleanup invalidates the run. Keep
  partial files including progress.json and any interruption record.
  A candidate file alone cannot establish completion.
- streams.json commits the seven seed-13 streams before fitting. The
  worker retains the audited CPU examples across all models, rechecking
  the ordered fingerprints as it consumes them. Each model gets a fresh
  parity check, one final checkpoint.pt, training.json including smoke
  logs, and 16,000 validation rows. The checkpoint binding includes
  commit, configuration, seed, permutation, attempt and manifest hashes.
- After validation, controls.json records the unchanged v2 thresholds,
  pooled T1 bound, ten excess vetoes, and intervention and edit checks.
  lock.json records the successful control gate before the first hybrid.
  Its top-level completion flag remains false until the final report.
- Each completed screen.jsonl has 22,000 rows. Join on case_id in
  identical order using T0 for shared metadata. Every hybrid includes
  18,000 fresh memory-off replays and 10,000 distant edits with both
  reads suppressed. A change above 1e−5 in any distant query logit
  stops the job immediately for T1 or any suppressed hybrid.
- summary.json contains all paired results, per-offset, load and
  permutation contrasts, K90/K50, and descriptive intervals from
  10,000 stratified draws. The primary contrast uses only the seen
  sweep at N=2 and 4 and the same D0-L observations for both D1-L
  permutations. Read-mode contrasts use off minus on. Check opposite
  signs and joint floor or ceiling flags before interpreting the mean.
  Completion is an execution result. The single seed supports no
  formal H2-T verdict.
