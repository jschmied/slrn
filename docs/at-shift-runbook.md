# A-T shifted controls · one v2 confirmation

The [v1 result](results/at-shift-2026-12-18/README.md) remains **STOP**.
Its [archived procedure](https://github.com/jschmied/slrn/blob/469b881380d02fe0cf3aee6c87b479bee35985a2/docs/at-shift-runbook.md)
cannot authorize another attempt. The current runner accepts only
`--protocol at-shift-v2`. Use seed 12 for data and both initializations.
Never import a v1 manifest, checkpoint, receipt or score.

After review and merge, run the [amendment](at-redesign-proposal.md#confirmation-amendment-for-at-shift-v2)
at a single clean commit.
Use Python 3.12 with the pinned dependencies in the editable checkout.
Keep the original runs read-only and use two **new** private directories.
Store all evidence outside the checkout. The commands below assume the
repository root and a private parent directory in `$WORK`.

## 1. Check the original failure and the new controls on CPU

`$ORIGINAL` must contain the trusted original `T0_AT_s11_v011` and
`T1_AT_s11_v011` folders. Each supplies `checkpoint-2442.pt`,
`checkpoint-2442.json` and `2442-validation/report.json`. The archived
reports supply the weight hashes. The public CSV alone cannot authenticate
weights. A missing input stops the check. Never fit a replacement.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_at_shift_*.py tests/test_causality.py
CUDA_VISIBLE_DEVICES="" python -m slrn.at_shift --protocol at-shift-v2 cpu \
  --original "$ORIGINAL" --root "$WORK/at-shift-v2-cpu"
```

Use only the listed tests for this screen. Other suites exercise the
sealed offset and spacing streams. The dedicated runner accepts no
split, phase, sweep, budget override or seed option. Never invoke the
native auto driver or full freezer as part of this procedure.

Inspect the four reports before scheduling any device work.

- `replay.json` verifies the validation hash, original N=4 scores,
  990/986 distinct histories, 172/205 changed winners and 0/1 fully
  correct triples. Check `at-shift-replay.jsonl` for per-request
  attention and margins. The same-weight transplant and forced V tests
  are diagnostic. Even a low forced score has no veto.
- `geometry.json` covers the scalar bound, layout, masks, digit recovery
  and planted failures. `isolation.json` covers native parity, cache,
  causality, local visibility, resets, padding and gradients.
- `streams.json` freezes training, validation and the permitted evaluation
  recipes before fitting. Verify namespace `at-shift-v2` and seed 12.
  Check the ordered cell digests, original offset counts, short prefix
  and repeated public prefixes. Only near and seen
  requests are eligible. No holdout or spacing stream is opened, even on
  success. The CPU audit verifies examples without scoring any new model.

A complete `cpu.json` binds those reports to configuration and commit.
Record the printed SHA-256 with the reviewed dispatcher request. Preserve
the whole directory. On any failure retain partial files and stop.

## 2. Submit one exclusive GB10 job

Supply `$CPU_SHA256` from the reviewed record, the allocation ID in
`$JOB_ID` and the actual remaining G2a allowance in seconds in
`$REMAINING` (positive whole seconds rounded down). Run once on one
visible GPU. The dispatcher must time the **entire job**, including
startup, preflight, writes, descendants and cleanup. Enforce TERM at
350 seconds and KILL by 360 seconds from job start. If less time is
available, advance both deadlines by the shortfall. No grace after the
cap. Stop if the dispatcher cannot enforce that limit.

Use Bash and GNU timeout inside the allocation. Pass the total remaining
seconds to the parent, which independently reserves ten seconds for
cleanup. The wrapper starts before Python. Keep the external dispatcher
limit even if the parent exits early with live descendants.

```bash
set -eu
[[ "$REMAINING" =~ ^[1-9][0-9]*$ ]] || exit 1
limit=$(( REMAINING < 360 ? REMAINING : 360 ))
(( limit > 10 )) || exit 1
exec timeout --signal=TERM --kill-after=10s "$((limit - 10))s" \
  python -m slrn.at_shift --protocol at-shift-v2 screen \
  --cpu-root "$WORK/at-shift-v2-cpu" --cpu-sha256 "$CPU_SHA256" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING" \
  --root "$WORK/at-shift-v2-gpu"
```

The parent watches wall time and kills an overrun. The worker checks the
CPU evidence, synchronized FP32 parity and remaining time. The 25%
reserve uses previous rates initially and measured control rates as they
arrive. The provisional 0.042 to 0.068 GPU hours remain estimates.

The two shifted controls share initialization, examples and the update
budget. Both train to 977. If T0 seen or T1 near has fewer than 900
correct out of 1,000 on N=4 validation, continue both to 2,442 with
exact restored step-978 parity. Validation alone chooses the budget.
Smoke checkpoints are measurements only. The runner permits continuation
inside this job only. It refuses to overwrite an existing output root.

## 3. Read the decision

- `attempt.json` and `preflight.json` identify the job and inputs. Keep
  each control's numbered weights and sidecars, each validation JSON
  and its paired JSONL. The `at-shift-v2` checkpoint identity separates
  shifted and native controls despite identical tensor shapes.
  T0 and T1 have no spectral permutation, so the shifted model uses
  that checkpoint field for its namespace. Native replay retains `P1`.
  Only the diagnostic transplant copies the verified native weights
  into a shifted model. Training rejects cross-loading in both directions.
- `lock.json` records the successful validation budget before the first
  scored screen. A miss at the cap ends the run without opening that
  evaluation. The screen saves `at-shift-paired.jsonl` for all 22,000
  independent base histories. Repeated requests count as one history.
- Only a complete parent-written `report.json` records a decision. Read
  `passed`, `stop`, `locked_updates`, `validation` and, when available,
  `screen.reasons`, `screen.cells` and `screen.capacity`. Check the
  dispatcher receipt, elapsed time, memory, SHA-256s and all denominators.
  Verify all positive floors, including edited labels and intervention
  pairs and triples, against [steps 1–3](at-redesign-proposal.md#proposed-decision-sequence).
- Check `metrics.edit_max_abs` ≤1e−5 separately for all ten T1 seen
  sweep and replication cells. Check `screen.pooled_t1_seen` against
  the original T1 counts in `by_offset`. Expect 40 groups of 250,
  10,000 histories and 10,000 bootstrap draws. Require one `upper95`
  ≤0.01390625. Keep replications distinct. Exclude edits, validation
  and interventions from this calculation.
- Also require `screen.t1_seen_excess.passed`. Match its ten cells by
  stream and load to the same original responses, 1,000 per cell.
  Check each hit count and inclusive one-sided tail under Binomial(1000,
  1/256). The first count with tail below 0.005 is 11. **Stop on any
  cell with 11 or more hits**, even when the pooled bound passes. Verify
  each failing cell appears in `screen.reasons`. The per-cell bootstrap
  intervals are descriptive. The edit veto is independent of both tests.
- Require the dispatcher receipt to show a clean, timely exit. A timeout
  or interrupted job invalidates even a written report.
- Exit zero requires a passing screen. A completed negative decision exits
  nonzero. Any missing final report, including a lone `candidate.json`,
  indicates an incomplete run. Preserve logs, partial rows and any
  `interrupted.json`. Stop on integrity failure, leakage, nonfinite
  values, insufficient allocation or interruption. Never restart to
  improve a result or drop cells to meet a deadline.

Even a pass closes only this control test. H2-T remains unanswered.
Keep A-K closed, D0 frozen and G2b unchanged.
