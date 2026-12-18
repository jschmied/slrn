# A-T shifted controls

**STOP.** The [A-T shifted controls](results/at-shift-2026-12-18/README.md) missed one negative-control bound.
The recorded procedure does not authorize a retry.

Run the [proposal](at-redesign-proposal.md) at a single clean commit.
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
CUDA_VISIBLE_DEVICES="" python -m slrn.at_shift cpu \
  --original "$ORIGINAL" --root "$WORK/at-shift-v1-cpu"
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
  recipes before fitting. Check the ordered cell digests, original offset
  counts, short prefix and repeated public prefixes. Only near and seen
  requests are eligible. No holdout or spacing stream is opened, even on
  success. The CPU audit verifies examples without scoring any new model.

A complete `cpu.json` binds those reports to configuration and commit.
Record the printed SHA-256 with the reviewed dispatcher request. Preserve
the whole directory. On any failure retain partial files and stop.

## 2. Submit one exclusive GB10 job

Supply `$CPU_SHA256` from the reviewed record, the allocation ID in
`$JOB_ID` and the actual remaining G2a allowance in seconds in
`$REMAINING`. These are dispatcher inputs. The CLI does not reserve a
device. Enforce an external job limit of the smaller of 360 seconds
and the remaining allocation, including interpreter startup, retries,
preflight, writes and cleanup. Pass only the remaining time. Run this
payload once through the dispatcher on one visible GPU.

```sh
python -m slrn.at_shift screen \
  --cpu-root "$WORK/at-shift-v1-cpu" --cpu-sha256 "$CPU_SHA256" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING" \
  --root "$WORK/at-shift-v1-gpu"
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
  and its paired JSONL. The `at-shift-v1` checkpoint identity separates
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
  Inspect edited-label accuracy, T1 far bounds, and per-history joint
  scores against the [preregistered rules](at-redesign-proposal.md#proposed-decision-sequence).
  Intervals are descriptive for this seed.
- Exit zero requires a passing screen. A completed negative decision exits
  nonzero. Any missing final report, including a lone `candidate.json`,
  indicates an incomplete run. Preserve logs, partial rows and any
  `interrupted.json`. Stop on integrity failure, leakage, nonfinite
  values, insufficient allocation or interruption. Never restart to
  improve a result or drop cells to meet a deadline.

Even a pass closes only this control test. H2-T remains unanswered.
Keep A-K closed, D0 frozen and G2b unchanged.
