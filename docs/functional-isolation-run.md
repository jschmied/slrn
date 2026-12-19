# Functional isolation · private runbook

Use the [frozen protocol and decision table](functional-isolation.md).
A single review covers this revision. Each device stage still needs
its own exclusive allocation, time allowance and external cleanup
receipt. No stage schedules another. Never retry a failed or
interrupted stage, change the seed, resume an older fit or publish
the raw records. Keep logs, exit codes, device telemetry, dispatcher
receipts and all output files outside the checkout. Run no concurrent
builds or measurements.

## Verify the originals on CPU first

Use a clean checkout at the reviewed commit and the original GB10
software environment (Python 3.12.3, PyTorch 2.15.0+cu132,
CUDA 13.2, NumPy 2.5.5). Set `ARCHIVE` to the original gain screen
directory with `gain-audit.json`, `gain-summary.json` and the
`{T0,T1,M0}_ak-read-gain-v1_init21_data22` subdirectories. Each
needs the original `checkpoint-0977.pt`, `checkpoint-0977.json`
and `0977-screening/{report.json,paired.jsonl}`. Published pins
come from the repository. Keep the originals read-only.

Choose separate private paths for `CPU` and `ROOT`, both initially
absent and disjoint from the archive and checkout. Run from the
repository root. Preserve the same environment for every stage.

```sh
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -m slrn.functional_stage --archive "$ARCHIVE" --output "$CPU"
sha256sum "$CPU/receipt.json"
```

Record the printed file digest as `CPU_SHA`. Check the archive
identities, common seed-21 backbone, native and adapter parity,
and the complete audit. The canonical JSON digest of the audit is
`3969c1879e60ee53ef2978cd2e60b012b45d8002214c7c1476048ca39c3a83cf`.
The receipt separately binds the on-disk file digest. Stop before
reserving device work on any mismatch.

## Admit one stage at a time

Expose exactly one GB10 under the dispatcher. Set `TICKET` to its
allocation ID and `SECONDS_LEFT` to the actual seconds remaining.
Use a fresh allocation for each stage. The first call creates
`ROOT` and takes no prior digest.

```sh
python -m slrn.functional_run --stage preflight --root "$ROOT" \
  --archive "$ARCHIVE" --cpu-root "$CPU" --cpu-sha256 "$CPU_SHA" \
  --dispatcher-id "$TICKET" --remaining-seconds "$SECONDS_LEFT"
```

Review the exit, exclusive allocation and cleanup evidence. Require
a successful exit, `passed=true` and a matching SHA-256 for
`$ROOT/<stage>/report.json`. The candidate alone cannot advance the
study. Retain the report digest independently as `PREVIOUS_SHA`.
Set `STAGE` to the single reviewed successor in the table.

```sh
python -m slrn.functional_run --stage "$STAGE" --root "$ROOT" \
  --archive "$ARCHIVE" --cpu-root "$CPU" --cpu-sha256 "$CPU_SHA" \
  --prior-sha256 "$PREVIOUS_SHA" --dispatcher-id "$TICKET" \
  --remaining-seconds "$SECONDS_LEFT"
```

| Stage | Cap (s) | Minimum estimate (s) | Cumulative charge | Review before advancing |
| --- | ---: | ---: | ---: | --- |
| preflight | 1500 | 1000 | 81,920 | Four disposable probes, resources, parity, exact restart and forecasts |
| reference | 1500 | 1000 | 81,920 | Both validation locks, ten T1 bounds, full control and leakage results in controls/ |
| fit | 2400 | 1200 | 4,083,712 | One S32 checkpoint at 977, its binding, steps, gradients, throughput and memory receipts |
| final | 3600 | 2400 | 4,083,712 | Both validation locks, paired cells, probes, substitutions and decision in screen/ |

The guard sets aside 30 seconds for cleanup. Admission also requires
more than the larger of the minimum estimate and 1.35 times the
combined device forecast plus 300 seconds, with a two-second margin.
Forecasts use preflight step and forward costs for batches of eight.
The reference covers 46,000 T0 and 49,000 T1 forwards in sequence
units. The fit covers 977 updates. Each final arm has 46,000 intact,
6,000 leakage and 12,000 native causal sequences. The forecast
allows 70,000 per arm to include short reconstructions and probes.
Charge each attempted stage in full, including a failed worker.
The ceiling leaves 11,536,896 positions.

Keep both paired JSONL files, both exhaustive score matrices,
the validation lock, reports and decision for private review.
Rows at A1 far/1,16,32 carry first-query scores, margins, ranks,
gaps, interference norms, squared other-key coefficients and
undefined ratios. The final stage's `passed` records validity.
Only `flag_followup=true` invites review of a separate replication.
No result from this run authorizes another fit.
