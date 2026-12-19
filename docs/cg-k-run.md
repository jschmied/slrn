# CG-K early stages

Follow the [reviewed protocol](cg-k.md) and run only these three jobs
in order. Use the same clean reviewed checkout, environment and private
output root throughout. Each invocation needs its own exclusive GB10
dispatcher allocation, external start, cgroup deadline, descendant
cleanup and exit receipt. Reserve 30 seconds for cleanup inside each
cap. Set JOB_ID and REMAINING anew for each invocation. REMAINING is
the smaller of the remaining allocation and whole-job time, in seconds
rounded down after setup. Logs belong outside the evidence directories.

| Stage | Planning estimate, s | Whole cap, s | Positions reserved | Cumulative |
| --- | ---: | ---: | ---: | ---: |
| preflight | 900 | 1,200 | 204,800 | 204,800 |
| controls | 1,000 | 1,500 | 7,954,432 | 8,159,232 |
| signal | 1,400 | 2,100 | 8,028,160 | 16,187,392 |

These are admission estimates. At the two later stages the runner also
requires room for 1.35 times the projected device work plus 300 seconds.
For each arm the projection uses its individual preflight update time
and forward time per eight sequences. Allow 46,000 T0 and 49,000 T1
evaluation sequences and 2,304 signal sequences per memory arm. These
are single-sample estimates. The hard cap remains in force on any stall.

## First job

Set WORK to a private directory outside the checkout. The root
`$WORK/cg-k-v1` must not exist yet. Use these settings in all three jobs.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ROOT="$WORK/cg-k-v1"
python -m slrn.cg_k_run --stage preflight --root "$ROOT" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

The CPU audit must reproduce the private aggregate commitment
`2db0cd9662a87b5cb7dac1c4c6b115b53af374cf49749509b1ef781663ef73c1`
using the canonical JSON digest in slrn.train. It checks prior receipts,
calibration, the unused training suffixes, public histories, intervention
overlap and all new stream hashes. Fixture steps use separate inputs
and disposable state. Check phase, gradients, dense and masked paths,
cache, resume, real matrix parity, memory sizes and position count.
Logical forward FLOPs cover the specified arithmetic in
`slrn.cg_k_preflight._flops`. They exclude elementwise backbone,
normalization, nonlinearities, parallel scan overhead and masked work.

## Second job

Check the preflight exit, external cleanup, logs and final report.
Use the verified SHA-256 of preflight/report.json as PREFLIGHT_SHA.
Do not modify prior evidence. The runner checks its inventory.

```sh
python -m slrn.cg_k_run --stage controls --root "$ROOT" \
  --prior-sha256 "$PREFLIGHT_SHA" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

T0 and T1 save at 245, reload and continue to 971. Both validation
thresholds must pass before any screening. Check the locked controls,
full matched screening grid and leakage decision. Keep the 245 and
971 checkpoints with their training records. A control miss closes
the attempt before any memory fitting.

## Third job

Only after a clean control pass use the verified SHA-256 of
controls/report.json as CONTROLS_SHA. The chain includes preflight.

```sh
python -m slrn.cg_k_run --stage signal --root "$ROOT" \
  --prior-sha256 "$CONTROLS_SHA" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

The eight memory arms stop at 245, even when the signal gate passes.
Check 768 paired histories per arm. Replay native, unity and 256×,
reconstruct target and interference before gating and after projection,
and retain wrong-key controls, near costs, gradients and fallback counts.
Compare each unity block to the corresponding M0 median. All four
C2/Q4 arms weak at far N=1 stops this screen. A pass at this stage
does not establish useful recall or trigger any further fitting.

## Evidence

Require exit zero, clean external cleanup, the printed report SHA-256,
`passed=true` and complete per-stage files to advance. Inspect any
report with `passed=false` as a stop. A missing, interrupted or late
receipt also stops the attempt. Preserve all files under ROOT and
the external logs privately, including partial outputs. Reserve the
full attempted positions pending reconciliation. No retries, replacement
roots, stage skipping, training-gain changes or fallback checkpoints.
Keep checkpoints on the device host. Return the stage reports, audit,
training JSON records, paired rows and dispatcher receipts privately.

For CPU tests run `python -m pytest -q tests/test_cg_k*.py`. These use
fixtures, including synthetic clock values for device-only checks.
