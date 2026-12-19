# Running CG-K v2

Use the [frozen six-arm protocol](cg-k-v2.md) and one clean reviewed
revision throughout. Keep the same environment and one visible NVIDIA
GB10. Each stage needs its own exclusive dispatcher ticket, start and
exit receipts, external cgroup deadline and descendant cleanup. The CLI
cannot verify those external conditions. Keep logs and dispatcher
receipts outside the stage directories. Use a new private root outside
the checkout. Leave earlier evidence intact.

| Stage | Admission estimate (s) | Whole cap (s) | Positions reserved | Cumulative |
| --- | ---: | ---: | ---: | ---: |
| preflight | 900 | 1,200 | 122,880 | 122,880 |
| controls | 1,000 | 1,500 | 9,994,240 | 10,117,120 |
| signal | 900 | 1,500 | 4,014,080 | 14,131,200 |
| final | 2,400 | 3,600 | 15,974,400 | 30,105,600 |

Set JOB_ID and REMAINING anew for each stage. Use the smaller of the
remaining allocation and whole-job time in seconds rounded down after
setup. Allow 30 seconds for cleanup inside the cap. After verifying
the prior chain the runner requires more than the estimate plus two
seconds, with cleanup already deducted. From controls onward the
estimate is at least 1.35 times projected device work plus 300 seconds.

The projection uses one synchronized preflight update and one forward
per eight sequences per arm. T0 counts 46,384 sequences including
attention diagnostics and T1 counts 49,000 including leakage checks.
Signal counts 2,304 forwards in sequence units per memory arm. Final
counts 58,304 per arm including 46,000 intact histories, 6,000 leakage
replays, 4,000 target-only and exchange replays and 2,304 diagnostics.
These are planning estimates. Data generation, diagnostics, output
and checkpoint costs can exhaust the allowance.

## Preflight

Set WORK to a private directory. Use the same exports and ROOT for
every allocation. The runner creates ROOT on first admission.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ROOT="$WORK/cg-k-v2"
python -m slrn.cg_k_v2_run --stage preflight --root "$ROOT" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

Check the CPU audit against the slrn.train.digest commitment
`b233ff8e2a6a742cc3ed259e84e73a8aa53d77962e2cf8c9fa7804c83f85f868`.
Expect six equal-byte exchanges among 2,000. Inspect all six disposable
fixtures for parity, gradients, exact resume, cache and position charges.
The logical FLOP convention matches [v1](cg-k-run.md).

## Later allocations

Require exit zero, a verified report with passed true and clean
external cleanup before the next stage. Independently check the SHA-256
of the immediate predecessor's report.json against the dispatcher
log and set PREVIOUS to that digest. The runner verifies the chain
and inventories. Set STAGE to just one of controls, signal or final.

```sh
python -m slrn.cg_k_v2_run --stage "$STAGE" --root "$ROOT" \
  --prior-sha256 "$PREVIOUS" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

1. **Controls** follow preflight. Inspect all three T0 attention files,
   the locked T0 and T1 validation and any subsequent screening results.
   Stop on a miss. The attention summaries cannot override the gate.
2. **Signal** follows controls. Check the four 245 checkpoints and 768
   paired first queries per arm. Stop if both primary arms are weak.
3. **Final** follows signal. Read the original 245 checkpoints in place,
   continue to 971 and 1,220, repeat diagnostics and check the locked
   validation prefix and paired screen. Review every gate in
   `final/screen/decision.json`. A clean measurement can have
   `flag_followup=false`. A leakage failure also fails the stage.

Retain the complete private tree including every failed attempt,
partial file and negative result. Charge the full reservation on
interruption. A candidate alone cannot admit a successor. Stop on a
missing report or cleanup failure. No rerolls or alternate roots.
