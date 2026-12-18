# A-K D0 follow-up replay

Run the [approved protocol](ak-d0-followup-proposal.md) at update 977.
Stage 1 tests amplitude (A), uniform allocation at fixed length (B)
and the block 1 cap (C) separately. Stage 2 can run only the rules
that cleared every stage 1 bound. Both use frozen D0 weights. There
is no training, tuning, matrix replay or decoder fit.

## Before the queue

Use a clean checkout of the same analysis commit and the same Python
3.12 environment for both stages. Run from the repository root.
Keep all output and logs in a private directory outside the source
and input trees. Set `ARCHIVE` to the parent of the two screen
archives and `WORK` to an existing private output root. The two
stage directories must be new.

```sh
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_d0_followup*.py
python -m eval.d0_followup --check
```

Require passing tests and `fixture_pass`. This checks the published
inventories and exercises CPU replay with handmade histories and
random weights. Fixtures compare cached changes with full forwards,
test mixed-device collection using simulated CUDA tensors, and plant
bad masks, gains and order. The live runner repeats the smoke check
on CPU and CUDA for the selected rules before loading the original
model. A CPU check cannot certify CUDA parity.

## Stage 1 · 21/22

```sh
python -m eval.d0_followup --stage 1 \
  --runs "${ARCHIVE:?}/gain-v1-r21/runs" \
  --out "${WORK:?}/stage1" >"$WORK/stage1.log" 2>&1
cat "$WORK/stage1.log"
sha256sum "$WORK/stage1/report.json" "$WORK/stage1/paired.jsonl"
```

Require `status.json` and `report.json` to say `complete`. Compare the
report hash with stdout and the status marker. Check the paired hash
against the report. Review the controls and **all** criteria in
`statistics.tests` and freeze the exact report SHA-256 separately
before accessing the second checkpoint. Retain the three files together.
If `statistics.survivors` is empty, stop and retain native D0.

## Stage 2 · 31/32, conditional

Set `FROZEN` to the reviewed 64-character lowercase hash recorded
above. Do not compute this argument on the fly from the file being
checked. Use the same environment variables and analysis commit.

```sh
python -m eval.d0_followup --stage 2 \
  --stage1-report "${WORK:?}/stage1/report.json" --stage1-sha256 "${FROZEN:?}" \
  --runs "${ARCHIVE:?}/single-write-31/runs/ak-single-write-init31-data32" \
  --out "$WORK/stage2" >"$WORK/stage2.log" 2>&1
cat "$WORK/stage2.log"
sha256sum "$WORK/stage2/report.json" "$WORK/stage2/paired.jsonl"
```

The [gate](../eval/d0_followup_report.py) checks the report bytes,
completion marker, original inputs inventory, protocol, analysis
revision and module hashes. It verifies the ordered private rows,
accounting identities and reference means, then repeats the stage 1
bootstrap and requires the entire statistics record to match. It
rejects an empty pass list before opening the second run directory.
There is no test selector. A hash binds the reviewed bytes. Recording
it separately is the operator's responsibility.

## Receipts and stops

The [input verifier](../eval/d0_followup_inputs.py) checks the following
screen roots. Each arm directory needs `checkpoint-0977.pt`,
`checkpoint-0977.json` and the original `0977-screening/report.json`
and `0977-screening/paired.jsonl`.

| Stage | Root files | D0 directory | Original hashes |
| --- | --- | --- | --- |
| 1 | `gain-summary.json`, `gain-audit.json` | `D0_ak-read-gain-v1_init21_data22` | [94921e9](results/ak-read-gain-replication-2026-12-18/runs.csv) |
| 2 | `single-write-summary.json`, `single-write-audit.json` | `D0_ak-single-write-v1_init31_data32` | [f5f647a](results/ak-single-write-screen-2026-12-18/runs.csv) |

Reconstruct each configuration hash with its historical source map
and environment. Check the original control pass, report, sidecar,
weights and paired SHA-256, calibration bits, leakage and off-query
checks. Regenerate the 7,816 training histories and all 8,000 A1
histories against the audit. Compare all eight ordered queries in each
of the 1,000 selected far histories at N=16. Replay in batches of 32
with the final eight together. Require identical intact top-1 predictions,
both per-history losses, both published means and the stage 1 B isolated
mean of 1.2023968942388892 within the protocol tolerances.

- Keep `paired.jsonl` private. Each row contains intact and target-only
  losses, hits, post-gain norms, signed penalties and paired benefits.
  The two native scans supply the traces for every selected change.
- `report.json` records aggregate evidence, provenance, resource use,
  skipped rules and the paired hash. Norm ratios are changed length
  divided by native length per history. C counts activations separately
  and jointly. Accuracy and the four lag bins are descriptive.
- Only adjusted lower bounds from the 100,000 paired draws decide.
  The family divisor stays 18 even for one survivor. Each miss or
  unresolved criterion stops that rule. A second pass advances only
  the corresponding proposal. Keep results separate across pairs.
- Preserve logs on any failure. A rejected gate creates no new output
  directory. A caught error during replay leaves a stopped marker with
  the failing step and current batch IDs. A hard interruption can leave
  a running marker or partial rows. Neither is usable. Review the failure
  before any retry from zero in a fresh directory.

Allow up to 0.06 GPU hours and 75 MiB of private outputs per pair,
4 GiB each for GPU allocations and host memory, plus runtime overhead.
These are planning estimates. The report records elapsed seconds
through analysis, peak allocated and reserved GPU bytes, host peak
RSS and paired file bytes. The status marker records report bytes
including the size of the temporary file renamed into place. Account
for logs and filesystem overhead separately. Share only aggregate
evidence and hashes.
