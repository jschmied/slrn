# Offline D0 diagnostic · A-K 21/22

The [completed diagnostic](results/ak-d0-diagnostic-2026-12-18/README.md)
used the [approved protocol](ak-d0-diagnostic-proposal.md) on the
existing GB10 checkpoints at update 977. The question is how much of
D0's first-query loss comes from reading the isolated target and how
much comes from competing writes. This analysis does not train a model,
change a screen or open a new seed.

## Commands

Use a clean checkout containing the diagnostic. Keep the original run
directory read-only. Use the original environment if available
(Python 3.12.3, PyTorch 2.15.0+cu132, NumPy 2.5.5). From the repository
root, check the published receipts and exercise the arithmetic on CPU.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m eval.d0_diagnostic --check
```

Expect `fixture_pass` for three arms and 17 contrasts. This mode uses
handcrafted histories, random initialized weights and a small bootstrap.
It never opens the GB10 runs. It cannot certify checkpoint replay.

For the queued GPU job set `RUNS` to the original gain screen directory
and `OUT` to a new directory outside the checkout and the inputs.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m eval.d0_diagnostic --runs "$RUNS" --out "$OUT"
```

For scheduling, allow 2–10 minutes, 4 GiB each for PyTorch GPU
allocations and host memory, plus runtime overhead and 50 MiB of
output space. These are estimates for batches of 32. The original
[D0 screen](results/ak-read-gain-replication-2026-12-18/runs.csv)
took 164 seconds over many more histories. Here two full forwards
per history provide the intact and isolated traces. Each change to
the first read reruns the first feed-forward layer and second attention.
The probe needs only target impulses advanced to the first query.
Allow time for file checks, manifest generation and 100,000 paired
bootstrap draws on CPU. The runner takes its batch size from the
original reports and records actual wall time and peak GPU allocation.

## Input checks

- The [verifier](../eval/d0_inputs.py) pins SHA-256 for the five
  published receipt files, defaults and original source inventory.
  It accepts the reviewed changes through `6627283` on the analysis
  side. It recomputes each original configuration hash with the
  `94921e9` code inventory and recorded environment. New analysis
  modules have separate hashes. The calibration record must match
  `e32ef77cb20a3fdb0e3dc0fd1c1423337ea51973a81ac46c9ab374cce83266da`.
- At the root require `gain-summary.json` and `gain-audit.json`.
  Check JSON content against the published records, restoring the
  two original path maps before comparison. Require the control pass.
- In each `<arm>_ak-read-gain-v1_init21_data22` directory require
  `checkpoint-0977.pt`, its JSON sidecar, `0977-screening/report.json`
  and `0977-screening/paired.jsonl`. For D0, M0 and M0-d enforce all
  four full hashes in [runs.csv](results/ak-read-gain-replication-2026-12-18/runs.csv)
  (`checkpoint_sha256`, `report_sha256`, `paired_sha256`, `config_hash`).
  Require the sidecar to match the training record plus checkpoint hash.
  Recheck the checkpoint bytes before restricted loading.
- Regenerate and hash all 8,000 A1 histories and the first 7,816 training
  histories against [the audit](results/ak-read-gain-replication-2026-12-18/gain-audit.json).
  Match all eight ordered queries per selected A1 history, verify the
  public inputs and reject overlaps. Each arm must reproduce the 1,000
  first predictions, both saved losses per history and both published means.
  The protocol lists the numerical tolerances and read controls.

## Receipts and stops

Read `status.json` first. Only `complete` is a result. Verify its
SHA-256 inventory before interpreting any file. A caught failure leaves
`stopped`, the stage, reason and, during replay, the ordered batch IDs
for locating a failing row. An interrupted job can leave `running`.
Preserve that directory and the queue log. Review the discrepancy
before another attempt. Never pool partial jobs.

| File | Contents |
| --- | --- |
| `inputs.json`, `environment.json` | Original and analysis revisions, hashes, software, device and precision |
| `cases.json` | Ordered evaluation and fit IDs, public-history hashes and aggregate fingerprints |
| `D0.json`, `M0.json`, `M0-d.json` | Baseline errors, trace means overall and by lag, undefined cosine counts, probe fit and accuracy |
| `paired.jsonl` | One line per A1 history with three sets of scalar measurements and all 17 paired effects |
| `statistics.json` | Loss accounting, paired intervals, adjusted labels and decisions |

In the paired rows `patch1` and `patch2` replace one read in the
intact model. The checked double substitution uses `target_only`.
Margins are the correct logit minus the largest competing logit.
A zero-norm cosine is null and excluded from its mean. Keep individual
rows private. Report all effects and control failures together.
The intervals condition on these checkpoints and fitted probes.
They cannot establish variation across training seeds.
