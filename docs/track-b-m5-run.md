# Track B · M5 Runbook

Exploratory runs for [docs/track-b-m5-symplectic.md](track-b-m5-symplectic.md)
on SLRN `7292dd2`. Apply in a disposable clone and write outputs outside the
source tree.

## CPU Verification & Smoke

```sh
python -B -m pytest -q tests/test_m5.py tests/test_c3.py
python -B -m slrn.m5_run pin
python -B -m slrn.m5_run census --n-ops 6
python -B -m slrn.m5_run census --n-ops 3
python -B -m slrn.m5_run D4 /tmp/m5-d4-smoke --device cpu
python -B -m slrn.m5_run counter /tmp/m5-counter-smoke --device cpu
python -B -m slrn.m5_run verify --out /tmp/m5-d4-smoke --report-sha256 "$D4_SHA"
python -B -m slrn.m5_run verify --out /tmp/m5-counter-smoke --report-sha256 "$CNT_SHA"
```

## GB10 Exploratory Screens (6 Invocations)

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m slrn.m5_run D4      "$OUT/D4-1"      --device cuda --rep 1
python -B -m slrn.m5_run D4      "$OUT/D4-2"      --device cuda --rep 2
python -B -m slrn.m5_run S3      "$OUT/S3-1"      --device cuda --rep 1
python -B -m slrn.m5_run S3      "$OUT/S3-2"      --device cuda --rep 2
python -B -m slrn.m5_run counter "$OUT/counter-1" --device cuda --rep 1
python -B -m slrn.m5_run counter "$OUT/counter-2" --device cuda --rep 2
```

Save each printed `report.json` SHA-256 digest and authenticate with
`python -B -m slrn.m5_run verify --out <dir> --report-sha256 <sha>`.
Aggregate the four lane screens (only) with:

```sh
python -B -m slrn.m5_run across "$OUT/D4-1" "$OUT/D4-2" "$OUT/S3-1" "$OUT/S3-2"
```

To replay exact rollout norm and FP32/FP64 reversibility (`rev_err`) from saved
lane checkpoints without retraining:

```sh
python -B -m slrn.m5_run replay-rev "$OUT/replay-rev" "$OUT/D4-1" "$OUT/D4-2" "$OUT/S3-1" "$OUT/S3-2"
```

Counter results are descriptive across all separated evaluation panels
(`id_L64`, `long_same_depth_L{128,256,512}`, `heldout_depth_L{64,128,256,512}`,
and `pure_runs`), plus `inc·dec` inverse error and FP32/FP64 reversibility.
