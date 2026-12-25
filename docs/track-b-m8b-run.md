# Track B · M8b Runbook

All commands run from the repository root on `track-b-m8b` (`1179e33` base).
Use an external output directory `$OUT` outside the repository.

## 1. Unit Tests & Source Pin

```bash
pytest -q tests/test_m8b.py
python -m slrn.m8b_run pin
```

## 2. Disposable Smoke (CPU or CUDA)

```bash
python -m slrn.m8b_run smoke --regime R1 --out "$OUT/smoke-R1" --device cpu
python -m slrn.m8b_run verify --out "$OUT/smoke-R1" --report-sha256 "$SMOKE_SHA"
```

## 3. Full GB10 Screen (4 Regimes x 2 Seeds, plus Optional 3rd Seed)

Run in one short CUDA chain (~15–25 min total on GB10; R1 first as the decisive cell). Pass `--rep 3` for the 3-seed confirmation rule on promising regimes:

```bash
for reg in R1 R2_07 R2_09 R0; do
  for rep in 1 2; do
    python -m slrn.m8b_run screen --regime "$reg" --rep "$rep" --out "$OUT/${reg}-${rep}" --device cuda
  done
done
# 3rd-seed confirmation (e.g. R1-3):
python -m slrn.m8b_run screen --regime R1 --rep 3 --out "$OUT/R1-3" --device cuda
```

## 4. Independent Verification & Across Gate

Save the 8 printed `report_sha256` values in order `R0-1 R0-2 R1-1 R1-2 R2_07-1 R2_07-2 R2_09-1 R2_09-2` (or pass `--reps 1 2 3` with 12 hashes when all 4 regimes have 3 seeds):

```bash
python -m slrn.m8b_run across --root "$OUT" --hashes "$H_R0_1" "$H_R0_2" "$H_R1_1" "$H_R1_2" "$H_R207_1" "$H_R207_2" "$H_R209_1" "$H_R209_2"
```

`verify` checks the source pin, every sealed file hash in `report.json`, and
independently recounts every saved `*-test.npz` logit array against the
regenerated `data.selective.streams` panels (`max_abs_diff == 0.0`).
