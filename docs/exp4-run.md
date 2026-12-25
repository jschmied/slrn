# Exp 4 · Runbook

All commands run from the repository root on `track-b-exp4` (`f56d0de` base).
Use an external output directory `$OUT` outside the repository.

```bash
python -m pytest -q tests/test_exp4.py
python -m slrn.exp4_run pin
python -m slrn.exp4_run smoke --out "$OUT/exp4-smoke"
python -m slrn.exp4_run grid --out "$OUT/exp4-grid"
python -m slrn.exp4_run verify --out "$OUT/exp4-grid" --report-sha256 "$GRID_SHA"
```
