# Exp 5 · Runbook

All commands run from the repository root on `track-b-exp5` (`f56d0de` base).
Use an external output directory `$OUT` outside the repository.

```bash
python -m pytest -q tests/test_exp5.py
python -m slrn.exp5_run pin
python -m slrn.exp5_run smoke --out "$OUT/exp5-smoke"
python -m slrn.exp5_run screen --out "$OUT/exp5-screen"
python -m slrn.exp5_run verify --out "$OUT/exp5-screen" --report-sha256 "$SCREEN_SHA"
```
