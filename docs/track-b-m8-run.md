# Track B · M8 Runbook (CPU Only)

Exploratory CPU stress study for
[docs/track-b-m8-protected.md](track-b-m8-protected.md) on SLRN `1179e33`.
Pure PyTorch CPU, deterministic, zero GPU required. Write outputs outside the
source tree.

## Verification, Smoke & Full Stress

```sh
python -B -m pytest -q tests/test_m8.py
python -B -m slrn.m8_run pin
python -B -m slrn.m8_run smoke  --out /tmp/m8-smoke  --seed 842701
python -B -m slrn.m8_run stress --out /tmp/m8-stress --seed 842701
python -B -m slrn.m8_run verify --out /tmp/m8-stress --report-sha256 "$STRESS_SHA"
```

Outputs sealed under `--out`:
* `plan.json`: source pin, seed, dimensions, storage/MAC table, environment.
* `protocol1_grid.json`: full `m1_stress`-matched grid (`delta`, `two`,
  `inc_q`, `inc_p`, `inc_fifo` at `r_max = d/2, 3d/4`, FP64 + FP32 drift).
* `protocol2_partition.json`: protected-vs-mutable partition (`r = 0..d`,
  `m = d/4..2d`, FP64 + FP32).
* `protocol3_overwrite.json`: needed overwrite stress (static vs. rank-1
  downdate `alpha_replace` vs. `delta`/`two`, with neighbour bleed).
* `summary.md`: human-readable tables regenerated identically by `verify`.
* `report.json`: file SHA-256 seals, row counts, and wall time.
