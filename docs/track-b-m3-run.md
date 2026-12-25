# Track B · M3 Microbenchmark Runbook

Exploratory hardware microbenchmark for
[docs/track-b-m3-baselines.md](track-b-m3-baselines.md) on SLRN `7292dd2`.
Pure PyTorch/CUDA, zero external kernels or network calls. Preserve outputs
outside the checkout.

## CPU Verification & Smoke

```sh
python -B -m pytest -q tests/test_m3_bench.py
python -B -m slrn.m3_bench pin
python -B -m slrn.m3_bench smoke --out /tmp/m3-smoke --device cpu
python -B -m slrn.m3_bench verify --out /tmp/m3-smoke --report-sha256 "$SMOKE_SHA"
```

Smoke runs small shapes (`B = 4`, `L ∈ {16, 32}`, `C ∈ {8, 16}` in Regime A;
`B = 2`, `H = 2`, `d = 8`, `L = 32`, `C = 16` in Regime B), checks FP64
(`rtol = atol = 1e-10`) and FP32 (`1e-3`) parity plus exact autograd gradient
parity, logs numeric FP32/FP64 drift at every `(L, C)`, and seals `report.json`
with `source_pin` and `report_sha256`.

## GB10 Microbenchmark

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m slrn.m3_bench bench --out "$OUT/m3-gb10" --device cuda --warmup 5 --repeats 20
```

Outputs sealed under `$OUT/m3-gb10`:
* `plan.json`: source pin, environment, hardware, regimes, chunk sizes,
  warm-up/repeat settings, and M2 hook registration status.
* `parity.json`: numeric `max_abs_vs_seq_fp32`, `max_rel_vs_seq_fp32`, and
  `max_abs_vs_seq_fp64` for every `(regime, variant, L, C)` plus `within_1e3`
  flag. Never drops failing or high-drift rows.
* `timings.json`: per-configuration synchronized median ms, IQR ms, throughput
  (`tokens/s`), and peak CUDA allocated bytes (`peak_bytes`) for both
  `forward` and `forward_backward`.
* `summary.md`: human-readable Regime A and Regime B comparison tables.
* `report.json`: file SHA-256 seals, overall parity summary, and wall time.

If any `(L, C)` fails `1e-3` FP32 parity on CUDA, the runner records the exact
drift in `parity.json` and marks `parity_all_1e3 = false` (still timing the
row if finite so the drift/speed tradeoff is visible, unless `--strict-parity`
is set to abort before timing).
