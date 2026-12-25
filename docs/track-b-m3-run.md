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

Smoke runs small unequal-batch shapes (`B = 6 > 4`, `L ∈ {16, 32}`,
`C ∈ {8, 16}` in Regime A; `B = 4 > 2`, `H = 2`, `d = 8`, `L = 32`, `C = 16` in
Regime B) so single-source FP64 slicing and full-batch FP32 parity are exercised
on every smoke run. Full CPU `float64` inputs are generated once per shape,
sliced for the FP64 reference, and cast in full to device `float32`; FP32 parity
checks cover all batch rows while only the cross-precision FP32-vs-FP64
subtraction slices to the FP64 reference batch. Outputs are sealed in
`report.json` with `source_pin` and `report_sha256`.

## GB10 Microbenchmark

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m slrn.m3_bench bench --out "$OUT/m3-gb10" --device cuda --warmup 5 --repeats 20
```

Outputs sealed under `$OUT/m3-gb10`:
* `plan.json`: source pin, environment, hardware, regimes, chunk sizes,
  warm-up/repeat settings, `regime_b_terminal_only = true`, and M2 hook
  registration status.
* `parity.json`: numeric same-precision FP64 parity (`fp64_max_abs_vs_seq`,
  `fp64_within_1e10`), same-precision FP32 parity (`max_abs_vs_seq_fp32`,
  `max_rel_vs_seq_fp32`, `within_1e3`), and cross-precision FP32-vs-FP64 drift
  (`max_abs_vs_seq_fp64`) for every `(regime, variant, L, C)`, plus any
  `skipped_timing` list. Never drops failing or non-finite rows.
* `timings.json`: per-configuration synchronized median ms, IQR ms, throughput
  (`tokens/s`), post-warmup baseline (`base_bytes`), peak (`peak_bytes`), and
  incremental peak (`peak_delta_bytes`) CUDA allocated bytes for both `forward`
  and `forward_backward`, with Regime B matched on terminal state (`q = None`).
* `summary.md`: human-readable parity table, dedicated within-family speedup
  table (isolating scan vs. sequential within each family), and raw throughput
  + incremental peak memory table.
* `report.json`: file SHA-256 seals, `parity_all_1e3`, `parity_fp64_all_1e10`,
  `skipped_timing_count`, max drift/parity summaries, and wall time.

Parity (both FP64 `1e-10` and FP32 `1e-3`) is checked **before** timing every
shape. Any shape failing parity preserves its exact evidence in `parity.json`
and has its timing skipped; `slrn.m3_bench verify` **refuses to certify**
(exits non-zero) whenever `parity_all_1e3` or `parity_fp64_all_1e10` is false
or `skipped_timing_count > 0` (pass `--allow-parity-failure` only for seal-only
forensic inspection). Pass `--strict-parity` on `smoke`/`bench` to also exit
non-zero after sealing the preserved evidence.
