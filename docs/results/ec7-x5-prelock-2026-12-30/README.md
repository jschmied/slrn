# X5 (I-035) pre-lock calibration and projection receipts, runner 1326e94

**Status: Pre-lock calibration and cost-projection receipts only — no training results are recorded here and this package carries no training clearance.**

Formal pre-lock CPU calibration and GB10 CUDA cost projections of `slrn/ec7_run.py` at `1326e94`
(rebased onto `main` with all five `slrn/ec7_*.py` and `tests/test_ec7_*.py` files plus
`docs/exp-ec7.md` byte-identical to `1326e94`). Protocol: `docs/exp-ec7.md`.

## Receipts

| File | Environment / settings | SHA-256 | Summary |
| --- | --- | --- | --- |
| `calibrate-cpu-1326e94.json` | CPU (`elapsed_s = 3.37`) | `e266cf41a843fb810ecd94b21636644faf60bb398f2b4b07b3a0bb3568d79f8e` | `calibration_ok = true`, `preflight_ok = true`, `json_roundtrip_ok = true`, `t3_physical_pigeonhole_ok = true`, `ste_quantizer_audit.all_ok = true`. Independent GB10 CPU calibration at `1326e94` matched `443/443` keys (`27` float-only diffs, `0` discrete/gate diffs). |
| `project-20step-1326e94.json` | GB10 CUDA (`bench_steps = 20`, `eval_bench_n = 256/512`, `21.74 s`) | `c567d0695ef20b03cd2a0a0c04c0a6f984fb0b4abf3e3b7b8b1db26d9bbad70f` | Stage 1 (`C_mid` `T1_SO2 + T2_SU2`): `539.51 min` (`~9.0 h`, train `531.45` + eval `5.13` + verify `2.93`). Stage 2: `1,298.29 min` (includes `C_small` cold-warmup outliers). Stage 3 `C_mid`: `1,738.51 min` (all 3 caps: `5,177.13 min`). All stages: `7,014.93 min`. |
| `project-500step-r1-1326e94.json` | GB10 CUDA idle repeat `r1` (`bench_steps = 500`, `eval_bench_n = 2048/2048`, `322.18 s`) | `ce0b8e29130391f4598a2bfee6ef00092de51785fbe87d0d06d7198f8d773536` | Stage 1 (`C_mid` `T1_SO2 + T2_SU2`): `560.80 min` (`~9.3 h`, train `557.90` + eval `1.84` + verify `1.05`). Stage 2: `1,185.71 min` (`C_small` warmup outliers gone). Stage 3 `C_mid`: `1,870.90 min` (all 3 caps: `5,704.84 min`). All stages: `7,451.35 min`. |
| `project-500step-r2-1326e94.json` | GB10 CUDA idle repeat `r2` (`bench_steps = 500`, `eval_bench_n = 2048/2048`, `355.19 s`) | `81739a441e3aacb4e7d9e9e322ac4c2219b39a0b17963e4ecb39756bac8a163f` | Stage 1 (`C_mid` `T1_SO2 + T2_SU2`): `629.81 min` (`~10.5 h`, train `626.96` + eval `1.81` + verify `1.04`). Stage 2: `1,263.28 min`. Stage 3 `C_mid`: `3,426.79 min` (`r2` outlier; all 3 caps: `7,416.24 min`). All stages: `9,309.33 min`. |

## Source hash provenance and caveats

- All four receipts record identical source SHA-256 hashes matching `1326e94` and the merged runner:
  - `slrn/ec7_models.py`: `f4ebdde14dd9922c786f80057ae0e437db770823a3158bac4e5d0384a1f57ffa`
  - `slrn/ec7_preflight.py`: `0034af79afd37b1ca4c4c51eb9c1a31215e33fe69d5f1bcc43e6edcd2c81b40e`
  - `slrn/ec7_run.py`: `43f5db45b7357dcd308f84aea922f08c0a76f08245ad2fc043db7c665e495476`
- The non-blocking hardening note on invalid validation cell redundant evidence fields
  (`slrn/ec7_run.py:3033-3044`) was intentionally omitted from this merge so these code hashes stay
  byte-identical to the reviewed receipts.
- **Projection caveats:** `ec7_run.py project` benchmarks only the representative `a3` architecture
  per arm (`a1`/`a2` are unmeasured), includes initial steps without discarded warmup, and excludes
  model setup, disk, and hashing overhead. Any Stage 1 execution (`C_mid`, `T1_SO2` and `T2_SU2` in
  separate fresh roots with CUDA verification each, no resume, no result-based stopping) is tracked
  separately from these pre-lock receipts.
