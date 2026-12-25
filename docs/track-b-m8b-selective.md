# Track B · M8b — Learned Q-Factored Protected Memory in Selective Operations

## Question & Motivation

M8 (`track-b-m8`, `2d14823`) established in synthetic CPU stress that a Q-factored
bounded-FIFO protected memory with bi-orthogonal replacement holds 100% protected
recall and 100% overwrite accuracy with ~1e-15 neighbour bleed at `rho = 0.9`,
while standard Delta collapses to 13.3% overwrite accuracy.

M8b tests whether that mechanism translates to a **learned end-to-end drop-in**
inside the PR `#125` selective-operation harness (`data/selective.py`, `D4` group
law + `cyclic` control, `n in {1, 3}`, `L = 0..512`, sealed twin panels
`order-idle/mixed` and `cross-idle/mixed`), where correlated keys genuinely occur.

## Regimes

In unmodified PR `#125`, `V = 24 <= d_key = 32`, so free SGD orthogonalizes all
24 keys globally. M8b therefore evaluates four regimes:

| Regime | `d_key` | `V` | Keys | Why |
| --- | ---: | ---: | --- | --- |
| `R0` | 32 | 24 | Learned | Unmodified `#125` parity / non-regression control |
| `R1` | 8 | 24 | Learned | **Decisive crowded regime:** `24 > 8` forces Welch bound `max \|a_i^T a_j\| >= 0.2949` even under end-to-end SGD, while only `n <= 3 < 8` variables are active per episode |
| `R2_07` | 32 | 24 | Frozen `rho = 0.7` | Exact equicorrelated unit keys (`a_i^T a_j = 0.7`), isolating pure memory-rule interference rejection |
| `R2_09` | 32 | 24 | Frozen `rho = 0.9` | Strong frozen correlation (`a_i^T a_j = 0.9`), matching a frozen/shared backbone embedding |

## Arms & Controls

All main arms share `SO4x3` transitions (`d_val = 12`, 3 lanes). `R1` also runs
the commuting `C_delta` control (`4` lanes, `d_val = 16`) to verify `order-*`
twins remain unsolvable by commuting transitions.

1. **`delta` (`#125` baseline):** Additive initial writes `M = sum_i k_i v_i^T`
   and rank-1 selective update `M <- M + k_t (op(k_t^T M) - k_t^T M)^T`.
2. **`m8_ridge` (`lambda = 0.01`, unprivileged cosine matching):** Bounded FIFO
   key buffer `K_buf` (`r_max = 6`), reduced 2-pass MGS QR recompute on retained
   keys, ridge dual `u_t = k_perp / (||k_perp||^2 + 0.01)`.
3. **`m8_dual_match` (MAIN ARM — floor-clamped exact bi-orthogonal dual, `eps = 1e-3`, unprivileged cosine matching):**
   Identical to `m8_ridge`, except `u_t = k_perp / max(||k_perp||^2, 1e-3)`.
   Whenever `||k_perp||^2 >= 1e-3`, `k_t^T u_t = 1` exactly, preserving `SO(4)`
   isometry over `L = 512` iterated updates while guaranteeing `k_j^T u_t = 0` for
   all other active slots `j != t`.
4. **`m8_dual_oracle` (`#5732`/`#5736(1)` control):** Identical to `m8_dual_match`,
   except the target slot index is supplied directly instead of cosine matching
   (`tau = 0.999`). Separates memory-rule gains from slot-addressing errors.

## Explicit Cost & Workspace Pricing (`r_max = 6`, `d_val = 12`)

Note: `slrn/m8b.py` **recomputes reduced 2-pass MGS QR on retained keys** whenever
`K_buf` changes; no incremental QR downdate throughput claim is made. When `K_buf`
is stationary across selective ops, `U_buf` (`r_max x d_key`) is cached (exact
algebraic equivalence to per-step QR recompute, unit-tested to `< 1e-13` FP64).

| Arm | `d_key` | Bank (B) | FIFO + Dual Cache (B) | QR Workspace (B) | Write FLOPs (novel) | Op Match FLOPs | Op Update FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `delta` | 8 | 384 | 0 | 0 | 192 | 0 | 480 |
| `m8_dual_match` | 8 | 384 | 384 | 192 | 2,688 | 96 | 576 |
| `delta` | 32 | 1,536 | 0 | 0 | 768 | 0 | 1,632 |
| `m8_dual_match` | 32 | 1,536 | 1,536 | 768 | 10,752 | 384 | 2,016 |

## Stress Diagnostics (`#5732`/`#5736(2)`)

Every trained `group` model is additionally evaluated frozen on:
- **`stress_neardup` (`L = 32`, `n = 3`):**
  - `exact_repeat`: overwrite slot 0 with a new value before `L = 32` ops.
  - `near_dup_990` (`cos = 0.990 < tau = 0.999`): distinct ill-conditioned keys.
  - `near_dup_9995` (`cos = 0.9995 > tau = 0.999`): collides in cosine matcher (`m8_dual_match` drops `slot_acc` and goes stale, while `m8_dual_oracle` stays accurate).
  - `rank_deficient`: `k_2 = normalize(k_0 + k_1)` (`rank = 2 < 3`), checking finite stability under the `eps = 1e-3` floor.
- **`stress_eviction` (`n_write = 8` distinct keys from the model's 24-key table into `r_max = 6` FIFO, `L = 32` ops on the 6 recent slots):**
  reports `recent6_acc`, `recent6_exact`, `evicted2_acc`, `all8_acc`, and `slot_acc_recent`.

## Pre-Registered Forecasts & Retention Gate

- **R0 (`d=32, V=24` learned):** `delta`, `m8_ridge`, `m8_dual_match`, `m8_dual_oracle` all reach `>= 99%` through `L = 256` (non-regression).
- **R1 (`d=8, V=24` learned, Welch-crowded):** `delta` degrades markedly on `n = 3` mixed/cross panels as `L` grows (`L = 64..512`); `m8_ridge` beats `delta` at short `L <= 32` then decays by `L = 256..512` from repeated `(1 - c) h + c op(h)` contraction; **`m8_dual_match` and `m8_dual_oracle` hold `>= 99%` strict twin accuracy through `L = 512` in both seeds**.
- **R2 (`d=32, V=24` frozen `rho = 0.7, 0.9`):** `delta` collapses even at `L = 0..8`; `m8_ridge` works at short `L` then contracts to chance by `L = 256..512`; **`m8_dual_match` and `m8_dual_oracle` hold `>= 99%` through `L = 512`**.
- **Near-dup / eviction:** `m8_dual_match` matches `m8_dual_oracle` except on `near_dup_9995` (where cosine collision drops `slot_acc` and causes stale predictions), and holds `recent6_acc >> evicted2_acc` on `n = 8` FIFO eviction.
- **Retention gate (`across`):** `m8_dual_match` passes `>= 99%` items & strict through `L = 256` on `R0` (both seeds) AND beats `delta` with positive 95% paired bootstrap lower bound on `3-256-cross-mixed` + `>= 99%` through `L = 256` in both seeds on `R1`, `R2_07`, and `R2_09`, while `C_delta` fails `3-256-order-mixed` (`<= 0.05` strict) on `R1`.
