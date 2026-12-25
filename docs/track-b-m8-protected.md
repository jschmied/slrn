# Track B · M8: Protected Associative Memory (AlphaEdit Null-Space & Incremental Projection)

Isolated CPU stress study on SLRN `1179e33` comparing null-space-constrained
Delta writes (AlphaEdit, `arXiv:2410.02355`), rank-1 downdate protected
replacement, unbounded and bounded-rank FIFO incremental orthogonal projection,
standard Delta, and the M1 two-sided bounded rule. Clean-room implementation
only; no external code copied.

## 1. Mathematical Formulation (Row-Key Bank `y = kᵀ M`)

In SLRN's bank convention (`M ∈ R^{d × d}`, read `y = kᵀ M`), let `Q ∈ R^{d × r}`
(`Qᵀ Q = I_r`, `0 ≤ r ≤ d`) be an orthonormal basis spanning `r` protected keys
`K_0`, with orthogonal complement projector `P = I_d - Q Qᵀ` (`P K_0 = 0`).

1. **Null-Space-Constrained Delta Write (AlphaEdit rank-1 online form):**
   Let `k_⊥ = P k = k - Q (Qᵀ k)`. The minimum-Frobenius-norm update restricted
   to `span(K_0)^⊥` is:
   ```text
   M' = M + (s / (‖k_⊥‖₂² + λ)) k_⊥ (v - Mᵀ k)ᵀ
   ```
   * **Zero interference on protected keys:** `k_0ᵀ (M' - M) ∝ k_0ᵀ k_⊥ = 0`
     identically for every `k_0 ∈ span(Q)` regardless of key correlation `ρ`,
     repeated values, or subsequent mutable load.
   * **Conditioning tradeoff:** At `λ = 0`, exact recall `kᵀ M' = vᵀ` scales
     `‖ΔM‖_F` by `1 / ‖k_⊥‖₂`, amplifying `‖M‖₂` and condition number as `ρ → 1`
     or `r → d`. Adding ridge `λ > 0` caps write gain at `1 / (2√λ)` while
     preserving exact `k_0ᵀ ΔM = 0` on protected keys.
   * **Rank exhaustion (`r = d`):** `P = 0 ⇒ k_⊥ = 0` everywhere; all new
     writes vanish identically.

2. **Replace-on-Protected-Key (Rank-1 Downdate / Bi-Orthogonal Dual):**
   Static protection blocks intentional overwrites on `k_i ∈ K_0` (`k_⊥ = 0`).
   Removing `k_i` from the protected subspace yields `Q_{-i}` spanning the
   remaining `r - 1` protected keys and projects `k_i` onto `span(Q_{-i})^⊥`.
   Equivalently, with bi-orthogonal dual rows `U = (K_0 K_0ᵀ)⁻¹ K_0`
   (`k_jᵀ u_i = δ_{ij}`), the exact update is:
   ```text
   M' = M + (s / (1 + λ ‖u_i‖₂²)) u_i (v_new - Mᵀ k_i)ᵀ
   ```
   giving `0` neighbour bleed on all `r - 1` untouched protected keys while
   updating `k_i → v_new` (exact at `λ = 0`, norm-bounded at `λ > 0`).

3. **Unbounded vs. Bounded-Rank FIFO Incremental Orthogonal Projection:**
   * **Unbounded (`inc_q` / `inc_p`):** Appends each linearly independent key
     to the protected subspace (`Q` via 2-pass Gram-Schmidt vs. dense `P`
     rank-1 downdate `P' = P - q qᵀ`), solving `K M = V` exactly online for
     `n ≤ d` then vanishing completely for `n > d`.
   * **Bounded FIFO (`inc_fifo`, `r_max ∈ {d/2, 3d/4}`):** Maintains a ring
     buffer of the `r_max` most recent keys (`+r_max · d < d²` storage),
     evicting the oldest key before projecting against the remaining `r_max - 1`
     recent keys so writes never vanish past `d` and the most recent `r_max`
     facts stay exact at `λ = 0`.

## 2. Storage & Write Cost Accounting (`d = 32`, FP32)

| Arm | Bank Floats | Projector Floats | Total FP32 Bytes | Write MACs / Step |
| --- | ---: | ---: | ---: | --- |
| `delta` | `d²` (`1,024`) | `0` | `4,096` | `2 d²` |
| `two` (M1) | `d²` (`1,024`) | `0` | `4,096` | `4 d²` |
| `alpha_q` (`r = d/2`) | `d²` | `r d` (`512`) | `6,144` | `2 d² + 4 r d` (2-pass MGS) |
| `alpha_p` (dense `P`) | `d²` | `d²` (`1,024`) | `8,192` | `3 d²` |
| `inc_fifo` (`r_max = 16 / 24`) | `d²` | `r_max d` (`512 / 768`) | `6,144 / 7,168` | thin QR on `r_max - 1` kept keys + `2 d²` |

## 3. Paired Protocols & Falsifiable Pre-Run Forecasts (`d = 32, trials = 32, seed = 842701`)

1. **Protocol 1 (Full `m1_stress.py` grid):** `ρ ∈ {None, 0.0, 0.3, 0.6, 0.9}`,
   `size ∈ {1, 2, 4, 16, 0}`, `n ∈ {8, 16, 32, 64, 128}` (`d/4..4d`), FP64 +
   FP32 drift cross-check (`ρ ∈ {None, 0.9}`).
   * *Forecast:* For `n ≤ d`, `inc_q_0` achieves `100%` recall across all `ρ`
     and `size`, beating `delta` and `two` at higher `top_sv`/`active_cond` at
     `ρ = 0.9`. For `n > d`, unbounded `inc_q`/`inc_p` freeze (`oldest = 100%`,
     `newest = 0%`). Bounded `inc_fifo` (`r_max = 16, 24`) avoids rank
     exhaustion, keeping `recent16`/`recent24` near `100%` even at `n = 128`
     and `ρ = 0.9`, while forgetting evicted older keys faster than `delta` at
     `λ = 0` (tamed by `λ = 0.01`). In FP32 at `ρ = 0.9`, dense `P` downdates
     drift (`‖P² - P‖`) more than 2-pass MGS `Q` (`‖QᵀQ - I‖`).
2. **Protocol 2 (Protected-vs-Mutable partition):** `r ∈ {0, 8, 16, 24, 31, 32}`,
   `m ∈ {8, 16, 32, 64}`, `ρ ∈ {None, 0.3, 0.9}`, `size ∈ {4, 0}`.
   * *Forecast:* `alpha_q`/`alpha_p`/`alpha_ridge` hold `100%` protected recall
     for all `r < d` where `delta`/`two` degrade at `ρ = 0.9`. Near saturation
     (`r = 24, 31`, `ρ = 0.9`), `alpha_q_0` inflates `top_sv` and hurts mutable
     recall; `alpha_q_0.01`/`0.1` cap `top_sv` and improve mutable recall while
     preserving `100%` protected recall. At `r = 32`, writes vanish completely.
3. **Protocol 3 (Needed overwrites + `replace-on-protected-key`):** `r = 16`
   protected keys, `8` intentional overwrites targeting protected vs. mutable
   keys at `ρ ∈ {None, 0.3, 0.9}`.
   * *Forecast:* Static `alpha_static` gets `0%` overwrite accuracy (`100%`
     stale) on protected keys; `alpha_replace_0` achieves `100%` overwrite
     accuracy with `0` neighbour bleed (at higher `top_sv` under `ρ = 0.9`,
     regularized by `alpha_replace_0.01`/`0.1` still with `0` neighbour bleed),
     whereas `delta` overwrites cleanly at `ρ = None` but bleeds into untouched
     neighbours at `ρ = 0.9`.
