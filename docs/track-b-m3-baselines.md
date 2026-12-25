# Track B · M3 Baseline Study: DeltaProduct, GSA-2, and Compact Householder-WY

Exploratory baseline note and GB10 hardware microbenchmark plan on SLRN
`7292dd2` (after PR #126). Clean-room derivation from primary papers only;
no external code consulted or copied. No accuracy claims are added here.

## 1. Primary Sources Verified

1. **DeltaProduct:** J. Siems, T. Carstensen, A. Zela, F. Hutter, M. Pontil,
   R. Grazzi, *DeltaProduct: Improving State-Tracking in Linear RNNs via
   Householder Products*, NeurIPS 2025 (`arXiv:2502.10297`, §§2, 4).
2. **Gated Slot Attention-2 (GSA-2):** R. Li, S. Ding, W. Zhang, D. Tang,
   Z. Zeng, Q. Zeng, M. Chen, J. Hu, Y. Liang, *Gated Slot Attention-2:
   Two-Sided Associative Memory Correction in Linear Attention*, Oct 2026
   (`arXiv:2610.02816`), extending Gated Slot Attention (`arXiv:2409.07146`).
3. **Compact Householder-WY & Chunkwise Parallel Scan:** C. Bischof &
   C. Van Loan (1987); R. Schreiber & C. Van Loan (1989); S. Yang, B. Wang,
   Y. Zhang, Y. Shen, Y. Kim, *Parallelizing Linear Transformers with the
   Delta Rule over Sequence Length*, NeurIPS 2024 (`arXiv:2406.06484`).
4. **Related Two-Sided / Key-Rotation Precedents (scoped separately):**
   *Dual DeltaNet* (Qian et al., Oct 2026, `arXiv:2610.38578`: contractive
   value-side right-multiplication `det ∈ (0, 1)`); *Linear Attention Needs
   State Rotation* (X. Li, Dec 2026: Cayley Delta Attention rotating the
   key/address plane on the left).

## 2. Mechanism Taxonomy & Mathematical Comparison

All six mechanisms below operate on fixed-size recurrent state (either a
compact vector/matrix state `h` or an associative bank `A` / `M`), but they
occupy fundamentally different geometric regimes.

| Mechanism | Transition / Write Operator | Eigenvalue Spectrum | Norm Bound | Single-Step Group Reachability | Primary Failure Mode |
| --- | --- | --- | --- | --- | --- |
| **`SO4x3`** (SLRN primary) | `3` lanes of `exp(skew_4) ∈ SO(4)` | `\|λ\| = 1`, up to 2 conjugate pairs/lane (`det = +1`, includes `-1` via `π` rotation) | Exact `‖G‖₂ = 1` | Faithful exact 1-step representations of `Z6, Z8, D4, S3`, **and `Q8`** (4D double rotation) | Needs multi-lane (`>= 3`) optimization reliability (PR #124) |
| **M2 Rank-2 Cayley** (`R^12`) | `R = (I - W)^{-1}(I + W)`, `W = u wᵀ - w uᵀ` (finite skew `W`) | `\|λ\| = 1`, `10` eigenvalues `+1`, one pair `e^{±iθ}` with `θ ∈ (-π, π)` (**finite Cayley never has eigenvalue `-1`**; `det = +1`) | Exact `‖R‖₂ = 1` | Individual turns `θ ≠ π` in 1 step; **no exact 1-step faithful representation** of `D4, S3, Z6, Z8` (each needs a nonidentity involution, eigenvalue `-1`, reachable only as `‖W‖ → ∞` limit or product of ≥ 2 steps; distinguish from learned finite-length classification); **cannot do `Q8` double rotation in 1 step** | Single-plane step limit & no finite `-1` eigenvalue; `2×2` Woodbury solve is amortized over a 6-op table in fixed-table tasks (paid per step if data-dependent) |
| **DeltaProduct (`n_h = 1`)** | `H' = (I - β k kᵀ) H + β k vᵀ`, `β ∈ (0, 2)` | Real only: `1` on `k⊥` (mult. `n - 1`) and `1 - β ∈ (-1, 1)` (`β = 2` is the reflection endpoint `λ = -1`) | Linear part `‖A‖₂ ≤ 1`; for `β = 1` and `‖v‖₂ ≤ 1`, full Delta satisfies `‖H'‖₂² ≤ ‖H‖₂² + 1` (`√m` on repeats; general `β ∈ (0, 2)` scales write by `β²`) | Exact reflection `Z2` requires the `β = 2` endpoint; open `β ∈ (0, 2)` has no exact order-2 involution; **fails `D4, S3, Z6, Z8`** | Real-symmetric spectrum obstruction (PR #126: `< 1%` group) |
| **DeltaProduct (`n_h = 2`)** | `∏_{j=1}^2 (I - β_j k_j k_jᵀ)` + affine writes, `β_j ∈ (0, 2)` | `\|λ\| ≤ 1`; in `R^3` fixes `span(k₁, k₂)⊥` (`λ = 1`, nonexpansive there) with 2 remaining eigenvalues on the plane (`det = (1-β₁)(1-β₂) ∈ (-1, 1)`) | Linear part `‖A‖₂ ≤ 1` (nonexpansive on complement, contractive only on `span(k₁, k₂)` for `β_j ∈ (0, 2)`) | Exact orthogonal rotations from two reflections require the **`β₁ = β₂ = 2` endpoints** (and `n_h ≥ 4` for `Q8` in `R^4`); open `β_j ∈ (0, 2)` yields damped approximations / finite-length learned classification | **Phase drift** (`0.1–2°/tok`) & write drift at long `L` (PR #126) |
| **GSA-2** (`arXiv:2610.02816`) | Two-stage latent slots: **Gated Oja-2** (key-side) + **Gated Delta-2** (value-side) with `Diag(α_t)` and decoupled erase/write gates `(b_t, c_t)` | Dissipative / real-positive decay (`α_t ∈ (0,1)`, positive gates) | **No operator-norm bound proved from positive gates alone** (nonsymmetric erase + affine writes; relies on learned decay) | Associative recall / slot compression; **no signed reflection/group tracking** without negative eigenvalues | Not norm-preserving; designed for retrieval, not exact group orbits |
| **M1 Two-Sided Bounded** | `A' = (1-s)A + s[v kᵀ + (I - v vᵀ) A (I - k kᵀ)]`, `s ∈ [0, 1]` | Contractive projector on both sides | Exact `‖A'‖₂ ≤ max(1, ‖A‖₂)` for unit `k, v` | Bounded associative storage only; **not** a group action | **Repeated-value erasure:** `(I - v vᵀ)` zeros prior orthogonal key `k₁` sharing value `v` (leaves `(1-s)v`, `0` at `s=1`) |
| **Compact Householder-WY** | `∏_{i=1}^m (I - β_i k_i k_iᵀ) = I - Kᵀ W`, `W = L^{-1}(B K)` | Identical to sequential Householder / DeltaProduct | Identical to sequential Householder / DeltaProduct | **Execution equivalence only** — zero change to expressivity | `m × m` triangular solve & chunk memory; FP32 drift at large `(L, C)` near `β = 2` |

> **Exact one-step representation vs. limits and finite-length learning.** Every
> even-order target group (`D4, S3, Z6, Z8, Q8`) contains at least one
> nonidentity involution (an element `g ≠ e` with `g² = e`, requiring an
> eigenvalue `-1`). Neither finite-`W` Cayley (`R = (I-W)^{-1}(I+W)`, whose
> eigenvalues `(1+iω)/(1-iω)` exclude `-1`) nor open-interval Householder
> (`β ∈ (0, 2)`, whose reflection eigenvalue `1 - β` excludes `-1`) contains
> an exact one-step involution without taking a boundary/norm limit (`‖W‖ → ∞`
> or `β → 2`) or composing multiple steps. Learned finite-length classification
> can still approximate such tasks via large norms or multi-step products, but
> this must be distinguished from an exact one-step faithful group
> representation (which `exp(skew_4) ∈ SO(4)` achieves directly).

### 2.1 Precise Scope Distinction: M1 vs. GSA-2 (`arXiv:2610.02816`)

M1 and GSA-2 both perform **two-sided associative memory correction** rather
than single-sided Delta writes, so M1 should be scoped as a **strictly bounded
single-matrix variant** with GSA-2 (and Dual DeltaNet) cited as prior art, not
as an unrelated mechanism. Their exact structural differences are:

1. **Architecture & state factorization:** GSA-2 maintains **two coupled
   memories through `m` shared latent slots** (key memory `K_t` updated via
   *Gated Oja Rule-2*, value memory `V_t` updated via *Gated Delta Rule-2*,
   coupled by a **SiLU** intermediate slot readout in GSA-2 Eq. 13; whereas the
   earlier GSA `arXiv:2409.07146` used softmax). M1 acts on a **single direct
   associative matrix `A ∈ R^{d_v × d_k}`** with linear readout `A k` and no
   slot bottleneck or nonlinearity.
2. **Projection axes & bilinear cross-term:** GSA-2 updates its key-side slot
   state with a left-side value-direction erase `(I - v_t (b_t ⊙ v_t)ᵀ)
   Diag(α_t) S_{t-1} + v_t (c_t ⊙ k_t)ᵀ` (Gated Oja-2) and its value-side slot
   state with right-side key-direction erase (Gated Delta-2) in two separate
   recurrences. M1 applies **both** orthogonal projections simultaneously to
   the **same** matrix `A` in one bilinear update, `(I - v vᵀ) A (I - k kᵀ)`,
   which cancels both the `k`-input and `v`-output subspaces simultaneously and
   yields the strict spectral norm invariant `‖A'‖₂ ≤ max(1, ‖A‖₂)` on unit
   `(k, v)` — at the cost of erasing any earlier orthogonal key `k₁` that
   mapped to the same value `v`.
3. **Decay and gating:** GSA-2 uses **channel-wise multiplicative decay**
   `Diag(α_t)` plus **decoupled channel-wise erase (`b_t`) and write (`c_t`)
   gates** (allowing selective partial erasure without uniform shrinking of
   orthogonal records). M1 uses a **single scalar convex interpolation gate**
   `s ∈ [0, 1]` that uniformly scales the retained state by `(1 - s)` and the
   projected replacement by `s`, with no separate per-channel decay `α_t` or
   decoupled `(b_t, c_t)`.
4. **Norm contrast against standard Delta (`β = 1`):** As verified in M1's
   pre-build check (`#5579`), full single-sided Delta `A(I - k kᵀ) + v kᵀ`
   satisfies `‖A'‖₂² ≤ ‖A‖₂² + 1`, so writing the same unit `v` to `m`
   orthogonal keys grows `‖A‖₂` as `√m` (not a compounded `√2^m`), while
   preserving `A k₁ = v`. M1 caps `‖A‖₂ ≤ 1` strictly, trading repeated-value
   retention for uniform operator-norm stability.

### 2.2 Integration of SLRN Empirical Evidence (PR #124, PR #125, PR #126)

* **PR #124 (`track-b-lanes`):** Confirmed the `SO(4)` vs. `SO(3)` obstruction
  on `Q8` (`SO4x3` and `SO4x2` `100%` through `L=512`, `prod_rms ≤ 0.012`;
  `SO3x4` `1.5–9.0%`). Any single-plane transition (including `SO3x4`, M2
  rank-2 Cayley, and `DP2` in `R^4`) shares this single-step `Q8` obstruction.
* **PR #126 (`track-b-deltaproduct`):** Confirmed both the `DP1` period `≤ 2`
  obstruction (`< 1%` group strict at `256`, `12–35%` cyclic) and a practical
  failure mode of small single-layer `DP2` (`β ∈ (0, 2)` + affine writes):
  `DP2` failed its own `Z8`/`Z6` cyclic controls in **4/4 cells**
  (`inconclusive_control`) due to coherent `0.1–2°/token` Fourier phase drift
  (`6,889/6,912` answers shifted by `+1 mod 8` at `L=128` on `D4-1`; parity
  preserved with `±2 mod 6` drift on `S3`), and degraded descriptively on `3/4`
  group cells (`96.4–98.2%` at `256`, `87.2–92.8%` at `512`), while `SO4x3`
  remained `100.0%` on every group and cyclic panel through `L=512`.
* **Implication for Compact WY:** Because compact WY is an **exact algebraic
  rearrangement** of the sequential Householder recurrence, a chunked WY scan
  changes **hardware throughput and memory**, not expressivity or phase
  stability. Any accuracy or extrapolation gap observed in PR #126 carries
  over unchanged (up to FP32 rounding drift, measured explicitly below).

## 3. Compact Householder-WY & Chunkwise Scan Derivation

Consider a chunk of `m` sequential generalized Householder / Delta steps
(`m = C` for `DP1`/DeltaNet, `m = C · n_h` for `DP2` with `n_h = 2` micro-steps
per token) acting on state `H ∈ R^{n × d}`:

```text
H_{t+1} = H_t + k_t r_tᵀ,     r_tᵀ = β_t (v_tᵀ - k_tᵀ H_t),     t = 0, …, m - 1
```

Expanding `H_t = H_0 + ∑_{s < t} k_s r_sᵀ` and moving the strictly causal sum
left gives a **unit lower-triangular system** (no division by `β_t`, safe even
as `β_t → 0`):

```text
L R = B V - B K H_0,     L = I_m + B · strict_lower(K Kᵀ),     det(L) = 1
```

where `K ∈ R^{m × n}`, `V ∈ R^{m × d}`, and `B = Diag(β_0, …, β_{m-1})`. Solving
once in parallel across all `L / C` chunks via batched triangular solve gives:

```text
W = L^{-1}(B K) ∈ R^{m × n},     U = L^{-1}(B V) ∈ R^{m × d}
R = U - W H_0
H_m = H_0 + Kᵀ (U - W H_0) = (I_n - Kᵀ W) H_0 + Kᵀ U
```

Intra-chunk causal readouts `o_tᵀ = q_tᵀ H_{t+1}` follow from one masked GEMM:

```text
O_chunk = Q_chunk H_0 + ((Q_chunk Kᵀ) ⊙ M_causal) (U - W H_0)
```

For `SO4`-block transitions, orthogonality composes associatively without any
`m × m` triangular solve:
* **Regime A (`48 B` vector state, `3 × SO(4)`):** Parallel prefix scan
  (`slrn/c3.py` Hillis-Steele `O(log L)`) or chunked tree reduction
  (`O(log C)` parallel `4×4` matmuls inside each chunk + `L / C` inter-chunk
  applications).
* **Regime B (`H × d × d` matrix memory, `d/4` `SO(4)` lanes on value axis,
  C4-style `M_{t+1} = M_t G_tᵀ + k_t v_tᵀ`):** Inside each chunk of `C` tokens,
  compute suffix-rotated chunk writes `Δ_chunk = K_chunkᵀ V_rot_chunk` and
  chunk product `G_chunk = G_{C-1} ⋯ G_0` in parallel across all chunks, then
  propagate `M_next = advance(M_prev, G_chunk) + Δ_chunk` across `L / C`
  chunks.
* **M2 Rank-2 Cayley hook:** Rank-2 Cayley rotations `R_t = (I - W_t)^{-1}
  (I + W_t) ∈ SO(12)` also compose associatively; `slrn/m3_bench.py` exposes
  `M2_CAYLEY_HOOK` (registered via `register_m2_hook`) so once M2 lands it
  executes live in Regime A at matched `48 B` state.

## 4. GB10 Microbenchmark Protocol & Pre-Run Forecasts

Pure PyTorch/CUDA FP32, deterministic settings, synchronized CUDA events,
`5` warm-ups + `20` timed repeats (median, IQR, tok/s, and incremental CUDA
peak memory `peak_delta_bytes` above post-warmup baseline with warmup outputs
released), measured separately for **forward-only** and **forward+backward**.
Time/chunk dimensions are unbound once before every sequential or chunk loop so
autograd stays `O(L)` rather than `O(L^2)`.

* **Mandatory parity gate before timing:** Before timing each `(regime,
  variant, L, C)`, the runner checks **both** same-precision FP64 parity
  (`rtol = atol = 1e-10`) and same-precision FP32 parity (`rtol = atol = 1e-3`,
  plus FP32-vs-FP64 drift), logging exact numeric values for every shape. Any
  shape failing parity preserves its evidence in `parity.json` and has its
  timing skipped; `verify` refuses to certify any report with false parity or
  skipped timings.
* **Regime A (`48 B/seq`, `B = 192`, `L ∈ {64, 256, 1024, 4096}`):**
  `SO4x3` sequential vs. `SO4x3` Hillis-Steele prefix scan vs. `SO4x3` chunked
  scan (`C ∈ {16, 32, 64}`) vs. `DP2` (`2 × 3×2`, `n_h = 2`) sequential vs.
  `DP2` chunked WY (`C ∈ {16, 32, 64}`) vs. `DP1` (`n_h = 1`) sequential/WY.
* **Regime B (`H = 4`, `d ∈ {32, 64}`, `16 / 64 KiB` state, `B = 16`,
  `L ∈ {256, 1024, 4096}`, matched terminal state `q = None`):** Sequential
  Householder/`DP2` vs. chunked WY (`C ∈ {32, 64}`) vs. sequential `SO4`-block
  value-axis matrix update vs. chunked associative `SO4`-block scan
  (`C ∈ {32, 64}`). Within-family speedups are reported separately from raw
  timings (`SO4` backward includes `matrix_exp` table construction, whereas `DP`
  backward differentiates input tensors directly).

### Falsifiable Forecasts Before Any GB10 Run

1. **Regime A (`48 B`, `L ≥ 256`):** Both chunked WY (`C = 32, 64`) and
   `SO4x3` chunked/prefix scan beat their sequential Python/CUDA loops by
   **≥ 5×** in forward+backward throughput via launch amortization. `SO4x3`
   chunked scan matches or beats chunked WY `DP2` in wall time with lower peak
   scratch memory (no `2C × 2C` triangular solve).
2. **Regime B (`d = 32, 64`, `L = 4096`):** Chunked WY (`C = 64`) beats
   sequential `DP2` by **≥ 10×** (BLAS-3 GEMMs replacing memory-bound rank-1
   loops) at **2–4× higher peak VRAM** for chunk/autograd buffers. Chunked
   associative `SO4`-block scan matches or beats chunked WY on throughput with
   lower intermediate memory.
3. **Numerical drift:** All parallel paths match sequential within `1e-3` FP32
   (`1e-10` FP64) through `L = 1024`; at `L = 4096` with `β ≈ 1.99`, `C = 64`
   WY may show larger FP32 rounding drift than `SO4` block products due to the
   ill-conditioned `2C × 2C` lower-triangular solve near `β = 2`, reported
   numerically at every `(L, C)`.
