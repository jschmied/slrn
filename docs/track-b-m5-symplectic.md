# Track B · M5: Hamiltonian & Symplectic Latent Dynamics

Isolated exploratory mechanism study on SLRN `7292dd2` comparing compact
orthogonal (`SO(4)^3`), non-compact linear symplectic (`Sp(4)^3`), nonlinear
separable symplectic (`Leapfrog`), and restricted dissipative (`GL(4)^3`)
latent transitions at matched parameter, state, and counted-FLOP budgets.
Clean-room implementation only; no external code copied.

## 1. External Source Verification (LeHami, `arXiv:2610.15267`)

* **Citation:** R. Yalovetzky, R. Balestriero, Y. LeCun, *LeHami: Symplectic
  Latent Dynamics Toward Long-Horizon Rollouts in World Models*, Oct 2026
  (`arXiv:2610.15267`, `github.com/rominay/LeHami`).
* **Repository licence (verified directly from `LICENSE`):** **Apache License
  2.0** (`SPDX: Apache-2.0`).
* **Concept-level mechanism:** Replaces an unconstrained JEPA world-model
  predictor with an action-conditioned separable Hamiltonian flow
  `H_φ(q, p, u) = K_φ(p / s) + V_φ(q, u)` over latent phase-space coordinates
  `(q, p) ∈ R^n × R^n` (with momentum-like `p` formed from temporal differences
  of `q`), integrated via an exact symplectic leapfrog (`kick–drift–kick`).
  Every rollout step has `det DΦ = +1` and preserves the canonical 2-form
  `ω = dq ∧ dp`, ruling out uniform contraction, asymptotically stable fixed
  points, and state merging, while supporting exact backward time-reversal with
  `-Δt` and reversed actions.

## 2. Geometry & Mathematical Distinction

Let `J = [[0, I_n], [-I_n, 0]]` be the canonical symplectic form on
`R^{2n} = {(q, p)}`.

| Family | Invariant | Compact? | Eigenvalue Spectrum | Norm Behavior | Structural Implication |
| --- | --- | --- | --- | --- | --- |
| **Orthogonal `SO(2n)`** (`SO4x3`) | `Gᵀ G = I`, `det = +1` | **Yes** | `|λ| = 1` (unit pairs + exact `-1` half-turns) | Exact `‖h_L‖₂ = ‖h_0‖₂` | Zero blowup/decay on finite groups; bounded state implies finite angular resolution on `Z` |
| **Symplectic `Sp(2n, R)`** (`Sp4x3`) | `Mᵀ J M = J`, `det = +1` | **No** | Reciprocal/conjugate `{λ, 1/λ, λ̄, 1/λ̄}` | **Unbounded:** hyperbolic squeezes `(e^{+α}, e^{-α})` and unipotent shears `[[1, 1], [0, 1]]` preserve volume while growing `‖h_L‖₂` | Volume preservation forbids uniform collapse, **not** directional blowup; unipotent shears represent `Z` linearly |
| **Intersection `O(2n) ∩ Sp(2n) = U(n)`** | Both norm & 2-form (`J S` skew iff `[S, J] = 0`) | **Yes** | `|λ| = 1`, `det = +1` | Exact `‖h_L‖₂ = ‖h_0‖₂` | `U(2) ⊂ SO(4) ∩ Sp(4)` already carries faithful 1-step `D4, S3, Z6, Z8` reps |
| **Restricted `GL(2n)`** (`Diss4x3`) | None (`|det| ≠ 1` allowed; includes `det = 1` subset) | **No** | Arbitrary `λ ∈ C \ {0}` | Exponential decay or blowup; also admits real nilpotent shears | Supports dissipation/forgetting, risks exponential drift over long horizons |

### Algebraic Facts Verified by Unit Tests (`tests/test_m5.py`)

1. **Dihedral representations inside `Sp(4)`:** Even purely block-diagonal
   `S = diag(A, A)` inside `u(2)` generates faithful 1-step `D3` and `D4`
   representations (`A_r = (2π/n) diag(1, -1)`, `A_s = (π/2)[[1, -1], [-1, 1]]`
   gives `2n` distinct elements with `s r s r = I`). Including all four `u(2)`
   generators guarantees zero representation handicap for `Sp4x3` and `Diss4x3`
   on `D4`/`S3`.
2. **Leapfrog half-turns (`-I`):** For a single scalar 2D active pair `(q, p)`
   at the 1-substep separable leapfrog stability boundary (`dt² a b = 4`,
   `tr(M) = -2`), the linear map is a non-diagonalizable Jordan block with
   `O(L)` shear growth rather than `-I`. Using **2 merged substeps**
   (`dt = 1/2`: `kick(1/4) → drift(1/2) → kick(1/2) → drift(1/2) → kick(1/4)`)
   realizes `-I` explicitly (`A_q = 2√2 I`, `k_1 = 2√2`, `k_2 = 0`, `α = 0`,
   verified to `< 1e-13`), stays strictly symplectic (`‖DΦᵀ J DΦ - J‖ < 1e-13`),
   and reverses exactly under `-Δt`.
3. **Unipotent `Z`-shears across arms:**
   * `Sp4x3`: combining `u(2)` generator `0` with hyperbolic squeeze generator
     `4` yields `J diag(1, 0, 0, 0)` / `J diag(0, 0, 1, 0)`, which squares to
     `0` and exponentiates to exact `[[1, 0, 1, 0], …]` (`M^k [0, 0, 1, 0]ᵀ =
     [k, 0, 1, 0]ᵀ`).
   * `Leapfrog`: `A_q = 0, k_1 = 1, k_2 = 0, α = 0` yields pure drift `q' = q + p`.
   * `Diss4x3`: combining diagonal `diag(1, -1, 1, -1)` (generator `5`) with
     planar skew `J S_3` (generator `3`) also squares to `0`, giving a real
     nilpotent shear in the `(q_1, q_2)` / `(p_1, p_2)` planes.

## 3. Matched-Budget Architecture (All 4 Arms)

All four arms act on `3` lanes of `R^4 = (q_1, q_2, p_1, p_2)` (**`48 B` FP32
state**), use **`6` transition params/lane/op** (**`108` transition params** on
6-op lanes; **`54` transition params** on the 3-op counter), start at matched
**RMS `0.1` basis displacement**, and profile at **exact `96.0` counted
contraction FLOPs/token** under `torch.utils.flop_counter.FlopCounterMode`:

| Arm | Generator / Step (`3` lanes × `4` D) | Transition Params (6-op / 3-op) | Counted FLOPs/tok | Disclosed Non-Contraction Work |
| --- | --- | ---: | ---: | --- |
| **`SO4x3`** | `exp(skew_4)` (`6` skew generators/lane) | `108 / 54` | `96.0` | One-time `matrix_exp` table per forward |
| **`Sp4x3`** | `exp(J S)`: `4` `u(2)` + `2` hyperbolic squeezes (`diag(±1, 0, ∓1, 0)`, `diag(0, ±1, 0, ∓1)`) | `108 / 54` | `96.0` | One-time `matrix_exp` table per forward |
| **`Leapfrog`** | 2-substep merged kick-drift-kick on `H = ½ pᵀ(k₁I + k₂vvᵀ)p + ½ qᵀ A_q q + α log cosh(q₁+q₂)`, fixed unit `v = (1, 1)/√2` | `108 / 54` | `96.0` | `3` kicks (`72` FLOPs `A_q q`) + `2` drifts (`24` FLOPs `vᵀ p`); pointwise `3 tanh` + scalar mul/add |
| **`Diss4x3`** | Restricted `GL(4)^3`: `exp(G)` with same `4` `u(2)` + `2` diagonal scalings (`diag(1,1,1,1)`, `diag(1,-1,1,-1)`) | `108 / 54` | `96.0` | One-time `matrix_exp` table per forward |

## 4. Tasks, Diagnostics & Falsifiable Pre-Run Forecasts

### Cell Set A: PR #124 Finite-Group Lanes (`D4` `836300/836400`, `S3` `837300/837400`)
Original PR #124 streams, `Q`/`C` diagnostic gate, `99%` through `L=256`,
strict group pairs, commuting veto, cyclic controls, paired `10k` bootstrap
`lo > -1 pp` vs `SO4x3` at `256` (`L=512` descriptive), plus per-fit operator
geometry (`max ‖M‖₂`, `max |log det M|`, `‖MᵀJM - J‖_max`, squeeze/dissipative/
nonlinear norms) and per-length norm trajectory + FP32/FP64 time-reversibility.

### Cell Set B: Unbounded Integer Counter (`inc`/`dec`/`noop`, reps `1, 2`)
Unnormalized affine scalar depth readout (`nn.Linear(12, 1)`, `67` total params
per arm), MSE loss, trained on `L ∈ {16, 24, 32, 48, 64}` with strict bounded
path depth `|d_t| ≤ 16` at every prefix `t` (signed symmetry + cancellation-heavy
near-zero returns). Evaluation separates:
* `id_L64` (`L=64`, strict path `|d_t| ≤ 16`),
* `long_same_depth_L{128,256,512}` (longer strings with strict path `|d_t| ≤ 16`
  at every prefix `t`, plus `peak_abs_depth_max` logged),
* `heldout_depth_L64` (unseen final `|d| ∈ [20, 48]` at equal trained length `L=64`),
* `heldout_depth_L{128,256,512}` (extrapolated length & unseen depths up to `±256`),
* `pure_runs` (`inc^L` and `dec^L` at `L ∈ {16, 64, 128, 256, 512}`).

Reported per panel: `finite_coverage`, `peak_abs_depth_max/median`, rounded
exact accuracy, finite MAE (`mae_finite`), finite sign accuracy (`sign_acc_finite`,
scoring `yhat == 0` explicitly as a sign miss rather than negative), `‖h_L‖₂` vs
`|d|` correlation/slope/max norm, composed `inc·dec` inverse error, pure-run
norm growth, and FP32/FP64 reversibility. Diverged interrupted fits are excluded
from retention (`verdict = "diverged"`), and non-finite long-horizon rollouts
are recorded as explicit misses and JSON `null` without aborting sibling arms.

### Falsifiable Forecasts Before Any GB10 Run
1. **PR #124 Lanes (`D4`/`S3`):**
   * `SO4x3`: `100%` through `L=512`, norm ratio `1.000`, reversibility `< 1e-5` (FP32) / `< 1e-13` (FP64).
   * `Sp4x3`: solves `L ≤ 32`, then either shows non-compact squeeze growth (`max ‖h_512‖/‖h_0‖ > 2×`) and degraded `L=256–512` accuracy/reversibility, or collapses squeeze weights near `0` onto `U(2)` (tie at best, no advantage over `SO4x3`).
   * `Leapfrog`: strictly symplectic & FP64-reversible at short `L`, misses `L=256` retention if nonlinear `α` persists or any op crosses the stability boundary.
   * `Diss4x3`: largest norm drift (`|det| ≠ 1`) and worst `L=256–512` accuracy/reversibility.
2. **Unbounded Integer Counter (`inc`/`dec`/`noop`):**
   * **Possible tie at finite `L ≤ 512`:** small-angle `SO4x3` rotations (`sin(d θ) ≈ d θ`) can approximate counts over finite `512` (no forced `SO4x3` failure is assumed), though linear extrapolation degrades once `|d θ|` enters the curved/wrap regime.
   * If SGD discovers the exact unipotent shear, `Sp4x3` and `Leapfrog` (with `α → 0`) achieve near-zero MAE and linear norm-vs-depth scaling across `heldout_depth_L{64..512}` and `pure_runs` with tight `inc·dec` inverse error.
   * `Diss4x3` also admits a nilpotent shear, so the empirical differentiator against `Sp4x3`/`Leapfrog` is whether `|det| ≠ 1` induces drift on cancellation-heavy `long_same_depth_L512` and pure-run growth.
