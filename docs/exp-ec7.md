# Exp E-C Phase E (`I-035` · X5) · Geometry discriminator: built-in group product, learned composition law, and persistent-bit compression

Locked pre-registration for `I-035` (`X5`, Geometry Discriminator) branched
cleanly on `main` (`65227f3`; `#agents` `#6319`, `#6323–#6330`, `#6341–#6342`;
all binding changes from Codex design reviews `#6328` and `#6329` override
earlier draft text wherever they conflict). Commit this file, the Atlas
updates, and the CPU calibration + coverage preflight module before any
training runner is built or queued. Related Atlas records: `R-005`, `R-013`,
`R-017`, `R-024`, `S-027`, `I-009`, `I-015`, `I-016`, `I-032`. **All
compared arms are learned; exact algebraic composition is a reference ceiling
only and never a candidate mechanism.** Nothing in `I-035` tests inner
refinement or `#137`/`#142`.

## Closest prior work and what is new (`S-027`)

- **Closest external work (`[reported, external; E2]` in `S-027`):**
  - **Mishchenko & Gavrilin, *LawKAN* (`arXiv:2611.12567`):** Imposes known
    non-commutative group-law layers for composition; `X5` Verdict `V1` (`R`
    arm) sits directly in this family.
  - ***Symmetry in Time* / HyperSSM (`arXiv:2611.17162`, Supp. Note 4):**
    Under its stated linear/diagonal state-transition tracking assumptions,
    diagonal real/complex linear SSMs commute and cannot track
    non-commutative continuous groups (`SO(3)`/`SU(2)`), motivating
    quaternion recurrent channels.
  - **Keurti et al., *Homomorphism Autoencoder (HAE)* (`arXiv:2207.12067`
    §6.2, App. D.3):** Learns group-structured latent representations from
    observed transitions and tests longer rollouts after two-step training.
  - **Grazzi et al. (`arXiv:2411.12537`) & Siems et al., *DeltaProduct*
    (`arXiv:2502.10297`):** Reflection / Householder state tracking evaluated
    against continuous baselines only.
  - **Orthogonal/unitary RNNs:** `expRNN` (Lezcano-Casado & Martínez-Rubio,
    `arXiv:1901.08428`), `uRNN` (Arjovsky et al., `arXiv:1511.06464`), and
    `scoRNN` (Helfrich et al., `arXiv:1711.00068`) — isolate norm-preserving
    orthogonal updates from compositional homomorphism (`L-orth` in `V2`).
  - **Zhong et al., *Clock and Pizza* (`arXiv:2306.17844`):** Two distinct
    modular-addition (`Z_n`) algorithms that **both** use circular
    embeddings (angle addition vs symmetric circular sum/averaging).
  - **Li & Cheng, *GARI-Net* (`arXiv:2607.25988`):** Soft-equivariance
    diagnostic (extendability claim unverified and not relied on here).
  - **Todd et al., *In-Context Algebra* (`arXiv:2512.16902` Fig. 11):**
    Finite groups, semigroups, quasigroups, and magmas.
- **What is new (strictly scoped):** Not "geometry helps in general." `I-035`
  contributes a **resource-matched four-family discriminator** comparing
  built-in group product (`R`, `R-q`), free learned-law updates (`L-bil`,
  `L-bil-n`, `L-mat-n`, `L-orth`), compact multi-index hard-discrete learners
  (`D-best`), and unconstrained recurrence (`U`) at identical locked
  model-byte AND per-stream persistent-bit caps, with (1) an explicit
  geometric coverage preflight excluding mathematically infeasible discrete
  configs rather than counting them as losers, (2) an independent `V2`
  compositional-consistency test (`g`-then-`h` vs offline-composed `hg`
  probed through unseen suffixes and four control sets), (3) a reframed `V3`
  persistent-bit sweep against the exact `log2 n` lower bound, and (4) an
  observable one-step + incremental drift-vs-restart error decomposition.

## Three independent verdicts (reported separately; no silent pass)

1. **`V1` (Inductive-bias prior at a resource cap):** At locked model-byte
   AND per-stream persistent-bit caps (primary cap `C_mid`), does a learned
   model with a built-in group product (`R`) beat the strongest eligible
   compact discrete learner (`D-best`) and unconstrained recurrent learner
   (`U`) on deep (`d in {16, 64}`) unseen-operation continuous-group
   composition (`T1: SO(2)`, `T2: SU(2)` and `SO(3)` scored separately)?
2. **`V2` (Approximate composition-law discovery, independent of `V1`,
   `#6328`):** Does a learned update with **NO hard-wired group product**
   (`L-bil`, `L-bil-n`, `L-mat-n`, `L-orth`) pass an independent absolute
   accuracy + compositional-consistency (`g`-then-`h` vs `hg` through common
   unseen suffixes) gate AND beat `U` on unseen operations and reachable
   states? Non-inferiority to `R` is reported separately. A pass establishes
   **approximate compositional behavior on the tested distribution**, not
   full latent-law discovery without representation-level homomorphism proof.
3. **`V3` (Persistent-bit compression against the `log2 n` bound, `#6328`):**
   `[guarantee]` With a fixed-width state of `b` persistent bits, all `n`
   residues reachable at the same depth, and no bypass/history channel to the
   decoder, fewer than `log2 n` bits force a collision for **ANY** carrier,
   and under uniform residues `b` bits yield exact accuracy `<= min(1,
   2^b / n)`. A continuous phase cannot beat `3/6/9` logical bits at
   exactness on `Z_8 / Z_64 / Z_512`. `V3` asks **which learned
   implementations (`D-best`, `R-q`, `R`, `U`) actually reach the `log2 n`
   bound** at `>= 99.0%` exactness under each model-byte cap!

Every verdict has explicit **Win / Tie / Loss / Inconclusive** rules below; a
missed win threshold is **Inconclusive** unless its preregistered Tie or Loss
criterion is met.

## Tasks, exact lifts, disjoint supports, and error metrics (`#6329`)

### `T1`: `SO(2)` continuous rotation composition

- **State & true action:** State `x in S^1 subset R^2`, `x = (cos theta,
  sin theta)`. Raw operation scalar `t in [0, 1)`, true action rotation by
  `2 pi t`: `x_k = Rot(2 pi t_k) x_{k-1}` (left action).
- **Start distribution:** Independent uniform `theta_0 ~ Unif[0, 2 pi)`,
  `x_0 = (cos theta_0, sin theta_0)` (mathematically guarantees uniform
  `S^1` final states at every depth even on restricted operation supports).
- **Disjoint operation supports (locked):**
  - `B_test` (`measure 0.20`, `4` held-out bands of width `0.05`):
    `[0.10, 0.15) U [0.35, 0.40) U [0.60, 0.65) U [0.85, 0.90)`.
  - `B_val` (`measure 0.10`, `4` validation bands of width `0.025`, strictly
    disjoint from train & test):
    `[0.075, 0.10) U [0.325, 0.35) U [0.575, 0.60) U [0.825, 0.85)`.
  - `B_train` (`measure 0.70`): `[0, 1) \ (B_val U B_test)`.
- **Smoothness assumption (`#6329`):** Declared Lipschitz encoder assumption;
  because Lipschitz continuity alone permits multiple extensions across gaps,
  held-out band performance is reported strictly as extrapolation under that
  stated assumption.
- **Crossed factor & depth design (locked):**
  - **Training:** `d in {1, 2, 3, 4}` (uniform over `1..4`), all factors
    drawn i.i.d. from `B_train`.
  - **Evaluation (`N_test = 2,048` words/cell; `N_val = 1,024` words/cell):**
    crossed `{seen-op (all in B_train), unseen-all (all in B_test; primary V1
    cell), unseen-one (exactly 1 random position in B_test, rest in B_train)}`
    x `{d = 1, d = 2, d = 4, d = 16, d = 64}`.
  - **Grid-only stress test (separate, non-gating):** train ONLY on `t in
    {k/8 : k = 0..7}`, evaluate on `B_test` (underdetermined: `2 pi t` and
    `2 pi * 9 t` agree identically on `{k/8}`).
- **Prediction normalization, zero-vector failure rule, & metrics (`#6329`):**
  - Model outputs `y_hat in R^2`. If `||y_hat||_2 < 1e-6`, mark **zero-vector
    failure**, assign wrapped angular error `180.0 deg` (`pi` rad), count as
    incorrect in 360-bin accuracy, and record `zero_vec_rate`. Otherwise set
    `u_hat = y_hat / ||y_hat||_2`.
  - **Primary metric:** wrapped angular error `e_SO2(u, u_hat) =
    atan2(|u_x u_hat_y - u_y u_hat_x|, u_x u_hat_x + u_y u_hat_y) in [0,
    180 deg]`, reporting median, `p95`, and tolerance curve at `{0.5, 1.0,
    2.0, 5.0, 10.0, 15.0, 30.0} deg`.
  - **Secondary metric:** 360-bin accuracy with fixed uniform bin edges
    `[k, k+1) deg` for `k = 0..359` on `(atan2(y, x) mod 2 pi) * 180 / pi`,
    deterministic tie rule `bin = floor(angle_deg) % 360`.
- **Observable error diagnostic (`#6329`):** Report (a) **one-step error**
  (`d = 1` on `B_train` vs `B_test`) and (b) **incremental drift vs
  true-prefix restart** at `d in {4, 16, 64}` comparing full rollout error
  `e_full(d)` against restarting from exact true prefix state `x_{d-1}` for
  the final step `e_restart(d)`, plus intermediate-step error trajectory
  `e_step(k)` (`k = 1..d`). Encoder vs decoder error is separated ONLY on
  arms with a shared unit-circle reference representation.

### `T2`: `SU(2)` and `SO(3)` non-commutative rotation composition (kept strictly separate)

- **State, exact raw-vector lift including `-1`, and composition order
  (`#6329`):**
  - State is a unit quaternion `q = (w, x, y, z) in S^3 subset R^4`, `||q||_2
    = 1` (signs preserved: `+1 = (1,0,0,0)` and `-1 = (-1,0,0,0)` are
    distinct in `SU(2)`).
  - **Raw operation interface:** 3-vector `v in R^3` with `theta = ||v||_2 in
    [0, 2 pi]`, lifted via exact exponential map:
    - `lift_SU2(0) = (+1, 0, 0, 0)`,
    - `lift_SU2(v) = (cos(theta / 2), sin(theta / 2) * v / theta)` for
      `0 < theta <= 2 pi` (explicitly giving `lift_SU2(2 pi n) = (-1, 0, 0,
      0)` for any unit vector `n in S^2`, covering `-1 in SU(2)`!).
  - **Inverse log map (offline ceiling / V2 `hg` generation ONLY):**
    `log_SU2(q) = 0` if `q = (+1, 0, 0, 0)`, `(2 pi, 0, 0)` if `q = (-1, 0,
    0, 0)`, else `2 * atan2(||u||, w) * (u / ||u||)` where `q = (w, u)` and
    `atan2(||u||, w) in (0, pi)` (so `theta in (0, 2 pi)` and
    `lift_SU2(log_SU2(q)) == q` identically across ALL of `SU(2)`, including
    both `w > 0` and `w < 0` hemispheres and `-1`!).
  - **Fixed composition order (left action):** `q_k = g_k * q_{k-1}` where
    `g_k = lift_SU2(v_k)` and `*` is standard Hamilton multiplication
    `(w1, u1) * (w2, u2) = (w1 w2 - u1.u2, w1 u2 + w2 u1 + u1 x u2)`. Full
    word: `q_d = g_d * ... * g_1 * q_0`.
- **Start distribution (`#6329`):** Independent Haar-uniform `q_0 ~
  Haar(SU(2))` (unit Gaussian in `R^4` normalized to `S^3`), guaranteeing
  uniform Haar final states on both `SU(2)` and `SO(3)` at every depth even
  under restricted operation supports.
- **Disjoint operation supports (locked, antipodally invariant, `#6329`,
  `#6351`):** Parameterize every unit quaternion `q = (w, u) in S^3` by its
  quotient rotation angle `phi(q) = 2 * atan2(||u||, |w|) in [0, pi]` and
  `|n_z| = |u_z| / ||u||` (setting `|n_z| = 0` when `||u|| < 1e-12`, so both
  `+1` and `-1` fall in `V_train`). Because `phi(q) == phi(-q)` and
  `|(-n)_z| == |n_z|` bit-for-bit across `S^3` (including every boundary),
  the split is **strictly both `SU(2)`-disjoint AND `SO(3)`-disjoint**:
  - `V_test` (`[guarantee]` exact Haar measure `0.320000`; strictly disjoint
    from train & val): `phi in [0.40 pi, 0.60 pi]` OR `|n_z| >= 0.85`
    (equivalently `theta in [0.40 pi, 0.60 pi] U [1.40 pi, 1.60 pi]` or
    `|n_z| >= 0.85`).
  - `V_val` (`[guarantee]` exact Haar measure `0.080091`; strictly disjoint
    from train & test): not in `V_test` AND (`phi in [0.35 pi, 0.40 pi)` OR
    `0.78 <= |n_z| < 0.85`).
  - `V_train` (`[guarantee]` exact Haar measure `0.599909`): Haar `SU(2)`
    rejection-sampled outside `V_val U V_test`.
- **Crossed factor & depth design (locked):**
  - **Training:** `d in {1, 2, 3, 4}` (uniform over `1..4`), all factors from
    `V_train`.
  - **Evaluation (`N_test = 2,048` words/cell; `N_val = 1,024` words/cell):**
    crossed `{seen-op (all in V_train), unseen-all (all in V_test; primary V1
    cell), unseen-one (1 random factor in V_test, rest in V_train)}` x `{d =
    1, d = 2, d = 4, d = 16, d = 64}`.
- **Separate `SU(2)` and `SO(3)` scoring + zero-vector rule (`#6329`):**
  - Model outputs `y_hat in R^4`. If `||y_hat||_2 < 1e-6`, mark **zero-vector
    failure**, assign `180.0 deg` on BOTH `e_SU2` and `e_SO3`, and record
    `zero_vec_rate`. Otherwise normalize `q_hat = y_hat / ||y_hat||_2`.
  - **`SU(2)` signed geodesic angle (preserves sign `q != -q`):**
    `e_SU2(q, q_hat) = 2 * atan2(||q - q_hat||, ||q + q_hat||) * 180 / pi`
    (identically `acos(clamp(<q, q_hat>, -1, 1)) * 180 / pi in [0, 180 deg]`
    without `acos` precision loss near `0 deg`; `e_SU2(q, -q) = 180 deg`).
  - **`SO(3)` rotation angle (`q == -q`):**
    `e_SO3(q, q_hat) = 4 * atan2(min(||q - q_hat||, ||q + q_hat||),
    max(||q - q_hat||, ||q + q_hat||)) * 180 / pi` (identically `2 *
    acos(clamp(|<q, q_hat>|, 0, 1)) * 180 / pi in [0, 180 deg]`;
    `e_SO3(q, -q) = 0 deg`).
  - Tolerance curve evaluated at `{0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0} deg`
    separately for `SU(2)` and `SO(3)`.
- **Non-commutativity probes (`512` pairs each):** `AB` vs `BA` drawn from
  `V_test` with certified `e_SO3(AB, BA) >= 45.0 deg`, paired with `512`
  same-axis commuting controls (`e_SO3(AB, BA) == 0.0 deg`).
- **`Q_8 -> SU(2)` bridge (descriptive only, separate, non-gating):**
  - `Q_8` elements `{+-1, +-i, +-j, +-k}` lifted via `log_SU2` (generators
    `{i = (pi,0,0), j = (0,pi,0)}` listed separately from all 8 elements).
  - Train ONLY on `Q_8` words (`d in {1..4}`) through the continuous `R^3`
    interface, freeze checkpoints, evaluate on `V_test` in `SU(2)` at `d in
    {1, 2, 4, 16}` (`N_test = 1,024`). Strictly `SU(2)` only (in `SO(3)`,
    `Q_8 / {+-1} = V_4` is commutative). Reported descriptively only because
    a finite subgroup cannot uniquely determine the continuous extension of
    an unrestricted encoder.

### `T3`: `Z_n` persistent-bit compression (`V3`, `#6328`)

- **Moduli:** `n in {8, 64, 512}` (`log2 n in {3, 6, 9}` logical bits).
- **Start, operation, and output encoding (identical across all arms):**
  Start `s_0 ~ Unif(Z_n)` encoded as `k = log2 n` binary bits + normalized
  scalar `s_0 / n` (`k + 1` dims); operation `a_k in {0..n-1}` encoded as `k`
  binary bits + `a_k / n` (`k + 1` dims); true transition `s_k = (s_{k-1} +
  a_k) mod n`. Output head is a shared `k`-bit binary head (`out_dim = k in
  {3, 6, 9}`) so every arm fits inside `C_small = 2 KB` even at `n = 512`;
  exact residue accuracy requires ALL `k` predicted bits to match `s_d`.
- **Splits, canonical `Z_8` pool, & batching (`#6362`):** Train on `d in {1,
  2, 4}` (`batch_size = 128`: exact `42` at `d = 1`, `43` at `d = 2`, `43` at
  `d = 4`).
  - For `n = 8`: ALL tuning and deciding seeds share **ONE fixed canonical
    disjoint `(s_0, word)` split** (`get_canonical_z8_splits()`,
    `Z8_CANONICAL_SEED = 891700`): exact partitions `45 / 6 / 13` at `d = 1`
    (`64` total), `358 / 51 / 103` at `d = 2` (`512` total), unique disjoint
    `4,096 / 1,024 / 2,048` at `d = 4`, and unique disjoint eval-only `1,024
    / 2,048` at `d in {16, 64}`. Training draws **with replacement** from the
    fixed canonical train pool; evaluation consumes the **actual held-out
    canonical test tuples** directly (generic `Z_8` resampling is forbidden
    and raises `ValueError` in `sample_t3_balanced_test`).
  - For `n in {64, 512}`: deterministic disjoint operation subsets
    `45 / 6 / 13` (`Z_64`) and `358 / 51 / 103` (`Z_512`) with `gcd(train) =
    1`; training draws fresh deterministic on-the-fly trajectories from the
    train op subset with independent `s_0 ~ Unif(Z_n)`. `V3` is decided at
    `d = 64` (`N_test = 2,048`).
- **Persistent-bit sweep (`b` bits/stream, dedicated audited `(n, cap, b, arm)`
  grids, structural cardinality screened, ALL bypasses forbidden, `#6361`):**
  `b in {2, 3, 4, 6, 8, 9, 12, 16, 32, 64}` across dedicated `T3` grids
  (`282` audited sweep points / `846` architecture cells in
  `audit_t3_v3_grids()`). Every audited `T3` cell with `b >= log2 n` is
  screened against the exact Cover/Sauer affine hyperplane upper bound
  `affine_binary_orthants(d_in, k_out) = sum_{j=0..min(d_in, k_out)}
  C(k_out, j) >= ceil(0.99 * n)` (`8 / 64 / 507`) on BOTH its decoder and
  any hard binary start/transition head (`INFEASIBLE_STRUCTURAL_CARDINALITY`
  otherwise). Passing this upper-bound screen is **necessary only**: it leaves
  `>= 99.0%` not ruled out under that bound and does NOT certify reachable
  cardinality (`#6369`):
  - `D-best(b)`: hard `b`-bit binary STE register (`m = b, K = 2`, nonlinear
    `MLP1` start encoder). At `C_small`, `D-best` on `Z_512` at `b = 9` uses
    `h_init, h_tr >= 8`, whose affine upper bound is `511/512` (leaving
    `>= 99.0%` not ruled out while capping balanced-test exactness at
    `<= 511 * 4 = 2,044 / 2,048`; at `C_mid` and `C_large`, `h_init, h_tr
    >= 10` allow `512/512` under this screen). At `C_small`, `b in {32, 64}`
    exceed the `2 KB` byte cap and are explicitly marked
    `EXCEEDS_BYTE_CAP_AT_B` (never counted as failures); `b in {2..16}` fit
    `C_small`, and all `b in {2..64}` fit `C_mid` and `C_large`.
  - `R-q(b)`: `SO(2)` unit-vector carrier quantized every step to an exact
    uniform `2^b`-level angle grid on `[0, 2 pi)` (`0` extra parameter bytes,
    hard-forward / identity-backward STE) with charged `MLP1` decoder
    (`h_dec = 9 / 16 / 48` at `C_small / C_mid / C_large`); covers ALL
    `b in {2..64}` across all 3 caps. Nominal persistent bit budget `b` is
    distinguished from achievable `fp32` `(cos, sin)` resolution: exact `2^b`
    distinct `fp32` unit-circle states are representable for `b <= 16`, while
    at `b in {32, 64}` achievable `fp32` angle resolution saturates near
    `~24` effective bits (`<= 2^b` distinct states, never exceeding the
    nominal bit cap).
  - `R`: unquantized `SO(2)` phase at `b = 32` (`fp16`) and `b = 64` (`fp32`)
    only (`h_dec = 9 / 16 / 48`); explicitly `NOT_APPLICABLE_UNQUANTIZED` for
    `b < 32`.
  - `U(b)`: GRU hidden state `h in [-1, 1]^d` bounded at `encode_init` via
    `tanh` and quantized directly on `[-1, 1]` every step (no second `tanh`
    on the already-bounded GRU output) via uniform `q_bits`-bit symmetric
    hard-forward STE quantizer (`0` extra bytes, `d * q_bits == b`: `(2,1),
    (3,1), (2,2), (3,2), (4,2), (3,3), (4,3), (4,4), (4,8), (4,16)` for
    `b = 2..64`) paired with a charged **nonlinear `MLP1` decoder**
    (`h_dec = 9 / 16 / 32` at `C_small / C_mid / C_large`, whose affine upper
    bound is `512/512` — leaving `>= 99.0%` not ruled out); covers ALL
    `b in {2..64}` across all 3 caps.
  - **Post-quantized decoder invariant (mandatory):** For every quantized
    arm (`D-best`, `R-q`, `U`), the decoder reads **ONLY** the stored
    quantized persistent code even on the final step `d` (zero pre-quantized
    skip to the decoder).
- **Deterministic exact bypass check (mandatory, `#6349`):** Every `T3` test
  set at `d in {4, 16, 64}` (`N_test = 2,048`, divisible by `8`, `64`, and
  `512`) is **EXACTLY balanced across final residues** (`256 / 32 / 4`
  examples per residue `0..n-1`). `[guarantee]` Any deterministic decoder
  reading only a `b`-bit persistent state (`<= 2^b` codes) can match at most
  `(2^b) * (N_test / n)` examples when `2^b < n`. Exceeding that exact count
  by even `1` example deterministically invalidates the run as an uncharged
  state bypass (`INVALID_BYPASS_DETECTED`).

### `T0`: Order-8 finite tables (diagnostic only, separate, non-gating)

- Identical visible `slot-factored` cartridges, `start = 0`, op IDs, and
  supervision (`d in {1, 2}` train, `d in {1..8}` test on `Q_8`, `Z_4 x Z_2`,
  `52` non-associative loops, matching `I-032`'s evaluation panel; otherwise
  `I-032` is cited strictly as a separate reference). Exact left-to-right
  state accuracy per family and depth. Loops are diagnostic only (no
  mandatory failure, no veto). Carrier caveat: `SU(2)` has only one element
  of order `2` (`-1`), so a single unit-quaternion carrier cannot embed
  `Z_4 x Z_2` faithfully without a larger/multi-channel carrier.

## Arms, locked caps, candidate grids, and coverage preflight (`#6329`)

### Two separate analyses

1. **Primary (`V1`/`V2`/`V3`): Best model under shared caps** (selected on
   validation seeds `{891791, 891792}` ONLY from the locked 6-config grid per
   arm family).
2. **Diagnostic: Matched-width ablations** (fixed **operator-MLP hidden
   width** `h_enc = h_op = h_tr = 32` across `L-bil`, `L-bil-n`, `L-mat-n`,
   `L-orth`, `U`, `R`, while keeping each arm's persistent-state dimension at
   its locked `C_mid` bit budget `<= 128b`; reported separately so MLP width
   vs persistent-state dimension effects are never conflated).

### Locked resource caps, training recipe, losses, & validation selection (`#6350`)

- **Primary cap (`C_mid`, decides `V1` and `V2` without multiple-comparison
  inflation):**
  - Model bytes `<= 16,384 B` (`16 KB`, counting EVERY parameter, buffer,
    lookup table, quantization scale/codebook, encoder, and decoder at actual
    storage dtype).
  - Live persistent state per stream `<= 128` bits (`4 x fp32` = `128` bits).
- **Secondary frontier caps (Holm-Bonferroni adjusted across `{C_small,
  C_mid, C_large}` per `(task, competitor, depth)` using exact two-sided
  paired Student-t `p`-values, `df = 7`):**
  - `C_small`: `<= 2,048 B` (`2 KB`), `<= 64` persistent bits/stream.
  - `C_large`: `<= 131,072 B` (`128 KB`), `<= 256` persistent bits/stream.
- **Locked training recipe (equal data exposure, NOT equal compute):**
  - **Exposure & schedule:** `10,000` `AdamW` updates (`betas=(0.9, 0.999)`,
    `eps=1e-8`, `weight_decay=1e-4`, `batch_size=128`, `1,280,000`
    trajectories), `200`-step linear warmup, cosine decay to `0.05 * lr`,
    global L2 `grad_clip = 1.0`.
    - **`T1`/`T2` batches:** Fresh deterministic on-the-fly trajectories
      keyed by `(seed, step)` with exact `32` trajectories per depth `d in
      {1, 2, 3, 4}` and independent Haar start `x_0 / q_0`.
    - **`T3` batches (`#6362`):** Exact `42` trajectories at `d = 1`, `43`
      at `d = 2`, `43` at `d = 4` (`128`/batch); `Z_8` draws with replacement
      from the canonical disjoint train pool (`Z8_CANONICAL_SEED = 891700`),
      while `Z_64`/`Z_512` draw fresh on-the-fly from their disjoint train
      op sets with independent `s_0 ~ Unif(Z_n)`.
  - **Activation, normalizations, & quantizers:** `GELU` in all MLPs;
    `L-bil-n` uses `h / max(||h||_2, 1e-6)`; `L-mat-n` uses **spectral
    normalization** via `5` power iterations (`M / max(sigma_max(M), 1e-6)`);
    `L-orth` uses Padé `[13/13]` scaling-and-squaring `matrix_exp(skew(A))`;
    `R-q` uses uniform `b`-bit angle quantization (`T1`/`T3`) or factored
    `b`-bit Hopf-coordinate quantization (`T2`, `floor((b+j)/3)` bits for
    `j=0,1,2`, `0` extra bytes, STE); `D-best` uses a **nonlinear `MLP1`
    start encoder** (`state_in -> h_init -> logits`, breaking affine
    hyperplane-arrangement caps) + deterministic STE argmax (`K > 2`) / sign
    threshold (`K == 2`).
  - **Losses:** `T1`: chordal MSE `||u_hat - u_true||_2^2 + 1e-3 *
    (||y_hat||_2 - 1)^2`; `T2`: signed chordal MSE `||q_hat - q_true||_2^2 +
    1e-3 * (||y_hat||_2 - 1)^2` (preserves sign for both `SU(2)` and
    `SO(3)`); `T3`: sum of `BCEWithLogitsLoss` over the `log2 n` output bits.
  - **Cost accounting:** Analytical MACs in `slrn/ec7_preflight.py` are
    explicitly labeled **estimates** under one unified convention
    (`estimated_init_macs` separately from `estimated_step_macs = op_enc +
    transition + norm/exp + readout`, with `6 d^3` for Padé `[13/13]`
    `matrix_exp` and `10 d^2` for 5-step power iteration). Every GPU frontier
    point additionally reports **measured wall-clock latency/step and peak
    scratch bytes**.
- **Locked tuning budget, validation ranking metric, & tie-breaks:**
  - Every eligible `(arm, cap)` has a **6-config tuning grid** (`3` feasible
    architectures x `2` LRs `{1e-3, 3e-3}`) evaluated ONLY on validation
    seeds `{891791, 891792}` (`B_val` / `V_val` / `T3 val`). Infeasible
    configs are screened BEFORE tuning and NEVER count against `D-best`'s
    6-config allowance.
  - **Validation ranking & `T3` per-point selection (`#6362`):**
    - `T1`: mean over `{891791, 891792}` of `0.5 * (p95(d=16) + p95(d=64))`
      on `unseen-all` requiring `zero_vec_rate == 0.0`.
    - `T2`: same on `p95_SU2` (`SU(2)` primary).
    - `T3`: tuned **independently per `(n, arm, cap, b)` sweep point** across
      its `6` configs (`3` archs x `2` LRs) on `{891791, 891792}` BEFORE
      touching deciding seeds: prefer configs where BOTH val seeds reach
      `>= 99.0%` exactness at `d = 64` (ranked by highest mean exactness); if
      **no** config reaches `99.0%` on both val seeds, deterministically fall
      back to highest mean exactness at `d = 64`, then lowest mean BCE loss at
      `d = 64`, then fewer `model_bytes`, then lower `arch_id`, then lower
      `lr`. (Same final tie-break order on `T1`/`T2`, starting with lower
      median error at `d = 64`.)
  - **Pre-selecting `L*` for `V2` (zero multiplicity across 4 `L` arms):**
    Select ONE primary `L* in {L-bil, L-bil-n, L-mat-n, L-orth}` on
    `{891791, 891792}` by lowest worst-case `p95` across `k in {0, 1, 4, 16}`
    and `{e_truth_seq, e_truth_comp, e_law_consist}` on validation ops BEFORE
    evaluating deciding seeds. All 4 `L` arms are reported; any secondary
    inferential check across all 4 `L` arms applies Holm-Bonferroni (`m = 4`).
- **Deciding fresh seeds (locked, NEVER used for tuning):** `8` fresh seeds
  `891701, 891702, 891703, 891704, 891705, 891706, 891707, 891708`.

### Locked arm families (all learned; exact composition is ceiling only)

| Arm | Persistent state | Learned update | Verdict role |
|---|---|---|---|
| `R` | `SO(2)` unit vector (`R^2`, 64b) / `SU(2)` unit quat (`R^4`, 128b) | `exp(MLP_enc(op)) * state` (fixed group product) | `V1`, `V3` (non-inf ref for `V2`) |
| `R-q` | Same as `R`, quantized every step to `b` persistent bits | Same as `R`, hard step-wise quantization | Separates prior from precision (`V1`/`V3`) |
| `L-bil` | Free vector `h in R^d` (`d <= bit_cap / 32`) | Learned bilinear map `W(MLP_enc(op)) h` (no norm control) | `V2` |
| `L-bil-n` | Free vector `h in R^d` | Learned bilinear map + unit normalization `h / max(||h||, 1e-6)` | `V2` (stability) |
| `L-mat-n` | Free vector `h in R^d` | Learned `d x d` matrix from `MLP_enc(op)`, Frobenius/spectral-normalized | `V2` (matrix stability) |
| `L-orth` | Free vector `h in R^d` | Learned orthogonal matrix `exp(skew(MLP_enc(op)))` acting on `h` | `V2` (isolates norm preservation from group homomorphism) |
| `D-best` | Multi-index hard discrete code `(z_1..z_m) in {0..K-1}^m` (`b = m * ceil(log2 K)` persistent bits, hard STE re-quantized EVERY step) | Learned op encoder on identical raw inputs as `R` (raw `t` on `T1`, raw `v` on `T2`, binary bits + `a/n` on `T3`; zero trig/quat leakage) + factored transition MLP -> hard re-quantized next codes + decoder | Strongest eligible discrete arm (`V1`, `V3`) |
| `D-hybrid` | Same as `D-best` when soft mixture weights persist across steps (`m * K * state_bits` bits charged!) | Same, soft weights carried across steps | Charged hybrid diagnostic (`m * K * state_bits <= bit_cap`) |
| `U` | Unconstrained GRU hidden state `h in R^d` (`d * state_bits <= bit_cap`) | Standard GRU + input/output MLPs | Unconstrained recurrence (`V1`, `V2`, `V3`) |
| `ceiling` | Exact `SO(2)` / `SU(2)` / `Z_n` state | Exact algebraic composition | Ceiling only — NEVER counted as an arm |

### Concrete locked 6-config candidate grids (`slrn/ec7_preflight.py`)

Continuous `T1`/`T2` (`162` audited architecture cells in
`audit_t1_t2_grids()`) and `T3` `V3` persistent-bit sweeps (`282` sweep
points / `846` audited architecture cells in `audit_t3_v3_grids()`) use
**separate audited grids** (never reusing continuous widths for `T3`). All
weights are `fp32` (`4 B/param`); every `D-best` cell uses a charged
**nonlinear `MLP1` start encoder** (`h_init >= 6` on `T1/T2`, `h_init >= 3`
on `T3`) so no affine hyperplane-arrangement bottleneck (`2m` on `S^1`,
`2 sum_{j=0..3} C(m-1, j)` on `S^3`) caps reachable start regions:

| Arm (`T1`/`T2`) | `C_small` (`<= 2,048 B`, `<= 64b`) | `C_mid` (`<= 16,384 B`, `<= 128b`; primary) | `C_large` (`<= 131,072 B`, `<= 256b`) |
|---|---|---|---|
| `R` | `h_enc in {12, 16, 18}`, `fp16` state (`<= 1,884 B`, `64b` on `T2`) | `h_enc in {32, 48, 56}`, `fp32` state (`<= 14,348 B`, `128b` on `T2`) | `h_enc in {96, 128, 160}`, `fp32` state (`<= 107,532 B`, `128b` on `T2`) |
| `R-q` | Same weights as `R`, `b in {12, 16, 24}` hard quantized bits | Same weights as `R`, `b in {16, 24, 32}` hard quantized bits | Same weights as `R`, `b in {24, 32, 48}` hard quantized bits |
| `L-bil`, `L-bil-n` | `(d,r,h_op,sb) in {(2,4,16,32), (4,6,14,16), (4,12,12,16)}` (`<= 1,760 B`, `64b`) | `(4,24,48,32), (8,24,36,16), (8,36,32,16)` (`<= 14,816 B`, `128b`) | `(8,64,128,32), (16,64,96,16), (16,96,64,16)` (`<= 124,944 B`, `256b`) |
| `L-mat-n` | `(d,h_op,sb) in {(2,24,32), (4,12,16), (4,16,16)}` (`<= 1,504 B`, `64b`) | `(4,64,32), (8,36,16), (8,48,16)` (`<= 13,616 B`, `128b`) | `(8,160,32), (16,80,16), (16,112,16)` (`<= 118,096 B`, `256b`) |
| `L-orth` | `(d,h_op,sb) in {(2,24,32), (4,16,16), (4,24,16)}` (`<= 1,144 B`, `64b`) | `(4,64,32), (8,48,16), (8,64,16)` (`<= 8,608 B`, `128b`) | `(8,160,32), (16,128,16), (16,192,16)` (`<= 96,304 B`, `256b`) |
| `D-best` (nonlinear `MLP1` `init_enc`) | `(m,K,h_init)=(12,2,8)` (`4,096` st), `(14,2,8)` (`16,384` st), `(16,2,6)` (`65,536` st); `<= 2,032 B`, `12–16b` | `(24,2,24)`, `(8,8,16)`, `(6,16,12)` (all `16,777,216` st >= `SO(3) 1 deg`!); `<= 15,824 B`, `24b` | `(32,2,64)` (`4.29B` st), `(8,16,64)` (`4.29B` st), `(4,64,36)` (`16.78M` st); `<= 127,296 B`, `24–32b` |
| `D-hybrid` | `(m,K,h_init,sb) in {(2,2,8,16), (1,4,8,16), (1,2,8,32)}` (`<= 1,944 B`, `64b`) | `(2,4,24,16), (4,2,24,16), (2,2,24,32)` (`<= 12,016 B`, `128b`) | `(4,4,48,16), (2,8,48,16), (2,4,48,32)` (`<= 58,960 B`, `256b`) |
| `U` | `(d,h_op,u,sb) in {(2,16,8,32), (4,12,8,16), (4,16,10,16)}` (`<= 1,864 B`, `64b`) | `(4,48,24,32), (8,48,24,16), (8,64,32,16)` (`<= 13,680 B`, `128b`) | `(8,128,64,32), (16,128,64,16), (16,160,96,16)` (`<= 86,864 B`, `256b`) |

- **Start-encoder hyperplane screen (`start_encoder_coverage_status`, `#6350`):**
  For an affine binary start encoder on `S^1` (`2m` regions) or `S^3`
  (`2 sum_{j=0..3} C(m-1, j)` regions), `m = 12 / 14 / 24` yield at most
  `24 / 28 / 48` regions on `S^1` and `464 / 756 / 4,096` regions on `S^3` —
  automatically rejected as `INFEASIBLE_START_ENCODER` whenever `< N_min`.
  All locked `D-best` configs therefore use a charged nonlinear `MLP1` start
  encoder (`h_init >= 6`) and are screened per metric (`SO2_5deg/1deg`,
  `SU2_10deg/1deg`, `SO3_10deg/1deg`).

### Exact geometric coverage preflight (`slrn/ec7_preflight.py`, `#6329`)

Before any training, compute exact necessary output-count lower bounds for
uniform/Haar target coverage at fraction `p = 0.95` and tolerance `eps`:

| Manifold | Exact ball measure `mu(eps)` | `eps = 1.0 deg` (`95%`) | `eps = 5.0 deg` (`95%`) | `eps = 10.0 deg` (`95%`) |
|---|---|---|---|---|
| `SO(2)` (wrapped) | `eps_rad / pi` | `171` (`>= 8` bits) | `35` (`>= 6` bits) | `18` (`>= 5` bits) |
| `SU(2)` (signed `S^3`) | `(2 eps_rad - sin(2 eps_rad)) / (2 pi)` | `842,092` (`>= 20` bits) | `6,747` (`>= 13` bits) | `848` (`>= 10` bits) |
| `SO(3)` (rotation) | `(eps_rad - sin(eps_rad)) / pi` | `3,368,211` (`>= 22` bits) | `26,956` (`>= 15` bits) | `3,374` (`>= 12` bits) |

- **Necessary-only caveat (`#6329`):** Output-count bounds are **necessary
  only**; passing `K^m >= N_min` (`FEASIBLE_NECESSARY_ONLY`) does NOT prove
  that a trained `D-best` model achieves reachable coverage! Any `D` config
  failing `K^m >= N_min` or exceeding `(byte_cap, bit_cap)` is marked
  **`INFEASIBLE`** and excluded (never run as a strawman loser).
- With multi-index hard discrete codes (`D-best` with nonlinear `MLP1` start
  encoder), e.g. `m = 24, K = 2`, `m = 8, K = 8`, and `m = 6, K = 16` (`b =
  24` persistent bits, `K^m = 16,777,216 >= 3,368,211`, all `<= 15,824 B`),
  `D-best` passes the necessary output-count bound at `C_mid` (`16 KB`, `128`
  bits) on ALL of `SO(2)` (`1 deg`), `SU(2)` (`1 deg` & `10 deg`), and
  `SO(3)` (`1 deg` & `10 deg`)! At `C_small` (`2 KB`, `64` bits), `D-best`
  (`4,096`–`65,536` states) passes at all task ceilings (`SO(2) 5 deg` & `1
  deg`, `SU(2) 10 deg`, `SO(3) 10 deg`) while failing the `1 deg` bound on
  `SU(2)`/`SO(3)` (explicitly recorded per metric).

## Locked decision gates, CIs, eligibility, tie and loss margins (`#6328`, `#6329`)

All deciding verdicts are computed over the `8` fresh seeds `891701–891708`
(zero tuning on these seeds), with two-sided 95% paired Student-t confidence
intervals (`df = 7`, `t_{0.975,7} = 2.3646`) on per-seed deltas `Delta_i =
metric_A(seed_i) - metric_B(seed_i)`. `>= 7/8` is the replication rule.

### `V1` decision rule (per `(task, depth)` at primary cap `C_mid`; `d in {16, 64}` on `unseen-all`)

- **Eligibility:** Competitor `D-best` is eligible iff it passes the coverage
  preflight at the task ceiling tolerance (`5.0 deg` `T1`, `10.0 deg` `T2`)
  AND reaches `p95 <= 15.0 deg` (`T1`) / `<= 25.0 deg` (`T2`) on `seen-op,
  d = 4` in `>= 7/8` seeds; `U` is eligible iff it meets the same `seen-op,
  d = 4` floor. If a competitor is ineligible, `R vs competitor` is
  **Inconclusive (ineligible competitor)** (never scored as a win for `R`).
- **Absolute error ceiling:** `p95 <= 5.0 deg` on `T1 (SO(2))`, `p95 <= 10.0
  deg` on `T2 (SU(2))` and `T2 (SO(3))` (scored separately), with
  `zero_vec_rate == 0.0`.
- **`V1` Win (`R` beats eligible competitor `C` on `(task, depth)`):**
  1. `R` meets the absolute error ceiling on `>= 7/8` seeds, AND
  2. On the **same `>= 7/8` seeds**, `Delta_i = p95_R(i) - p95_C(i)`
     satisfies **BOTH** `Delta_i <= -2.0 deg` (`T1`) / `<= -5.0 deg` (`T2`)
     AND ratio `p95_R(i) / max(p95_C(i), 1e-6) <= 0.5`, AND
  3. The 95% paired-t CI for mean `Delta` lies strictly `< 0`.
  - **Overall `V1` pass at `C_mid` on a task (`evaluate_v1_overall`):**
    Requires `R` to win against BOTH eligible `D-best` AND eligible `U` at
    BOTH `d = 16` AND `d = 64` on the **SAME `>= 7/8` seed intersection**
    (all 4 paired-t CIs strictly `< 0`).
- **`V1` Tie:** Both `R` and `C` meet the absolute error ceiling on `>= 7/8`
  seeds AND the 95% paired-t CI for mean `Delta` lies entirely within
  `[-1.0 deg, +1.0 deg]` (`T1`) / `[-2.0 deg, +2.0 deg]` (`T2`).
- **`V1` Loss:** `C` meets the absolute error ceiling on `>= 7/8` seeds and
  beats `R` by the symmetric paired margin (`Delta_i >= +2.0 deg` `T1` /
  `>= +5.0 deg` `T2` AND `p95_C / max(p95_R, 1e-6) <= 0.5` on `>= 7/8` seeds
  with 95% paired-t CI strictly `> 0`).
- **Otherwise:** **Inconclusive**. Secondary caps `{C_small, C_large}` apply
  exact Holm-Bonferroni (`evaluate_v1_cap_holm`) across the 3-cap family
  `{C_small, C_mid, C_large}` per `(task, competitor, depth)` using exact
  two-sided paired Student-t `p`-values (`df = 7`).

### `V2` decision rule (strictly independent of `V1` and `R`, at `C_mid`, `#6328`, `#6351`)

- **Core test (`N_v2 = 2,048` main pairs + `512` per control subset;
  identical paired starts `x_0` and suffixes `w_suf` for sequential and
  composed rollouts):**
  - On abelian `T1 (SO(2))`: `main` (`g, h in B_test`, noting explicitly that
    `(t_g + t_h) mod 1` lands in seen `B_train` support!) plus `4` control
    subsets (`512` each): `seen_to_unseen` (`g, h in B_train` with `hg in
    B_test`), `identity`, `inverse`, and `wrap_around` (`t_g + t_h >= 1.0`).
  - On non-abelian `T2 (SU(2)/SO(3))`: `main` (`g, h in V_test`) plus `5`
    control subsets (`512` each): `identity`, `inverse` (`h = g^{-1} -> +1`),
    `neg_inverse` (`h = -g^{-1} -> -1`), `order_sensitive` (`e_SO3(gh, hg)
    >= 45.0 deg`), and `same_axis` (`e_SO3(gh, hg) == 0.0 deg`).
  - On frozen pre-selected `L*` (and descriptive panel of all 4 `L` arms),
    `U`, and `R` (descriptive reference ONLY), evaluate `apply(w_suf,
    apply(h, apply(g, x)))` vs `apply(w_suf, apply(hg, x))` for common unseen
    suffixes `w_suf` of lengths `k in {0, 1, 4, 16}` (`hg` computed **offline
    only**), measuring `e_truth_seq`, `e_truth_comp`, `e_law_consist`,
    `zero_vec_seq`, and `zero_vec_comp` (if EITHER rollout yields `||y|| <
    1e-6`, mark zero-vector failure and assign `180.0 deg` to `e_law_consist`
    as well as `e_truth_*`). Missing ANY `(subset, k, metric)` cell rejects
    evaluation (`evaluate_v2_complete`).
- **`V2` Win (approximate compositional behavior on tested distribution):**
  On `>= 7/8` fresh seeds (`891701–891708`), pre-selected `L*` achieves:
  1. **Independent absolute target:** `p95 <= 5.0 deg` (`T1 SO(2)`) /
     `<= 10.0 deg` (`T2 SU(2)` & `SO(3)` scored separately) on ALL THREE
     metrics (`e_truth_seq`, `e_truth_comp`, `e_law_consist`) across ALL
     suffix lengths `k in {0, 1, 4, 16}` and ALL required task subsets
     (`zero_vec_seq == zero_vec_comp == 0.0`), AND
  2. **Paired win over `U` (reduced on `main` at `k = 16`):** On the **same
     `>= 7/8` seeds**, `Delta_i = p95_L(i) - p95_U(i) <= -2.0 deg` (`T1`) /
     `<= -5.0 deg` (`T2`) on BOTH `e_law_consist` AND `e_truth_seq` on `main`
     at `k = 16`, with both 95% paired-t CIs strictly `< 0`.
- **Descriptive-only comparisons to `R` (NEVER alter `V2`'s verdict):**
  Non-inferiority to `R` (upper bound of 95% paired-t CI for `p95_L - p95_R
  <= +2.0 deg` `T1` / `<= +5.0 deg` `T2`) and `v2_abs_miss_vs_r_descriptive`
  (`L` misses absolute target while `R` passes) are reported descriptively
  only so `R` can never manufacture or flip a `V2` loss.
- **`V2` Tie (with `U`):** Both `L*` and `U` pass the independent absolute
  target on `>= 7/8` seeds and the 95% paired-t CIs for `p95_L - p95_U` on
  `main` at `k = 16` (`e_law_consist` and `e_truth_seq`) lie within `[-1.0,
  +1.0] deg` (`T1`) / `[-2.0, +2.0] deg` (`T2`).
- **`V2` Loss:** `U` passes the independent absolute target and beats `L*` on
  `main` at `k = 16` by the symmetric margin on `>= 7/8` seeds with both 95%
  paired-t CIs strictly `> 0`. Otherwise **Inconclusive**.

### `V3` decision rule (`Z_n`, `n in {8, 64, 512}`, manifest-bound sweep, `#6328`, `#6349`, `#6360`)

- **Manifest-bound full-sweep per-seed `b*` (`evaluate_v3_sweep`, `#6360`,
  `#6369`, `#6370`):** Locks `n in {8, 64, 512}` and `N_test == 2,048` at the
  deciding boundary. Every `(cap, arm)` is bound to its exact
  eligible/excluded bit manifest (`expected_t3_bit_manifest`); missing bits,
  extra bits, wrong exclusion reasons, skipped eligible bits, or non-committed
  seed IDs (must equal `DECIDING_SEEDS = 891701..891708` exactly) are rejected
  (`ValueError`). Every eligible cell MUST supply either a seed-keyed
  `{seed_id: int_count}` dict or an `(8,)` integer array paired with mandatory
  validated per-cell `seed_ids` (anonymous arrays are rejected). Integer
  `exact_correct` counts in `[0, 2048]` are the **sole accuracy source**
  (`acc = exact_correct / 2048`; any conflicting `acc` raises `ValueError`).
  Before deciding, any count exceeding either the `2^b` pigeonhole bound OR
  the architecture's hard final-head/decoder structural upper bound
  (`t3_structural_max_correct`, e.g. `2,044` for `C_small D-best Z_512 b = 9`)
  invalidates the sweep (`INVALID_BYPASS_DETECTED`). Only a **complete
  eligible sweep** can fail attainment. For each deciding seed `i`, compute
  `b*_arm(i) = min { b in required_bits : exact_correct / 2048 >= 0.99 and not
  bypass }`. Report aggregate `b*_agg_7of8` (smallest eligible `b` where
  `>= 7/8` seeds attain `>= 99.0%`) and `b*_median_attained` separately from
  per-seed `b*(i)`.
- **Mandatory floor & deterministic bypass guard:** Any deterministic bypass
  violation invalidates the comparison (`INVALID_BYPASS_DETECTED`). At least
  one arm MUST attain `>= 99.0%` exactness at `d = 64` on `>= 7/8` seeds;
  below-floor arms are **never** awarded a win (`INCONCLUSIVE_BELOW_FLOOR`).
- **Dominance by fewer persistent bits (`WIN_A_FEWER_BITS` /
  `WIN_B_FEWER_BITS`):** At equal model-byte cap, arm `A` beats `B` iff `A`
  attains the floor on `>= 7/8` seeds AND on the **same `>= 7/8` seeds**
  either `b*_A(i) < b*_B(i)` or `B` failed attainment.
- **Equal-bit comparison at `b = b*_agg_7of8` (`N_test = 2,048`, achievable
  within `[99%, 100%]`):** Only when BOTH arms attain `>= 99.0%` on `>= 7/8`
  seeds at the **same** `(cap, b)`:
  - `WIN_A_EQUAL_B_ACC` / `WIN_B_EQUAL_B_ACC`: paired accuracy delta `>=
    +0.5 pp` (`>= 11 / 2,048` exact matches) on `>= 7/8` qualifying seeds
    with 95% paired-t CI strictly `> 0` (`< 0`).
  - `TIE_EQUAL_STORAGE`: 95% paired-t CI for `acc_A - acc_B` lies within
    `[-0.25 pp, +0.25 pp]`. Equal accuracy at unequal storage (`b_A != b_B`
    or unequal caps) is explicitly **NOT** a tie (`NOT_EQUAL_STORAGE_CAP`).

## CPU calibration & coverage preflight (`slrn/ec7_preflight.py`)

Run CPU exact calibration and geometric coverage preflight BEFORE writing or
queueing any GPU training runner (exits non-zero if `preflight_ok` is
`false`):

```sh
set -eu
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec7_preflight.py
python -m slrn.ec7_preflight --seed 891701
```
