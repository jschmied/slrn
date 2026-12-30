# Exp E-C Phase E-s (`I-035s` · X5 Equal-Capacity Mechanism Screen)

Independently registered, narrow post-Stage-1 screening stage comparing four
mechanism classes at **strictly equal persistent-state capacity (`128` bits)**
and equal model-byte cap (`C_mid <= 16,384 B`) on non-commutative continuous
rotation composition (`T2_SU2`: `SU(2)` primary, `SO(3)` scored separately),
with **zero modifications to registered `I-035` (`docs/exp-ec7.md`,
`slrn/ec7_*.py`, `tests/test_ec7_*.py`)** (`#agents` `#6611`, `#6615`, `#6618`,
`#6619`, `#6620`).

Related Atlas records: `R-005`, `R-013`, `R-017`, `R-024`, `S-027`, `I-009`,
`I-013`, `I-015`, `I-020`, `I-027`, `I-032`, `I-035`. **All compared arms are
learned; exact algebraic composition is a calibration ceiling only and never a
candidate mechanism.**

## Scope and motivation (`#6615`, `#6619`)

In registered `I-035` (`docs/exp-ec7.md`), all three `C_mid` architectures of
`D-best` carry `24` persistent bits (`(24,2)`, `(8,8)`, `(6,16)`), whereas
`R`, `L-bil-n`, and `U` carry `128` persistent bits (`4 x fp32` or `8 x fp16`),
and `I-035` only runs `V2` compositional-consistency law probes on `L`, `U`,
and `R` (not `D-best`). `I-035s` asks a focused follow-up question after
`I-035` Stage 1 completes and is verified:

> **Does directional separation across (a) hard-coded algebraic composition,
> (b) learned geometric composition, (c) learned unconstrained recurrence, and
> (d) hard discrete execution persist when hard discrete `D-best` receives the
> full `128` persistent bits (`16` physical packed bytes/stream) and ALL FOUR
> arms receive identical `V2` law probes on `V_val`?**

### Strict scope boundaries (no silent promotion)

- **No modification to `I-035`:** `slrn/ec7_models.py`, `slrn/ec7_preflight.py`,
  `slrn/ec7_run.py`, `tests/test_ec7_*.py`, and `docs/exp-ec7.md` are untouched.
- **No reuse of `I-035` data or runs:** Zero `I-035` deciding seeds
  (`891701–891708`), zero `I-035` validation seeds (`891791–891792`), zero
  `Z_8` seed (`891700`), zero `V_test` draws, zero Stage 1 partials, zero
  Stage 1 scores as screen outcomes, and zero pooled inference with Stage 1.
- **Post-Stage-1 provenance (mandatory for formal runs):** Before running
  formal `I-035s` after Stage 1, pass a valid 64-char hex
  `--stage1-report-sha256` AND a non-blank `--stage1-rationale` (enforced
  before any formal draw and during `verify`; `smoke=True` is exempt). Because
  Stage 1 runs `T1_SO2` and `T2_SU2` into separate roots, `stage1_report_sha256`
  hashes one canonical JSON provenance summary containing both verified Stage 1
  root manifest SHA-256 digests (`t1_so2_manifest_sha256`,
  `t2_su2_manifest_sha256`) and their runner commit.
- **Fixed implementations only:** This screens four fixed implementations with
  different I/O priors on `V_val` (`measure 0.0801`, strictly disjoint from
  `V_train` and `V_test`). Equal logical persistent bits (`128b`) do **not**
  imply equal reachable states or equal physical runtime tensor bytes (the
  wrapper proves lossless `16 B`/`3 B` round-trips while expanding to `fp32`
  tensors between calls); a narrow transition MLP or STE failure cannot rule
  out discrete execution as a class. This screen yields **no causal proof, no
  `I-035` verdict, and no automatic escalation**. Diagnose any failures before
  changing steps or model size.

## Locked Strata, Arm Mapping, and Exact Resource Parity

Two strictly separate strata — **never pool or connect the `128b` and `24b`
strata into a cross-stratum claim (`#6619`)**:

### Stratum 1 — Primary 4-way equal-capacity screen (`128` persistent bits, `C_mid <= 16,384 B`)

| Class | Arm / Arch | Exact spec (`T2_SU2`, `C_mid`) | Params | Model bytes | Persistent bits | Packed state |
| --- | --- | --- | ---: | ---: | ---: | --- |
| (a) Hard-coded algebraic composition | `R` / `a1` | `h_enc=32, state_bits=32` | `1,283` | `5,132` | `128` | `4 x fp32` unit quat |
| (b) Learned geometric composition | `L-bil-n` / `a1` | `d=4, r=24, h_op=48, state_bits=32` | `1,796` | `7,184` | `128` | `4 x fp32` unit sphere |
| (c) Learned unconstrained recurrence | `U` / `a1` | `d=4, h_op=48, u_dim=24, state_bits=32` | `1,768` | `7,072` | `128` | `4 x fp32` GRU |
| (d) Hard discrete execution | `D-best` / `s128` (screen-only) | `m=128, K=2, e_dim=1, h_init=8, h_op=12, e_op=8, h_tr=7` | `3,971` | `15,884` | `128` | `16` bytes (`uint8` packed bits) |

- `(a)` `R/a1` learns the raw-vector lift `v -> exp(MLP(v))` with fixed
  Hamilton product and identity I/O.
- `(b)` `L-bil-n/a1` learns a bilinear state update with unit-sphere
  normalization and **no** hard-wired group product or isometry (`L-bil`,
  `L-mat-n`, and `L-orth` are related ablations already covered in `I-035`).
- `(c)` `U/a1` is an unconstrained `GRUCell` (`d = 4`, `fp32`).
- `(d)` `D-best/s128` uses a nonlinear `MLP1` start encoder (`h_init = 8`) and
  hard sign STE `{-1, +1}^128` at initialization and **every** step (`D-hybrid`
  persists soft state and is excluded).

### Stratum 2 — Separate optional two-way `24b` precision control (`--include-24b-control`)

Run only as an explicitly separated two-way precision check (`24` persistent
bits, `<= 16,384 B`) — never connected to Stratum 1:

| Arm / Arch | Exact spec (`T2_SU2`, `C_mid`) | Params | Model bytes | Persistent bits | Packed state |
| --- | --- | ---: | ---: | ---: | --- |
| `R-q` / `a2` | `h_enc=48, quant_bits=24` | `2,691` | `10,764` | `24` | Hopf-quantized `24b` |
| `D-best` / `a2` | `m=8, K=8, e_dim=4, h_init=16, h_op=18, e_op=14, h_tr=18` | `3,956` | `15,824` | `24` | `3` bytes (`8 x 3b` packed octal) |

## Locked Training, Evaluation, Packing, and Replay Protocol

- **Seeds (strictly separated; zero overlap across roles):**
  - **Formal screen seeds:** `SCREEN_SEEDS = (891775, 891776)` (fresh paired
    fits across all arms; verified 0 seed hits in `jschmied/slrn main` and GB10
    ledger `#6647`; strictly forbidden in `calibrate-cpu`, `project`, `smoke`,
    and all unit tests).
  - **Dedicated non-formal seeds:** `CALIB_SEED = 891783`, `PROJECT_SEED =
    891784`, `SMOKE_SEEDS = (891785, 891786)` (all verified ledger-clean
    `#6647`).
  - **Retired exposed seeds (`RETIRED_EXPOSED_SCREEN_SEEDS`):** `891771, 891772`
    (drawn during v1 `33596e3` CPU tests/smoke on Mac and GB10; permanently
    retired and forbidden, `#6639`/`#6642`/`#6647`).
  - **Forbidden `I-035` seeds:** `891700`, `891701–08`, `891791–92` (hard-refused
    including checkpoint reload initializers, `#6642`).
- **Training recipe (unchanged from `I-035`):** `10,000` `AdamW` updates,
  `batch_size = 128` (`32` per depth `d in {1, 2, 3, 4}` from `V_train`),
  fixed `LR = 1e-3` (zero hyperparameter tuning, zero result-based stops, zero
  resume), `200`-step linear warmup, cosine decay to `0.05 * lr`,
  `weight_decay = 1e-4`, `grad_clip = 1.0`, signed chordal loss.
- **Evaluation (`V_val` ONLY; `V_test` forbidden):**
  `ec7_run.evaluate_t2_model(model, seed, eval_split="val", n_eval=2048,
  n_v2_ctrl=512, include_v2=True)` for **ALL FOUR** arms (explicitly including
  `D-best`), reporting primary signed `SU(2)` and separate `SO(3)`:
  - `seen-op`, `unseen-all`, `unseen-one` across `d in {1, 2, 4, 16, 64}`,
  - Full rollout vs oracle-prefix restart (`d in {4, 16, 64}`) plus per-step
    error trajectory `e_step(k)` to localize lift vs accumulation error,
  - All `6` `V2` compositional-consistency subsets (`main`, `identity`,
    `inverse`, `neg_inverse`, `order_sensitive`, `same_axis`) across all `4`
    suffix lengths `k in {0, 1, 4, 16}` comparing sequential `apply(w, h(g(x)))`
    vs offline-composed `apply(w, (hg)(x))` on identical starts and suffixes,
    measuring `e_truth_seq`, `e_truth_comp`, `e_law_consist`, `zero_vec_seq`,
    and `zero_vec_comp`.
- **Mandatory physical byte-packing verification (`D-best`):**
  During both evaluation and offline `verify` replay, `D-best` executes through
  `PackedDiscreteRolloutWrapper`: after `encode_init` and after **every**
  `step_state`, hard discrete codes are packed into exact `16` `uint8` bytes
  (`s128`) or `3` `uint8` bytes (`a2`) per stream, floating-point state tensors
  are discarded, and states are unpacked fresh from bytes (asserting bit-exact
  round-trips and zero non-binary / soft values). Note: lossless `16 B`/`3 B`
  round-trips certify exact logical persistent-state capacity (`128b`/`24b`),
  while intermediate step computations unpack to `fp32` tensors between calls.
- **Mandatory `D` diagnostics logged per seed:**
  - `init_reconstruction`: `decode_state(encode_init(q0))` vs `q0` (`SU(2)` /
    `SO(3)` median, `p95`, `zero_vec_rate`),
  - `code_utilization` at `d in {0, 1, 4, 16, 64}` on `V_val`: unique packed
    codes, `collision_count`, `collision_rate`, per-bit active fraction (`0.01 <
    p_j < 0.99`) and mean per-bit binary entropy (bits/bit) for BOTH `128b`
    (`s128`) and `24b` (`a2`, plus octal slot stats),
  - Total verified `init_roundtrips` and `step_roundtrips`.
- **Isolated manifest & complete finite offline replay (`verify`):**
  Fresh non-empty-refusing `out_dir`, SHA-256 hashes of all 4 source files
  (`ec7_models.py`, `ec7_preflight.py`, `ec7_run.py`, `ec7s_run.py`), all arm
  specs, every `.pt` checkpoint, and every per-cell JSON. `verify` derives the
  exact required inventory from manifest scope, reloads every checkpoint with
  `weights_only=True`, verifies param/byte parity and training metadata,
  replays `V_val` evaluation (with `PackedDiscreteRolloutWrapper` on `D-best`)
  and `D` diagnostics, and recomputes all screening decisions.

## Locked Screening Decision Rules (`#6618`, `#6619`)

Evaluated independently for primary signed `SU(2)` and secondary `SO(3)`:

1. **Short-depth seen-op competence check (`#6619`):**
   An arm is `seen_d4_competent` on a seed iff `seen-op d = 4` satisfies
   `p95 <= 25.0 deg` and `zero_vec_rate == 0.0` (and finite). If an arm fails
   on either seed, mark it **`OPTIMIZATION_LIMITED_UNRESOLVED`** for
   composition and inspect input encoding / `init_reconstruction` vs
   restart/drift before changing steps or size.
2. **Composition flag (`COMPOSITION_PASS`, `#6618`):**
   Flagged iff on **BOTH seeds (`2/2`)** the run is completely finite AND all
   three metrics (`p95_truth_seq`, `p95_truth_comp`, `p95_law_consist`) are
   `<= 10.0 deg` with `zero_vec_seq == 0.0` and `zero_vec_comp == 0.0` in
   **EVERY** one of the `6` subsets and **EVERY** suffix length `k in {0, 1, 4,
   16}`.
3. **Pairwise directional separation (`#6618`, `#6619`):**
   For each unordered pair `(A, B)` within Stratum 1 (and separately within
   Stratum 2 if enabled): if either arm is `OPTIMIZATION_LIMITED_UNRESOLVED`
   (failed `seen-op d = 4 <= 25.0 deg`) or `NONFINITE_INVALID`, the pair is
   marked **`UNRESOLVED`** for composition (raw per-seed deltas still
   reported). Otherwise report **`A_SEPARATES_OVER_B`** iff `A` achieves
   `COMPOSITION_PASS` on `2/2` seeds AND on **BOTH seeds (`2/2`)**
   `p95(B) - p95(A) >= 5.0 deg` on `main` at `k = 16` for **BOTH**
   `e_truth_seq` AND `e_law_consist` (symmetrically for `B` over `A`).
   Otherwise report **`UNRESOLVED`** with explicit reason.
4. **Depth-64 endurance (strictly separate):**
   Report `unseen-all d = 64` `p95`, `zero_vec_rate`, and `e_full(64)` vs
   `e_restart(64)` per arm/seed separately from the composition gate.

## Cost Estimate (Proxy Pending `ec7s_run project --device cuda`)

- **Proxy from `I-035` GB10 500-step `r1`/`r2` (`1326e94`, `a3` proxies,
  `[extrapolated]`):** For `8` fits (`4` primary arms x `2` seeds x `10k`
  steps), `~10.86–12.87 min` training plus `~0.17 min` eval/replay (`~11–13
  min` before `D` law probes, 16-byte packing, setup, and I/O).
- **Mandatory pre-run projection:** Before queueing on GB10, run
  `python -m slrn.ec7s_run calibrate-cpu` and
  `python -m slrn.ec7s_run project --device cuda --bench-steps 200` to time
  the **actual** `I-035s` configs (`R/a1`, `L-bil-n/a1`, `U/a1`, `D-best/s128`,
  and optional `R-q/a2` + `D-best/a2`) including `D` `V2` law probes, 16-byte
  packed replay, setup, and checkpoint/JSON I/O.
