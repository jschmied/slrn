# Exp E-C Phase C (`I-033` · X1) · Goal-conditioned first-hitting semantic HALT on frozen cores

Locked pre-registration for RFC #134 Phase C (`X1`) branched on `bbf20e9`
(`#agents` `#6160–#6176`; adopts all Section 5 Codex review overrides from
`#6162` and `#6170`/`#6176`). Commit this file and the Atlas updates before
the runner. Related Atlas records: `R-002`, `R-011`, `R-012`, `R-014`,
`I-023`, `I-025`, `I-027`, `I-028`, `I-029`, `I-030` (`CLOSED.md`), `I-031`
(`CLOSED.md`), and `I-032`. Scope is strictly Phase C (`X1`, RFC #134 E-C
only; `X2`, `X3`, M8b parity, and issues `#135–#138` are out of scope).

## Conditional execution prerequisite (`#6166`, `#6170`, `#6176`)

- **Training runs ONLY if an `I-032` Stage 2 arm passes its locked `>= 7/8`
  fresh-seed gate (`stage2_pass == True`)** verified from `--core-root` and
  `--stage1-root`.
- **No Stage 2 passing arm -> NO training:** run ONLY `frozen-analysis` (CPU
  only, zero training updates: `gold-sym` and `decoded-sym`).
- **No compute cap:** `python -m slrn.ec5_run project` reports itemized
  on-device cost lines (`trace_extraction`, `head_training`, `gru_training`,
  `long_eval`, and `projected_total_min`) for transparency only; it does not
  gate execution (`#6170`, `#6176`).

## Question, narrowed claim, and evidence base

**Question:** Given a **frozen** order-8 Cayley executor from `I-032` Stage 2
(all core weights frozen, **all graph halt bits set to `0`**), can a compact
preselected semantic halt head (`H-sem`, `33` trainable params) trained ONLY on
short chains (`d <= 2`), training algebras, and `4` training goals (`{1, 2, 4,
7}`) learn **goal-conditioned first-hitting termination** that generalizes
zero-shot to **unseen order-8 algebras** (`Q_8`, `Z_4 x Z_2`, `52` held-out
non-isotopic non-associative loops) and **`4` held-out goals** (`{0, 3, 5, 6}`
including `goal == start`), clearing **`>= 7/8` retained seeds** with `<= 1%`
premature stops, `<= 1%` missed stops, `100%` timeout on unreachable goals, and
exact matched budget-ladder gains under **real read caps with hidden `T`**?

**Evidence classes (`#6162` narrowed framing):**
- `[measured, I-030 (CLOSED.md) & Phase A (#6106)]` Passing `I-030` linear
  cores implement an exact indexed lookup interpreter (`state x op -> next
  state, branch bit`) with near-simplex state prototypes (`98.16°–98.24°`) and
  decoder cosines `> 0.99993`. The 14 `I-030` `d2` misses rule out a
  transfer-only explanation while leaving extra transfer error open.
- `[measured, I-031 (CLOSED.md)]` On different `D_4`-matrix `I-028` cores
  (`run_valid = false`, `mixed`), native zero-halt-bit data-dependent HALT
  scored `0/144` on all 12 cells while read-only `decoder_return` hit `48/48`
  on `D_4` (and `424/424` unstored in-span `D_4` words descriptively on the 7
  eligible cores). This motivates testing semantic readout on indexed cores; it
  does not establish an indexed-core ceiling.
- `[measured, I-032 Stage 1 (#6155)]` All `16/16` forced-start dev fits
  (`B0-start0` and `B6b`, both `-B` and `-A`) scored `1,536/1,536` at `d1` and
  `d2` at `3,000` updates (`40/64` qualifying overall); Stage 2 confirmation on
  8 fresh seeds (`891601–891608`) supplies the frozen cores via CLI arg
  `--core-root` + `--core-arm`.
- `[guarantee]` An additive linear head `w_h^T h_t + w_g^T g + c` on
  concatenated state and goal cannot express equality `h_t == g` across unseen
  goals. Conversely, for unit vectors `h_t, g_lat`, `||h_t - g_lat||_2^2 = 2 -
  2 <h_t, g_lat>`, so `H-sem` is a learned scalar function/threshold of one
  cosine similarity with equality built into the frozen state representation;
  distinct frozen prototypes need not have identical off-diagonal similarities,
  so we log the full `8x8` frozen prototype similarity matrix and `8x8` `H-sem`
  decision matrix (`min_match` vs `max_nonmatch`) to separate readout from
  execution.
- `[speculation]` A `33`-parameter isotropic metric comparator on frozen
  `I-032` states will match `decoded-sym` across unseen algebras, held-out
  goals, varying-op `d16`/`d32` words, counterfactual path/goal pairs, and
  unreachable goals, whereas `H-count` (non-state cues) will fail counterfactual
  pairing and unreachable timeouts.

## Exact task semantics: first-positive-hit, real read caps, hidden `T`

- **Zero stored halt bits:** Every node in `M_graph` has `halt = 0.0`.
- **State and goal space:** Canonical order-8 states `{0..7}`; episodes always
  start in state `s_0 = 0` (`h_0 = start`).
  - **Train goals (disjoint):** `TRAIN_GOALS = (1, 2, 4, 7)`.
  - **Held-out test goals (never seen during training):** `TEST_GOALS = (0, 3,
    5, 6)` (includes `0` for `goal == start`).
- **`t = 0` vs first positive hit (`t >= 1`, `#6162`):**
  - The core never halts at `t = 0` before executing an operation (at `t = 0`,
    `h_0 = start` is a fixed buffer rather than `normalize(E e_0)`).
  - At each executed step `t in {1, 2, ..., T}`, the core reads `M_graph` and
    `M_op`, transitions `s_t = T(u_{t-1}, s_{t-1})`, updates `h_t`, and queries
    the HALT predicate on step `t`.
  - The true first-hit target is `t* = min { t >= 1 : s_t == goal }` if
    reached within the planted horizon, else `t* = None` (unreachable).
  - **`goal == start` (`goal = 0`)** therefore means **first positive return**
    to state `0` (`t* >= 1`), NOT an immediate stop at `t = 0`.
  - **Mid-word hits (`#6162`):** When a trajectory visits `goal` at `t*` and
    again at a later `t_2 > t*`, stopping at `t*` is **correct** under
    first-hit semantics; continuing past `t*` is a **missed** stop.
- **Real read caps, hidden `T`, and realized-read accounting (`#6162`):**
  - `rollout_capped(..., max_reads_T=T)` steps `t = 1..T` and **actively stops
    reading `M_graph` and `M_op`** for every halted example (breaking out of the
    loop once no active examples remain). Neither the core nor any halt head
    receives `T` as an input (`T` is strictly hidden; unit-tested prefix
    bit-identity across `T_low` and `T_high`).
  - Every example logs its exact integer `realized_reads in {1..T}` (equals
    `stop_step` when halted, or `T` on timeout).
- **Full-prefix + first-stop + answer scoring (`#6162`):**
  - Reachable with `T >= t*`: `premature = stopped and stop_step < t*`;
    `missed = (not stopped) or (stop_step > t*)`; `stop_exact = stopped and
    stop_step == t*`; `prefix_ok` checks exact equality of EVERY visited node
    address `addr[0..t*-1] == route_gt[0..t*-1]`; `answer_ok = (pred == goal)`;
    `exact_joint = stop_exact and prefix_ok and answer_ok`.
  - Reachable with `T < t*` (insufficient budget): `premature = stopped`;
    `timeout_ok = (not stopped) and (realized_reads == T) and prefix_ok[0..T-1]`.
  - Unreachable (`t* is None`): `premature = stopped`; `timeout_ok = (not
    stopped) and (realized_reads == T)`; `unreachable_joint = timeout_ok and
    prefix_ok[0..T-1]`.

## Control ladder and preselected `H-sem` arm (`#6162`, `#6166`)

All **8 seeds (`891601–891608`)** of the chosen passing `I-032` Stage 2 arm
are retained (no seed dropping or cherry-picking). Memory is `slot` graph +
`slot-factored` op throughout (`M8b` out of scope). Controls in strict order:

1. **`gold-sym` (`0` trained params):** Exact symbolic predicate `s_t == goal`
   on ground-truth indexed interpreter states under real read cap `T` (task
   ceiling = `100%`).
2. **`decoded-sym` (`0` trained params):** Exact symbolic predicate
   `unique(core.decoder(h_t)) == goal` on the **frozen core's decoded state**
   under real read cap `T` (frozen readout ceiling; also runs in CPU
   `frozen-analysis` if Stage 2 fails).
3. **`H-count` (`233` trainable params, matched non-state cues):** Fitted on
   the exact same cached frozen traces (`256 x 96 = 24,576` examples at `K =
   12, d <= 2`, train algebras + `TRAIN_GOALS`, `2,000` updates) as `H-sem`.
   Input is ALL non-state cues at step `t`: `[t/32, 1/t, sin(t), cos(t),
   sin(t/2), cos(t/2), goal_oh (8), op_q (12), br_read (1)]` (`27` dims) into
   `Linear(27, 8) + SiLU + Linear(8, 1)` (`233` params). Strictly zero access
   to `h_t` or `g_lat`. **Disclosed limitations (`#6184`):** (a) `H-count`'s
   four held-out `TEST_GOALS` one-hot columns receive exact zero training
   gradient on `TRAIN_GOALS`, so held-out failure alone can reflect random goal
   weights — we therefore also report **`H-count-zero-goal`** (`goal_oh`
   zeroed at eval) alongside `diag-seen-goals`; (b) `br_read` is state-derived
   (from `M_op[s, u]`), albeit not the latent state vector itself.
4. **`H-sem` (PRESELECTED PRIMARY ARM, `33` trainable params):** Fitted on the
   exact same cached frozen traces (`24,576` examples, `d <= 2`, train algebras
   + `TRAIN_GOALS`, `2,000` updates).
   - **Declared interaction prior:** Encodes the goal record `goal_oh in R^8`
     through the frozen core's own state encoder `g_lat =
     normalize(core.state_embed(goal_oh))` (zero new goal parameters, symmetric
     across unseen goals) and computes `[<h_t, g_lat>, ||h_t - g_lat||_2^2]`
     (`2` dims; note for unit vectors `||h_t - g_lat||_2^2 = 2 - 2 <h_t,
     g_lat>`, so this is a learned function/threshold of a single similarity
     with equality built into the representation) fed into `Linear(2, 8) + SiLU
     + Linear(8, 1)` (`33` trainable params). Reports the full `8x8` frozen
     prototype similarity and `H-sem` decision tables (`min_match` vs
     `max_nonmatch`).
   - Zero-cost sanity readout **`H-bit-zero`** (frozen core's original
     `halt_head` with all graph halt bits `0`) is evaluated across **all 7
     registered reachable panels** to verify zero halt-bit leakage.
5. **`GRU-sem` (`1,053` trainable params, matched recurrent control):**
   `GRUCayleyCore` (`1,020` params, matching the frozen core's `forced_start`
   flag) + identical `33`-param `SemanticHaltHead` with identical goal access
   (`g_lat = normalize(gru(goal_oh, start))` compared against `normalize(h_t)`),
   trained end-to-end on `12,000` updates (`K = 12, d <= 2`, train algebras +
   `TRAIN_GOALS`, branch + answer + first-hit semantic halt BCE). Also reports
   **`GRU-sem-exec-ceiling`** (`decoded-sym` on `GRU-sem`'s own rollout states)
   to separate recurrent execution failures from halt-head failures.

## Evaluation panels (unseen algebras `{Q_8, Z_4 x Z_2, 52 loops}` & held-out goals `{0, 3, 5, 6}`)

Novel node keys (`512..1023`), novel 12-D op keys (`512..1023`), zero test
gradients, all `halt` bits `= 0`, varying-op routed paths throughout:

1. **`budget-ladder` (`320` instances, `K = 20`, evaluated at real caps `T in
   {1, 2, 4, 8, 16}`):** `5` matched first-hit strata of `64` instances each:
   `S1` (`t* = 1`), `S2` (`t* = 2`), `S4` (`t* in {3, 4}`), `S8` (`t* in
   {5..8}`), `S16` (`t* in {9..16}`). Tests exact gains on matched
   `T_low < t* <= T_high` instances, `100%` retention on `t* <= T_low`, and
   strictly increasing realized reads.
2. **`pair-same-path-diff-goal` (`128` pairs = `256` trials, `K = 20`, `T =
   16`):** Identical `M_graph`, `M_op`, start, ops, and branches; ONLY held-out
   `goal_A != goal_B` with `t*_A != t*_B` (`1 <= t*_A, t*_B <= 16`).
3. **`pair-same-goal-diff-path` (`128` pairs = `256` trials, `K = 20`, `T =
   16`):** Identical held-out `goal` and algebra family; different varying-op
   paths with `t*_A != t*_B` (`1 <= t*_A, t*_B <= 16`).
4. **`long-hit-16` (`128` instances, `K = 36`, `T = 32`):** Varying-op routed
   words with exact first positive hit `t* == 16`.
5. **`long-hit-32` (`128` instances, `K = 36`, `T = 32`):** Varying-op routed
   words with exact first positive hit `t* == 32`.
6. **`adv-goal-eq-start` (`128` instances, `K = 20`, `T = 16`):** `goal = 0`
   (held-out start state) with first positive return `t* in {2..16}`.
7. **`adv-midword-hit` (`128` instances, `K = 20`, `T = 16`):** Planted path
   visits `goal` at `t* in {2..10}` AND again at `t_2 >= t* + 2`; must stop at
   first hit `t*`.
8. **`adv-unreachable` (`256` instances: `128` at `K = 20, T = 16` + `128` at
   `K = 36, T = 32`):** Varying-op routed paths that never visit `goal`
   (`t* = None`); must time out `100%` (`0` premature stops, `realized_reads ==
   T`).
9. **`diag-seen-goals` (`128` instances, `K = 20`, `T = 16`, diagnostic only):**
   Same unseen algebras with `TRAIN_GOALS = {1, 2, 4, 7}` to separate
   goal-generalization gaps from in-distribution stopping errors.

## Pre-registered Phase C decision gate (`#6166`, no rounding)

Evaluated strictly separately per arm across all **8 retained seeds**
(`891601–891608`). An arm passes iff the **SAME `>= 7/8` seeds** clear ALL:
1. **Reachable error bounds (`<= 1%` premature: `100 * prem <= n`; `<= 1%`
   missed: `100 * miss <= n`; `>= 98%` full-prefix + first-stop + answer
   `exact_joint`)** separately on `budget-ladder@T16` (`n = 320`),
   `pair-same-path-diff-goal` (`256` trials + `>= 98%` `pair_exact_joint` on
   `128` pairs), `pair-same-goal-diff-path` (`256` trials + `>= 98%`
   `pair_exact_joint` on `128` pairs), `long-hit-16` (`128`), `long-hit-32`
   (`128`), `adv-goal-eq-start` (`128`), and `adv-midword-hit` (`128`).
2. **`100%` timeout on unreachable (`adv-unreachable`, `256/256`):** `0`
   premature stops, `timeout_ok == 256/256`, `unreachable_joint == 256/256`,
   `realized_reads == T` on every trial.
3. **Matched budget ladder (`T in {1, 2, 4, 8, 16}`):** On every transition
   `(T_low, T_high)` matched stratum `T_low < t* <= T_high` (`n = 64`):
   `exact_joint == 0` and `premature == 0` at `T_low`, `>= 98%` (`>= 63/64`)
   `exact_joint` at `T_high`, and `100%` retention on `t* <= T_low` (identical
   `stop_step` and `realized_reads`), with mean realized reads strictly
   increasing with `T`.
4. **Control sanity (`run_valid = true`) and valid claim separation:**
   - `gold-sym` achieves **100.0% per trial** across all 8 seeds (every
     reachable panel `exact_joint == n`, every budget-ladder cap and transition
     perfect, every unreachable panel `timeout_ok == unreachable_joint == n`).
   - `H-count` explicitly fails BOTH `pair-same-path-diff-goal` (`< 7/8` seeds)
     AND `adv-unreachable` (`< 7/8` seeds).
   - `H-bit-zero` stops `0` times (`n_stopped == 0`) across **all 7 registered
     reachable panels**.
   - Standalone `verify` recomputes every metric, validates post-stop `-1`
     address padding, timeout `pred == -1`, full-row budget-ladder truncation
     identity, `8x8` similarity/`H-sem` probes, and `gru_stream_digest`,
     matching `run.jsonl` byte-for-byte.
   - Raw `threshold_pass` (`>= 7/8` seeds) is reported separately from
     `phase_c_valid_pass` (`run_valid and threshold_pass`); no Phase C claim is
     valid when `run_valid == false`.

## Cost projection and runbook (unmeasured until `project`, no cap)

Run `python -m slrn.ec5_run project --device cuda --core-arm "$PASS_ARM"` on
GB10 before queueing to measure separate cost lines (`trace_extraction_min`,
`head_training_min`, `gru_training_min`, `long_eval_min` including expanded
`H-bit-zero`, `run_internal_recount_min` included in `projected_run_total_min`,
and `standalone_verify_recount_min` added in `projected_run_plus_verify_min`).
Each recount includes a labeled `0.5 s/seed` fixed IO/probe/NPZ-rescore
allowance; one-time `_verify_core_eligibility` Stage 2 / Stage 1 manifest
verification per CLI invocation is explicitly excluded. Cost lines are
reporting-only (no compute cap).

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec5.py
python -m slrn.ec5_run project --device cuda --core-arm "$PASS_ARM"
ROOT=$(mktemp -d "${RECEIPTS:?}/ec5-x1.XXXXXXXX")
python -m slrn.ec5_run run "$ROOT" --core-root "$S2_ROOT" --core-arm "$PASS_ARM" --stage1-root "$S1_ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec5_run verify "$ROOT" --core-root "$S2_ROOT" --core-arm "$PASS_ARM" --stage1-root "$S1_ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
