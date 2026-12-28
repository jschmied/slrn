# Exp E-C Phase B (`I-032`) · E-B convergence recipe transfer to the `I-030` core

Locked pre-registration for RFC #134 Phase B on `6985b61` (`#agents` `#6096`,
`#6106–#6115`, `#6119–#6120`; `#6112` is the final superseding eight-arm lock).
Commit this file and the Atlas updates before the runner. Related Atlas
records: `R-002`, `R-011`, `R-012`, `R-014`, `I-023`, `I-025`, `I-027`,
`I-028`, `I-029`, `I-030` (`CLOSED.md`), and `I-031` (`CLOSED.md`). Scope is
strictly RFC #134 (`E-C` only; issues `#135–#138` stay closed; Phase C semantic
HALT and Phase D are out of scope).

## Question, evidence base, and material difference from closed `I-030`

Can architectural start/recurrence isolation, selector-init priors, or the
combined `I-029` (E-B) convergence recipe raise training convergence and frozen
zero-gradient unseen-algebra transfer of the `324`-parameter `I-030`
`ProgrammableCayleyCore` (`220` params when `query_proj` is removed) from `1/4`
privileged / `0/4` answer-only (`I-030`) to **`>= 7/8` fresh seeds**
simultaneously clearing `>= 99%` on fresh `d1/2` and `>= 95%` at every depth
`d1–8` on `D_4` bridge swaps, unseen `Q_8`, `Z_4 x Z_2`, held-out
non-associative loops, and counterfactual answer + route swaps?

**Evidence classes:**
- `[measured, I-030 (CLOSED.md)]` `I-030` missed the `>= 3/4` seed gate (`0/4`
  arms passed under dual `m8b`): `cayley-B` `1/4` (`891501`), `group-only-B`
  `1/4` (`891501`), `cayley-A` `0/4`, `gru-cayley-B` `0/4`. Both converging
  `891501` fits reached `100.0%` (`0` errors) across `d1–8` on all 8 gate
  panels (including unseen `Q_8`, `Z_4 x Z_2`, and `100%` on the sampled `d1–8`
  panel covering `52` loops overall even for `group-only-B`). All 5 memory
  stores matched on joint and pair-joint counts and gate outcomes (one
  single-side answer-only diff on `891503-cayley-B` `d5` side A: `32/96` vs
  `31/96`), while `slot-factored` (`2,688 B`, `0.0 ms` op build) was smaller
  and ~200x faster to evaluate than 64-record `m8b` (`3,456 B`, `625.27 s/cell`
  on GB10).
- `[measured, post-hoc I-030 diagnostics and Phase A (#6071, #6090–#6095, #6106)]`
  Kept strictly separate from the failed `I-030` gate:
  - Frozen `d1/2` replay (`#6071`): all 14 failing fits already scored
    `241–952/1,536` on replayed `d2` (`239–988` fresh; `12/14` also missed
    `95%` on `d1`), ruling out a transfer-only explanation without excluding an
    additional transfer deficit.
  - CPU early-step reconstruction matching GB10 to `< 2.4e-7` loss
    (`#6090–#6095`): on `9/12` B-type fits, `argmax(Q start + b)` never
    selected slot `0` during passes `1–1,001` (cycling across the 7 nonzero
    slots) and plateaued at the theoretical `4/7` wrong-slot branch-BCE optimum
    (`0.68291` theoretical, `0.68473` observed; `56.97%` branch acc;
    `branch_head.weight[0,0] ≈ -0.572` vs `2 ln(3/4) ≈ -0.5754`).
  - Phase A frozen analysis of all 16 checkpoints (`#6106`, SHA-256
    `ce9789e0e3904a7ceb40c2f910b751e39acdabf969ceda18f28b429fb99da51a`): at
    initialization all 16/16 models picked a nonzero first slot; at final all
    10 failed linear fits retained 8 distinct state embeddings (`min angle >=
    26.04°`), selected a wrong start (slot 0 trailing by `>= 8.16`), decoded
    `0/8` canonical state IDs, and made branch errors (`16/16` inverted on all
    6 failed privileged linear fits). Across all 14 failures, `12/14` used `< 8`
    recurrent slots and `14/14` had `min_top2_gap < 0.01` vs `>= 1.843` and
    `4.811` for the two passers. Both passers implement the exact indexed
    transition and stored-bit interpreter conditional on exact retrieval, with
    near-simplex normalized `E` columns (`98.156°–98.241°`), decoder prototype
    cosines `> 0.99993`, and nearest-prototype agreement on all 8 recurrent
    states (selecting `0` vs `4` on the distinct fixed `start` vector). `GRU
    891504` got the first read right (`Start = 0`, `D = 8/8` one-read) yet
    decoded only `24/64` ordered two-read histories (`988/1,536` fresh `d2`),
    showing early local loss is not a sufficient proxy for task success.
- `[measured, I-029]` On baked-action `D_4` answer-only routing (`R-002`,
  `R-014`), combined selector controls (`positive` + `balance` + `anneal`)
  raised convergence from `2/8` (scalar) and `0/8` (MLP) to `8/8` on both
  families (`scalar positive` alone `8/8`, `mlp positive` `3/8`, `balance`
  `5/8` / `1/8`, `anneal` `1/8` / `2/8`).
- `[measured, I-027, I-028, I-031]` `I-027` bounded classical executors on
  baked `D_4` (`0/80`); `I-028` passed zero-gradient `D_4` swaps (`4/4`
  `prog-B`, `3/4` `prog-A`, `0/4` `weights-baked`); `I-031` (`run_valid=false`,
  `mixed`) descriptively showed `K_op=2` in-span `D_4` composition on frozen
  `I-028` cores and `0/144` native zero-halt-bit HALT (deferred to Phase C).
- `[guarantee]` Every training episode begins at true state `0` (`h_0 = start`),
  while every Cayley table is a Latin square with uniformly permuted rows `u`,
  so the post-hop-0 state `s_1 = T(u_0, 0)` is exact uniform over `{0..7}`.
  Balancing hop-0 `z_0 = Q start + b` toward uniform would push `start` away
  from slot `0`; occupancy balancing must therefore act on hop-1 logits `z_1`.
- `[speculation]` Isolating start selection from recurrent selection (via the
  architectural `2x2` and 3-way init split) and transferring `I-029`'s combined
  recipe (`B4`) will identify what lifts `I-030` convergence to `>= 7/8` fresh
  seeds while preserving `>= 95%` frozen zero-gradient transfer across `d1–8`.

**Material difference from closed `I-030`:** `I-030` trained unmodified
`ProgrammableCayleyCore` without selector/start interventions and spent 74% of
GB10 time on 64-record `m8b` eval builds. `I-032` tests targeted Phase-A-driven
architectural and initialization interventions plus the E-B combo strictly on
`slot-factored` memory (deferring `m8b` to a defined post-pass parity check),
screens cheaply on disjoint `d1/2` batches with exact `12k` schedule
preservation, and confirms on `8` fresh seeds under a stricter `>= 7/8` gate.

## Locked memory contract, supervision honesty, and eight-arm grid (`#6112`)

### Memory Contract
- **Training, Stage 1 screen, and Stage 2 confirmation use `slot` graph memory
  + `slot-factored` op memory ONLY** (`M_graph = slot`, `M_op = slot-factored`,
  `2,688 B` op bank), **including Stage 2 `wrong-table-same-branch` controls**
  (covering `unseen-Q8` `K = 16, d1–8` and **both sides** of `cf-algebra-route`
  `K = 16, d3–8`).
- **No `m8b` builds in Stage 1 or Stage 2.** Certified 64-record dual `m8b`
  runs **only in Stage 2b** (conditional post-pass parity check on arms that
  first clear the Stage 2 `>= 7/8` gate).
- Exact `indexed` and `obs-indexed` (`456 B`) controls run on every Stage 2
  panel (`100%` sanity check required).

### Supervision Regimes (Trained, Reported, and Gated Strictly Separately)
Every locked arm runs in BOTH `-B` and `-A` variants (exact `I-030` `K = 12`,
mixed `d in {1, 2}`, batch `96`, `50%` train groups `{D_4, Z_8, Z_2^3}`
excluding `I-028` `D_4` test tables + `50%` `130` train non-associative loops,
per-example random balanced 4/4 `branch_map`):
- **`-B` (privileged local + final answer):** Exact `I-030` `cayley-B`
  objective (`slrn/ec2.py:909–933`): masked `branch_bce` + `halt_bce` from step
  `0` plus final `slrn.e1.objective` from `step >= schedule_steps // 5`
  (`2400`).
- **`-A` (answer-only / answer + auxiliary):** Exact `I-030` `cayley-A`
  `slrn.e1.objective` (expected answer CE + `0.001` ponder cost; zero local
  branch/halt targets, zero external state labels). On `B4-A`, the hop-1
  occupancy KL auxiliary is explicitly labeled **"answer plus hop-1 occupancy
  auxiliary"** (separate from strict answer-only), and task loss and auxiliary
  loss are logged separately in every trace row.
- **No external state-label term appears in any arm.** A state-label term is
  privileged state supervision and is never labeled answer-only.

### Paired Initialization Rule (`#6114`)
Within each seed, **first** construct the `324`-parameter baseline
`ProgrammableCayleyCore()` under the exact seeded RNG (`torch.manual_seed` /
`cuda.manual_seed_all`), and derive EVERY arm from that same seeded state:
- `B6b` (`220` params) copies `state_embed`, `decoder`, `branch_head`, and
  `halt_head` from the seeded `324`p baseline and removes the `104` inactive
  `query_proj` parameters, so skipping `query_proj`'s RNG draws cannot shift
  the shared weights.
- `decoder`, `branch_head`, and `halt_head` are bit-identical at step `0`
  across all 8 arms of a seed; `state_embed` is bit-identical across `B0`,
  `B0-start0`, `B6r`, `B6b`, and `B1-start`.

### Final Locked Eight Arms (`#6112`, Each in `-B` and `-A` = `16` Arm-Variants)

**Primary contrast — Architectural `2x2` (isolating forced start vs tied
recurrence cleanly):**

| Arm | Params | Exact Specification | Honest Prior / Supervision Label |
| --- | ---: | --- | --- |
| **`B0`** | `324` | Unmodified `I-030` `ProgrammableCayleyCore`: learned `Q, b` at `t = 0` and `t >= 1`. | Baseline (`-B` privileged / `-A` strict answer-only) |
| **`B0-start0`** | `324` | Identical to `B0`, EXCEPT on hop `t = 0` ONLY the executed state slot is architecturally forced to `s_q(0) = e_0`; learned `Q, b` remain active for `t >= 1`. | **Architectural prior (forced first-hop slot `0`)** + `{privileged, strict answer-only}` |
| **`B6r`** | `324` | **Recurrent-only tying:** keeps `B0`'s learned `Q, b` at `t = 0` (`s_q(0) = hard_select(Q start + b, training)`), and ties hops `t >= 1` to normalized encoder prototypes `z_t = 4.0 * (h_t @ H_proto^T)` where `H_proto[i] = normalize(E e_i)` (scale `4.0` matches `c3.CosineHead`; forward `argmax` is scale-invariant for `alpha > 0`). | **Architectural prior (tied recurrent selector `t >= 1`; learned first choice from fixed `start`)** + `{privileged, strict answer-only}` |
| **`B6b`** | `220` | **Tied recurrence + forced first-hop slot `0`:** derived from seeded `324`p baseline before removing `query_proj` (`-104` inactive params). Hop `t = 0` executes forced `s_q(0) = e_0`; hops `t >= 1` execute tied `z_t = 4.0 * (h_t @ H_proto^T)`. | **Architectural prior (tied recurrent selector + forced first-hop slot `0`, `220`p)** + `{privileged, strict answer-only}` |

**Secondary contrast — Three-way initialization split (all `324` params
trainable after init):**

| Arm | Params | Exact Specification | Honest Prior / Supervision Label |
| --- | ---: | --- | --- |
| **`B1-Urand`** | `324` | **Recurrent-only init prior (no start anchor):** compute thin QR `U, R = qr(E)` on the seed's baseline `E` (`12 x 8`), fix deterministic signs `U[:, j] *= +1 if R[j, j] >= 0 else -1` so `diag(R) >= 0`, and set `E = U`, `Q = U^T`, `b = 0`. No start-0 anchor (`Q start + b = U^T start`). | **Architectural prior (init: `8/8` round-trip identity via `U_rand`, no start anchor)** + `{privileged, strict answer-only}` |
| **`B1-both`** | `324` | **Anchored start + recurrent init prior:** form `M = [start, E[:, 1..7]]` (`12 x 8`), compute thin QR `U, R = qr(M)` with the same deterministic positive-diagonal sign rule (`U[:, 0] == start`), and set `E = U`, `Q = U^T`, `b = 0`. Guarantees `Q start + b = e_0` (`margin +1.0`) and `Q h_i + b = e_i` (`margin +1.0`) at step `0`. | **Architectural prior (init: start-0 prior + `8/8` round-trip identity)** + `{privileged, strict answer-only}` |
| **`B1-start`** | `324` | **Start-targeted bias init (not perfectly isolated):** keep the seed's exact baseline `E` and `Q` unchanged; adjust ONLY `b[0] = max_{j != 0}(Q start + b_orig)[j] + 1.0 - (Q start)[0]` (leaving `b[1..7] = b_orig[1..7]`) so slot `0` has exact `+1.0` signed margin on `start`. *Explicitly noted as start-targeted, not perfectly isolated, because `b[0]` is shared with recurrent reads.* | **Architectural prior (init: start-targeted `b[0]` bias `+1.0` margin, shared `b`)** + `{privileged, strict answer-only}` |

**Recipe-transfer check:**

| Arm | Params | Exact Specification | Honest Prior / Supervision Label |
| --- | ---: | --- | --- |
| **`B4`** | `324` | **Combined `I-029` E-B recipe:** `B1-both` init (anchored `U`, `E = U`, `Q = U^T`, `b = 0`) + hop-1 occupancy balancing `+ 1.0 * KL(mean_batch(softmax(z_1)) \|\| uniform_8)` at unit temperature (no validity mask, `z_1 = Q h_1 + b` over all `B = 96` examples) + exact `I-029` geometric temperature annealing `s_q = softmax(z_t / T(i))` with `T(i) = 0.1 ** (i / (schedule_steps // 2 - 1))` for `i < 6000`, followed by unit-temperature hard ST `hard_select(z_t, True)` for `i >= 6000` (unit-tested for exact float parity with `slrn.eb.temperature("combo", i, 12000)`). All other routing choices retain hard-forward ST; primary eval always uses hard `argmax`. | `B4-B`: **Arch init prior (start + recurrent) + occupancy aux + anneal + privileged**. `B4-A`: **Arch init prior (start + recurrent) + answer plus hop-1 occupancy auxiliary + anneal** (explicitly separate from strict answer-only). |

**Deferred arms and explicit attribution loss (`#6110`, `#6112`):**
To keep Stage 1 within the `~1 h` cheap-screen budget while prioritizing Phase
A's architectural `2x2` and 3-way init split, single arms `B2` (occupancy KL
alone — admits wrong permutations, `1/8` MLP in `I-029`), `B3` (anneal alone —
weakest `I-029` single at `1/8` scalar, still soft at `3k`), `B5` (cycle CE
alone — lacks start/decoder constraints), and fully-tied `B6a` (superseded by
stricter recurrent-only `B6r` in the `2x2`) are **deferred**. **Attribution
loss:** Comparing `B4` against `B1-both` isolates `balance + anneal` jointly
and does **not** separate `balance` from `anneal` individually. `GRUCayleyCore`
(`1,020` params) stays a **Stage 2 control only** (`#6107`).

## Stage 1 · Cheap `d1/2` screen (`891501–891504`, `3,000` updates)

Development seeds `891501–891504` x `8` locked arms x `2` variants = **`64`
fits** (`192,000` total updates). Stage 1 is development screening only and
cannot be cited as confirmation.

- **Exact truncation guard (`#6092`):** Separate `run_steps = 3000` from
  `schedule_steps = 12000`. Learning rate `learning_rate(i, 12000)`, `-B`
  answer-loss onset `i >= 2400`, and `B4` annealing `T(i)` (`0..5999`, hard ST
  `6000..11999`) are all anchored strictly to `schedule_steps = 12000`
  (unit-tested bit-identical to the first `run_steps` of a `12,000`-step fit).
- **Fresh disjoint screen batches (`#6108`):** Because steps `12000–12031` of
  `891501–891504` were already exposed in `#6071` and Phase A, Stage 1 evaluates
  on **`32` fresh batches x `96` graphs** (`48 d1 + 48 d2` = `1,536 d1 + 1,536
  d2`, `K = 12`, exact `I-030` training algebra distribution) generated from
  independent locked RNG keys **`[seed, 9801, idx]` (`idx in 0..31`)**.
- **Hard scoring scope & dedicated `B4` soft diagnostic (`#6108`):** Primary
  Stage 1 advancement uses **hard `argmax` `slot-factored` evaluation** for all
  arms. Because `B4` is still at soft temperature `T ≈ 0.316` at step `3,000`,
  rejection of `B4` in Stage 1 is explicitly scoped to **early hard readiness at
  step `3,000`**. Because `slrn/ec2.py:778–780` discards mixtures during hard
  eval, `B4` also runs a dedicated **soft-mixture diagnostic evaluation**
  (`eval_soft_d12`: hard `argmax` on `op_q @ op_keys.T` for `u`, soft
  `softmax(z / T)` on `s_q`, linear mixture over the 8 state rows), reported
  strictly as a separate diagnostic (does not override hard advancement).
- **Exploratory step-`1,000` plateau cutoff (`#6108`):** Non-annealed `-B` fits
  (`B0-B`, `B0-start0-B`, `B6r-B`, `B6b-B`, `B1-Urand-B`, `B1-both-B`,
  `B1-start-B` — NOT `B4-B` and NOT any `-A` arm) stop early at step `1,000`
  (`early_stopped_plateau_1k`) iff **both** (a) rolling mean `branch_bce` over
  steps `801–1,000` is `>= 0.50` AND (b) `first_sustained_0_step is None`
  (never sustained `executed_start_slot == 0` for `>= 20` consecutive passes).
  This is an **exploratory budget rule extrapolated from baseline**; every
  stopped seed is evaluated at step `1,000` and reported as a **nonqualifier**.
- **Phase A & pre-update probes (`#6107`, `#6112`, `#6114`):**
  - **Pre-update (`step 0`) AND checkpoint (`step 1000`, `2400`, `final`)
    probes:**
    - Executed vs unused start distinction (`#6114`): `executed_start_slot`
      (`0` for forced `B0-start0`/`B6b`, `argmax(Q start + b)` otherwise),
      `executed_start_forced` (`bool`), `signed_slot0_margin` (`z(start)[0] -
      max_{j!=0} z(start)[j]` on unforced arms; `null` on forced arms),
      `unused_learned_start_slot` & `unused_learned_slot0_margin` (populated on
      `B0-start0` where `Q, b` exist but are unused at `t = 0`; `null` on `B6b`
      and unforced arms), and `nearest_proto_start_slot`
      (`argmax_i <h_i, start>`).
    - Recurrent & readout probes: `round_trip_exact` (`/8`),
      `round_trip_unique` (`/8`), `min_top2_gap` (smallest top-two recurrent
      query gap across `h_0..h_7`), `canonical_decoder_acc` (`/8`),
      `branch_read_coeff` (`branch_head.weight[0,0]`), `branch_tt_errors`
      (`/16` over 8 canonical states x 2 bits), `halt_tt_errors` (`/16`),
      `occupancy_after_hop0` (distinct winning slots `/8` and per-slot counts
      of `argmax(z(h_1))` on the fresh `d1/2` eval batches, separate from
      start), `E_svals`, `Q_svals`, `min_pair_angle_deg`.
  - **Per-pass tracker (`1..run_steps`):** `executed_start_slot`,
    `first_select_0_step`, `first_sustained_0_step` (`>= 20` consecutive
    passes), `sustained_0_at_end`, `nonzero_slot_switches`.
  - **Dense early trace (`steps 1..20`, every `50` steps, and final):**
    `task_loss`, `aux_loss`, `total_loss`, `branch_bce`, `halt_bce`,
    `answer_ce`, `mean_valid_len`, `branch_read_coeff`, `signed_slot0_margin`,
    `grad_norm`, `lr`, `temperature`.
- **Locked Stage 1 qualification, ranking, tie-breaks, and zero-qualifier rule
  (`#6108`):**
  - A dev seed qualifies iff it reaches `T_screen = 3,000` (not early-stopped)
    and achieves on hard `argmax` `slot-factored` fresh `d1/2` eval:
    `d1_joint >= 1,506/1,536` (`>= 98%`), `d2_joint >= 1,460/1,536` (`>= 95%`),
    `executed_start_slot == 0`, `round_trip_exact == 8`,
    `canonical_decoder_acc == 8`, and `branch_tt_errors == 0`.
  - An arm-variant qualifies iff **`>= 3/4` dev seeds** qualify.
  - Ranking strictly within `-B` and within `-A` separately (excluding `B0`,
    which is always included as a mandatory Stage 2 baseline):
    1. Qualifying seed count (`/4`, higher wins)
    2. Minimum fresh `d2_joint` across all 4 dev seeds (higher wins)
    3. Mean fresh `d2_joint` across all 4 dev seeds (higher wins)
    4. Minimum canonical `min_top2_gap` across qualifying seeds (higher wins)
    5. Fixed simplicity order: `B1-start < B1-Urand < B1-both < B6r <
       B0-start0 < B6b < B4`.
  - Advance at most the **top `2` qualifying non-`B0` `-B` arms** and **top `2`
    qualifying non-`B0` `-A` arms** to Stage 2. (No forced `B6a` comparator
    rule is needed under `#6112`/`#6114`.)
  - **Zero-qualifier handling:** If `0` non-`B0` arms qualify in `-B` (or `0`
    in `-A`), do **not** auto-advance any nonqualifying arm for that tier; stop
    after Stage 1 and report full probes (including `B4` `eval_soft_d12`) for
    explicit user/team review before spending Stage 2 compute.

## Stage 2 · Confirmation (`8` fresh seeds `891601–891608`, `12,000` updates)

**Fresh seeds:** `891601–891608` (disjoint from all prior studies and Stage 1).
Matched `K = 12`, mixed `d in {1, 2}`, batch `96`, `12,000` updates,
`slot` + `slot-factored` ONLY. Mandatory paired controls on all 8 seeds:
`B0-B`, `B0-A`, `gru-cayley-B` (`1,020`p), `indexed` (`100%`), `obs-indexed`
(`100%`, `456 B`), and `slot-factored` `wrong-table-same-branch` on `unseen-Q8`
(`K = 16, d1–8`) and **both sides** of `cf-algebra-route` (`K = 16, d3–8`).
Fresh `d1/2` uses independent locked RNG keys **`[seed, 9802, idx]`** (`32 x
96`, `1,536 d1 + 1,536 d2`).

**Locked Stage 2 gate (strictly per arm-variant, no pooling, no rounding):**
The **SAME `>= 7/8` seeds** (`891601–891608`) must simultaneously pass:

| Criterion / Panel | Metric | Eligible Depths (`n`) | Required Floor |
| --- | --- | --- | --- |
| Fresh train-dist `d1` (`K=12`) | `joint` | `d1` (`1,536`) | `>= 99%` (`1,521/1,536`) |
| Fresh train-dist `d2` (`K=12`) | `joint` | `d2` (`1,536`) | `>= 99%` (`1,521/1,536`) |
| `d4-bridge-heldout` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `>= 95%` (`274`, `183`, `92`) |
| `d4-bridge-cf-answer` | `pair_joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `>= 95%` (`274`, `183`, `92`) |
| `d4-bridge-cf-route` | `pair_joint` | `d2–8` (`96`) | `>= 95%` (`92/96`) every depth |
| `unseen-Q8` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `>= 95%` (`274`, `183`, `92`) |
| `unseen-Z4xZ2` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `>= 95%` (`274`, `183`, `92`) |
| `unseen-latin` (`52` loops) | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `>= 95%` (`274`, `183`, `92`) |
| `cf-algebra-answer` | `pair_joint` | `d2` (`96`) | `>= 95%` (`92/96`) |
| `cf-algebra-route` | `pair_joint` | `d3–8` (`96`) | `>= 95%` (`92/96`) every depth |

Control validity (`run_valid = true`): `indexed == 100%`, `obs-indexed == 100%`,
`wrong-table-same-branch < 50%` on `unseen-Q8` (`2 * joint < n`) AND two-side
`cf-algebra-route` (`a_joint + b_joint < n`). Diagnostics (`d4-bridge-midfork`,
`cf-branch-only`, full Phase A probes) and **all 8 seeds** are reported.

### Stage 2b · Conditional Certified M8b Parity Definition (`#6112`)
Run **ONLY** for arm-variants that pass the Stage 2 `>= 7/8` gate (frozen
evaluation of the 8 saved `final.pt` checkpoints under dual `m8b`, `r_max = 64`,
zero retraining). **Parity passes** iff ALL three conditions hold:
1. Every M8b cartridge build passes certification (`max_abs_err < 1e-4`,
   `all_active == true`, `ids_exact == true`, finite positive `max_cond`),
   including dual-`m8b` `wrong-table-same-branch` (both route sides).
2. Control sanity checks pass (`indexed == 100%`, `obs-indexed == 100%`,
   dual-`m8b` `wrong-table-same-branch < 50%` on `unseen-Q8` and two-side
   `cf-algebra-route`).
3. **Exact seed-gate agreement:** Every seed's binary Stage 2 transfer gate
   verdict (`PASS`/`FAIL`) under dual `m8b` matches `slot-factored` across all
   8 seeds (so the exact same `>= 7/8` seeds pass all 8 transfer panels at
   `>= 95%` every depth `d1–8`). Exact per-panel `|m8b - slot_factored|` count
   differences are reported transparently.

## Planning cost estimates and GB10 runbook

*All figures below are planning estimates anchored to measured `I-030`
`project.txt` (`+5%` margin, excluding exact arm/probe overhead). Treat the
`~62 min` Stage 1 number strictly as an estimate and measure exact GB10
throughput with `python -m slrn.ec4_run project --device cuda` before queueing.
Stage 2 requires explicit user approval of its cost matrix before queueing.*

- **Stage 1 (`8` arms x `2` variants x `4` dev seeds = `64` fits, `192k`
  updates, `slot-factored` only):** `~60.4 min` train estimate + probes/eval
  (`~62 min` worst-case; `~48–52 min` if stuck non-annealed `-B` fits trigger
  the exploratory `1k` cutoff).
- **Stage 2 (`8` fresh seeds x `12k` updates, `slot-factored` only):**
  - Minimal (`5` arm-variants = `40` fits, `480k` updates): `~161 min` (`2.7 h`)
    train + `~2 min` eval.
  - Typical cap (`7` arm-variants = `56` fits, `672k` updates): `~227 min`
    (`3.8 h`) train + `~3 min` eval.
- **Stage 2b (conditional M8b parity, frozen eval only):** `~83 min` (`1.4 h`)
  per passing 8-seed arm (`0` training updates).

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec4.py
python -m slrn.ec4_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec4-stage1.XXXXXXXX")
python -m slrn.ec4_run stage1 "$ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec4_run verify-stage1 "$ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
