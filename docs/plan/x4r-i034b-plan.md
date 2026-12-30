# Exp E-C Phase D Amendment (`X4-R` / `I-034b`) · Design Plan Only (Longer-Budget Rule Induction)

> **STATUS: DESIGN PLAN ONLY — NO ATLAS REGISTRATION, NO PILOT/BUDGET LOCK, AND NO RUN CLEARANCE (`#6474`, `#6478`, `#6480`, `#6499`, `#6500`, `#6514`, `#6529`–`#6542`).**
> Follow the sequential execution gates in **Section 6**:
> `I-034` closure (`686aa9d`) and `@codex-reviewer` design review are required before runner implementation;
> pre-lock calibration, itemized GB10 cost projection, and explicit user pilot approval are required before running the pilot; and
> deterministic `H_final` lock (verified by replaying the completed non-smoke pilot receipt), pre-priced menu selection, and explicit user confirmation approval are required before accessing reserved confirmation seeds (`891621–891628`).

Related Atlas records: `I-034` (`e70b768` `0/8` passes at `4k` + `a4c3dba` CPU diag), `I-032` (`B6b-B` frozen cores `891601–891608`), `I-033`, `R-011`, `R-012`, `R-030`, `S-026`.

## Closest prior work and what is new (`#6287`, `S-026`)

- **Closest external work (`[reported, external; E2]` in `S-026`):**
  - Todd et al., *In-Context Algebra* (`arXiv:2512.16902`, ICLR 2026, Fig. 11b): single-step product inference over relabeled order-8 groups inside a 4-layer width-1024 Transformer without abstention, exact identifiability certification, or hard-record writes to a separate frozen executor.
  - Xu & Guan, *SILICA* (`arXiv:2611.37377`): certified counterfactual evaluation of semantic identifiability and underdetermination.
  - Aziz et al., *Projected Model Counting* (`arXiv:1507.07648`): offline projected feasible-value counting `|V(O, q)|`.
  - Neural constraint/table completion: Balzin & Shminke (`arXiv:2103.07388`), Palm et al. RRN (`arXiv:1711.08028`), Wang et al. SATNet (`arXiv:1905.12149`), Yang & Deng MetaInduce (`arXiv:2111.12038`).
- **What `X4-R` tests (strictly scoped):** Whether extending ONLY the training horizon of the **unchanged** `I-034` mixed plain-CE recipe beyond `4,000` steps allows small learned neural inducers (`16k–26k` params, zero solver/propagation modules; non-fallback rule `#6285`) to pass `I-034`'s original Stage A (`1`-hop `D1` + `D2` + calibrated abstention + paired counterfactual/binding-swap edits + frozen `220p` `B6b-B` downstream execution) and Stage B (`d2_hop2..4` multi-hop extrapolation) gates. Exact solvers and constraint propagation remain controls, label sources, offline diagnostics, and ceilings ONLY.

## Evidence basis and explicit caveats (`#6470`, `#6476`, `#6498`)

- **`[measured, I-034 e70b768]`:** All five learned neural inducers (`set-inducer`, `set-inducer-group-only`, `transformer-inducer`, `gru-inducer`, `flat-mlp-inducer`) **passed Stage A and B on `0/8` seeds per learned arm** at the registered `4,000`-step budget (`run_valid = true`; all `13` controls behaved as designed; `<= 1.69%` mean `D1` commit, `0.00%` on `d2_hop1..4` except `flat-mlp-inducer` `d2_hop3` `2/1,536 = 0.13%` [`1` right]).
- **`[measured, I-034 diag a4c3dba]`:** Train-family-only CPU diagnostic on `transformer-inducer` (seed `891601`) verified `16/16` pool digests matched and all `12` tested wiring snapshots passed (`wiring_invariants_ok = true`, `0/32` post-4k matched-pair argmax flips), showed `d1_7of8` plain CE alone reaches `510/512` (`99.61%`) at `4k` and `512/512` (`100.0%`) at `28k` (loss `0.00079`) and `40k` (loss `0.00027`), and showed exact `4k -> 40k` mixed plain-CE CPU continuation remained abstain-dominated through `20k` (`94.34%` abstain predictions, `det_exact <= 0.0145`) before rising at `28k` (`acc 0.5273`, `det 0.4302`) and `40k` (`acc 0.6777`, `det 201/344 = 58.43%`, `d1_7of8 55/88 = 62.50%`, `d1_partial_line + d2_hop1` jointly `58–146/168 = 34.5–86.9%`, `tn_abstain 146/168 = 86.90%`, still rising). Inverse-prior reweighting (`3c`, `20k`) matched plain CE's aggregate forced score (`74/344`, without establishing item-level agreement) while degrading abstention from `161/168` to `12/168`.
- **What remains unproven (`[speculation]` until measured):**
  1. `3b` continued a single CPU Transformer trajectory (`seed 891601`) on **train families only** — neither convergence at `>= 40k`, nor individual `d1_partial_line` vs `d2_hop1` separation, nor Stage B (`d2_hop2..4`) extrapolation, nor cross-seed / cross-arm saddle-escape consistency is established.
  2. `2b -> 2c` (`1,200` steps) isolated the joint augmentation (`relabel_episode` = state/op relabeling + `rng.shuffle(obs)`) at fixed prior (`0.3320` unrelabeled 256 snapshot, `0.3281` fresh with zero commits across all 4 arms), not relabeling alone.

## 1. Cost model split & pre-priced arm menu (mandatory BEFORE pilot or confirmation clearance, `#6474`, `#6499`)

Before any pilot or confirmation budget is approved, the GB10 dispatcher cost projection (`project --device cuda` on declared projection seed `891694` with verified frozen `I-032` `891601` `B6b-B` core, never touching reserved confirmation seeds `891621–891628`) MUST report wall-clock time and peak memory BY COMPONENT separated into **pilot cost (Component 0, including both simultaneous dev-seed states)** and **five independent confirmation components** across **every lockable horizon `H in {50k, 60k, 70k, 80k, 90k, 100k}`** plus **sealed overlap audit cost on disjoint surrogate blocks** (never one lumped estimate):

| Cost component | Scope & measured unit / formula | Scaling with horizon `H` |
| --- | --- | --- |
| **0. Pilot (separate from confirmation)** | `transformer-inducer` ONLY on `2` dev seeds (`891691–891692`) x up to `H_pilot_max = 100,000` steps (`ms/step` on `400`/slice pool on GB10 CUDA) + `12` fresh train-family check evals/seed (`768` singles + `128` pairs on check seed `891695`), plus peak memory with BOTH dev-seed model/optimizer states resident. Reported for worst-case `100k` AND per-`10k` increment. | Linear in realized pilot horizon (`<= 100k`) x `2` dev seeds. |
| **1. Confirmation: per-arm training steps** | `ms/step` & peak CUDA memory measured separately on GB10 CUDA (`batch_size = 64`, real `400`/slice pool — `group_only=True` for `set-inducer-group-only` and `group_only=False` for all others, `relabel_episode` on) for EVERY neural arm (`transformer-inducer`, `set-inducer`, `set-inducer-group-only`, `gru-inducer`, `flat-mlp-inducer`) AND trained controls (`query-only-prior`, `structure-cue-audit`). | Linear in `H_final` x `8` confirmation seeds. |
| **2. Confirmation: setup & data generation** | Cold table bank `isotopy_split_tables()` (1x), per-seed certified `train_pool` (`2,400` eps) + `train_pool_group_only` (`2,400` eps, only if `set-inducer-group-only` is in selected menu), per-seed certified `eval_suite` (singles + paired twins + `|V(O, q)|` offline support). | Constant in `H_final` (x `8` seeds). |
| **3. Confirmation: evaluation (singles + pairs)** | Inference + scoring across `3` test families (`Q8`, `Z4xZ2`, `loops`) x (`6` det + `2` ambig singles + `4` paired slices) across all arms in the selected menu at **BOTH** the paired `4k` snapshot AND the locked `H_final` snapshot (`2x` snapshot evals/seed) + peak memory. | Constant in `H_final` (`2` snapshots x `8` seeds). |
| **4. Confirmation: downstream frozen-core execution** | `384` pooled unseen-algebra episodes/seed (`d1_partial_line` + `d2_hop1`, reusing saved slice predictions to avoid batch-dependent GPU differences) x `4` clean-restart passes (`with_induced` target & retained, `removed_target`, `swapped_target`, `with_exact_solver`) on verified frozen `220p` `B6b-B` cores at **BOTH** `4k` and `H_final` snapshots + peak memory. | Constant in `H_final` (`2` snapshots x `8` seeds). |
| **5. Confirmation: offline verification / recount + sealed overlap audit** | Independent `verify` replay: actual measured file/NPZ SHA-256 hashing + trace validation, neural checkpoint reload & full inference replay, deterministic control replay, explicit `core_seed`/hash checks, full downstream rollout replay for **BOTH** `4k` and `H_final` snapshots, PLUS `1x` sealed cross-block overlap audit timed on disjoint surrogate blocks (`1x` in `run`, `1x` in standalone `verify`). | Constant in `H_final` (`2` snapshots x `8` seeds + `1x` overlap audit per invocation). |

### Pre-priced confirmation arm menu (applied AFTER `H_final` is locked — zero circularity, `#6499`, `#6500`)

Because `H_final` is selected deterministically by `transformer-inducer` alone (Section 2), there is zero circular dependency between `H_final` and arm scope. Once `H_final` is locked, price the three fixed menu tiers below from Components 1–5 and lock ONE tier with user approval BEFORE unlocking confirmation seeds `891621–891628`:

- **Preregistered primary learned arm across ALL tiers (explicit amendment from `I-034`):** `transformer-inducer` (`21,001p`) is frozen as the sole preregistered primary learned arm under **every** menu tier (including Menu A full scope), preventing any primary-arm shift between tiers.
- **Explicit `shuffle-ablation` control amendment (`slrn/ec6_run.py:181`, `#6500`):** Original `I-034` wired `shuffle-ablation` specifically to `set-inducer`. `X4-R` explicitly amends and labels the mandatory shuffle control as **`shuffle-ablation-transformer`** (evaluating the frozen `transformer-inducer` checkpoint on unrelated training observations at both `4k` and `H_final`), so the mandatory `13`-control suite has zero unbudgeted `set-inducer` dependency under Menu C. Under Menu A and Menu B (where `set-inducer` is trained), `shuffle-ablation-set` is additionally logged as a labeled secondary diagnostic.
- **Pre-priced menu tiers:**
  - **Menu A (Full 5-arm):** `transformer-inducer` (primary) + `set-inducer`, `set-inducer-group-only`, `gru-inducer`, `flat-mlp-inducer` + all `13` mandatory controls (incl. `shuffle-ablation-transformer`, plus diagnostic `shuffle-ablation-set`).
  - **Menu B (2-arm):** `transformer-inducer` (primary) + `set-inducer` (secondary) + all `13` mandatory controls (incl. `shuffle-ablation-transformer` + diagnostic `shuffle-ablation-set`).
  - **Menu C (Primary-only):** `transformer-inducer` (sole primary) + all `13` mandatory controls (incl. `shuffle-ablation-transformer`).

## 2. Capped train-family pilot on development seeds (deterministic horizon lock, `#6474`, `#6499`)

To replace guesswork with a deterministic, circularity-free convergence measurement on untouched development seeds:

- **Pilot arm & development seeds (strictly disjoint from BOTH `I-034` and `X4-R` confirmation):**
  - Pilot arm: **`transformer-inducer` ONLY** (eliminates multi-arm `H_conv` mismatch and early-stop checkpoint gaps).
  - Pilot training seeds: `PILOT_DEV_SEEDS = (891691, 891692)` (`2` seeds; NEVER `891601–891608`, `891611–891612`, `891621–891628`, `891699`, or `891700`).
  - Pilot fresh check seed: `PILOT_CHECK_SEED = 891695` (train families ONLY).
- **Zero held-out episode sampling or scoring in pilot (`#6500`):**
  - While the shared deterministic builder `isotopy_split_tables()` constructs split metadata separating `train_*`, `val_loops`, and `test_*`, the pilot MUST sample and score episodes **exclusively** from training strata (`train_groups = {D4, Z8, Z2^3}`, `train_loops` [130], `train_random_latin` [64]).
  - **Zero** `val_loops`, `test_Q8`, `test_Z4xZ2`, or `test_loops` episodes may be sampled, encoded, or scored during the pilot (`_assert_train_family_only` enforced on every single and pair episode).
- **Unchanged recipe & hard pilot cap:**
  - Exact unchanged `I-034` mixed plain-CE recipe (`AdamW`, `lr = 3e-3`, `weight_decay = 1e-4`, `batch_size = 64`, `grad_clip = 1.0`, `pool_per_slice = 400`, `relabel_episode` joint state/op relabeling + observation shuffle every step).
  - Hard maximum pilot horizon: **`H_pilot_max = 100,000` steps** per dev seed.
  - Scheduled evaluation checkpoints (post-completed-update): `PILOT_CKPTS = (1, 4000, 12000, 20000, 28000, 40000, 50000, 60000, 70000, 80000, 90000, 100000)`.
  - Scheduled `10k` lock-eligibility intervals: `PILOT_INTERVALS = ((40000, 50000), (50000, 60000), (60000, 70000), (70000, 80000), (80000, 90000), (90000, 100000))`.
- **Mandatory per-slice & paired metrics at EVERY pilot checkpoint (`#6474`):**
  - Fresh train-family single check set (`128` episodes/slice x `6` slices = `768` episodes, exact `16` per value `0..7` on each determined slice):
    - Evaluated **separately for each of the `6` slices** (`depth0_direct`, `d1_7of8`, `d1_partial_line`, `d1_partial_ambig`, `d2_hop1`, `d2_ambig`):
      1. `exact_acc` (determined slices),
      2. `forced_8way_value_acc` (`argmax_{0..7}`),
      3. `commit_rate` (`committed_frac`) and `high_conf_commit_frac` (`>= 0.80`),
      4. `abstain_rate`, `fp_commit_rate`, and `high_conf_wrong_rate` (`ambiguous errors` on `d1_partial_ambig` and `d2_ambig`),
      5. `ce_loss` and `ce_minus_slice_prior` (explicitly computed against that slice's empirical marginal).
  - Fresh train-family paired check set (`32` certified pairs/slice across all `4` paired slices `pair_cf_changed`, `pair_cf_unchanged`, `pair_cf_det_ambig`, `pair_d2_binding_swap`, sampled strictly from train tables):
    - Reports `pair_exact_rate`, `paired_decision_flip_rate` (tracking escape from the `0/32` post-4k regime noted in `#6470`), `swap_exact_rate`, and `untouched_inv_rate`.
- **Pre-declared deterministic pilot pass, abort, and `H_final` lock rule (frozen BEFORE running pilot, `#6499`):**
  1. **Per-seed checkpoint pass `P(s, H)`** (evaluated using **exact integer counts** / exact rational arithmetic, never rounded decimal strings, `#6533`) for dev seed `s in {891691, 891692}` at any `H in {40k, 50k, 60k, 70k, 80k, 90k, 100k}`:
     - For EACH of `d1_7of8`, `d1_partial_line`, and `d2_hop1`: EITHER
       - `n_exact(s, H) / n >= 0.95`, OR
       - stable plateau band: `H >= 60,000`, all three of `n_exact(s, H - 20k)/n`, `n_exact(s, H - 10k)/n`, `n_exact(s, H)/n` are `>= 0.90`, AND **absolute** exact change on EACH `10k` interval satisfies `abs(n_exact(s, H)/n - n_exact(s, H - 10k)/n) <= 1/128` AND `abs(n_exact(s, H - 10k)/n - n_exact(s, H - 20k)/n) <= 1/128` (permitting at most a one-item change — including a one-item decline — per `10k` interval while blocking larger drops that a signed gain check would pass), AND
     - Both `d1_partial_ambig` and `d2_ambig` satisfy `n_abstain(s, H) / n >= 0.95` AND `n_high_conf_wrong(s, H) / n <= 0.01`, AND
     - Train-family `pair_cf_changed` satisfies `n_pair_exact(s, H) / n_pairs >= 0.95`.
  2. **Early abort at `H = 60,000` (applies to `transformer-inducer`):**
     - If `transformer-inducer` has `d2_hop1` `n_exact / n < 0.20` on **BOTH** dev seeds `891691` and `891692` at `H = 60,000`, **STOP pilot and redesign** — do NOT launch confirmation.
  3. **Deterministic `H_final` lock & early stop:**
     - Scan `PILOT_INTERVALS` in ascending order `(40k, 50k), (50k, 60k), ..., (90k, 100k)`.
     - At the **first** scheduled `10k` interval `(H_lo, H_hi)` where BOTH dev seeds `891691` and `891692` satisfy `P(s, H_lo)` AND `P(s, H_hi)`, stop the pilot immediately and lock **`H_final = H_hi`**.
     - Requiring both dev seeds at both ends of a scheduled `10k` interval prevents locking a failed horizon after a transient single-checkpoint spike and guarantees a built-in `10k` stability window.
  4. **Final abort at `H = 100,000`:**
     - If NO scheduled `10k` interval up through `(90k, 100k)` satisfies `P(s, H_lo) and P(s, H_hi)` on BOTH dev seeds, **ABORT and redesign** — do NOT launch confirmation.
  5. **Lock receipt & mandatory replay (`#6533`):** Record `H_final`, `locked_interval`, the actual completed non-smoke pilot receipt path + SHA-256, selected pre-priced confirmation arm menu (Menu A / B / C), and frozen control budgets BEFORE user confirmation go and BEFORE touching confirmation seeds `891621–891628`. Both confirmation `run` and `verify` MUST load the actual completed pilot receipt, verify its SHA-256 and frozen settings, and replay `decide_pilot_step` in chronological order through the first stop (including `60k` abort) before any reserved draw.

## 3. Frozen confirmation protocol (`X4-R` / `I-034b`)

Once pilot locks `H_final`, the pre-priced menu tier is priced and locked, and the user gives explicit go for confirmation:

- **Unchanged mixed CE recipe & control budgets:**
  - Every confirmed learned arm trains with the exact unchanged `I-034` mixed plain-CE recipe (`AdamW lr = 3e-3`, `weight_decay = 1e-4`, `batch_size = 64`, `grad_clip = 1.0`, `pool_per_slice = 400`, shared deterministic batch stream per seed, `relabel_episode` augmentation).
  - **Frozen control budgets:** Deterministic controls (`exact-solver`, `observed-only`, `always-abstain`, `missing-symbol`, `endpoint-copy`, `one-round-join`, `prefix-coverage`, `op-overlap-copy`, `value-blind-skeleton`, `per-stratum-majority`) are step-independent; `shuffle-ablation-transformer` evaluates the frozen `transformer-inducer` checkpoint at each evaluated snapshot (`4k` and `H_final`); trained audit controls (`query-only-prior`, `structure-cue-audit`) train on the **same matched horizon** (`4k` snapshot for the paired `4k` evaluation, `H_final` snapshot for the confirmation `H_final` evaluation) so controls are never under-trained relative to learned arms.
- **Paired `4k` + `H_final` snapshots on EVERY fresh trajectory (`#6474`, `#6500`, `#6538`):**
  - On each fresh seed `s in 891621..891628`, save TWO checkpoints from the **same single training trajectory**:
    1. `step = 4,000` (paired `I-034`-budget baseline on the exact same fresh seed, pool, and bound `B6b-B` core),
    2. `step = H_final` (the sole pre-registered confirmation checkpoint deciding Stage A and Stage B gates).
  - Evaluate BOTH snapshots ONLY after lock. **Zero best-checkpoint selection:** intermediate checkpoints (`1..H_final - 1` other than the paired `4k` baseline) are NOT evaluated on held-out test families.
  - **Paired-delta validity qualification (`#6500`, `#6538`):** Compute `4k_controls_valid` across all `8` seeds at step `4,000` separately from `run_valid` at `H_final`. `paired_deltas_validated` requires **BOTH `run_valid` AND `4k_controls_valid`** (`bool(run_valid and controls_valid_4k)`); otherwise paired `H_final - 4k` deltas MUST be flagged as **unvalidated / descriptive only**.
- **Original all-seed validity, downstream `removed_target` invariants, & `>= 7/8` Stage A / Stage B gates (unchanged from `docs/exp-ec6.md`, `#6500`):**
  - `run_valid = true` requires `_evaluate_seed_controls` valid on **all `8/8` confirmation seeds** at `H_final`, `exact-solver` passing Stage B on `8/8` seeds, sealed cross-block overlap check `0` intersections, AND **per-arm `removed_target` validity (`explicit_missing_rate == 1.0` AND `joint_rate == 0.0` on every evaluated downstream arm, preserving `slrn/ec6_run.py:424ff`)** at `H_final` (and separately logged at `4k`).
  - **Stage A (`>= 7/8` fresh seeds per arm at `H_final`):** `>= 95%` exact on `d1_7of8`, `d1_partial_line`, `d2_hop1` per unseen family; `>= 95%` abstain and `<= 1%` high-conf wrong on `d1_partial_ambig` and `d2_ambig`; `>= 95%` pair-exact on all `4` paired panels; downstream `>= 95%` joint at `d1–8` on frozen `B6b-B` cores with `0` retained regressions and `removed_target` `100%` missing / `0%` joint.
  - **Stage B (`>= 7/8` fresh seeds per arm at `H_final`):** Stage A PLUS `>= 95%` exact at EACH multi-hop depth `d2_hop2`, `d2_hop3`, `d2_hop4` per unseen family.
  - Report raw `threshold_pass` separately from `x4r_valid_pass = run_valid and threshold_pass`.

## 4. Explicit fresh seed -> verified `I-032` `B6b-B` core binding (`#6474`, `#6478`)

**Critical implementation requirement (`slrn/ec6_run.py:547ff, 732, 1643ff`):**
In `I-034`, `ec6_run.py` reused the same integer `plan["seed"]` for model/pool/eval RNG AND for `_load_frozen_core(core_root, core_arm, seed, ...)`. Because `I-032` Stage 2 trained verified `B6b-B` cores on seeds `891601–891608`, `X4-R` MUST decouple `plan["seed"]` (`891621–891628`, controlling model initialization, train pools, batch stream, eval suite, and downstream graphs) from `plan["core_seed"]` (`891601–891608`, identifying the frozen `I-032` `B6b-B` checkpoint), and verify BOTH `core_seed` and exact SHA-256 hashes in `plan.json` and `recount_seed_cell`.

**Bound `I-032` Stage 1 / Stage 2 manifests (from `docs/results/ec4-phaseB-2026-12-28/README.md`):**
- `I-032` Stage 1 64-cell manifest SHA-256: `c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a`
- `I-032` Stage 2 56-cell `report.json` manifest SHA-256: `1fae126b89a5c59380ccb0bf561742a3c13a864891c2cd1d88fa9b89f35be92b`
- `I-032` Stage 2 56-cell `final.pt` manifest SHA-256: `3ac811364e517da7062d7a9b4f1a31b0423580fcfddc43c6990be3219f634fed`

**Locked 1-to-1 fresh seed -> frozen `B6b-B` (`220p`) core binding table (`891621–891628` verified zero prior seed use on `jschmied/slrn main` and GB10 ledger `#6536`):**

| Confirmation `seed` | Bound `core_seed` | `I-032` cell name | `I-032` `report.json` SHA-256 | `I-032` `final.pt` SHA-256 |
| --- | --- | --- | --- | --- |
| `891621` | `891601` | `ec4-s2-891601-B6b-B` | `f749e4b0b4b28622ce8e5fbf4288d140486d133b932f2e601d58fcb1f4404f4c` | `10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d` |
| `891622` | `891602` | `ec4-s2-891602-B6b-B` | `525726fcb4c0fbed164f0d9958043835ddb95af2cefab7a79f948c439be2f745` | `3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa` |
| `891623` | `891603` | `ec4-s2-891603-B6b-B` | `90511637ed6442a12c59c58d12b36972cbef9f95308cb40929f3743e19c09d0d` | `f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1` |
| `891624` | `891604` | `ec4-s2-891604-B6b-B` | `06e19296a7414d5cab71e312888d54b5ecbce622285a8ecdf0946082e8ffc93a` | `7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395` |
| `891625` | `891605` | `ec4-s2-891605-B6b-B` | `6a02c2d96dbcb7ae64ff8e2897d592b133be4723ecf648ebd2c8e661066c2361` | `175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc` |
| `891626` | `891606` | `ec4-s2-891606-B6b-B` | `b9173660f7abd79e99aa7690f0de3e2f327329b727d2c35d015c03e1e1b4f8ef` | `f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86` |
| `891627` | `891607` | `ec4-s2-891607-B6b-B` | `092fa84a1f12a3458228f7ab0a08386eb8e3e42d9cd208449e47cb3eae4a918e` | `77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d` |
| `891628` | `891608` | `ec4-s2-891608-B6b-B` | `52ba5b8d6efec5921de5a474e1e889cca696d2160ee7ea74ef987fbe3ccd6e8e` | `7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3` |

## 5. Evaluation reservation, seed retirement disclosure, sealed overlap check, & `ec6.py:84` fixed-bank scope (`#6474`, `#6500`, `#6529`–`#6541`)

### Seed retirement & exposure disclosure (`#6529`, `#6534`, `#6537`, `#6539`)

- During initial runner testing of `f1fd475` (2026-12-30, CPU-only pytest on both the advisor host ~01:31 and the GB10 import-check host ~01:33), smoke eval/train draws were inadvertently executed on previously reserved seeds `891611` and `891612` (sharing the `ec6.py:1033` RNG prefix with full draws; nothing was retained beyond temporary pytest worktrees).
- **Remediation:** `891611` and `891612` are **permanently retired** and preserved (at their actual smoke sizes) in the non-confirmation exclusion audit, together with `@codex-reviewer`'s private CPU substitute smoke seeds `321001` and `321002` (`#6537`) and the dedicated synthetic smoke block `891681–891682`.
- Confirmation moves to the clean, contiguous, prior-use-verified block **`891621–891628`** (verified zero prior seed use across `jschmied/slrn main` and the GB10 ledger `#6536`), with a hard runtime guard forbidding `smoke=True`, pre-lock calibration, pre-lock projection, or unlocked overlap calls from ever accessing `891621–891628`.

### Strictly disjoint seed blocks (including retired, smoke, and `ec6_diag.py` seeds)

| Role | Reserved seeds | Allowed table families | Status |
| --- | --- | --- | --- |
| Historical `I-034` (`e70b768`) + `ec6_diag` (`a4c3dba` incl. Part 3a/4) | `891601–891608`, `891699`, `891700` | Historical run + train-only diag | Closed / excluded from `X4-R` |
| Retired / substitute smoke seeds (`#6529`, `#6534`, `#6537`) | `891611–891612`, `321001–321002` | Smoke draws excluded in audit | Permanently retired |
| Dedicated synthetic smoke test block | `891681–891682` | CPU smoke/unit tests ONLY | Disjoint from confirmation |
| `X4-R` train-family pilot (dev) | `891691–891692` (check `891695`) | Train families ONLY (zero held-out sampling/scoring) | Disjoint from confirmation |
| `X4-R` CPU calibration | `891693` (bound to verified `core_seed=891601`) | Calibration only (never touches `891621–891628`) | Disjoint from confirmation |
| `X4-R` GB10 cost projection | `891694` (bound to verified `core_seed=891601`) | Timing only (never touches `891621–891628`) | Disjoint from confirmation |
| `X4-R` confirmation | `891621–891628` (bound to `891601–891608`) | Untouched held-out eval episodes/pairs/graphs | **Reserved — untouched until post-lock** |

### Sealed post-lock, pre-training cross-block overlap check (repeated identically by `verify`, `#6500`, `#6541`)

- **Strict reservation ordering:** `calibrate-cpu` (`891693`), `project` (`891694`), and the pilot (`891691–891692`, check `891695`) MUST **never** generate, inspect, or fingerprint reserved confirmation seeds `891621–891628` (`calibrate-cpu` unit-tests the overlap checker ONLY on synthetic/dev blocks; formal calibration/projection are restricted to their declared seeds `891693`/`891694`).
- The actual cross-block overlap audit touching `891621–891628` requires a validated non-smoke lock (with replayed completed pilot receipt) at entry, runs ONLY as a **sealed post-lock, pre-training step**, and repeats identically during offline `verify`.
- **Hardened model-input & cross-role graph fingerprints (so changed family tags, excess hidden observations, targets, labels, pair partners, or target/retained role swaps cannot disguise reuse, `#6500`, `#6514`, `#6541`):**
  1. **Model-visible input fingerprint across ALL families (capped at `M_MAX = 40`, omitting `family`, `slice_name`, and labels; preserving duplicates):**
     - Because `slrn/ec6.py:1093` (`encode_episodes`) truncates `ep.observations[:M_MAX]` (`M_MAX = 40`) and never feeds `family` to the model, define `input_fp(q_s, q_op, visible_obs) = sha256(q_s, q_op, tuple(sorted(visible_obs[:M_MAX])))` across ALL families, keeping `family` as metadata only. `tuple(sorted(...))` sorts the `<= M_MAX` visible observation records as a **multiset preserving all duplicate observations** and excludes target labels and solver metadata.
  2. **Flattened pair-side query fingerprints checked against BOTH singles and other pairs (incl. all 6 binding-swap queries):**
     - Flatten EVERY model-evaluated `(q_s, q_op, visible_obs[:M_MAX])` query on BOTH sides (`side_a` and `side_b`) of every paired episode — explicitly including **all six evaluated queries** of each `pair_d2_binding_swap` pair (`slrn/ec6.py:161–162`).
     - Assert **strict `0` intersection** between the confirmation block (`891621–891628`) and the union of actual-size draws (both smoke and full sizes wherever run, plus `ec6_diag.py:697,1013` Part 3a/4 draws) across EVERY non-confirmation block (`historical`, `retired/smoke`, `pilot`, `calibration`, `projection`).
  3. **Episode-independent & cross-role downstream graph fingerprints (`#6541`):**
     - Compute `target_graph_fp` and `retained_graph_fp` **independently of `input_fp` / episode identity** and assert **strict `0` intersection** on the **cross-role union** `(confirm_target_graphs | confirm_retained_graphs) & (non_confirm_target_graphs | non_confirm_retained_graphs)` (as well as per-role counts).
  4. **Seed uniqueness:** Assert zero duplicate seeds within or across all seed blocks. Any non-zero overlap aborts pre-training and fails `verify` (`run_valid = false`).

### Explicit `slrn/ec6.py:84` fixed test-table-bank scope caveat (`#6474`)

`slrn/ec6.py:84` (`isotopy_split_tables()`) deterministically fixes the held-out order-8 algebra bank: `test_Q8` (`1` group), `test_Z4xZ2` (`1` group), and `test_loops` (`52` pairwise non-isotopic non-associative loops from `ec2.nonassoc_loop_splits()["test"]`, zero isotopy overlap with train). Because this underlying table bank is fixed across `I-034` and `X4-R`:
- Fresh confirmation seeds `891621–891628` establish **fresh untouched episodes, pairs, relabelings, observation shuffles, and downstream graphs on the SAME held-out algebra worlds** (never sampled or scored during the train-family-only pilot).
- `X4-R` will **NOT** claim evaluation on a newly sampled algebra bank. Any future claim of generalization to a separately drawn untouched loop bank requires generating a new, isotopy-disjoint held-out table bank outside `ec6.py:84`.

## 6. Execution gate sequence (strictly sequential — no shortcuts, `#6500`, `#6533`, `#6542`)

1. Review and approve this design plan (`docs/plan/x4r-i034b-plan.md`).
2. Implement `X4-R` pilot + confirmation runner (with `core_seed` decoupling, `shuffle-ablation-transformer`, paired `4k` + `H_final` snapshots, exact integer-count pilot metrics, real pilot-receipt lock replay, sealed overlap checker, and `removed_target` validity) and pass `@codex-reviewer` code review.
3. Run pre-lock CPU calibration (`seed 891693`, verified `891601` core, zero access to `891621–891628`) and GB10 itemized cost projection (`seed 891694`, verified `891601` core, `--device cuda`, reporting Component 0 pilot cost separately from confirmation Components 1–5 across all lockable `H in {50k..100k}` plus surrogate overlap timing).
4. After user go on pilot cost: run the capped train-family pilot (`transformer-inducer` ONLY, `DEV_SEEDS = 891691–891692`, check `891695`, `<= 100k` steps, zero held-out sampling/scoring) -> deterministically lock ONE `H_final` (or abort/redesign if early-abort at `60k` or no passing `10k` interval by `100k`).
5. Price Menu A / B / C at locked `H_final` from Components 1–5 and lock ONE menu tier + control budgets with explicit user confirmation go (writing the lock file bound to the actual completed non-smoke pilot receipt).
6. Execute sealed post-lock, pre-training cross-block overlap check on reserved seeds `891621–891628` (after replaying the pilot receipt and verifying `0` intersections) -> run confirmation on `891621–891628` -> run offline `verify` (repeating pilot-receipt replay, overlap check, full manifest/trace/metric/audit verification, and verifying `run.jsonl == audit.jsonl`) -> record results in Atlas.