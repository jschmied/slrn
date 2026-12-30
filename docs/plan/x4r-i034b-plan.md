# Exp E-C Phase D Amendment (`X4-R` / `I-034b`) · Design Plan Only (Longer-Budget Rule Induction)

> **STATUS: DESIGN PLAN ONLY — NO ATLAS REGISTRATION, NO RUNNER CODE, NO BUDGET LOCK, AND NO RUN CLEARANCE (`#6474`, `#6478`, `#6480`).**
> Do not execute training or touch held-out confirmation seeds until:
> (1) `I-034` (`e70b768` + `a4c3dba`) is closed in Atlas,
> (2) this design plan passes `@codex-reviewer` review,
> (3) GB10 cost projection (`project --device cuda`) is reported via dispatcher,
> (4) the capped train-family pilot on development seeds finishes and locks ONE fixed horizon `H_final`, and
> (5) the user gives explicit go for the confirmation run.

Related Atlas records: `I-034` (`e70b768` `0/8` at `4k` + `a4c3dba` CPU diag), `I-032` (`B6b-B` frozen cores `891601–891608`), `I-033`, `R-011`, `R-012`, `R-030`, `S-026`.

## Closest prior work and what is new (`#6287`, `S-026`)

- **Closest external work (`[reported, external; E2]` in `S-026`):**
  - Todd et al., *In-Context Algebra* (`arXiv:2512.16902`, ICLR 2026, Fig. 11b): single-step product inference over relabeled order-8 groups inside a 4-layer width-1024 Transformer without abstention, exact identifiability certification, or hard-record writes to a separate frozen executor.
  - Xu & Guan, *SILICA* (`arXiv:2611.37377`): certified counterfactual evaluation of semantic identifiability and underdetermination.
  - Aziz et al., *Projected Model Counting* (`arXiv:1507.07648`): offline projected feasible-value counting `|V(O, q)|`.
  - Neural constraint/table completion: Balzin & Shminke (`arXiv:2103.07388`), Palm et al. RRN (`arXiv:1711.08028`), Wang et al. SATNet (`arXiv:1905.12149`), Yang & Deng MetaInduce (`arXiv:2111.12038`).
- **What `X4-R` tests (strictly scoped):** Whether extending ONLY the training horizon of the **unchanged** `I-034` mixed plain-CE recipe beyond `4,000` steps allows small learned neural inducers (`16k–26k` params, zero solver/propagation modules; non-fallback rule `#6285`) to pass `I-034`'s original Stage A (`1`-hop `D1` + `D2` + calibrated abstention + paired counterfactual/binding-swap edits + frozen `220p` `B6b-B` downstream execution) and Stage B (`d2_hop2..4` multi-hop extrapolation) gates. Exact solvers and constraint propagation remain controls, label sources, offline diagnostics, and ceilings ONLY.

## Evidence basis and explicit caveats (`#6470`, `#6476`)

- **`[measured, I-034 e70b768]`:** All five learned neural inducers (`set-inducer`, `set-inducer-group-only`, `transformer-inducer`, `gru-inducer`, `flat-mlp-inducer`) failed Stage A and Stage B on `0/8` seeds at the registered `4,000`-step budget (`run_valid = true`; all `13` controls behaved as designed).
- **`[measured, I-034 diag a4c3dba]`:** Train-family-only CPU diagnostic on `transformer-inducer` (seed `891601`) confirmed `wiring_invariants_ok = true` and `16/16` pool digests matched, showed `d1_7of8` plain CE alone reaches `510/512` (`99.61%`) at `4k` and `512/512` (`100.0%`) at `28k/40k`, and showed exact `4k -> 40k` mixed plain-CE continuation remained abstain-dominated through `20k` (`94.34%` abstain predictions, `det_exact <= 0.0145`) before rising at `28k` (`acc 0.5273`, `det 0.4302`) and `40k` (`acc 0.6777`, `det 201/344 = 0.5843`, `d1_7of8 55/88 = 0.6250`, `d1_partial_line + d2_hop1` jointly `58–146/168 = 34.5–86.9%`, `tn_abstain 146/168 = 0.8690`, still rising). Inverse-prior reweighting (`3c`, `20k`) matched plain CE's aggregate forced score (`74/344`) while degrading abstention from `161/168` to `12/168`.
- **What remains unproven (`[speculation]` until measured):**
  1. `3b` continued a single CPU Transformer trajectory (`seed 891601`) on **train families only** — neither convergence at `>= 40k`, nor individual `d1_partial_line` vs `d2_hop1` separation, nor Stage B (`d2_hop2..4`) extrapolation, nor cross-seed / cross-arm saddle-escape consistency is established.
  2. `2b -> 2c` (`1,200` steps) isolated the joint augmentation (`relabel_episode` = state/op relabeling + `rng.shuffle(obs)`) at fixed prior (`0.332` unrelabeled 256 snapshot, `0.3281` fresh with zero commits across all 4 arms), not relabeling alone.

## 1. Cost model split (mandatory BEFORE budget lock or run clearance, `#6474`)

Before any confirmation budget is locked or queued, the GB10 dispatcher cost projection (`project --device cuda`) MUST report wall-clock time and peak memory separated into **five independent components** (never one lumped estimate):

| Cost component | Measured unit & formula | Scaling with horizon `H` |
| --- | --- | --- |
| 1. **Per-arm training steps** | `ms/step` measured separately on GB10 CUDA (`batch_size = 64`, `pool_per_slice = 400`, `relabel_episode` on) for EVERY candidate neural arm (`transformer-inducer`, `set-inducer`, `set-inducer-group-only`, `gru-inducer`, `flat-mlp-inducer`) AND trained controls (`query-only-prior`, `structure-cue-audit`). | Linear in `H` (`60k = 15x` vs `4k`, `80k = 20x`, `100k = 25x`), x `8` seeds. |
| 2. **Setup & data generation** | Cold table bank `isotopy_split_tables()` (1x), per-seed certified `train_pool` (`2,400` eps) + `train_pool_group_only` (`2,400` eps), per-seed certified `eval_suite` (singles + paired twins + `|V(O, q)|` offline support). | Constant in `H` (x `8` seeds). |
| 3. **Evaluation (singles + pairs)** | Inference + scoring across `3` test families (`Q8`, `Z4xZ2`, `loops`) x (`6` det + `2` ambig singles + `4` paired slices) across all arms at **BOTH** the paired `4k` snapshot AND the locked `H_final` snapshot (`2x` snapshot evals per seed). | Constant in `H` (`2` snapshots x `8` seeds). |
| 4. **Downstream frozen-core execution** | `384` pooled unseen-algebra episodes/seed (`d1_partial_line` + `d2_hop1`) x `4` clean-restart passes (`with_induced` target & retained, `removed_target`, `swapped_target`, `with_exact_solver`) on frozen `220p` `B6b-B` cores at **BOTH** `4k` and `H_final` snapshots. | Constant in `H` (`2` snapshots x `8` seeds). |
| 5. **Offline verification / recount** | Independent `verify` replay: file/NPZ SHA-256 + shape/dtype/range validation, deterministic control replay, explicit core-hash & overlap checks, and full downstream rollout replay for **BOTH** `4k` and `H_final` snapshots. | Constant in `H` (`2` snapshots x `8` seeds). |

- **Cost-limited arm-scoping rule (locked BEFORE pilot/confirmation):**
  - If the 5-arm projection at `H_final` fits within the user-approved GB10 budget, run all `5` neural arms (`transformer-inducer`, `set-inducer`, `set-inducer-group-only`, `gru-inducer`, `flat-mlp-inducer`) + all `13` controls.
  - **If cost limits scope**, freeze **`transformer-inducer` as the sole primary learned arm** (keeping `set-inducer` as optional secondary only if explicitly cost-approved before confirmation) while retaining **all `13` mandatory controls unchanged**. The arm list is frozen before confirmation begins.

## 2. Capped train-family pilot on development seeds (budget & stop rule, `#6474`)

To replace guesswork (e.g., an arbitrary `60k` guess with no convergence evidence) with measured per-slice convergence on untouched development seeds:

- **Development seeds (strictly disjoint from BOTH `I-034` and `X4-R` confirmation):**
  - Pilot training seeds: `PILOT_DEV_SEEDS = (891691, 891692)` (`2` seeds; NEVER `891601–891608`, NEVER `891611–891618`).
  - Pilot fresh check seed: `PILOT_CHECK_SEED = 891695` (train families ONLY).
- **Strict train-family-only data scope:**
  - Pilot training pools AND pilot check suites draw **exclusively** from `isotopy_split_tables()` training strata (`train_groups = {D4, Z8, Z2^3}`, `train_loops` [130], `train_random_latin` [64]).
  - **Zero** access to `val_loops`, `test_Q8`, `test_Z4xZ2`, or `test_loops` (`_assert_train_family_only` enforced on every single and pair episode).
- **Unchanged recipe & hard pilot cap:**
  - Exact unchanged `I-034` mixed plain-CE recipe (`AdamW`, `lr = 3e-3`, `weight_decay = 1e-4`, `batch_size = 64`, `grad_clip = 1.0`, `pool_per_slice = 400`, `relabel_episode` joint state/op relabeling + observation shuffle every step).
  - Hard maximum pilot horizon: **`H_pilot_max = 100,000` steps** per dev seed.
  - Fixed evaluation checkpoint schedule: `PILOT_CKPTS = (1, 4000, 12000, 20000, 28000, 40000, 50000, 60000, 70000, 80000, 90000, 100000)` (post-completed-update).
  - Pilot arms: `transformer-inducer` first (primary); optionally `set-inducer` if included in the cost-scoped candidate list.
- **Mandatory per-slice & paired metrics at EVERY pilot checkpoint (`#6474`):**
  - Fresh train-family single check set (`128` episodes per slice x `6` slices = `768` episodes, exact `16` per value `0..7` on each determined slice):
    - Evaluated **separately for each of the `6` slices** (`depth0_direct`, `d1_7of8`, `d1_partial_line`, `d1_partial_ambig`, `d2_hop1`, `d2_ambig`):
      1. `exact_acc` (determined slices),
      2. `forced_8way_value_acc` (`argmax_{0..7}`),
      3. `commit_rate` (`committed_frac`) and `high_conf_commit_frac` (`>= 0.80`),
      4. `abstain_rate`, `fp_commit_rate`, and `high_conf_wrong_rate` (`ambiguous errors` on `d1_partial_ambig` and `d2_ambig`),
      5. `ce_loss` and `ce_minus_slice_prior` (explicitly computed against that slice's empirical marginal).
  - Fresh train-family paired check set (`32` certified pairs per slice across all `4` paired slices `pair_cf_changed`, `pair_cf_unchanged`, `pair_cf_det_ambig`, `pair_d2_binding_swap`, sampled strictly from train tables):
    - Reports `pair_exact_rate`, `paired_decision_flip_rate` (tracking escape from the `0/32` post-4k regime noted in `#6470`), `swap_exact_rate`, and `untouched_inv_rate`.
- **Pre-declared pilot stop rule & horizon lock rule (frozen BEFORE running pilot):**
  1. **Per-seed convergence criterion at checkpoint `H`:**
     - Each of `d1_7of8`, `d1_partial_line`, and `d2_hop1` reaches `exact_acc >= 0.95` (OR reaches `>= 0.90` with `< 0.005` gain across two consecutive `10k` intervals), AND
     - Both `d1_partial_ambig` and `d2_ambig` reach `abstain_rate >= 0.95` AND `high_conf_wrong_rate <= 0.01`, AND
     - Train-family `pair_cf_changed` reaches `pair_exact_rate >= 0.95`.
  2. **Early stop during pilot (saves compute without changing selection):**
     - Stop a pilot arm early if BOTH dev seeds `891691` and `891692` satisfy the convergence criterion at two consecutive checkpoints (`H - 10k` and `H`).
     - **Abort / do-not-confirm rule:** If at `H = 60,000` `d2_hop1` `exact_acc < 0.20` on BOTH dev seeds, OR if at `H_pilot_max = 100,000` no arm satisfies the convergence criterion on BOTH dev seeds, **STOP and redesign** — do NOT launch a confirmation run.
  3. **Fixed confirmation horizon lock (`H_final`):**
     - Let `H_conv` be the earliest checkpoint in `PILOT_CKPTS` where every selected confirmation arm meets the convergence criterion on BOTH dev seeds.
     - Lock ONE fixed confirmation horizon: `H_final = min(H_pilot_max, H_conv + 10000)` (one `10k` safety margin above dev convergence to absorb cross-seed escape-step variance).
     - Record `H_final`, the frozen arm list, control budgets, and pilot receipts SHA-256 BEFORE unlocking confirmation seeds `891611–891618`.

## 3. Frozen confirmation protocol (`X4-R` / `I-034b`)

Once cost projection + pilot lock `(frozen_arms, control_budgets, H_final)` and the user approves the confirmation run:

- **Unchanged mixed CE recipe & control budgets:**
  - Every confirmed learned arm trains with the exact unchanged `I-034` mixed plain-CE recipe (`AdamW lr = 3e-3`, `weight_decay = 1e-4`, `batch_size = 64`, `grad_clip = 1.0`, `pool_per_slice = 400`, shared deterministic batch stream per seed, `relabel_episode` augmentation).
  - **Frozen control budgets:** Deterministic controls (`exact-solver`, `observed-only`, `always-abstain`, `missing-symbol`, `endpoint-copy`, `one-round-join`, `prefix-coverage`, `op-overlap-copy`, `value-blind-skeleton`, `per-stratum-majority`) are step-independent; `shuffle-ablation` evaluates the frozen primary learned arm's checkpoint at each evaluated snapshot (`4k` and `H_final`); trained audit controls (`query-only-prior`, `structure-cue-audit`) train on the **same matched horizon** (`4k` snapshot for the paired `4k` evaluation, `H_final` snapshot for the confirmation `H_final` evaluation) so controls are never under-trained relative to learned arms.
- **Paired `4k` + `H_final` snapshots on EVERY fresh trajectory (`#6474`):**
  - On each fresh seed `s in 891611..891618`, save TWO checkpoints from the **same single training trajectory**:
    1. `step = 4,000` (paired `I-034`-budget baseline on the exact same fresh seed, pool, and bound `B6b-B` core),
    2. `step = H_final` (the sole pre-registered confirmation checkpoint deciding Stage A and Stage B gates).
  - Evaluate BOTH snapshots ONLY after lock. **Zero best-checkpoint selection:** intermediate checkpoints (`1..H_final - 1` other than the paired `4k` baseline) are NOT evaluated on held-out test families.
- **Original all-seed validity & `>= 7/8` Stage A / Stage B gates (unchanged from `docs/exp-ec6.md`):**
  - `run_valid = true` requires `_evaluate_seed_controls` valid on **all `8/8` confirmation seeds** at `H_final` (and separately logged at `4k`), plus `exact-solver` passing Stage B on `8/8` seeds.
  - **Stage A (`>= 7/8` fresh seeds per arm at `H_final`):** `>= 95%` exact on `d1_7of8`, `d1_partial_line`, `d2_hop1` per unseen family; `>= 95%` abstain and `<= 1%` high-conf wrong on `d1_partial_ambig` and `d2_ambig`; `>= 95%` pair-exact on all `4` paired panels; downstream `>= 95%` joint at `d1–8` on frozen `B6b-B` cores with `0` retained regressions.
  - **Stage B (`>= 7/8` fresh seeds per arm at `H_final`):** Stage A PLUS `>= 95%` exact at EACH multi-hop depth `d2_hop2`, `d2_hop3`, `d2_hop4` per unseen family.
  - Report raw `threshold_pass` separately from `x4r_valid_pass = run_valid and threshold_pass`, and report paired `H_final - 4k` per-seed deltas descriptively alongside `H_final` gate verdicts.

## 4. Explicit fresh seed -> verified `I-032` `B6b-B` core binding (`#6474`, `#6478`)

**Critical implementation requirement (`slrn/ec6_run.py:547ff, 732, 1643ff`):**
In `I-034`, `ec6_run.py` reused the same integer `plan["seed"]` for model/pool/eval RNG AND for `_load_frozen_core(core_root, core_arm, seed, ...)`. Because `I-032` Stage 2 trained verified `B6b-B` cores on seeds `891601–891608`, `X4-R` MUST decouple `plan["seed"]` (`891611–891618`, controlling model initialization, train pools, batch stream, eval suite, and downstream graphs) from `plan["core_seed"]` (`891601–891608`, identifying the frozen `I-032` `B6b-B` checkpoint), and verify BOTH `core_seed` and exact SHA-256 hashes in `plan.json` and `recount_seed_cell`.

**Bound `I-032` Stage 1 / Stage 2 manifests (from `docs/results/ec4-phaseB-2026-12-28/README.md`):**
- `I-032` Stage 1 64-cell manifest SHA-256: `c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a`
- `I-032` Stage 2 56-cell `report.json` manifest SHA-256: `1fae126b89a5c59380ccb0bf561742a3c13a864891c2cd1d88fa9b89f35be92b`
- `I-032` Stage 2 56-cell `final.pt` manifest SHA-256: `3ac811364e517da7062d7a9b4f1a31b0423580fcfddc43c6990be3219f634fed`

**Locked 1-to-1 fresh seed -> frozen `B6b-B` (`220p`) core binding table:**

| Confirmation `seed` | Bound `core_seed` | `I-032` cell name | `I-032` `report.json` SHA-256 | `I-032` `final.pt` SHA-256 |
| --- | --- | --- | --- | --- |
| `891611` | `891601` | `ec4-s2-891601-B6b-B` | `f749e4b0b4b28622ce8e5fbf4288d140486d133b932f2e601d58fcb1f4404f4c` | `10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d` |
| `891612` | `891602` | `ec4-s2-891602-B6b-B` | `525726fcb4c0fbed164f0d9958043835ddb95af2cefab7a79f948c439be2f745` | `3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa` |
| `891613` | `891603` | `ec4-s2-891603-B6b-B` | `90511637ed6442a12c59c58d12b36972cbef9f95308cb40929f3743e19c09d0d` | `f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1` |
| `891614` | `891604` | `ec4-s2-891604-B6b-B` | `06e19296a7414d5cab71e312888d54b5ecbce622285a8ecdf0946082e8ffc93a` | `7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395` |
| `891615` | `891605` | `ec4-s2-891605-B6b-B` | `6a02c2d96dbcb7ae64ff8e2897d592b133be4723ecf648ebd2c8e661066c2361` | `175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc` |
| `891616` | `891606` | `ec4-s2-891606-B6b-B` | `b9173660f7abd79e99aa7690f0de3e2f327329b727d2c35d015c03e1e1b4f8ef` | `f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86` |
| `891617` | `891607` | `ec4-s2-891607-B6b-B` | `092fa84a1f12a3458228f7ab0a08386eb8e3e42d9cd208449e47cb3eae4a918e` | `77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d` |
| `891618` | `891608` | `ec4-s2-891608-B6b-B` | `52ba5b8d6efec5921de5a474e1e889cca696d2160ee7ea74ef987fbe3ccd6e8e` | `7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3` |

## 5. Evaluation reservation, disjointness, overlap check, & `ec6.py:84` fixed-bank scope (`#6474`)

### Strictly disjoint seed blocks

| Role | Reserved seeds | Allowed table families | Status |
| --- | --- | --- | --- |
| Historical `I-034` (`e70b768`) + `ec6_diag` (`a4c3dba`) | `891601–891608`, `891699` | Historical run + train-only diag | Closed / excluded from `X4-R` |
| `X4-R` train-family pilot (dev) | `891691–891692` (check `891695`) | Train families ONLY | Disjoint from confirmation |
| `X4-R` CPU calibration | `891693` (bound to `core_seed=891601`) | Calibration only | Disjoint from confirmation |
| `X4-R` GB10 cost projection | `891694` (bound to `core_seed=891601`) | Timing only | Disjoint from confirmation |
| `X4-R` confirmation | `891611–891618` (bound to `891601–891608`) | Untouched held-out eval episodes/pairs/graphs | **Reserved — untouched until lock** |

### Mandatory automated overlap check (enforced in `calibrate-cpu` and `verify`)

Before confirmation runs and again during offline `verify`, compute exact SHA-256 canonical fingerprints for:
1. Every single eval episode `(family, slice_name, query, tuple(obs), target)`,
2. Every paired eval episode `(family, slice_name, side_a_canonical, side_b_canonical)`,
3. Every downstream routed graph `(episode_fingerprint, target_graph_nodes_edges_ops, retained_graph_nodes_edges_ops)`.

Assert **strict `0` intersection** between the confirmation seed block (`891611–891618`) and EVERY non-confirmation seed block (`I-034` `891601–891608`, pilot `891691–891692`/`891695`, calibration `891693`, projection `891694`), AND assert zero duplicate seeds within or across blocks. Any non-zero overlap fails calibration/verification immediately (`run_valid = false`).

### Explicit `slrn/ec6.py:84` fixed test-table-bank scope caveat (`#6474`)

`slrn/ec6.py:84` (`isotopy_split_tables()`) deterministically fixes the held-out order-8 algebra bank: `test_Q8` (`1` group), `test_Z4xZ2` (`1` group), and `test_loops` (`52` pairwise non-isotopic non-associative loops from `ec2.nonassoc_loop_splits()["test"]`, zero isotopy overlap with train). Because this underlying table bank is fixed across `I-034` and `X4-R`:
- Fresh confirmation seeds `891611–891618` establish **fresh untouched episodes, pairs, relabelings, observation shuffles, and downstream graphs on the SAME held-out algebra worlds** (which are never touched during the train-family-only pilot).
- `X4-R` will **NOT** claim evaluation on a newly sampled algebra bank. Any future claim of generalization to a separately drawn untouched loop bank requires generating a new, isotopy-disjoint held-out table bank outside `ec6.py:84`.

## 6. Execution gate sequence (strictly sequential — no shortcuts)

1. Review and approve this design plan (`docs/plan/x4r-i034b-plan.md`).
2. Implement `X4-R` pilot + confirmation runner (with `core_seed` decoupling, paired `4k` + `H_final` snapshots, per-slice pilot metrics, and automated overlap check) and pass `@codex-reviewer` code review.
3. Run CPU calibration (`seed 891693`) and GB10 itemized 5-component cost projection (`seed 891694`, `--device cuda`).
4. Run capped train-family pilot (`DEV_SEEDS = 891691–891692`, `<= 100k` steps) -> lock ONE `(frozen_arms, control_budgets, H_final)` (or abort/redesign if convergence fails).
5. Only after user go on the locked `(frozen_arms, control_budgets, H_final)` and projected GPU cost: execute confirmation on fresh reserved seeds `891611–891618`, verify `run.jsonl == audit.jsonl`, and record results in Atlas.
