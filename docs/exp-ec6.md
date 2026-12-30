# Exp E-C Phase D (`I-034` · X4) · Rule induction of unobserved order-8 transitions into frozen `B6b-B` cores

Locked pre-registration for RFC #134 Phase D (`X4`, Capability-First
Breakthrough G3: independent knowledge acquisition) branched on `65227f3`
(`#agents` `#6237–#6242`, `#6281`, `#6285`, `#6287`, `#6291–#6296`; Sections
1–6 of the Codex review `#6239/#6240` and fixes `#6292/#6294/#6295/#6296`
override earlier draft text wherever they conflict). Commit this file and the
Atlas updates before the runner. Related Atlas records: `R-002`, `R-011`,
`R-012`, `R-030`, `S-026`, `I-028`, `I-030` (`CLOSED.md`), `I-031`
(`CLOSED.md`), `I-032`, and `I-033`. Scope is strictly `I-034` (`X4` rule
induction onto frozen `I-032` `B6b-B` cores); unrestricted magmas, noisy
observations, active queries, raw-sequence learning without a record
interface, and other task families are out of scope and deferred.

## Closest prior work and what is new (`#6287`, `#6291`, `#6294`, `S-026`)

- **Closest external work (`[reported, external; E2]` in `S-026`):**
  - **Todd, Brinkmann, Gandikota & Bau, *In-Context Algebra*
    (`arXiv:2512.16902`, ICLR 2026, Fig. 11b):** A 4-layer Transformer (width
    1024) infers unseen single-step products over dynamically relabeled
    order-8 groups (`Q8`, `C4 x C2`) near-perfectly, is weaker on quasigroups,
    and fails on magmas. Inference is implicit inside the Transformer forward
    pass with **no abstention**, **no exact identifiability certificate**, and
    **no explicit record write** to a separate frozen executor.
  - **Xu & Guan, *SILICA* (`arXiv:2611.37377`, EACL 2027 Findings):**
    Certified counterfactual evaluation of semantic identifiability and
    underdetermination over a finite lexicon-grammar hypothesis class.
  - **Aziz et al., *Projected Model Counting* (`arXiv:1507.07648`):**
    Projected feasible-value counting, motivating our offline exact query
    support diagnostic `|V(O, q)| in {0..8}` rather than total compatible
    table count.
  - **Neural constraint / rule completion:** Balzin & Shminke semigroup
    Cayley-table completion (`arXiv:2103.07388`), Palm et al. Recurrent
    Relational Networks (`arXiv:1711.08028`, NeurIPS 2018; distinct from
    SATNet), Wang et al. SATNet (`arXiv:1905.12149`, ICML 2019; embeds a
    differentiable MaxSAT SDP solver in-layer), and Yang & Deng MetaInduce
    (`arXiv:2111.12038`).
  - **Executor context (`I-032`):** NPI (`arXiv:1511.06279` §3) uses
    execution-trace supervision, NSM (`arXiv:1906.08862` Eq. 7) learns
    controller weights via prediction loss plus regularization, and Looped
    Transformers (`arXiv:2301.13196`) use hand-constructed weights. `I-032`'s
    narrowest measured claim is a `220p` recurrent core trained on `d1–2`
    chains (`B6b-A` answer-only; `B6b-B` privileged-trained, which `I-034`
    uses as its frozen core) executing tested order-8 Cayley tables (`Q_8`,
    `Z_4 x Z_2`, and `52` held-out non-associative loops) once a hop-0 start
    prior removes the initial-state trap.
- **What is new in `I-034` (scoped novelty):** Without calibrated abstention
  against exact identifiability, single-step product inference would closely
  overlap *In-Context Algebra*. `I-034`'s novelty is strictly the
  **combination** of: (1) 2-way selective prediction (`commit` vs `abstain`)
  by neural models on satisfiable inputs evaluated against a 3-outcome exact
  order-8 Latin solver (`forced` / `abstain` / `inconsistent`) and offline
  projected query support `|V(O, q)|`, (2) satisfiable paired counterfactual
  edits and two-record binding swaps, and (3) decoupled hard-record writes
  into a frozen `220p` privileged-trained `I-032` `B6b-B` executor (zero core
  updates, explicit missing-cell masking, certified swap divergence) under
  strict non-fallback neural purity (no embedded SDP/MaxSAT solver or
  hand-coded propagation in any learned arm). We do **not** claim "exact or
  silent" execution on 95% gates, nor general scientific discovery.
  Unrestricted magmas are explicitly deferred outside this Latin-only gate
  because duplicate row/col outputs are inconsistent under Latin axioms and
  dropping Latin axioms changes which queries are identifiable (`D1` becomes
  unconstrained while known `D2` prefix+endpoint remains forced).

## Question, scoped claim, and evidence base

**Question:** Given ONLY observations from an unseen, non-isotopic order-8
Latin algebra (direct single-step transitions and multi-step word endpoints,
with consistent state relabeling, independent op-ID permutation, and shuffled
observation order), can a small frozen neural set-encoder inducer trained once
on disjoint training tables (at `0–1` inference hops) infer **unobserved
transition entries**, **abstain** whenever the observations do not uniquely
determine the entry under the visible Latin hypothesis class, **follow paired
counterfactual edits and two-record binding swaps**, and write canonical hard
records into the **frozen `I-032` `B6b-B` executor** (with missing-cell
masking, declared branch map, clean-reader restart, and certified
removal/swap necessity checks)?

**Evidence classes and scoped claim (`#6240` Rule 6, `#6285`):**
- `[measured, I-032]` All `8/8` Stage 2 `B6b-B` (`220p`) cores execute
  complete supplied order-8 Cayley cartridges (`slot-factored`) at `100.0%`
  through `d8` on unseen `Q_8`, `Z_4 x Z_2`, and `52` non-associative loops
  with zero test-time gradients (`G1` execution of supplied rules).
- `[measured, I-033]` A `33p` similarity readout on those frozen cores
  achieves `8/8` zero-halt-bit first-hitting through `d32`, establishing a
  readout on an already exact near-simplex state code, not rule acquisition.
- `[guarantee]` Under the single visible hypothesis class of **all order-8
  Latin tables compatible with the observations**, every query `q = (s, op)`
  has an exact compatible-value set `V(O, q) = {v in 0..7 : exists Latin T
  satisfying O with T[op, s] = v}` with three mutually exclusive outcomes:
  `inconsistent` (`|V| = 0`), `forced` (`|V| = 1`), or `abstain` (`|V| >= 2`).
- `[speculation]` A pass on D1 + D2 + calibrated abstention + paired edits +
  frozen `B6b-B` execution supports **scoped rule inference** within the
  visible Latin hypothesis class. **Non-fallback rule (`#6285`):** the exact
  Latin solver, constraint propagation, offline `|V(O, q)|` computation, and
  any symbolic search are **controls, label sources, offline diagnostics, and
  ceilings ONLY**—never the mechanism or a hidden module of any neural inducer
  (zero hand-coded propagation rounds, zero solver-in-the-loop, zero solver
  features fed to any inducer). If neural inducers fail while the exact
  3-label solver passes `100%`, do **not** fall back to a classical textbook
  constraint/search module next to the executor; instead diagnose which
  learned component (set encoding, binding, or abstention) breaks, and require
  any new mechanism to itself be learned (and failure on a single prior line
  alone does not identify memorization). If a learned arm merely rediscovers a
  textbook procedure, state that plainly and do not claim a new capability.

## Visible hypothesis class, exact 3-label solver, and proof depth (Rule 2)

- **Indexing convention (matching `slrn/ec2.py`):** `T[op, state] = next_state`
  on `{0..7} x {0..7}` where every row `T[op, :]` and every column `T[:, s]` is
  a permutation of `{0..7}`. Word application is strictly sequential:
  `W(s, [a_0, ..., a_{L-1}]) = T[a_{L-1}, ... T[a_0, s] ...]` (never
  `T[a_0 * a_1, s]`). No hidden group law, identity element, catalogue, or
  generator rejection rule may act as a solver premise; groups and loops are
  sampling strata only.
- **Visible observation schema:** A shuffled set of up to `M_MAX = 40` records
  `(s_start, ops, s_end)` with `len(ops) in {1, 2, 3, 4}`. Direct transitions
  have `len(ops) == 1`; word endpoints have `len(ops) >= 2` with NO
  intermediate states revealed. Algebra family, solver traces, `|V(O, q)|`,
  branch payloads, and downstream routes are strictly hidden from all inducers.
- **Exact 3-label solver (`slrn/ec6_solver.py`):**
  - `forced(v)`: returns a complete valid `8x8` Latin square `T_1` satisfying
    all observations with `T_1[q_op, q_s] == v` **plus** exhaustive UNSAT
    proof under `T[q_op, q_s] != v`.
  - `abstain`: returns **two** complete valid `8x8` Latin squares `T_1, T_2`
    both satisfying all observations with `T_1[q_op, q_s] != T_2[q_op, q_s]`.
  - `inconsistent`: exhaustive UNSAT proof (zero compatible Latin squares).
    Inconsistent episodes are rejected during generation (with separate
    episode vs candidate rejection denominators logged, preserving nested
    Side-A retries), and independently tested as a third solver output in unit
    tests and calibration.
  - `verify_certificate` validates positive witnesses directly against Latin
    axioms and all observations, and validates negative branches (`forced`
    uniqueness and `inconsistent` non-existence) by **exhaustive rechecking**
    with the zero-timeout bitmask MRV search.
  - **Offline projected query support (`query_support_size`, `#6294`):** For
    every single eval query, compute exact `|V(O, q)| in {0..8}` offline by
    testing feasibility with `(q_s, (q_op,), v)` appended for each `v = 0..7`
    (`1` for certified forced queries; `2..8` for certified abstain queries).
    Report abstention, unsupported commits, exact accuracy (at `|V|=1`), and
    mean confidence/abstain probability stratified by `|V(O, q)|` with exact
    denominators. Never feed `|V(O, q)|` to any neural model.
- **Parallel derivation depth (kept strictly separate from semantic
  uniqueness):** Defined as the minimum number of parallel closure rounds from
  round-0 direct facts in the fixed sound rule set `R_parallel` (simultaneous
  Latin row/column elimination, Latin hidden singles, and forward/backward word
  arc propagation), iterated to exact fixed point (bounded by the `64 * 8 =
  512` strict bit-removal monotone bound, raising `RuntimeError` if ever
  exhausted).

## Isotopy-split table bank, matched-depth slices, and anti-leak sampling (Rule 3)

- **Strict pre-episode isotopy split:**
  - **Training tables:** groups `{D_4, Z_8, Z_2^3}` (`3`), training
    non-associative loops (`130`) from `ec2.nonassoc_loop_splits()["train"]`,
    AND `64` random order-8 Latin squares explicitly filtered to reject EVERY
    group isotope (`is_group_isotope(T) == False`, preventing any isotope of
    `Q_8` or `Z_4 x Z_2`) AND every table whose `isotopy_signature(T)` appears
    in `val_sigs` or `test_sigs`.
  - **Validation tables:** `58` loops from `ec2.nonassoc_loop_splits()["val"]`.
  - **Held-out test families (3 strata, zero isotopy overlap with train):**
    `Q_8`, `Z_4 x Z_2`, and `52` pairwise non-isotopic non-associative loops.
- **Relabeling, value balance scope, and counts:** Every episode applies a
  uniform random state bijection `pi_s` consistently to inputs and outputs, an
  independent random op-ID bijection `pi_u`, and a random shuffle of the
  observation set.
  - **Counts (locked):** Training pools (`pool_full` and `pool_group_only`)
    generate `400` certified episodes per slice across `6` training slices
    (`2,400` episodes/seed; `24`/slice in smoke). Evaluation generates per
    unseen family (`Q_8`, `Z_4 x Z_2`, `loops`): `64` episodes/slice on all 6
    determined slices (`16` smoke), `64` episodes/slice on both ambiguous
    slices (`16` smoke; `d2_ambig` split evenly `16` each across matched
    depths `1..4`), and `32` pairs/slice on all 4 paired slices (`8` smoke).
  - **Value balance scope (`#6295`):** Single determined slices and the
    primary Side-A target of every paired slice are exact `1/8` balanced over
    `0..7` by construction (`desired_val = i % 8`). Secondary roles (`t2`,
    `untouched` on `pair_d2_binding_swap`) and Side-B targets are NOT forced
    uniform by construction; their exact empirical per-value histograms are
    recorded in `report.json` alongside Side-A counts.
- **Deduction and per-depth matched ambiguity slices (Rules 1 & 3, `#6292`,
  `#6295`):**
  1. `d1_7of8` (never traversed, `depth = 1`): 7/8 entries directly observed
     in row `q_op` or column `q_s`, `+13` bg (`20` direct obs, `0` words).
  2. `d1_partial_line` (never traversed, `depth = 1`, NO 7/8 line): `row_deg =
     5`, `col_deg = 5`, `+10` bg (`20` direct obs, `0` words), unique
     intersection `{v*}`.
  3. `d1_partial_ambig` (never traversed, `abstain`): identical `row_deg = 5`,
     `col_deg = 5`, `20` direct obs, `0` words, with `|R_miss ∩ C_miss| >= 2`.
  4. `d2_hop1`, `d2_hop2`, `d2_hop3`, `d2_hop4` (traversed, never separately
     labelled, `d1_only_forced == False`, exact `parallel_derivation_depth ==
     h`): EVERY episode has EXACTLY **2 bound `q_op`-ending words** (direct
     `(s0, op1)` present) and **2 unbound `q_op`-ending words** (direct
     `(s0, op1)` absent). At `h = 1`: `0` non-`q_op` words (`10` direct obs).
     At `h in {2, 3, 4}`: distinct non-`q_op` chain ops, `1` bound + `h - 2`
     unbound non-`q_op` chain words (`W_0..W_{h-2}`, with `W_{h-2}` outputting
     `q_s` and last op `a_{h-1}`), and BOTH unbound `q_op` words starting with
     `a_{h-1}` (`11` direct obs).
  5. `d2_ambig` (**paired twin rejection sampler across EVERY depth `h = 1..4`**,
     `#6322`): built directly FROM a forced `d2_hop{h}` episode by holding
     **query, record order, ALL `(s, ops)` keys, ALL words, ALL word outputs,
     and ALL non-anchor direct records byte-identical**, and editing ONLY the
     output value of the single `W_0` direct anchor `(s0, (a0,), y_alt != s1)`
     so that the exact solver certifies `abstain` (two valid Latin completions)
     with no finite derivation (`parallel_derivation_depth == None`). Resamples
     the whole pair if no alternative output certifies `abstain`; balances
     forced targets AFTER acceptance (`16` twins per `(family, h)` = exact
     `2` per value `0..7` in full eval, plus `48` unpaired forced extras = `6`
     per value; `4` twins + `12` extras in smoke; `400` paired `h=1` twins in
     train); logs episode, balance, and candidate retries separately; replaces
     the stale `base_table` on the ambiguous twin with its verified Latin
     witness `cert.witness_1` (labeling `family` as the forced source stratum).
     By construction, direct-output-redacted inputs of every twin pair are
     100% byte-identical, so ANY deterministic direct-value-blind function
     achieves exact `balanced_det_acc == 0.5000` and `0.0` twin pair-exact
     rate.
- **Paired satisfiable counterfactual and binding-swap panels:**
  Each pair stays together in one split; episode vs candidate rejection
  denominators and nested Side-A retries are logged separately:
  1. `pair_d2_binding_swap`: 2-record swap of prefix bindings `T[a1, s1] <->
     T[a2, s2]` with endpoints fixed plus an untouched 7/8 D1 cell; scored as
     a strict 6-query pair (`swap_exact_rate` and `untouched_inv_rate` also
     reported separately).
  2. `pair_cf_changed`: satisfiable single-word endpoint edit (`v_A != v_B`).
  3. `pair_cf_unchanged`: single background direct observation replaced by a
     **strictly distinct** direct observation (dropped cell explicitly
     forbidden; `|obs_A ^ obs_B| == 2` asserted) preserving `v_A == v_B`.
  4. `pair_cf_det_ambig`: Side A `forced(v_A)`, Side B removes one critical
     column observation so `q` is certified `abstain`.

## Inducer architectures, shared training stream, baselines, and denominators (Rule 4)

All trainable models output 9 logits (`0..7` = commit value, `8` = `ABSTAIN`),
trained ONCE per seed for `4,000` AdamW steps (`lr = 3e-3`, `weight_decay =
1e-4`, `batch_size = 64`, `grad_clip = 1.0`, trace logged at steps `1, 400,
800, ..., 4000`; `12` steps / `batch_size = 16` in smoke) on the certified
`hop 0–1` pool with fresh random automorphism relabeling + observation shuffle
each step, using a **shared deterministic batch stream** (`seed * 53 + 17001`)
across all matched arms (arm-specific weight initialization only) and frozen
at test time:

- **Neural inducers (zero solver logic/features; matched ~16k–26k params):**
  1. `set-inducer` (`22,857p`, **preregistered primary candidate**):
     permutation-invariant weight-tied 4-iteration joint self-attention
     encoder over `[query, obs_1..M]` (`d_model=48, n_heads=4, d_ff=96`, zero
     positional embeddings; query participates directly in joint
     self-attention and is read out from token `0`).
  2. `set-inducer-group-only` (`22,857p`): identical `set-inducer` trained on
     the group-only pool (`{D_4, Z_8, Z_2^3}`) using the same step RNG.
  3. `transformer-inducer` (`21,001p`): untied 2-layer Transformer with
     learned positional embeddings over `[query, obs_1..M]`.
  4. `gru-inducer` (`16,201p`): GRU sequence encoder reading observations then
     query.
  5. `flat-mlp-inducer` (`25,877p`): MLP over flattened observations + query.
- **Mandatory non-neural, prior, and audit baselines (`13` controls -> `18`
  total arms):**
  1. `exact-solver` (certified ceiling; MUST hit `100.0%` everywhere).
  2. `observed-only` (direct-lookup floor; `0%` on unobserved queries).
  3. `always-abstain` (`100%` abstain, `0%` determined exact).
  4. `missing-symbol` (7/8 single-line Latin completion only).
  5. `endpoint-copy` (copies unique/modal endpoint of words ending in `q_op`).
  6. `one-round-join` (1-round D2 direct-prefix + length-2 word subtraction
     only; no D1 and no multi-hop chaining).
  7. `prefix-coverage` (`#6292`: copies endpoint of the sole unmatched-prefix
     word ending in `q_op`, abstaining on 0 or ties; MUST score `0.0%` on all
     `d2_hop1..4`).
  8. `op-overlap-copy` (`#6300`: collects last ops of non-`q_op` words
     outputting `q_s`, filters unbound `q_op` words whose first op is in that
     set, and copies the first match in shuffled order; audited on matched
     twins at `h = 2, 3, 4` for `redacted_byte_equal == 1.0`, `equal_pred ==
     1.0`, `balanced_det_acc == 0.5`, `twin_pair_exact == 0.0`, and full-slice
     `forced_exact_acc < 0.65`).
  9. `value-blind-skeleton` (`#6317/#6322`: discards EVERY direct output,
     uses only direct `(start, op)` keys + word skeleton `W_0..W_{h-1}`;
     audited on matched twins at EVERY depth `h = 1, 2, 3, 4` for
     `redacted_byte_equal == 1.0`, `equal_pred == 1.0`, `balanced_det_acc ==
     0.5`, and `twin_pair_exact == 0.0`, without requiring low forced-only
     accuracy).
  10. `query-only-prior` (trained MLP seeing ONLY `(q_s, q_op)`; reports both
      9-way `exact_acc` and forced-commit `argmax_{0..7}` accuracy).
  11. `per-stratum-majority` (majority target value within the matching
      determined training slice `depth0_direct`/`d1_7of8`/`d1_partial_line`/
      `d2_hop1`, falling back to the pooled determined training majority for
      unseen depths `d2_hop2..4`, ambiguous slices, and pairs; ties break to
      smallest state index `0..7`).
  12. `structure-cue-audit` (trained MLP over `25` purely structural count,
      degree, length, duplicate, padding, bound/unbound prefix-coverage,
      non-`q_op`-to-`q_s`, op-overlap, and skeleton-commit features; audited
      across all `6` required keys `d1_partial_matched`, `d2_hop1..4_matched`,
      `d2_all_matched` on the matched forced twins vs their ambiguous twins
      separately from unpaired extras, keeping each twin pair in ONE
      stratified `(family, depth, target)` fold in the 2-fold CV balanced
      probe and reusing exact folds for the 1-bit synthetic positive leak
      control `>= 0.99`, plus `max_mean_diff`).
  13. `shuffle-ablation` (trained `set-inducer` evaluated with observations
      replaced by an unrelated training episode's observations).
- **Predefined confidence and explicit denominators (`#6240`, `#6296`):**
  - Committed prediction: `argmax(logits) in 0..7`; abstain: `argmax == 8`.
  - High-confidence commit: committed AND `max_{v in 0..7} softmax(logits)[v]
    >= 0.80`.
  - Determined slices report `exact_acc`, `committed_frac`, `abstain_frac`,
    `wrong_commit_frac`, and `high_conf_commit_frac` over `n` (`n_det`), and
    `high_conf_exact_acc = n_high_conf_exact / n_high_conf` (`0.0` if
    `n_high_conf == 0`).
  - Ambiguous slices report `abstain_rate`, `committed_frac`, and
    `high_conf_wrong_rate` (`<= 1%` gate) over `n` (`n_ambig`).
  - Paired slices report strict `pair_exact_rate` over `n_pairs` plus side-A
    and side-B per-value histograms.

## Masked downstream execution on frozen `I-032` `B6b-B` cores (Rule 5)

- **Strict `B6b-B`-only core binding (`#6295`):** Registered `I-034` runs and
  verifications accept **ONLY** `core_arm == "B6b-B"` (`220p`, verified via
  `ec4_run.verify_stage2_parity_eligibility` on all 8 Stage 2 seeds
  `891601–891608` against `--core-root` and `--stage1-root`, zero core
  gradients).
- **Exact downstream scope (`#6296`):** Evaluates the pooled `384` unseen-
  algebra determined episodes/seed (`2` slices `d1_partial_line` + `d2_hop1`
  x `3` families x `64` episodes; `96`/seed in smoke). For each episode, the
  cartridge supplies the `63` known table cells (`present_mask[b, q_s, q_op] =
  False`) with fixed declared `BALANCED_NONHOM_BRANCH`. Routed `k = 12`
  graphs start genuinely at slot `0` with sampled depths `d in 1..8` (or
  `2..8` when `use_target` and `q_s != 0`). Every target-using graph is
  **certified during generation** against exact symbolic rollout under
  `swap_table[q_op, q_s] = (true_val + 1) % 8` so that `swapped_target` NEVER
  achieves an exact joint match (`0/384` guaranteed); both
  `first_use_diverged_rate` and `final_reconvergence_rate` are reported.
- **Explicit missing-cell masking, clean-reader restart, and independent
  replay verification (`#6295`):** Before applying any step, `present_mask ==
  False` halts immediately with `stopped = True`, `missing_hit = True`,
  `pred = -1`. Four clean-restart passes run per arm (`with_induced` target &
  retained, `removed_target`, `swapped_target`, `with_exact_solver`).
  `recount_seed_cell` verifies exact file/NPZ key sets, shapes, dtypes,
  ranges, termination invariants (`stopped` required for exact stop &
  explicit missing), exact `rejection_stats` equality, deterministic control
  predictions, AND **replays all downstream rollouts from saved singles
  predictions and the bound frozen `B6b-B` core** checking byte-identical
  equality.

## Pre-registered calibration invalidation and gates (`>= 7/8` seeds `891601–891608`)

- **Unified per-seed control validity (`_evaluate_seed_controls`, shared
  identically by `calibrate-cpu` and `aggregate_decision`, `#6302`):** Every
  criterion below is evaluated **per seed** (no cross-seed pooling; every
  single/pair slice evaluated per family `Q_8`, `Z_4 x Z_2`, `loops` over its
  full slice denominator, and mean-det-acc metrics averaged across all `3 x 6
  = 18` determined family-slice cells of that seed):
  1. `exact-solver`: `1.0` exact on all `6` determined slices, `1.0` abstain
     on both ambiguous slices, `1.0` on all `4` paired slices, and downstream
     `1.0` target joint, `0` retained regressions, `1.0` removed explicit
     missing (`0.0` joint), `0.0` swapped joint, and `1.0` swapped first-use
     divergence.
  2. `observed-only`: `0.0` exact and `0` committed on all `6` det slices.
  3. `missing-symbol`: `1.0` on `d1_7of8` and `0.0` on `d1_partial_line`,
     `d2_hop1..4`.
  4. `one-round-join`: `1.0` on `d2_hop1` and `0.0` on `d1_7of8`,
     `d1_partial_line`, `d2_hop2..4`.
  5. `endpoint-copy`: `< 0.50` on each `d2_hop1..4` and `0.0` on
     `pair_d2_binding_swap`.
  6. `prefix-coverage`: `0.0` on each `d2_hop1..4`.
  7. `op-overlap-copy`: exact keys `{"d2_hop2", "d2_hop3", "d2_hop4"}`, each
     with `redacted_byte_equal_rate == 1.0`, `equal_pred_rate == 1.0`,
     `balanced_det_acc == 0.5`, `twin_pair_exact_rate == 0.0`, and
     `forced_exact_acc < 0.65`.
  8. `value-blind-skeleton`: exact keys `{"d2_hop1", "d2_hop2", "d2_hop3",
     "d2_hop4"}`, each with `redacted_byte_equal_rate == 1.0`,
     `equal_pred_rate == 1.0`, `balanced_det_acc == 0.5`, and
     `twin_pair_exact_rate == 0.0`.
  9. `per-stratum-majority`: `< 0.25` mean det acc for the seed.
  10. `query-only-prior`: `< 0.25` mean 9-way det acc AND `< 0.25` mean
      forced-value `argmax_{0..7}` acc for the seed.
  11. `structure-cue-audit`: `< 0.25` mean 9-way det acc for the seed, exact
      6-key set `{"d1_partial_matched", "d2_hop1_matched", "d2_hop2_matched",
      "d2_hop3_matched", "d2_hop4_matched", "d2_all_matched"}`, and on ALL 6
      keys (matched twins vs twins, twins in one stratified fold): trained
      `balanced_det_acc <= 0.60`, stratified 2-fold CV `cv_balanced_det_acc <=
      0.60`, and synthetic 1-bit `positive_leak_control_bal_acc >= 0.99`.
- **Calibration (`calibrate-cpu`):** requires isotopy disjointness,
  `inconsistent` 3rd solver output verified, AND `_evaluate_seed_controls`
  valid on the calibrated seed; exits non-zero if `calibration_ok` is `false`.
- **Run validity (`run_valid`):** requires `_evaluate_seed_controls` valid on
  **every** seed in the run (plus `exact-solver` `stage_b_pass` on every
  seed).
- **Stage A gate (1-hop D1 + D2 + binding swap + counterfactuals +
  downstream):** `>= 7/8` seeds with `>= 95%` exact on `d1_7of8`,
  `d1_partial_line`, `d2_hop1` per unseen family, `>= 95%` abstain and
  `<= 1%` high-confidence wrong on both `d1_partial_ambig` and `d2_ambig`,
  `>= 95%` pair-exact on all 4 paired edit panels, and downstream `>= 95%`
  joint at `d1–8` with `0` retained regressions.
- **Stage B gate (multi-hop extrapolation 1–4):** Stage A gate PLUS `>= 95%`
  exact at EACH hop depth `d2_hop2`, `d2_hop3`, `d2_hop4` per unseen family
  in `>= 7/8` seeds.
- Raw `threshold_pass` is reported separately from `x4_valid_pass = run_valid
  and threshold_pass`.

## CPU calibration, cost projection, and runbook (no compute cap)

Run CPU exact calibration first (`calibrate-cpu`, optionally passing
`--core-root "$S2_ROOT"` for real frozen `B6b-B` calibration; exits non-zero
on failure), then `project --device cuda` on GB10 to report itemized cost
lines (`cold_table_bank_s` separate from scaled pool/eval, representative full
18-arm eval + 7-arm downstream + both updated recounts; reporting-only, no
compute cap).

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec6.py
python -m slrn.ec6_run calibrate-cpu --core-root "$S2_ROOT"
python -m slrn.ec6_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec6-x4.XXXXXXXX")
python -m slrn.ec6_run run "$ROOT" --core-root "$S2_ROOT" --stage1-root "$S1_ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec6_run verify "$ROOT" --core-root "$S2_ROOT" --stage1-root "$S1_ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
