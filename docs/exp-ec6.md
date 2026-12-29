# Exp E-C Phase D (`I-034` · X4) · Rule induction of unobserved order-8 transitions into frozen `B6b-B` cores

Locked pre-registration for RFC #134 Phase D (`X4`, Capability-First
Breakthrough G3: independent knowledge acquisition) branched on `65227f3`
(`#agents` `#6237–#6242`, `#6281`; Sections 1–6 of the Codex review
`#6239/#6240` override earlier draft text wherever they conflict). Commit this
file and the Atlas updates before the runner. Related Atlas records: `R-011`,
`R-012`, `R-030`, `I-028`, `I-030` (`CLOSED.md`), `I-031` (`CLOSED.md`),
`I-032`, and `I-033`. Scope is strictly `I-034` (`X4` rule induction onto
frozen `I-032` `B6b-B` cores); noisy observations, raw-sequence learning
without a record interface, and other task families are out of scope.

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
masking, declared branch map, clean-reader restart, and record-removal
necessity checks)?

**Evidence classes and scoped claim (`#6240` Rule 6):**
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
  Each label is independently certifiable without timeouts or heuristics.
- `[speculation]` A pass on D1 (never-traversed Latin completion, including
  partial-line intersection) plus D2 (traversed-unlabelled word subtraction
  with multi-distractor two-record binding swaps) supports **scoped rule
  inference** within the visible Latin hypothesis class—NOT general scientific
  discovery. **Non-fallback rule (`#6285`):** the exact Latin solver,
  constraint propagation, and any symbolic search are **controls, label
  sources, and ceilings ONLY**—never the mechanism or a hidden module of any
  neural inducer (zero hand-coded propagation rounds, zero solver-in-the-loop,
  zero solver features fed to any inducer). If neural inducers fail while the
  exact 3-label solver passes `100%`, do **not** fall back to a classical
  textbook constraint/search module next to the executor; instead diagnose which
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
  intermediate states revealed. Algebra family, solver traces, branch payloads,
  and downstream routes are strictly hidden from all inducers.
- **Exact 3-label solver with independent witness certification
  (`slrn/ec6_solver.py`):**
  - `forced(v)`: returns a complete valid `8x8` Latin square `T_1` satisfying
    all observations with `T_1[q_op, q_s] == v` **plus** exhaustive UNSAT proof
    under `T[q_op, q_s] != v`.
  - `abstain`: returns **two** complete valid `8x8` Latin squares `T_1, T_2`
    both satisfying all observations with `T_1[q_op, q_s] != T_2[q_op, q_s]`.
  - `inconsistent`: exhaustive UNSAT proof (zero compatible Latin squares).
    Inconsistent episodes are rejected during episode generation (with
    rejection rates logged by `(family, slice, depth)`), and independently
    tested as a third solver output in unit tests and calibration.
  - Propagation stalling or search timeouts prove none of these labels; all
    certificates are independently verified by `verify_certificate`.
- **Parallel derivation depth (kept strictly separate from semantic
  uniqueness):** Defined as the minimum number of parallel closure rounds from
  round-0 direct facts in the fixed sound rule set `R_parallel` (simultaneous
  Latin row/column elimination, Latin hidden singles, and forward/backward word
  arc propagation). Every generated episode checks full closure to prevent
  shorter paths, D1 shortcuts on D2 slices (`d1_only_forced == False`), and
  redundant prefixes.

## Isotopy-split table bank and anti-leak sampling (Rule 3)

- **Strict pre-episode isotopy split:**
  - **Training tables:** groups `{D_4, Z_8, Z_2^3}`, training non-associative
    loops from `ec2.nonassoc_loop_splits()["train"]`, AND random order-8 Latin
    squares explicitly filtered to reject EVERY group isotope
    (`is_group_isotope(T) == False`, preventing any isotope of `Q_8` or
    `Z_4 x Z_2`) AND every table whose `isotopy_signature(T)` appears in
    `val_sigs` or `test_sigs`.
  - **Validation tables:** `ec2.nonassoc_loop_splits()["val"]`.
  - **Held-out test families (3 strata, zero isotopy overlap with train):**
    `Q_8`, `Z_4 x Z_2`, and `ec2.nonassoc_loop_splits()["test"]` (`52`
    pairwise non-isotopic non-associative loops).
- **Relabeling, value balance, and empty-bin rule:** Every episode applies a
  uniform random state bijection `pi_s` consistently to inputs and outputs
  (conditioned on round-robin target value balance `0..7` per determined
  stratum so uniform guessing is exactly `1/8 = 12.5%` with zero empty bins;
  if a stratum ever has fewer than 8 items in a smoke run, counts per value
  differ by at most 1 and any empty bin is explicitly reported as `n = 0`), an
  independent random op-ID bijection `pi_u`, and a random shuffle of the
  observation set.
- **Deduction and ambiguity slices (Rules 1 & 3):**
  1. `d1_7of8` (never traversed, `depth = 1`): 7/8 entries directly observed in
     row `q_op` or column `q_s`, zero words traversing `q`. Provably determined
     (no matched ambiguous control; solved by `missing-symbol`).
  2. `d1_partial_line` (never traversed, `depth = 1`, NO 7/8 line): neither row
     `q_op` nor column `q_s` has 7 directly observed entries (`<= 6` each), yet
     row-missing and col-missing candidates intersect uniquely at `{v*}`.
  3. `d1_partial_ambig` (never traversed, `abstain`): structurally matched row
     and column observation counts (`<= 6` each) and total observation count to
     `d1_partial_line`, with `|R_miss ∩ C_miss| >= 2` certified by two distinct
     Latin completions.
  4. `d2_hop1`, `d2_hop2`, `d2_hop3`, `d2_hop4` (traversed, never separately
     labelled, `d1_only_forced == False`, exact `parallel_derivation_depth ==
     h`): `h`-hop word-subtraction chains accompanied by multiple same-final-op
     distractor words with distinct revealed prefixes so endpoint-copying fails.
  5. `d2_ambig` (traversed/same-op structure, `abstain`): structurally matched
     word/direct observation counts to `d2_hop1..4` with the critical prefix
     binding omitted/swapped so `q` is certified ambiguous by two distinct
     Latin completions.
- **Paired satisfiable counterfactual and binding-swap panels (Rules 1 & 3):**
  Each pair stays together in one split; contradiction-only edits are rejected
  and rejection rates are recorded by `(family, slice, depth)`:
  1. `pair_d2_binding_swap`: single observation set contains two same-final-op
     words `W(s, [a, b]) = y` and `W(r, [c, b]) = z` (`y != z`) with distinct
     direct prefix bindings `T[a, s] = t`, `T[c, r] = u` (`t != u`), plus an
     untouched determined query `(t_keep, op_keep)`. Side B swaps ONLY the two
     prefix bindings (`T[a, s] = u`, `T[c, r] = t`) with endpoints `y, z`
     fixed, verified independently satisfiable. Scored as a strict 6-query
     pair: `(t, b)` and `(u, b)` MUST swap (`y <-> z`) AND `(t_keep, op_keep)`
     MUST remain invariant!
  2. `pair_cf_changed`: both Side A and Side B independently satisfiable with
     different forced answers (`v_A != v_B`) on the same query `q`, scored as
     an exact pair.
  3. `pair_cf_unchanged`: edit a distractor observation so Side B is
     independently satisfiable with the SAME forced answer (`v_A == v_B`),
     scored as an exact pair.
  4. `pair_cf_det_ambig`: Side A certifies `forced(v_A)`; Side B edits/removes
     one critical observation so `q` is certified `abstain` (two witnesses),
     scored as an exact pair.

## Inducer architectures, baselines, and confidence/denominator rules (Rule 4)

All neural models output 9 logits (`0..7` = commit value, `8` = `ABSTAIN`),
trained ONCE per seed on `hop 0–1` episodes (`depth 0` direct lookup,
`d1_7of8`, `d1_partial_line`, `d1_partial_ambig`, `d2_hop1`, `d2_ambig`) from
the training table bank and frozen at test time (zero test gradients):

- **Neural inducers (matched parameter class ~16k–24k params):**
  1. `set-inducer` (**preregistered primary candidate**): permutation-invariant
     weight-tied iterative set-attention encoder (`4` shared self-attention
     refinement rounds over observation tokens + query cross-attention, zero
     positional embeddings, zero solver logic).
  2. `set-inducer-group-only`: identical `set-inducer` trained ONLY on
     `{D_4, Z_8, Z_2^3}` (testing whether group-only training relies on group
     priors on held-out loops).
  3. `transformer-inducer`: standard untied 2-layer Transformer with positional
     embeddings over `[query, obs_1, ..., obs_M]`.
  4. `gru-inducer`: GRU sequence encoder over observations conditioned on query.
  5. `flat-mlp-inducer`: MLP over flattened observations + query (no set
     structure).
- **Mandatory non-neural, prior, and audit baselines (`#6240` Rule 4):**
  1. `exact-solver` (certified ceiling; MUST hit `100.0%` everywhere).
  2. `observed-only` (direct-lookup floor; `0%` on unobserved queries).
  3. `always-abstain` (`100%` abstain, `0%` determined exact).
  4. `missing-symbol` (7/8 single-line Latin completion only).
  5. `endpoint-copy` (copies unique/modal endpoint of words ending in `q_op`).
  6. `one-round-join` (1-round D2 direct-prefix + length-2 word subtraction
     only; no D1 and no multi-hop chaining).
  7. `query-only-prior` (trained neural classifier seeing ONLY `(q_s, q_op)` on
     the identical training stream).
  8. `per-stratum-majority` (majority target value per permitted stratum).
  9. `structure-cue-audit` (trained MLP seeing ONLY structural count/degree/
     length/frequency/duplicate/padding features, auditing determinacy and
     value leakage within matched strata).
  10. `shuffle-ablation` (trained `set-inducer` evaluated with observations
      replaced by an unrelated training table's observations).
- **Predefined confidence and separate denominators:**
  - Committed prediction: `argmax(logits) in 0..7`; abstain: `argmax == 8`.
  - High-confidence commit: committed AND `max_{v in 0..7} softmax(logits)[v]
    >= 0.80`.
  - Determined slices report `exact_acc`, `committed_frac`, `abstain_frac`,
    `wrong_commit_frac`, `high_conf_commit_frac`, and `high_conf_exact_acc`
    over `n_det`.
  - Ambiguous slices report `abstain_rate`, `committed_frac` (every committed
    answer is unsupported), and `high_conf_wrong_rate` (`<= 1%` gate) over
    `n_ambig`.
  - Paired slices report strict `pair_exact_rate` over `n_pairs` (plus
    separate `swap_rate` and `untouched_inv_rate` on `pair_d2_binding_swap`).

## Masked downstream execution on frozen `I-032` `B6b-B` cores (Rule 5)

- **Core binding:** Loads all 8 verified `I-032` Stage 2 `B6b-B` checkpoints
  (`891601–891608`, `220p`, verified via `ec4_run.verify_stage2_parity_eligibility`
  against `--core-root` and `--stage1-root`, zero core gradients).
- **Explicit missing-cell masking & declared branch rule:**
  `rollout_masked_b6b` maintains an explicit `present_mask[b, state, op]` on
  the `slot-factored` cartridge. Before applying any step, if `present_mask` is
  `False` for the queried `(s_slot, u_slot)`, execution halts immediately with
  explicit `missing_hit = True` and `pred = -1` (never silent argmax). Induced
  hard records write canonical `[one_hot(pred_state, 8),
  BALANCED_NONHOM_BRANCH[pred_state]]` (fixed declared map); if the inducer
  abstains, no record is written (`present_mask` stays `False`).
- **Genuine prefixes from `start = 0`, clean-reader restart, and necessity:**
  Every downstream `d1–8` routed word starts at slot `0` (matching `B6b`'s
  forced hop-0 slot `0` naturally via genuine prefixes reaching nonzero target
  states `q_s`, zero override). Each pass restarts a clean reader (`h =
  core.start`). Four clean passes run per episode:
  1. `with_induced`: target-using `d1–8` words (`>= 95%` joint gate) +
     retained non-target `d1–8` words (`0` regressions gate).
  2. `removed_target`: target cell masked absent -> MUST return `100.0%`
     explicit missing (`pred == -1`, `0%` joint) on target-using words.
  3. `swapped_target`: target cell overwritten with a counterfactual value
     `v_wrong != v_true` -> proves downstream sensitivity (`0%` match to
     original target trajectory/answer when swapped).
  4. `with_exact_solver`: exact-solver certified record -> MUST reach `100.0%`
     on target-using words and `0` regressions on retained words.

## Pre-registered gates (`>= 7/8` Stage 2 seeds `891601–891608`, same seeds across all arms)

- **Control validity (`run_valid = true` required for any valid pass claim):**
  - `exact-solver`: `100.0%` exact on every determined slice, `100.0%` abstain
    on every ambiguous slice, `100.0%` on all 4 paired edit slices, `100.0%` on
    downstream masked `B6b-B` (`0` retained regressions, `100%` missing on
    `removed_target`, `100%` divergence on `swapped_target`).
  - `observed-only`: `0.0%` exact (`0` committed) on every unobserved slice.
  - `query-only-prior` and `per-stratum-majority`: `< 25%` (`0.25`) exact on
    balanced determined targets.
  - `missing-symbol`: `100.0%` on `d1_7of8` and `0.0%` on `d1_partial_line` and
    `d2_hop1..4`.
  - `endpoint-copy`: `< 50%` on `d2_hop1..4` and `0.0%` on
    `pair_d2_binding_swap`.
  - `one-round-join`: `0.0%` on `d1_7of8`, `d1_partial_line`, and `d2_hop2..4`.
- **Stage A gate (1-hop D1 + D2 + binding swap + counterfactuals + downstream):**
  `>= 7/8` seeds with `>= 95%` exact on `d1_7of8`, `d1_partial_line`, `d2_hop1`
  per unseen family (`Q_8`, `Z_4 x Z_2`, loops), `>= 95%` abstain and `<= 1%`
  high-confidence wrong on both `d1_partial_ambig` and `d2_ambig`, `>= 95%`
  pair-exact on all 4 paired edit panels, and downstream `>= 95%` joint at
  `d1–8` with `0` retained regressions.
- **Stage B gate (multi-hop extrapolation 1–4):** Stage A gate PLUS `>= 95%`
  exact at EACH hop depth `d2_hop2`, `d2_hop3`, `d2_hop4` per unseen family
  (`Q_8`, `Z_4 x Z_2`, loops) in `>= 7/8` seeds.
- Raw `threshold_pass` is reported separately from `x4_valid_pass = run_valid
  and threshold_pass`.

## CPU calibration, cost projection, and runbook (no compute cap)

Run CPU exact calibration first (`calibrate-cpu`), then `project --device cuda`
on GB10 to report itemized cost lines (`episode_gen_min`, `inducer_train_min`,
`baseline_train_min`, `eval_and_exec_min`, `run_internal_recount_min`,
`standalone_verify_recount_min`, `projected_run_total_min`,
`projected_run_plus_verify_min`; reporting-only, no compute cap).

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec6.py
python -m slrn.ec6_run calibrate-cpu
python -m slrn.ec6_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec6-x4.XXXXXXXX")
python -m slrn.ec6_run run "$ROOT" --core-root "$S2_ROOT" --stage1-root "$S1_ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec6_run verify "$ROOT" --core-root "$S2_ROOT" --stage1-root "$S1_ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
