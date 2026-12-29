# Exp E-C Phase D (`I-034` · X4) CPU Diagnostic Protocol (`slrn/ec6_diag.py`)

Frozen CPU-only diagnostic protocol on top of locked `I-034` (`e70b768`,
`#agents` `#6355`, `#6359`, `#6363`). **This diagnostic establishes NO
capability verdict, NO rerun clearance, and modifies ZERO files of the locked
`e70b768` run (`slrn/ec6.py`, `slrn/ec6_run.py`, `slrn/ec6_solver.py`,
`docs/exp-ec6.md`).** Any future rerun (`I-034b`) requires a separate
preregistration and fresh untouched evaluation.

## Strict scope & data invariants (locked before running)

- **Device:** CPU only (`device = "cpu"`).
- **Data boundary:** Strictly **train-only episode sampling** (`family =
  "train"` tables: `D4`, `Z8`, `Z2^3`, `train_loops`, `train_random_latin`;
  zero held-out episodes generated or evaluated; note that the locked split
  builder `ec6.isotopy_split_tables()` constructs held-out table metadata
  internally).
- **No edits to locked run:** Reuses `ec6.generate_train_pool`,
  `ec6._gen_single_episode`, `ec6._gen_pair_episode`, `ec6.relabel_episode`,
  `ec6.encode_episodes`, and `ec6.build_inducer` read-only.

## Frozen 4-part design (`#6359` points 1–4)

### Part 1 — Exact pool, index, and relabel-RNG replay

- **Part 1a (all `8` seeds `891601–891608` x both pool variants
  `group_only in {False, True}` = `16` streams):** Replays
  `ec6.generate_train_pool(seed, per_slice=400, group_only=...)` and the exact
  RNG sequence `rng = np.random.default_rng(seed * 53 + 17001)` (`batch_size =
  64`, `steps = 4000`, calling `ec6.relabel_episode(pool[int(k)], rng)` at
  every step matching `ec6.py:1351–1358`). Records rounded batch `abstain_share`
  (`mean(tgt == 8)`), 9-class target counts, and pool/batch prior CE at steps
  `{1, 400, 800, ..., 4000}`. Full mode requires `--trace-root <run_dir>`
  (unless `--replay-only` is passed explicitly; `--smoke` runs in clearly
  labelled `replay_only_smoke` mode). With `--trace-root`, validates ALL `40`
  historical neural traces (`8` seeds x `5` arms x `11` steps = `440` rows),
  rejecting missing files, missing/extra/duplicate steps, or non-finite
  values, logs every per-step difference vs exact `abstain_share`, and
  verifies regenerated `train_pool_digest` and `train_pool_group_only_digest`
  against each locked `report.json` (reporting any mismatch as evidence).
  *(Caveat: matching old trace `acc` alone proves consistency unless
  predictions were saved.)*
- **Part 1b (preselected primary seed `891601`, all `5` neural arms):** Runs a
  full `4,000`-step CPU replay of `set-inducer`, `set-inducer-group-only`,
  `transformer-inducer`, `gru-inducer`, and `flat-mlp-inducer` on the exact
  same batch stream, logging **pre-update** 9-class `argmax` counts, `2x2`
  commit/abstain confusion (`tp_commit`, `fp_commit`, `fn_abstain`,
  `tn_abstain`), `commit_rate`, `forced_8way_value_acc` (argmax over logits
  `0..7` on determined items), `overall_acc`, `loss`, and `ce_minus_prior`.

### Part 2 — Frozen 256-episode overfit & relabeling ablation

- **Scope:** Preselected seed `891601`, all `4` core neural arms
  (`set-inducer`, `transformer-inducer`, `gru-inducer`, `flat-mlp-inducer`).
- **Frozen dataset:** Deterministic `256`-episode balanced subset from seed
  `891601`'s `train`-family pool (`43` from the first 4 slices, `42` from the
  last 2 slices -> `256`), pre-encoded ONCE with fixed observation order,
  fixed labels, and zero relabeling, plus an exact **`512`-episode** fresh
  `train`-family mixed check set (`88` each on `depth0_direct`, `d1_7of8`,
  `d1_partial_line`, `d1_partial_ambig` and `80` each on `d2_hop1`, `d2_ambig`
  -> `512` exact, seed `891699`; `48` in `--smoke`).
- **Three staged regimes (AdamW `lr = 3e-3, wd = 1e-4, grad_clip = 1.0`):**
  - **2a (Tiny-16 fixed):** First `16` frozen episodes, `300` full-batch steps
    (`batch_size = 16`, no relabeling).
  - **2b (Frozen-256 fixed):** All `256` frozen episodes, `1,200` steps
    (`batch_size = 64`, fixed encoding, no relabeling).
  - **2c (Same 256 pool, relabeling re-enabled, paired index RNG):** `1,200`
    steps (`batch_size = 64`), using a separate relabel RNG so `2b` and `2c`
    draw the exact same episode index sequence every step while calling
    `ec6.relabel_episode` on every draw.
  - Every regime logs train vs fresh `train`-family accuracy, forced 8-way
    value accuracy, commit rate, and loss. *(Failure at 256 alone does not
    establish a wiring bug.)*

### Part 3 — Isolated `d1_7of8` curve, exact `4k -> 40k` continuation, and separate reweighting

- **Preselected arm & seed (locked for `< 30 min` CPU budget):**
  `transformer-inducer` on seed `891601` (one of the 4 arms showing identical
  step-4k abstain collapse; CLI flag `--part3-arm` also supports `set-inducer`
  for slower runs). Fixed **post-completed-update** checkpoints across all
  three sub-runs (`3a`, `3b`, `3c`): `{1, 500, 1000, 2000, 4000, 8000, 12000,
  16000, 20000, 28000, 40000}` (`20000` max for `3c`).
- **3a (`d1_7of8` only, plain CE, balanced symbols, `40,000` steps):**
  `d1_7of8` is `100%` determinate (`ec6.py:41–42, 419`), so commit/abstain
  reweighting is undefined there. Uses a `2,400`-episode `train`-family
  `d1_7of8` pool (`300` per symbol `0..7`), fresh `relabel_episode`, plain
  `F.cross_entropy`, original AdamW (`lr = 3e-3, wd = 1e-4`), evaluated on an
  exact **`512`-episode** (`64` per symbol `0..7`) fresh `train`-family
  `d1_7of8` check set.
- **3b (Exact `4k -> 40k` continuation of original mixture — isolates step
  budget alone):** Continues the exact Part 1b `transformer-inducer` state,
  optimizer, RNG stream, 6-slice pool, `relabel_episode`, and plain
  `F.cross_entropy` seamlessly from step `4,000` to `40,000` (evaluated on the
  fresh `512`-episode `train`-family mixed check set).
- **3c (Separate mixed-pool inverse-prior class reweighting, `20,000` steps):**
  Strictly separated from 3a and 3b; trains a fresh `transformer-inducer` on
  the exact 6-slice pool with `weight = [1.0]*8 + [0.25]` (equalizing the
  `1/3` abstain prior vs `1/12` per-symbol prior to uniform `1/9` per class).

### Part 4 — Input-wiring, order, gradient, matched-pair, and masked-padding probes

- **Scope:** All `4` core neural arms (`set-inducer`, `transformer-inducer`,
  `gru-inducer`, `flat-mlp-inducer`), seed `891601`, probed at **three
  snapshots**: `init` (step 0), `post_overfit_256` (after Part 2b), and
  `post_4k_replay` (after Part 1b).
- **Six probes on `train`-family episodes (`64` episodes stratified across
  ALL `6` slices: `11/11/11/11/10/10`, verifying `probe_masked_padding_slots
  > 0`, plus `32` `train`-family `pair_cf_changed` target-changing matched
  pairs):**
  1. **Permute valid records with masks:** Only `set-inducer` is expected to
     be order-invariant (`max_logit_diff < 1e-5`); `transformer-inducer`,
     `gru-inducer`, and `flat-mlp-inducer` use order/positions.
  2. **Zero observation outputs (`obs_x[:, :, 44:52] = 0`)** at fixed query &
     mask: logs `max_logit_diff`, `mean_logit_diff`, `argmax_flip_rate`.
  3. **Swap observation values (`y`)** across valid records at fixed query &
     mask: logs `max_logit_diff`, `mean_logit_diff`, `argmax_flip_rate`.
  4. **Observation gradients:** `||d(loss)/d(obs_x)||_2` on valid slots vs
     masked padding slots (`grad_norm_valid > 0` and exact
     `grad_norm_masked_padding == 0.0`).
  5. **Masked-padding perturbation negative control:** Perturb `~obs_mask`
     entries with `10.0 * N(0, 1)` at fixed valid records & query -> MUST
     yield `max_logit_diff < 1e-5` across all `4` arms.
  6. **Target-changing matched pair (`train`-family `pair_cf_changed`):**
     Enforces `100%` changed certified targets (`matched_pair_target_diff_rate
     == 1.0`) and logs logit diff and argmax sensitivity between `side_a` and
     `side_b`.
- **Gate & CLI exit status:** All metrics must be finite; any failing wiring
  or historical-digest gate sets `diag_ok = false`, writes the full JSON
  report to `--out`, and exits non-zero (`SystemExit(1)`).

## Measured CPU time estimate per part (Apple Silicon CPU, `batch_size = 64`)

| Part | Scope | Estimated CPU time |
|---|---|---|
| Part 1a | `16` streams (`8` seeds x `2` pools) exact pool + 4k RNG replay | `~3.5 min` |
| Part 1b | Seed `891601`, all `5` neural arms, `4,000` steps full logging | `~3.7 min` |
| Part 2 | Seed `891601`, `4` neural arms, 2a (`300`) + 2b (`1200`) + 2c (`1200`) | `~2.2 min` |
| Part 3 | Seed `891601`, `transformer-inducer`: 3a (`40k`) + 3b (`36k`) + 3c (`20k`) | `~17.1 min` |
| Part 4 | Seed `891601`, `4` neural arms x `3` snapshots, all `6` probes | `~0.3 min` |
| **Total** | **All 4 parts end-to-end on CPU** | **`~26.8 min` (`< 30 min`)** |

## Running

```sh
set -eu
python -m pytest -q -p no:cacheprovider tests/test_ec6_diag.py
python -m slrn.ec6_diag --smoke --out /tmp/ec6-diag-smoke.json
python -m slrn.ec6_diag --trace-root <locked_ec6_run_dir> --out /tmp/ec6-diag-full.json
```
