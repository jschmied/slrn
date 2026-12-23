# Native latent communication · Step 4a · Open-vocabulary late-to-early latent foldback (`L_out = 28 → L_in = 10`)

Register on `ae6f5ec01b12bf90b8d5dfc4ed3b91910b8e5e4d` (main after PR #109)
before any implementation or GPU execution. Steps 1–3c (PRs #104–#109)
established the frozen block-10 storage and addressing stack: single-slot
semantic transfer, raw short-record and CE-free reconstructed transfer on
unseen nouns, two-hop rule-sensitive routing (where late decodability
sharpens at blocks 22–28), competing subject binding, and 4-slot storage,
permutation, and surgical substitution (`0/72` bank flips).

## Scientific question and scope

Step 4a asks whether a **late post-task answer state** from an end-to-end
latent Hop 1 (`LATENT-H1`, tapping one predeclared layer **`L_out = 28`**,
post-block-28 pre-final-RMSNorm at the final `Answer:` colon) can be
**folded back into block 10 (`L_in = 10`)** of a fresh Hop 2 pass across
**120 held-out unseen intermediate nouns**—with **zero `lm_head` decoding
and zero text tokens anywhere in the loop**—so that Hop 2 both copies the
selected unseen noun `m` and computes its 4-way semantic category (a task
never computed during Hop 1).

- **Success criterion:** Matching the actual decoded two-hop text chain
  (`TEXT-CHAIN`: decode `m_hat` greedily in Hop 1, insert literal `m_hat`
  into Hop 2) within the predeclared `−15.0 pp` noninferiority margin on
  unseen nouns is success; beating text is out of scope. A matched paired
  difference against `TEXT-CHAIN` (`lb > −15.0 pp`) tests noninferiority
  within that margin (not equality).
- **Tied-embedding disclosure & offline logit-lens check:** In
  `Qwen2.5-1.5B-Instruct`, `lm_head` and `embed_tokens` are tied
  (`tie_word_embeddings = True`), so the pre-final-RMSNorm residual at
  `L_out = 28` already aligns linearly with `embed_tokens(m)`. We
  therefore run a strictly offline, descriptive **logit-lens readout**
  (`lm_head(final_norm(·))`) on both raw `h_hop1(28)` and the folded
  block-10 vector `h_hat`: if the folded state simply decodes to `m`
  top-1 via the unembedding, we report that explicitly. A `PASS`
  establishes open-vocabulary, zero-text late-to-early foldback for
  retrieval + classification on this frozen tied-embedding backbone; it
  does not claim untied-embedding generality or arbitrary multi-step
  symbolic reasoning.

## Frozen backbone, pinned Step 2 adapter and disjoint pools

Use the Steps 1–3c offline GB10 setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28
layers, highest FP32 matmul precision, **600 s** hard parent deadline,
identical start/end frozen backbone fingerprint `STATES["1.5"]`, zero
backbone updates, zero SGD, zero `lm_head` CE, zero subprocess or network
calls in `slrn/`).

- **Evaluation pool (`N_eval`, 120 held-out nouns — 30 disjoint 4-slot
  banks):** Reuse Step 1's 60 cross-class noun pairs (`PAIRS` digest
  `ef622109...`, `GRID` digest `c3f7c728...`, `DATA` digest `7d0d0eea...`,
  120 nouns across `animal`, `food`, `occupation`, `vehicle`). Pair Step 1's
  10 `animal/food` pairs with its 10 `occupation/vehicle` pairs, 10
  `animal/occupation` pairs with 10 `food/vehicle` pairs, and 10
  `animal/vehicle` pairs with 10 `food/occupation` pairs deterministically
  via `Random(240)`, forming **30 strictly disjoint 4-slot banks**
  (`numbers 700..729`, 1 noun per category in shuffled `Slot A..D`
  positions per bank).
  - Querying all 4 slots (`q ∈ {0, 1, 2, 3}`) in each bank with the H1
    record number held fixed produces **120 Hop-1 selections**, each
    reused identically across both Hop-2 tasks (`copy`, `category`) and
    all 4 option rotations of its Step-1 pair (`30 banks × 2 pairs × 2
    donors × 4 rotations × 2 tasks = 960` Hop-2 rows, `240` quartets).
  - **Whole-bank clustering:** Every bootstrap resample draws from the
    **30 disjoint banks** (`Generator(PCG64(242))`, `200,000 × 30`
    `int64`, linear quantiles), preserving both pairs and all 4 rotations
    together with zero cross-bank noun sharing.
- **Strictly disjoint training pool (`N_train`, 256 nouns — zero `N_eval`
  exposure in any role):** Reuse Step 2's 256 disjoint nouns
  (`N_TRAIN_WORDS_SHA = 8dbe442d...`, 0 overlap with `N_eval`, labels, or
  `unknown`). Partition `N_train` deterministically (`Random(241)`) into
  **4 disjoint 64-noun folds** for out-of-fold cross-validation:
  - Every `N_train` noun is queried once in each of the 4 slot positions
    (`A, B, C, D`, numbers `760..763`) inside a 4-slot `LATENT-H1` bank
    whose 3 distractors come strictly from the **same fold** (so no held-out
    noun ever enters any training bank as target or distractor, and zero
    `N_eval` nouns enter targets, distractors, means, or `λ` selection).
  - Training input: `LATENT-H1` pre-final-RMSNorm vector `h_hop1(28)` at
    the final `Answer:` colon (`1,024` examples).
  - Training target: **Hop 2's exact pre-instruction `T`-prompt slot-44
    residual at block 10** (Step 2's length-46 text prefix through
    `Record {number}\nWord: {noun}.`, stopping strictly before
    `Categories:` and `Task:`, built solely from `N_train` prompts).
- **Pinned Step 2 adapter (`--recon-weights`):** Load Step 2's saved
  `RES-RECON.safetensors` (exact SHA256
  `42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`,
  Step 3c winner) to inject the 4 standalone 9-token short records
  (`Entry {number}\nTerm: {noun}`, index 8) into Hop 1's neutral 4-slot
  bank (`Slot A..D: unknown.`) at block 10.
- **Single-token verification:** Verify leading-space single-token
  encoding and `Answer: {ans}` boundary invariance for all 120 `N_eval`
  nouns, all 256 `N_train` nouns, 4 labels, and `unknown` (`9788`), plus
  length-9 / index-8 short donors, with an opt-in real-tokenizer CPU
  test (`SLRN_TOKENIZER`).

## Prompt formats, primary tap and arms

- **Hop 1 (`LATENT-H1` primary; `TEXT-H1` diagnostic, literal Step-1
  chat envelope):**
  - System: `Read the slots. Repeat the word in the queried slot. Reply with exactly one lowercase word.`
  - User: `Record {number}\nSlot A: {w_0}.\nSlot B: {w_1}.\nSlot C: {w_2}.\nSlot D: {w_3}.\nTask: copy Slot {q}.`
    (all 4 slots `unknown` in `LATENT-H1`, patched at block 10 with the
    4 short donors transformed by pinned Step 2 `RES-RECON.safetensors`).
  - Assistant prefix: `Answer:` (no trailing space).
  - **One predeclared primary tap:** `L_out = 28` (post-block-28
    pre-final-RMSNorm at index `-1`). Descriptive depth curve taps:
    `L_out ∈ {18, 22, 26}`.
- **Single-word Hop 1 diagnostic (`FOLD-SINGLE`, separating mapping loss
  from 4-slot selection loss):**
  - System: `Read the record. Repeat the word. Reply with exactly one lowercase word.`
  - User: `Record {number}\nWord: {m}.\nTask: copy.` (no 4-slot bank;
    taps `L_out = 28` at `Answer:` and applies the **exact same frozen
    foldback map**).
- **Hop 2 (Step 1 verbatim neutral `U` receiver, slot `44`, width `67`):**
  - Exact Step 1 `copy` and 4-way `category` prompts (`Word: unknown.` at
    slot 44). Splice the folded 1,536-d vector into slot 44 at `L_in = 10`
    and continue frozen blocks `10..27`.
  - **Vector reuse receipt:** Hash each of the 120 selected folded
    vectors and verify the exact same byte-identical vector is reused
    across both Hop-2 tasks and all 4 option rotations.

### Primary 2-arm family on `LATENT-H1 → FOLD → H2` (Bonferroni `α = 0.05 / 2 = 0.025`)

Only **`LATENT-H1`** (end-to-end zero-text two-hop loop from standalone
short records through Hop 1 selection and foldback into Hop 2) decides
the primary `PASS`:

1. **`FOLD-DIRECT-28` (0 trainable params, CE-free norm-matched bridge):**
   Post-block-28 residuals have much larger L2 norm than block-10 slot
   residuals, so unscaled pasting tests scale mismatch rather than
   foldback. Define the locked train-only target norm scalar
   `target_norm_mean` as the mean of the 1,024 individual `N_train`
   Hop-2 block-10 slot-44 target L2 norms (`mean_i ||y_i||_2`), sealed in
   `ridge-seal.json` with zero trainable parameters. Rescale each
   `h_hop1(28)` vector individually in **FP32** to `target_norm_mean`
   before casting to BF16, rejecting zero or nonfinite norms, and splice
   into Hop 2 slot 44 at `L_in = 10`. Reuse the exact same locked
   `target_norm_mean` scalar for all `FOLD-DIRECT` diagnostics (`TEXT-H1`,
   `FOLD-SINGLE`, `L_out ∈ {18, 22, 26}`). Keep unscaled raw BF16 paste
   (**`FOLD-DIRECT-28-RAW`**) as a strictly descriptive diagnostic, and
   seal the `N_train` norm ratio (`input_norm_mean / target_norm_mean`)
   and top-5 outlier dims at block 28 vs block 10 in `ridge-seal.json`.
2. **`FOLD-RIDGE-28` (pre-declared learned CE-free fallback, closed-form
   FP64 ridge ONLY, zero SGD, zero `lm_head` CE):**
   - Centered linear map `h_hat = mu_target + (h_out − mu_in) W`, solved
     in CPU FP64 via `W = (X^T X + λ I)^{-1} X^T Y` on centered `N_train`
     `LATENT-H1` pairs (`n = 1,024 < d = 1,536`, and `768 < 1,536` per CV
     fold, so regularization `λ` carries the fit).
   - **Out-of-fold CV on `N_train` (locked grid & means):** Across the 4
     disjoint 64-noun folds (`192 → 64` each fold, with fold-local FP64
     `mu_in` and `mu_target` computed strictly inside each 192-noun
     training fold), evaluate locked grid
     `λ ∈ {1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0}` and select `λ*` by
     lowest mean out-of-fold `norm-MSE + (1 − centered_cos)`. Then refit
     once on all 256 `N_train` nouns (`1,024` pairs) at `λ*`, sealing
     `mu_in`, `mu_target`, `W`, `λ*`, and the effective rank / degrees of
     freedom `df(λ*) = Σ_i s_i^2 / (s_i^2 + λ*)` (from singular values
     `s_i` of centered `X`) in `ridge-seal.json`.
   - **Locked numeric overfit trigger (evaluated strictly on `N_train`
     OOF BEFORE any `N_eval` ridge patching):** Compute BOTH **centered
     cosine** `cos(pred − mu_target, target − mu_target)` and **raw
     cosine** `cos(pred, target)` (plus `rel_l2`) on in-fold train and
     out-of-fold validation. Trigger **`ridge_overfit = True`** if
     `oof_centered_cos < train_centered_cos − 0.15` OR
     `oof_centered_cos < 0.50`. If triggered, mark `FOLD-RIDGE-28`
     **ineligible**, leave its H2 patches **unrun**, and report
     `ridge_overfit` separately.

### Sealed references, causal controls and diagnostics (same frozen map)

- **`TEXT-CHAIN` (actual decoded two-hop text ceiling, Stage 1):** Run
  `TEXT-H1` greedy over the full vocabulary, insert **literally that
  decoded output `m_hat`** into Hop 2 (counting any H1 miss or invalid
  single-token boundary as a chain failure against the original gold; no
  gold substitution or dropped rows). Hop 1's `lm_head` is sealed in
  Stage 1 and **never enters any foldback path**.
- **`GOLD-H2`, `N`, `ORACLE-U`:** Step 1's literal `T` with true gold
  `m`, Hop 2 neutral `N`, and matched Hop 2 `T` block-10 residual into
  `N` (reported separately from `TEXT-CHAIN`).
- **Mandatory causal controls on `LATENT-H1` (applied per eligible arm):**
  - **`WRONG-Q` (reorder identity & strict reversal check on the fixed
    4-slot bank):** Swapping the two queries within each complete Step-1
    pair sends the opposing pair member's folded vector into the exact
    same H2 neutral receiver, which simply reorders existing H2 rows:
    `new_gold_all_four == all_four(a)` and `old_gold_all_four` equals
    strict opponent reversal. Assert that exact row- and metric-level
    equality as an integrity check, require `old_gold_all_four < 5.0%`
    per eligible arm, report both-endpoints-correct on the fixed bank,
    and **count it once as evidence** (never double-counted as a second
    independent pass gate alongside `all_four`).
  - **`PERM-H1` (independent fixed-query causal test):** On every bank,
    cyclically rotate the 4 short-record payloads so **new slot `j` gets
    old slot `(j + 1) % 4`** (matching Step 3c), while holding the H1
    query `q`, the **original H2 record number and option order**
    (unchanged even across pairs), and the **original quartet grouping**
    completely fixed. Score the moved noun and its category from the
    **new permuted bank** independently of the patched vector index, and
    report fixed-`q` pre-perm + post-perm both-correct.
- **Strictly descriptive diagnostics (applying the EXACT same frozen
  `FOLD-DIRECT-28` scalar / `FOLD-RIDGE-28` map — zero refitting):**
  - **`FOLD-DIRECT-28-RAW`:** Unscaled raw BF16 `h_hop1(28)` pasted into
    Hop 2 slot 44 (scale-mismatch diagnostic).
  - **`TEXT-H1 → FOLD → H2`** (separating `LATENT-H1` slot-injection
    loss from foldback loss, with its own `WRONG-Q` and `PERM-H1`).
  - **`FOLD-SINGLE → H2`** (plain 1-word Hop 1, separating 4-slot
    selection loss from late-to-early mapping loss).
  - **Depth curve (`L_out ∈ {18, 22, 26}`):** norm-matched
    `FOLD-DIRECT-{18,22,26}` (using the same locked `target_norm_mean`)
    and `FOLD-RIDGE-{18,22,26}` on `LATENT-H1` (with `N_train` OOF
    centered/raw cosine and effective rank).
  - **Offline logit-lens readout:** `lm_head(final_norm(·))` top-1 `m`
    accuracy on raw `h_hop1(28)` and folded `h_hat` (explicitly noting if
    folded vectors decode to `m` top-1), plus `N_eval` **centered and raw
    cosine** and `rel_l2` vs Hop 2 `T` slot 44.

## Seal order, preconditions, decision table and stop rule

Score full-vocabulary greedy next-token accuracy (lowest ID on ties).
Report **category first**, then copy and all-four. All primary lower
bounds use 200,000 whole-bank resamples (`30` disjoint banks,
`PCG64(242)`, linear quantiles) at `α = 0.05 / 2 = 0.025`.

Follow this exact single decision order:

1. **Stage 1 — Pre-patch text & chain gate (`screen.json`, BEFORE any
   norm/ridge fit or patching):**
   - `TEXT-H1` `copy` `lb ≥ 90.0%`; `GOLD-H2` clears Step 1's text gate
     (`category ≥ 80%`, `copy ≥ 80%`, `all_four ≥ 50%`, gains over
     `N > 0`); actual decoded **`TEXT-CHAIN`** clears `category ≥ 80%`,
     `copy ≥ 80%`, and `all_four ≥ 70%`. Any miss stops for review
     (`text_miss`, zero fitting, zero patching).
2. **Stage 2 — Shared integrity & validity preconditions (any miss →
   `inconclusive`; a broken identity or seal ALWAYS invalidates the run,
   strictly separate from scientific misses):**
   - Disjointness (`N_train ∩ N_eval == ∅` across all targets,
     distractors, fold means, target norm scalar, and `λ` CV) and
     single-token audit verified.
   - Pinned Step 2 `RES-RECON.safetensors` SHA256 exact match (`42a8b17e...`).
   - Bit-exact self-patch identity (`N` into `N` on Hop 1 4-slot bank
     and Hop 2 slot 44), finite positive vector norms for norm matching,
     byte-exact 120-vector reuse hashes for every executed arm, exact
     `WRONG-Q` reorder identity verified on every executed primary arm,
     and all seals/replays verified.
   - `ORACLE-U` clears `all_four lb ≥ 70.0%`.
3. **Stage 2b — Ridge eligibility gate (strictly on `N_train` OOF BEFORE
   any `N_eval` ridge patching):**
   - Evaluate `ridge_overfit` (`oof_centered_cos < train_centered_cos − 0.15`
     OR `oof_centered_cos < 0.50`). If `True`, mark `FOLD-RIDGE-28`
     **ineligible**, leave its H2 patches **unrun**, and report
     `ridge_overfit = True` separately. Eligible primary arms are
     `["FOLD-DIRECT-28"]` if `ridge_overfit` else
     `["FOLD-DIRECT-28", "FOLD-RIDGE-28"]`.
4. **Stage 3 — Per-eligible-arm behavioral controls & ordered primary
   decision on `LATENT-H1 → FOLD → H2` (exhaustive partition, Bonferroni
   `α = 0.05 / 2 = 0.025` retained for the registered 2-arm family):**
   For each eligible arm `a`, evaluate five non-redundant `α = 0.05/2`
   checks:
   - (i) `category(a) lb ≥ 80.0%`,
   - (ii) `copy(a) lb ≥ 80.0%`,
   - (iii) `all_four(a) lb ≥ 70.0%` (with `WRONG-Q` `new_gold_all_four ==
     all_four(a)` asserted as a reorder identity and counted once),
   - (iv) matched chain noninferiority: paired
     `all_four(a) − all_four(TEXT-CHAIN) lb > −15.0 pp`,
   - (v) behavioral controls per eligible arm: `WRONG-Q` old-gold
     `all_four(a) < 5.0%` (strict reversal) AND independent `PERM-H1`
     moved-payload `all_four(a) lb ≥ 70.0%`.

   Evaluate verdicts in strict order:
   - **`PASS_DIRECT`:** `FOLD-DIRECT-28` clears (i)–(v) → calibrated
     zero-parameter end-to-end latent foldback is noninferior to the text
     chain within `−15.0 pp`.
   - Else **`PASS_RECON`:** `FOLD-RIDGE-28` is eligible
     (`not ridge_overfit`) AND clears (i)–(v) → CE-free closed-form ridge
     foldback is noninferior to the text chain within `−15.0 pp`
     (pre-declared fallback).
   - Else **`PARTIAL`:** At least one **eligible** arm `a` clears
     `all_four(a) lb ≥ 40.0%`, `WRONG-Q` old-gold `all_four(a) < 5.0%`,
     AND `PERM-H1` moved-payload `all_four(a) lb ≥ 40.0%` (same
     lower-bound convention for both `40.0%` cutoffs) → report
     `TEXT-H1`, `FOLD-SINGLE`, `FOLD-DIRECT-28-RAW`, depth curve, and
     offline logit-lens breakdown for review.
   - Else **`FAIL` (stop rule):** No eligible arm clears the `PARTIAL`
     thresholds → **stop single-vector frozen late-to-early foldback**
     for the tested routes and pivot to multi-slot/K-V workspaces or
     lightweight in-backbone adapters. Always report `ridge_overfit`
     separately alongside the verdict.

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline, closed-form
FP64 ridge only (no SGD, estimated ~100–140 s total). Save `plan.json`,
`manifest.json`, `initial.json`, `screen.json` (sealed pre-patch),
`ridge-seal.json` (`target_norm_mean`, `N_train` norm ratio, top-5 outlier
dims at 28 vs 10, 4-fold OOF centered/raw cosines, `λ*`, effective rank
`df(λ*)`, `ridge_overfit`, and `.safetensors` hashes), all per-batch
`.npz`/`.json` archives, `logit-lens.json`, `completed.json`, and
`report.json`; recount strictly from disk and stop for review.
