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
  into Hop 2) on unseen nouns is success; beating text is out of scope.
  A matched paired difference against `TEXT-CHAIN` is required to claim
  parity.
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

1. **`FOLD-DIRECT-28` (0 trainable params, CE-free first):** Paste raw
   BF16 `h_hop1(28)` directly into Hop 2 slot 44 at `L_in = 10`.
2. **`FOLD-RIDGE-28` (pre-declared learned CE-free fallback, closed-form
   FP64 ridge ONLY, zero SGD, zero `lm_head` CE):**
   - Centered linear map `h_hat = mu_target + (h_out − mu_in) W`, solved
     in CPU FP64 via `W = (X^T X + λ I)^{-1} X^T Y` on centered `N_train`
     `LATENT-H1` pairs (`1,024 × 1,536`).
   - **Out-of-fold CV on `N_train` (locked grid & means):** Across the 4
     disjoint 64-noun folds (`192 → 64` each fold, with fold-local FP64
     `mu_in` and `mu_target` computed strictly inside each 192-noun
     training fold), evaluate locked grid
     `λ ∈ {1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0}` and select `λ*` by
     lowest mean out-of-fold `norm-MSE + (1 − centered_cos)`. Then refit
     once on all 256 `N_train` nouns (`1,024` pairs) at `λ*`, sealing
     `mu_in`, `mu_target`, `W`, and `λ*` in `ridge-seal.json`.
   - **Locked numeric overfit trigger (evaluated strictly on `N_train`
     OOF BEFORE any `N_eval` patching):** Compute BOTH **centered cosine**
     `cos(pred − mu_target, target − mu_target)` and **raw cosine**
     `cos(pred, target)` (plus `rel_l2`) on in-fold train and out-of-fold
     validation. Trigger **`ridge_overfit = True`** if
     `oof_centered_cos < train_centered_cos − 0.15` OR
     `oof_centered_cos < 0.50`. An overfit ridge map cannot pass.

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
- **Mandatory causal controls on `LATENT-H1` (both primary arms):**
  - **`WRONG-Q` (same 4-slot latent bank, opposing pair query `q_opp`):**
    Must BOTH collapse old-gold `all_four < 5.0%` AND actively switch to
    the opposing pair member's new gold (`new_gold_all_four lb ≥ 70.0%`
    on passing arms — ruling out constant/dead bridges). Report
    both-endpoints-correct (`q_0` and `q_1` both right on the fixed bank).
  - **`PERM-H1` (fixed query `q`, cyclically permute the 4 short-record
    payloads in the H1 bank `+1 mod 4` with the H2 prompt held fixed):**
    Score against the moved noun's `copy` + `category` gold (and report
    fixed-`q` pre-perm + post-perm both-correct).
- **Strictly descriptive diagnostics (applying the EXACT same frozen
  `FOLD-DIRECT-28` and `FOLD-RIDGE-28` maps — zero refitting):**
  - **`TEXT-H1 → FOLD → H2`** (separating `LATENT-H1` slot-injection
    loss from foldback loss, with its own `WRONG-Q` and `PERM-H1`).
  - **`FOLD-SINGLE → H2`** (plain 1-word Hop 1, separating 4-slot
    selection loss from late-to-early mapping loss).
  - **Depth curve (`L_out ∈ {18, 22, 26}`):** `FOLD-DIRECT-{18,22,26}`
    and `FOLD-RIDGE-{18,22,26}` on `LATENT-H1` (with `N_train` OOF
    centered/raw cosine).
  - **Offline logit-lens readout:** `lm_head(final_norm(·))` top-1 `m`
    accuracy on raw `h_hop1(28)` and folded `h_hat` (explicitly noting if
    folded vectors decode to `m` top-1), plus `N_eval` **centered and raw
    cosine** and `rel_l2` vs Hop 2 `T` slot 44.

## Seal order, preconditions, decision table and stop rule

Score full-vocabulary greedy next-token accuracy (lowest ID on ties).
Report **category first**, then copy and all-four. All primary lower
bounds use 200,000 whole-bank resamples (`30` disjoint banks,
`PCG64(242)`, linear quantiles) at `α = 0.05 / 2 = 0.025`.

1. **Stage 1 — Pre-patch text & chain gate (`screen.json`, BEFORE any
   ridge fit or patching):**
   - `TEXT-H1` `copy` `lb ≥ 90.0%`; `GOLD-H2` clears Step 1's text gate
     (`category ≥ 80%`, `copy ≥ 80%`, `all_four ≥ 50%`, gains over
     `N > 0`); actual decoded **`TEXT-CHAIN`** clears `category ≥ 80%`,
     `copy ≥ 80%`, and `all_four ≥ 70%`. Any miss stops for review
     (`text_miss`, zero fitting, zero patching).
2. **Stage 2 — Post-patch validity preconditions (any miss →
   `inconclusive`, kept strictly separate from scientific misses):**
   - Disjointness (`N_train ∩ N_eval == ∅` across all targets,
     distractors, fold means, and `λ` CV) and single-token audit verified.
   - Pinned Step 2 `RES-RECON.safetensors` SHA256 exact match (`42a8b17e...`).
   - Bit-exact self-patch identity (`N` into `N` on Hop 1 4-slot bank
     and Hop 2 slot 44) + byte-exact 120-vector reuse hashes.
   - `ORACLE-U` clears `all_four lb ≥ 70.0%`.
   - `WRONG-Q` old-gold `all_four < 5.0%` on both primary arms.
3. **Stage 3 — Primary decision on `LATENT-H1 → FOLD → H2` (exhaustive
   partition):**
   For each primary arm `a ∈ {FOLD-DIRECT-28, FOLD-RIDGE-28}`, evaluate
   six `α = 0.05/2` checks (plus `not ridge_overfit` for `FOLD-RIDGE-28`):
   - (i) `category(a) lb ≥ 80.0%`,
   - (ii) `copy(a) lb ≥ 80.0%`,
   - (iii) `all_four(a) lb ≥ 70.0%`,
   - (iv) matched chain parity: paired
     `all_four(a) − all_four(TEXT-CHAIN) lb > −15.0 pp`,
   - (v) `WRONG-Q` active switch `new_gold_all_four(a) lb ≥ 70.0%`,
   - (vi) `PERM-H1` moved-payload `all_four(a) lb ≥ 70.0%`.
   - **`PASS_DIRECT`:** `FOLD-DIRECT-28` clears (i)–(vi) → zero-parameter
     end-to-end latent foldback matches the text chain.
   - **`PASS_RECON`:** `FOLD-DIRECT-28` does not pass, AND
     `FOLD-RIDGE-28` clears (i)–(vi) without `ridge_overfit` → CE-free
     closed-form ridge foldback matches the text chain (pre-declared
     fallback).
   - **`PARTIAL`:** Neither passes, AND at least one primary arm clears
     `all_four(a) lb ≥ 40.0%` with `WRONG-Q` old-gold `< 5.0%` and
     `new_gold_all_four ≥ 40.0%` → report `TEXT-H1`, `FOLD-SINGLE`,
     depth curve, and offline logit-lens breakdown for review.
   - **`FAIL` (stop rule):** No primary arm clears `all_four(a) lb ≥ 40.0%`
     (or `FOLD-DIRECT-28` fails and `FOLD-RIDGE-28` triggers
     `ridge_overfit` while failing) → **stop single-vector frozen
     late-to-early foldback** and pivot to multi-slot/K-V workspaces or
     lightweight in-backbone adapters.

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline, closed-form
FP64 ridge only (no SGD, estimated ~100–140 s total). Save `plan.json`,
`manifest.json`, `initial.json`, `screen.json` (sealed pre-patch),
`ridge-seal.json` (4-fold OOF centered/raw cosines, `λ*`, `.safetensors`
hashes), all per-batch `.npz`/`.json` archives, `logit-lens.json`,
`completed.json`, and `report.json`; recount strictly from disk and
stop for review.
