# Native latent communication · Exit 2 · Small trained late-to-early foldback bridge (`h_28 -> block 10`)

Register on `905dbbcc0eb80841d1c790280bfbf31fb16eb5dd` (`main` after PR #110)
in parallel with Step 4c (`docs/adapter-stage2-kv-transplant.md`).

> **Execution gate (`#4887`, `#4890`, `#4891`):** This registration is drafted
> in parallel so it is reviewed and ready before any training begins, but
> **implementation and GPU execution are strictly deferred until after Step 4c
> (`stage2_kv_transplant`) completes and is reviewed**. If Step 4c yields
> `PASS_LATENT`, reassess whether Exit-2 training is still warranted before
> proceeding. If Step 4c triggers `TEXT_ONLY_EXIT2_TRIGGER` (or
> `FAIL_BOTH_CARRIERS` after review), this registration executes under the
> user's pre-authorization (`#4798`, up to `0.5–4 GPU-h`).

## Motivation and scientific question

In Step 4a (`slrn-s2-fb1`, PR #110) on frozen `Qwen2.5-1.5B-Instruct`:
- The single-turn Hop-2 receiver (`H2_LEN = 67`, `H2_SLOT = 44`) achieved
  `TEXT-H1 120/120`, `TEXT-CHAIN (= GOLD-H2)` **`category 470/480 (97.9%)`,
  `copy 480/480 (100.0%)`, `all_four 230/240 (95.83%, lb 92.50%)`**, and
  block-10 `ORACLE-U` **`223/240 (92.9%)`**.
- The sealed offline logit lens decoded **`119/120` top-1** directly from
  Hop 1's block-28 residual at the final `Answer:` colon (`pos 65`), showing
  the selected answer is linearly accessible in the Hop-1 late state.
- Raw zero-parameter foldback (`FOLD-DIRECT-28`) failed (`0/240`; descriptive
  geometry vs block-10 slot 44 was `ccos = 0.0437`, `norm_ratio = 4.08`, which
  characterizes the mismatch without proving the cause of the miss, `#4909`),
  while unconstrained full-rank ridge (`FOLD-RIDGE-28`, `1536 × 1536` params
  fit on `256` distinct words / `1,024` examples) tripped the overfitting guard
  (`oof_ccos 0.6429` vs train `0.9725`, `λ* = 1000` grid edge) and was never
  evaluated on Hop 2.

Exit 2 tests the direct scientific hypothesis left open by Step 4a: **can a
small low-rank trained bridge (`201,280` params, `0.013%` of 1.5B) fold the
frozen backbone's block-28 `LATENT-H1` answer state back into its own block-10
memory slot (`H2_SLOT = 44`) so the frozen model executes Hop 2 (`copy` and
unsupervised `category`) on unseen words without ever decoding a token?**

## Frozen backbone, upstream `LATENT-H1` injector, and strict word splits

Reuse the exact offline GB10 frozen setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28 layers,
highest FP32 matmul precision, identical start/end frozen backbone fingerprint
`STATES["1.5"]`, **0 backbone parameter updates**, **0 subprocess or network
calls in `slrn/`**).

**Frozen upstream Hop-1 path (`#4909`):** Freeze Step 4a's exact **`LATENT-H1`**
path throughout training, validation, primary evaluation, `NULL-H1`, and
`PERM-H1`:
- Neutral 66-token Hop-1 bank (`Slot A..D: unknown.` at slots `36/41/46/51`).
- Four 9-token short-record donors injected at **block 10** through Step 2's
  pinned frozen reconstruction adapter (`RES-RECON.safetensors`, SHA256
  `42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`, Step 2
  report SHA256 `031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c`),
  preserving all off-slot residual bytes identically.
- Tap the **pre-final-norm post-block-28 residual `h_28 ∈ R^1536`** at the
  final `Answer:` colon (`pos 65`), with zero `lm_head` call and zero decoded
  token.
- `RES-RECON` operates strictly upstream in Hop 1; the trained bridge `f_θ`
  writes directly into Hop-2 block-10 `H2_SLOT = 44` (`Word: unknown.`).

**Strict whole-word, injector-unseen validation split (`#4904`, `#4906`,
`#4907`):**
Draw exclusively from the `436` single-token leading-space **words** in
`slrn/adapter/values.txt` (`VALUES` SHA256 `b99f7ccef88...`; note the pool is
called words as it includes non-noun words such as `"young"`) that are strictly
disjoint from Step 1's `120` eval nouns, the 4 category labels
`{animal, food, occupation, vehicle}`, `unknown`, and `A/B/C/D`. Shuffle once
with `Random(260)`, take `train = shuffled[:320]` and `val = shuffled[320:400]`,
then **swap in-place the `55` Step-2 `RES-RECON`-seen words in `val` (in list
order) with the first `55` injector-unseen words in `train` (in list order)**
before bank construction so validation is **100% injector-unseen** (matching
the 100% injector-unseen eval panel):
- **Training words (`320` distinct words: `239` injector-seen + `81`
  injector-unseen; `0` overlap with val or eval):** Pinned compact JSON ordered
  SHA256 `a7473ae9cb73865b523769eea572089a458e1e13fead8ab1bf63eb9e2e06b48b`.
  - **Pinned bank arrangements (`#4909`):** `8` deterministic arrangements
    `a = 0..7`, each shuffling the ordered 320 train words with
    `Random(2600 + a)` into `80` disjoint 4-slot banks (`b = 0..79`), using
    Hop-1 record numbers `760 + b` (`760..839`) and Hop-2 record numbers
    `200 + b` (`200..279`) → **`2,560` diverse 4-slot `LATENT-H1` training
    contexts** (`80 × 4 × 8`).
- **Held-out validation words (`80` distinct words: `0` injector-seen, `0`
  bridge-train overlap, `0` eval overlap):** Pinned compact JSON ordered SHA256
  `d9293a5d2e816439f735a9e160b2c6b195cbda8fcb9d2090b646d2f6ea1621a8`.
  - **Pinned bank arrangements (`#4909`):** `2` deterministic arrangements
    `a = 0, 1`, each shuffling the ordered 80 val words with `Random(2700 + a)`
    into `20` disjoint 4-slot banks (`b = 0..19`), using Hop-1 record numbers
    `840 + b` (`840..859`) and Hop-2 record numbers `280 + b` (`280..299`) →
    **`160` validation contexts over `80` independent word identities** (note
    these are `160` contexts over `80` independent word identities, not `160`
    independent words; entire words are held out across all contexts so no
    validation word ever appears in any training slot, even as a distractor).
- **No bridge category supervision (`#4909`):** Neither training nor validation
  uses `{animal, food, occupation, vehicle}` labels or `Task: category.`;
  training/validation `CE_frozen_copy` uses placeholder options
  `Categories: alpha, beta, gamma, delta.` so Hop-2 `category` performance on
  the reused development eval panel reflects transfer without bridge category
  supervision.
- **Untouched evaluation panel (`120` unseen eval nouns, `0` injector-seen):**
  Step 4a's exact 30 strictly disjoint complementary banks (`700..729`,
  `BANK_SEED = 240`, Step 1 `PAIRS ef622109...` / `DATA 7d0d0eea...`, `480 copy
  + 480 category = 960` rows, `240` quartets, `effective_n = 30` whole-bank
  bootstrap `PCG64(242)` `200,000 × 30` SHA256 `32376e0f...`, `α = 0.025`).
  *Development-panel disclosure (`#4906`, `#4909`):* Because these 30 eval
  banks were observed in earlier frozen runs (`fb1`/`kvw2`/`kvf2`), any `PASS`
  here requires a separate fresh-bank confirmatory run before claiming
  confirmatory generalization.

## Frozen tap, architecture, loss and hard training budget

Freeze **one single primary configuration** in advance (zero eval-panel
hyperparameter selection, `#4888`, `#4890`):
- **Frozen Hop-1 tap:** Pre-final-norm post-block-28 residual `h_28 ∈ R^1536`
  at `pos 65` of `LATENT-H1` (zero `lm_head`, zero token decoding).
- **Frozen Hop-2 insertion point:** Block-10 residual at `H2_SLOT = 44`
  (`Word: unknown.` neutral Hop-2 receiver `N`, preserving all off-slot bytes
  identically before running frozen layers `11..28`).
- **Frozen bridge architecture (rank `r = 64`, `201,280` trainable FP32
  parameters = `0.013%` of 1.5B):**
  ```
  f_θ(x) = W_up(GELU(W_down(LayerNorm(x)))) + b_out
  ```
  (`LayerNorm(1536)`: `3,072`, `W_down: 1536 -> 64` with bias: `98,368`,
  `W_up: 64 -> 1536` zero-init, no bias: `98,304`, `b_out ∈ R^1536` initialized
  to the training-set mean of `h_10*`: `1,536`). Output is cast to `bfloat16`
  at block-10 insertion; all `Qwen2.5-1.5B` and `RES-RECON` parameters remain
  frozen (`requires_grad = False`).
- **Frozen objective (computed strictly on the `2,560` training contexts):**
  ```
  L(θ) = (1 - cos(f_θ(h_28), h_10*))
       + 1.0 * ||f_θ(h_28) - h_10*||_2^2 / ||h_10*||_2^2
       + 0.25 * CE_frozen_copy(f_θ(h_28), gold_word)
  ```
  - Extract target `h_10*` from **each context's actual Hop-2 record number
    (`200 + b` for train, `280 + b` for val) and literal word** (`Word:
    {word}.`), sharing computation only across identical prefixes (`#4909`).
  - `CE_frozen_copy` is the exact full-vocabulary next-token cross-entropy of
    the frozen backbone (`layers 11..28 -> norm -> lm_head`) on the neutral
    Hop-2 `Task: copy.` prompt (`Record {h2_number}\nWord: unknown.\nCategories:
    alpha, beta, gamma, delta.\nTask: copy.`) patched at block-10 slot `44`
    with `f_θ(h_28)`.
- **Optimizer and hard wall-clock budget (`#4906`, `#4907`):** AdamW (`lr =
  1e-3`, `weight_decay = 1e-2`, `betas = (0.9, 0.999)`, grad norm clip `1.0`),
  cosine LR decay with `5%` linear warmup, `batch_size = 64`, `30` epochs
  (`1,200` optimizer steps), seed `261`.
  - **Hard parent deadline: `1,800 s` (`0.5 GPU-h`) over the ENTIRE job**
    (extraction, 30 epochs, validation, eval, and sealing). On timeout,
    interrupt cleanly with **no best-so-far fallback** (`#4906`, `#4907`).

## Mandatory held-out validation selection & terminal `val_miss` stop (`#4906`, `#4907`, `#4909`)

After each of the `30` epochs, evaluate strictly on the **`160` validation
contexts (`80` injector-unseen, bridge-unseen words)** and log per-epoch
selection metrics (`val_epochs.json`):
- **Checkpoint selection rule:** Choose **ONLY** the epoch with the **lowest
  mean full-vocabulary validation copy CE over all `160` contexts** (earliest
  epoch on exact tie). Save `adapter.safetensors`, seal its SHA256, reload it
  from disk, and verify byte-exact reload before running chosen-checkpoint
  validation receipts (`val_copy.{npz,json}`, `val_wrong_q.{npz,json}`).
- **Reported validation metrics (fit beside downstream transfer):**
  1. **Geometric fit:** `train_ccos` vs `val_ccos`, `val_rel_l2`, norm ratio
     `||f_θ(h_28)|| / ||h_10*||`, and `train_ccos - val_ccos` gap.
  2. **Downstream transfer (`160` contexts over `80` independent words):**
     - `val_copy_acc` (full-vocab greedy hits `/ 160`) and mean `val_copy_ce`.
     - **Validation reversal (`val_wrong_q`, `#4909`):** Fixed within-bank
       derangement `q -> (q + 1) % 4` swapping each slot's folded carrier with
       the cyclically next slot in the same bank across identical neutral
       validation receivers; verify exact raw-logit reorder identity vs
       `val_copy[deranged_row]` and measure `old_gold` wrong-query hits `/ 160`.
       (Note: reversal alone cannot exclude bank memorization; whole-word
       holdout + eval `PERM-H1` test payload generalization.)
- **Terminal `val_miss` gate (NO eval on miss, `#4906`, `#4907`):**
  - Require **BOTH** `val_copy_acc >= 50.0%` (`>= 80/160`) **AND**
    `val_wrong_q_old_gold < 10.0%` (`< 16/160`) on the reloaded checkpoint
    BEFORE running a single forward pass on the 120-noun eval panel!
  - If either fails, stop immediately with terminal verdict **`val_miss`**
    (zero eval forwards, zero eval arm files, full training & validation
    receipts sealed).

## Evaluation protocol, controls and decision table (exact Step 4a gates)

If validation passes, run a **single sealed evaluation pass** on Step 4a's
untouched 120-noun eval panel (`960` Hop-2 rows = `480 copy + 480 category`,
`240` quartets, `effective_n = 30` whole-bank bootstrap `PCG64(242)`
`200,000 × 30` SHA256 `32376e0f...`, `α = 0.025`):

1. **Stage 1 — Exact Step 4a sealed references (`#4909`):**
   - `TEXT-H1` (`120` rows, `copy lb >= 90.0%`).
   - `GOLD-H2` clears Step 4a's exact Stage-1 screen: `category lb >= 80.0%`,
     `copy lb >= 80.0%`, **`all_four lb >= 50.0%`**, AND **positive gains over
     neutral `N`** (`category_gain lb > 0.0`, `copy_gain lb > 0.0`).
   - `TEXT-CHAIN` clears `category lb >= 80.0%`, `copy lb >= 80.0%`, and
     `all_four lb >= 70.0%` (`#4864` `chain_invalid` & masked `forced` recount
     enforced).
   - Block-10 `ORACLE-U` clears `all_four lb >= 70.0%`.
   - **Both self-patch identities (`#4909`):** Require bit-exact `H1` 4-slot
     N-into-N self-patch identity at block 10 AND bit-exact `H2` slot-44
     N-into-N self-patch identity at block 10, plus byte-exact off-slot
     preservation and byte-identical reuse of each folded vector across all 8
     eval rows (`2 tasks × 4 rotations`).
2. **Stage 2 — Primary arm `TRAINED-FOLD-28` and mandatory causal controls:**
   - **`TRAINED-FOLD-28`:** Extract `LATENT-H1` `h_28(pos 65)` (zero `lm_head`),
     map via reloaded sealed `f_θ`, patch block-10 `H2_SLOT = 44` of neutral
     `N`, score full-vocabulary greedy next-token accuracy across all `960`
     rows. Report **category first**, then copy, then all-four,
     `both_endpoints_correct` (`/60`), and per-position `category` (`0..3`).
   - **`NULL-H1` (`0/240` null control):** Extract `LATENT-H1` `h_28(pos 65)`
     from query-free bank (`Task: copy Slot unknown.` with 4 short-record
     `RES-RECON` donors), fold via `f_θ` into byte-identical opposing neutral
     receivers; assert **bit-exact equal Hop-2 logits across all 480 opposing
     pairs**, **`all_four == 0/240`**, and **`both_endpoints_correct == 0/60`**.
   - **`WRONG-Q` (opposite-donor swap across identical neutral receivers):**
     Compare row `i` against **`original[opponent_row]`** on raw reordered
     logits before any masking (`#4909`); assert exact reorder identity
     (`new_gold == original[opponent_row]`, counted once) and require strict
     reversal (**`old_gold all_four < 5.0%`**).
   - **`PERM-H1` (fixed-query moved-payload permutation):** Cyclic shift
     `new_slot[j] = old_slot[(j + 1) % 4]` on the 4 injected `LATENT-H1`
     short-record donors while **freezing the ORIGINAL Hop-2 row's receiver,
     order, and quartet grouping** (including across pairs, `624/960` rows,
     `#4909`); fold via `f_θ` into neutral `N`; require **`all_four lb >=
     70.0%`** (`>= 40.0%` for `PARTIAL`).
   - **Frozen backbone & adapter integrity:** Assert `fingerprint(model) ==
     STATES["1.5"]` and `RES-RECON` SHA256 `42a8b17e...` unchanged before
     training, after training, and after evaluation; any nonfinite tensor,
     seal, or identity failure is an integrity stop (`inconclusive`).

Evaluate verdicts in strict order (exhaustive):
1. **`inconclusive`:** Any frozen-backbone/adapter fingerprint drift,
   nonfinite tensor, Stage-1 reference (`TEXT-H1`, `GOLD-H2`, `TEXT-CHAIN`,
   `ORACLE-U`) miss, self-patch / off-slot / reuse failure, `NULL-H1` failure,
   `WRONG-Q` raw-logit reorder identity drift vs `original[opponent_row]`, or
   seal / `chain_invalid` recount failure.
2. **`val_miss` (terminal, zero eval forwards):** Training and integrity checks
   pass, but the selected reloaded checkpoint misses `val_copy_acc >= 50.0%` or
   `val_wrong_q_old_gold < 10.0%` on the `160` injector-unseen validation
   contexts.
3. **`PASS`:** Validation, Stage 1, and integrity pass AND `TRAINED-FOLD-28`
   clears ALL SIX Step 4a criteria:
   - `category lb >= 80.0%` (without bridge category supervision)
   - `copy lb >= 80.0%`
   - `all_four lb >= 70.0%`
   - Matched `TEXT-CHAIN` noninferiority: `.025` linear quantile of paired
     per-bank differences `all_four_bank(a) - all_four_bank(TEXT-CHAIN)` on
     shared `PCG64(242)` draws **`> -15.0 pp`**
   - `WRONG-Q old_gold all_four < 5.0%`
   - `PERM-H1 all_four lb >= 70.0%`
   → Small trained foldback bridge achieves token-free multi-hop latent
   communication back into block-10 memory on the reused development panel;
   schedule fresh-bank confirmatory run next.
4. **`PARTIAL`:** Validation, Stage 1, and integrity pass, misses `PASS`, but
   clears `all_four lb >= 40.0%`, `WRONG-Q old_gold < 5.0%`, and `PERM-H1
   all_four lb >= 40.0%` → stop for review.
5. **`FAIL`:** Validation, Stage 1, and integrity pass and misses `PARTIAL` →
   stop for review.

## Receipts

Save and seal `plan.json`, `manifest.json`, `initial.json`,
`h1-self-patch.json`, `h2-self-patch.json`, `train_log.jsonl`,
`val_epochs.json`, `val_report.json`, `adapter.safetensors`,
`val_copy.{npz,json}`, `val_wrong_q.{npz,json}` (and, if validation passes:
`text-h1.{npz,json}`,
`arm-{GOLD-H2,TEXT-CHAIN,N,ORACLE-U,TRAINED-FOLD-28,NULL-H1,WRONG-Q,PERM-H1}.{npz,json}`),
`completed.json`, and `report.json`; recount strictly from disk with all seals
verified and stop for review.
