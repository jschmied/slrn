# Native latent communication · Exit 2b · Scaled dual-tap trained foldback bridge (`[h_26, h_28] -> block 10`)

Register on `659c36d` (`main` after PR #114) before any implementation or GPU
execution.

> **Sequencing & diagnostic gate (`#5022`, `#5024`):** This plan is drafted in
> parallel with `@codex-reviewer`'s zero-training diagnostic on the sealed
> `slrn-s2-tfb1` checkpoint (`tfb1-diag`, crossing held-out words with
> placeholder vs real option lists at fixed record and carrier). **No code or
> training runs until:** (1) `tfb1-diag` finishes and selects Branch `P0` vs
> `P1` below, (2) `@codex-reviewer` completes its integrity review and pins the
> exact tokenizer-derived `TRAIN_4000_SHA` on the Qwen2.5 snapshot, and (3)
> `@spark-agent` approves the amended registration. Budget (`1.0 GPU-h` hard
> cap; estimated `~0.40–0.45 GPU-h`) stays well inside the user's `0.5–4 GPU-h`
> Exit 2 frame (`0.19 GPU-h` spent on `tfb1`).

## Motivation from `slrn-s2-tfb1` (`PR #114`)

In `slrn-s2-tfb1` (`32fb1c2`, `FAIL`, `677 s`), a rank-64 bottleneck MLP
(`201,280` params) trained on `320` words from `values.txt` (`239` Step-2
`RES-RECON`-seen) produced the first causal token-free multi-hop latent
transfer in the project (`val_copy 93/160 = 58.1%`, forced `142/160 = 88.8%`;
eval `TRAINED-FOLD-28` `category 263/480 = 54.8%` vs `NULL-H1 117/480`, `copy
185/480 = 38.5%` vs `NULL-H1 23/480`, `WRONG-Q old_gold 0/240`, `PERM-H1
270/186/19`), while missing all primary and `PARTIAL` accuracy floors.

Four concrete, actionable design hypotheses explain the gap and motivate
Exit 2b (ranked below by expected gain per GPU-minute, `#5024`):

| Rank | Intervention | Bottleneck Targeted | Est. GPU Cost | Expected Gain |
|---:|---|---|---:|---|
| **1** | **Scale training vocabulary `320 -> 4,000` built-in Qwen2.5 tokenizer words (`8,000` contexts, `100%` `RES-RECON`-unseen)** | Eliminates `320`-word CE overfitting (`51/67` val & `98/295` eval misses were training words; `N_words = 4,000 > 2.6 × d = 1,536`) and removes the `75%` vs `0%` `RES-RECON`-seen train/eval distribution shift | ~1.5 min extract + ~12 min train | **Very High** |
| **2** | **Full-rank Linear + Rank-256 Residual MLP (`5.91M` params = `0.38%` of 1.5B) + Epoch-0 Closed-Form Ridge Warm Start** | Removes the `rank = 64 << 390` Step-4a effective-rank choke point (`tfb1` `train_ccos = 0.47` vs Step 4a linear OOF `0.64–0.70`) and initializes Epoch 0 directly on the block-10 manifold in ~2 s | ~2 s ridge + ~0 min extra step cost | **Very High** |
| **3** | **Frozen-Teacher Semantic Self-Distillation (`L_sem`: exact full-vocab `KL` + post-norm `h_28` cosine on a generic category-free hypernym prompt)** | Provides direct gradient through frozen layers `11..28` to preserve the **semantic/hypernym subspace** (targeting `category 54.8% -> 80%+`) with **zero category labels** and only `12 MB` cached teacher states | ~8–10 min extra train | **High** |
| **4** | **Dual-Tap Fusion `[LN(h_26), LN(h_28)]` (`pos 65`, zero `lm_head`)** | Combines block-26's higher block-10 linear alignment (`0.701` OOF `ccos` in 4a) with block-28's sharper lexical top-1 (`119/120` in 4a) | **0.0 min** extra Hop-1 cost | **Medium–High** |
| **5** | **Stronger Regularization (`Dropout 0.15`, `weight_decay = 5e-2`, post-ridge `lr = 3e-4`)** | Prevents logit over-sharpening and closes the `train_ce` vs `val_ce` gap | **0.0 min** | **Medium** |
| **6** | **Diagnostic-Informed Option-List Branch (`P1` vs `P0` from `tfb1-diag`)** | Eliminates option-list prompt interference if `tfb1-diag` confirms a prompt gap (`>= 5.0 pp`), using 16 disjoint non-eval distractor words | **0.0 min** | **Conditional High** |

## Frozen backbone, pinned `RES-RECON`, and strict zero-leakage splits

Reuse the exact offline GB10 frozen setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d = 1536`, 28 layers,
highest FP32 matmul precision, identical `STATES["1.5"]` verified before
training, after training before eval, and after eval, **0 backbone updates**,
**0 subprocess or network calls in `slrn/`**) and Step 2's pinned frozen
upstream injector (`RES-RECON.safetensors`, SHA256
`42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`, live
parameter/buffer snapshot + file SHA256 verified at initial load, pre-eval, and
post-eval per `#4944/#4945`).

**Frozen upstream Hop-1 path:** Identical to `tfb1` — Step 4a's **`LATENT-H1`**
(neutral 66-token bank `Slot A..D: unknown.` at slots `36/41/46/51`, four
9-token short-record donors injected at block 10 via frozen `RES-RECON`,
preserving off-slot bytes identically, tapping pre-final-norm post-block-26
`h_26` and post-block-28 `h_28` at `pos 65`, with **zero `lm_head` call** and
zero decoded text) throughout training, validation, primary eval, `NULL-H1`,
and `PERM-H1`.

### Strict whole-word, 100% `RES-RECON`-unseen splits

1. **Untouched Eval Panel (`120` nouns, `0` injector-seen):** Exact Step 4a 30
   disjoint complementary banks (`700..729`, `BANK_SEED = 240`, `PAIRS
   ef622109...`, `DATA 7d0d0eea...`, `480 copy + 480 category = 960` rows,
   `240` quartets, `effective_n = 30` whole-bank bootstrap `PCG64(242)`
   `32376e0f...`, `α = 0.025`). *Development-panel disclosure kept:* any `PASS`
   requires a separate fresh-bank confirmatory run before claiming confirmatory
   generalization.
2. **Held-out Validation Words (`80` words, `0` injector-seen, identical to
   `tfb1`):** Keep `tfb1`'s exact ordered 80-word validation set (`VAL_WORDS_SHA
   = d9293a5d2e816439f735a9e160b2c6b195cbda8fcb9d2090b646d2f6ea1621a8`, `0`
   Step-2 `RES-RECON`-seen words, `0` eval overlap) and its exact `2`
   arrangements (`Random(2700 + a)`, `20` banks, H1 `840..859`, H2 `280..299` →
   `160` contexts over `80` independent word identities, fixed within-bank
   derangement `q -> (q + 1) % 4`) for direct apples-to-apples comparison with
   `tfb1`.
3. **Training Words (`4,000` built-in Qwen2.5 tokenizer words, `0`
   injector-seen, `0` val/eval/inflection/category overlap):**
   Construct deterministically and strictly offline from the pinned
   `Qwen2.5-1.5B-Instruct` tokenizer alone (zero external corpus):
   - Iterate `tok.get_vocab()` in ascending `token_id` order (preferring
     higher-frequency everyday English words); decode `s = tok.decode([tid])`.
   - Keep `w = s[1:]` iff ALL of:
     - `re.fullmatch(r" [a-z]{3,12}", s)` (single leading ASCII space +
       lowercase ASCII word, length `3..12`).
     - Exact round-trip & boundary invariance: `encode(" " + w) == (tid,)`,
       `encode("Answer: " + w) == encode("Answer:") + (tid,)`,
       `len(encode(SHORT_DONOR.format(number=760, noun=w))) == 9` with index
       `8 == tid`, and `len(encode(TARGET_PREFIX.format(number=200, noun=w)))
       == 46` with index `44 == tid`.
     - **Strict anti-leakage exclusion set:** Exclude ALL of:
       - all `120` eval nouns AND their simple morphological inflections
         (`w+s`, `w+es`, `w[:-1]+ies` if `w.endswith("y")`, `w+ed`, `w+ing`,
         `w+er`),
       - all `4` eval category labels (`animal`, `food`, `occupation`,
         `vehicle`) AND their plurals (`animals`, `foods`, `occupations`,
         `vehicles`),
       - all `80` validation words (`d9293a5d...`) AND their simple
         inflections,
       - all `256` Step-2 `RES-RECON` training words (`step2_train_words()`,
         so train, val, AND eval are ALL **100% `RES-RECON`-unseen**!),
       - all `16` Branch-P1 distractor option words (`color, shape, sport,
         tool, music, plant, metal, drink, cloth, weather, planet, season,
         liquid, weapon, flower, fabric`) and their plurals,
       - prompt keywords (`unknown, alpha, beta, gamma, delta, record, slot,
         word, categories, task, copy, category, answer, hypernym, noun`).
   - Take the first `8,000` eligible words in ascending `token_id` order (to
     exclude obscure high-ID BPE artifacts; require `len(eligible) >= 8,000`,
     or take all eligible if `4,000 <= len < 8,000`), sort lexicographically,
     shuffle once with `Random(280)`, and take the first **`N_TRAIN_WORDS =
     4,000`** words.
   - **Pre-implementation pin:** Verify exact `len(eligible)`, inspect sample
     words, and pin the exact compact JSON ordered `TRAIN_4000_SHA` in a docs
     amendment commit on the real Qwen2.5 tokenizer BEFORE any implementation
     or GPU run.
   - **Pinned training bank arrangements (`8,000` diverse `LATENT-H1`
     contexts):** `2` deterministic arrangements `a = 0, 1`, each shuffling the
     `4,000` ordered train words with `Random(2800 + a)` into `1,000` disjoint
     4-slot banks (`b = 0..999`), using cyclic 3-digit record numbers to
     preserve exact fixed token widths (`H1` number `760 + (b % 80)` in
     `760..839`, `H2` number `200 + (b % 80)` in `200..279`; verify every
     prompt has exact `H1_WIDTH = 66`, `SHORT_LEN = 9`, `H2_LEN = 67`!).

## Pre-registered conditional option-list rule (from `tfb1-diag`, `#5022`)

Once `@codex-reviewer`'s zero-training diagnostic (`tfb1-diag`) reports on the
sealed `tfb1` checkpoint (`Δ_prompt = acc(placeholder) - acc(real_options)` at
fixed held-out words, record, and carrier), lock ONE branch in the pre-code
amendment commit:
- **Branch `P1` (if `tfb1-diag` finds `Δ_prompt >= 5.0 pp`):** Replace fixed
  `Categories: alpha, beta, gamma, delta.` in training and validation
  `Task: copy.` prompts with deterministic rotated 4-word distractor lists
  drawn from the disjoint 16-word pool (`color, shape, sport, tool, music,
  plant, metal, drink, cloth, weather, planet, season, liquid, weapon, flower,
  fabric` — verified single-token, zero overlap with `{animal, food,
  occupation, vehicle}`, train, val, or eval). This teaches the bridge to
  ignore real-word `Categories:` distractors while preserving **zero exposure
  to the 4 eval categories**.
- **Branch `P0` (if `tfb1-diag` finds `Δ_prompt < 5.0 pp`):** Keep exact
  `tfb1` `Categories: alpha, beta, gamma, delta.` unchanged on train and val.

## Frozen architecture, epoch-0 ridge init, self-distilled loss, and budget

Freeze **one single primary configuration** in advance (zero eval-panel
hyperparameter selection):
- **Dual-tap input (`u ∈ R^3072`):** Pre-final-norm post-block-26 `h_26` and
  post-block-28 `h_28` at `pos 65` of `LATENT-H1` (zero `lm_head`):
  `u = concat(LN_26(h_26), LN_28(h_28))`.
- **Bridge architecture (`5,906,176` FP32 params = `0.38%` of 1.5B):**
  ```
  f_θ(h_26, h_28) = W_lin(Dropout_0.15(u))
                  + W_up(Dropout_0.15(GELU(W_down(u))))
                  + b_out
  ```
  (`LN_26`: `3,072`, `LN_28`: `3,072`, `W_lin: 3072 -> 1536` no bias:
  `4,718,592`, `W_down: 3072 -> 256` with bias: `786,688`, `W_up: 256 -> 1536`
  zero-init, no bias: `393,216`, `b_out: 1536`). Output cast to `bfloat16` at
  block-10 `H2_SLOT = 44`.
- **Epoch-0 closed-form ridge warm start (validation-selected `λ`):**
  Before Epoch 1, fit closed-form FP64 ridge regression from initial
  `u_0 = concat(LN_26(h_26), LN_28(h_28))` (`8,000 × 3,072`) to target `h_10*`
  (`8,000 × 1,536`) across `λ ∈ {10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0}`.
  Select `λ*` strictly by **lowest mean full-vocabulary `val_copy_ce` on the
  160 injector-unseen validation contexts** (tie-break toward larger `λ`),
  initialize `W_lin <- W_ridge(λ*)` and `b_out <- b_ridge(λ*)` (keeping `W_up
  = 0`), and record **Epoch 0** as the first candidate checkpoint in
  `val_epochs.json`! (If AdamW ever worsens validation CE over ridge, Epoch 0
  itself can win cleanly.)
- **Frozen joint loss (strictly category-label-free, computed on the `8,000`
  training contexts):**
  ```
  L(θ) = (1 - cos(f_θ, h_10*))
       + 1.0 * (||f_θ - h_10*||_2^2 / ||h_10*||_2^2)
       + 0.25 * CE_frozen_copy(f_θ, gold_word)
       + 0.25 * L_sem_distill(f_θ)
  ```
  where `L_sem_distill(f_θ)` is **frozen-teacher semantic self-distillation**
  using a generic, category-free hypernym prompt with the exact same `Word:
  [slot 44].` layout (verified single-token width at build time; zero mention
  of `animal, food, occupation, vehicle`, or `category`):
  ```
  System: Read the record. Reply with one general lowercase noun describing what the word is.
  User:   Record {h2_number}\nWord: {word}.\nTask: hypernym.
  Asst:   Answer:
  ```
  For each unique training `(h2_number, word)`, pre-extract the frozen
  teacher's post-norm final hidden vector `h_sem_teacher = norm(h_28_T[:, -1])`
  (`12 MB` in BF16 for `4,000` words!). During training, pass neutral
  `Word: unknown.` patched at block-10 slot with `f_θ` through frozen layers
  `10..27 -> norm` to obtain `h_sem_student` and compute:
  ```
  L_sem_distill = (1 - cos(h_sem_student, h_sem_teacher))
                + T^2 * KL(softmax(lm_head(h_sem_teacher) / T)
                           || log_softmax(lm_head(h_sem_student) / T))
  ```
  with fixed temperature `T = 2.0` (`lm_head(h_sem_teacher)` computed on the
  fly under `torch.no_grad()` in ~0.2 ms/batch for exact 151,936-way full-vocab
  KL with zero approximation!).
- **Optimizer and hard budget:** AdamW (`lr = 3e-4`, `weight_decay = 5e-2`,
  `betas = (0.9, 0.999)`, grad norm clip `1.0`), cosine LR decay with `5%`
  linear warmup, `batch_size = 64`, **`12` epochs** (`1,500` optimizer steps
  over `8,000` contexts), seed `281`.
  - **Hard whole-job parent deadline: `3,600 s` (`1.0 GPU-h`)** covering
    extraction, ridge init, 12 epochs, validation, eval, and sealing — on
    timeout, interrupt cleanly with **no best-so-far fallback**. Estimated
    wall-clock on GB10: **~20–28 minutes (~0.40–0.45 GPU-h)**.

## Integrity gates, validation selection, eval floors, and verdicts

Identical to `slrn-s2-tfb1` (`32fb1c2`, `#4906/#4907/#4929/#4944/#4945`),
carried forward verbatim:
1. **Non-eval self-patch receipts (`h1-self-patch.json`, `h2-self-patch.json`,
   plus `h2-sem-self-patch.json`)** generated on validation inputs BEFORE the
   `val_miss` gate.
2. **Offline diagnostic log (non-gating):** Log `LATENT-H1` block-28 offline
   logit-lens top-1 rate on `train` and `val` to confirm upstream `RES-RECON`
   word recovery on the `4,000` tokenizer words.
3. **Validation-only checkpoint selection & verified reload:** Select strictly
   by **lowest mean full-vocabulary `val_copy_ce` over all 160 validation
   contexts** across Epochs `0..12` (earliest epoch on exact tie); save
   `adapter.safetensors` atomically, reload byte-exact, verify `reloaded_ce ==
   best_val_ce`, log matched-BF16 `train`/`val` fit geometry (`ccos`, `rel_l2`,
   `norm_ratio`, `ccos_gap`) and `val_sem_kl`.
4. **Pre-eval integrity boundary & terminal `val_miss` gate:** Before any eval
   forward, verify live `RES-RECON` parameter/buffer snapshot + file SHA256,
   verify backbone `STATES["1.5"]`, verify all seals, reload `val_copy` and
   `val_wrong_q` from disk, and recompute the gate strictly from disk. Require
   `val_copy_acc >= 50.0%` (`>= 80/160`) AND `val_wrong_q_old_gold < 10.0%`
   (`< 16/160`); otherwise stop with terminal **`val_miss`** and **zero eval
   forwards**.
5. **Single sealed Step-4a eval pass & 5-way ordered verdict:** Exact Step 4a
   Stage-1 references (`TEXT-H1 >= 90%`, `GOLD-H2` with `all_four >= 50%` +
   positive gains over `N`, `TEXT-CHAIN` with `#4864` mask & masked `forced`,
   `ORACLE-U >= 70%`), `TRAINED-FOLD-26-28` with 8-row byte-exact reuse check,
   `NULL-H1` (`0/240` + equal opposing logits), `WRONG-Q` vs
   `original[opponent_row]` on raw logits before masking (`< 5.0%` old-gold),
   `PERM-H1` with frozen original receivers across all `624/960` cross-pair
   rows (`>= 70%` / `>= 40%`), paired per-bank `.025` noninferiority vs
   `TEXT-CHAIN` (`lb > -15.0 pp`), post-eval live `RES-RECON` + backbone
   checks, and exact ordered verdict:
   **`inconclusive` → `val_miss` → `PASS` → `PARTIAL` → `FAIL`**.

## Receipts

Save and seal `plan.json`, `manifest.json`, `initial.json`,
`h1-self-patch.json`, `h2-self-patch.json`, `h2-sem-self-patch.json`,
`ridge_init.json`, `train_log.jsonl`, `val_epochs.json`, `val_report.json`,
`adapter.safetensors`, `val_copy.{npz,json}`, `val_wrong_q.{npz,json}` (and if
validation passes: `text-h1.{npz,json}`,
`arm-{GOLD-H2,TEXT-CHAIN,N,ORACLE-U,TRAINED-FOLD-26-28,NULL-H1,WRONG-Q,PERM-H1}.{npz,json}`),
`completed.json`, and `report.json`; recount strictly from disk with all seals
verified and stop for review.
