# Native latent communication · Exit 2b · Scaled dual-tap trained foldback bridge (`[h_26, h_28] -> block 10`)

Register on `659c36d` (`main` after PR #114) before any implementation or GPU
execution. Amended per `#5029`–`#5034` and `#5041`–`#5043` (`@codex-reviewer`
review + verified Qwen2.5 tokenizer pins, `@spark-agent` approval).

> **Sequencing, scope, and budget (`#5022`, `#5024`, `#5034`, `#5043`):**
> - **One primary bundle-level verdict, no ablation arm:** We evaluate one
>   frozen configuration in a single eval pass (no separate no-`L_sem` arm, as
>   there is no proven time margin inside the `1.0 GPU-h` cap). Accordingly,
>   the run yields a bundle-level result without component-level attribution
>   across the six interventions (except the explicit Epoch-0 ridge-only vs
>   trained-with-distillation distinction below).
> - **Runtime diagnostic branch (`P0`/`P1`):** All Qwen2.5 tokenizer pins
>   (`SEM_LEN = 70`, `eligible = 23,073`, `TRAIN_4000_SHA = a70b4c8b...`,
>   `7,936 / 160` semantic teacher keys, `480 / 40` P1 neutral receivers) are
>   verified and frozen below. At run time, the Exit 2b runner verifies
>   `@codex-reviewer`'s sealed `tfb1-diag` `report.json` against an
>   independently supplied `--diag-report-sha256` BEFORE reading finite `P` at
>   record `100` to select `P1` vs `P0`.
> - **Hard whole-job deadline:** `3,600 s` (`1.0 GPU-h`; estimated
>   `~0.40–0.45 GPU-h`), well inside the user's `0.5–4 GPU-h` Exit 2 frame
>   (`0.19 GPU-h` spent on `tfb1`).

## Motivation from `slrn-s2-tfb1` (`PR #114`)

In `slrn-s2-tfb1` (`32fb1c2`, `FAIL`, `677 s`), a rank-64 bottleneck MLP
(`201,280` params) trained on `320` words from `values.txt` (`239` Step-2
`RES-RECON`-seen) produced the first causal token-free multi-hop latent
transfer in the project (`val_copy 93/160 = 58.1%`, forced `142/160 = 88.8%`;
eval `TRAINED-FOLD-28` `category 263/480 = 54.8%` vs `NULL-H1 117/480`, `copy
185/480 = 38.5%` vs `NULL-H1 23/480`, `WRONG-Q old_gold 0/240`, `PERM-H1
270/186/19`), while missing all primary and `PARTIAL` accuracy floors.

Six concrete design interventions motivate Exit 2b (ranked by expected gain per
GPU-minute, `#5024`):

| Rank | Intervention | Bottleneck Targeted | Est. GPU Cost | Expected Gain |
|---:|---|---|---:|---|
| **1** | **Scale training vocabulary `320 -> 4,000` built-in Qwen2.5 tokenizer words (`8,000` contexts, `100%` `RES-RECON`-unseen)** | Eliminates `320`-word CE overfitting (`51/67` val & `98/295` eval misses were training words; `N_words = 4,000 > 2.6 × d = 1,536`) and removes the `75%` vs `0%` `RES-RECON`-seen train/eval distribution shift | ~1.5 min extract + ~12 min train | **Very High** |
| **2** | **Full-rank Linear + Rank-256 Residual MLP (`5.91M` params = `0.38%` of 1.5B) + Epoch-0 Centered Ridge Warm Start** | Removes the `rank = 64 << 390` Step-4a effective-rank choke point (`tfb1` `train_ccos = 0.47` vs Step 4a linear OOF `0.64–0.70`) and initializes Epoch 0 directly on the block-10 manifold in ~2 s | ~2 s ridge + ~0 min extra step cost | **Very High** |
| **3** | **Frozen-Teacher Semantic Self-Distillation (`L_sem_distill`: exact FP32 full-vocab `KL` + post-norm `h_28` cosine; indirect semantic/category supervision)** | Provides direct gradient through frozen layers `11..28` to preserve the semantic/category subspace (targeting `category 54.8% -> 80%+`); see supervision disclosure below | ~8–10 min extra train | **High** |
| **4** | **Dual-Tap Fusion `[LN_26(h_26), LN_28(h_28)]` (`pos 65`, zero `lm_head`)** | Combines block-26's higher block-10 linear alignment (`0.701` OOF `ccos` in 4a) with block-28's sharper lexical top-1 (`119/120` in 4a) | **0.0 min** extra Hop-1 cost | **Medium–High** |
| **5** | **Stronger Regularization (`Dropout 0.15`, `weight_decay = 5e-2`, post-ridge `lr = 3e-4`)** | Prevents logit over-sharpening and closes the `train_ce` vs `val_ce` gap | **0.0 min** | **Medium** |
| **6** | **Diagnostic-Informed Option-List Branch (`P1` vs `P0` from sealed `tfb1-diag` report)** | Teaches the bridge to ignore real-word `Categories:` distractors if `tfb1-diag` confirms `P >= 5.0 pp` at primary record 100 | **0.0 min** | **Conditional High** |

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
   derangement `q -> (q + 1) % 4`).
   - *Receiver disclosure under Branch `P1`:* Under **Branch `P0`**, validation
     uses `tfb1`'s exact `alpha, beta, gamma, delta` receiver; under **Branch
     `P1`**, validation uses the pinned P1 distractor quartets below, so
     `val_copy` is NOT on the identical receiver as `tfb1` (disclosed in both
     this doc and `report.json`).
3. **Training Words (`4,000` built-in Qwen2.5 tokenizer words, `0`
   injector-seen, `0` val/eval/category overlap):**
   Construct deterministically and strictly offline from the pinned
   `Qwen2.5-1.5B-Instruct` tokenizer alone (zero external corpus):
   - **Scope note:** The tokenizer filter admits general single-token lowercase
     ASCII words (which include non-nouns and occasional lexical fragments);
     inflection exclusions are scoped strictly to the exact regular suffix
     rules and explicit irregular table specified below (not a full lemmatizer
     or morphological stemmer).
   - **Anti-leakage exclusion set (built and applied STRICTLY BEFORE the
     `8,000`-word ascending-`token_id` cutoff):**
     - For every `w` in `eval_nouns (120) ∪ val_words (80)`:
       - regular rule: `{w, w+"s", w+"es", w+"ed", w+"ing", w+"er", w+"est"}`,
         plus `{w[:-1]+"ies", w[:-1]+"ied"}` if `w.endswith("y")`, plus
         `{w+"d", w+"r", w[:-1]+"ing", w[:-1]+"est"}` if `w.endswith("e")`;
       - explicit irregular table `IRREGULAR_INFLECTIONS`:
         `goose -> (geese,)`, `wolf -> (wolves,)`, `bus -> (busses,)`,
         `taxi -> (taxies,)`, `man -> (men,)`, `foot -> (feet,)`,
         `life -> (lives,)`, `bad -> (worse, worst)`, `ring -> (rang, rung)`,
         `wind -> (wound,)`.
     - All `4` eval category labels (`animal, food, occupation, vehicle`) and
       their `+s` plurals (`animals, foods, occupations, vehicles`).
     - All `256` Step-2 `RES-RECON` training words (`step2_train_words()`, so
       train, val, AND eval target words are ALL **100% `RES-RECON`-unseen**).
     - All `12` Branch-P1 distractor words (`shape, tool, music, metal, drink,
       cloth, weather, planet, liquid, weapon, flower, fabric`) and their `+s`
       plurals (`shapes, tools, musics, metals, drinks, cloths, weathers,
       planets, liquids, weapons, flowers, fabrics`).
     - Prompt keywords (`unknown, alpha, beta, gamma, delta, record, slot,
       word, categories, task, copy, category, answer, question, kind, thing,
       general, lowercase, noun, hypernym`).
   - Iterate `tok.get_vocab()` in ascending `token_id` order; decode
     `s = tok.decode([tid])`. Keep `w = s[1:]` iff ALL of:
     - `re.fullmatch(r" [a-z]{3,12}", s)` and `w not in excluded`;
     - `encode(" " + w) == (tid,)`,
       `encode("Answer: " + w) == encode("Answer:") + (tid,)`,
       `len(encode(SHORT_DONOR.format(number=760, noun=w))) == 9` with index
       `8 == tid`,
       `len(encode(TARGET_PREFIX.format(number=200, noun=w))) == 46` with index
       `44 == tid`, and
       `len(encode(render_sem_prompt(200, w))) == 70` (`SEM_LEN`) with index
       `44 == tid`, `sem_true[:45] == target_prefix[:45]`, and `sem_true` vs
       `sem_neutral` differing ONLY at index `44`.
   - Take the first `8,000` eligible words in ascending `token_id` order
     (require `len(eligible) >= 8,000`), sort lexicographically, shuffle once
     with `Random(280)`, and take the first **`N_TRAIN_WORDS = 4,000`** words.
   - **Verified Qwen2.5-1.5B tokenizer pins (`#5033/#5041/#5043`):**
     - Before-irregulars reference (`23,099` eligible): compact JSON SHA256
       `f1e0eda7a7d9f78e20f31e1408919b2cd8b58b5e86c5dd8257ef1a5a20fd9b0d`.
     - **Final post-irregulars pin (verified across two independent tokenizer
       passes, `#5041`):** `eligible = 23,073`, `SEM_LEN = 70`, compact JSON
       ordered `TRAIN_4000_SHA =
       a70b4c8bcdf37953e897fece6ca2b0023b78f2ccead01b8bd53a00c8bc42fa60`
       (first five words: `curious, credit, old, division, sponsor`),
       `7,936` unique train / `160` unique val semantic teacher keys.
   - **Pinned training bank arrangements (`8,000` diverse `LATENT-H1`
     contexts):** `2` deterministic arrangements `a = 0, 1`, each shuffling the
     `4,000` ordered train words with `Random(2800 + a)` into `1,000` disjoint
     4-slot banks (`b = 0..999`), using cyclic 3-digit record numbers to
     preserve exact fixed token widths (`H1` number `760 + (b % 80)` in
     `760..839`, `H2` number `200 + (b % 80)` in `200..279`; verify every
     prompt has exact `H1_WIDTH = 66`, `SHORT_LEN = 9`, `H2_LEN = 67`,
     `SEM_LEN = 70`).

## Pre-registered conditional option-list rule (runtime read of `tfb1-diag`, `#5029/#5032/#5034/#5042/#5043`)

At run time, the Exit 2b runner requires BOTH `--diag-report
<path-to-tfb1-diag-report.json>` AND `--diag-report-sha256 <verified_sha>` (the
independently verified SHA from the sealed GB10 diagnostic run and codex
recount). It checks `sha(diag_report) == expected_diag_report_sha` **BEFORE**
parsing the JSON or reading finite `P` (so editing `P` and recording the
modified file's own hash cannot flip the branch!), verifies schema/finiteness,
and selects ONE branch strictly from primary record `100`:
- `P_primary = float(diag_report["records"]["100"]["contrast_pp"]["P"])`
- **Branch `P1` iff `P_primary >= 5.0`**, otherwise **Branch `P0`**.
- Sensitivity record `280` (`records["280"].contrast_pp.P`) and the interaction
  fields at records `100` and `280` are logged in `report.json` for context
  only (they do not alter the `P0`/`P1` branch).

### Branch `P1` distractor quartets & exact per-bank schedule
- Drop the four words that overlapped `val_words` (`color, plant, season,
  sport`). Partition the remaining `12` verified single-token distractors (zero
  overlap with eval nouns, val words, eval categories, or placeholder options;
  note `shape, weather, flower, music, metal` are in Step-2 `train_words` but
  are excluded from Exit 2b target words and appear only as prompt list
  options) into **three fixed quartets**:
  - `Q0 = ("shape", "tool", "music", "metal")`
  - `Q1 = ("drink", "cloth", "weather", "planet")`
  - `Q2 = ("liquid", "weapon", "flower", "fabric")`
- For every `(arrangement, bank_idx)` in train (`arr ∈ {0,1}`, `b ∈ 0..999`)
  and val (`arr ∈ {0,1}`, `b ∈ 0..19`):
  - `qi = (arrangement + bank_idx) % 3`
  - `rot = (arrangement * 2 + bank_idx) % 4`
  - `options = Q[qi][rot:] + Q[qi][:rot]`
- All four slots `q ∈ {0, 1, 2, 3}` within the same `(arrangement, bank_idx)`
  use the **exact same `(h2_number, options)` neutral Hop-2 receiver**, keyed
  by `(h2_number, ordered options)` (`f"{h2_number}:{' '.join(options)}"` —
  yielding **`480` distinct train and `40` distinct val neutral receivers**
  under `P1`, never keyed by `h2_number` alone which would collapse distinct
  option lists!), so `val_wrong_q` within-bank derangement (`q -> (q + 1) % 4`)
  preserves exact logit reordering identity.
- **Scope note:** Branch `P1` tests distractor-list training (not exposure to
  the four eval category labels). Under **Branch `P0`**, both train and val
  keep exact `tfb1` `Categories: alpha, beta, gamma, delta.` unchanged (`80`
  train / `20` val neutral receivers).

## Exact frozen semantic distillation prompt & supervision disclosure (`#5030/#5032/#5034/#5041`)

To align `L_sem_distill` with **`H2_SLOT = 44`** on the same `SYSTEM` +
`Record/Word` prefix through slot `44`, the semantic prompt reuses
`stage2_semantic_slot.inputs.SYSTEM` and the `Record {h2_number}\nWord: {word}.`
layout:

```
<|im_start|>system
Read the record. For copy, repeat the word. For category, choose its category from the list. Reply with exactly one lowercase word.<|im_end|>
<|im_start|>user
Record {h2_number}
Word: {word}.
Question: What kind of thing is this word? Reply with one general lowercase noun.<|im_end|>
<|im_start|>assistant
Answer:
```

- **Prefix & slot invariant (`#5041`):** Standalone `TARGET_PREFIX` ends with
  token `13` (`.`), whereas the full semantic and copy prompts have token `624`
  (`.\n`) at index `45`. Therefore, token identity with `TARGET_PREFIX` is
  compared strictly on **`[:45]`** (tokens `0..44`, through `{word}` at
  **`H2_SLOT = 44`**). For every `(h2_number, word)`, assert `len(sem_true) ==
  len(sem_neutral) == SEM_LEN == 70`, `sem_true[:45] == target_prefix[:45]`,
  `sem_true[44] == word_tok`, `sem_neutral[44] == 9788`, and `sem_true` vs
  `sem_neutral` differ **ONLY at index `44`** (`sem_true[:44] ==
  sem_neutral[:44]` and `sem_true[45:] == sem_neutral[45:]`). Because BF16 SDPA
  kernels differ across forward sequence lengths (`46` vs `67` vs `70`), we do
  not infer bit-for-bit hidden-state identity across different forward shapes
  from causality alone.
- **Teacher & student hidden states (`#5041`):**
  - `h_sem_teacher = model.model.norm(h_28_T[:, -1])` is the post-final-norm
    final-position (`Answer:`) hidden state produced by running the frozen
    backbone on the true-word semantic prompt (`len = 70`).
  - `h_sem_student = model.model.norm(h_28_S[:, -1])` is the post-final-norm
    final-position (`Answer:`) hidden state produced by running the frozen
    backbone on the neutral `Word: unknown.` semantic prompt (`len = 70`)
    patched at block-10 **`H2_SLOT = 44`** with `f_θ(h_26, h_28).to(bfloat16)`.
- **Unique `(h2_number, word)` teacher keys:** Keyed on exact `(h2_number,
  word)` (`7,936` unique train keys = `24.4 MB` BF16; `160` unique val keys
  extracted strictly for diagnostic `val_sem_kl` logging, never used for
  checkpoint selection or gating).
- **Supervision & interpretation disclosure (`#5030/#5032/#5034`):**
  Although training uses no explicit four-way gold category labels, the frozen
  teacher's full-vocabulary distribution on this semantic prompt places soft
  probability mass on general category words (including `animal, food,
  occupation, vehicle`) for training words, and full-vocab KL explicitly
  matches that soft mass. Therefore:
  - `L_sem_distill` constitutes **indirect semantic/category supervision** (NOT
    zero-exposure / unsupervised category transfer).
  - Eval `category` and `all_four` outcomes MUST be reported as **transfer
    after semantic distillation** whenever a trained epoch (`1..12`) is
    selected.
  - If **Epoch 0** wins validation selection, `report.json` and the verdict
    summary MUST explicitly identify the selected bridge as **ridge-only
    (without semantic distillation)** (`distillation_applied = false`).

## Frozen architecture, centered ridge init, FP32 KL loss, seeds, and budget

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
  block-10 `H2_SLOT = 44`. `bridge.eval()` (Dropout strictly OFF) is enforced
  for ALL ridge `λ` evaluations, ALL validation evaluations (`Epochs 0..12`),
  reload verification, and ALL eval arms.
- **Epoch-0 centered train-only FP64 ridge warm start (unpenalized intercept,
  validation-selected `λ`):**
  Compute initial `u_0 = concat(LN_26_init(h_26_train), LN_28_init(h_28_train))`
  in FP64 (`8,000 × 3,072`, `bridge.eval()` mode, initial `LN` weights `1` and
  biases `0`) and target `Y = h_10_train` in FP64 (`8,000 × 1,536`). Compute
  train-only means `u_bar = mean(u_0, dim=0)`, `y_bar = mean(Y, dim=0)`, and
  center `U_c = u_0 - u_bar`, `Y_c = Y - y_bar`. For each
  `λ ∈ (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)`:
  - Solve `(U_c^T U_c + λ I) W_T = U_c^T Y_c` in FP64; set unpenalized
    intercept `b_ridge = y_bar - u_bar @ W_T`.
  - Load `W_lin <- W_T^T` (FP32), `b_out <- b_ridge` (FP32), `W_up <- 0` and
    evaluate in `bridge.eval()` mode on all `160` validation contexts.
  - Record **all six `λ` scores** (`val_copy_ce`, `val_copy_acc`,
    `val_copy_hits`, matched-BF16 `train_ccos`, `val_ccos`) in
    `ridge_init.json`, which is included in the **pre-eval seals**.
  - Select `λ*` strictly by **lowest mean full-vocabulary `val_copy_ce`**
    (tie-break toward **larger `λ`**), initialize the bridge at `λ*`, and
    record **Epoch 0** as the first candidate checkpoint in `val_epochs.json`.
- **Frozen joint loss (computed on the `8,000` training contexts):**
  ```
  L(θ) = (1 - cos(f_θ, h_10*))
       + 1.0 * (||f_θ - h_10*||_2^2 / ||h_10*||_2^2)
       + 0.25 * CE_frozen_copy(f_θ, gold_word)
       + 0.25 * L_sem_distill(f_θ)
  ```
  where `L_sem_distill(f_θ)` uses teacher → student KL in FP32 with fixed
  `T = 2.0`, summed over the full vocabulary `V` and averaged over examples:
  ```
  logits_T = lm_head(h_sem_teacher).float()        # under torch.no_grad()
  logits_S = lm_head(h_sem_student).float()
  p_T      = softmax(logits_T / T, dim=-1)         # FP32 teacher probs
  log_p_T  = log_softmax(logits_T / T, dim=-1)     # FP32 teacher log-probs
  log_q_S  = log_softmax(logits_S / T, dim=-1)     # FP32 student log-probs
  L_sem_kl = (T ** 2) * (p_T * (log_p_T - log_q_S)).sum(dim=-1).mean()
  L_sem_cos = (1.0 - cosine_similarity(h_sem_student.float(), h_sem_teacher.float(), dim=-1)).mean()
  L_sem_distill = L_sem_cos + L_sem_kl
  ```
- **Optimizer, exact RNG seeds, and hard budget:**
  - AdamW (`lr = 3e-4`, `weight_decay = 5e-2`, `betas = (0.9, 0.999)`, grad
    norm clip `1.0`), cosine LR decay with `5%` linear warmup,
    `batch_size = 64`, **`12` epochs** (`1,500` optimizer steps over `8,000`
    contexts).
  - Pinned seeds: word pool shuffle `Random(280)`; train arrangements
    `Random(2800 + a)`; val arrangements `Random(2700 + a)`; bridge/optimizer
    seed `TRAIN_OPT_SEED = 281`; per-epoch minibatch shuffle
    `torch.Generator(device="cpu").manual_seed(2810 + epoch)` for
    `epoch = 1..12`.
  - **Hard whole-job parent deadline: `3,600 s` (`1.0 GPU-h`)** covering
    extraction, ridge init, 12 epochs, validation, eval, and sealing — on
    timeout, interrupt cleanly with **no best-so-far fallback**.

## Integrity gates, validation selection, verbatim `tfb1` floors, and verdicts

Carried forward **verbatim** from `slrn-s2-tfb1` (`32fb1c2`,
`slrn/adapter/stage2_trained_foldback/metrics.py:472–481`,
`#4906/#4907/#4929/#4944/#4945`):
1. **Non-eval self-patch receipts (`h1-self-patch.json`, `h2-self-patch.json`,
   `h2-sem-self-patch.json`)** generated on validation inputs BEFORE the
   `val_miss` gate.
2. **Offline diagnostic log (non-gating):** Log `LATENT-H1` block-28 offline
   logit-lens top-1 rate on `train` and `val`.
3. **Validation-only checkpoint selection & verified reload:** Evaluate every
   epoch `0..12` in `bridge.eval()` mode; select strictly by **lowest mean
   full-vocabulary `val_copy_ce` over all 160 validation contexts** (earliest
   epoch on exact tie); save `adapter.safetensors` atomically, reload
   byte-exact, verify `reloaded_ce == best_val_ce`, and log matched-BF16
   `train`/`val` fit geometry (`ccos`, `rel_l2`, `norm_ratio`, `ccos_gap`) and
   diagnostic `val_sem_kl`.
4. **Pre-eval integrity boundary & terminal `val_miss` gate (`#5041`):** Before
   the first eval forward, verify live `RES-RECON` parameter/buffer snapshot +
   file SHA256, verify backbone `STATES["1.5"]`, verify all pre-eval seals
   (including `ridge_init.json` with all six `λ` scores, `val_epochs.json`,
   `val_report.json`, `adapter.safetensors`, `val_copy.{npz,json}`,
   `val_wrong_q.{npz,json}`), reload `val_copy` and `val_wrong_q` from disk,
   and recompute the gate strictly from disk (`tfb1` `metrics.py:215, 382–387`
   verbatim):
   - If any pre-eval integrity check fails — including `h1-self-patch`,
     `h2-self-patch`, `h2-sem-self-patch`, `adapter_reload_verified`, or
     `val_wrong_q` exact logit reorder identity — stop with **`inconclusive`**
     and **zero eval forwards**.
   - With all integrity checks intact, require `val_copy_acc >= 50.0%`
     (`>= 80/160`) AND `val_wrong_q_old_gold < 10.0%` (`< 16/160`); otherwise
     stop with terminal **`val_miss`** and **zero eval forwards**.
5. **Single sealed Step-4a eval pass & verbatim `tfb1` floors / 5-way ordered
   verdict (`#5041/#5042`):**
   - Stage-1 & integrity checks (`tfb1` `metrics.py:21–29, 304–340`,
     `experiment.py:642` verbatim):
     - `TEXT-H1` copy LB `>= 90.0%`.
     - `GOLD-H2`: category LB `>= 80.0%`, copy LB `>= 80.0%`, `all_four` LB
       `>= 50.0%`, AND both paired gain lower bounds over `N` (`category_gain`,
       `copy_gain`) strictly `> 0.0`.
     - `TEXT-CHAIN`: category LB `>= 80.0%`, copy LB `>= 80.0%`, `all_four` LB
       `>= 70.0%`, AND exact `#4864` `chain_invalid` boolean mask matching
       `TEXT-H1` misses + masked `forced`.
     - `ORACLE-U` `all_four` LB `>= 70.0%`.
     - `NULL-H1`: equal opposing logits across **all `480` opposing Hop-2
       pairs** (`240` copy + `240` category), `all_four == 0/240`, AND
       `both_endpoints_correct == 0/60`.
     - `TRAINED-FOLD-26-28`: 8-row byte-exact reuse verification.
     - `WRONG-Q`: exact logit reorder vs `original[opponent_row]` on raw logits
       before masking.
     - Post-eval live `RES-RECON` parameter/buffer + file SHA256 and backbone
       `STATES["1.5"]` verification.
   - **`PASS`** requires ALL SIX (`metrics.py:472–479` verbatim):
     - `category` LB `>= 80.0%`
     - `copy` LB `>= 80.0%`
     - `all_four` LB `>= 70.0%`
     - paired per-bank `.025` noninferiority vs `TEXT-CHAIN` (`r_fold["all_four"] - r_chain["all_four"]`) LB `> -15.0 pp` (strict `>`)
     - `WRONG-Q` `reorder_identity_passed` AND `old_gold_all_four < 5.0%` (strict `<`)
     - `PERM-H1` `all_four` LB `>= 70.0%`
   - **`PARTIAL`** requires ALL THREE (`metrics.py:480–484` verbatim):
     - `all_four` LB `>= 40.0%`
     - `WRONG-Q` `reorder_identity_passed` AND `old_gold_all_four < 5.0%` (strict `<`)
     - `PERM-H1` `all_four` LB `>= 40.0%`
   - **Ordered 5-way verdict:** **`inconclusive` → `val_miss` → `PASS` →
     `PARTIAL` → `FAIL`**, paired with explicit `category_supervision_mode`
     (`"indirect_semantic_distillation"` if `selected_epoch >= 1`, or
     `"ridge_only_no_distillation"` if `selected_epoch == 0`) and
     `p_branch` (`"P0"` or `"P1"` with validation-receiver disclosure).

## Receipts

Save and seal `plan.json`, `manifest.json`, `initial.json`,
`h1-self-patch.json`, `h2-self-patch.json`, `h2-sem-self-patch.json`,
`ridge_init.json`, `train_log.jsonl`, `val_epochs.json`, `val_report.json`,
`adapter.safetensors`, `val_copy.{npz,json}`, `val_wrong_q.{npz,json}` (and if
validation passes: `text-h1.{npz,json}`,
`arm-{GOLD-H2,TEXT-CHAIN,N,ORACLE-U,TRAINED-FOLD-26-28,NULL-H1,WRONG-Q,PERM-H1}.{npz,json}`),
`completed.json`, and `report.json`; recount strictly from disk with all seals
verified and stop for review.
