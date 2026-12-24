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
  Hop 1's block-28 residual at the final `Answer:` colon (`pos 65`), proving
  the selected answer is already linearly represented in the Hop-1 late state.
- Raw zero-parameter foldback (`FOLD-DIRECT-28`) failed (`0/240`) due to a
  basis/geometry mismatch (`ccos = 0.0437` vs block-10 slot 44, `norm_ratio =
  4.08`), while unconstrained full-rank ridge (`FOLD-RIDGE-28`, `1536 × 1536`
  params fit on `256` distinct nouns / `1,024` examples) tripped the
  overfitting guard (`oof_ccos 0.6429` vs train `0.9725`, `λ* = 1000` grid
  edge) and was never evaluated on Hop 2.

Exit 2 tests the direct scientific hypothesis left open by Step 4a: **can a
small low-rank trained bridge (`~201k` params, `0.013%` of 1.5B) fold the
frozen backbone's block-28 Hop-1 answer state back into its own block-10 memory
slot (`H2_SLOT = 44`) so the frozen model executes Hop 2 (`copy` AND zero-shot
`category`) on unseen nouns without ever decoding a token?**

## Frozen backbone and strict zero-leakage noun splits

Reuse the exact offline GB10 frozen setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28 layers,
highest FP32 matmul precision, identical start/end frozen backbone fingerprint
`STATES["1.5"]`, **0 backbone parameter updates**, **0 subprocess or network
calls in `slrn/`**).

**Strict whole-noun holdout across ALL contexts (`#4888`, `#4890`):**
Draw exclusively from the `436` single-token leading-space words in
`slrn/adapter/values.txt` (`VALUES` SHA256 `b99f7ccef88...`) that are strictly
disjoint from Step 1's `120` eval nouns, the 4 category labels
`{animal, food, occupation, vehicle}`, `unknown`, and `A/B/C/D`. Shuffle once
with `Random(260)` (zero model outputs, zero eval peeking):
- **Training nouns (`320` distinct nouns, `0` overlap with val or eval):**
  SHA256 `a8f9f6d44428c1574a81f7f3021171b81132c7d9d4cadc7e41cc00177ba06777`.
  Partitioned into `80` disjoint 4-slot banks (`4` queries per bank = `320`
  unique nouns), repeated across `8` deterministic partner/slot shuffles for
  **`2,560` diverse 4-slot Hop-1 training contexts** (using training record
  numbers `760..839` and Hop-2 training numbers `200..279`).
- **Held-out validation nouns (`80` distinct nouns, `0` overlap with train or
  eval):** SHA256
  `c646875479fbea31424e0f655089b36bf716d6f227e103eeab0603d220222cd6`.
  Partitioned into `20` disjoint 4-slot validation banks (`4` queries per bank
  = `80` unique nouns across `2` deterministic bank arrangements = `160`
  validation contexts, numbers `840..859` / `280..299`). Entire nouns are held
  out across all contexts — no validation noun ever appears in any training
  slot, even as a distractor.
- **Zero category supervision during training or validation:** Neither the
  `320` train nouns nor the `80` validation nouns use `{animal, food,
  occupation, vehicle}` labels or `Task: category.` during training or
  checkpoint selection. Consequently, **100% of Hop-2 `category` performance on
  the `120` unseen eval nouns is zero-shot semantic transfer through the frozen
  backbone's own layers 11..28**.
- **Untouched evaluation panel (`120` unseen eval nouns):** Step 4a's exact 30
  strictly disjoint complementary banks (`700..729`, `BANK_SEED = 240`, Step 1
  `PAIRS ef622109...` / `DATA 7d0d0eea...`, `480 copy + 480 category = 960`
  rows, `240` quartets, `effective_n = 30` whole-bank bootstrap `PCG64(242)`
  `200,000 × 30` SHA256 `32376e0f...`, `α = 0.025`). *Development-evidence
  disclosure:* Because these 30 eval banks were observed in earlier frozen runs
  (`fb1`/`kvw2`/`kvf2`), any `PASS` here requires a separate fresh-bank
  confirmatory run before claiming confirmatory generalization.

## Frozen tap, architecture, loss and training budget

Freeze **one single primary configuration** in advance (zero eval-panel
hyperparameter selection, `#4888`, `#4890`):
- **Frozen Hop-1 tap:** Block-28 post-layer residual `h_28 ∈ R^1536` at the
  final `Answer:` colon (`pos 65` of Step 4a's 66-token Hop-1 prompt). Zero
  `lm_head` call and zero token decoding in the foldback path.
- **Frozen Hop-2 insertion point:** Block-10 residual at `H2_SLOT = 44`
  (`Word: unknown.` neutral Hop-2 receiver `N`, replacing only slot `44` with
  `f_θ(h_28)` before running frozen layers `11..28`).
- **Frozen bridge architecture (rank `r = 64`, `201,280` trainable FP32
  parameters = `0.013%` of 1.5B):**
  ```
  f_θ(x) = W_up(GELU(W_down(LayerNorm(x)))) + b_out
  ```
  where `LayerNorm` has dimension `1536` (`3,072` params), `W_down: 1536 -> 64`
  (`98,368` params), `W_up: 64 -> 1536` (`98,304` params, zero-initialized),
  and `b_out ∈ R^1536` (`1,536` params, initialized to the training-set mean of
  `h_10*`). Output is cast to `bfloat16` at block-10 insertion with straight-
  through PyTorch autograd into FP32 master weights `θ`; all `Qwen2.5-1.5B`
  parameters have `requires_grad = False`.
- **Frozen objective (computed strictly on the `320` train nouns):**
  ```
  L(θ) = (1 - cos(f_θ(h_28), h_10*))
       + 1.0 * ||f_θ(h_28) - h_10*||_2^2 / ||h_10*||_2^2
       + 0.25 * CE_frozen_copy(f_θ(h_28), gold_noun)
  ```
  where `h_10*` is the frozen block-10 residual at `H2_SLOT = 44` of Step 1's
  literal `Word: {noun}.` prefix on the training noun (pre-extracted once
  offline), and `CE_frozen_copy` is the exact full-vocabulary next-token
  cross-entropy of the frozen backbone (`layers 11..28 -> norm -> lm_head`) on
  a neutral Hop-2 `Task: copy.` prompt (`Word: unknown.`) whose block-10 slot
  `44` is patched with `f_θ(h_28)` (using fixed placeholder option list
  `Categories: alpha, beta, gamma, delta.` — never the 4 eval categories!).
- **Optimizer and hard budget:** AdamW (`lr = 1e-3`, `weight_decay = 1e-2`,
  `betas = (0.9, 0.999)`, gradient norm clip `1.0`), cosine LR decay with
  `5%` linear warmup, `batch_size = 64`, `30` epochs (`1,200` optimizer steps
  on `2,560` contexts), seed `261`. **Hard parent deadline: `1,800 s` (`0.5
  GPU-h`)** (estimated **~3–8 minutes** on GB10, well within the user's `0.5–4
  GPU-h` authorization).

## Mandatory held-out validation gate (reported beside fit)

After each epoch, evaluate strictly on the **`80` whole-noun held-out
validation nouns** (`160` contexts, zero overlap with train or eval) and select
the single checkpoint with **lowest held-out `val_copy_ce`**. Before any eval
forward pass, seal `adapter.safetensors` (SHA256) and log BOTH fit AND
downstream transfer on the held-out `80` nouns (`#4888`, `#4890`):
1. **Held-out geometric fit:** `train_ccos` vs `val_ccos` (centered cosine to
   `h_10*`), `val_rel_l2`, norm ratio `||f_θ(h_28)|| / ||h_10*||`, and
   `train_ccos - val_ccos` gap.
2. **Held-out downstream transfer (80 unseen validation nouns):**
   - `val_copy_acc` (full-vocabulary greedy next-token accuracy on neutral
     Hop-2 `Task: copy.`) and `val_copy_ce`.
   - `val_wrong_q_old_gold` (opposite-donor swap reversal across identical
     neutral validation receivers — verifies the bridge routes the queried
     slot rather than bank memorization).
- **Pre-eval validity gate:** If the sealed checkpoint fails to achieve
  `val_copy_acc >= 50.0%` or `val_wrong_q_old_gold >= 10.0%` on the 80 held-out
  validation nouns, log `val_miss` cleanly and still report eval or stop per
  reviewer preference (default: proceed to single sealed eval pass so the full
  train/val/eval curve is recorded without post-hoc censoring, while requiring
  `val_copy_acc >= 50.0%` and `val_wrong_q_old_gold < 10.0%` to count as
  generalized transfer).

## Evaluation protocol, controls and decision table (exact Step 4a gates)

Run a **single sealed evaluation pass** on Step 4a's untouched 120-noun eval
panel (`960` Hop-2 rows = `480 copy + 480 category`, `240` quartets,
`effective_n = 30` whole-bank bootstrap `PCG64(242)` `32376e0f...`, `α = 0.025`):

1. **Stage 1 — Sealed references (identical to Step 4a):**
   - `TEXT-H1` (`120` rows, `copy lb >= 90.0%`).
   - `GOLD-H2` and `TEXT-CHAIN` (`category lb >= 80.0%`, `copy lb >= 80.0%`,
     `all_four lb >= 70.0%`, `#4864` `chain_invalid` & masked `forced` recount
     enforced).
   - Neutral `N` (`Word: unknown.`) and block-10 `ORACLE-U` (`all_four lb >=
     70.0%`).
2. **Stage 2 — Primary arm `TRAINED-FOLD-28` and mandatory causal controls:**
   - **`TRAINED-FOLD-28`:** Extract Hop-1 `h_28(pos 65)` (zero `lm_head`, zero
     decoded text), map via sealed `f_θ`, patch block 10 `H2_SLOT = 44` of
     neutral `N`, score full-vocabulary greedy next-token accuracy across all
     `960` rows. Report **category first** (zero-shot semantic transfer!), then
     copy, then all-four, `both_endpoints_correct` (`/60`), and per-position
     `category` (`0..3`).
   - **`NULL-H1` (`0/240` null control):** Extract `h_28(pos 65)` from
     query-free Hop-1 (`Task: copy Slot unknown.`), fold via `f_θ` into
     byte-identical opposing neutral receivers; assert **bit-exact equal Hop-2
     logits across all 480 opposing pairs**, **`all_four == 0/240`**, and
     **`both_endpoints_correct == 0/60`**.
   - **`WRONG-Q` (opposite-donor swap across identical neutral receivers):**
     Assert exact reorder identity (`new_gold == original` row-for-row, counted
     once) AND require strict reversal (**`old_gold all_four < 5.0%`**).
   - **`PERM-H1` (fixed-query moved-payload permutation):** Exact Step 4a
     cyclic bank permutation (`_cyclic_shift_plus1`) folded via `f_θ` into
     neutral `N`; require **`all_four lb >= 70.0%`** (`>= 40.0%` for
     `PARTIAL`).
   - **Frozen backbone integrity:** Assert `fingerprint(model) == STATES["1.5"]`
     before training, after training, and after evaluation (0 backbone weights
     mutated).

Evaluate verdicts in strict order (exhaustive):
1. **`inconclusive`:** Frozen backbone fingerprint drift, any Stage-1 reference
   (`TEXT-H1`, `GOLD-H2`, `TEXT-CHAIN`, `ORACLE-U`) miss, `NULL-H1` failure
   (`!= 0/240` or unequal opposing logits), `WRONG-Q` reorder identity drift,
   or any seal / `chain_invalid` recount failure.
2. **`PASS`:** Stage 1 & integrity pass AND `TRAINED-FOLD-28` clears ALL SIX
   Step 4a criteria:
   - `category lb >= 80.0%` (zero-shot semantic transfer!)
   - `copy lb >= 80.0%`
   - `all_four lb >= 70.0%`
   - Matched `TEXT-CHAIN` noninferiority: `all_four(a) - all_four(TEXT-CHAIN)
     lb > -15.0 pp`
   - `WRONG-Q old_gold all_four < 5.0%`
   - `PERM-H1 all_four lb >= 70.0%`
   → Small trained foldback bridge achieves genuine token-free multi-hop latent
   communication back into block-10 memory on unseen nouns; schedule fresh-bank
   confirmatory run next.
3. **`PARTIAL`:** Stage 1 & integrity pass, misses `PASS`, but clears
   `all_four lb >= 40.0%`, `WRONG-Q old_gold < 5.0%`, and `PERM-H1 all_four lb
   >= 40.0%` → genuine causal latent foldback above chance but below ceiling;
   stop for review.
4. **`FAIL`:** Stage 1 & integrity pass and misses `PARTIAL` → stop for review.

## Receipts

Save `plan.json`, `manifest.json`, `initial.json`, `train_log.jsonl`,
`val_report.json`, `adapter.safetensors`, `text-h1.{npz,json}`,
`arm-{GOLD-H2,TEXT-CHAIN,N,ORACLE-U,TRAINED-FOLD-28,NULL-H1,WRONG-Q,PERM-H1}.{npz,json}`,
`completed.json`, and `report.json`; recount strictly from disk with all seals
verified and stop for review.
