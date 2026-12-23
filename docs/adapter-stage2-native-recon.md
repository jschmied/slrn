# Native latent communication · Step 2 · Activation reconstruction (Residual vs. Attention K/V vs. CE)

Register on `fc14a405c433e480c2bd033264e6daf7e7fdf030` before any
implementation, fitting or GPU scoring. Step 1 ([semantic slot](adapter-stage2-semantic-slot.md),
PR #104) established that full-width native residual swaps transfer from
a standalone plain-text record into a downstream copy + four-way category
task at depths 2, 6 and 10 (`M` and `C` all-four 83.3% and 82.9% at
depth 10; neutral `U` 92.9% at depth 10 and 73.3% at depth 14; depth 26
near 0%).

Step 2 tests whether a **frozen-backbone native interface**—either
zero-parameter or learned strictly by **activation reconstruction**
(never `lm_head` cross-entropy)—can bridge a **short standalone SLRN
record** (noun at zero-based index 8) into Step 1's neutral `U` receiver
(slot 44) across Step 1's 120 reserved unseen nouns, judged strictly by
**functional swap-following equivalence** rather than cosine or MSE.

## Frozen backbone, evaluation panel and disjoint training nouns

Use the Step 1 offline GB10 setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`,
`12` Q heads, `2` GQA KV heads, `head_dim=128`, 28 layers, highest FP32
matmul precision, 600 s hard parent deadline, frozen start/end state
fingerprint).

- **Evaluation panel (`N_eval`, 120 reserved unseen nouns):** Reuse
  `stage2_semantic_slot.inputs.build(tok)` verbatim (`PAIRS` digest
  `ef62210980f56e3bc1c7e3e511898d218a19a216b2928941a24b4096388ed590`,
  `GRID` digest `c3f7c728a6e65d17f29460ea5d392d00a321791670fceb085bb2f4c569784cc6`,
  60 cross-class noun pairs × 4 option rotations × 2 donors × 2 tasks =
  960 rows, slot `44`, width `67`).
- **Disjoint training noun pool (`N_train`, 256 nouns):** Filter the
  512 tokenizer-verified single-token words in `slrn/adapter/values.txt`
  to exclude all 120 Step-1 nouns, the 4 category labels (`animal`,
  `food`, `occupation`, `vehicle`) and `unknown`, leaving 436 strictly
  disjoint single-token nouns. Shuffle those 436 words once with
  `Random(190)` and take the first **256** (`N_train = 256`, sorted;
  unlabelled — zero category labels or category supervision enter any
  fit). Verify `N_train ∩ N_eval == ∅` and verify single-token
  leading-space tokenization and boundary invariance on every noun.
- **Pre-instruction training pairs (`1,024` examples = 256 nouns × 4
  record numbers):** Pair each `N_train` noun with four record numbers
  `200..203` (outside Step 1's `100..159`). For each `(noun, number)`:
  - **Short standalone SLRN donor:** `Entry {number}\nTerm: {noun}`
    encoded from position 0 with no chat wrapper. Verify zero-based
    noun index **8** and length **9** across all 256 `N_train` nouns
    and all 120 `N_eval` nouns (for record numbers `100..203`).
  - **Target `T`-prompt pre-instruction prefix:** Step 1's exact chat
    prefix through `Record {number}\nWord: {noun}.` (length 46, noun at
    slot `44`, stopping strictly before `Categories:` and `Task:`).
    Because causal attention cannot see later tokens, slot 44's hidden
    state and pre-RoPE `(K_l, V_l)` are bit-identical to Step 1's full
    `T` prompt through slot 44.

## Depths, receiver and arms (no compression — Step 4 deferred)

- **Primary depth:** `L* = 10` into Step 1's neutral `U` receiver
  (`Word: unknown.` at slot 44; downstream blocks `10..27` recompute
  all 67 positions with original positions `0..66`).
- **Secondary depth (strictly descriptive — no gate, no promotion):**
  `L = 14` into neutral `U` receiver (matching SLRN's layer-14 tap,
  where Step 1 `U14` scored 86.3% category / 73.3% all-four).

### Primary 4-arm family at `L* = 10` (short index-8 donor, Bonferroni `α = 0.05 / 4`)

1. **`RES-DIRECT` (0 trainable params):** Inject the full-width 1,536-d
   residual from the short standalone donor (index 8) directly at slot
   44 of the neutral `U` receiver at block 10.
2. **`RES-RECON` (198,144 trainable params):** Identity-skip rank-64
   residual adapter at block 10:
   `h_hat = h_ind + b + B(A(h_ind − μ))`, where `μ` is the FP64 mean
   of `h_ind` over the 1,024 `N_train` pairs. Initialize `A` (64 × 1536)
   Xavier-uniform (`seed 191`), `B` (1536 × 64) zeros, `b` (1536) zeros
   (LoRA zero-init: exact `Δ = 0` at step 0 with nonzero step-1
   gradients). Fit 256 AdamW steps (`batch 64`, `rate("C", i)`,
   `betas=(0.9, 0.999)`, `wd=0.01`) minimizing strictly
   vocabulary-agnostic `norm-MSE + (1 − cos)` to the `T`-prompt
   pre-instruction slot-44 residual `h_same` at block 10. Zero `lm_head`
   CE.
3. **`KV-DIRECT-ROPE` (0 trainable params, phase-corrected):** Extract
   the short donor's **pre-RoPE** `(k_ind,l, v_ind,l)` (`2 × 128 = 256`
   BF16 values each per layer) at index 8 for every layer `l ∈ [10, 27]`,
   and replace slot 44's `k_proj` and `v_proj` outputs at layers `10..27`
   of the neutral `U` receiver so `Qwen2Attention` applies slot 44's
   native RoPE phase to `k_ind,l`. Note: re-indexing corrects explicit
   RoPE phase only, not the stored vector's upstream contextualization.
4. **`KV-RECON` (193,536 trainable params at `L* = 10`, matched):**
   Per-layer identity-skip rank-10 adapter on the concatenated 512-d
   pre-RoPE `[k_ind,l, v_ind,l]` vector for each layer `l ∈ [10, 27]`
   (`18 × (10×512×2 + 512) = 193,536` params; `A_l` Xavier-uniform,
   `B_l = 0`, `b_l = 0`). Fit 256 AdamW steps minimizing mean per-layer
   `norm-MSE + (1 − cos)` to the `T`-prompt pre-instruction pre-RoPE
   `[k_same,l, v_same,l]` across `l ∈ [10, 27]`, then inject with
   slot-44 RoPE phase. Zero `lm_head` CE.

### Reference, control and descriptive arms

- **`T` & `N`:** Unmodified true-word and neutral `unknown` text prompts.
- **`ORACLE-U`:** Step 1 `U10` (matched `T`-prompt slot-44 residual into
  neutral `U` at block 10; functional ceiling for single-slot residual).
- **`KV-ORACLE-U`:** Exact `T`-prompt pre-RoPE `(k_same,l, v_same,l)`
  at slot 44 for `l ∈ [10, 27]` injected into neutral `U` (functional
  ceiling for K/V-only slot injection).
- **`RES-DIRECT-44` (strictly descriptive, outside the 4-arm family):**
  Step 1's exact 44-token plain-text dictionary prefix (`CONTEXT`, noun
  at index 44, zero dummy padding) injected at slot 44 of neutral `U`
  at block 10. Comparing `RES-DIRECT` (index 8) against `RES-DIRECT-44`
  (index 44) isolates short-record position/prefix shift without fitting.
- **`CE-BASELINE` (196,608 trainable params, explicit negative control):**
  Existing V1 block-26 `Relative(model, RATIO)` linear readout (`1536 × 128`)
  reading the short donor's layer-14 `v_proj[:128]` (centered by
  `N_train` mean), trained 256 AdamW steps with **copy-only** next-token
  cross-entropy on the 1,024 `N_train` copy prompts (zero category
  supervision, zero `N_eval` nouns).
- **Wrong-donor swap control (`WRONG-*`):** For each of the 4 primary
  native arms, inject the opposing donor `B` when scoring target `A`
  (and vice versa); target-gold all-four must collapse below 5%.
- **Secondary depth `L = 14` (strictly descriptive, no gate):**
  `ORACLE-U-14`, `KV-ORACLE-U-14`, `RES-DIRECT-14`, `RES-DIRECT-44-14`,
  `RES-RECON-14` (`198,144` params), `KV-DIRECT-ROPE-14`, `KV-RECON-14`
  (`150,528` params = 14 layers × rank 10).

## Fixed preconditions and complete decision table

Score full-vocabulary greedy next-token accuracy (lowest ID on ties) on
all 960 rows (`480` copy, `480` category, `240` quartets across 60
independent noun pairs). Report **category first**, then copy and
all-four. Resample whole pairs (`60` clusters) with 200,000 draws from
`Generator(PCG64(192))` (`int64`, linear quantiles). Primary Bonferroni
tail is `α = 0.05 / 4 = 0.0125`.

1. **Validity preconditions (any miss → `inconclusive`):**
   - `N_train ∩ N_eval == ∅` (exact zero overlap); short donor index 8
     verified across all 376 nouns.
   - `T` passes Step 1's text gate (`category ≥ 80%`, `copy ≥ 80%`,
     `all_four ≥ 50%` at `α = 0.05/4`).
   - `ORACLE-U` at `L* = 10` clears `all_four` lower bound `≥ 70.0%`.
   - Self-patch identity replay is bit-exact (`N` into `N` reproduces
     unmodified `N` logits for both residual and K/V hooks at depths 10
     and 14; `CE-BASELINE` zero-input bypass is bit-exact).
   - Wrong-donor swap control drops every primary native arm's
     target-gold `all_four` rate below `5.0%`.
2. **Primary decision at `L* = 10` (exhaustive partition over the 4 primary arms):**
   For each arm `a ∈ {RES-DIRECT, RES-RECON, KV-DIRECT-ROPE, KV-RECON}`,
   evaluate five `α = 0.05/4` one-sided lower bounds:
   - (i) `category(a) ≥ 80.0%`,
   - (ii) `copy(a) ≥ 80.0%`,
   - (iii) `all_four(a) ≥ 70.0%`,
   - (iv) paired `all_four(a) − all_four(ORACLE-U) > −15.0 pp`,
   - (v) paired `all_four(a) − all_four(CE-BASELINE) > +20.0 pp`.
   - **`PASS`:** At least one primary arm clears all five lower bounds
     (i)–(v) → native interface achieves functional equivalence on
     unseen nouns; report winning arm(s) for Step 3 review.
   - **`PARTIAL`:** No arm passes, AND at least one primary arm clears
     `all_four(a)` lower bound `≥ 40.0%` AND paired
     `all_four(a) − all_four(CE-BASELINE)` lower bound `> 0.0 pp` →
     report gap breakdown (`RES-DIRECT` vs `RES-DIRECT-44`, `RES-RECON`
     vs `KV-RECON`) for review.
   - **`NO_CE_ADVANTAGE`:** Neither `PASS` nor `PARTIAL`, AND at least
     one primary arm clears `all_four(a)` lower bound `≥ 40.0%` without
     clearing the `> 0.0 pp` paired bound over `CE-BASELINE` → report
     for review.
   - **`FAIL`:** No primary arm clears `all_four(a)` lower bound
     `≥ 40.0%` → stop single-slot frozen reconstruction and report.
3. **Required descriptive diagnostics (never a pass gate):**
   - Paired `KV-RECON − RES-RECON` and `RES-DIRECT − RES-DIRECT-44`
     95% CIs on category, copy and all-four.
   - Activation fidelity (`cos` and `rel_l2` vs. `T`-prompt slot 44 on
     `N_eval`) next to functional accuracy, exposing any high-cosine /
     low-function mismatch.
   - Full `L = 14` descriptive table (`ORACLE-U-14`, `KV-ORACLE-U-14`,
     `RES-DIRECT-14`, `RES-DIRECT-44-14`, `RES-RECON-14`,
     `KV-DIRECT-ROPE-14`, `KV-RECON-14`).

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline, ≥ 1 GiB
free disk, zero network/subprocess calls in `slrn/`. Estimated ~190–240 s
total. Save all per-arm logit/score archives, fitted weights, step logs,
controls, manifest, plan, completion and report hashes, recount strictly
from saved arrays on disk, and stop for review.
