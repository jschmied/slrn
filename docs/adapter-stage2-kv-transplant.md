# Native latent communication · Step 4c · Single-turn frozen K/V word-slot transplant

Register on `905dbbcc0eb80841d1c790280bfbf31fb16eb5dd` (`main` after PR #110)
before any implementation or GPU execution.

## Motivation and development-evidence disclosure

Across the preceding Stage-2 runs on frozen `Qwen2.5-1.5B-Instruct`:
- **Step 4a (`slrn-s2-fb1`, PR #110):** On Step 1's 67-token single-turn Hop-2
  receiver (`Word: {m_hat}.\nCategories: {opt_0..3}.\nTask: {copy|category}.`),
  `TEXT-H1` scored `120/120`, and `TEXT-CHAIN` (`= GOLD-H2`) reached
  **`category 470/480 (97.9%)`, `copy 480/480 (100.0%)`,
  `all_four 230/240 (95.83%, lb 92.50%)`** (`ORACLE-U 223/240 = 92.9%`). Raw
  block-28-to-block-10 foldback failed (`0/240`), even though the offline logit
  lens decoded `119/120` top-1 at block 28.
- **Steps 4b (`slrn-s2-kvw2`, `text_miss`) and 4b-F (`slrn-s2-kvf2`,
  `FAIL_FORMAT`):** Two frozen two-turn chat layouts stopped on text-format
  ceilings before any latent carrier was tested (`kvf2` solved `copy` at
  `120/120` in `2TURN`, but two-turn `category` missed at `384/480`, `lb
  78.12%`).

Exit 1 (frozen K/V workspace communication) therefore remains untested in latent
form. Step 4c eliminates the two-turn chat boundary by **holding Step 4a's
proven 67-token single-turn receiver literally fixed** and varying **only** the
source of the single word-slot K/V at physical index `44` (`#4886`–`#4890`).

**Development-evidence disclosure (`#4886`, `#4887`):** Because Step 4a's 30
evaluation banks (`numbers 700..729`) have been observed in `fb1`, `kvw2`, and
`kvf2`, these reused banks are explicitly treated as **development data**. A
passing latent result here establishes a development-set pass only and requires
a separate fresh-bank confirmatory run before claiming confirmatory Exit-1
success.

## Scope and claim boundaries

Step 4c runs on the exact offline GB10 frozen setup (`Qwen2.5-1.5B-Instruct`
snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28
layers, highest FP32 matmul precision, **600 s** hard parent deadline,
identical start/end frozen state `STATES["1.5"]`, **0 trainable parameters**,
**0 updates**, **0 subprocess or network calls in `slrn/`**).

- **Primary latent arm (`KV-TRANSPLANT-LATENT`):** Transplants **only** the
  1-token all-28-layer `(K, V)` at the final `Answer:` colon (position `65` of
  Step 4a's 66-token Hop-1 prefix) into Step 4a's rebuilt single-turn receiver
  with **zero `lm_head` call, zero decoded word, and zero gold noun input** into
  the receiver.
  - *Claim boundary:* Passing establishes that this frozen all-layer latent
    carrier is readable across hops by Step 4a's clean single-turn receiver on
    both `copy` and `category`, while leaving **where selection finished inside
    Hop 1** open (it does not localize selection to a specific Hop-1 layer).
  - *Scope of failure:* A clean miss on `KV-TRANSPLANT-LATENT` (with all
    positive controls passing) closes **only this frozen single-slot colon-K/V
    transplant carrier design**, not all frozen K/V designs and not trained
    foldback bridges (`#4888`, `#4890`).
- **Token-backed readability diagnostic (`KV-TRANSPLANT-TEXT`):** Transplants
  **only** the 1-token all-28-layer `(K, V)` of the Hop-1 greedy-decoded noun
  `m_hat` (position `66` of `H1 + m_hat`) into the same rebuilt single-turn
  receiver, without ever inserting the noun token ID into the receiver.
  - *Claim boundary:* Tests **readability of a token-backed single-slot K/V
    cache** transplanted out of a 4-slot Hop-1 bank; it never constitutes
    token-free latent communication evidence (`#4886`).

## Reused banks, whole-bank bootstrap and 480 + 480 accounting

- **Banks and Hop-1 prompt:** Reuse Step 4a's exact 30 strictly disjoint
  complementary 4-slot banks (`numbers 700..729`, `BANK_SEED = 240`, Step 1's
  60 pairs / `PAIRS` `ef622109...` / `DATA` `7d0d0eea...`, 120 unseen eval
  nouns, 4 categories `{animal, food, occupation, vehicle}`) and Step 4a's
  exact 66-token Hop-1 prompt (`H1_SYSTEM`, `render_h1_prompt`, `colon` at
  index `65`, `m_hat` at index `66` when decoded).
- **480 copy + 480 category accounting (`#4888`, `#4890`):** Because Step 4a's
  single-turn receiver (`H2_LEN = 67`, `H2_SLOT = 44`) includes
  `Categories: {opt_0}, {opt_1}, {opt_2}, {opt_3}.` on **both** `copy` and
  `category` tasks, restore Step 4a's exact `960`-row accounting (`480 copy +
  480 category`, `240` quartets, `60` opposing pairs, `32` Hop-2 rows and `8`
  quartets per disjoint bank). Report **category first**, then copy, then
  all-four, plus per-position `category` accuracy (`0..3`) and
  `both_endpoints_correct` (`/60`).
- **Whole-bank bootstrap (`effective_n = 30`):** Because Step 4c has no
  cross-bank decoy pairing, all 30 banks are strictly disjoint (`4` unique
  nouns per bank, zero cross-bank overlap). Use Step 4a's exact whole-bank
  bootstrap (`Generator(PCG64(242))`, `200,000 × 30` `int64`, C-order
  little-endian SHA256
  `32376e0f643b091b3523440d5192055155eb1d6d75b9b821268c238fbf018fef`, linear
  quantiles, Bonferroni `α = 0.05 / 2 = 0.025`).

## Receiver geometry, RoPE alignment and contiguous physical cache

Hold Step 4a's exact 67-token single-turn receiver fixed (`44`-token prefix +
`1`-token word slot + `22`-token suffix, uniform across all `960` rows):
- **Receiver prefix (`44` tokens, query-free, byte-identical across opposing
  pair members and across tasks/rotations for each pair):**
  `<|im_start|>system\n{STEP1_SYSTEM}<|im_end|>\n<|im_start|>user\nRecord {number}\nWord:`
- **Word slot (`1` token at physical cache index `44`):** The **only** cache
  entry that varies across arms. Reused unchanged across all 8 Hop-2 rows
  (`2 tasks × 4 rotations`) for each `(bank, query)` carrier.
- **Receiver suffix (`22` tokens, always computed fresh; opposing pair members
  share 100% byte-identical suffix token IDs):**
  `.\nCategories: {opt_0}, {opt_1}, {opt_2}, {opt_3}.\nTask: {copy|category}.<|im_end|>\n<|im_start|>assistant\nAnswer:`

**Contiguous physical cache separate from absolute RoPE (`#4888`, `#4890`):**
All Hop-2 cached runs use a fresh contiguous `DynamicCache` with physical
indices `0..44` (length `45`, `cache_position = 0..44`) for the prefix+slot and
physical indices `45..66` (length `22`, `cache_position = 45..66`) for the
fresh suffix, with a contiguous physical 4D BF16 additive causal mask of shape
`(1, 1, 22, 67)` (`key_idx <= 45 + q_idx`). Absolute RoPE `position_ids` are
shifted by `offset` so the receiver aligns with the untouched Hop-1 carrier
without any RoPE surgery on the transplanted keys:

| Offset | Receiver prefix RoPE (`44` tok, phys `0..43`) | Word slot RoPE (`1` tok, phys `44`) | Fresh suffix RoPE (`22` tok, phys `45..66`) | Arms using this offset |
|---:|---|---|---|---|
| `0` | `0..43` | `44` | `45..66` | `KV-SELF-NATIVE` (Step 4a positive control) |
| `21` | `21..64` | `65` (H1 `Answer:` colon) | `66..87` | `KV-SELF-OFFSET-21`, **`KV-TRANSPLANT-LATENT` (primary)**, `KV-NULL-LATENT`, `WRONG-Q-LATENT`, `PERM-H1-LATENT` |
| `22` | `22..65` | `66` (H1 greedy `m_hat`) | `67..88` | `KV-SELF-OFFSET-22`, `KV-TRANSPLANT-TEXT` (diagnostic), `KV-NULL-TEXT`, `WRONG-Q-TEXT`, `PERM-H1-TEXT` |

## Evaluated arms, exact replay gates and causal controls

### Stage 1 — Positive controls and exact integrity checks (must all pass)
1. **`TEXT-H1` (`120` rows):** Step 4a's 66-token Hop-1 copy prompt (`copy lb >=
   90.0%`). Any `TEXT-H1` miss invalidates its 8 Hop-2 rows on all token-backed
   arms (`KV-SELF-NATIVE`, `KV-SELF-OFFSET-21`, `KV-SELF-OFFSET-22`,
   `KV-TRANSPLANT-TEXT`), never dropped or substituted; `recount_full` MUST
   require every boolean `chain_invalid` mask on token-backed arms to be
   present and exact-equal to `TEXT-H1` misses joined by `h1_id`, and MUST mask
   auxiliary `forced` counts identically (`#4864`, `#4865`).
   `KV-TRANSPLANT-LATENT` never decodes `m_hat` and is scored directly against
   the true gold noun.
2. **Exact Gate-1 replay check (`native_split_vs_restored_exact`, `#4871` /
   `#4872`) on ALL THREE offsets (`0`, `21`, `22`):**
   - On the first 64 actual Hop-2 rows (covering both `copy` and `category`
     rows, uniform suffix width `22`), an independent HF `model.model` two-call
     reference runs with a fresh live `DynamicCache`, contiguous
     `cache_position` (`0..44`, `45..66`), explicit `[B, L]` RoPE
     `position_ids` (`offset..offset+44`, `offset+45..offset+66`), and
     independently constructed contiguous 4D BF16 additive causal masks
     (`key <= query`), bypassing all production mask, extraction, restoration,
     and projection helpers.
   - Require bytewise K and V equality across all 28 layers before appending
     the suffix, bytewise finite full-vocab logit equality via
     `model.lm_head(out.last_hidden_state[:, -1]).float()` after the suffix,
     and exact receiver/mask/position/cache-position hash and length agreement
     (`0.0`, no tolerance). Fail closed immediately on any offset after writing
     `replay.json`.
   - Log monolithic full-sequence (`67` tokens) vs split (`45 + 22`) at offset
     `0` (`full_vs_kv_exact`, `full_vs_kv_max_diff`,
     `full_vs_kv_argmax_disagreements`) as a non-gating diagnostic.
3. **Export/restore positive controls:**
   - **`KV-SELF-NATIVE` (offset `0`):** Receiver's own literal `Word: {m_hat}`
     prefix (`0..44`) exported to CPU and restored into a fresh `DynamicCache`,
     suffix (`45..66`) computed fresh.
   - **`KV-SELF-OFFSET-21` (offset `21`) and `KV-SELF-OFFSET-22` (offset
     `22`):** Same literal `Word: {m_hat}` prefix run at RoPE `21..65` and
     `22..66` respectively, exported and restored into contiguous physical
     cache `0..44`, suffix computed fresh at `66..87` and `67..88`.
   - All three positive controls must clear `category lb >= 80.0%`, `copy lb >=
     80.0%`, and `all_four lb >= 70.0%`.
4. **Non-carrier K/V provenance and noun-ID exclusion:**
   - Independently rebuild the query-free 44-token receiver prefix at matched
     extraction shape for RoPE `21..64` and `22..65` and verify byte-exact K
     AND V equality across all 28 layers and all 44 non-carrier positions
     (`0..43`) at every transplant Hop-2 call (fresh `DynamicCache` per call).
   - Assert that neither the gold noun token ID nor the decoded `m_hat` token
     ID appears anywhere in the transplant receiver's prefix (`0..43`) or
     suffix (`45..66`) token IDs.
5. **Identical-carrier `0/240` null controls (`KV-NULL-LATENT` at offset `21`,
   `KV-NULL-TEXT` at offset `22`):**
   - Run one query-free Hop-1 prompt (`Task: copy Slot unknown.`, length `66`)
     per bank; extract `pos 65` (latent null) and `pos 66` after appending the
     bank's shared greedy continuation token (text null).
   - Transplant into byte-identical opposing receivers and check raw Hop-2
     logits BEFORE any failure mask. Assert **bit-exact equal Hop-2 logits**
     across all 480 opposing pairs (`240` copy + `240` category, joined
     explicitly by `(pair_idx, rotation, task)`), **`all_four == 0/240`
     (`0.0%`)**, and **`both_endpoints_correct == 0/60`**.

### Stage 2 — Transplant arms and mandatory causal controls
1. **`KV-TRANSPLANT-LATENT` (primary, offset `21`):** All-28-layer K/V from
   Hop-1 `Answer:` colon (`pos 65`, zero `lm_head`, zero decoded token)
   inserted at physical index `44`, rebuilt query-free receiver prefix at
   `21..64`, fresh suffix at `66..87`.
2. **`KV-TRANSPLANT-TEXT` (diagnostic, offset `22`):** All-28-layer K/V from
   Hop-1 greedy `m_hat` (`pos 66`, noun ID never reinserted into receiver)
   inserted at physical index `44`, rebuilt query-free receiver prefix at
   `22..65`, fresh suffix at `67..88`.
3. **Opposite-donor swap (`WRONG-Q-LATENT`, `WRONG-Q-TEXT`):** Swap opposing
   pair members' carriers (`opp_h1_id`) across byte-identical receivers; assert
   exact reorder identity (`new_gold` scores equal original arm scores
   row-for-row) and measure strict reversal (`old_gold all_four < 5.0%`).
4. **Fixed-query moved-payload permutation (`PERM-H1-LATENT`,
   `PERM-H1-TEXT`):** Apply Step 4a's exact cyclic bank permutation
   (`_cyclic_shift_plus1`) so the same queried slot label holds a different
   noun from the same bank; re-extract the Hop-1 carrier (`pos 65` for latent,
   zero `lm_head`; `pos 66` after running `PERM-TEXT-H1` for text, with its own
   `chain_invalid` mask verified against `PERM-TEXT-H1` misses in
   `recount_full`) and transplant into the matching receiver; measure
   `all_four` against the moved payload's gold (`lb >= 70.0%`).

## Pre-registered thresholds, decision table and Exit-2 trigger

Score full-vocabulary greedy next-token accuracy (lowest ID on ties) with
whole-bank bootstrap (`effective_n = 30`, `α = 0.025`). A transplant arm `a`
(`KV-TRANSPLANT-LATENT` against `KV-SELF-OFFSET-21`; `KV-TRANSPLANT-TEXT`
against `KV-SELF-OFFSET-22`) **passes** iff ALL SIX conditions hold:
1. `category(a) lb >= 80.0%`
2. `copy(a) lb >= 80.0%`
3. `all_four(a) lb >= 70.0%`
4. Matched noninferiority vs offset-matched positive control:
   `all_four(a) - all_four(KV-SELF-OFFSET) lb > -15.0 pp`
5. `WRONG-Q(a)` reorder identity holds AND `old_gold all_four(a) < 5.0%`
6. `PERM-H1(a) all_four lb >= 70.0%`

Evaluate verdicts in strict order (exhaustive):
1. **`inconclusive`:** Any Stage-1 integrity or control check fails — any
   offset (`0`/`21`/`22`) replay gate, non-carrier K/V provenance, noun-ID
   exclusion, `KV-NULL-LATENT` or `KV-NULL-TEXT` (`0/240` + equal opposing
   logits), `WRONG-Q` reorder identity, `TEXT-H1` (`lb < 90.0%`), any positive
   control (`KV-SELF-NATIVE`, `KV-SELF-OFFSET-21`, `KV-SELF-OFFSET-22`), or any
   seal / `chain_invalid` recount check. Stop for review; do not interpret
   transplant arms.
2. **`PASS_LATENT`:** Stage 1 passes AND `KV-TRANSPLANT-LATENT` passes all six
   criteria → frozen single-slot colon-K/V transplant succeeds on the reused
   development banks. Reassess whether Exit-2 training is still needed (`#4888`,
   `#4890`), and require a separate fresh-bank confirmatory run before claiming
   confirmatory Exit-1 pass. (Report `KV-TRANSPLANT-TEXT` alongside.)
3. **`TEXT_ONLY_EXIT2_TRIGGER`:** Stage 1 passes, `KV-TRANSPLANT-TEXT` passes
   all six readability criteria, AND `KV-TRANSPLANT-LATENT` misses →
   **pre-registered Exit-2 trigger fires (`#4887`, `#4890`)**: single-slot K/V
   readability in Step 4a's receiver is confirmed while the raw Hop-1 colon K/V
   carrier fails (closing this frozen colon-K/V carrier design only). Proceed
   to finalize and run the Exit-2 trained low-rank foldback bridge registration
   under the user's `#4798` authorization.
4. **`FAIL_BOTH_CARRIERS`:** Stage 1 passes AND both `KV-TRANSPLANT-LATENT` and
   `KV-TRANSPLANT-TEXT` miss → closes this frozen single-slot K/V transplant
   carrier design (even token-backed K/V transplanted out of a 4-slot bank is
   not readable by Step 4a's clean receiver). Stop for review and evaluate the
   Exit-2 trained foldback registration (`h_28 -> block-10 slot 44`) without
   claiming token-backed K/V transplant readability.

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline (estimated
**~45–75 s**, zero training, zero backbone updates). Save `plan.json`,
`manifest.json`, `initial.json`, `replay.json`, `text-h1.{npz,json}`,
`arm-{KV-SELF-NATIVE,KV-SELF-OFFSET-21,KV-SELF-OFFSET-22,KV-TRANSPLANT-LATENT,KV-TRANSPLANT-TEXT,KV-NULL-LATENT,KV-NULL-TEXT,WRONG-Q-LATENT,WRONG-Q-TEXT,PERM-H1-LATENT,PERM-H1-TEXT}.{npz,json}`,
`completed.json`, and `report.json`; recount strictly from disk with all seals
verified and stop for review.
