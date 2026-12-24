# Native latent communication · Step 4b-F · Two-turn text-only format check

Register on `905dbbcc0eb80841d1c790280bfbf31fb16eb5dd` (`main` after PR #110)
before any implementation or GPU execution.

## Motivation and development-evidence disclosure

In Step 4b (`slrn-s2-kvw2` on `5280cf8`, rewritten from `ce57eaf`, report
`20c7c3b4...`, verdict **`text_miss`**; `slrn-s2-kvw1` on `995b690` was an
unscored 15 s implementation stop), all four `#4835` exact K/V replay gates,
the `0/240` text null, and `TEXT-H1` (`120/120`) passed, while both Turn-2
text ceilings missed before any latent patching:
- `TEXT-CHAIN-2TURN`: `category 323/480` (`lb 63.54%`), `copy 290/480`
  (`lb 56.88%`), `all_four 58/240` (`lb 19.58%`), `both_endpoints 0/60`.
  `186/190` `copy` misses were another noun from the same bank (`124/186`
  matching the first listed category `opt_0`), with strong option-position bias
  on both `copy` (`[102, 69, 57, 62]` / 120) and `category`
  (`[114, 78, 66, 65]` / 120).
- `TEXT-CHAIN-MASKED-1B`: `category 320/480` (`lb 63.13%`), `copy 211/480`
  (`lb 38.54%`), `all_four 25/240` (`lb 5.83%`). `189/269` `copy` misses were
  category labels from the `Categories:` line, plus `43` `<|im_end|>` and `35`
  `task`/`Task` tokens.

**Development-evidence disclosure (`#4845`, `#4849`):** Because `slrn-s2-kvw2`
was used to diagnose this Turn-2 prompt failure, `kvw2` and the resulting
prompt redesign are explicitly treated as **development evidence** (zero
latent patches were executed or observed in `kvw1`/`kvw2`).

## Scope: isolated wording check (zero latent patching)

Step 4b-F is a **text-only format check** (`#4849`): **zero block-10 latent
patching, zero Step-2 adapter loading, and zero decoy-header splicing**. It
isolates a single combined wording intervention — updating the shared system
prompt (adding the explicit Turn-2 instruction to use only the previous
assistant answer and ignore all other slots) together with the Turn-2 user
wording and removing the `Categories:` list from `copy` rows — while keeping
the exact Step 4b Stage-1A text-ceiling structures (`TEXT-CHAIN-2TURN` and
`TEXT-CHAIN-MASKED-1B`) unchanged. Because the shared system prompt also
changes Turn 1, `TEXT-H1` is re-gated under the new system prompt at
`copy lb >= 90.0%` (`#4853`). Any decoy-header layout (`KV-DECOY-1B`) is
deferred to a separate later registration so wording effects and
header/context effects stay strictly separable (`#4847`, `#4849`).

**Bank-reuse note for future latent Step 4b v2 (`#4853`):** Because these 30
banks now serve as development evidence for the prompt wording, any later
latent Step 4b v2 registration must either use fresh banks not used here or
state plainly that its prompt was tuned on these 30 banks.

## Frozen backbone, reused banks and 15 paired clusters

Reuse the exact offline GB10 setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28 layers,
highest FP32 matmul precision, **600 s** hard parent deadline, identical
start/end frozen backbone fingerprint `STATES["1.5"]`, **0 trainable params**,
**0 updates**, **0 latent patches**, **0 subprocess or network calls in
`slrn/`**).

- **Reused evaluation banks & 15 paired clusters:** Reuse Step 4a / 4b's exact
  30 strictly disjoint complementary 4-slot banks (`numbers 700..729`,
  `BANK_SEED = 240`, Step 1's 60 pairs / `PAIRS` `ef622109...` / `DATA`
  `7d0d0eea...`, 120 unseen eval nouns, 4 categories `{animal, food,
  occupation, vehicle}`), grouped into the exact same **15 reciprocal paired
  clusters (`b ^ 1`, effective `n = 15`)** with the exact same pinned
  whole-cluster bootstrap draws (`Generator(PCG64(252))`, `200,000 × 15`
  `int64`, C-order little-endian SHA256
  `68ff72c5f6f474c2ea78535de9f323e78e1ca576da60b7aa31c54211e0e339ff`, linear
  quantiles, Bonferroni `α = 0.05 / 2 = 0.025`).
- **Single-token & boundary audit:** Verify leading-space single-token
  encoding and `Answer: {ans}` boundary invariance for all 120 eval nouns,
  4 labels, `unknown` (`9788`), and `A/B/C/D`, plus exact byte-for-byte
  `apply_chat_template` matching for all 120 unique `copy` 2-turn prompts and
  all 480 `category` 2-turn prompts (including an opt-in real-tokenizer CPU
  test `SLRN_TOKENIZER`).

## Redesigned two-turn prompt and duplicate-free copy accounting

- **Shared system prompt (`S_sys`, constant across all rows):**
  `You answer two turns. Turn 1: read the slots and repeat the word in the queried slot. Turn 2: use only the word from your previous assistant answer and ignore all other slots. Reply with exactly one lowercase word.`
- **Turn 1 prefix (length `L_1`, unchanged structure):**
  1. `S_sys`: `<|im_start|>system\n{SYSTEM}<|im_end|>\n`
  2. `S_bank`: `<|im_start|>user\nRecord {number}\nSlot A: {w_0}.\nSlot B: {w_1}.\nSlot C: {w_2}.\nSlot D: {w_3}.\n`
  3. `S_query`: `Task: copy Slot {q}.` (neutral query `Task: copy Slot unknown.`
     for `TEXT-NULL-CHECK`, preserving exact token length)
  4. `S_delim`: `<|im_end|>`
  5. `S_suffix`: `\n<|im_start|>assistant\nAnswer:`
  6. `S_colon`: `:` at index `L_1 - 1`
- **Turn 1 Assistant continuation:** Literal greedy decoded `" {m_hat}"` at
  position `L_1` computed on the full `TEXT-H1` context (and shared per-bank
  greedy continuation `" {tok_noq}"` from query-free `noq_true` for
  `TEXT-NULL-CHECK`).
- **Turn 2 continuation (task-separated, opposing receivers byte-identical):**
  - **`copy` (120 unique contexts, NO `Categories:` line, uniform width
    `L_2_copy`):**
    `<|im_end|>\n<|im_start|>user\nTask: repeat the word from your previous assistant answer.<|im_end|>\n<|im_start|>assistant\nAnswer:`
    - **Counted once (`#4845`, `#4848`, `#4849`):** Evaluate each of the **120
      unique `copy` contexts** once (`15` clusters × `8` selections; `copy`
      option position reported explicitly as **`N/A`**). Reuse each unique
      `copy` outcome identically across the 4 corresponding `category`
      rotations to form the 240 `all_four` quartets (a quartet `(pair, rot)`
      passes iff both pair members' unique `copy` outcomes hit AND both pair
      members' `category` outcomes at rotation `rot` hit).
  - **`category` (480 rows = 120 selections × 4 option rotations, uniform width
    `L_2_cat`):**
    `<|im_end|>\n<|im_start|>user\nCategories: {opt_0}, {opt_1}, {opt_2}, {opt_3}.\nTask: choose the category of the word from your previous assistant answer.<|im_end|>\n<|im_start|>assistant\nAnswer:`
    - Report **per-position accuracy across option slots `0..3`** on every text
      ceiling (`TEXT-CHAIN-2TURN` and `TEXT-CHAIN-MASKED-1B`) so any residual
      option-position bias is directly visible (`#4846`).
  - Verify opposing pair members `(role=0, role=1)` share **100% byte-identical
    Turn-2 receiver token IDs** on all 60 `copy` pairs (keyed explicitly by
    `h1_id` -> `opp_h1_id`, never `h1_id ^ 1`, `#4856`) and all 240 `category`
    pairs (joined explicitly by `(pair_idx, rotation)`). Assert exactly 8
    `copy`, 32 `category`, and 16 quartet observations per reciprocal cluster.

## Evaluated arms, `#4835` exact replay gates and provenance

1. **`TEXT-H1`** (120 rows): Turn 1 greedy copy in plain text.
2. **`TEXT-CHAIN-2TURN`** (120 unique `copy` + 480 `category` rows): full
   `TEXT-H1 + m_hat` K/V (`0..L_1`), Turn 2 at RoPE positions `L_1 + 1 ..`.
3. **`TEXT-CHAIN-MASKED-1B`** (120 unique `copy` + 480 `category` rows): exact
   `[KV_sys_ref, KV(S_colon), KV(m_hat)]` sliced from the full `TEXT-H1 +
   m_hat` K/V (unchanged structure from Step 4b), Turn 2 at RoPE positions
   `L_1 + 1 ..`.
   - Any `TEXT-H1` miss or invalid continuation is scored as a failed chain row
     on both ceilings (never dropped or substituted). During disk recount
     (`#4864`, `#4865`), `recount_full` MUST require all four boolean
     `chain_invalid` masks (`TEXT-CHAIN-2TURN-{copy,category}` and
     `TEXT-CHAIN-MASKED-1B-{copy,category}`) to be present and exact-equal to
     the `TEXT-H1` misses joined by row `h1_id`, and MUST mask auxiliary
     `forced` counts identically with `~chain_invalid` so every reported
     ceiling count reflects valid Turn-1 chains.
4. **`TEXT-NULL-CHECK`** (60 opposing `copy` pairs + 240 opposing `category`
   pairs): one query-free `TEXT-H1` (`Slot unknown.`) per bank + its shared
   greedy continuation token, compared on actual Turn-2 logits BEFORE any H1
   failure mask. Assert **bit-exact equal Turn-2 logits** across all 60
   opposing `copy` pairs and all 240 opposing `category` pairs, AND exact
   **`all_four == 0/240` (`0.0%`)** and `both_endpoints_correct == 0/60`.
5. **Exact K/V replay & provenance gates (amended after unscored `slrn-s2-kvf1`
   stop per `#4871`/`#4872`; fail closed immediately on any failure; no
   numeric tolerance):**
   - *Amendment note (`slrn-s2-kvf1` on `41fb2a6`):* The initial run stopped
     cleanly at the fail-closed replay gate (`rc=1`, 20 s, unscored, zero
     Turn-2 scores) because monolithic full-sequence forward (`118`) vs
     cached split replay (`95 + 23`) are unequal tensor shapes in BF16 SDPA
     (`copy` `full_vs_kv_max_diff = 0.6387`, while `category` width `36`
     matched `0.0` and equal-shape gates 2–4 matched bit-for-bit on both
     widths).
   - Run all four exact equal-shape checks on BOTH `copy` (`P = 95, T = 23`)
     and `category` (`P = 95, T = 36`) first-64-row batches (BF16 SDPA):
     - **(a) Gate 1 — `native_split_vs_restored_exact` (`#4871`, `#4872`):**
       An independent reference runs HF `model.model` twice with a fresh live
       `DynamicCache` (first on prefix `P` at offset `0`, then on Turn-2 `T`
       at offset `P` with that same on-device cache), independently
       constructing contiguous additive 4D BF16 masks by `key <= absolute
       query` (`0` or `finfo(bf16).min`), explicit 1D `cache_position`, and
       expanded `[B, L]` `position_ids`, while bypassing all production mask,
       extraction, restoration, and projection helpers. Before appending
       Turn 2, require every native layer's `K` and `V` to match production
       `extract_prefix_kv` bytewise. After appending Turn 2, project via
       `model.lm_head(out.last_hidden_state[:, -1]).float()` (HF base already
       normalized) and require all finite full-vocab logit bytes to match
       production `run_turn2_with_kv` on the extracted, CPU-round-tripped,
       freshly restored unmasked prefix, together with matching production
       receiver/mask/position hashes and lengths. **Scope statement:** Gate 1
       tests live-cache fidelity through export and restore at matched shapes,
       **not** equality with a monolithic full-sequence forward (`118`/`131`).
     - **(b) Gate 2 — `retained_kv_exact` + `mask_and_positions_exact`**
       (unchanged from `#4835`).
     - **(c) Gate 3 — `masked_vs_poisoned_exact`** (dropped columns poisoned,
       unchanged from `#4835`).
     - **(d) Gate 4 — `compact_vs_gather_exact`** (unchanged from `#4835`).
   - **Logged non-gating unequal-shape diagnostics:** Retain direct monolithic
     (`118`/`131`) vs split replay (`full_vs_kv_exact`, `full_vs_kv_max_diff`,
     and `full_vs_kv_argmax_disagreements`) alongside `unequal_width_diagnostics`
     (`default` and `math` SDPA with `first_divergent_layer`), logged to
     `replay.json` before asserting `passed`.
   - Reconstruct `KV_sys_ref` independently at the exact producing extraction
     shape (`chunk_size` and prefix length) and verify byte-exact K AND V
     equality across all 28 layers and all `len(S_sys)` positions at every
     Turn-2 call (fresh `DynamicCache` per call).

## Pre-registered thresholds and decision table (exhaustive)

Score full-vocabulary greedy next-token accuracy (lowest ID on ties). Report
**category first**, then copy (120 unique contexts, `position = N/A`), then
all-four (240 quartets), plus per-position `category` accuracy (`0..3`) and
`both_endpoints_correct` (`/60`). Keep exact Step 4b thresholds (`α = 0.025`,
effective `n = 15`):
- `TEXT-H1`: `copy lb >= 90.0%`
- `TEXT-CHAIN-2TURN`: `category lb >= 80.0%`, `copy lb >= 80.0%`,
  `all_four lb >= 70.0%`
- `TEXT-CHAIN-MASKED-1B`: `category lb >= 80.0%`, `copy lb >= 80.0%`,
  `all_four lb >= 70.0%`

Evaluate verdicts in strict order:
1. **`inconclusive`:** Any `#4835` exact replay gate, `KV_sys_ref` byte
   provenance check, `TEXT-NULL-CHECK` (`0/240` + equal opposing logits), or
   seal fails — invalidates the run even if a text gate misses.
2. **`PASS_BOTH`:** `TEXT-H1`, `TEXT-CHAIN-2TURN`, AND `TEXT-CHAIN-MASKED-1B`
   all clear their thresholds → the Turn-2 wording fix alone clears both intact
   and bare colon-sliced text ceilings; proceed to full Step 4b v2 latent K/V
   registration using these wording-fixed prompts.
3. **`PASS_2TURN_ONLY`:** `TEXT-H1` and `TEXT-CHAIN-2TURN` pass while
   `TEXT-CHAIN-MASKED-1B` misses → points to the Turn-1 assistant header
   removal as the next candidate; test it in a separate registration
   (`KV-DECOY-1B`).
4. **`FAIL_FORMAT` (stop rule):** `TEXT-H1` or `TEXT-CHAIN-2TURN` misses →
   stop this two-turn `copy/category` continuation layout and rethink the
   multi-turn format (do NOT lower thresholds).

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline (estimated
**~20–30 s**, zero training, zero latent patching). Save `plan.json`,
`manifest.json`, `initial.json`, `replay.json`, `text-h1.{npz,json}`,
`arm-{TEXT-CHAIN-2TURN,TEXT-CHAIN-MASKED-1B,TEXT-NULL-CHECK}-{copy,category}.{npz,json}`,
`completed.json`, and `report.json`; recount strictly from disk and stop for
review.
