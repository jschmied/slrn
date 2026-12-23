# Native latent communication · Step 4b · Frozen K/V workspace isolation (`Exit 1`)

Register on `905dbbcc0eb80841d1c790280bfbf31fb16eb5dd` (`main` after PR #110)
before any implementation or GPU execution. Step 4a (`slrn-s2-fb1`, PR #110)
ruled out zero-parameter single-vector late-to-early residual pasting
(`L_out = 28 → L_in = 10`, `copy 0/480` across all sources and taps; late
`Answer:` residual sits in a different coordinate basis from block-10 slot 44,
`centered_cos 0.04`). Following the registered stop rule and user decision
(`#4798`), Step 4b tests **Exit 1**: whether Hop 2 on the frozen backbone can
read an **isolated multi-layer Hop-1 K/V carrier** directly through attention
(layers `0..27`, zero `lm_head` decoding, zero text tokens between hops, zero
training) when Hop 2 **provably has no access to the original 4-slot bank**.

## Scientific question, scope and claim boundary

Step 4b asks whether an isolated Hop-1 K/V carrier from an end-to-end latent
Hop 1 (`LATENT-H1`, 4 standalone short records injected at block 10 via pinned
Step 2 `RES-RECON.safetensors`) **suffices without external access to the
original 4-slot bank** so that Hop 2 both copies the selected unseen noun `m`
and computes its 4-way semantic category (a task never computed during Hop 1).

- **Narrowed claim boundary (`#4801`, `#4803`, `#4804`):** Even a 1-token
  multi-layer `Answer:` colon K/V carrier could in principle retain joint
  information about both the bank and the query inside the carrier itself.
  Therefore:
  - A **`PASS`** establishes **isolated K/V carrier sufficiency without
    external access to the original bank** (zero `lm_head` decoding, zero
    intermediate text, zero trainable parameters). It explicitly leaves the
    internal location of selection (finished inside Hop 1 vs. decoded from the
    carrier by Hop 2) **unresolved**.
  - A **`FAIL`** with strong intact continuation (`KV-INTACT`) and/or a
    positive recomputation probe (`KV-RECOMP-PROBE`) establishes that the
    frozen backbone can read an intact K/V workspace in-context but cannot
    write a self-contained Hop-1 K/V carrier without training — directly
    informing the user's decision on **Exit 2** (small trained adapter).
- **Intact `1A` is strictly descriptive (`#4799`, `#4800`):** Giving Hop 2 the
  intact bank + query-bearing Hop-1 K/V prefix (`KV-INTACT`) lets Hop 2
  independently recompute `bank[q]`. `KV-INTACT` is therefore **never a
  deciding arm**; it serves solely as the descriptive in-context K/V
  continuation ceiling.

## Frozen backbone, pinned Step 2 adapter and reused Step 4a banks

Reuse the exact Steps 1–4a offline GB10 setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`, 28 layers,
highest FP32 matmul precision, **600 s** hard parent deadline, identical
start/end frozen backbone fingerprint `STATES["1.5"]`, **0 trainable params**,
**0 SGD / 0 ridge fits**, **0 `lm_head` calls during Hop-1 latent carrier
extraction**, **0 subprocess or network calls in `slrn/`**).

- **Reused evaluation banks (`N_eval`, 120 unseen nouns — 30 disjoint 4-slot
  banks):** Reuse Step 4a's exact 30 strictly disjoint complementary 4-slot
  banks (`numbers 700..729`, `BANK_SEED = 240`, Step 1's 60 pairs / `PAIRS`
  `ef622109...` / `DATA` `7d0d0eea...`, 1 noun per category `{animal, food,
  occupation, vehicle}` per bank, `120` Hop-1 selections, `960` Hop-2 rows,
  `240` quartets, 4 option rotations × 2 tasks `{copy, category}`).
- **Disjoint decoy banks (`B_decoy`):** For every bank `b ∈ {0..29}`, assign
  disjoint decoy bank `B_decoy(b) = bank[(b + 1) % 30]`. Because all 30 banks
  are pairwise disjoint, `set(words(B_decoy(b))) ∩ set(words(B(b))) == ∅` for
  every bank `b` (0 shared nouns).
- **Pinned Step 2 adapter (`--recon-weights`):** Load Step 2's saved
  `RES-RECON.safetensors` (exact SHA256
  `42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`) to inject
  the 4 standalone 9-token short records (`Entry {number}\nTerm: {noun}`,
  index 8) into Hop 1's neutral 4-slot bank (`Slot A..D: unknown.`) at block 10
  for both real banks `B(b)` and decoy banks `B_decoy(b)`.
- **Whole-bank clustering:** Every primary lower bound and paired contrast uses
  **200,000 whole-bank resamples** across the **30 disjoint banks**
  (`Generator(PCG64(252))`, `200,000 × 30` `int64`, linear quantiles) at
  Bonferroni `α = 0.05 / 2 = 0.025`.
- **Single-token & span verification:** Verify leading-space single-token
  encoding and `Answer: {ans}` boundary invariance for all 120 eval nouns,
  4 labels, `unknown` (`9788`), and `A/B/C/D`, plus exact uniform token widths
  and span boundaries for Turn 1 (real, neutral, decoy) and Turn 2 (`copy` and
  `category`), including an opt-in real-tokenizer CPU test (`SLRN_TOKENIZER`).

## Two-turn chat layout and exact token spans

All Turn-1 and Turn-2 passes use Qwen2.5's literal multi-turn chat template
(verified byte-for-byte against `apply_chat_template`).

- **Shared system prompt (`S_sys`, 100% constant across all 960 rows):**
  `Read the slots. In turn 1, repeat the word in the queried slot. In turn 2, for copy repeat that selected word, and for category choose its category from the list. Reply with exactly one lowercase word.`
- **Turn 1 prefix (length `L_1`, partitioned into non-overlapping contiguous
  spans):**
  1. `S_sys`: `<|im_start|>system\n{SYSTEM}<|im_end|>\n` (verified bit-exact
     identical across all 120 Hop-1 passes at every layer `0..27`).
  2. `S_bank`: `<|im_start|>user\nRecord {number}\nSlot A: {w_0}.\nSlot B: {w_1}.\nSlot C: {w_2}.\nSlot D: {w_3}.\n`
     (all 4 slots `"unknown"` in `LATENT-H1`, patched at block 10 via pinned
     Step 2 `RES-RECON.safetensors`).
  3. `S_query`: `Task: copy Slot {q}.` (includes the trailing period; in
     query-free decoy/null prefixes, `{q}` is replaced by single token
     `unknown` [`9788`], preserving the exact token length of `S_query` and
     all downstream RoPE positions).
  4. `S_delim`: `<|im_end|>` (turn boundary immediately after `S_query`; never
     retained from real Hop 1 outside the declared carrier).
  5. `S_suffix`: `\n<|im_start|>assistant\nAnswer:` (the **6-token**
     post-query assistant suffix, strictly after `S_query` and `S_delim`).
  6. `S_colon`: `:` (the final **1-token** `Answer:` colon at index `L_1 - 1`,
     the last token of `S_suffix`).
- **Turn 2 continuation (length `L_2`, appended at exact RoPE positions
  `L_1 .. L_1 + L_2 - 1`, uniform width across `copy` and `category`):**
  `<|im_end|>\n<|im_start|>user\nCategories: {opt_0}, {opt_1}, {opt_2}, {opt_3}.\nTask: {copy|category}.<|im_end|>\n<|im_start|>assistant\nAnswer:`
  (In Stage-1 text-chain ceilings only, Turn 1 Assistant emits literal decoded
  `" {m_hat}"` at position `L_1` before Turn 2 begins at `L_1 + 1`; in all
  latent K/V workspace arms, **zero tokens are decoded or inserted** between
  Turn 1's `Answer:` and Turn 2's `<|im_end|>`.)

## Primary 2-arm family, isolation controls and descriptive diagnostics

### Primary deciding 2-arm family (Bonferroni `α = 0.05 / 2 = 0.025`)

Both primary arms operate on `LATENT-H1` (zero `lm_head` decoding, zero text
between hops) and **completely remove the original 4-slot bank `B(b)` and real
query `S_query` from Turn 2's visible K/V cache across all 28 layers `0..27`**:

1. **`KV-ANSWER-1B` (1-token isolated Answer-colon K/V carrier):**
   - Declared carrier: `S_colon` (the single `:` token at `L_1 - 1`, all 28
     layers `0..27`, from `LATENT-H1(B(b), q)`).
   - Visible Turn-2 prefix K/V: **strictly `[KV(S_sys), KV(S_colon)]`** —
     physically sliced so `S_bank`, `S_query`, `S_delim`, and the first 5
     tokens of `S_suffix` **do not exist** in the K/V tensors passed to Turn 2,
     while preserving exact RoPE `position_ids` (`0..len(S_sys)-1`, `L_1 - 1`,
     and `L_1..L_1+L_2-1`).
   - `KV(S_sys)` is verified bit-exact identical across all 120 selections
     (zero bank or query bits; carries only the constant token-0 RoPE attention
     sink and shared system prompt).
2. **`KV-DECOY-MULTI` (6-token isolated post-query K/V carrier + disjoint
   query-free decoy bank, `#4801`/`#4803`):**
   - Declared carrier: `S_suffix` (6 tokens `\n<|im_start|>assistant\nAnswer:`,
     all 28 layers `0..27`, from `LATENT-H1(B(b), q)`).
   - Every visible prefix position outside `S_suffix` (`S_sys`, `S_bank`,
     `S_query`, AND `S_delim`) is rebuilt across all 28 layers `0..27` from a
     **fixed query-free disjoint decoy prefix**: fixed record number `799`,
     disjoint decoy bank `B_decoy(b)` (patched at block 10 via pinned Step 2
     `RES-RECON`, sharing 0 nouns with `B(b)`), and neutral query
     `Task: copy Slot unknown.<|im_end|>`.
   - Zero original bank `B(b)` keys, zero real query `q` keys, and zero
     downstream punctuation or `<|im_end|>` keys from real Hop 1 remain outside
     `S_suffix`. Exact positions `0..L_1-1` are preserved, and the decoy prefix
     is verified bit-exact identical across opposing pair queries `(q_0, q_1)`.

### Mandatory isolation, leakage and causal controls (`#4801`–`#4804`)

1. **Structural `0/240` nulls (verified BEFORE primary scoring):**
   - **`KV-NULL`:** Real bank `B(b)` with neutral query `Slot unknown.` (no
     real `q` anywhere in Hop 1 or Hop 2), producing one identical carrier and
     Turn-2 receiver for both opposing endpoints of every pair. Assert
     **bit-exact equal Turn-2 logits** across opposing pair endpoints (`480`
     pairs of rows) AND **exact `all_four == 0/240` (`0.0%`)** and
     `both_endpoints_correct == 0/60` (`0.0%`).
   - **`KV-DECOY-NULL`:** Same structural null built over the decoy prefix +
     neutral query `Slot unknown.`, asserting **bit-exact equal logits** across
     opposing endpoints AND **exact `all_four == 0/240` (`0.0%`)**.
2. **Donor-swap causal control (`SWAP-DONOR`, on both primary arms):**
   - Swap the isolated carrier (`S_colon` for `KV-ANSWER-1B`; `S_suffix` for
     `KV-DECOY-MULTI`) between the two opposing pair queries `(q_0, q_1)` while
     keeping the decoy/system prefix and Turn-2 receiver byte-identical.
   - Assert exact tensor-, row-, and metric-level reorder identity
     (`new_gold_all_four == all_four(a)`, counted once as evidence), and
     require old-gold strict reversal `old_gold_all_four < 5.0%`. Report
     both-endpoints-correct on the fixed bank.
3. **Independent fixed-`q` payload permutation (`PERM-H1`, on both primary
   arms):**
   - Cyclically rotate the 4 short-record payloads in the original Hop-1 bank
     `B(b)` so **new slot `j` gets old slot `(j + 1) % 4`** (matching Steps 3c
     and 4a), while holding `q`, `B_decoy(b)`, Turn-2 option order, and the
     original quartet grouping completely unchanged.
   - Score **both `copy` and `category`** from the new permuted bank
     independently of the carrier index (`all_four lb >= 70.0%` to pass,
     `>= 40.0%` for partial), and report fixed-`q` pre-perm + post-perm
     both-correct.
4. **Decoy-slot leakage check (on `KV-DECOY-MULTI`):**
   - Score `KV-DECOY-MULTI`'s predictions against the decoy bank's slot-`q` noun
     and category (`B_decoy(b)[q]`). Require `decoy_q_all_four < 5.0%` (and
     report `decoy_q_copy` and `decoy_q_category`).
5. **Recomputation probe (`KV-RECOMP-PROBE-MULTI` and `KV-RECOMP-PROBE-1B`,
   mandatory diagnostic, `#4801`/`#4803`):**
   - Build the Hop-1 carrier (`S_suffix` for `-MULTI`, strictly `S_colon` for
     `-1B`) by running Hop 1 with the **real query `q`** over an
     **all-`unknown` neutral bank** (zero short-record patching — zero noun
     identity from `B(b)`). Splice strictly that declared carrier into the
     **real bank `B(b)`'s query-free prefix K/V** (`S_sys + S_bank(B(b)) +
     "Task: copy Slot unknown.<|im_end|>\n<|im_start|>assistant\nAnswer:"`,
     with every position outside the declared carrier taken from the
     query-free real-bank pass) and run Turn 2.
   - Any non-trivial accuracy on original targets `B(b)[q]` **directly exposes
     a recomputation path** via query information retained in the carrier
     (failure alone cannot rule out recomputation, which is why original-bank
     removal in `KV-ANSWER-1B` and `KV-DECOY-MULTI` decides the primary test).

### Strictly descriptive diagnostics (outside the primary decision)

- **`KV-INTACT`** (`1A` continuation ceiling, `#4799`): unmodified full
  `LATENT-H1` K/V cache `[S_sys, B(b), S_query, S_delim, S_suffix]` with zero
  decoded text token between hops.
- **`KV-NOQ-SAMEBANK`** (`#4802`, diagnostic only): query-free real bank
  `[S_sys, B(b), "Slot unknown.<|im_end|>"]` + real `LATENT-H1` `S_suffix`
  carrier (compares against `KV-DECOY-MULTI` and `KV-RECOMP-PROBE-MULTI` to
  separate indirect query recomputation from noun transfer).
- **`KV-SUFFIX-1B`**: `[KV(S_sys), KV(S_suffix)]` (6-token isolated carrier
  with NO bank at all — bridges `KV-ANSWER-1B` [1 token, no bank] and
  `KV-DECOY-MULTI` [6 tokens, decoy bank]).
- **`KV-DECOY-1B`**: 1-token `S_colon` carrier spliced onto the query-free
  decoy prefix (isolates 1-token vs. 6-token carrier width on the decoy
  prefix).
- **`KV-ANSWER-1B-NOSYS`**: strictly `[KV(S_colon)]` alone (no `S_sys` sink),
  measuring RoPE attention-sink dependence.
- **`KV-TEXTH1-ANSWER-1B` & `KV-TEXTH1-DECOY-MULTI`**: exact same isolated
  carriers built from `TEXT-H1` (separating Step-2 block-10 slot-injection loss
  from K/V carrier write/read loss).
- **`KV-SINGLE-ANSWER-1B`**: 1-word Hop 1 (`Record {n}\nWord: {m}.\nTask: copy.`)
  with `Word` masked out (`[KV(S_sys), KV(S_colon)]`), separating 4-slot
  selection from whether the frozen backbone can read an isolated `Answer:`
  colon K/V at all.

## Stage 1 ceilings, preconditions, decision table and stop rule

Score full-vocabulary greedy next-token accuracy (lowest ID on ties). Report
**category first**, then copy and all-four. All primary lower bounds use
`200,000 × 30` whole-bank resamples (`PCG64(252)`, linear quantiles) at
`α = 0.05 / 2 = 0.025`.

Follow this exact single ordered decision rule:

1. **Stage 1 — Pre-patch text & splice-format gate (`screen.json`, sealed
   BEFORE any latent K/V patching):**
   - `TEXT-H1` (Turn 1 copy in text): `copy lb >= 90.0%`.
   - `TEXT-CHAIN-2TURN` (actual greedy decoded `m_hat` inserted at Turn 1
     `Answer: {m_hat}`, full Turn-1 K/V visible; zero gold substitution or
     dropped rows): `category lb >= 80.0%`, `copy lb >= 80.0%`,
     `all_four lb >= 70.0%`.
   - `TEXT-CHAIN-MASKED` (matched text ceiling for `KV-ANSWER-1B`: exact
     `[KV(S_sys), KV(S_suffix), KV(m_hat)]` slice with `S_bank`, `S_query`,
     and `S_delim` removed, exact RoPE positions): `category lb >= 80.0%`,
     `copy lb >= 80.0%`, `all_four lb >= 70.0%`.
   - `TEXT-CHAIN-DECOY` (matched text ceiling for `KV-DECOY-MULTI`: exact
     query-free decoy prefix + `S_suffix` + literal decoded `{m_hat}`):
     `category lb >= 80.0%`, `copy lb >= 80.0%`, `all_four lb >= 70.0%`.
   - Any miss stops immediately for review (**`text_miss`**, zero latent
     patching).
2. **Stage 2 — Shared integrity & structural isolation preconditions (any miss
   → `inconclusive`; a broken identity, seal, or null ALWAYS invalidates the
   run):**
   - Bank disjointness (`B_decoy(b) ∩ B(b) == ∅` for all 30 banks) and
     single-token/span audit verified.
   - Pinned Step 2 `RES-RECON.safetensors` SHA256 exact match (`42a8b17e...`).
   - Bit-exact Hop-1 4-slot `N`-into-`N` self-patch identity AND bit-exact
     full-prefix K/V replay identity (`kv_replay == direct_forward` on
     `TEXT-CHAIN-2TURN`).
   - Bit-exact `KV(S_sys)` constancy across all 120 selections and bit-exact
     `KV_decoy` constancy across opposing pair queries `(q_0, q_1)`.
   - Structural nulls verified BEFORE primary scoring: BOTH `KV-NULL` AND
     `KV-DECOY-NULL` assert bit-exact equal Turn-2 logits across opposing
     endpoints AND exact `all_four == 0/240` (`0.0%`).
   - Byte-exact 120-carrier reuse hashes across both tasks and all 4 rotations
     AND exact `SWAP-DONOR` tensor/row/metric reorder identity on both primary
     arms.
   - `KV-ORACLE-TOKEN` (`LATENT-H1` bank + literal gold token `{m}` emitted at
     Turn 1 Assistant before Turn 2) clears `all_four lb >= 70.0%`.
3. **Stage 3 — Per-arm behavioral controls & ordered primary decision
   (`α = 0.05 / 2 = 0.025`, exhaustive partition):**
   For each primary arm `a ∈ {KV-ANSWER-1B, KV-DECOY-MULTI}` with matched
   Stage-1 text ceiling `C(a)` (`TEXT-CHAIN-MASKED` for `KV-ANSWER-1B`,
   `TEXT-CHAIN-DECOY` for `KV-DECOY-MULTI`), evaluate six non-redundant checks:
   - (i) `category(a) lb >= 80.0%`,
   - (ii) `copy(a) lb >= 80.0%`,
   - (iii) `all_four(a) lb >= 70.0%` (with `SWAP-DONOR` `new_gold_all_four ==
     all_four(a)` asserted and counted once),
   - (iv) matched noninferiority: paired
     `all_four(a) − all_four(C(a)) lb > −15.0 pp`,
   - (v) behavioral isolation controls: `SWAP-DONOR` old-gold
     `all_four(a) < 5.0%` AND (for `KV-DECOY-MULTI`) decoy-slot leakage
     `decoy_q_all_four < 5.0%`,
   - (vi) independent fixed-`q` payload permutation: `PERM-H1` moved-payload
     `all_four(a) lb >= 70.0%` (both `copy` and `category` follow the moved
     noun from the new bank).

   Evaluate verdicts in strict order:
   - **`PASS_1B`:** `KV-ANSWER-1B` clears (i)–(vi) → isolated 1-token Hop-1
     `Answer:` colon K/V carrier suffices without original bank access.
   - Else **`PASS_MULTI`:** `KV-DECOY-MULTI` clears (i)–(vi) → isolated
     6-token post-query Hop-1 K/V carrier suffices without original bank
     access.
   - Else **`PARTIAL`:** Neither passes, AND at least one primary arm `a`
     clears `all_four(a) lb >= 40.0%`, `SWAP-DONOR` old-gold `< 5.0%`,
     decoy-slot leakage `< 5.0%` (for `KV-DECOY-MULTI`), AND `PERM-H1`
     moved-payload `all_four(a) lb >= 40.0%` (same lower-bound convention for
     both `40.0%` cutoffs) → report full diagnostic breakdown for review.
   - Else **`FAIL` (stop rule for frozen K/V carriers):** Neither isolated
     carrier arm clears `PARTIAL` → stop zero-training frozen Hop-1 K/V
     carriers and take the `KV-INTACT` / `KV-NOQ-SAMEBANK` /
     `KV-RECOMP-PROBE` / `KV-SINGLE-ANSWER-1B` diagnostic table to the user to
     decide **Exit 2** (small trained adapter).

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline (estimated
**~45–90 s**, well within the 1–2 GPU minute budget; zero training, zero
fitting, Turn 2 runs ~25 tokens per row against cached K/V). Save `plan.json`,
`manifest.json`, `initial.json`, `screen.json` (sealed pre-patch),
`integrity.json` (self-patch, K/V replay identity, `S_sys`/`KV_decoy`
constancy, and pre-scoring structural `0/240` null receipts), all per-arm
`.npz`/`.json` archives, `completed.json`, and `report.json`; recount strictly
from disk and stop for review.
