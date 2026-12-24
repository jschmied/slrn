# Native latent communication · Step 4b · Frozen K/V workspace isolation (`Exit 1`)

Register on `905dbbcc0eb80841d1c790280bfbf31fb16eb5dd` (`main` after PR #110)
before any implementation or GPU execution. Step 4a (`slrn-s2-fb1`, PR #110)
ruled out zero-parameter single-vector late-to-early residual pasting
(`L_out = 28 → L_in = 10`, `copy 0/480` across all sources and taps; low
centered cosine `0.04` against block-10 slot 44 under the tested readouts).
Following the registered stop rule and user decision (`#4798`), Step 4b tests
**Exit 1**: whether Hop 2 on the frozen backbone can read an **isolated
multi-layer Hop-1 K/V carrier** directly through attention (layers `0..27`,
zero `lm_head` decoding, zero text tokens between hops, zero training) when
Hop 2 **provably has no access to the original 4-slot bank**.

## Scientific question, scope and claim boundary

Step 4b asks whether an isolated Hop-1 K/V carrier from an end-to-end latent
Hop 1 (`LATENT-H1`, 4 standalone short records injected at block 10 via pinned
Step 2 `RES-RECON.safetensors`) **suffices without external access to the
original 4-slot bank** so that Hop 2 both copies the selected unseen noun `m`
and computes its 4-way semantic category (note: category was never requested
during Hop 1).

- **Narrowed claim boundary (`#4801`, `#4803`, `#4804`, `#4810`):** Even a
  1-token multi-layer `Answer:` colon K/V carrier could in principle retain
  joint information about both the bank and the query inside the carrier
  itself. Therefore:
  - A **`PASS`** establishes **isolated K/V carrier sufficiency without
    external access to the original bank** (zero `lm_head` decoding, zero
    intermediate text, zero trainable parameters). It explicitly leaves the
    internal location of selection (finished inside Hop 1 vs. decoded from the
    carrier by Hop 2) **unresolved**.
  - A **`FAIL`** rules out only the tested frozen K/V carrier configurations;
    it **cannot by itself separate write failure from read failure or prove
    training necessary** (especially because Hop 1 never computed category).
    The pre-registered diagnostic matrix below defines when Exit 2 (small
    trained adapter, already authorized by the user when promising, `#4798`)
    is empirically indicated.
- **Intact `1A` is strictly descriptive (`#4799`, `#4800`):** Giving Hop 2 the
  intact bank + query-bearing Hop-1 K/V prefix (`KV-INTACT`) lets Hop 2
  independently recompute `bank[q]`. `KV-INTACT` is therefore **never a
  deciding arm**; it serves solely as the descriptive in-context K/V
  continuation ceiling.

## Frozen backbone, pinned Step 2 adapter and 15 reciprocal decoy pairs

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
- **15 frozen reciprocal decoy pairs (`B_decoy(b) = bank[b ^ 1]`, `#4810`,
  `#4811`):** Pair banks reciprocally into **15 independent clusters**
  `(0, 1), (2, 3), ..., (28, 29)`, so `B_decoy(b) = bank[b ^ 1]`. Because all
  30 banks are pairwise disjoint, every cluster `p ∈ {0..14}` (8 nouns = 2 per
  category) is **strictly disjoint from every other cluster**
  (`words(cluster p) ∩ words(cluster p') == ∅` for all `p != p'`), and
  `words(B(b)) ∩ words(B_decoy(b)) == ∅` for every bank `b`.
- **Whole-pair cluster bootstrap (`effective n = 15`):** Because bank `b`
  serves as primary input in bank `b` and decoy in bank `b ^ 1`, every
  bootstrap lower bound, Stage-1 gate, and matched paired contrast resamples
  the **15 reciprocal decoy pairs jointly** (`Generator(PCG64(252))`,
  `200,000 × 15` `int64`, linear quantiles, **exact same draws preserved
  across both primary arms, ceilings, and all contrasts**, Bonferroni
  `α = 0.05 / 2 = 0.025`), reporting **effective `n = 15`** explicitly.
- **Pinned Step 2 adapter (`--recon-weights`):** Load Step 2's saved
  `RES-RECON.safetensors` (exact SHA256
  `42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`) to inject
  the 4 standalone 9-token short records (`Entry {number}\nTerm: {noun}`,
  index 8) into Hop 1's neutral 4-slot bank (`Slot A..D: unknown.`) at block
  10. Real banks use `Entry {700+b}\nTerm: {w}`; **decoy banks use fixed
  constant donor number `799` (`Entry 799\nTerm: {w_decoy}`)** so no real bank
  record number ever enters the decoy prefix (`#4809`).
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
  (In Stage-1 text ceilings only, Turn 1 Assistant emits literal decoded
  `" {m_hat}"` at position `L_1` on the full `TEXT-H1` context, and Turn 2
  begins at `L_1 + 1`; in all latent K/V workspace arms, **zero tokens are
  decoded or inserted** between Turn 1's `Answer:` and Turn 2's `<|im_end|>`.)

## Primary 2-arm family, provenance invariants, controls and diagnostics

### Primary deciding 2-arm family (Bonferroni `α = 0.05 / 2 = 0.025`, effective `n = 15`)

Both primary arms operate on `LATENT-H1` (zero `lm_head` decoding, zero text
between hops) and **completely exclude the original 4-slot bank `B(b)` and
real query `S_query` from Turn 2's visible K/V cache across all 28 layers
`0..27`**:

1. **`KV-ANSWER-1B` (1-token isolated Answer-colon K/V carrier):**
   - Declared carrier: `S_colon` (the single `:` token at `L_1 - 1`, all 28
     layers `0..27`, from `LATENT-H1(B(b), q)`).
   - Visible Turn-2 prefix K/V: **strictly `[KV_sys_ref, KV(S_colon)]`** —
     physically sliced to length `len(S_sys) + 1` so `S_bank`, `S_query`,
     `S_delim`, and the first 5 tokens of `S_suffix` **do not exist** in the
     K/V tensors passed to Turn 2, while preserving exact RoPE `position_ids`
     (`0..len(S_sys)-1`, `L_1 - 1`, and `L_1..L_1+L_2-1`).
2. **`KV-DECOY-MULTI` (6-token isolated post-query K/V carrier + disjoint
   query-free decoy bank, `#4801`/`#4803`/`#4809`):**
   - Declared carrier: `S_suffix` (6 tokens `\n<|im_start|>assistant\nAnswer:`,
     all 28 layers `0..27`, from `LATENT-H1(B(b), q)`).
   - Every visible prefix position outside `S_suffix` (`0 .. start(S_suffix) - 1`,
     covering `S_sys`, `S_bank`, `S_query`, **and `S_delim` `<|im_end|>`**) is
     rebuilt across all 28 layers `0..27` from an **independently computed
     query-free disjoint decoy pass `KV_decoy_ref(b)`**: fixed prompt record
     number `799`, fixed decoy donor number `799` (`Entry 799\nTerm:
     {w_decoy}`), disjoint decoy bank `B_decoy(b) = bank[b ^ 1]` injected at
     block 10 via pinned Step 2 `RES-RECON`, and neutral query
     `Task: copy Slot unknown.<|im_end|>`.
   - Exact positions `0..L_1-1` are preserved; zero original bank, real query,
     downstream punctuation, or `<|im_end|>` states from real Hop 1 remain
     outside `S_suffix`.

### Independent K/V provenance checks (verified at EVERY Turn-2 call, `#4809`)

Opponent equality alone cannot catch a shared stale real-bank prefix. Every
Turn-2 call must therefore satisfy ALL of the following byte-level invariants:

- **Independent non-carrier reconstruction:** Compute `KV_sys_ref` from
  `S_sys` with shape-matched constant padding (see replay amendment) and `KV_decoy_ref(b)` once per bank
  from the query-free decoy pass (`Record 799`, donor number `799`, `B_decoy`,
  `Slot unknown.`).
- **Actual K AND V byte equality across all 28 layers and all non-carrier
  positions:** At the Turn-2 forward call, assert bit-exact equality of **both
  K and V bytes** at every layer `0..27` and every non-carrier position against
  `KV_sys_ref` (for `KV-ANSWER-1B`, allowing strictly `S_sys + S_colon`) or
  `KV_decoy_ref(b)` (for `KV-DECOY-MULTI`, covering all pre-suffix positions
  including `S_delim`) across **all 4 queries `q`, `SWAP-DONOR`, and
  `PERM-H1`**.
- **Fresh cache per Turn-2 call:** Never reuse or mutate an already-extended
  `past_key_values` cache from a prior Turn-2 call. Construct fresh prefix K/V
  tensors per call and seal exact source indices, attention masks, RoPE
  `position_ids`, carrier hashes, and Turn-2 receiver token IDs in
  `integrity.json`.

### Mandatory structural nulls, causal controls and recomputation probes

1. **Structural `0/240` nulls run THROUGH each primary splice (verified BEFORE
   primary scoring, `#4801`/`#4803`/`#4809`):**
   - **`KV-NULL-1B`:** Run through the exact `KV-ANSWER-1B` splice
     `[KV_sys_ref, KV_noq(S_colon)]`, replacing ONLY the real `S_colon`
     carrier with the corresponding query-free (`Slot unknown.`) `S_colon`
     carrier built on `B(b)`. Assert **bit-exact equal Turn-2 logits** across
     opposing pair endpoints (`480` pairs of rows) AND **exact `all_four ==
     0/240` (`0.0%`)** and `both_endpoints_correct == 0/60` (`0.0%`).
   - **`KV-NULL-MULTI`:** Run through the exact `KV-DECOY-MULTI` splice
     `[KV_decoy_ref(b), KV_noq(S_suffix)]`, replacing ONLY the real `S_suffix`
     carrier with the corresponding query-free (`Slot unknown.`) `S_suffix`
     carrier built on `B(b)`. Assert **bit-exact equal Turn-2 logits** across
     opposing pair endpoints AND **exact `all_four == 0/240` (`0.0%`)**.
2. **Donor-swap causal control (`SWAP-DONOR`, on both primary arms):**
   - Swap the isolated carrier (`S_colon` for `KV-ANSWER-1B`; `S_suffix` for
     `KV-DECOY-MULTI`) between the two opposing pair queries `(q_0, q_1)` while
     keeping the non-carrier prefix and Turn-2 receiver byte-identical.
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
   - Score `KV-DECOY-MULTI`'s predictions against `B_decoy(b)[q]` (the decoy
     bank's noun and category at slot `q`). Require `decoy_q_all_four < 5.0%`
     (and report `decoy_q_copy` and `decoy_q_category`).
5. **Recomputation probes (`KV-RECOMP-PROBE-MULTI` and `KV-RECOMP-PROBE-1B`,
   paired endpoint criterion, `#4801`/`#4803`/`#4810`):**
   - Build the query-only carrier (`S_suffix` for `-MULTI`, strictly `S_colon`
     for `-1B`) by running Hop 1 with the **real query `q`** over an
     **all-`unknown` neutral bank** (zero short-record patching — zero noun
     identity from `B(b)`). Splice strictly that declared carrier into the
     **real bank `B(b)`'s query-free prefix K/V** (`S_sys + S_bank(B(b)) +
     "Task: copy Slot unknown.<|im_end|>\n<|im_start|>assistant\nAnswer:"`,
     with every position outside the declared carrier taken from the
     query-free real-bank pass) and run Turn 2.
   - **Paired endpoint criterion for positive recomputation (`#4810`):** Swap
     the opposing query-only carriers `(q_0, q_1)` on the fixed real bank
     `B(b)`. Declare **`recomp_probe_positive = True`** iff the probe tracks
     the queried slot's target with **`all_four lb >= 40.0%`**,
     **`both_endpoints_correct > 0`**, AND opposing-swap old-gold `< 5.0%`
     (both `copy` and `category` flip to the swapped query's target on the
     fixed bank). Failure alone cannot exclude recomputation, which is why
     original-bank removal decides the primary arms.

### Strictly descriptive diagnostics (outside the primary decision)

- **Post-seal Hop-1 selection readout & Hop-1-correct conditional metrics
  (`#4807` item 2):** Strictly AFTER all latent Hop-1 carriers are extracted,
  saved, and sealed (preserving zero `lm_head` calls during carrier
  extraction), read the `LATENT-H1` colon logits once offline against
  `B(b)[q]` (and `PERM-H1` moved gold) and report every primary arm's metrics
  both overall and conditional on Hop-1 correct.
- **`KV-INTACT`** (`1A` continuation ceiling, `#4799`): unmodified full
  `LATENT-H1` K/V cache `[S_sys, B(b), S_query, S_delim, S_suffix]` with zero
  decoded text token between hops.
- **`KV-NOQ-SAMEBANK`** (`#4802`, diagnostic only): query-free real bank
  prefix + real `LATENT-H1` `S_suffix` carrier.
- **`KV-SUFFIX-1B`**: `[KV_sys_ref, KV(S_suffix)]` (6-token isolated carrier
  with no bank).
- **`KV-DECOY-1B`**: 1-token `S_colon` carrier spliced onto `KV_decoy_ref(b)`
  (with the first 5 tokens of `S_suffix` taken from the query-free decoy pass).
- **`KV-ANSWER-1B-NOSYS`**: strictly `[KV(S_colon)]` alone (no `S_sys` sink,
  `#4807` item 5).
- **`KV-TEXTH1-ANSWER-1B` & `KV-TEXTH1-DECOY-MULTI`**: exact same isolated
  carriers built from `TEXT-H1` (separating Step-2 block-10 slot injection
  from K/V carrier transfer).
- **`KV-SINGLE-ANSWER-1B`**: 1-word Hop 1 (`Record {n}\nWord: {m}.\nTask:
  copy.`) with `Word` removed (`[KV_sys_ref, KV(S_colon)]`), testing whether
  an isolated colon carrier is readable at all when 4-slot selection is absent.

## Staged screens, integrity precedence, decision table and Exit-2 trigger

Score full-vocabulary greedy next-token accuracy (lowest ID on ties). Report
**category first**, then copy and all-four. All primary lower bounds and
contrasts use `200,000 × 15` whole-pair resamples (`PCG64(252)`, effective
`n = 15`, linear quantiles) at `α = 0.05 / 2 = 0.025`.

Follow this exact single ordered pipeline:

1. **Stage 1A — Pre-patch pure-text screen (`screen-text.json`, sealed BEFORE
   any block-10 latent patching, `#4810`/`#4811`):**
   - `TEXT-H1` (Turn 1 copy in text): `copy lb >= 90.0%`.
   - `TEXT-CHAIN-2TURN` (full `TEXT-H1` context + literal greedy decoded
     `m_hat` at `L_1`, full Turn-1 K/V visible; any H1 miss or invalid
     continuation scored as a failed chain row, never dropped or substituted):
     `category lb >= 80.0%`, `copy lb >= 80.0%`, `all_four lb >= 70.0%`.
   - **`TEXT-CHAIN-MASKED-1B`** (exact matched ceiling `C(KV-ANSWER-1B)` for
     primary check (iv), `#4807`/`#4810`/`#4811`): compute `m_hat` K/V on the
     **full `TEXT-H1` context**, then **slice strictly `[KV_sys_ref,
     KV(S_colon), KV(m_hat)]`** with exact RoPE positions (`0..len(S_sys)-1`,
     `L_1 - 1`, `L_1`, Turn 2 at `L_1+1..L_1+L_2`): `category lb >= 80.0%`,
     `copy lb >= 80.0%`, `all_four lb >= 70.0%`.
   - Also run bit-exact full-prefix K/V replay identity (`kv_replay ==
     direct_forward` on `TEXT-CHAIN-2TURN`) and Stage-1A text-null integrity
     check (`0/240`, bit-exact opposing logits).
   - **Precedence rule (`#4809`):** If a provenance, K/V replay, seal, or null
     integrity check fails here, return **`inconclusive`** even if a text gate
     also misses. Otherwise, if any Stage-1A text gate misses, stop for review
     (**`text_miss`**, zero latent patching).
2. **Stage 1B — Matched injected-decoy ceiling (`screen-decoy.json`, sealed
   AFTER `screen-text.json` and BEFORE any primary latent scoring,
   `#4810`/`#4811`):**
   - Load pinned Step 2 `RES-RECON.safetensors` (`42a8b17e...`), verify
     Hop-1 4-slot `N`-into-`N` self-patch identity, and build independent
     `KV_decoy_ref(b)` (`Record 799`, donor number `799`, `B_decoy(b)`,
     `Slot unknown.`).
   - **`TEXT-CHAIN-DECOY`** (exact matched ceiling `C(KV-DECOY-MULTI)` for
     primary check (iv)): compute `S_suffix` and literal decoded `m_hat` K/V on
     the **full `TEXT-H1` context**, then splice `[KV_decoy_ref(b),
     KV_text_h1(S_suffix), KV_text_h1(m_hat)]` (exact positions `0..L_1`, Turn
     2 at `L_1+1..L_1+L_2`; any H1 miss or invalid continuation scored as a
     failed chain row): `category lb >= 80.0%`, `copy lb >= 80.0%`,
     `all_four lb >= 70.0%`.
   - Any provenance/self-patch failure → **`inconclusive`**; else any
     `TEXT-CHAIN-DECOY` gate miss → **`text_miss`** (stop before primary
     latent scoring).
3. **Stage 2 — Shared integrity & structural isolation preconditions (any miss
   → `inconclusive`; NEVER `FAIL`, `#4807`/`#4809`):**
   - 15 reciprocal decoy pairs strictly pairwise disjoint across all clusters
     and within every pair; single-token/span audit verified.
   - Pinned Step 2 `RES-RECON.safetensors` SHA256 exact match (`42a8b17e...`).
   - Bit-exact Hop-1 4-slot `N`-into-`N` self-patch identity and bit-exact
     `TEXT-CHAIN-2TURN` full-prefix K/V replay identity.
   - Independent byte-exact non-carrier K AND V provenance checks passed across
     all 28 layers, all non-carrier positions, all 4 queries, `SWAP-DONOR`,
     and `PERM-H1` (fresh cache per Turn-2 call; sealed indices, masks,
     positions, and receiver IDs).
   - Structural nulls through each primary splice (`KV-NULL-1B` and
     `KV-NULL-MULTI`) verified BEFORE primary scoring: bit-exact equal Turn-2
     logits across opposing endpoints AND exact `all_four == 0/240` (`0.0%`).
   - Byte-exact 120-carrier reuse hashes across both tasks and all 4 rotations
     AND exact `SWAP-DONOR` tensor/row/metric reorder identity on both primary
     arms.
   - **`KV-ORACLE-TOKEN`** (exact cache: intact `LATENT-H1` prefix `[S_sys,
     B(b), S_query, S_delim, S_suffix]` plus literal gold token `" {m}"`
     appended at Turn 1 Assistant before Turn 2) clears `all_four lb >= 70.0%`
     (miss → **`inconclusive`**, not `FAIL`, `#4807` item 4).
4. **Stage 3 — Per-arm behavioral controls & ordered primary decision
   (`α = 0.05 / 2 = 0.025`, effective `n = 15`, exhaustive partition):**
   For each primary arm `a ∈ {KV-ANSWER-1B, KV-DECOY-MULTI}` against its
   matched ceiling `C(a)` (`TEXT-CHAIN-MASKED-1B` for `KV-ANSWER-1B`,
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
     `Answer:` colon K/V carrier suffices without original bank access
     (internal selection location unresolved).
   - Else **`PASS_MULTI`:** `KV-DECOY-MULTI` clears (i)–(vi) → isolated
     6-token post-query Hop-1 K/V carrier suffices without original bank
     access (internal selection location unresolved).
   - Else **`PARTIAL`:** Neither passes, AND at least one primary arm `a`
     clears `all_four(a) lb >= 40.0%`, `SWAP-DONOR` old-gold `< 5.0%`,
     decoy-slot leakage `< 5.0%` (for `KV-DECOY-MULTI`), AND `PERM-H1`
     moved-payload `all_four(a) lb >= 40.0%` (same lower-bound convention for
     both `40.0%` cutoffs) → report full diagnostic breakdown for review.
   - Else **`FAIL` (stop rule for frozen K/V carriers + pre-registered Exit-2
     decision matrix, `#4807` item 3 & `#4810` item 3):**
     Let `intact_strong = (KV-INTACT all_four lb >= 70.0%)`,
     `single_readable = (KV-SINGLE-ANSWER-1B all_four lb >= 40.0%)`, and
     `recomp_positive = (KV-RECOMP-PROBE-MULTI or -1B meets the paired
     recomputation criterion)`:
     - **`exit2_indicated_continuation_only`** (`intact_strong = True`,
       `single_readable = False`): intact 2-turn zero-text K/V continuation
       succeeds while isolated colon/suffix carriers fail even on 1-word Hop 1
       (with `recomp_positive` reported alongside) → **Exit 2 (small trained
       adapter) is indicated** to make isolated latent carriers usable across
       turns (caveat: rules out only the tested frozen carriers; does not
       internally separate write vs. read failure).
     - **`diagnose_4slot_vs_injection`** (`intact_strong = True`,
       `single_readable = True`): an isolated 1-word colon carrier IS readable,
       so failure is specific to 4-slot selection or block-10 injection →
       inspect `KV-TEXTH1-*` and Hop-1-correct conditional metrics before
       choosing between Exit 2 and Hop-1 interference fixes.
     - **`exit2_indicated_turn_continuation`** (`intact_strong = False`,
       despite Stage-1 text ceilings passing): omitting the Turn-1 answer token
       breaks Turn 2 even with the intact bank and query visible → **Exit 2 is
       indicated** specifically to train zero-text latent turn continuation.

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline (estimated
**~45–90 s**, well within the 1–2 GPU minute budget; zero training, zero
fitting). Save `plan.json`, `manifest.json`, `initial.json`,
`screen-text.json` (Stage 1A, sealed pre-patch), `screen-decoy.json` (Stage
1B, sealed before primary scoring), `integrity.json` (self-patch, K/V replay
identity, independent non-carrier K/V provenance receipts, source indices,
masks, positions, receiver IDs, and pre-scoring `KV-NULL-1B` / `KV-NULL-MULTI`
receipts), `hop1-readout.json` (post-seal offline `LATENT-H1` colon logits),
all per-arm `.npz`/`.json` archives, `completed.json`, and `report.json`;
recount strictly from disk and stop for review.

## Replay amendment after the unscored kvw1 stop (#4829, #4831, #4835)

The first worker on `995b690` stopped during Stage 1A. Full-prefix replay
was exact. Masked and compact logits differed by up to 1.75, and the system
reference built at batch 1, length 51 failed against the full source.
Retain those receipts. No scientific verdict was reached. Even within one
SDPA backend, changing tensor shapes can change BF16 reductions. Synthetic
CPU attention reproduced both effects. The GB10 log alone does not isolate
their cause.

Before scoring any Turn 2 rows, replay the fixed first batch of 64 using
the full text prefix with the greedy continuation. Log and immediately
abort on any failed replay gate. All four checks require exact equality.

1. Direct full-sequence logits equal full-prefix cached logits.
2. The compact cache retains exactly system positions 0–50, colon 92 and
   continuation 93, in order, for both K and V in every layer. Its causal
   mask equals the visible columns of the full masked layout including
   Turn 2. Check both masks independently against the causal visibility
   rule. Turn 2 uses absolute RoPE positions 94–119 in both layouts.
3. Scatter the compact slice back into a full-width cache with every
   omitted K and V column replaced by finite poison. Under the original
   mask, logits must equal those with the actual dropped columns.
4. Compact replay logits equal those from independently gathering the
   retained prefix from the original full cache at the same width.

These checks replace the implementation's unequal-width
`masked_vs_sliced_exact` gate. Report masked versus compact bit equality,
maximum absolute logit difference, layer-zero attention difference and
first differing attention layer under both default SDPA and forced math
SDPA on the same extracted cache. These are diagnostics with no numerical
cutoff and no role in the verdict. The production backend is unchanged.

Build independent system references from system IDs followed by constant
query-free padding. Match each source extraction's full length, row count,
64-row chunking and final partial batch before slicing the system segment.
Use the originating row for each Turn 2 comparison, including donor swaps,
nulls and SINGLE. The decoy reference already uses the independently
extracted 30-row query-free decoy pass at the source width. Keep exact
per-layer K and V checks. All scientific gates and scoring rules stand.
