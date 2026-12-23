# Native latent communication · Step 3c · Multi-slot latent storage, payload permutation, single-slot substitution and conditional semantics

Register on `da6a1acd2fa734bfe5aba5b7d3eb337bb0163d04` (after PR #108)
before any implementation or GPU execution. Two prior text screens
stopped before patching and are preserved for the combined history:
- **Step 3a (`s2-ms1`, `65fbf83`, report `0df23ae7...`):** `text_miss`
  (30.74 s). `K = 4` text `copy` `96/96` (`100%`), `category` `53/96`
  (`55.2%` greedy vs `84/96 = 87.5%` forced; 36 queried-noun copies +
  1 other-slot noun `hand → barn` + 6 wrong labels), `find_by_category`
  `64/96`, `same_category` `12/48` (`30` `" no"`, `18` `" No"`, `0` `" yes"`).
- **Step 3b (`s2-ms2r`, `3e7d087`, report `9236bfbd...`):** `text_miss`
  (42.36 s). Initial text `copy` was `100.0%` at `K = 2` (`56/56`),
  `K = 4` (`96/96`), and `K = 8` (`192/192`; post-substitution `K = 8`
  text `copy` `190/192`), while `K = 4` text `category` reached `72/96`
  (`75.0%` greedy, `lb 67.7% < 80%`; `82/96 = 85.4%` forced; 12
  queried-noun copies + 12 wrong labels). `find_by_category` scored
  `66/96` (`83/96` forced; 19/21 non-letter outputs were matching nouns
  plus Record 536 `" a"` and Record 540 `" animal"`). `same_category`
  scored `18/48` (`0/48` `"yes"`). Block D (`body/place/person/time`)
  scored `62/64` `copy` and `48/64` (`75.0%` greedy, `57/64 = 89.1%`
  forced) `category`. Because prompt format and sampling also changed
  relative to Step 1, the gap between Step 1 single-slot and Step 3b
  multi-slot text `category` is not attributed to slot count alone.

Step 3c focuses the **primary gate** on what the 1.5B backbone solves
at 100% in plain text—**multi-slot latent storage, slot addressing,
within-bank payload permutation, surgical single-slot substitution, and
bank-wide collateral stability on `copy`**—while keeping all semantic
tasks (`category`, `find_by_category`, `same_category`, Block D) as
**strictly descriptive** arms evaluated both overall and on the frozen
`T`-correct mask.

## Frozen backbone, pinned Step 2 adapter and pools

Use the Step 1/2 offline GB10 setup (`Qwen2.5-1.5B-Instruct` snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 SDPA, `d=1536`,
28 layers, highest FP32 matmul precision, 600 s hard parent deadline,
identical start/end frozen backbone fingerprint `STATES["1.5"]`, zero
training, zero teacher calls, zero subprocess or network calls in
`slrn/`).

- **Pinned Step 2 adapter (`--recon-weights`):** Load Step 2's saved
  `RES-RECON.safetensors` (`198,144` FP32 params, trained solely on
  Step 2's 256 `N_train` nouns) and enforce exact SHA256
  `42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`
  (Step 2 report `031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c`).
  Any hash mismatch invalidates the run; zero refitting.
- **Primary pool (Blocks A, B, C — evaluation material only):** Step 1's
  120 nouns across 4 categories (`animal`, `food`, `occupation`,
  `vehicle`). Disclosed overlap with Step 1 and Screen B; zero fitting
  or calibration on them, and **0 overlap** with Step 2's 256 `N_train`
  nouns.
- **Block D descriptive new-category pool (`32` nouns × `4` categories):**
  `body`, `place`, `person`, `time` (8 nouns each, all in `values.txt`,
  0 overlap with Step 1, Step 2 `N_train`, Screen A/A2/A3, or Screen B;
  explicitly noting prior text-only evaluation in `ms1`/`ms2r` with
  zero patching).
- **Fixed entry numbers per bank:** `500..571` for `K = 4` (`72` banks),
  `572..595` for `K = 2` (`24` banks), `596..619` for `K = 8` (`24`
  banks), and `620..651` for Block D (`32` banks). Every bank holds its
  entry number fixed across initial, substituted, permuted, and
  wrong-donor passes.
- **Single-token boundary checks & opt-in real-tokenizer test:** Verify
  leading-space single-token encoding and `Answer: {ans}` boundary
  invariance on all 120 primary nouns, 32 Block D nouns, 8 category
  labels, `' A'..' H'`, `' yes'`/`' no'`, and `unknown` (`9788`), plus
  length-9 / index-8 short donors `Entry {number}\nTerm: {noun}`. Tests
  include an opt-in real-tokenizer check controlled by `SLRN_TOKENIZER`.

## Prompt format and arms at `L* = 10`

Literal Step 1 chat envelope (`continue_final_message=True`, assistant
prefix `Answer:` without trailing space) and Step 3b's explicit system
message:

    Read the slots. For copy, repeat the word in the queried slot. For category, choose its category from the list. For find, reply with the single uppercase letter of the matching slot. For same, answer lowercase yes or no using the categories list. Reply with exactly one word or letter.

Each $K$-slot prompt lists `Record {number}` and `Slot A: {w_0}.` ..
`Slot {L}: {w_{K-1}}.` (all `unknown` in `N`), followed by `Task: copy Slot {q}.`
(primary), or the descriptive `category`, `find_by_category`, and
`same_category` instructions. Verify uniform width and identical $K$
slot indices within every `(block, K, task)` group.

### Arms at `L* = 10` (primary 2-arm Bonferroni family `α = 0.05 / 2 = 0.025`)

- **`T` & `N`:** Unmodified true-word and all-`unknown` neutral prompts
  (**sealed in `screen.json` strictly BEFORE any patching**).
- **`ORACLE-U`:** Matched `T` block-10 residuals at all $K$ slots into `N`.
- **`RES-DIRECT` (0 params, primary):** Raw block-10 residuals from $K$
  independent 9-token short donors (index 8) into `N`.
- **`RES-RECON-FROZEN` (198,144 frozen Step-2 params, primary):** Pinned
  Step 2 `RES-RECON` applied independently to each of the $K$ short
  donors into `N`.
- **`WRONG-RES-DIRECT` & `WRONG-RES-RECON-FROZEN` (controls):** Category-
  deranged wrong-donor bank (same fixed entry number, different nouns
  and categories at every slot).

## Experimental blocks (deterministic `Random(233)` schedule)

- **Primary Block (`K = 4`, `72` independent banks, `500..571`, `copy`):**
  - Why **`72` banks:** Under exact one-sided Clopper-Pearson binomial
    inference at `α = 0.05 / 2 = 0.025`, `0/72` observed bank flips
    establishes an exact upper bound of `4.994% < 5.0%` (whereas `0/48`
    yields `7.40%`), avoiding percentile-bootstrap degeneracy at zero
    events.
  - **Initial `copy` (`72 × 4 = 288` rows):** Query ALL 4 slots (`A, B, C, D`)
    in every bank (`1` target slot `s*` + **all 3 untouched slots**).
  - **Single-slot substitution `copy` (`72 × 4 = 288` rows):** Fresh pass
    replacing ONLY target slot `s*` at block 10 with a new noun from a
    different category (same fixed entry number), querying BOTH the
    substituted target `s*` AND **all 3 untouched slots** for bank-wide
    stability.
  - **Within-bank payload permutation `copy` (`72 × 4 = 288` rows):**
    Cyclically shift all 4 slot payloads by `+1 mod 4` while keeping the
    receiver's `Slot A..D` labels and fixed entry number unchanged; query
    all 4 slots to prove answers follow moved latent payloads rather than
    fixed slot identities.
- **Descriptive Capacity Curve (`K = 2`, `24` banks `572..595`; `K = 8`,
  `24` banks `596..619`):** All $K$ slots queried on initial, single-slot
  substitution, and cyclic within-bank permutation `copy`, plus
  descriptive `category` and `same_category`. Report per-slot-position
  accuracy at both `K = 4` (`Slot A..D`) and `K = 8` (`Slot A..H`).
- **Descriptive Semantic Arms (outside validity and decision gates):**
  - `K = 4` (`48` orthogonal banks `500..547`): `category` (init + edit,
    96 each), `find_by_category` (96, 24× each `A..D` + 4×4 confusion),
    `same_category` (init + edit, 48 each).
  - Block D (`32` orthogonal banks `620..651`, `body/place/person/time`):
    `copy` (64) and `category` (64).
  - Report EVERY semantic arm **both overall and on the same frozen
    `T`-correct mask** across all arms, with per-label and per-bank
    coverage, losses on `T` hits, recoveries on `T` misses, and
    both-endpoints-`T`-correct switch retention on edit pairs.

## Seal order, preconditions, primary gates and winner rule

Score full-vocabulary greedy next-token accuracy (lowest ID on ties).
Primary `K = 4` bootstrap uses 200,000 whole-bank draws (`72` banks,
`Generator(PCG64(233))`, `int64`, linear quantiles) at `α = 0.05/2 = 0.025`.

1. **Stage 1 — Pre-patch `T`/`N` text gate (`screen.json`, BEFORE patching):**
   - `T` must clear `init_copy` `lb ≥ 80%`, `sub_target_switch` (BOTH
     initial and substituted target `copy` correct with changed gold)
     `lb ≥ 80%`, `perm_copy` `lb ≥ 80%`, and `T − N lb > 0` on all three.
     Any miss stops for review (`interpretation = "text_miss"`, zero patching).
2. **Stage 2 — Post-patch validity preconditions (any miss → `inconclusive`):**
   - Disjointness and single-token boundary audit verified.
   - Pinned Step 2 `RES-RECON.safetensors` SHA256 exact match (`42a8b17e...`).
   - Bit-exact multi-slot self-patch identity (`N` into `N`) on every batch.
   - `ORACLE-U` clears `init_copy`, `sub_target_switch`, and `perm_copy`
     lower bounds `≥ 80%`.
   - Wrong-donor controls collapse `init_copy` `< 5%` on both primary arms.
3. **Stage 3 — Primary `K = 4` `copy` decision (evaluated separately per
   arm `a ∈ {RES-DIRECT, RES-RECON-FROZEN}` at `α = 0.05/2`):**
   - (i) `init_copy` (all 288 rows): `lb ≥ 80%`, `arm − N lb > 0`, paired
     `arm − ORACLE-U lb > −15.0 pp`.
   - (ii) `sub_target_switch` (72 banks, both endpoints correct with
     changed gold): `lb ≥ 80%`, paired `arm − ORACLE-U lb > −15.0 pp`.
   - (iii) `perm_copy` (all 288 rows, within-bank payload permutation):
     `lb ≥ 80%`, paired `arm − ORACLE-U lb > −15.0 pp`.
   - (iv) **Bank-wide collateral stability (all 3 untouched slots/bank):**
     exact one-sided Clopper-Pearson `97.5%` upper bound on
     `bank_any_flip` (`any(top_after != top_before)` across the 3
     untouched slots) **`< 5.0%`**. Also report `slot_any_flip` (/216)
     and `slot_correct_to_wrong` (/216 and /72 banks) separately.
   - **`PASS`:** At least one primary arm clears (i)–(iv). **Predeclared
     winner rule:** if both pass, select `RES-RECON-FROZEN` only if the
     paired 95% CI lower bound of `RES-RECON-FROZEN − RES-DIRECT` is
     `> 0` on `init_copy`, `sub_target_switch`, or `perm_copy` without
     increasing `bank_any_flip`; otherwise select `RES-DIRECT` (0 params).
   - **`PARTIAL`:** No arm passes, AND at least one arm clears `init_copy ≥ 80%`,
     `sub_target_switch ≥ 70%`, `perm_copy ≥ 70%`, and `bank_any_flip`
     exact upper bound `< 15.0%`.
   - **`FAIL`:** Neither `PASS` nor `PARTIAL`.

## Budget and receipts

One idle offline GB10 worker, **600 s** hard parent deadline, estimated
~150–195 s total. Save `plan.json`, `manifest.json`, `initial.json`,
`screen.json` (sealed pre-patch), all per-batch `.npz`/`.json` archives,
`completed.json`, and `report.json`; recount strictly from disk and
stop for review.
