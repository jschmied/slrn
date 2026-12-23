# Stage 2 · V1: Does reader L generalize to held-out value words?

Register on `61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88` before any
implementation, optimization or scoring. One private validity check on
the frozen offline GB10 (`Qwen2.5-1.5B-Instruct`). Stop for review on
every outcome.

## Hypothesis and anti-contamination design

All Stage 2 readout fits (`L` in `stage2_intermediate`, `rf1`, `jr1`,
`pr1`, `wr1`) trained and evaluated on the same shared 512 single-token
words in `slrn/adapter/values.txt`. With 196,608 trainable parameters in
the block-26 linear readout `W` (`1536 × 128`, fixed relative norm
`RATIO = 0.5345966219902039`), high dev accuracy (~82–84% on independent
writes `I`) could reflect either:

1. a general token-identity decoding subspace from layer-14 value
   vectors into Qwen's residual stream, or
2. closed-set memorization of the 512 training targets.

**Fresh initialization and step budget.** Original `L`
(`stage2_intermediate`) trained for **256 steps** from a fresh
`Relative(model, RATIO)` start (first 128 columns of block 15's
`o_proj`, zero prior exposure to any `values.txt` word) on contextual
writes. The subsequent `rf1` independent-writer readout warm-started
from that trained `L` matrix (`322651bc`) for **64 steps**. Because
`L` (`322651bc`) already trained on all 512 words, warm-starting from
it would leak the held-out vocabulary. V1 therefore initializes every
fit fresh from `Relative(model, RATIO)` and trains for **256 steps**
(matching `stage2_intermediate`'s from-scratch 4 × 64-step cosine
schedule, `rate("C", i)`, AdamW `betas=(0.9, 0.999)`, `eps=1e-8`,
`weight_decay=0.01`, no clipping, 32 batches × 8 passes = 256 updates,
32,768 label presentations per fit). Within V1, `CLOSED` uses the
exact same fresh start, schedule, seeds and 256-step horizon as `OPEN`
and serves as the matched closed-set control.

## Value-word split and fresh panels

Split the 512 words in `slrn/adapter/values.txt` deterministically by
shuffling `list(range(512))` with `Random(150)` and sorting each slice:

- **`V_seen` (384 words):** first 384 indices of the shuffled list.
- **`V_unseen` (128 words):** remaining 128 indices.
- **Pinned split digest:** `f7b2312d0de7314e48ee690b03665ea3b4dd892032e6504796ef71a3e90f4bc4`
  (mean character length 4.969 seen vs. 5.055 unseen).

Reconstruct the cumulative 19,792-set exclusion ledger deterministically
through `wr1` and verify it matches `wr1/manifest.json` (`distinct == 19792`,
`union == 16086febfe9c0fd4df42baba149ea7a9a25d73874240376361d9115d37c7471b`).
Draw 512 fresh train backgrounds (`seed 151`) and 512 fresh dev
backgrounds (`seed 152`, index order shuffled once with `Random(153)`),
using `_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))` and
the revision 6 renderer. Require 20,816 distinct unordered key sets
with union digest `87ed6fc752413de8122a5e40ec0eac9a28a68d2380d2e8333adc694a1f0c211e`
and zero train/dev overlap in names, keys, stems, records or questions.
Keep `test` and `confirmation` sealed.

| Split | Backgrounds | Label sampling |
| --- | ---: | --- |
| `train` (`OPEN`) | 512 | All 16 fact slots drawn uniformly from `V_seen` (384 words) using `Random(f"slrn-s2/151/open/{i}")`; zero `V_unseen` tokens in queried or distractor slots. |
| `train` (`CLOSED`) | 512 | Same 512 backgrounds (keys, stems, fillers, query slots, addresses); all 16 slots retain `_draw`'s uniform 512-word labels (`V_seen ∪ V_unseen`). |
| `dev` (shared) | 512 | Per physical quarter (slots `0..3`, `4..7`, `8..11`, `12..15`), assign one queried slot to `V_seen` and one to `V_unseen` (order randomized via `Random(f"slrn-s2/152/dev-labels/{i}")`); unqueried distractors draw uniformly from all 512 words. Gives **4 seen + 4 unseen queries per background** (`2,048` seen + `2,048` unseen), zero empty clusters. |

## Frozen writer, cached layer-14 states and zero-exposure diagnostic

Use pinned offline `Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`),
BF16 SDPA, eval mode, highest FP32 matmul precision, no teacher calls.
Admit only the parents this module reads plus the ledger parent:

| Parent CLI flag | Role | Pinned receipt SHA256 |
| --- | --- | --- |
| `--snapshot` | Pinned 1.5B backbone + tokenizer | `stage0.verify(..., "1.5")` |
| `--screen` | Frozen Stage-1 `COMMON` value head | `9bb58d7b691d3d0c55b7bcc9111672360ac9d233a2c746602d159006138fe43f` |
| `--selection` | Frozen address probes & `COMMON.v_mean` | `6268ade4f7a96add2775978005ac2f521605e05576ec8cbd6be2f11d0b46e902` |
| `--weighted-readout` | `wr1` ledger anchor (19,792 distinct sets) | `84305eccd5d6d5498c891246df255120aeafa45d668a1d55293f35edbdccb5e3` |

Encode independent records in 16-background bulk batches (`256` short
rows per flattened value pass, right padded to the batch max isolated
record length, positions from zero — verified bitwise-identical to
`write_alone` on all 12,288 rows in `bw1`; verify batch-0 parity
against legacy `write_alone` on `dev`). Use the existing batched
pre-value key pass (`256` rows/call) and FP32 dot-product first-maximum
lookup. Store 16 × 128 BF16 keys and values (8,192 bytes/bank).

**Secondary zero-exposure diagnostic (`STOCK`, descriptive only, no gate).**
Because Stage-1 `COMMON.value` was exposed to all 512 words during Stage 1,
reuse the exact cached layer-14 post-layernorm value features (`norm(model)(gather(h, ends))`)
with **zero extra backbone forward passes**, projecting them through
untrained stock `layer14.self_attn.v_proj[:128]` minus each arm's own
training-bank FP64 mean (`mean_stock_open` on `OPEN` train, `mean_stock_closed`
on `CLOSED` train). Train `STOCK-OPEN` and `STOCK-CLOSED` with the exact
same fresh `Relative(model, RATIO)` start, schedule and 256-step budget.
This keeps `STOCK-OPEN` strictly zero-exposure to `V_unseen` in both
writer and readout.

## Fixed thresholds and decision table

Score full-vocabulary next-token top-1 accuracy and natural-log NLL on
the 512 shared dev backgrounds (`4,096` questions: `2,048` `V_seen`,
`2,048` `V_unseen`). Resample all 512 whole dev backgrounds with
replacement (`100,000` shared draws, `default_rng(154)`, int32 indices,
linear quantiles). Primary family is `COMMON` on `V_unseen` (`2,048`
queries), using two one-sided lower bounds at tail `α = 0.05 / 2`:

1. **Validity preconditions (failure → `inconclusive`):**
   - `100%` exact untied slot lookup on train (`OPEN` and `CLOSED`) and dev.
   - Exact zero-bypass on `L` for all four fitted matrices.
   - Batch-0 dev value parity between flattened bulk pass and legacy `write_alone`.
   - Shuffled-value substitution (values rolled by 1 slot, keys fixed) collapses both `COMMON-OPEN` and `COMMON-CLOSED` clean accuracy below `2.0%` on dev.
   - Control competence: `COMMON-CLOSED` clears `≥ 70.0%` full-vocabulary top-1 on `V_unseen`.
2. **Primary decision on `COMMON` (`V_unseen`):**
   - **`PASS` (general latent decoder):** `Acc(OPEN, V_unseen)` lower bound **≥ 60.0%** AND `Δ_unseen = Acc(OPEN, V_unseen) − Acc(CLOSED, V_unseen)` lower bound **> −10.0 pp**.
   - **`PARTIAL` (closed-set bias):** `Acc(OPEN, V_unseen)` lower bound **≥ 30.0%**, but misses a `PASS` bound.
   - **`FAIL` (closed-set memorizer):** `Acc(OPEN, V_unseen)` lower bound **< 30.0%** → **stop scaling the `L` linear readout and report** (any pivot, e.g., V3 or mid-layer injection, is chosen after review with the user, not automatically).
3. **Descriptive diagnostics (outside the primary family):**
   - Difference-in-Differences `DiD = [Acc(OPEN, V_unseen) − Acc(OPEN, V_seen)] − [Acc(CLOSED, V_unseen) − Acc(CLOSED, V_seen)]`.
   - Full-vocabulary NLL on `V_seen` and `V_unseen`.
   - Closed-set attraction: fraction of `V_unseen` errors whose top-1 prediction lies in `V_seen` (comparing `OPEN` vs. `CLOSED`).
   - Per-quarter breakdown (`quarter1..quarter4`).
   - `STOCK-OPEN` vs. `STOCK-CLOSED` on `V_seen` and `V_unseen` (flags Stage-1 `COMMON.value` leakage if `COMMON-OPEN` passes while `STOCK-OPEN` falls below 30%).

## Budget and receipts

One idle offline GB10 worker, **600 s** parent deadline including
packaging, ≥ 1 GiB free disk. Estimated ~200–250 s total (model staging
~60 s, shared bulk feature caching ~65 s, 4 × 256-step fits ~55 s, dev +
shuffled evaluation and recount ~35 s). Enforce per-phase budget reserves
and retain partial receipts on interruption. Verify all saved arrays by
recount before handoff and stop for review.
