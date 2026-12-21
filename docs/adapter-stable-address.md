# Stage 1 · frozen shared addresses for exact stems

The [write-order experiment](adapter-write-order.md) identified overwrite
in the delta scan. Ridge and the centered control each missed the collateral
limit. For the centered control, an edit sharing neither field still flipped
96, 81 and 70 later targets out of 1,576 on GADD, GDELTA and COMMON.
The change outside the edited row was larger than the edited contribution
in 95, 78 and 69 of these cases. Both addresses and values can change
after an edit. This experiment fixes the write addresses across assignments
and keeps the original contextual values.

## Protocol fixed before the GB10 run

Use the original screen environment and frozen 1.5B snapshot. Keep all
four prior directories intact and choose fresh output. No fitting, split
selection, confirmation or test access. Reproduce the prior receipt chain
through `f052861` with identical integer fields, including all top IDs, and
absolute drift ≤1e−5 on floating fields.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.stable_address --snapshot "$LARGE" --screen "$RUN2/screen" --selection "$RUN2/selection" --interference "$RUN2/interference" --write-order "$RUN2/write-order" --out "$RUN2/stable-address"
```

For each of 512 histories use **all 16 records**. Construct each writing
sequence by appending its exact pre-value tokens to the public 15-token
revision 6 wrapper. Verify the cues against the renderer, reject duplicate
stems and require identical inputs and positions for original, edited
and deranged assignments. The batch writer knows the history length.
Positions begin at the history end plus the G512 offset. The writer
receives only those positions and sequences, with no answer tokens,
queried subset, slot targets or actual questions. Verify alignment with
the real suffixes after constructing the complete writing plan.

Encode every writing sequence independently through layer 14, apply the
frozen normalization and saved unit query projection to its delimiter, and
stack the addresses C in record order. Independently regenerate the first
batch with histories reversed. Encode the eight real suffixes separately
as before. Never substitute a row of C for a suffix query q. Keep the
original causal prefix computation for U, the projected V rows centered
using the saved all-write mean μ. Recompute U for every assignment.

- **Primary shared ridge** solves (CCᵀ + λI)B = U by Cholesky with
  λ = 1/16 and writes S = (1 + λ)CᵀB.
- **Shared additive control** writes S = CᵀU.

Both use a 128 × 128 FP32 matrix, 64 KiB per history. Only S reaches
the isolated read qS. Add μ before scoring with the corresponding frozen
direct V decoder. Keep resets, predecessor, causal, zero-state and adjacent
whole-state donor controls. Verify the centered matrix product before
the FP32 offset against FP64 explicit coefficients for each assignment
and donor, and rebuild ridge with reversed rows. Require relative
Frobenius errors ≤1e−5 with denominator floor 1e−8. Record Gram spectra,
matched cosine, both foil margins and effective coefficients. The same
C and q imply identical coefficients across original, edited and deranged
assignments. Retain the prior per-row drift analysis.

## Crossed audit

Run this audit only after the actual predictions. For the old contextual
ridge and centered routes let a and b denote original and edited coefficients
and U and V the corresponding centered value arrays. Compare each crossed
read aV and bU plus μ to the recorded endpoints aU and bV. Score explicit
FP64 expansions rounded to FP32 before the same decoder. These variants
mix assignments and cannot enter any pass decision.

For each crossed variant, report agreement with original only, edited only,
both or neither, and the number of differing endpoints. Split the 3,584
unedited questions into same name (252), same relation (225), neither
with target before the edit (1,531), and neither after it (1,576).
From the original endpoint, save per-row norms, the edited contribution
norm, remaining sum norm, their inner product and total norm. Verify the
squared-norm identity. These comparisons measure sensitivity to one
changed input at a time. Interactions and cancellation are possible.

## Gates and interpretation

Keep the previous seed-65 10,000 resamples of 256 donor pairs, two-sided
95% percentile limits and all three heads. Recompute masked denominators
on every draw. Score original and reassigned accuracy over 4,096,
wrong-original on 4,088 changed labels, strict over 512 edited questions
requiring both answers correct, and collateral over the remaining 3,584.

Require suffix and relevant donor/zero upper limits ≤1%. Stop for control
review if any fail. Per head require original gains over donor, zero and
wrong-original and reassigned accuracy each ≥0.20 lower, strict ≥0.30 lower,
collateral ≤0.05 upper and paired gain over the **original fixed additive**
anchor ≥0.20 lower. Report paired accuracy contrasts with contextual ridge,
centered and direct V, and shared ridge versus shared additive.

Only a clean pass on all three shared ridge heads warrants a separate
64 KiB proposal. Otherwise record mixed or neither. Always stop for review.
This diagnostic exploits the exact repeated stem and a second lower pass.
It cannot establish paraphrase transfer, streaming performance, language
model accuracy or KV savings. The original model gate remains in force.

## Price and receipts

Allow **1.5–3 minutes on an idle GB10**, 100 MB compact outputs and a
480 s deadline including planning and worker startup after parent imports.
The prior run took 56.46 s. The additional 8,192 stem encodings use
197,202 useful positions, 206,848 padded, plus 6,176 useful for the
first-batch check. Combined work is 698,478 useful and 718,528 padded
before the two checks of 7,298 and 6,176. Storing C adds 4 MiB to the
156 MiB development feature cache. Prior replay still uses the large
controls temporarily. No upper layers or vocabulary logits.

Expect rc 0, printed `stop_for_review` and SHA-256 of `report.json`,
with no `interrupted.json`. Preserve stdout, stderr, `progress.jsonl`,
`worker-stack.log` and any failed outputs.

- Verify `plan.json` pins `9bb58d7b…`, `6268ade4…`, `7b758894…`,
  `26a03bb5…`, previous scores `25befd07…`, writer digest `ea5e20d1…`,
  sources, libraries, heads and manifests. Verify the plan, completed
  and score hashes, staging, elapsed time and peak memory.
- Expect `updates=0`, `questions=4096`, `changed=4088`, `cache_bytes=163577856`,
  `address_bytes=4194304`, `audit_positions=7298` and the extra counts in
  `writer`. Require true `frozen`, `controls_checked`, `label_invariant`,
  `address_invariant`, `anchor_reproduced`, `interference_reproduced`
  and `order_reproduced`. Inspect the three drift maps.
- Recount `scores.npz` with `allow_pickle=False` via
  `slrn.adapter.stable_address.metrics.summarize(dict(archive))`. Compare
  every returned field against the report. Inspect `write_order`,
  `geometry`, `routes` (slots, probes, slices, errors and gaps),
  `crossed`, `clean`, `passes` in GADD / GDELTA / COMMON order,
  `interpretation` and `decision`.
