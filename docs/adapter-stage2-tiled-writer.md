# Stage 2 · Can fixed linear work shapes stabilize individual writes?

Register on `61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88` before implementation or measurement. Preserve the [batched writer comparison](adapter-stage2-batched-writer.md), its live reference, histories and gates. The original bw1 failed and wd1 is a single-case diagnostic. This new candidate can establish a result only on the tested environment and cases.

| Required receipt | Report SHA256 |
| --- | --- |
| bw1 | `fd046054072b37093dccd72179e5730993c438d96d5e1cd0ec7c9a4fdfdb528e` |
| wd1 | `1953d3881d59ecf6122a55d420f6dde6536420f60b6c44e2899d1c8c4a889eb7` |

Re-admit both reports, their linked arrays and bw1 parents. Pin the diagnostic as evidence without importing its observers. Keep the original GB10, Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16 backbone, highest FP32 precision, eval mode, seed 137 and frozen state. Require the registered code digest before inference.

## Candidate

Use one writer path for every count. Retain the two original causal passes, true record count, right padding only to the longest real sequence in the call, offsets, address starts, gathers and frozen parameters. Keep the candidate isolated from the reference.

Run every decoder linear operation in blocks 0–13 on contiguous matrices of exactly **512 token rows**, preserving feature width, dtype, bias and order. Cover Q/K/V, attention output, gate, up and down projections. Flatten the leading dimensions in their existing order, process consecutive tiles with the same linear implementation and full reduction width, then restore shape before the next operation. For the last partial tile, copy real activations into a private zero-initialized scratch matrix and discard unused outputs immediately. Keep full tiles contiguous with the same alignment and strides. Do not mix scratch rows into norm, rotary, attention, gathering or storage. Keep weights and precision flags unchanged. Log actual operation shapes, input strides, alignment, tile counts and unused lanes.

Run the two final FP32 linear maps in **256 gathered-row** tiles using the same scratch rule. Keep mean subtraction, normalization and casting in their original order. This preserves the archived bulk head shape. It also removes a source of small FP32 differences that could survive rounding on other records. Leave tap RMSNorm and SDPA unchanged. If differences remain, locate the first new discrepancy before proposing another variant.

The 512-row choice is an untested starting point. Across the 48 bw1 bulk calls, 25 used widths 25/37 and 23 used 26/38. This yields exactly 13 key and 19 value tiles per decoder linear operation. It adds 6,400 scratch rows per stream across the 48 calls, 2.04% and 1.39% over the existing flattened widths. A 256-row tile would have no bulk tail and roughly twice as many launches. Singles are more expensive per useful row. Include their entire scratch and launch cost. These counts do not predict speed or numerical success.

Avoid padding the writer with dummy records. That conflicts with the original API, gives a standalone write no unique bank size or padded width, and would leave the 16-versus-256 bit differences unresolved. A fixed per-operation shape also avoids introducing a new custom GPU kernel before knowing whether ordinary frozen linear calls suffice. It cannot guarantee identical GPU reductions, lane behavior or attention results.

## Gates and order

1. **Preflight.** Pin the code, plan, parents, model, precision and case before the first forward. Reuse the same GB10 and offline setup. Check synthetic CPU inputs, ordering, rejection, scratch isolation and storage. Cover counts 1, 3, 16, 17, ragged 1/3/7/16 and exact and partial tile boundaries. Verify no scratch lane becomes a model record. Check bystander bits and failure atomicity.
2. **Fixed case first.** On IW1 batch 2 bank 0 slot 8 at 773, require exact candidate key and value bits between a true write and the same row of the candidate bank and bulk call. Require all original numerical limits against archived rows. Save inputs and results. Only a violation of the original numerical limits against an archived row rejects the candidate early. Candidate bit differences count toward the strict result at gate 4. A pass here is only a screen. No trying different tiles after looking. Any interruption or invalid evidence is inconclusive.
3. **Full comparison.** On a successful screen, rerun the registered bw1 comparison for the new candidate only, retaining the live unchanged reference. Keep all 48 original batches, 12,288 keys and values, 6,144 lookups, original tie and gather checks, reverse, ragged, 17-row, bank, single and replacement controls. Require live reference bits equal to the original archive. Require each candidate row and gathered signal against reference to meet relative L2 ≤ 1%, cosine ≥ 0.99995 and max component error divided by max absolute reference component ≤ 2%. Report exact bits separately. Require all selections correct and untied with unchanged tie sets. No averaging, filtering or use of query targets by the writer.
4. **Stronger candidate self-consistency.** Compare raw BF16 bits for the same record and address start wherever co-observed across candidate bulk, single-bank, write, reassembled, reversed, ragged and wide paths. Include all 768 individual writes on the first batches, every timed slot 8, and every row of each timed bank against bulk. Check the extra wide row against a fresh write at the wide bank's start. For replacements require exactly one record encoded, unchanged original key for the unchanged stem, changed value equal to a fresh write, identical bystanders, order, pointers and count. Retain 512 payload bytes per entry. Any bit mismatch in these candidate comparisons fails. Report denominators. Do not generalize singleton coverage to all 12,288 rows.
5. **Cost and evidence.** One exclusive offline GB10 run, one worker, 600 s parent deadline including the screen and packaging, 30 s reserve and original pair budget checks. No change to measured order or warm-ups. Keep all synchronized wall and CUDA times, forward counts, allocated and reserved peaks, scratch sizes and latency samples for full writes, phases, bank, write and replacement. Include all packing, copying, scratch and extra launches. Report performance separately from parity, with a reduction claim only for a scope whose summed paired wall time decreases. Preserve all failures, partial arrays and logs. Verify frozen fingerprints and recount sealed results before review.

If this candidate misses parity, keep the failure and report the first observed mismatch. If hidden boundaries were not captured, propose a separate trace. Any custom fixed-reduction kernel, SDPA change or alternate tile size would be a separate proposal. No automatic fallback.

## SDPA risk and fixed screen evidence

SDPA still processes each call at its longest real sequence. Even when all linear calls have identical matrix dimensions, different attention lengths, kernel choices or lane positions can change results. The screen uses IW1 batch 2, bank 0 (index 1), slot 8 at 773. Use the original order of all 256 records for bulk. Run the bulk, 16-row bank and true single write once each before any measured comparison. Preserve the screen separately. No length changes to force agreement.

| Call | Records | Padded key width | Padded value width |
| --- | ---: | ---: | ---: |
| Bulk | 256 | 25 | 37 |
| Bank | 16 | 24 | 36 |
| Single | 1 | 24 | 36 |

The target itself has widths 24 and 36. Report actual widths and equal versus different lengths for every pair on success or failure. Check all screen outputs against their archived slices using the original numerical limits and require bit equality at slot 8 for all three candidate shapes. Require the full bank to match its bulk slice as well. Inspect the attention output at the padded length first for any discrepancy. Stop early only on a numerical failure. During these same screen calls save the target's consumed prefix at each layer immediately before the attention output projection, its Q/K/V projection outputs, projected attention and layer output. Compare the consumed prefix and gathered token separately, excluding the trailing period and padding. Use the bank versus single as the equal-width control. Differences across bulk and bank also change batch size, so length alone is not isolated. A different attention result with earlier Q/K/V drift cannot identify SDPA as the first cause. These observations are outside the timed arms.

## Pre-run amendment · One pass and separate decisions

This amendment follows a synthetic CPU stress test during implementation,
before any live candidate measurement. Four of 256 singleton keys in
a tiny random model differed from bulk, with key widths 3 versus 5.
The first observed differences in those rows were at the attention
output before its projection. The synthetic 25/37 versus 24/36 rehearsal
passed. Neither result determines the GB10 outcome.

Run this candidate once. Keep the numerical thresholds, tile sizes and inputs unchanged. Report the full gate 3 result (reference,
numerical, retrieval and API controls) and gate 4 exact self-consistency
separately. A full numerical pass with only exact differences remains
a failure of the strict candidate. Record both findings and stop.
If review attributes those residual differences to SDPA padding,
proceed on numerical parity without another bitwise repair iteration.
The observations alone cannot prove padding is causal. If the screen
stops early or evidence is incomplete, full numerical parity is
unestablished. Never convert that outcome into a full-panel pass.

## Final pre-run amendment · Numerical screen

Before live measurement, separate the decision to continue from the
exact-bit finding. This supersedes the earlier exact-bit early stop.
For all 256 bulk rows, all 16 bank rows and the single row, compare
each key and value with its own archived reference. Continue to the
entire paired comparison whenever every relative L2 error is at most
1%, every cosine is at least 0.99995 and every scaled maximum is at
most 2%. An invalid or interrupted screen remains inconclusive.

Report screen bit comparisons separately. Any candidate bit mismatch
in the screen counts as a strict failure even if all later exact
checks pass. Never use a bit-only discrepancy to skip the full
numerical comparison. Keep the one-pass stop rule. No live result
informed either amendment.
