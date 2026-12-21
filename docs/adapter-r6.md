# SLRN-Adapter revision 6 · complete the same two-field key

**Decision.** Keep the revision 5 result `stop_simplify`. For the new stage 0, change only how the query is asked. Present the exact record stem immediately before the answer. Keep the facts, distractors, gap, two loads and both 80% thresholds. This amends sections 6.3, 6.6 and 11 of design revision 5. The [stage 0 protocol](adapter-stage0.md) still governs the scoring, wiring, model pins and stopping rules. No training.

## 1. Why change the query

Both frozen Qwen references missed both floors at both loads. For the 1.5B fallback the recorded answers show the following pattern. Each quarter has 1,024 original answers in write order, oldest first. Each strict trial requires both the original and the replacement on the changed key.

| N | Original / 4,096 | Strict / 512 | Hits by quarter | Strict when target first | Strict when same-relation foil first |
|---|---:|---:|---|---:|---:|
| 16 | 3,078 | 345 | 971 / 879 / 698 / 530 | 242/265 | 103/247 |
| 32 | 2,957 | 335 | 945 / 830 / 657 / 525 | 241/272 | 94/240 |

Of 1,018 and 1,139 incorrect original answers, 685 and 806 uniquely matched the fact with the right relation and the wrong name. In 647 and 753 of those cases that fact came earlier. Only 5 and 8 wrong answers were absent from the history. Values that appeared more than once were counted separately. These are associations. Relative order and absolute write position covary.

Each key needs both fields. With either field alone two records remain eligible, usually with distinct labels. Removing either foil would allow a shortcut. Shrinking the answer set misses the dominant error on 1.5B. The change removes the need to translate a question into a record stem while retaining the two-field lookup.

## 2. One fixed renderer

Keep the revision 5 system message, user header, writes, interleaved filler and 512-token gap byte-for-byte. Replace the user question and assistant prefill together. For a queried name `Gaha Jaki` and relation `desk`, the exact pieces are shown below. Leading spaces inside the strings count.

| Piece | Text |
|---|---|
| Existing fact, illustrative value | `" The desk code for Gaha Jaki is apple."` |
| User text immediately after gap | `" Which code word completes the following record?"` |
| Assistant continuation, no end marker | `"Answer: The desk code for Gaha Jaki is"` |
| Scored next token, withheld from input | `" apple"` |

Build the assistant text from the literal `Answer:` and the same function that formats the fact stem `" The {relation} code for {name} is"`. Derive the stem only from the public pair. The query contains neither a row number nor a value hint. It names the pair once. The edited history changes only the single write value ID. No queries share answer tokens or attend one another.

Before scoring, verify on every fully templated example that the stem IDs immediately preceding the fact value and the answer are identical, including whitespace. Require the exact leading-space label ID in both contexts, a unique complete key, identical question IDs and positions across variants, a one-ID edit, no truncation and the same write/gap IDs as revision 5. Reject boundary drift. Record a new rendered digest and token budget before any GPU submission. Keep the old digest as provenance only.

## 3. Decision and diagnostics

1. Reuse the locked revision 5 **dev draws** (512 histories per cell, N = 16 and 32, G = 512). Pair by history and queried key across renderers. Preserve the eight questions, two per age quarter, 128 edits per quarter, order, foils and independently drawn 512-way labels. Keep the same model and tokenizer pins. No test or confirmation look.
2. Predeclare this one template. Evaluate 0.5B first. Only a completed miss under the new renderer can admit 1.5B. Require at least 3,277/4,096 original restricted hits **and** 410/512 strict switches in **each** cell on the same candidate. No pooling, partial credit or selection by quartile. Keep all adverse receipts and the existing interruption and wiring rules. If both miss, stop. Do not start training or search templates on these draws.
3. Report both score spaces, NLL, collateral flips and paired gains and losses. Break out earlier-foil and later-foil results **within each write quarter**, with denominators. Count unique same-relation, same-name and other wrong bindings separately from ambiguous and absent values. The hypothesis predicts fewer earlier-foil errors and more strict switches when that foil precedes the target. Failure of those diagnostics leaves the proposed mechanism unsupported even if the absolute gate passes.
## 4. Interpretation

Label any pass **exact-stem completion on development data**. The
full-context reference measures exact-match lookup. Repeating the stem
allows induction-style copying, where the model matches the identical
token sequence and copies the next token. Treat this as a ceiling for
this task. The two foils still require matching both fields.

A future adapter's read key also sees the same stem that its write key
saw before the value. This makes matching easier than in revision 5.
The contextual vectors can still differ because the write includes the
value and the two segments have different preceding context. Give the
reference and all adapter and control arms identical revision 6 suffixes
and positions. A pass cannot establish paraphrase robustness, causal order
effects, memory transfer or KV savings. Keep the [revision 5 natural
questions](adapter-stage0-r5-results.md) as a separate baseline.

## 5. Locked inputs, cost and execution

Both pinned tokenizers produced the same revision 6 rendered digest,
`c5e7691ff4e83500d204b7154fb019685ce34548ff4ba9e43a4fadc0bafb8cc0`.
The digest over the ordered draws, original and edited write IDs, write
indices and gap IDs is
`f0248b97639c6aac9407e59b44201682407503bc7717bce174081f06140658d3`
for both revisions. The renderer rejects a mismatch before scoring.
All 8,192 distinct question slots grew by four tokens each, in both
variants. The longest isolated inputs are 807 and 1,050 tokens.

| Load | Histories | Positions for original and edited | Scored answers |
|---|---:|---:|---:|
| 16 | 512 | 989,936 | 8,192 |
| 32 | 512 | 1,236,644 | 8,192 |

Per candidate, 2,226,580 positions. On a pass add 1,078 probe positions
including partial layers and three 24-token suffix backwards. Extrapolating
revision 5 scoring rates gives about 59 seconds for 0.5B and 153 seconds
for a conditional 1.5B, excluding setup and probes. These are estimates.
Reuse verified local snapshots. A cold download would take 995,137,433
bytes for the primary and 3,094,506,754 bytes for the fallback.

Follow the [queue commands](adapter-stage0.md#commands-and-receipts)
under a fresh revision 6 output root. Check the plan for
`r6-exact-stem` and both digests before GPU execution. Keep the combined
78-minute cap. A revision 5 primary miss cannot admit revision 6 fallback.
Require a completed revision 6 primary decision of `try_1.5` and its paired
evidence. Preserve both revisions' receipts. Stop on inconclusive checks.
