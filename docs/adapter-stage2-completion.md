# Stage 2 · Final explicit code completion screen on frozen 1.5B

Registered on `9de197122ecaedd15f8e570270fbeb7456fd0ed6` before drawing
either panel. The [conditional lookup](adapter-stage2-conditional.md)
missed all six gates. Its full answer was a color 955 times in 1,024
rows. Even forced choices missed 106 of 512 differing-code questions.
The new hypothesis is that explicitly beginning a code completion
helps the decoder produce the selected code. Reducing color answers
alone cannot qualify. Keep the #84 miss visible. The new backgrounds
preclude a paired estimate of the effect of wording.

## Single intervention

Keep the #84 system and user messages byte-identical for a given input.
Change only the assistant prefix. Use the same pinned chat template,
LF line endings, no trailing space or LF, and continue the last message.

```text
<|im_start|>system
Follow the selector. Answer with only the code word of the selected record.<|im_end|>
<|im_start|>user
{first}
{second}
{third}
What is the code word of the record named by the selector?<|im_end|>
<|im_start|>assistant
Answer: The selected record's code word is
```

Use the exact three lines, roles and layouts defined in #84. Require
the old prompt IDs followed by the fixed suffix IDs to match the
new template on every row. Verify both space-prefixed code continuations
add exactly their single original token. Assert the space-prefixed red
and blue IDs are 2518 and 6303 and neither is a candidate. Verify every
single-bit edit changes exactly the designated token. No examples,
alternative render, old-panel rescoring or threshold adjustment.

## Lineage and inputs

Verify #84 report SHA256
`dd92a605505d217ac3972bfc222f40b716723e942bb6bab2f74f9e807efa0508`,
its sealed miss, eight screen batches, absence of validation scores,
completion and upstream receipts. Reuse its exact tokenizer, GB10
configuration, libraries and frozen BF16 Qwen/Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Check the recorded
parameter fingerprint before and after scoring.

Reconstruct all 11,760 distinct prior unordered key sets including the
reserved #84 panel through index 8079. Require sorted digest
`4eeaf4a20a321157fd507b1c5e225f404104ec05a53a084333329c2329d71284`.
Use `sample("train", i)` with i = 8080–8207 then 8208–8335. Require
12,016 distinct sets before scoring. Stop on collision. Generate and
hash all ordered prompt IDs and metadata up front. Only a sealed first
pass admits scores on panel 2. Keep development, test and confirmation
pools closed.

Reuse the #84 stream `slrn-s2/102/conditional/{i}` with the absolute
index, role assignment from distinct rectangles and independent u,v
codes sampled without replacement excluding original labels and aliases.
Use SRB, SBR, RBS, BRS by i mod 4 for write order and floor(i/4) mod 4
for presentation. Each combination occurs eight times per panel.
Keep all eight assignments together in binary selector, red, blue order
with blue varying fastest. Gold is u u v v u v u v. Preserve original
write length plus the 512-token gap as the position offset. Right-pad
with ID 0 to global width, use isolated causal rows without prior cache
and predict once at the last real token. No reader, patch, updates,
teacher calls or externally chosen record.

## Decision and diagnostics

Use #84 full-vocabulary and forced two-code argmax with lowest ID on
ties. Record both predictions, both logits, margin, gold, index,
candidate IDs and full NLL. Apply the same six gates separately to
each panel of 128 backgrounds.

- At least 922/1024 hits for each of full and forced predictions.
- At least 436/512 full hits for red selectors, 436/512 for blue
  selectors and 436/512 for differing payloads.
- At least 77/128 backgrounds with all eight full predictions correct.

Preserve the #84 metrics including full and forced changed, unchanged
and both-correct counts for selector flips on differing and equal
codes, selected edits and unused edits. Report these and full-output
color counts overall, by each write/presentation combination and by
presentation order. Count red, blue, matching and opposite aliases,
candidate tokens and remaining tokens. Keep diagnostic counts out
of the gates.

Seal the first result and its file hashes before validation. Evaluate
the reserved panel once only on pass. Never pool panels. Either miss
ends this 1.5B explicit two-fact screening line. Stop for review even
if both pass. No automatic depth or model change.

## Cost and receipts

One offline GB10 worker, estimated 30–90 s based on the 24.72 s #84
screen. Hard cap 600 s including setup and output. Use batches of 16
backgrounds in two forwards of 64 rows. Preflight twice on training
indices 0–15 with synchronization and identical finite results. Discard
those scores. Require 1.25 × (8 × combined preflight seconds + 30 s)
to fit the remaining time. Preserve partial evidence on interruption.

Return source, protocol and input hashes, plan, manifest, preflight,
arrays, selection, progress, peak memory, completion or interruption,
report, stdout, stderr and exit status. Recount from saved arrays and
submit for independent review.
