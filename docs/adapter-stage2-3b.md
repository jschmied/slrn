# Stage 2 · One frozen 3B text baseline for conditional lookup

Registered on `0207e26dd5ec6a0b0778d890b8ea198598219172` before drawing
either panel or scoring 3B. The [final 1.5B screen](adapter-stage2-completion.md)
ended that line. This separate pilot asks whether a frozen 3B decoder
can return the selected code when all three records are visible.
No training, reader, learned bridge, teacher calls, depth intervention,
1.5B rescoring, model sweep or automatic 7B run.

## One fixed prompt

Use the original [#84 conditional lookup](adapter-stage2-conditional.md)
ending at `Answer:`. It leaves the entire answer to the decoder and
preserves the first version of the task. The extra completion cue in
#85 still yielded 1,009 color answers in 1,024 rows. The two screens
used different backgrounds and cannot establish a causal prefix effect.
Never score the second wording on 3B in this pilot. New backgrounds
also preclude a paired claim about scaling.

Continue the assistant message with no trailing space or LF. Keep LF
separators and the three original record lines in presentation order.

```text
<|im_start|>system
Follow the selector. Answer with only the code word of the selected record.<|im_end|>
<|im_start|>user
{first}
{second}
{third}
What is the code word of the record named by the selector?<|im_end|>
<|im_start|>assistant
Answer:
```

## Model and lineage

Use the [publisher snapshot](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)
of Qwen/Qwen2.5-3B-Instruct at
`aa8e72537993ba99e69dfaafa59ed015b17504d1`. Verify every listed
size and SHA256 before loading. Restrict the offline loader to these
six files. Verify the pinned index names exactly the two shards.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `config.json` | 661 | `eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b` |
| `model-00001-of-00002.safetensors` | 3968658944 | `67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2` |
| `model-00002-of-00002.safetensors` | 2203268048 | `a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d` |
| `model.safetensors.index.json` | 35581 | `bc8aaa0c87d4335177e01c765f1de0db81661c67c1a72fbfb0d521b09f5ddc56` |
| `tokenizer.json` | 7031645 | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `tokenizer_config.json` | 7305 | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |

Keep the #85 libraries, GB10, BF16, SDPA and evaluation mode. Verify
36 blocks, hidden width 2048, 16 attention heads, two KV heads and
tied embeddings. Check the frozen 3B parameter fingerprint before and
after this run. The old 1.5B fingerprint, readers and layer choices
have no qualification on this backbone.

Verify #85 report SHA256
`e6f95f98024fad13c72493a2e49d916067f148b123d4dc94d5027437df0b3cba`,
its eight batches, sealed miss, absence of validation scores, completion
and linked upstream receipts. Reconstruct the prior ledger through
index 8335 including every reserved panel. Require 12,016 distinct
unordered key sets and sorted digest
`f26cc8ad69a5c1d9aee07bfff8ba1bf8adcdad9dd05e5421b2d7c06d8dde6b1e`.

## Fresh training inputs

Use `sample("train", i)` with i = 8336–8463 for the screen and
8464–8591 for validation. Check the 12,272-set union before scoring.
Stop on collision. Prepare and hash both panels up front. Keep all
development, test and confirmation pools closed.

Use #84 roles, independent code assignments and the same per-index
stream `slrn-s2/102/conditional/{i}`. Assign three slots from distinct
rectangles and sample two different payloads u,v excluding original
labels and both aliases. S is the selector, R red and B blue. Use
SRB, SBR, RBS, BRS by i mod 4 for write order and floor(i/4) mod 4
for presentation. Each combination occurs eight times per panel.
Keep all eight assignments together in binary selector, red, blue
order with blue varying fastest. Gold is u u v v u v u v.

Check the pinned chat template, all 512 value IDs and space-prefixed
red and blue IDs 2518 and 6303. Check both space-prefixed candidate
answers append exactly their single code token on every row. Each
single edit changes only the designated token. Use independent causal
rows without previous cache, offset by original write length plus the
512-token gap. Right-pad with ID 0 to a single global width. Predict
once at the last real token. The decoder sees no external selection.

## Gates and stop rule

Retain #84 scoring, including lowest-ID ties. Store full argmax,
forced two-code argmax, both candidate logits, margin, gold, index,
candidate IDs and full NLL. For each panel require all six gates.

- At least 922/1024 hits for each of full and forced predictions.
- At least 436/512 full hits for red selectors, 436/512 for blue
  selectors and 436/512 on differing codes.
- At least 77/128 backgrounds with all eight full predictions correct.

Use #85 diagnostics overall, by presentation and by write/presentation
combination. Report matching and opposite colors, candidate and other
outputs, and both-correct, changed and unchanged counts for selector
flips on differing and equal codes, selected edits and unused edits.
Diagnostics cannot change the decision.

Seal the screen result and array hashes before any validation. Only
a pass admits one validation panel with identical gates. Never pool.
Stop on either miss. Stop for review even on two passes. A pass only
opens a separate review of 3B single-fact retrieval, explicit BF16 KV
and reader alignment. It cannot establish latent composition.

## Budget and receipts

One offline GB10 worker. Estimate 45–180 s from the 25–27 s single-panel
1.5B runs, larger weights and up to two panels. Enforce a 600 s hard
wall including setup and output. Use batches of 16 backgrounds with
two consecutive forwards of 64 rows. Preflight twice on training
indices 0–15 only. Require synchronized, identical finite predictions
and discard those scores. Require 1.25 × (8 × combined preflight
seconds + 30 s) to fit in the remaining time. Preserve partial evidence
on any interruption.

Return source, protocol and model pins, plan, ordered input manifest,
preflight, all scored arrays, selection, progress, peak memory,
completion or interruption, report, stdout, stderr and exit status.
Verify checksums and recount from arrays independently.
