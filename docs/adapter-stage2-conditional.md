# Stage 2 · Can the frozen decoder follow a selector in text?

Registered on `0b5157c891891b0dfbe702853afe7dc3f7e57680` before drawing
the new panels. The [equality screen](adapter-stage2-format.md) stopped
without a winner. Preserve that result and leave its depth study paused.
This is a new, explicit training-fixture screen. Stop for review whatever
the result. No prompt search, threshold fitting or historical rescoring.

## Question and limits

A selector names the red or blue record. Predict the code in that record
with one native next-token prediction. Both candidate records are always
present. Independently changing the unselected code leaves the target
unchanged. Changing the selected code changes the target. Switching the
selector changes the target precisely when the two codes differ.

Within each background use all eight assignments in lexicographic
order (selector, red, blue), each bit 0 then 1 with blue varying fastest.
Selector 0 means red, 1 means blue. Payload bit 0 means u and 1 means v.
The gold sequence is u u v v u v u v. Neither the list of candidates
nor an externally selected record is supplied as a hint. A predictor
blind to any one field can get at most six of eight correct. Without
the selector, each differing pair has two opposite targets. Without one
payload, its value is unknown whenever selected. Equal payloads guard
against inferring the other code by elimination.

This tests conditional use of visible facts. It cannot establish
autonomous addressing or a working latent interface. No reader,
patch, probe, teacher, learning or depth sweep here. A later latent
experiment would need three independent sources, the same three reads
in every condition and an internal choice by the frozen decoder.

## Lineage and draw

Require the #83 report SHA256
`37c0347325e03cd678587f9ed010817799a33b4ebaa8ea6209e27dc80093b481`,
the original screen miss, no validation, its selection, all linked
artifacts and #82 parents. Keep the #83 BF16 evaluation model
Qwen/Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, tokenizer, libraries and
GB10 configuration. Check the frozen parameter fingerprint against #83.

Reconstruct the #83 key ledger through training index 7823 inclusive,
including its unscored panel. Require 11,504 distinct unordered sets,
sorted digest
`1806621930cb2e3e9c414db33200f16197dd7f5b18a8ec89c7b812f842771123`.
Use `sample("train", i)` with i = 7824–7951 for screen and 7952–8079
for validation. Check the 11,760-set union before scoring. Individual
keys may recur. Stop on any set collision. Prepare both sets of IDs
up front. Score validation only after a sealed screen pass. No new
development, test or confirmation data.

For each i, seed Python Random with `slrn-s2/102/conditional/{i}`
using the decimal index. Choose uniformly from lexicographically
ordered ascending triples of the 16 write slots in three different
name/relation rectangles. In the same stream sample u,v without
replacement from ascending indices of the 512 code words, excluding
all original history labels and the two aliases red and blue.

Use roles S (selector), R (red), B (blue). The ordered list of layouts
is SRB, SBR, RBS, BRS. Assign roles to the three ascending write slots
by layout i mod 4. Present the three records by layout floor(i/4) mod 4.
Each of the 16 combinations occurs eight times per panel. Keep all keys,
positions and order fixed across the eight assignments. Other history
records are absent. Start positions equal the original write length plus
the 512-token gap. Each prompt is an independent causal row with fresh
state. Use right padding with token 0 to a single global width and
score the last real token. Seal ordered IDs, roles, positions, labels,
layouts, masks and digests before scoring.

## One fixed prompt

Use LF separators, no trailing LF and the pinned chat template with
the assistant message continued. Replace each line placeholder with
one record in presentation order.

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

Each line is its literal prefix (`Selector:`, `red:` or `blue:`),
the public `stem(name, relation)` including its leading space, one
space, the word and a period. The selector word is red or blue.
Check token boundaries including both possible space-prefixed answer
tokens on every row. Each single edit must change exactly its own
one token. No examples, demonstrations or extra turns.

## Scores and gates

Save index, candidate IDs, gold, full argmax, forced argmax over u,v,
both candidate logits, u minus v margin and full-vocabulary NLL per
assignment. Lowest token ID wins ties. Report ties, other tokens,
mean NLL and full and forced counts overall, by selector, by equal
versus differing payloads and by layout. Strict requires all eight
correct on a background. For each of the following undirected edges
count predictions changed and both endpoints correct separately for
full and forced.

| Edited field | Edges per panel | Expected change |
| --- | ---: | --- |
| Selector with differing codes | 256 | Yes |
| Selector with equal codes | 256 | No |
| Selected payload | 512 | Yes |
| Unused payload | 512 | No |

Report unchanged counts too. An invariant wrong answer earns no
both-correct credit. Apply every gate separately to each panel.

- At least 922/1024 correct for both full and forced predictions.
- At least 436/512 full correct for each selector and at least 436/512
  full correct on differing payloads.
- At least 77/128 strict full backgrounds.

Seal the first result and its array hashes before any validation.
If it passes, score the second panel once under the identical rule.
No pooling, fallback, model changes or automatic next stage. Treat
these as engineering gates, with no population confidence claim.

## Cost and receipts

One offline GB10 worker. Estimate 45–150 seconds based on the 46.36 s
format run. Hard cap 600 seconds including setup and output. Use batches
of 16 backgrounds with two consecutive forwards of 64 rows per batch.
For preflight run training indices 0–15 twice, synchronized, require
identical finite results and discard those predictions. Require
1.25 × (8 × combined preflight seconds + 30 s) to fit in the remaining
time. This budgets both panels. Preserve partial evidence on failure.

Return plan, source and protocol hashes, input manifest, preflight,
batch arrays, selection, progress, peak memory, completion or interruption,
report, stdout, stderr and exit status. Check frozen weights before and
after and recount from stored arrays. Require an independent review.
