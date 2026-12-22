# Stage 2 · Validate the explicit equality task before testing depth

**Proposed registration before generation.** The base after #82 is
`761f0d4689a5c65e815e72b0ab9768dceba947ee`. Two separate decisions
follow. Run the training-fixture format screen first. Stop for review.
E1 is conditional on a successful screen and a separate launch.

## Why keep equality

The [block 26 pilot](adapter-stage2-composition.md) stopped at 377/512
explicit hits. All 135 errors were false No answers. In every quartet,
the lower matching Yes-minus-No margin exceeded the higher mismatching
margin. The pooled ranges overlapped. This suggests checking the response
format. Preserve the original outcome and its cutoff. No fitting a logit
offset, changing tie rules or using other quartet members at inference.

Equality gives an exact intervention on each input. A question asking
which of two records has a known code can often be solved from one
record by elimination. A chained lookup adds a second addressing problem.
Defer both while measuring whether the frozen decoder can compare values.

## Common contract

Verify #82 report SHA256
`9884d26805488e37ec8bcf4735c141ee7f6c604bb3f9b02aecffb5b3ede1f3e7`,
its plan, completion, eight reference batches, miss on explicit alone,
absence of comparison outputs and linked receipts. Keep that run separate.
Use its exact model files, tokenizer and libraries. Freeze BF16
Qwen/Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Evaluation mode, no weight
updates, teacher calls, learned probes, bridge, external comparator or
retrieval. Only the two designated records appear in the comparison.
No historical rescoring. Leave test and confirmation pools sealed.

Rebuild the prior key sets through seed 96 and check all 11,248 against
the sorted digest
`4e52aacaca9a0d9dd7a2bea11bea77a67fc91784df057ce46770a9a0bdbc3ae5`.
Reject any repeated or previously used unordered key set. Stop on a
collision. Individual keys may recur. Use the #82 roles function with
the specified index and history. Keep two queried keys in different
rectangles and the same label assignment u, v, neutral A, neutral B.
Use the same four assignments uu, uv, vu, vv in A,B order. Balance
write and cue order as in #82, 32 backgrounds per combination per
128. Keep fillers, positions, public stems and the 512-position jump.
Use separate causal rows, no prior KV cache, identical shapes for
matched interventions and no cross-row attention.

## F · Select a format on training fixtures only

Use two disjoint panels of 128 backgrounds each. For panel 1 use
`sample("train", i)` with i = 7568 through 7695. For panel 2 use i =
7696 through 7823. These follow the 7,568 earlier training histories.
Pass the original i to roles and order assignment. Keep ascending i,
with all four variants together. Verify the 11,504-set union. Seal the
second panel's scores until selection. Do not generate any E1 rows here.

Use exactly six renders on panel 1. Y0 reproduces the #82 explicit
prompt on new training fixtures. R reverses the requested relation so
the correct answers switch. S replaces the two labels with direct
descriptions of equality. Each family has one plain and one demonstrated
form. The table order resolves exact selection ties.

| Form | Question | Equal token | Unequal token | Examples |
| --- | --- | --- | --- | --- |
| Y0 | same | Yes | No | none |
| S0 | same | Same | Different | none |
| R0 | different | No | Yes | none |
| Y4 | same | Yes | No | four |
| S4 | same | Same | Different | four |
| R4 | different | No | Yes | four |

Continue the final assistant message with the pinned chat template.
These are the exact Y strings with LF line breaks and no trailing LF.

```text
<|im_start|>system
Decide whether the two records have the same code word. Answer with Yes or No only.<|im_end|>
<|im_start|>user
First record:{X}{U}
Second record:{Y}{V}
Do the two records have the same code word?<|im_end|>
<|im_start|>assistant
Answer:
```

X and Y are the two public stems in presentation order. U and V are the
respective space-prefixed code words. For R replace both occurrences of
`the same code word` with `different code words`. Keep the Yes or No
instruction. For S replace only `Yes or No` with `Same or Different`.
For each four-example render insert the following lines immediately
before First record, followed by two LF characters after the last label.
Substitute the equal token for E and the unequal token for D.

```text
Examples:
alpha, alpha -> {E}
alpha, beta -> {D}
beta, alpha -> {D}
beta, beta -> {E}
```

The two example words are outside the 512 code words. Verify exact
chat-template text, positions, stem and code boundaries, and next-token
continuations. Space-prefixed Yes, No, Same and Different must be IDs
7414, 2308, 25739 and 33396. Tokenization only on 16 existing training
fixtures × four assignments × six forms verified all boundaries. These
384 prompts received no model scores. Repeat checks on every actual row.

### Scoring and selection

Predict once at the final colon. Use lowest token ID on ties for both
full-vocabulary and forced two-label argmax. For every form save both
predictions, both label logits, gold, full-vocabulary NLL and the margin
m = logit(equal token) − logit(unequal token). This sign reverses on R.
Report full and forced hits, ties, confusion tables including other
tokens, per-class recall, NLL, up to four correct per quartet, all-four
strict hits, each one-edit edge with both answers correct, and interaction
I = (m_uu + m_vv − m_uv − m_vu) / 2. Show write and cue order splits.
Report the fraction of cases with both Y and R correct and the fraction
whose raw Yes/No choice flips, separately for 0 and 4 examples. Report
paired changes from adding examples within each family. These diagnostics
cannot override the selection rule.

A format qualifies on a panel when all of the following hold.

- At least 461/512 (90%) correct for both full and forced predictions.
- At least 218/256 (85%) full-vocabulary hits for each class. This
  prevents an average dominated by one class from advancing.
- At least 77/128 (60%) strict full-vocabulary quartets. This is the
  worst-case quartet floor implied by at most 51 individual errors.

Rank qualifying forms by most full-vocabulary strict quartets, then
most full-vocabulary hits, then table order. If none qualify, retain all
six misses and stop. Otherwise record the winner and first-panel hashes
before opening panel 2. Score only the winner on panel 2 and apply the
same gates. No fallback to a runner-up. These are engineering thresholds
for a prompt screen. Report panel 2 separately without pooling or
claiming a population lower bound of 90%. If it misses, pause depth work.
A different task would need a separate design with one-input controls.

## E1 · Conditional transfer of independent code states

Require a verified F return with the same winner passing both panels.
Pin the receipt, selected bytes, labels, code, exclusions and environment
before generation. Keep the 11,504 earlier key sets excluded. Draw 128
fresh development histories with
`_draw(16, i, "dev", Random(f"slrn-s2/99/dev/{i}"))`, i = 0 through
127. Use #82 roles and ordering, shuffle once with Random(100) and
keep the 64 adjacent pairs intact. Score the locked explicit template
first across the entire panel. Repeat all F gates. A miss ends E1 before
patching. Keep all backgrounds, including explicit errors, in denominators.

### What changes at each depth

Use the explicit template with two real code-token positions. Keep
the exact same sequence length, positions and attention mask. The
recipient has neutral A and neutral B in those positions. For each
background build four sources. A=u and A=v each have B fixed at neutral
B. B=u and B=v each have A fixed at neutral A. Compute each source
independently. The later code can never see the other varying code.
Do not source either state from the joint explicit answer run.

Use depths 0, 4, 8, 12, 16, 20, 22, 24, 26 and 28. Zero means token
embeddings. Other depths are post-block residuals before the next
normalization, with blocks counted from one. At each depth start from
the unmodified neutral recipient at that depth. Simultaneously replace
only the two code-token states with their corresponding source vectors.
All other states, including the answer, stay at the recipient values.
Recompute the complete remaining sequence through block 28, final RMSNorm
and the native head. No copied downstream states, KV cache or rescaling.

Check source bytes under the opposite edit and unchanged states outside
the two positions. Require exact full answer-logit equality at depth 0
with the explicit prompt and at depth 28 with neutral bypass. At all
eight interior depths measure both, A only, B only and neutral. Keep
the missing slot neutral. Each one-input control must be invariant to
the absent edit, exactly 50% forced, at most 50% full and zero strict.
For the masked control, block both code columns for every strictly later
query in every remaining layer. Check forbidden edges and exact answer
logit parity with a neutral run using the identical mask and kernel.
Stop as inconclusive on any integrity failure.

### Decision

Apply the F metrics at each depth. Prespecify block 12 as the earlier
site and 26 as the late reference. Block 22 stays in the map as the
previously proposed six-block comparison. For each of 100,000 common
paired draws sample 64 pairs with replacement from NumPy default_rng(101)
using int32 shape (100000, 64). Average each metric within intact pair
then across draws of pairs. Use linear quantiles and four one-sided
lower bounds with tail 0.05/4. Require all four above zero to support
an earlier advantage under this particular intervention.

1. Block 12 forced accuracy minus 50%.
2. Block 12 strict full-vocabulary rate minus zero, the verified
   one-input strict rate.
3. Block 12 mean interaction.
4. Block 12 minus block 26 strict full-vocabulary rate, paired on the
   same quartets.

Show signed effects, bounds, absolute counts and the number of pairs
with a strict success. Report failed point estimates separately from
insufficient precision. Treat the other sites as descriptive. Never
choose the best depth separately for each case. A strong 26 would
show that two blocks can suffice for these native states. If both sites
miss with valid anchors, investigate loss of context in the transfer.
Even a clear 12 advantage leaves the learned interface untested. This
experiment replaces code states, whereas L adds to earlier stem ends.
It establishes neither an upper bound on possible bridges nor a causal
explanation of the #82 reference miss. Review before any learned bridge
or native attention K/V comparison.

## Cost and receipts

One offline GB10 worker per stage. F has 3,072 screen prompts and at
most 512 additional validation prompts. Estimate 45–150 s. E1 has 512
explicit prompts plus eight interior depths with six conditions each
(both, two singles, neutral, masked both and masked neutral), source and
anchor passes. Cache shared source and neutral prefixes within batches.
Estimate 120–420 s. These estimates use the 35.24 s #82 reference run
as a rough guide. The longer masked passes have no measured cost yet.

Enforce a separate 600 s hard wall per stage including setup and output.
Before scoring use a synchronized 16-background training-only cost and
integrity batch from indices 0 through 15. For F measure all six forms
and one extra form at the maximum padded length. For E1 measure the full
grid including anchors, masks and explicit checks using the locked form.
Require 1.25 × (8 × batch seconds + 30 s) to fit in the remaining budget.
Stop on failure and preserve all partial evidence. No automatic follow-on.

Hash the source, protocol, ordered input IDs, labels, role and donor
maps, positions, example bytes, model and masks before scoring. Return
plan, manifests, per-case arrays, control results, progress, peak memory,
completion or interruption, report, hashes, stdout, stderr and exit code.
Verify frozen parameters and require an independent archive recount.
Keep all negative outcomes visible.
