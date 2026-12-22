# Stage 2 · Two retrieved facts at block 26

**Plan before generation.** Base after #81 is
`d2622da28533f58d79c1bfd2df00830c831702b2`.
Can two independently retrieved values at earlier cue positions support
an equality decision at a later token through two frozen blocks?
Use L alone as the primary reader after the [frozen replication](adapter-stage2-replication.md).
This pilot tests one comparison format. Chained lookup, new training
seeds and transfer to other formats remain open.

## Locked inputs

Verify the replication report, completion, linked plans, file hashes,
frozen status, L qualification, library versions, calibration, COMMON,
address probes and model files against the replication receipts.

| Artifact | SHA256 |
| --- | --- |
| Replication report | `3f3de352caa632fb2a722803cb3963223b97d54a172ad82ac3f52f65bebb6aa4` |
| Replication plan | `c2c1ddcf7edd58b9b0bac711fbe16d80425f8937e1ba35eeb5938da5646cfbec` |
| L | `322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b` |
| H (negative control only) | `ab11ac5e3f2e15940d1596b287a80d5c1dac93a15dc25defc30a5dccdf3ac3d8` |
| tokenizer.json | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| Sorted prior key sets | `086ad89fb136c7a31a681620fde04a3da94e63e8e93a1cc5aae3d1a0dd69677b` |

Freeze Qwen/Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Evaluation mode, zero
updates, teacher calls and recalibrations. No historical rescoring,
checkpoint choices, prompt search or use of test or confirmation data.

## One balanced draw

Rebuild the 10,608 prior sets using the replication procedure. Verify
the seed-93 set digest against that plan and union its 512 histories.
Require 11,120 sets and the sorted digest above using
`stage2_fresh.inputs.digest`. Draw once for i = 0 through 127 with
`_draw(16, i, "dev", Random(f"slrn-s2/96/dev/{i}"))`. Stop on any
repeated or prior unordered key set. Individual keys may recur.

For each history use a separate `Random(f"slrn-s2/96/roles/{i}")`.
Connect slots that share a name or relation. Require four connected
components of four slots each. Use rng.choice on the lexicographically
sorted slot pairs (j,k) with j < k among the eight queried slots and in
different components. Keep all foils. Use (A,B) = (j,k) for even i and
(k,j) for odd i. Present cues in AB order when (i // 2) is even and BA
otherwise. This gives 32 backgrounds per write and cue order combination.

With the same role RNG sample four labels without replacement from
ascending 0 through 511 excluding all original labels. Assign them in
order to u, v, neutral A and neutral B. Keep fillers, positions, keys and
the other 14 labels fixed. Evaluate these four A,B assignments in order.

| Assignment | uu | uv | vu | vv |
| --- | --- | --- | --- | --- |
| Answer | Yes | No | No | Yes |

Shuffle the 128 backgrounds once with Random(97). Adjacent pairs
(index xor 1 in shuffled order) are mutual donors and resampling units.
Keep all four cases, all controls and both members together. Before
scoring, hash and save the ordered inputs, targets, positions, tokens,
writer inputs, role and donor maps, controls, weights, code and plan.
No substitutions for failed cases.

## Exact comparison suffix

Concatenate these UTF-8 strings with LF line breaks. X and Y are the
public `bench.stem` strings in presentation order, including their
leading space. U and V are empty in every latent condition. In the
explicit reference each is one space and the corresponding code word
in presentation order. There is no trailing newline after Answer:.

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

Use the tokenizer without added special tokens. Require exact agreement
with the chat template continuing the final assistant message, separate
piece encodings, both stem boundaries and each candidate continuation.
Score the next token after the last colon. Space-prefixed Yes is 7414
and space-prefixed No is 2308. A tokenizer-only check on 512 explicit
and empty variants from training fixtures gave lengths 69–75. Check
every actual render separately. Begin at len(write IDs) + 512 with
consecutive positions, no prior KV cache, independent rows and causal
attention. Check both cue ends precede the answer and are visible to it.
Require identical latent tokens, positions, masks and clean states across
each quartet. Cache each clean prefix once.

## Isolate the two signals

Retain the revision 6 writer, isolated pre-value address stems and
separate public lookup cues (`QUESTION + renderer.tail + stem`). Use the
replication's 16 explicit BF16 key/value rows, centered COMMON values
and independent hard argmax retrieval. No target slots, labels, equality
bit or decoded intermediates enter retrieval or latent inference.

For each background make five causal writes. Start with two neutral
labels. Change only A to u and then, from neutral, to v. Do the analogous
two writes for B. Keep the 14 other rows from the neutral write and use
only the respective A and B rows from the four one-key writes to assemble
each bank. Require identical address keys and word positions throughout.
Check A's selected slot and retrieved bytes as B varies and vice versa.
Keep misses in every denominator and report both slot accuracies. A
cross-read that breaks isolation invalidates the experiment. Never
correct a lookup with its gold index.

As a secondary diagnostic, separately compute the four ordinary full
causal rewrites. A later row may encode an earlier value. Keep those
scores separate and ineligible for the primary decision.

## References first

Before the latent comparison, score all 512 explicit questions with
the frozen unmodified model and no memory injection. Require forced
binary accuracy strictly above 80% (at least 410/512). Report full
vocabulary accuracy, strict quartets, NLL and response bias too.

For each role use its isolated retrieved signal in L's original
single-key suffix and at its original delimiter. Score u and v once
per role and background. Require full-vocabulary top-1 strictly above
60% for A and B separately (at least 154/256 each). Check that the
reads used in the comparison are identical to the single-key reads.
Report both references even if one fails. On a miss stop before scoring
latent comparisons. A weak explicit result leaves the format unresolved.
A weak single-key result calls for checking addresses and readout first.

## Intervention and controls

After block 26 add both L projections simultaneously at the last
` is` tokens of the respective stems. Normalize each projected signal
in FP32, multiply by 0.5345966219902039 times its own clean local norm,
cast the delta to BF16 and add as in `stage2_h2.bridge.Relative`. Zero
signal leaves the state unchanged. Record realized norms. Run blocks
27 and 28, final RMSNorm and the unchanged head. No answer-position
injection, separate comparator or learned answer classifier.

Use the same isolated quartets for all controls. Score against the
original answers and retain every prediction.

- Both reads (primary), A only, B only, neither and untouched bypass.
  Zero versus bypass must give identical full answer logits.
- Replace only A, then only B, with the corresponding retrieved signal
  from the paired background's fixed uv case. Keep each donor constant
  across the four cases. Also exchange A and B signals at the two cue
  sites as a symmetry diagnostic.
- With addresses fixed, separately derange value rows using the
  replication's `make_case` permutation for original index i, and rotate
  the value rows by one with roll(+1). Also query the adjacent donor's
  fixed uv bank using the recipient cues. Record slots and any accidental
  retention of the equality relation. Inspect these effects descriptively.
- In both remaining blocks forbid every strictly later query from
  attending to either cue-end column, including the second cue attending
  to the first. Preserve causal and padding restrictions. Compare both
  injections with a bypass under the same mask and kernel. Assert the
  actual forbidden edges and exact full answer-logit equality. Separately
  apply H at only the two earlier positions after final RMSNorm and
  require equality to ordinary bypass at the answer. Verify all intended
  nonzero injections changed their cue states.

## Decision and receipts

For every comparison save full-vocabulary argmax, gold NLL, Yes and No
logits, margin m = Yes minus No, forced prediction and gold. Use lowest
token ID on ties and count ties. Report full and forced accuracy, strict
quartets (all four correct), and both-correct rates on each one-edit edge
(uu–uv, uu–vu, uv–vv, vu–vv). Show results by cue and write order too.
Compute interaction (m_uu + m_vv − m_uv − m_vu) / 2 per quartet. An
additive score of two independent one-input terms cancels here.

Require deterministic answer logits across changes to the absent or
replaced input for the four one-input controls. Each must score exactly
50% forced, at most 50% full vocabulary and zero strict quartets. Check
the analogous invariance for no memory. Violations invalidate isolation.

Draw 100,000 common resamples of 64 intact adjacent pairs with replacement
using NumPy default_rng(98), int32 shape (100000, 64). Average within pair,
then across sampled pairs. Use linear quantiles. Require all six one-sided
lower bounds at 0.05/6 to exceed zero.

1. Primary forced accuracy minus 50%.
2. Four primary full-vocabulary strict rate differences against A only,
   B only, donor A and donor B separately.
3. Primary mean logit interaction.

The four strict comparisons have identical bounds when isolation holds.
They check four interventions and supply one distinct statistical signal.
Show absolute strict counts and how many donor pairs contain a success.
A positive pilot supports this particular comparison only. Report point
misses separately from imprecise bounds. With healthy references, a miss
is consistent with injection too late in the stack. Propose a separate
matched block 22 study with six blocks left. The miss alone cannot show
that depth caused it or rule out latent composition.

Require complete pairs, finite scores, byte-stable parameters, no
cross-row attention, all parity checks and an independent archive recount.
Broken checks or interruption are inconclusive. Keep partial and negative
results. Return manifest, plan, counts, per-case arrays, control checks,
hashes, progress, peak memory, stdout, stderr, exit and completion records.
Stop for review on every outcome.

## Cost before launch

Estimate 120–300 GB10 seconds, with a hard 600 s wall including setup,
preflight, all references, controls, recount and output. Replication used
103.5 s including 78.7 s of evaluation over 512 backgrounds with three
writes each. This pilot uses 1,152 dev writes (nine per background),
512 explicit prompts, 512 unique single-key probes, 128 reusable clean
comparison prefixes and additional two-block control passes. The estimate
allows for the new masks and smaller batches. It is not a measurement.

Use one offline worker. First time a complete 16-background batch on
`sample("train", i)` for i = 0 through 15 with the same role construction,
paired shuffle, references and all controls. Synchronize before and after.
Use training fixtures only for cost and integrity. Require 1.25 ×
(8 × measured batch seconds + 30 s) to fit in the remaining budget.
Stop before dev scoring on failure. Process eight complete batches in
two phases, references first, retaining the inputs and reads for the
second phase. No automatic follow-on run.
