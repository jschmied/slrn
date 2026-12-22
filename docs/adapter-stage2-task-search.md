# Stage 2 · Can the frozen decoder compose two visible facts?

Registered on `9ed58e266f812e80f91aa6435e89e2e4870a5399` before
implementation or drawing any panel. Verify the [#88 value and position
cross](adapter-stage2-value-position.md) report SHA256
`b8ab13075e70777d39f4529a547d74a394a474d73b3bfbc7391b76f65af93b42`,
its completion, stop, linked hashes, frozen checks, manifest and #87
lineage. Verify the [#86 text pilot](adapter-stage2-3b.md) report
`2030acfbec6a704932ae8dc28ab1774b76a04a66c473c472c7f0bfc2bfe8a68b`
and model pins. Use previous inputs solely for exclusions and integrity.
The earlier conditional lookup had strong layout sensitivity. Cross both
presentation orders on each new background.

One exploratory text-only screen. Try a two-hop path with a copied
answer, then a spatial sum with a derived answer. Stop at the first
joint pass. No memory, readers, fitting, examples, teacher, generation
loop, extra prompts or historical rescoring. Reserve test and confirmation.

## Fixed order and inputs

Use the offline #87 Qwen2.5-1.5B-Instruct at
989aa7980e4cf806f80c7fef2b1adb7bc71aa306 and, only after two misses,
the #86 Qwen2.5-3B-Instruct at aa8e72537993ba99e69dfaafa59ed015b17504d1.
Verify the respective file, tokenizer, architecture and runtime pins,
frozen fingerprints before and after each model, BF16 SDPA, eval mode.
Never load the models together.

Panel p = 0,1,2,3 in order 1.5B path, 1.5B compass, 3B path, 3B compass.
Prepare and hash all four upfront. Rebuild vp1 exclusions including the
reserved 32-row sets. Require 13,808 unordered key sets with sorted digest
1660a145974bb62ed07477433ac62e356d7287d28a955e863b5ef3124270fcf5.
For each p draw i = 0…95 using bench._draw(16, i, "dev",
Random(f"slrn-s2/107/dev/{p}/{i}")). Require 14,192 sets in union.
Use the first three distinct names in h.keys order as X0,X1,X2.
Use X0,X1 for compass. Require distinct rendered factual inputs across
backgrounds and panels. Reject collisions without substitution. Keep
each background together, in ascending i. Present only the facts below.
Use the #86 chat envelope and the strings below without indentation, with
LF separators, assistant continuation ending in Answer: with no trailing
space or LF. Offset each independent prompt by its original revision 6
write length plus 512, identical across its cases. No prior cache.
Verify the shared tokenizer files against both sets of pins and check
the #86 template with continue_final_message=True. Encode without extra
special tokens. Every candidate must append exactly one space-prefixed
ID to the unchanged prompt. Never expose a candidate list or add an
answer token to the model input. Store ordered prompts, IDs, ends,
starts, masks, keys, assignments, targets and union digest before scoring.
Right-pad with 0 to panel width and score at the last real token.

## Path

System message

    Follow exactly two arrows from the specified start. Answer with only the final word.

User message in forward order

    {X0} -> {M[a]}
    {X1} -> {M[1+a]}
    {X2} -> {M[2+a]}
    {M[0]} -> {T[b]}
    {M[1]} -> {T[1+b]}
    {M[2]} -> {T[2+b]}
    Start at {Xq}. Where do you end after two arrows?

Indices wrap modulo three. Xq means X indexed by q. Sample six distinct
bench.WORDS indices from ascending 0…511 excluding h.labels using Random(f"slrn-s2/107/path/{p}/{i}").
The first three give M and the last three T. q = i mod 3. Use a,b in
lexicographic order over {0,1,2}², then repeat with the two three-line
groups interchanged, preserving within-group order. Gold is T[q+a+b].
Force among the three T words. Check a factor change permutes only
the three right-hand words of its own table. Require single-token
right-hand words with the same IDs in both layouts. Each hop alone
leaves all three answers equally frequent. Each target occupies each terminal line equally often.
Changing a or b permutes that entire table, so success can reflect
permutation structure. It cannot certify isolated one-record edits.

## Compass

System message

    Combine the two moves on a map. Answer with one lowercase compass word.

User message in forward order

    {X0} moves the marker one step {V}.
    {X1} moves the marker one step {H}.
    In which diagonal direction is the marker from its starting point after both moves?

Use (north,south) × (east,west) with horizontal varying fastest.
Repeat with the two fact lines exchanged. Gold is V concatenated with H.
Force among northeast, northwest, southeast, southwest. Expected
space-prefixed IDs are 40829, 52242, 41452, 52985. Check input direction
IDs 10200, 9806, 10984, 9710 in the above axis order. Require that a
single-axis edit changes only its direction token within a layout.
A model reading just one axis is capped at 50% on this balanced grid.
A decoder can concatenate the two direction words in canonical order.
A compass pass only nominates this format. It cannot demonstrate general
spatial reasoning or a working latent interface.

## Gates and evidence

Score full-vocabulary and forced argmax from the same logits with
lowest-ID ties. For **each** mode require all of the following.

- At least 90% overall (1556/1728 path or 692/768 compass).
- At least 85% within each layout and within each layout × gold class.
  Classes are the terminal table row (q+a) mod 3 for path and the
  diagonal for compass. Require 735/864 and 245/288 for path, 327/384
  and 82/96 for compass, respectively.
- At least 80% both endpoints correct separately for changes to each
  factor within each layout. Use all unordered pairs holding the other
  factor fixed (692/864 per factor per layout for path, 154/192 for compass).
- At least 58/96 backgrounds entirely correct across both layouts and
  all assignments. No rounding of thresholds or pooling across panels.

Record and independently recount per-row input, assignment, answer IDs,
full top ID and logit, all candidate logits, forced ID, ties, margins,
full log-sum-exp, NLL and hits. Save the strongest non-gold logit and
ID for the full-vocabulary margin. Count ties before resolving them.
Report paired layout flips, gains and losses, both-correct
counts by factor, intermediary copies and other off-list outputs.
Seal each panel's arrays, hashes and decision before proceeding.
Any failed gate advances to the next registered panel only. A joint
pass ends the entire search immediately. Stop for review even on four
misses. Keep skipped panels reserved. A pass nominates a task for
separate fresh validation. Neither latent transfer nor a model-size
comparison follows from this screen. A 3B pass cannot qualify 1.5B L.

## Budget

One idle offline GB10, fresh output, single parent-enforced 600 s wall
including startup, checks, model changes, recount and output. At most
4,992 scored rows plus up to 416 preflight repeats. Estimate 90–200 s
for all four panels from #86's 41.1 s including 1,024 scores and approximately 1.36 s per 128 rows.
Use batches of eight backgrounds split into forwards of at most 64 rows.
Use consecutive chunks of 64,64,16 for path and one of 64 for compass.
Repeat the first batch of each reached panel to check identical finite
logits by digest, counting the original once and logging replay separately.
After each batch require 1.25 times (remaining batches in this panel × larger of first and running mean
synchronized batch seconds + 30 s) to fit. Recheck the parent deadline
before changing panels. On timeout, budget rejection, drift, discrepancy,
missing evidence or interruption stop inconclusive and keep partials.
Return pins, source and registration hashes, manifests, rows, controls,
timings, peak memory, sealed decisions, report, completion or interruption,
stdout, stderr and exit status privately.
