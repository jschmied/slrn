# Stage 2 · Forced choice after a turn

Register on `52fd36eff9445b999872652166ce49aa01d78971` before drawing,
coding or scoring. Admit the completed moment study, its linked files,
source pins, calibration seal and parent chain through the text snapshots.
Require report SHA256
`3aec2e3956d478c2325864a4b0d15dd32a2cd7313f8336a079f63879326a8124`.
Historical scores and memory signals stay out of this evaluation.
No training, bridge, teacher calls or format search.

## One task with three necessary inputs

Read a heading and a relative turn, then give the randomly assigned
letter for the resulting direction. Every letter appears exactly once
on the card. The four directions are complete words. Joining words in
the two facts cannot produce a letter. The target depends on both facts
and the card. Copying a fixed line or ignoring any one input gives at
most 25% on the full grid.

Use the same sealed panel for frozen Qwen2.5-Instruct 1.5B first and
3B second, regardless of the first outcome. Seal both models’ ordered
inputs before either run. Unload the first model before loading the second. Keep
the #90 offline snapshots, tokenizer, runtime, BF16 SDPA path, template
and frozen fingerprints. Verify 1.5B revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and 3B revision
`aa8e72537993ba99e69dfaafa59ed015b17504d1`. No memory reader,
tools, exemplars, adaptive prompts or test/confirmation data. Keep any later 3B bridge separate.

## Factorial design

Rebuild exclusions through #92 plus the 320 reserved moment backgrounds
at all three lengths. Require 16,880 sets and sorted digest
`dbf9635c69244d18d7c110ec7bb306d6deacfbaaa30f3093ff5b59fb64263206`.
Draw 48 new backgrounds, indices 0…47 using
`bench._draw(16,i,"dev",Random(f"slrn-s2/118/dev/{i}"))`.
Use the first two distinct names in key order as reporters X and Y.
Require 16,928 sets, no duplicate prompt within the panel, and no
collision with prior draws. No replacement on failure.

- Directions in clockwise order are north, east, south, west.
  Turns are straight, right, back, left, corresponding to 0, 1, 2, 3
  clockwise quarter-turns. For heading h and turn t the final direction
  index is d = (h + t) mod 4.
- Start three independent decks with the lexicographically ordered 24
  permutations of indices 0…3 repeated twice. Shuffle one deck each for
  display order P, base letter assignment B and remap order R with
  Python Random seeds 119, 120 and 121 respectively. Use entry i from
  each deck for background i. Letters in index order are A, B, C, D.
- For each background iterate layout 0,1 then h, t, m in lexicographic
  order on 0…3. Print the directions in order P. For direction j the
  displayed letter is indexed by B[(j + R[m]) mod 4]. Use j = d to
  compute gold. Each remap changes every letter while preserving the
  direction lines and their order. Each layout has 64 prompts per
  background. Use the same card assignments across both layouts.
- Generate gold again by walking an explicit compass cycle for each
  turn and reading the rendered card. Verify both oracles agree.
  Changing heading or turn changes exactly its own token. Changing
  only the card changes exactly four letter tokens. Verify all other
  tokens and the answer boundary are fixed within a layout and background.
  For every pair of fixed factors in a layout, the remaining four
  prompts must have all four distinct gold labels. Require each gold
  option line and letter combination equally often per layout.

## Exact wording

System message

    Apply the turn to the initial heading. Straight keeps the heading, right turns 90 degrees clockwise, back reverses it and left turns 90 degrees counterclockwise. Reply with only the letter for the final heading.

User message, layout 0

    {X} reports the initial heading is {heading}.
    {Y} reports the turn is {turn}.
    Use this card to answer.
    {direction0} maps to {letter0}
    {direction1} maps to {letter1}
    {direction2} maps to {letter2}
    {direction3} maps to {letter3}
    Which letter gives the final heading?

Swap only the first two lines for layout 1. Use LF separators without
indentation. Continue the assistant at `Answer:` with no trailing space.
Use the background's revision 6 write length plus 512 as start, constant
for all 128 rows. Right pad with zero to panel width. Require the exact
chat template and single space-prefixed answer appends. Expected letter
IDs in A, B, C, D order are 362, 425, 356, 422. No candidate token is
appended to the input. No row order or factor metadata enters the model.

## One forced-choice decision per size

Take the largest of the four raw next-token logits, resolving exact ties
by lowest token ID. Score each panel independently. Report all gates
even after a miss. Require all gates separately per model. Never pool orders
to compensate for a failed cell.

- At least 5,530/6,144 overall and 2,612/3,072 per layout.
- Within each layout, at least 653/768 separately for every level of
  heading, turn, final direction, correct displayed line and gold letter.
- Require at least **164/192** forced hits for each heading × turn
  cell in each layout, 48 backgrounds × four remaps. This is the integer
  cutoff for 85%. Check and report all 32 cells separately, including
  raw numerators, denominators and shortfalls. One failed cell fails
  that model even if all pooled thresholds pass.
- For each of heading, turn and remap in each layout, both endpoints
  correct on at least 3,687/4,608 unordered pairs changing only that
  factor. Count six pairs per group of four.
- Both layouts correct on at least 2,458/3,072 matched prompts.
  At least 461/768 background × heading × turn groups must be perfect
  across all four remaps and both layouts. Report fully correct
  backgrounds separately.

Report candidate logits, forced hit, ties, strongest rival and margin,
full log-sum-exp, candidate mass, full-vocabulary top and gold NLL.
Report forced confusion by label and by direction after inverting each
card, matched flips, both-correct counts, off-list tops and gate deficits.
Use paired background resampling with one NumPy default_rng(122) draw of
100,000 × 48 int32 indices with replacement and linear quantiles for
descriptive 95% percentile intervals on accuracy and the 3B minus 1.5B difference.
The 48 backgrounds are the sampling units. Hold all rows for each one
together. A pass nominates a text task for independent confirmation.
It cannot establish a particular reasoning algorithm or memory transfer.

## Free generation stays separate

The unrestricted first-token top is diagnostic. A native benchmark
would follow #90 on a separately registered fresh panel, with actual
greedy IDs through the first terminator or six IDs, exact single-letter
scoring, and caps and extra text reported separately. Forced ranks never
select a generated ID. No generation outcome can change forced gates.
This run covers forced choice only.

## Budget and receipts

One idle offline GB10, 600 s parent limit including both sizes, hashes,
controls, recount and output. 12,288 scored rows in total. Use a batch
of 64 rows per layout per background. Replay the first batch per size
once, require matching finite logits by digest and count it only once.
After each batch require 1.25 × (remaining batches at this size times
the larger of first and running mean seconds, plus 120 s when another
model remains, plus 45 s) to fit. Reassess after switching models.
Retain partial evidence on interruption. No smaller fallback or change
of thresholds. Seal the first model’s scores and decisions before
loading the second. Preserve scores by background, layout and factor
indices, including all 32 cell decisions for each model. Return
inputs, maps, masks, source and model pins, per-row arrays, hashes, replay, timings, peak memory, separate seals,
recount, stdout, stderr and exit code. Stop for review.
