# Stage 2 · Separate card lookup from turn calculation

Register on `3a59464fbd2a51a0b62e263d31f74d3d221d1318` before drawing,
implementation or scoring. Both frozen sizes failed the [combined
screen](adapter-stage2-forced-choice.md). This diagnostic asks which
component succeeds in isolation. It cannot identify a causal mechanism,
award a pass on the combined task or qualify a memory bridge.

## Admission

Require the combined report SHA256
`fce162f4e4374f82fbedb8538dae20f535b5b7c9fcd1ab35ce280c3a418b63cc`,
its completed record, registration, source pins, manifest, 199 linked
files, two seals, replays and reproduced counts. Verify its parent
chain through the moment study and both text snapshots. No prior
scores, hidden states or predictions enter any prompt or decoder.
Use the same offline GB10 runtime, tokenizer, BF16 SDPA path, template,
frozen fingerprints and Qwen2.5-Instruct revisions as the combined run.

- 1.5B `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- 3B `aa8e72537993ba99e69dfaafa59ed015b17504d1`

No training, reader, tools, exemplars, free generation, teacher calls,
adaptive prompts, test data or confirmation data.

## One shared draw

Rebuild the exclusion ledger through the 48 seed-118 backgrounds.
Require 16,928 distinct unordered key sets and digest
`1d6c464d6b9c249637a9de2641bc481ffd8d5b6248dc0539fa3edd31b73b6726`.
Use 48 fresh development backgrounds, indices 0 through 47, with
`bench._draw(16,i,"dev",Random(f"slrn-s2/123/dev/{i}"))`.
Use the first two distinct names in key order for X and Y. Both tasks,
both layouts and both sizes share each background's reporters and start
position (revision 6 write length plus 512). Require 16,976 key sets,
no prompt duplicate among the 3,072 new strings or overlap with the
combined prompts. Stop on any collision. Never replace a failed row.

Within each background iterate task C then T, layout 0 then 1, then
the two factor indices in lexicographic order on 0 through 3. Use
north, east, south, west clockwise and straight, right, back, left
in that order. Each task has 16 distinct inputs per layout and
background. Never count duplicates of an isolated subproblem to mimic
the 64 combinations in the earlier task.

## C · Card lookup with the final heading supplied

Factor indices are the supplied direction d and card remap m.
Independently shuffle three decks, each built from two concatenated
copies of the lexicographic permutations of 0 through 3, with Python
Random seeds 124, 125 and 126. Use entry i from each as display order
P, base letter assignment B and remap order R. Direction j receives
letter ABCD at zero-based index B[(j + R[m]) mod 4]. Display in order
P and use j = d to score. Require each direction × gold letter,
direction × correct display line and line × gold letter combination
exactly 48 times per layout. Check the answer independently by reading
the rendered card. Changing the remap changes all four displayed
letters. No initial heading or turn is given.

System message

    Use the supplied final heading and the card. Reply with only the letter for the final heading.

User message in layout 0

    {X} reports the final heading is {direction}.
    {Y} provides this card.
    {direction0} maps to {letter0}
    {direction1} maps to {letter1}
    {direction2} maps to {letter2}
    {direction3} maps to {letter3}
    Which letter gives the final heading?

For layout 1 move the first line below the four mappings, immediately
before the question. Keep the card block intact and all roles fixed.
This reverses the order of the two sources of information without
introducing a redundant second fact.

## T · Turn calculation with direction-word answers

Factor indices are initial heading h and turn t. Gold is direction
(h + t) mod 4. Independently parse the reports and walk the compass
cycle to check gold. Omit the card and all letter mappings.

System message

    Apply the turn to the initial heading. Straight keeps the heading, right turns 90 degrees clockwise, back reverses it and left turns 90 degrees counterclockwise. Reply with only the direction word for the final heading.

User message in layout 0

    {X} reports the initial heading is {heading}.
    {Y} reports the turn is {turn}.
    What is the final heading?

Layout 1 swaps only the two reports. No direction list is appended.

## Input and scoring checks

Use LF separators with no indentation. Continue the assistant at
`Answer:` with no trailing space. Check exact template rendering.
Verify that appending a single space and each permitted answer adds
one token. Expected IDs for A, B, C, D are 362, 425, 356, 422 and for
north, east, south, west are 10200, 10984, 9806, 9710. No answer is
appended to the input. Right pad with zeros to the global width,
read the last real position and retain valid masks. Only text token
IDs and positions enter the model.

For each fixed background, task, layout and one fixed factor,
varying the other must give each of the four gold answers exactly once.
Require exactly one token difference per changed direction, heading
or turn, and four per remap, with all other tokens and boundaries
fixed. Seal the entire input manifest before evaluation.

Choose the maximum raw logit of the four task candidates, breaking
exact ties by lowest token ID. Report unrestricted first-token tops
only as diagnostics. Preserve the four logits, gold and predicted IDs,
ties, strongest rival, margins, log-sum-exp, candidate mass, gold NLL,
full top ID and logit, and whole-logit digest per batch.

## Separate decisions for each task and size

Use the same rate thresholds as the combined screen with integer
ceilings. Evaluate every check, keep hits, totals, requirements and
shortfalls and require all checks for that task and size. Do not pool
orders to rescue a miss.

- Overall at least 1,383/1,536 and each layout at least 653/768.
- Within each layout require 164/192 at every level of supplied
  direction, correct displayed line and gold letter for C, or initial
  heading, turn and final direction for T.
- Within each layout require 41/48 in every supplied direction × gold
  letter cell for C and every heading × turn cell for T. This gives
  32 separate cell tests per task and size. Use actual gold letter
  for the C cells since remap index is shuffled within background.
- Within each layout and for each of the two manipulated factors,
  require both endpoints correct on at least 922/1,152 pairs. Hold
  the other factor fixed and take all six unordered pairs in each
  group of four. For C these factors are d and m, for T h and t.
- Require both layouts correct on at least 615/768 matched inputs.
  Require at least 116/192 background × first-factor groups perfect
  across all four second-factor values and both orders. Count fully
  correct backgrounds separately.

Report 65 checks per task and size. Record flips, gains and losses
from layout 0 to 1, confusion by gold answer and, for C, choices
decoded to direction and displayed line. For T show the predeclared
split north or straight (672 rows) versus neither (864). In the
latter count predictions equal to h, t interpreted as a direction
from north, their overlap and union. For C count selections of each
display line. These diagnostics do not affect decisions.

Use one NumPy default_rng(127) draw of 100,000 × 48 int32 background
indices with replacement, keeping the complete background together.
Report mean percentage points and descriptive linear 2.5% and 97.5%
percentiles for four accuracies, 3B minus 1.5B for each task and
C minus T for each size. Contrast tasks only at background level.
Their answers, prompts and order interventions differ. No paired
item or causal comparison with the older combined panel.

At each size, if only C passes, turn calculation remains a demonstrated
difficulty. If only T passes, card lookup remains a difficulty. If
both fail, neither component clears this diagnostic. If both pass,
integration or differences in format remain open explanations for
the earlier failure. No outcome changes the earlier verdict.

## Execution and receipts

One idle offline GB10. One 600 s parent deadline includes admission,
hashes, controls, both sizes, recount and output. Evaluate 1.5B then
3B on the same panel regardless of scores. Use 48 batches per size,
one background of 64 rows per batch containing both tasks and layouts.
Score 6,144 rows in total. Replay the first batch of each size once,
require identical finite logits by digest and identical retained
arrays and count only the original. After each batch, let n be the number
of batches left at this size, s the larger of first and running mean
batch seconds, and r 120 seconds if another size remains or zero
otherwise. Require 1.25 × (n × s + r + 45) ≤ remaining seconds.

Seal results and verify frozen state before unloading each model.
Unload the first before loading the second. Recount from saved arrays.
Return input, maps, masks, source and model pins, batches, seals,
replays, elapsed times, budget decisions, peak memory, report,
stdout, stderr and exit code. Keep partial evidence on interruption.
No smaller fallback, threshold changes or automatic next stage.
Stop for review.
