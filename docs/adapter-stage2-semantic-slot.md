# Native latent communication · Step 1 · Can one word position support copy and category?

Register on `8324f6d8a03dd8f45e6cf21e17c28e32b92e9f94` before
implementation or model calls. The [spelling screen](adapter-stage2-slot-patch.md)
missed last letters and left the intervention untested. Here one frozen
prefix must support both copying a noun and identifying its category
after the instruction arrives. This is a new development diagnostic.
A successful oracle intervention would establish a route on this task
only. It cannot establish that a fitted reader generalizes.

## Frozen panel

Use the S1 frozen 1.5B GB10 setup, snapshot, source checks, precision,
template and state fingerprint, one offline invocation and a 600 s hard
parent deadline including staging and sealing. No prediction files from
other experiments, R6 histories, training, teacher, prompt search, sampling
or retries for scores. Verify model files and record the precise source,
versions, environment, seed 180 and start/end fingerprints. This plan
uses tokenizer-only checks performed before registration.

Use the ordinary concrete noun sense, occupation as a human profession
and vehicle as a means of transport. These are the four labels followed
by their 30 nouns in fixed order.

    animal dog cat horse sheep lion tiger snake whale shark monkey elephant wolf fox deer frog turtle rabbit goose goat pig cow bird bee butterfly spider dolphin panda eagle owl lizard
    food apple lemon peach pear cherry grape plum coconut strawberry banana pineapple mango onion garlic potato carrot cabbage corn rice pasta bread cake cheese pizza sandwich burger cookie cereal salad soup
    occupation doctor teacher nurse artist writer farmer chef lawyer judge actor singer soldier dentist engineer scientist professor musician pilot painter journalist photographer architect baker mechanic plumber surgeon librarian accountant firefighter astronaut
    vehicle car truck train plane boat ship bike bus van taxi bicycle motorcycle helicopter airplane aircraft jet rocket submarine yacht tractor ambulance wagon ferry scooter sedan jeep spacecraft canoe tram kayak

All 120 nouns, all four labels and `unknown` are distinct single tokens
with a leading space. There are 60 V1-seen, 15 V1-unseen and 45 outside
the original 512. These are provenance counts, never independent samples
of transfer. Reserve **all 120** from any future copy fit and exclude
category targets and category supervision from that fit. Unseen there
means held out of that future fit. Nothing here assumes pretraining
exclusion. This panel has no learned arm.

Use Python 3.12 and one Random(180) stream throughout. Shuffle each
list once in the order shown. For rounds 0 through 9 visit the six
unordered label pairs in itertools.combinations order. Pop the last
noun from each list. Reverse the pair on odd rounds. Shuffle the 60
pairs once and assign record numbers 100 through 159 in order. Each
label appears 15 times on each side. The compact UTF-8 JSON of the
list of pairs of [label,noun] arrays has SHA256
`ef62210980f56e3bc1c7e3e511898d218a19a216b2928941a24b4096388ed590`.

For each pair shuffle a fresh list of four labels in the original order
with the same stream. Use all four successive left rotations, starting
at zero. Every true category appears once in every position per noun.
For each rotation take A copy, A category, B copy, B category in order.
Only the noun and task change within this quartet.

## Tokens

Use S1's literal chat envelope with continue_final_message=True,
LF line breaks, no extra special tokens and no trailing space after
the assistant prefix `Answer:`. Exact system message follows.

    Read the record. For copy, repeat the word. For category, choose its category from the list. Reply with exactly one lowercase word.

Use this user message with the four lowercase options joined by
comma and one space and the literal lowercase task name.

    Record {number}
    Word: {noun}.
    Categories: {options}.
    Task: {task}.

Check width 67 and slot 44 zero-based. The neutral receiver replaces
the noun token with ` unknown` (9788). The category list and selected
task follow the slot. Neither varies with the donor. Require exactly
one changed token for each of donor, neutral substitution and task
when varied alone. Check all answer boundaries after the assistant
prefix. No answer enters a forward. In the order above, the compact
JSON list of [true IDs, neutral IDs, slot, gold ID] arrays has SHA256
`c3f7c728a6e65d17f29460ea5d392d00a321791670fceb085bb2f4c569784cc6`.
Both hashes use separators (comma, colon) without spaces. Any mismatch
invalidates the panel. No substitutions.

## Full-width native interventions

Process 15 batches of 64 rows, four complete pairs per batch. At
embedding depth 0 and after blocks **2, 6, 10, 14, 18, 22, 26** of 28
use the entire 1,536-component BF16 residual before the next block.
No projection, fit, vocabulary edit, compression, residual rescaling,
stored label or extra attention row. Only the ordinary frozen final
norm and vocabulary head score the final position after recomputation.

First run T (true word) and N (unknown) with positions 0–66. Verify
bit equality through the noun position for the same donor across
tasks and rotations, and strictly before it across nouns and N.
Check duplicated N logits under identical prompts. Seal the entire
text decision before any patch. On a valid text miss report the
failed tasks and stop with all intervention cells explicitly unrun.

For a scored row with target A, start with the **other word B** in
the same task and rotation. Swap in A. Also test B into A. This
opposing receiver retains its own earlier processing at every other
position, including any trace of the competing word. The unmodified
opposing prompt is the zero-change comparison. Within each donor
kind use the same donor vector for both tasks and all rotations,
taken from its first rotation copy row. Use these three donors.

1. **M, matched.** Same prompt with the desired value instead of
   the competing value. Its slot equals that of the corresponding
   true row by prefix causality. This tests single-position sufficiency
   when even the prefix and index match.
2. **C, independent context.** Encode the following literal plain
   text from position zero without chat wrapper. Substitute the same
   decimal number and desired noun. LF between lines, no final LF.
   Use the same single noun token at index 44. Append the 22 token IDs
   strictly after slot 44 from the corresponding first-rotation copy
   row to keep tensor width 67. These later tokens cannot influence
   the donor. Require unchanged donor bytes when replacing the suffix
   with 22 copies of token 9788 at equal width. This is a standalone
   native record surrogate. It tests context transfer at a fixed
   position without invoking a learned SLRN writer.

       The following is a single dictionary entry. It contains one common noun. Keep the entry exactly as originally written. Do not change capitalization, add a definition, or give examples.
       Entry {number}
       Term: {noun}

3. **D, displaced.** In the same chat prompt as M prepend the line
   `A short note for the reader follows.` and LF immediately before
   `Record`. Verify this inserts just [32,2805,5185,369,279,6604,11017,624]
   there, moves the noun to 52, and yields 75 positions starting at
   zero. Insert its residual at receiver slot 44. No position remapping
   or rotation of the residual. This introduces eight extra context
   tokens and a width change as well as a displacement.

Add two diagnostic conditions at each depth. **G** is M with exactly
the same token IDs and width, increasing position IDs by eight only
from slot 44 onward. This changes relative distance to earlier tokens
without adding content. A global shift alone can cancel under rotary
attention. G is a positional stress test outside contiguous positions.
**U** uses the M donor and the N receiver, to distinguish a competing
noun from a neutral placeholder. Keep both controls separate from
the three requested reciprocal swaps.

For every condition independently clone the corresponding receiver
at depth d. Replace only position 44 and recompute **all positions**
through blocks d+1 to 28 with the receiver's original position IDs.
Check inserted bytes, off-slot immutability and unchanged source
tensors. At each depth require bitwise full-logit recovery for T into T,
N into N and a zero-change continuation from the opposing receiver.
At embedding depth require both M into opposing and M into N to
recover T logits bitwise. Any failed identity, replay, causality,
finite-value or hashing check invalidates the run. Never use T's
other positions as a shortcut.

## Decisions and receipts

Primary is greedy full-vocabulary next-token accuracy, lowest ID on
ties. Require the exact noun for copy and literal category name for
category. Report restricted results separately over the 120 nouns or
four labels as applicable. Never rescue the decision with forced answers.
Report copy, category, all-four, both donor endpoints correct by task,
both tasks correct per noun, changed answers, wrong-donor hits, ties,
label and position counts, and all 16 answers correct per pair. Score
N against both donors. Show per-class, per-order and provenance splits
descriptively. A strict quartet requires both correct switches under
the same list order, including both nouns and both categories.
Also report retention of the opposing answer and swap success among
quartets solved in text, without conditioning the primary scores.

For T and every completed cell take the mean within each disjoint
noun pair over its four rotations, and both nouns for marginal tasks.
All-four is the fraction of successful quartets within the pair.
Use one shared NumPy Generator(PCG64(181)) index matrix from
integers(0,60,size=(200000,60),dtype=int64). Resample **pairs** only.
Take linear lower quantiles at 0.05/180 even on early stop, allowing
five checks for T and all 35 cells. Require all five checks per cell,
unrounded. Copy and category lower bounds must each reach 80%, all-four
must reach 50%, and each marginal gain over paired N must have a
strictly positive lower bound. Keep the 60-pair limitation explicit.
Report same-depth C, D, G and U minus M with paired descriptive 95%
intervals. Show every depth. Do not choose a task-specific best layer.

- Only a passing M at one common depth establishes the matched
  positive control. Copy alone never qualifies. A passing U with a
  missed M suggests interference from earlier receiver processing.
- Require both M and C at the same depth to claim independent-context
  transfer there. A missed C despite matched success localizes a
  context sensitivity. D and G give separate evidence on displacement
  and relative positions. Neither identifies a unique mechanism.
- If all M cells miss, the single-position intervention is insufficient
  here. The data cannot establish that the donor lacks the information.
  If T misses, the injection question remains open. Any success is
  confined to these noun and category transformations.

Save the manifest, input and logit hashes, slot arrays, donor mapping,
off-slot and identity receipts, full top and strongest non-gold IDs
and scores, candidate logits, tie counts, gold, NLL, margins, forced
outcomes, per-pair results, bounds, control failures and missed tasks.
Rebuild inputs independently and recount from saved rows before sealing.
Return the private linked output, completion and report hashes, logs,
exit status, elapsed time and peak allocations. Estimate roughly
570 full batch equivalents including text replay and controls, with
only the downstream fraction charged for each continuation. The 600 s
parent deadline is binding. On invalidity or timeout preserve partial
evidence and report no scientific result. On any valid outcome stop
for review. No reconstruction fit or compression follows automatically.
