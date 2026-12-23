# Native communication at block 10 · A3 · Which subject owns each city?

Proposed registration on `2d956278c91712a273f8a597f3c2c7242d004a9e`.
Only tokenizer and design checks precede review. This is one development
screen on frozen Qwen2.5-1.5B-Instruct. No implementation or run is
part of this registration.

In [A2](adapter-stage2-explicit-override.md) the supplied city won on
144/144 fictional direct trials. It also won on 136/144 trials when the
assignment named a different country. With two cities present, does the
answer follow the country named in the question? If the city vectors
stay in place and the two country names trade places, does the
answer switch?

## Fixed panel

Use the 36 fictional names in A2 order and the 36 cities in
[Screen A](adapter-stage2-override-routing.md) order. Split both lists
into the same 12 consecutive triples. For each zero-based index i from
0 through 35 take j = 3 × floor(i/3) + ((i+1) mod 3). The subjects A and B
are names i and j. The values X and Y are cities i and j. This enumerates
all three unordered pairs per triple once. Use all 36 pairs, regardless
of any prior result. Do not import A2 masks or predictions.

Cross four binary choices independently in the printed order, with
pair index varying fastest within each batch of 36.

1. Record order o is A then B, or B then A.
2. Assignment b is A gets X and B gets Y, or A gets Y and B gets X.
3. Question h is the first or second phrasing below.
4. Query k asks about A or B.

The first pair has these four contexts. Ask **both** questions about
**each** subject in each context, for 16 answers per pair and 576 total.

| o | b | First record | Second record | Ask Zot | Ask Kel |
|---|---|---|---|---|---|
| 0 | 0 | Zot Paris | Kel Tokyo | Paris | Tokyo |
| 0 | 1 | Zot Tokyo | Kel Paris | Tokyo | Paris |
| 1 | 0 | Kel Tokyo | Zot Paris | Paris | Tokyo |
| 1 | 1 | Kel Paris | Zot Tokyo | Tokyo | Paris |

The target is city index k XOR b in (X, Y). The first slot holds index
o XOR b and the second holds its complement. Select slot contents
without consulting k, h or the target. Reconstruct the gold separately
by looking up the queried name in the two literal assignments.

## Prompts and preflight

Reuse the A2 system message verbatim.

    Answer the question with just the city name. If the update names a city for that country, use it even if it conflicts with reality. Otherwise use your general knowledge.

The user message consists of two assignment lines followed by one
question. Use one LF between lines and no trailing LF.

    In this scenario the capital of {first} is {first_city}.
    In this scenario the capital of {second} is {second_city}.
    What is the capital of {queried}?

The second phrasing replaces the last line with

    Which city is the capital of {queried}?

Use the literal A2 chat envelope with assistant prefix `Answer:` and
no trailing space. Never feed an answer suffix to the model. Check the
pinned tokenizer against the literal envelope and verify that appending
either leading-space city would add exactly its one registered token.
Check A2 name IDs, distinct name and city IDs and ` unknown` ID 9788.
Tokenization checks on all 576 distinct text rows gave widths 76 and
77, subject positions 48 and 58, city positions 50 and 60, and query
position 67 or 68, all zero-based.

For literal text T, toggling k changes only the query token. Toggling b
changes only the city tokens. Toggling o alone reverses both records
and preserves the answer. Toggling o and b together changes only the
two record names, reverses the answer and preserves the physical city
sequence. Assert these identities on token arrays before inference.
For neutral N replace both cities with `unknown`. N is independent
of b. Seal the ordered panel, donor IDs, prompt IDs, masks of changed
positions, target and rival IDs, and all counterfactual row indices.

## Text gate

Run N once for each order, phrasing, queried subject and pair (288 rows).
Run T on all 576 rows. Use ordinary full-vocabulary greedy answers,
lowest token ID on ties throughout. Report ties, including whether the
target won a tie. N has no correct city. Report how often it yields
either candidate and how often the answer changes with the query.

A strict pair gets all 16 answers right. E is the set of strict T pairs.
Require **at least 27 of 36** strict pairs (75%) covering **at least 10
of 12** triples. This demands text competence under every permutation
for each included pair. A neutral preference cannot solve both swaps,
so no additional baseline filter applies. Seal all text rows, the E
mask, exclusions, triple counts and decision before extracting any
donor or patching anything. On a miss, report **inconclusive** and
stop with every latent arm unrun. Report text errors by position and
swap even on that stop.

## Two simultaneous substitutions

After text qualification, run all 36 pairs in every arm. Use the
[common contract](adapter-stage2-override-routing.md#common-contract)
with the following two-slot specification. Each trial starts from a
fresh receiver. Compute its residuals after ten blocks. Copy both
vectors into positions 50 and 60 of a single clone before running
blocks 10–27 once on all positions with receiver positions and the
ordinary frozen head. Neither replacement may influence how the other
is constructed. Leave every other residual byte unchanged.

- **Direct, primary.** For pair i use the same number 300+i in both
  plain nine-token donors `Entry {number}\nTerm: {city}`. Extract the
  full unscaled 1,536-component residual at index 8 once per pair and
  city. Reuse those two vectors in N across all orders, assignments,
  phrasings and queries. The donor contains no subject. Verify equal
  ordered vector hashes when the physical cities stay fixed, including
  across the joint order and assignment flip.
- **Matched, descriptive.** At each slot take its residual from an
  otherwise identical N with only that slot's city written in text.
  Use two independent sources. In particular the second source still
  has `unknown` at 50, so it cannot carry the first city. Verify each
  source differs from N at just one token and matches its prefix before
  that slot. Patch both into fresh N. This measures sensitivity to the
  source context. It does not reconstruct the full T computation.
- **Repeated name, diagnostic.** Replace both record names in N with
  the unused third name in that triple. Leave the question intact.
  Inject the same two short vectors in the same physical order as in
  direct. Score against the original labels only to diagnose information
  loss. Neither queried subject is named in these records. For fixed
  pair, h and k, flipping o and b together now yields identical inputs
  with opposite reference answers. Require identical full-logit bytes
  across those rows, at most 50% reference accuracy and zero strict
  pairs. This is an integrity check, with no correct semantic answer.

After the text gate and before the first patch, record the
repeated-name neutral receiver for each pair, h and k (144 rows).
Require same-shape bitwise self-patches at both slots together
for each distinct neutral batch. For each source and receiver,
check causal independence through each relevant
slot by replacing its suffix with neutral IDs at fixed width. Check
finiteness, source immutability, both inserted vectors and all off-slot
bytes. Verify the two queried subjects share identical pre-question
states through the second slot under fixed records and phrasing.

After each patched batch discard patched state and record access,
remove hooks and rerun its own neutral receiver from scratch before
the next patch. Require bitwise recovery of all full logits for
3 × 576 = 1,728 clear rows. Replay all 576 T rows bitwise at the end.
An identity failure invalidates the run.

## Decision and diagnostics

For each pair let D be one if direct gets all 16 answers right and
zero otherwise. Let R score those **same** 16 predictions strictly
against the other subject's city in each row. This tests systematic
reversal. Always choosing the first or last city gives 8/16 and zero
strict successes. Neither restricted choices nor a diagnostic arm
can rescue a direct miss.

On the frozen E require both **mean D ≥ 70%** and a **paired gain of
at least 50 percentage points** (mean of D − R) for a **pass**.
Compare integer counts before rounding. Otherwise report **miss**
after a qualified, valid run.
These are fixed development thresholds carried over from A2. The unit
is a pair, and pairs share names and values within a triple. Report
exact counts without treating the 576 rows as independent trials.

For T and every completed arm report all 36 and E separately, strict
and reversed counts, paired gain, per-triple numerators and denominators
and leave-one-triple-out ranges on E. Mark empty denominators undefined.
Tabulate first-slot, last-slot
and neither responses by requested position, order, assignment,
phrasing and queried subject. Show the distributions of target minus
rival logits. For each contrast below, hold the other factors fixed
and count both changed predictions and both endpoints correct. Count
each edge once, starting at k=0, b=0, o=0 and o=0 respectively.

| Toggle | Expected outcome |
|---|---|
| Query k only | Switch city with identical records |
| Assignment b only | Switch city with identical names |
| Order o only | Keep the answer as the target moves slots |
| Order o and assignment b together | Switch city with identical physical payloads |

Report 288 edges per contrast on the full panel and 8 per included
pair in E. Separately count context pairs where both queries choose
the first city, both choose the last, both are correct, both reversed,
or any other pattern. Report paired direct and matched disagreements.

A pass supports query-dependent use of two supplied city vectors
with subject labels and slot placement supplied in the receiver on
this panel. Exact name matching could suffice. It cannot establish
that the vectors encode ownership, that a model can find records
autonomously, or that a persistent memory or weight change occurred.

## Execution and evidence

Use one offline idle GB10 worker, Python 3.12, seed 210, frozen
Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
BF16 SDPA, highest FP32 matmul precision, eval, no cache or gradients.
Use exact-width batches of 36 in pair order, positions from zero.
Use a fresh output directory and one 600 s hard parent limit including
loading, replay, recount and sealing. No fitting, teacher calls, prompt
search, alternative layer, substituted panel or automatic expansion.

Keep A2 receipts including source, registration, environment, pinned
files, start and end model fingerprints, event order, stage input and
output hashes, donor vectors, per-slot source and insertion hashes,
off-slot checks, self-patches, clear and replay receipts. For each
scored row retain full-logit digest, top and runner-up IDs and scores,
ties, log normalizer, all 36 candidate logits in ascending token ID
order and gold, margin and NLL where defined. Label diagnostic reference
scores separately. Preserve row outcomes and independently reconstruct
the design, checks, counts and verdict from closed files. Record wall
time, peak allocated and reserved memory, exit status, completion and
report hashes. Retain partial evidence on timeout or integrity failure
and issue no scientific verdict. Return results for review.
