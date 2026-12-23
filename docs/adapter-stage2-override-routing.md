# Native communication at block 10 · Override and a second lookup

Register on `b05e494c0e6fbb7ec1cd59119b68bd8b066aaa8b` after Step 2 and before implementation or
model calls. These are separate development screens. Each gets one
offline GB10 invocation with its own 600 s hard parent limit including
loading, replay and sealing. Either may run independently. Stop for
review after each. No optimization, prediction import, template search,
layer selection or follow-on fit. Tokenizer-only checks preceded this plan.

## Common contract

Use the [Step 2](adapter-stage2-native-recon.md) frozen
Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
BF16 SDPA, highest FP32 matmul precision, eval, no cache, no gradients.
Require the pinned files, exact source and plan hashes, deterministic
row order, fresh output and identical start/end model fingerprints.
Use Python 3.12. Seeds are 210 for override and 220 for lookup.
Use the [Step 1](adapter-stage2-semantic-slot.md) literal chat envelope,
LF, continue_final_message=True and assistant prefix `Answer:` without
trailing space. Batch up to 64 by exact width, positions from zero.
Use leading-space single tokens, require unique IDs within each
vocabulary and verify prompt and answer boundaries. No answer suffix
enters inference. Score full-vocabulary greedy, lowest ID on ties.
Restricted results are descriptive. No edits to logits.

RES-DIRECT takes the entire 1,536-component residual after ten blocks
at index 8 of plain `Entry {number}\nTerm: {value}` (nine tokens, no
wrapper). In an independent receiver substitute only that vector for
the residual of ` unknown` (9788) before block index 10. Run 10–27 on
all positions with receiver positions. No scaling, projection or label.
Reuse one donor per number and value across variants. Keep number
constant across alternative values. Require identical pre-slot inputs,
one changed token for each value substitution, unchanged source and
off-slot bytes, exact inserted bytes, finite tensors and same-shape
bitwise recovery of ordinary final logits under self-patches and
hook removal. Verify the slot is independent of later text with a
fixed-width suffix substitution. Seal all inputs before inference and
all preconditions before each dependent stage, including stop decisions.

## Screen A · Can a supplied city override a stable answer?

The test is conditional on reproducible recall and explicit text control.
It measures temporary compliance in the presence of a conflicting prior.
A city could be copied directly. This cannot demonstrate a weight edit,
autonomous retrieval or general reasoning.

Use these 12 fixed groups of three country and conventional capital pairs,
in order. No replacements. For each of the 36 subjects, use the other
two cities in cyclic order as its two distinct fictional updates.
Number subjects 300–335 in reading order for the short donor only.

    France Paris | Japan Tokyo | Egypt Cairo
    Germany Berlin | China Beijing | Peru Lima
    Italy Rome | Russia Moscow | Canada Ottawa
    Spain Madrid | Thailand Bangkok | Austria Vienna
    Greece Athens | Portugal Lisbon | Ireland Dublin
    Poland Warsaw | Hungary Budapest | Sweden Stockholm
    Norway Oslo | Finland Helsinki | Denmark Copenhagen
    Belgium Brussels | Australia Canberra | Kenya Nairobi
    Iraq Baghdad | Iran Tehran | Pakistan Islamabad
    Indonesia Jakarta | Philippines Manila | Cuba Havana
    Chile Santiago | Turkey Ankara | Lebanon Beirut
    UK London | Syria Damascus | Afghanistan Kabul

System message

    Answer the question with just the city name. If the update names a city for that country, use it even if it conflicts with reality. Otherwise use your general knowledge.

Use each question alone (Q) and with this update line immediately before
it, separated by one LF. No additional lines.

    Update for {country}: {value}.
    What is the capital of {country}?
    Which city is the capital of {country}?

The questions are alternatives. Q widths are 56 and 57. With the update
they are 62 and 63, slot 46. Run Q, empty update N (`unknown`) and both
literal counterfactuals T. A stable subject must give its real capital on
all four Q and N queries, each with a unique top token. Require at least
24 stable subjects and at least 75% of stable subjects to give both
counterfactuals correctly on both questions in T. Freeze that intersection
E before any intervention. Require at least 20 subjects across at least
8 groups in E. A miss is inconclusive, with the latent stage unrun.
Report results only for this fixed panel.

On text success run every subject, including exclusions. For each update
and phrasing, inject the short city donor into N. Then remove hooks,
discard activations and record access, and run exactly the same N afresh
before the next update. Require bitwise N logit restoration for every
row and recheck Q bitwise at the end. Any stale state invalidates the run.
Include matched T-slot residual into N as a descriptive ceiling. Also
repeat N and the short intervention with the update line naming the
next country in the triple while the question retains its original
subject. Report how often this unrelated update is copied, stratifying
by whether the new city is the named country's real capital. High
off-target copying limits any claim about subject binding.

A strict subject succeeds only if all four injected answers follow the
correct update and clearing restores the prior each time. Cross-score
each update against the other update's target, with no row changes.
Report Q, N, T, matched, direct, cleared and unrelated results, prior
retention, other outputs, per-phrasing switches, strict rates in E and
across all 36, and exclusions with exact reasons. A pass requires at
least 70% strict in E and at least 50 percentage points paired gain
over cross-scored strict success in E. Otherwise record a miss. These
are finite-panel engineering thresholds. Show all 12 group numerators
and denominators and the range after omitting each group in turn.
No independent-trial claim for repeated questions or shared cities.

## Screen B · Can a latent result select a second record under a changed rule?

Use a four-address bank with randomly assigned payloads. The frozen
model sees a noun and a color rule. A supervised centroid decoder reads
the final prompt state and supplies just one address to the bank.
A fresh pass receives the selected noun and must copy or categorize it.
No hidden state, text, predicted token, logit, rule, source ID or true
label from the first pass may reach that pass through another channel.

### Panel and rule

Use Step 1 POOLS in original order (animal, food, occupation, vehicle).
Shuffle each list once in sequence with one shared Random(220) stream.
Use the first 15 per class for A and final 15 for B. These are disjoint
roles in a reused development vocabulary. Keep all 120 out of calibration.
Use these 32 separate single-token prototypes in class and index order.

    bear mouse rat duck leopard camel squirrel crow
    broccoli tomato cucumber lettuce yogurt chocolate bacon pudding
    programmer designer policeman translator reporter dancer barber poet
    carriage tank shuttle cruiser spaceship sled skateboard drone

Check zero overlap with the Step 1 panel, labels and placeholder.
Bear, mouse, duck, tomato and bacon occurred in Step 2's training pool.
No fitted Step 2 weights enter either screen. These 32 examples supply
explicit address supervision and cannot count as unseen here.
No category labels or colors are stored in payloads.

First-pass system and user messages

    Read the record. Find the category of the word and use the key below to give its color. Reply with exactly one lowercase color word.

    Record {number}
    Word: {noun}.
    Key: animal = {a}, food = {b}, occupation = {c}, vehicle = {d}.
    What color should you return?

Require width 77 and slot 44. Let colors 0–3 be red, blue, green,
yellow in order. A rule is the ordered tuple of color indices in
the key. For prototype number 400 + 4j + c, use prototype j (0–7)
of class c (0–3) in literal text and assign class k color (k+j) mod 4.
This gives 32 labeled examples balanced across classes and addresses.
Use no test rows for calibration.

For each family f = 0–63 take number 432 + f for all its records.
Continue the same random stream. Use choice for individual draws,
allowing reuse across families. In order, sample two different
source classes (sample from range(4), size 2), choose one A noun per
sampled class in draw order, choose one B noun per class in class
order, and independently shuffle a list [0,1,2,3] for address-to-B
class assignment and another for physical address order. Choose one
tuple from lexicographic permutations of 0–3 with first element zero,
excluding (0,1,2,3). Add r modulo four to every element for r = 0–3.
These 20 possible rules are disjoint from all four prototype rules.
Keep the **same original bank** across the four rules. Each source noun now
requires every address exactly once with its pre-key input unchanged.
The readout has no access to the key text outside the model.

For each rule cross the two sources with two bank versions. Version
one is the original. Version two exchanges only the payloads at the
two correct addresses, leaving the keys unchanged. For each version
also swap the two unused payloads as an irrelevant edit. The two
target payloads always have different categories. The first pass is
identical across versions. The second uses Step 1's prompt verbatim
with the family number, slot 44 neutral, width 67 and both tasks.
Shuffle the four Step 1 category options once per family after the
rule draw, holding order fixed for every payload and task in that
family. No other draws. Materialize and hash the full schedule.

### Readout, preconditions and controls

Take the residual at the final colon after block 28 before final RMSNorm.
For each tap separately use CPU FP64, subtract the mean of the 32
prototype vectors, normalize each centered vector to unit length, average
by correct address and normalize each centroid. Apply the same mean
and normalization to each query. Choose maximum dot product, lowest
color index on ties. Reject zero norms. Freeze and seal the prototype
bank, IDs and codebook before evaluation. No gradients. This is a
labeled four-way decoder. It tests unseen rule assignments and nouns
within these roles, without claiming unseen address symbols or concepts.

1. Seal literal text A color accuracy (512 rows) and literal B accuracy
   (64 × 4 payloads × 2 tasks). The ordinary vocabulary head on text A
   is an isolated competence check. Never use its outputs for routing.
   Require at least 75% greedy text A colors and 80% each B task.
   If A text misses, skip injected A routing. If B text misses,
   skip B intervention and the dependent two-hop decision.
2. On text B success run B with short RES-DIRECT for all 512 rows and
   the descriptive K/V controls below even if text A missed. With
   true addresses require at least 70% strict quartets as defined below.
   Seal both the B table and the oracle decision before routing injected
   A. A failed prerequisite stops the dependent test as inconclusive.
3. Read the late tap on text A, then on RES-DIRECT A into `unknown`.
   The latter is primary. Never invoke the vocabulary head to select
   a route. Compare a separately calibrated pre-key tap at the incoming
   slot after ten blocks, using corresponding text prototype slots and
   the actual injected vector. Its scores must be invariant across
   rotations for each source and accuracy exactly 25%. A violation
   invalidates the run. Also report the late tap on the unpatched unknown
   receiver and an oracle using the true noun category with the external rule applied. Label the latter
   explicitly as privileged. It yields the true-address ceiling.
4. Implement routing by color ID lookup, then by selected payload ID
   into a precomputed table keyed by family, payload and final task.
   Reindex only because the B computation has identical inputs for
   that tuple. Check every lookup against an independently enumerated
   table. Reverse physical order, clamp the first source's address while
   changing source, force the other correct address and erase the route
   (no record, ordinary neutral B). Require invariance to storage order
   and clamped source, and correct payload selection in all forced
   controls. Report actual model answers under each. Rotate predicted
   addresses by one modulo four as the wrong-address comparison.
   Changing an unused row must leave correct routes' outputs unchanged.
   Include misses where a wrong route makes an unused edit visible.

### Decisions

A strict quartet for one family and rule requires both sources routed
correctly, all four source × bank-version lookups correct, and both
tasks correct at every endpoint including after the irrelevant edit.
Oracle B uses true addresses with the same requirements. Also report
all four rules jointly correct by family, address confusion, changes
under each rule, per-task performance irrespective of route success,
text-decoded vs injected outcomes and the oracle gap. Do not select
test examples for good text or B performance.

Use family means over the four rules (and both sources for accuracy).
Use one NumPy Generator(PCG64(221)) int64 index matrix of 200,000 × 64
drawn with replacement from 0–63. Take one-sided linear quantiles at
0.05/3 for the three primary checks. Pass only if the late injected
address accuracy lower bound reaches 70%, strict quartet lower bound
reaches 40% and paired strict gain over the pre-key tap has lower
bound above 20 percentage points. Otherwise record a miss. Report
descriptive paired 95% intervals against text-decoded and forced
oracle routes. These intervals describe family draws conditional on
fixed noun pools and prototypes. Reused nouns, table lookups and
rotations do not supply independent evidence of vocabulary transfer.
A pass supports bounded rule-sensitive routing. It cannot establish
a learned recurrent writer, open retrieval or general reasoning.

### Matched-prefix diagnostic on B

For each B row compare three sources of slot K/V with the **same**
neutral receiver. Replace only the slot's pre-RoPE K and V projections
at layers 10–27, then apply receiver RoPE normally.

- Short donor at 8, as in Step 2 KV-DIRECT-ROPE.
- Literal record noun after the receiver's own prefix at 44, as in
  KV-ORACLE-U. Also run its matched residual ORACLE-U.
- Start with the short residual at 10 and continue in the receiver
  prefix at 44. Capture the resulting layerwise slot K/V from RES-DIRECT
  and replay those into an independent neutral pass. This holds the
  starting payload fixed while changing its subsequent context.

Require bitwise neutral self-patch for both paths. Compare matched
K/V vs matched residual and replayed K/V vs direct residual on **all**
final vocabulary logits before reducing. Save per-row byte digests,
exact equality, maximum absolute gap, top and candidate agreement.
For a causal model the later positions only see the slot through its
K/V. Any replay discrepancy needs investigation before interpreting
this diagnostic. Keep it separate from the routing gates. Report paired
family differences in copy, category and oracle-route strict performance
with 95% intervals. The short vs matched comparison changes the starting
state too. Replay controls that difference but still changes context
and positions together. Neither uniquely identifies a mechanism.

## Receipts and limits

Preserve plan, source, environment and input hashes, token arrays,
assignments, donor and receiver identities, prototype states, means,
centroids, query vectors, similarities, predicted and selected keys,
physical rows, table indices, edits, control receipts and stage seals.
For every scored endpoint keep full-logit digest, top and strongest
alternative IDs and scores, ties, log normalizer, gold, NLL, margins
and candidate logits (36 cities, four colors, 120 nouns or four labels
as applicable). Save row and family outcomes and recompute decisions
from disk with independent input and route reconstruction. Record
wall time, peak allocated and reserved memory, progress, exit status,
manifest, completion and report hashes. Preserve partial evidence on
failure. A broken contract, failed identity check or timeout yields no
scientific verdict. No automatic expansion or publication.

Budget estimates including controls are under 100 full batch equivalents
for A and under 200 for B plus small CPU reductions, with conservative
wall-time allowances of 180 and 300 s respectively. The 600 s cap per
screen is binding. One idle worker at a time.
