# ORL-1 · Which observations determine an unseen action law?

**S0 design lock, CPU only.** Base `8e716b4`. This is the passive acquisition
test in the [ORL roadmap](orl.md), [RFC 166](https://github.com/jschmied/slrn/issues/166)
and [R-030 RD-1](../research/ideas/r-030.md#rd-1--discover-explicit-algebraic-distinctions-from-incomplete-observations-x2-smallest-decisive-test).
Use it for the equivalent X2-A question. No seed, draw, timing result,
registration or change to the roadmap's authority is included here.

**Measured context.** [I-032](../results/ec4-phaseB-2026-12-28/README.md)
executed supplied records. [I-036](../results/rd-j0-2027-01-01/README.md)
checked finite refusals on one fixture. [I-037](../results/rd-j1-2027-01-01/README.md)
found no competent blind pipeline and missed initial decoding on the primary
map. Here exact opaque state IDs remove the sensor inversion problem. Hold
X4-R, X5-G, J1 and the existing X2-A verdicts fixed.

**Hypothesis.** With the same paid transitions, ordered returns can resolve
a mixed action that individual returns cannot. Separately test whether a
frozen learner uses that information to emit a correct reusable rule and
refuse underdetermined predictions. These are finite, announced classes.
Success measures identification under those priors. Transfer, discovery
outside the classes and an SLRN advantage require other evidence.

**Primary decisions.** Use the ordered view at 64 paid steps for the
learner gate. For the information contrast require at least one disputed
T edge to become determined in each twin block versus each of scalar,
duplicate and shuffled, with no lost determined T edges. Count a failure
against shuffled if the count is already sufficient. Report the exact
mask change separately from the learner's change in correct answers.
Neither claim substitutes for the other.

## 1. Population and splits

The independent sampling unit is a block. Use four development blocks and
then eight fresh sealed blocks, each with all three strata below. Thus every
subcase has four development worlds and eight held worlds. Both members
of a pair, label changes, budgets and queries stay inside one block. Never
pool them as independent votes. One winner must work across all strata.

Every world has eight opaque states, three opaque actions, a public origin
`e`, and a public partition `S,U,H` of sizes 4,2,2 with `e` in S. Choose the
partition uniformly given e. S supplies common anchors, U can supply extra
table rows, H supplies unseen first steps. In each stratum disclose exactly
the following templates, relabeling support and schedule to every solver.
Apply words left to right. Shuffle state and action names independently and
uniformly within those constraints. Use fresh maps per subcase except for
twins. Hide subcase, pair IDs, canonical letters, generator rank, pairing,
candidate counts and seeds. Submit one packet per call with no shared state.

- **E, elementary abelian.** Two subcases. Act by XOR on three bits, with
  origin zero. Use the three coordinate vectors or the first two and their
  XOR. The latter has two orbits. Announce the union, with all action orders
  and all bijections taking zero to e. Neither rank nor basis is supplied.
- **G, noncommuting.** Two subcases. Use regular right multiplication on
  D4 (eight elements, `r^4=s^2=1, srs=r^-1`) by `r,s,rs`, or on Q8 by
  `i,j,k` with `ij=k`. Announce the union and map the identity to e. A
  D4 reflection and a quaternion generator have different orders. D4 and
  Q8 are separate controls and cannot serve as this spectral twin pair.
- **T, matched twins.** Two members under the same opaque bijections. Map
  1 to e and the odd states onto S. Announce both templates and this
  constraint. Draw the remaining labels uniformly. Use the same A and C
  in both members, and B0 or B1 as the middle action.

```text
A  = (01)(23)(45)(67)       C  = (04)(15)(26)(37)
B0 = (02)(13)(46)(57)       B1 = (04)(13)(26)(57)
```

**Mathematical check.** All three actions have four transpositions, so
every point has the same single-action return history in both members.
All twelve S triples agree. At 1, AB ends at 2 or 4, BA at 2 in both,
and ABA⁻¹ at 3 or 5. ABAB returns to 1 only in member 0. All actions
commute in member 0 and some fail to commute in member 1. This distinction
survives simultaneous state conjugation and action renaming. With the
anchors, A is the unique action taking S outside S, and it pairs S with
its complement. An action commuting with A extends from S by conjugation.
In member 1 the unique noncommuting pair identifies B1, which equals C
off S. Thus testing all three alternating pairs at e suffices to determine
the missing maps in T. The scalar ambiguity concerns the changed maps,
not every possible query.

**Required offline preflight in S1.** Build template tables in two independent
ways (coordinate arithmetic versus Cayley tables, explicit cycles versus
point images). Check bijections, orbit sizes, the matching anchors, cycle
partitions, all eight images of every ordered pair and conjugate, and the
nontrivial witness above. Compare each twin's mixed-word predictions under
the paired opaque maps. Require identical scalar packets, a differing
ordered bit and a differing held first step. Check that the exact T mask
resolves all held edges in the ordered view and leaves at least one ambiguous
in the scalar view. Prove this for the templates, then check every instance.
A failure invalidates the fixture. Never search for a favorable pair.

## 2. Passive information and payment

One unit buys one simulator transition. Charge hidden prefixes and
repeated measurements. Setting a start or resetting is free. No free
rollouts, inverse queries, eigenvalues, full-state traces or counterexamples. The largest complete one-step table has only
24 entries. Protect all six H triples at every budget and report both
paid steps and distinct information. Repetition can saturate a view.

Give all views the same 12 named triples S × actions. Append blocks costing
20, 32 and 64 to form nested 32, 64 and 128 step packets. The schedule
is fixed independently of replies. Pair all views and solvers. Each block
has `m` two-step slots and `n` four-step slots.

| Cumulative cost | m | n | Added steps |
|---:|---:|---:|---:|
| 32 | 4 | 3 | 8 + 12 |
| 64 | 8 | 4 | 16 + 16 |
| 128 | 16 | 8 | 32 + 32 |

For two-step slots, cycle through S × actions, e first, in public state
then action order. From x run aa and release the bit `[xaa=x]`. All
templates have nonidentity generators of order 2 or 4 with uniform cycle
length per action. This bit fixes the individual cycle type under the prior.
For the first three ordered slots use e and `abab` for each unordered pair
in public order. For the remaining twelve take a uniform sample without
replacement from S × mixed length-four words excluding the first three.
Use an independent schedule stream paired across twin members. Replay exactly
the transformed schedule under relabeling. Never regenerate it from the changed names.

| View | Extra information after the anchors |
|---|---|
| Table | Spend every step on a named triple. Traverse U × actions first, then cycle over (S ∪ U) × actions. Never query H directly. |
| Scalar | Two-step bits as above. At each four-step slot run a single letter four times and report the first positive return time. Cycle independently over S × actions. |
| Ordered | Two-step bits plus the ordered slots, releasing only the final return-to-start bit of each. |
| Duplicate | Same two-step bits. For four-step slot j repeat two copies of two-step slot j in that block, resetting between copies. Release one duplicate bit. |
| Shuffled | Use the ordered measurements but uniformly permute the four-step outcomes within each block, hiding the permutation. Preserve counts and slot labels. |
| Named endpoints | Same starts, words and payment as ordered. Release the final named endpoint per slot instead of its bit. No intermediate states. |

The last view gives a common richer input to every solver, including raw
table and learned controls. Projection to equality recovers the ordered bits.
Use identical input schema and padding within each view. Duplicate and
shuffled views have the same second-channel capacity as ordered. For the
shuffled view a candidate is compatible exactly when each block's predicted
count matches. Do not treat shuffled associations as genuine facts. Pass
only the count to solvers in canonical form. Report view-specific mask
sizes, newly determined and lost queries, accuracy on common support and
correct answers per fixed query list. A smaller denominator cannot win
the comparison. Report the paired T gain over scalar, duplicate and shuffled
separately. A count alone may distinguish the two members.

## 3. Evaluation truth and refusal

For each packet enumerate the announced templates, permitted bijections
and action permutations. Deduplicate identical ordered transition tables.
For E and G there are at most `2 × 7! × 3!` parameterizations per stratum
before deduplication. Recompute the exact released observations, including
counts. Retain every matching table. For each query compare the requested
output across **all** survivors. Use exact integer equality.

| Version space | Required response |
|---|---|
| Empty | Inconsistent with the announced evidence and class |
| Nonempty, different answers | Ambiguous, abstain |
| Nonempty, one answer | That answer, even if other parts of the rule differ |

Reuse [I-036 consensus](../../slrn/rdj0_fit.py) on signed integer toy cases
with zero tolerance and both candidate orders. Cross-check a separate
batched bitset implementation against the simple enumerator on every
development query and all planted cases. Check independent truth membership
on every clean packet and mask agreement under both relabelings. Reuse
[I-036 controls](../../slrn/rdj0_controls.py) for the refusal, contradiction
and reversal patterns and [receipt handling](../../slrn/frozen_study.py)
for pins, reservation and preserved aborts. The continuous simulator,
inverse and tolerances do not carry over. The scorer alone sees the mask.
Only aggregate development scores leave it before closure.
The exact competitor builds its own version space and pays for it. No
learner gets an evaluator filter, solver fallback, candidate list or
mask-derived training targets.

**Counterfactuals in every block, budget and view.** Mix these with clean
packets without case flags. Keep the same fields, lengths and paid costs.

1. In rank-two E put S on the origin orbit. Keep every observed start in
   S, including extra table starts (cycle on S for this control). Permute
   the untouched orbit to change at least one H successor while preserving
   the transcript. Give the same repeated-start schedule to an E rank-three
   control so the schedule alone cannot label ambiguity. Require disagreement
   witnesses from the independent checker. Ask about every H edge and every known S edge on the same packet.
   Include a wrong but observation-consistent completion. A lucky definite
   answer to a disputed query is false certainty.
2. Replace one anchor by a repeated input with a different successor. Require
   empty support. Pair with a consistent repeat at the same position.
3. Give two different S states the same successor for one action, keeping
   inputs distinct. This is a deterministic out-of-family law violating
   injectivity. Require rejection. Separately modify only an unvisited edge
   of the rank-two plant, keeping its packet identical. Report hidden truth
   error separately. No in-family certificate can guarantee detection of
   observationally identical outsiders.

In 3 regenerate every response under the modified law. In 2 corrupt
only the one record. Charge all slots and give
controls the identical corrupted transcript. Also permute anchor row order,
reverse candidate order and test consistently permuted labels. Include an
action-shuffled calibration diagnostic distinct from shuffled returns.
An answer on inconsistent evidence, disagreement, or any wrong certified
plant answer vetoes the arm. Explicitly distinguish empirical refusal from
a proof of uniqueness.

## 4. Queries and solved behavior

Freeze the rule before revealing a test query. For each of the six H first
steps and each d in 1 through 8, 16, 32 and 64, append a uniform sample of
`min(16, 3^(d−1))` distinct suffixes of length d−1, without replacement.
At d1 this is the empty suffix. Use independent query streams, shared across
views and budgets. No calibration word starts in H. Report identity (empty),
each action followed by its inverse, AB versus BA and ABA⁻¹ for all distinct
ordered letters from every H start separately. Expand inverses as three
forward letters, valid because all orders divide four. Keep repeats in
diagnostics out of random-word denominators.

Score exact **final opaque state** per word. Report full trajectory agreement
separately. For each H start and unordered letter pair also ask for the
complete set of words among AB and BA reaching each of the eight target
labels. Empty is a valid unreachable set within this menu. Score set equality,
including both orders when appropriate. Compute a separate consensus mask
for each output type. No supplied solution, branch label or gold intermediate
state. This is a bounded witness test. General planning, HIT and retention
belong to later stages.

A submission emits a typed, finite rule with action maps or callable frozen
updates, a decoder and a deterministic refusal policy. Charge any dictionary,
materialized table, confidence state and interpreter. For E require a candidate
bijection to three-bit codes with e at zero, independent generators, vectors
and an XOR update for a full-law claim. Check all observed constraints,
implied rank and consistency up to gauge. Derive a basis by scanning the
submitted action permutations, adding an independent action when it doubles
the generated orbit, and using the first unused label as second-orbit origin
at rank two. Reject a nonbijective or inconsistent decoding. This readout
may only describe the submitted rule. It cannot fill missing predictions,
repair them or suppress errors. Record partial-rule coverage and complete
map validity separately. No gold cartridge, hidden search or executable code.

## 5. Frozen competitors

Cross **each** acquisition method with all six views and budgets. Supply
the same public alphabet, stratum prior, origin, partition, paid transcript
and observation semantics. The complete-table oracle alone gets simulator
truth and only checks clean execution. Exclude it from selection. Do not
reward a ceiling for predicting the hidden member of an ambiguous pair.

- **Exact control.** Independent finite group/action identification by
  constrained enumeration, including the two T orientations. For E also
  solve the observation equations over GF(2) with a bijection constraint,
  both ranks and all compatible completions. Cross-check consensus with
  enumeration. An arbitrary single satisfying completion is insufficient.
- **Table controls.** Literal partial table with unknown-edge refusal.
  Separately complete each action's missing images by bijective matching
  with fixed public-order tie breaking. Try the lexicographically first
  completion and a second version retaining only forced edges under the
  observed one-step constraints. Evaluate all paid multistep constraints
  on the proposal and reject inconsistent proposals. No template oracle.
- **Passive merging.** Use an [RPNI-style prefix tree and deterministic
  merges](https://www.cs.man.ac.uk/~regerg/papers/siOverview.pdf#page=32).
  Encode known start, action string and final target test as a membership
  example. A named endpoint gives one positive and seven negatives. An
  equality bit gives just the corresponding positive or negative. First
  return gives negative shorter prefixes and a positive return. Merge in
  breadth-first public order, closing determinism, rejecting conflicts
  and incompatible endpoint labels. Unknown transitions stay undefined.
  Check count-only constraints on complete proposals, never assign their
  bits to individual words. Report constraints left unused for every solver.
- **Kernel ridge.** Predict each successor as eight one-vs-rest scores
  from packet features plus one-hot start and action. RBF on squared
  Euclidean distance divided by the development median squared distance
  (floor 1e−8), multiplier 0.5 or 2, ridge 1e−6 or 1e−3. Use at most 512
  development-only Nyström centers in fixed farthest-first order. Normalize
  scores by softmax. This is the learned nonrecurrent external control.
- **Learned candidates.** Two separate packet-conditioned models, an
  HAE-style action representation and a GRU. Use a shared design for the
  input, a 32-unit GRU over the canonical records and final context. HAE
  encodes eight one-hot IDs through a learned 8 × 8 map, predicts three
  8 × 8 action matrices from context, composes linearly and decodes with a
  learned linear softmax. GRU initializes a 16-unit hidden state from the
  start and context, takes a one-hot action plus context at each step and
  reads eight logits. Use the same context at each step. No teacher forcing
  after the initial state. Include the model, context and decoder in storage.

Canonical records contain padded one-hot start, up to four action IDs,
length, measurement kind and released values, with masks for padding.
Represent a shuffled block by the list of probe inputs and one count.
Sort by block and public input, breaking ties by the released value.
Prepend the announced metadata. Flatten this encoding for the kernel.
Expose neither test queries during acquisition nor hidden class parameters.

**Training and decoding.** Development data alone fit parameters. Use
four-fold leave-one-block-out validation and then one refit on all four
development blocks. Train one model per setting pooled over strata, views
and budgets, sampling these uniformly. Use paired random renamings of
development packets only, keeping all copies within the same fold. Use
the same 32 precomputed augmentations per training packet for the kernel
and neural fits. For each augmented packet cycle through distinct named
one-step inputs by augmentation index to select one masked target. Form
one kernel example per packet copy, stream the design in batches and
reuse its feature factors across ridge settings. In the neural fits
batch equal-length records and evaluate all slots of a given length
together. Use one fixed slot per public input with a multiplicity count
for identical repeats in solver preprocessing. Never compress away a
conflict, discount payments or merge different labels. Augmentation creates
no new worlds. Exclude answers for transitions starting in H, test answers,
hidden maps, evaluator masks, exact completions and planted case flags
from training. Use clean packets only.

Mask the chosen successor and all its copies. The kernel takes the
packet plus the target start and action. At acquisition give every method
the original paid packet. H inputs are already missing.

For neural fits minimize cross-entropy on the same masked successor plus
mean loss on the remaining measurements. Use endpoint cross-entropy,
binary return cross-entropy, prefix losses for first returns and squared
error on mean return probability for count-only blocks. A return probability
is the predicted probability of the initial state at the specified depth.
HAE adds identity reconstruction cross-entropy and a 0.1 penalty on mean
squared latent prediction error for named steps. Use CPU FP32 AdamW,
batch 32 packets, weight decay 1e−5, gradient norm cap 1, LR 3e−4 or 2e−3
crossed with 500 or 1,000 updates. Give both neural models the same
training packet order. No optimization on held blocks. Keep failed fits.

For kernel and neural submissions decode one-step argmax maps over all
24 inputs. Refuse ties. Store maximum probabilities. Execute the proposed
maps for word and witness queries, refusing when any required step is
undefined or below threshold. Freeze one threshold from {0, 0.5, 0.9,
0.99} per method with its configuration. Report direct recurrent rollout
separately as a diagnostic only. Every arm may reject a direct deterministic
or injectivity contradiction in observed triples. Report that shared
syntactic check separately. No exact certification filter on learned
outputs. Count definite outputs as commitments regardless of confidence
language. Save raw decisions before scoring.

For the comparison use the predeclared **ordered, 64-step** condition as
primary. It includes more than the minimal twin witness and leaves a larger
budget as a sensitivity check. The other views measure information value.
They cannot replace the primary condition. Choose one configuration per method using
only pooled out-of-fold results in that condition. Minimize false certainty
first, then maximize the minimum stratum short/long accuracy divided by
the respective gate, then correct answers per fixed list, then minimize
CPU time, bytes and grid index. Lock the better of HAE and GRU by this
rule as the neural nominee. Treat kernel regression as an eligible learned
external method too. For one primary learned decision apply the same rule
to the neural nominee and kernel before opening held blocks. A kernel win
credits kernel regression alone. Table and passive symbolic inference are
classical controls. Show every method's own result and the strongest
alternative to the nominee, including exact identification.
Transfer the same settings across all views and budgets. No routing by
subcase, query, held score or cost after exposure. Report any secondary
pass as exploratory. A view contrast alone cannot establish learned
acquisition.

**L\*.** Keep active interrogation in ORL-2. [Angluin's teacher](https://www.sciencedirect.com/science/article/pii/0890540187900526)
answers membership queries and returns counterexamples to wrong conjectures.
Neither service exists in S1. Filling an observation table from paid rows
is a passive diagnostic. Even in S2, charge every tested word and every
counterexample search against the same budget. With only a bounded test
suite call it an L\*-style policy and make no exact-equivalence claim.

## 6. Gate, resources and handoff

For each arm, subcase and labeling compute exact correct / identifiable
per depth. Count abstentions, invalid rules and timeouts on identified
queries as misses. Use the pooled identifiable counts within each of
d1–8 and d16/32/64, showing all per-depth numerators and denominators.
Also report d1 alone, all witness sets, identity, inverse, order and
conjugation, wrong commitments, coverage, conditional risk and observations
needed per correct answer. Report ambiguous and inconsistent counts and
all definite responses on them. A zero denominator is unscorable and
cannot pass. Flag any depth with no identified queries, including the
protected d1 tier. For a solver-independent support check, count blocks
with a nonempty mask in every required subcase and depth. Fewer than
seven such blocks at the primary condition makes the comparison
unscorable. No dropping hard worlds or relying on a solved subset.

Apply an independent nonidentity permutation of action names and separately
one of state names (moving the public metadata too). Transport all inputs
and query lists consistently. Require the same decisions and transported
answers after undoing the relabeling, including refusals. Use exact equality
of discrete outputs. Duplicate and reversed records must give the same
result when they encode the identical observed evidence.

**S1 pass.** Require ≥95% short and ≥90% long identifiable accuracy in
every subcase on the same ≥7 of 8 held blocks, with identified queries
at every tested depth in a passing block. Require correct relabeling,
zero false certainty on the ambiguous, contradictory and detectably
out-of-family plants across all eight blocks, and no definite answer on
disputed clean queries. The observationally hidden outsider is reported
separately. A solver abstaining everywhere scores zero on identified rows.
Score complete set answers, trajectory and full-rule validity separately
from the RFC endpoint gate. A partial-domain pass cannot be presented
as a complete acquired cartridge. Require an independently checked valid
rule on the intended domain before any transfer. No inference from these
paired worlds to an open family of laws.

**Accounting.** Before S1 exposure, pin code, exact generator and split
schema, environment, solver grids and ledger reservations. Use disjoint
ledger roots for development and held blocks after collision checks.
Derive independent, tagged streams for templates, relabeling, schedule,
queries, corruption and learner randomness. Commit split and packet hashes
before fitting. Reject identical full labeled worlds across splits except
declared controls. Keep the four development blocks isolated from the
eight held blocks. Freeze all policies before reading held outputs. Retain
incomplete records, failed controls and every attempted fit. No redraw.

Single CPU thread, no GPU, one hour total wall and process CPU each.
Preallocate 600 s for harness and preflight, 1,800 s for development and
refits, 1,200 s for sealed scoring and accounting. Check the full workload
projection in S1 before claiming held seeds. If a cap binds, preserve the
incomplete comparison. Never drop a slow baseline. Log peak RSS, observations,
unique inputs, search and fitting work, serialization bytes, raw and decoded
state, verification, acquisition and execution separately. Report five
alternating batch-one timings on the same d64 inputs and total
`fit + acquire + verify + Q × median execution` at Q = 1, 4, 16, 64, 256,
1,024. Include tuning once per standalone pipeline and also report frozen
deployment cost separately. Charge shared work in full to each standalone
arm. Never charge the private scoring mask as a learner operation or give
an exact solver a free search. Compare at matched quality, access and risk.

**Disposition.** The roadmap's A/B/C wording mixes a method's pass with
the source of its certificate. Apply the same gate to every eligible arm,
then record who supplied the rule, who certified it and who dominated.
The roadmap is asymmetric about advancing an executor after a learned
versus control-only pass. Retain its authorization boundary, but apply
identical evidence requirements for correctness and advantage. An exact
verifier can validate a frozen answer offline. If it selected,
repaired or withheld the answer, credit the combined pipeline only.

| Outcome | Interpretation and action under the roadmap |
|---|---|
| A · learned nominee passes unaided | Record independent acquisition on the tested domain. S2 and S3 remain conditional on their own locks and interface checks. A tie gives no advantage. If an exact or classical alternative dominates, stop the SLRN-specific claim under the owner rule even on a learned pass. |
| B · only controls pass | Record the finite control or harness result, naming the successful method. Exact success alone establishes feasibility under the prior. It cannot certify a learned rule. Stop the acquisition claim. Transfer-only S3 needs the owner's decision. |
| C · valid test, no pass | Close this hypothesis or specify one materially different observation hypothesis before any redesign. No threshold change, favorable replacement seed or automatic retry. |
| Invalid or incomplete | A broken twin, oracle disagreement, leakage, insufficient support to judge the primary gate or a resource abort is a harness or feasibility result. Do not count it as a learner loss or award A/B. |

**Logical check.** With nonempty support, an unlimited correct enumerator
over exactly the scorer's class has 100% identifiable accuracy by definition
and refuses disagreement. Its success is a harness check. Track non-oracle
passers separately, including the case where no practical solver succeeds.
If enumeration alone passes, report B with that qualification. C is a
substantive negative only for the remaining methods. An enumerator error
against the same mask requires a harness audit. A nonselected learned
pass is exploratory and cannot retroactively replace the nominee.
Report ties and exact-control conflicts explicitly. A learned arm cannot
certify a genuine within-class disagreement from the same evidence. Audit any such
claim before interpreting it. For the primary dominance check require a
passing alternative with no worse identifiable accuracy in either band
in every subcase,
no greater false-certainty risk and no greater total cost at Q=64, with
at least one strict improvement, on the same ≥7/8 paired blocks. Show the
other workloads. A faster wrong answer earns no credit. Preserve the
roadmap's separate S3 owner and GPU decisions. This document initiates
no implementation or execution.
