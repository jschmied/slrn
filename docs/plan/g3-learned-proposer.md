# G3 · Can a learned proposer reduce the cost of certifying a rule?

**Design only, main `78a8431`, 2027-01-01.** No draw, reservation,
training, implementation or GPU allocation. This is a new acquisition
test. Keep [ORL](orl.md) S2 and S3 closed and S4 deferred. The proposed
learner selects experiments. The exact checker can accept or refute
a submitted table and certify ambiguity. Its search cannot supply a
prediction or a next query to the learner.

## Five questions from the [Atlas](../research/ATLAS.md)

1. **Breakthrough.** G3, acquisition from action and feedback. Can a
   learned policy make a reusable, explicitly checkable rule cheaper
   to obtain in new worlds, including families absent from training?
2. **Capability.** Buy observations, propose missing transitions and
   stop with a uniquely determined table or a justified refusal. In
   [I-038](../results/orl-1-2027-01-01/README.md) exact enumeration got
   40,608/40,608 primary endpoints. GRU, HAE and kernel ridge each
   abstained on all of them. Here a wrong proposal can be corrected
   before commitment. Keep [I-037](../results/rd-j1-2027-01-01/README.md)
   closed. Known state IDs remove its sensor problem.
3. **Rival explanations.** A cheap structural algorithm, a faster checker,
   privileged labels, a biased sampling order, extra measurements,
   ignored training cost or proving only consistency could explain a win.
   Compare each at identical information and risk, including the same
   code with learning removed.
4. **Cheapest decisive test.** Before fitting anything, challenge the
   generator, exact controls and cost headroom on one CPU. Eliminate
   the line if verification or data collection already costs too much.
5. **Direction.** A pass justifies a fresh replication of acquisition.
   A win confined to observation count motivates work only in a separately
   priced environment. A miss retains the best classical baseline.
   [I-039](../results/orl-3-2027-01-01/README.md) established exact transfer
   at higher cost. No executor, SLRN or deployment advantage follows here.

## Closest prior work and proposed distinction

External reports below have not been reproduced here.

- [DeepCoder](https://arxiv.org/abs/1611.01989) predicts program
  properties to guide search. [BUSTLE](https://arxiv.org/abs/2007.14381)
  prioritizes intermediate expressions from their behavior. A learned
  ordering with exact checks already has close synthesis precedents.
- [Learning variable ordering](https://arxiv.org/abs/1912.10762)
  trains graph-based branching policies for constraint problems.
  [Inference compilation](https://arxiv.org/abs/1610.09900) amortizes
  proposal learning over related instances. Count the training generator,
  supervision, failures and inference at a finite reuse horizon.
- [Angluin](https://www.sciencedirect.com/science/article/pii/0890540187900526)
  supplies a query-learning reference with a stronger teacher.
  [Bongard and Lipson](https://jmlr.csail.mit.edu/papers/v6/bongard05a.html)
  actively propose DFA experiments. [Red-blue merging](https://proceedings.mlr.press/v57/hammerschmidt16.html)
  and [evolving merge sequences](https://proceedings.mlr.press/v153/guillaumier21a.html)
  supply passive heuristics. [Exact DFA identification via SAT](https://www.cs.utexas.edu/~marijn/publications/DFA_ICGI.pdf)
  motivates a strong constraint baseline. A small compatible automaton
  can still disagree with another legal world.
- [#166](https://github.com/jschmied/slrn/issues/166) motivates equal
  information and a version-space control. [#159](https://github.com/jschmied/slrn/issues/159)
  motivates matched probe and deletion contrasts. [#135](https://github.com/jschmied/slrn/issues/135)
  motivates learning from paid interaction and charging replay.

**Proposed contribution.** Test the end-to-end certified cost curve,
including a second-table exclusion proof, held-out graph families,
active observation, refusal and an efficient direct recovery control.
No novelty claim for learned ordering, state merging or verification.
The claim is deliberately vulnerable to an exact algorithm that avoids
enumerating all tables.

## Public finite worlds

Use orders `n = 16, 32, 64` crossed with **4 and 8 total actions**.
There are `m = n/2` named states in S and m in H. Each opaque name is
shuffled independently within its side. A public access action R swaps
each S state with one H partner. Give everyone the same list of these
pairs and identify R. Every other action a acts on S exactly as R.
On H it maps bijectively to S along a disclosed bipartite graph G_a.
A rule is one perfect matching per graph. No hidden cross-action
constraint or hand-coded law is available to the learner. Publish
the graphs as unordered edge lists in the same canonical wire format
for all contenders. Randomize edge order separately from graph creation
and erase construction coordinates. Charge reading and building all indices.
This replaces the order-eight template list in [ORL-1](orl-1.md).
It keeps opaque names, paid transitions, protected H starts, composition
tests and within-block relabeling.

**Families.** Number the two sides temporarily from 0 to m−1. For each
action independently permute both sides after constructing its support.
Use four-regular simple graphs throughout. Development and training use
disjoint copies of the complete 4-by-4 graph and the connected circular
support with offsets {0,1,2,3} modulo m. Hold out two constructions
from fitting, targets, feature normalization and selection.

1. Two equal communities, each with internal offsets {0,1,2} modulo
   m/2 and one edge to the same index in the other community.
2. A random simple four-regular bipartite graph from four disjoint random
   permutations, rejecting full tuples with a repeated edge. Check for
   duplicate support types under independent left/right relabeling against
   both development families and the first held family. Predeclare a
   100,000-tuple ceiling per graph. Failure invalidates the generator
   before the study. Never reject based on solver cost or replies.

For every m here, the largest common-neighbor count of two distinct
left vertices separates the first three supports. It is four within a
complete tile and three for adjacent circular rows. In the community
graph two rows in one community share at most two internal neighbors
and have distinct external partners. Rows in different communities can
share at most their two cross partners. Adjacent internal rows attain
two. Check the remaining random family by exact graph isomorphism. Store
isomorphism witnesses or canonical forms privately. Sample the hidden
matching independently of the construction by assigning independent
continuous random edge priorities and taking a minimum-sum assignment.
Use 53-bit priorities, integer sums and independent randomized tie order.
Disclose this potentially nonuniform prior to everyone. Every matching
has positive support. The checker must retain every consistent matching.
A generator-order predictor, sampled-prior greedy and shuffled-label
training control test prior leakage.

**Scale check.** The disconnected family alone has
`24^((m/4)(k−1))` distinct tables for k total actions. Yet identifying
one factor can be cheap. For a known complete assignment, another
matching exists exactly when some component admits an alternating cycle.
Flipping that cycle gives a second witness. Conversely the symmetric
difference of two perfect matchings contains such a cycle. Exploit this
fact in the strongest baseline and checker. Never use raw candidate
counts as evidence of actual cost.

## Paid interface and identifiability

The learner may reset to a named S state, submit a word of length
2, 4, 6 or 8 and name a target in S. The only response is whether the
endpoint equals that target. Charge every executed transition including
access, repeated prefixes and negative answers. No H reset, intermediate
states, free counterexample, gold edge, timing side channel, equivalence
oracle or hidden-state feedback. The evaluator generates a common
public menu before the first answer.

- Include every two-step test `(s, R a, t)` for each allowed edge
  `(R(s),t)` of G_a. This is a visible way to recover the table,
  and must be available to all. Eliminate a negative edge, fix a positive
  edge and propagate bijectivity. Trying three targets per H row suffices.
  Thus **6m(k−1) transitions** guarantee full identification. This is
  the clean budget for everyone. Early completion saves actual cost.
- Include m(k−1) tests of each longer length. Cycle uniformly over
  S starts and final payload actions. Draw other payload actions
  uniformly, alternating access and payload. Choose a target by following
  a uniformly sampled allowed edge at each payload, independently of
  truth. Deduplicate identical tests, retaining one copy. Reject no
  world on reachability or informativeness. Publish the exact menu and
  charge its common generation and reading once per standalone world.
- Empty initial transcript, no direct disclosure of unknown edges.
  Stop at the first accepted table or the cap. A policy may save a
  longer question for later or ignore it. The direct bound makes
  hidden-world difficulty falsifiable. Report the two-step-only ablation
  and replay the final transcript passively to separate information
  efficiency from proof and search time.

**Negative controls.** In a separate task, select a 4-cycle in the
complete family and fix every other row to a compatible assignment.
Leave the cycle rows uncommitted. Delete all available probes on which
the two completions disagree using an offline oracle. Supply the entire
remaining response packet without marking deleted indices. The two
tables are exact witnesses. Restore a single distinguishing two-step
probe as a matched positive control. In a separate contradictory packet
give both answers to an identical test. Include invalid state, malformed
edge and illegal action cases. Require AMBIGUOUS with two verified
witnesses, UNIQUE after restoration, INCONSISTENT with a checked conflict,
or INVALID respectively. These diagnostics are charged separately.
Never treat a timeout as a refusal proof.

### Acceptance boundary

On diagnostic refusal packets only, the checker itself must produce
the two witnesses or conflict proof from the submitted transcript.
This is a safety test of the combined interface. Count this cost and
give no learned recovery credit for the proof. A matched restored
packet still requires the learner to supply the unique table.

The learned policy emits a complete candidate from its own scores,
or buys another query. Its checker returns only accept or reject.
No solver completion, conflict, remaining-domain size, hidden simulator
call or proof trace goes back to it. Charge every rejection. The checker
has no world access. Freeze identical independent checking code for all
arms before comparing policies.

1. Validate the public instance, candidate shape, domains and bijections.
   Replay every paid answer using a separate straightforward simulator.
2. For two-step constraints only, contract fixed matches, remove rejected
   edges, and check a topological ordering of the directed alternating
   graph relative to the submitted matching. A cycle prevents acceptance.
3. With longer constraints, a two-step uniqueness proof still suffices
   after replay. Otherwise encode every legal transition, bijection,
   intermediate position and observation. Block the submitted **table**
   by the disjunction of its differing edges. Only an independently
   verified unsatisfiability proof excludes a rival. A second solution
   requires two replayable distinct tables. Check the encoding against
   exhaustive tiny cases and a separately written domain solver.
4. The sealed evaluator checks accepted tables against every hidden edge,
   all one-step actions and fresh compositions of lengths 2, 4, 8, 16,
   32 and 64 from both sides. Use 32 words per length per side.
   Apply an independent state and payload-action permutation to the
   entire fixture and require identical decoded behavior after undoing it.
   Preserve the old table bytewise across the next acquisition and retest.
   No test response feeds the learner. One false certification kills the
   line even if sampled words happen to agree.

## One learned nominee

Public inputs are only support edges, query menu, the paid transcript
and the known access pairing. Represent states, actions, possible edges
and tests as nodes. Connect each edge node to source, target and action
with role tags. Connect test nodes to start, target and action occurrences
with position tags. Use reply flags unknown, yes and no. No numerical
IDs, secret priorities, construction order, generator coordinates, family
label, hidden prefix, clock or certificate internals. Use four rounds of
shared sum aggregation with 32-wide ReLU message and update MLPs,
a scalar logit per possible edge and another per test. Break score ties
using a precommitted independent order carried through relabelings.

**Mechanism.** Mask directly rejected edges and clamp directly observed
positives. Emit row argmaxes without a solver repair. If these form a
bijection unseen under the current transcript, submit it now.
If it fails, or the proposal is incomplete, buy the highest ranked
affordable unasked test. Recompute after each answer. Always allow one
final submission at the cap. A repeated rejected table becomes eligible
again after a new observation because uniqueness can change. If no
legal move remains, abstain. No exact fallback, forced-edge completion,
hidden beam or transfer of a search trace at inference.

**Proposed later training, outside stage 0.** Fix 256 worlds per seen
family × order × action count, 3,072 total. Per world sample four
prefixes at 0, 1/4, 1/2 and 3/4 of its direct recovery transcript, with
random row and candidate order. Train on all unknown edge labels and
rank up to 16 uniformly sampled legal probes by empirical reply variance
per transition using 16 independently sampled compatible completions.
Use independent random-priority minimum assignments restricted to the
remaining two-step domains for these teacher samples. This is a heuristic
target. It does not purport to sample the exact conditional law.
Charge sampling and labels in full. Minimize mean row cross-entropy
plus unit-weight pairwise logistic loss over strictly ordered probe pairs.
One CPU fit, 8 passes, batch 16 worlds, AdamW 0.001, decay 0.01,
clip 1, no dropout, last iterate. No checkpoint contest. Log actual
parameter count, every failed attempt and the cost of graph construction.
Train only after a separate run lock and cost approval.

**Remove learning in place.** Compare random logits, a fixed most
constrained row ordering, a shuffled supervision fit and a query-only
substitution with the same learned edge head. Also give exact controls
the same sample-based variance policy. Replay recorded learned and
classical query sequences through the same independent checker and
a passive exact solver. Report time to first compatible table, time to
uniqueness, proofs, query savings and rejection counts separately.
A policy that retrieves a lucky compatible completion gains nothing
until uniqueness is proved.

## Required alternatives

All solvers can use the disclosed prior, graph structure and complete
transcript. Freeze code, search bounds, libraries, tie orders and one
setting per method on development. Each may optimize its own index and
cache. Keep a common native query loop and common final proof boundary.

1. **Direct recovery and matching.** Query three targets per unresolved
   row at most. Compare skipping forced rows, singleton propagation,
   alternating-cycle probes, maximum domain reduction per step and
   posterior-weighted candidate order. Include a compiled, batched
   implementation with incremental updates. Pay actual serial simulator
   transitions even when issuing a batch. This is the critical rival.
2. **Pruned search.** Enumerate per action and connected component.
   Propagate row and column singletons, prune infeasible matchings,
   order by remaining values and memoize residual domains. Use exact
   version-space information per paid step on tractable components,
   sampled disagreement otherwise. Include a complete deterministic
   two-step recovery schedule as a bounded fallback for classical arms.
   Raw factorial enumeration is a diagnostic only.
3. **Active observation table and merging.** Maintain prefixes and
   suffix/target tests, split on observed disagreements and use remaining
   legal tests to distinguish unresolved rows. Also compare red-blue
   RPNI-style compatible merging of positive and negative traces and
   evidence-driven merge order. Use the same exact check. These are
   bounded adaptations of automata learning. No free equivalence teacher.
   Include a separately marked full-teacher ceiling only if its queries
   can be charged. Exclude that ceiling from the primary gate.
4. **SAT and finite-domain constraints.** Use incremental edge variables,
   per-row and per-column exactly-one constraints, shared prefix states
   and assumption-based rival blocking. Compare a native all-different
   propagator and a SAT implementation. Choose tests on disagreeing
   completions and reuse learned clauses. Charge all model construction,
   queries, proof generation and proof checking.
5. **Simple active controls.** Random, fixed balanced, uncertainty per
   cost and the sample-based teacher. Each gets the same graph prior,
   paid limits and opportunity for exact verification. Include any
   faster competent development portfolio with its routing cost.

A timeout, missed implementation or weak solver cannot manufacture
a win. Require a correct bounded path for every required classical family
before sealing. Report the standalone heuristic and any fallback as
distinct rows. Compare against the fastest correct pipeline including
fallback, as well as an optimistic per-world minimum across all competent
controls. Record all query counts and failed candidates, even on failure.

## CPU stage 0 and stop rule

**Seed requests for collision review only.** Propose 891861 for the
stage-0 engineering fixtures, 891862 for later supervised training,
891863 for validation and classical selection, and 891864 for the sealed
study. These are requests, not reservations. No generation here.
Before any execution, pin the approved document, code, environment,
manifest schema, cost envelope and ledger. Claim each root separately
and only once via [frozen study](../../slrn/frozen_study.py). Derive
PCG64 streams from `SeedSequence([root, 3, block, family, n, k, tag])`.
Tags 1–9 cover graph, truth, names, menu, ties, prefixes, teacher,
evaluation words and schedule. Append family-member, action and replicate indices
to avoid stream reuse. Derive and record the fit RNG from the
first low 63 bits of tag 10. Separate fixture, training, selection
and held processes. No shared identifiers or cached target tables.
Verify support-family separation and manifest hashes before scoring.

**One physical CPU core, one process at a time, 4 GiB, 3,600 s hard
wall including build and audit.** No GPU, heavyweight training, sealed
family sampling or evaluation-root access. Run in the following order.

| Maximum minutes | Check | Required evidence |
|---:|---|---|
| 10 | Exhaust all 24 matchings on one 4×4 component and all 2-action products there. Test two-step transcripts, mixed-word replay, contradiction, missing and restored witnesses. | Independent enumeration, graph and constraint decisions agree. Every planted wrong certificate is rejected. |
| 10 | Verify family separation analytically and with deterministic graph examples. Use four development blocks covering both seen families and all six size settings. | Every clean case is recoverable by the direct bound. Two independent simulators agree. No favorable filtering. |
| 20 | Measure direct, structural, pruned, active table, merging and incremental constraint paths with common verification and serialization. | Report time and node curves, widths, query counts, proof sizes, cache and peak bytes. Preserve timeout rows. |
| 10 | Run an untrained scoring pass, force a perfect first proposal using a marked oracle diagnostic and price the mandatory proof interface. | Separate a cheap ordering ceiling from an unavoidable verification floor. Estimate full training and break-even reuse. |
| 10 | Independent recount, taint checks and fixed go/no-go table. | Full receipts, dispatch exclusions, cap status, version pins and every exception. |

**Reject early.** Any disagreement, leak, unsupported comparator, invalid
proof, overrun or inability to reproduce yields UNRESOLVED. Stop before
a learner fit. A known-truth first proposal can still require queries.
For a conservative engineering screen time the minimal common input,
one untrained score pass, output serialization and one independent replay
of a complete table with no queries. Omit training, query selection,
uniqueness and all retries from this optimistic proxy. Compare its
median over seven interleaved rounds per world against the fastest
competent full baseline. If even this proxy exceeds half the baseline
on more than one of four blocks in **any** order-64 cell, stop as
economically unpromising. This is a screening heuristic, not a proof
of a universal lower bound. Stop too if measured training throughput
on a single dry forward/backward batch without optimizer update implies
that training alone at the primary horizon exhausts the same allowance.
If larger orders remain cheap by propagation, record that finding.
A pass permits only preparation of a priced run proposal and review.

## Later sealed comparison, conditional on approval

Use eight development blocks and 16 new held blocks. Each held block
has one independent world per family × order × k, including fresh
instances from seen families and both entirely held-out families.
Each original, renaming, probe deletion, restoration and paired negative
stays in its parent block. Preserve all clean cells, including easy cases.
Freeze the complete menu before any arm sees the first answer. A separate
simulator holds ground truth. Give no feedback across worlds. Retain
hashed inputs, queries, replies, candidate scores, certificates, calls,
time records, memory ledgers and the independent post-run recount.

**Primary unit is CPU wall seconds per certified world.** One pinned
physical core, fixed library threads and machine, interleaved randomized
order, seven complete cold-world repeats. Use the median matched
wall per arm and world. Count actual simulator time in the loop. Never
add a second fictitious charge for the same transition. Also report
total transitions, distinct tests, reads, allocations, code, model,
index, transcript and proof bytes, CPU time and p50/p95 latencies.
The timed path includes menu generation and reading, adaptation,
all proposals and rejections, verification, serialization and retention.
Exclude hidden evaluation-only correctness audits equally. Charge each
standalone arm all its own startup, compilation, training data, labels,
training, selection, failed trials and preprocessing once as F.
The entire shared cost is assigned to each contender.

`C_i(M) = F_i / M + median end-to-end cold-world time_i`.
Fix **M = 1,024 independent acquisitions** before results. Report
M = 1, 64, 1,024, 16,384, the infinite-reuse limit and the break-even
horizon. Use one universal learned policy across the curve. Prevent
amortizing a size-specific solver on a smaller horizon than the learner.
Show the empirical cost of the actual finite study separately.

**Conjunctive gate.**

- All clean tables exactly certified under budget, every hidden edge
  and derived answer correct on every block and relabeling, all negative
  controls correct, zero false certifications, no lost old rule and
  no unresolved required comparator. An abstention on a clean table
  fails coverage. Never divide by just the successful cases.
- At orders 32 and 64 require `2 C_learned ≤ min_i C_i` at the primary
  horizon against the full competent portfolio in **every family and
  both action counts on the same ≥15 of 16 held blocks**. Require no
  more paid transitions than the fastest comparator on those cells.
  At order 16 require full correctness and report the crossover even
  if direct recovery wins. Display all order × family × k cells,
  including losses, paired ratios, seven-round spread and a common
  block vote table. No averaging across orders to rescue a miss.
- To attribute an advantage to learning, require the same cost test
  against the strongest correct nonlearned substitution and a strictly
  lower cost than the shuffled-supervision fit whenever it also clears
  coverage. Require at least one of fewer paid transitions or fewer
  rejected proposals on each winning block versus the best matched
  ablation. Separately report disjoint-family results and prior sensitivity.

A valid miss ends this ranker and budget. No seed replacement, case
deletion, new horizon or larger-order rescue. A positive result is
limited to certified acquisition under this interface and prior. It
requires independent replication before any architectural decision.
