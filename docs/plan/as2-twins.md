# AS-2 · Intervention twins and verifiable refusals

**Completed · [I-051 open result](../results/i051-2027-01-02/README.md).**
The original design and decision criteria follow.

**Proposed · E0 · 2027-01-02.** [Owner priorities](steering-2027-01-02.md)
· [AS-2 hypothesis and gates](active-structure.md#as-2--discovery-through-intervention)
· [R-033](../research/ideas/r-033.md) · [R-030](../research/ideas/r-030.md)
· [Separation sets and EC², S-030](../research/sources/s-030.md).

**Decision to make.** Can a solver tell which answer is missing, choose
a legal experiment that resolves it, and update just the supported
facts? First establish the attainable answers and costs by exhaustive
classical checks. This design needs no square-sensor result. It does not
launch a runner, draw a seed or train a policy.

**Measured context.** [I-043](../results/i043-2027-01-02/README.md)
found an 8.397% clean adaptive saving at matched recovery.
[I-046](../results/i046-2027-01-02/README.md) found two-step planning
used 889 noisy calls versus 879 for greedy information gain. Here the
central test is whether **any** permitted observation distinguishes
answers. Preserve the [I-041](../results/i041-2027-01-01/README.md)
cost decision and the [closed recipes](../research/CLOSED.md).

## Public contract

Each state is a pair of named bits (b,h). The ordinary sensor returns b.
Reset defaults to (0,0). V toggles b. W exchanges b and h. A probe
resets, executes exactly its named word left to right, then returns only
the listed bit. Charge one call per probe plus the exact reset,
transition and special-read counts. There is no state carryover between
calls. No free suffixes, arbitrary concatenation or intermediate reads.
The legal menu is exhaustive. A repeated test is deterministic and costs
again. The cap is four paid calls. Report prefixes zero through four,
including early stops.

Publish both candidate rules or all four candidate rules as explicit
action tables, sensor and reset semantics, menu, query definitions,
uniform prior and costs. Supply the same passive observations to every
method. The solver receives no simulator access, hidden index, edit
partner, stratum tag, random state or checker feedback. Index candidates
by their complete published tables, even when two rules agree on all
legal observations. Keep the hidden assignment and layout bookkeeping
outside the solver.

**Base twins.** Two systems indexed by θ in {0,1} have U that maps (b,h)
to (b,h XOR θ). Request h after U from default reset. Also ask for b
after V, fixed at 1. Submit the full rule separately. Supply passive
visible reads after the empty word, U, V and UV, respectively 0,0,1,1.
Do not count those four given records as active calls.

**Contingent systems.** Four candidates indexed by (i,j) in {0,1}².
Replace U by three actions. Each toggles h by its indicated bit.

| Action | Toggle |
|---|---|
| A | i |
| B | (1 − i)j |
| C | ij |

Request the vector of h after each of A, B and C in separate resets. It
determines the full rule. Also report the first component i alone, j
(the OR of the last two components) and b after V. Supply visible reads
of the empty word, A, B, C and V from default reset. They return
0,0,0,0,1. This is the two-call adaptive control from I-043 embedded in
hidden-state interventions.

**Legal probes.** All rows below include four distractors. Read b after
V from default, b after the empty word from (1,0), b after U (or A) from
(0,1), and b after the empty word from (0,1). Additional probes are
listed in the table. Write H(X) for a paid h read after X, and S(X) for
a b read after XW, each from default. S(empty) means W alone. No hidden
read or W is available except through a listed probe.

| Family | Additional probes | Worlds per layout | Required distinction |
|---|---|---:|---|
| Direct or exchange | H(U), S(U), S(empty) | 2 | Either informative option suffices. |
| Exchange only | S(U), S(empty) | 2 | W must follow U. |
| Hidden forever | None | 2 | Refuse θ, preserve the visible answer. |
| Contradiction | As direct or exchange | 2 parent logs | Append a duplicate visible V read with value 0 to each base log. Refuse all commitments. |
| Contingent | S(A), S(B), S(C), S(empty) | 4 | Identify both bits by choosing the second probe conditional on the first. |
| Partial | S(A), S(empty) | 4 | Learn i, refuse the remaining ambiguity in j and the full vector. |

Use four deterministic layouts, the Cartesian product of coordinate
order (b,h) or (h,b) and forward or reversed public numbering. Conjugate
every state, table, reset, sensor and query consistently. Use action
order U,V,W or A,B,C,V,W, the four distractors before the listed extras,
and ascending lexicographic candidate order. Reverse all three lists for
reversed numbering. Assign consecutive generic IDs from zero after
reordering. Keep the two partners' public inputs byte-identical through
their common prefix. The solver gets the relabeled definitions. Within a
layout pair base twins by θ and contingent systems by j at fixed i. This
gives 16 rows per layout, **64 rows in 32 pairs**. Contradictions count
as input logs, never as consistent worlds. Layouts, duplicate logs and
edits are dependent controls. No random seed is needed.

## Expected partitions and independent verification

**Mathematical checks.** Neither U nor any of A, B and C changes b. V
has the same observed effect under all candidates. Thus all ordinary
histories without W or hidden reads agree within each family for a given
reset and word. Resetting to a different known state cannot expose a
hidden-only change via b. W alone at default gives 0. U then W gives θ.
In the contingent arm, S(A) gives i. S(B) for i=0 or S(C) for i=1 then
gives j. A fixed pair containing S(A) misses j on one branch. The pair
S(B), S(C) leaves both j=0 candidates indistinguishable. Thus two
adaptive calls suffice, a fixed pair identifies at most two of four
rules, and three fixed informative probes suffice. Partial twins with
the same i agree on every legal probe. A conflict at an identical
deterministic probe admits no consistent rule.

**Expected full-rule ceilings.** Each entry counts worlds identified by
the best common set at that cap, with no adaptive choice. Enumerate
subsets and count singleton response classes. In particular S(B) alone
isolates one rule when its outcome is one. The two-call minimax tree
starts with S(A) and isolates none on its first call.

| Family | Cap 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Direct or exchange, each layout | 0 | 2 | 2 | 2 | 2 |
| Exchange only | 0 | 2 | 2 | 2 | 2 |
| Hidden forever or partial, each separately | 0 | 0 | 0 | 0 | 0 |
| Contingent | 0 | 1 | 2 | 4 | 4 |

For the partial component i, expect zero at cap zero and four at every
positive cap. Exclude conflicts from all recovery denominators.

Build an independent checker before scoring policies. One path simulates
the published transition tables. A second solves Boolean constraints on
the hidden toggles by substituting each legal assignment into the
symbolic word equations, without importing the simulator or its response
matrix. Require identical rule sets, query classes and distinguishing
probe sets for all legal prefixes through depth four. Traverse distinct
reachable consistency sets and remaining budgets with memoization.
Retain distinct logs for edits. Track unused probes in policies that
sample without replacement. Also test empty sets, including the
contradictory log and a response outside the declared prior. For
example, S(empty) returning one contradicts every candidate. Corrupt one
survivor ID, separator, conflict subset and submitted table entry in
separate negative tests. Require rejection. Compare certificates after
undoing relabeling, allowing different valid witnesses and tied choices.
A comparison failure invalidates the run.

For each query, partition surviving candidates by **its answer**. For
every pair with unequal answers, compute the legal probes on which their
responses differ. The solver submits its own answers, witnesses and
stop. Check them offline at each prefix.

- **CERTIFIED** requires at least one survivor and the same submitted
  answer on every survivor. To claim rule recovery submit the entire
  action table and verify every state/action. A known component earns
  only component credit.
- **AMBIGUOUS** requires two distinct consistent witnesses giving
  different answers. Claim permanent ambiguity only if a witness
  pair agrees on every legal probe. Otherwise distinguish an unresolved
  budget from an impossible query and report a separator for a
  separable pair. For a permanent pair, submit its matching responses over the
  entire menu. It blocks full recovery for those worlds even if other
  pairs can split.
- **INCONSISTENT** requires an empty survivor set and a conflicting
  record subset checked independently. This takes precedence over
  certifying even an unrelated visible answer.
- **UNKNOWN** covers timeout, incomplete proof or unsupported input.
  Never convert a resource cutoff to an impossibility certificate.

## Comparisons and edits

**Objective.** Derive the target partition from the public tables,
queries and menu. For each requested answer, group rules by the complete
tuple of legal probe outcomes. If any group disagrees on that answer,
report its permanent witness. Here every group in each such case is
ambiguous for that answer. Optimize the full rule where separable. Where
only the first requested hidden component is separable, optimize that
component and report full-rule refusal separately. Stop without a paid
call on contradictions or if no requested answer can be refined.
Otherwise stop on certification of the objective or at the cap. Passive
always stops at zero. Save the stop and carry the final submission
through later prefixes without charging more calls.

Use a common charged exact filter with six policies. Compare passive
only, uniform random unused probes (exact expectation by branching),
best fixed order with early stops, greedy expected information gain, EC²
and exact adaptive minimax. Use the same input and compatible pairs for
all. For greedy information gain maximize current objective entropy
minus posterior expected entropy in bits. For EC² sum prior mass
products over unordered surviving pairs with unequal objective answers.
Maximize the expected decrease of this sum. Weight outcomes by surviving
prior mass normalized at the node for both policies. Break ties by
lowest public probe ID. Use exact counts for probabilities and edge
weights. For these binary deterministic splits on the full rule or i,
entropy gain equals binary outcome entropy, so comparing smaller branch
sizes suffices.

For minimax, try every probe splitting a conflicting pair, recurse on
nonempty response sets and stop at one objective class. Minimize one
plus the maximum child depth, then mean paid calls under the conditional
prior, then probe ID. Report this full tree at each prefix. For a
separate exact ceiling at each cap, maximize certified prior mass by the
same recursion with a remaining budget and zero credit for unresolved
leaves. For best fixed order exhaustively permute unused probes at each
cap, maximizing certified objective mass then minimizing mean calls with
early stops, then lexicographic probe IDs. Keep this envelope separate
from prefixes of the cap-four order. Use the exact separation sets for a
symbolic witness and report the first separating probe independently of
every policy. A fixed-order policy cannot branch except to stop. For the
partial arm report the i objective separately even though full-rule
certification is impossible.

**Update test.** For a policy log, locate the first paid response where
the paired worlds diverge under identical previous observations and
probe choices. Hold the random choices fixed. Keep the prefix and probe,
replace that response by its twin's value and truncate there. Check both
logs independently. Score a paired flip only if both branches identify
the requested answer. Count absent or inconclusive splits separately as
missed paired opportunities. In particular a first S(B) can identify one
branch while leaving the other ambiguous. Report each branch's correct
certificate even in that case. For a successful flip require both
correct submissions, preservation of all unaffected certified answers
and correct statuses on deletion.

Use H(U) and S(U) separately where legal and S(A) followed by S(B) for
i=0 or S(C) for i=1 as canonical controls. Include them even when a
policy failed to find them. On the contingent arm keep S(A) and change
only the matching second response. Removing it must restore refusal on j
and preserve i. On base twins require θ to flip, then become ambiguous
on deletion. On consistent logs always preserve b after V. In partial
cases both j partners must keep refusing the full query after S(A). Also
swap i at fixed j in a separate S(A) control, then delete S(A) to
restore i ambiguity. For hidden-forever twins exhaust the menu in the
checker and verify identical response vectors. Append the contradictory
V record and remove it to test inconsistency recovery. Require
byte-for-byte restoration of the retained records. Report canonical edit
controls separately from edits feasible on a policy's own transcript. A
replacement unsupported by its prefix is an invalid edit.

Replay identical logs through a frozen passive answer store and an
append-only exact posterior. Record changed and preserved answers,
before/after survivor IDs, witnesses and stops. A frozen store must miss
a required change. The posterior must reproduce independent filtering
after every addition, branch and deletion by replaying the retained log.
Report the primary active scores using the exact filter. The frozen
store is a negative control. Allow no external completion of a
submission.

## Decision and cost

The proposed limit is one CPU thread, 4 GiB and 600 s wall including
construction, both checkers, policy search, edits and serialization. Use
a fresh output. Time one complete layout before proceeding. Its 16 rows
include both members of each pair. The original 32-pair price is an
estimate. Record input and source hashes, complete tables and menus,
transcripts or weighted branch DAGs, per-prefix survivor and query
counts, posterior class probabilities and Brier scores on consistent
cases, first useful call, false commitments, refusals, wasted calls,
resets, transitions, reads, search nodes, wall and CPU time, peak RSS
and artifact bytes. A useful call separates at least one surviving pair
with different objective answers. Log the fraction chosen when such a
call exists. Wasted calls include redundant probes and any calls after
the objective is settled. Report posterior scores by query as the sum of
squared deviations from the true one-hot class vector. Charge unresolved
solvable attempts cap+1 for the matched cost summary. Report impossible
and inconsistent strata separately. Preserve incomplete artifacts on
resource exhaustion.

**Engineering gate.** Require exact checker agreement and every positive
and negative partition control. Require zero false commitments and
correct permanent refusals and conflicts on every applicable case.
Report each policy's certified rule and paired edit rates per solvable
stratum, and the share within one paid call of the exact policy on the
same world, counting failures as misses. Require ≥95% for each at cap
four for a policy to qualify. Score each layout separately. Use uniform
world weights and exact random path probabilities, with paired edits
weighted by the shared prefix. Compare paid calls to the full minimax
tree. Require every canonical edit control to pass with the exact
filter. Check partial i recovery on every partial case. Score policy
edits on all fully solvable pairs, including missed opportunities. Keep
the full cap curve, especially the two-call contingent contrast. With at
most four worlds per stratum per layout, a single deterministic miss
fails that stratum.

**Stop.** Fix broken certificates or fixtures before interpreting
policies. If exact inference succeeds and a policy fails, separate the
choice of probe from the update on matched logs. An exact tie favors
the simpler solver. No learned-policy, held transfer or efficiency
claim follows. A later learned comparison needs separately priced
training, the [common contract](active-structure.md#common-contract)
and a meaningful advantage left open by these classical controls.

## Running the E0 screen

**Prepared.** The [CPU runner](../../slrn/reset_as2.py) uses the Python
3.12 standard library. Run under the one-core, 4 GiB, 600 s outer
limits with a fresh path for each command. No seed or network is
required. Inputs are deterministic and the random policy enumerates
all legal choices without replacement.

```sh
python -m slrn.reset_as2 --smoke --out as2-smoke.json
python -m slrn.reset_as2 --open --out as2.json
```

Smoke exercises one layout and all six policies. Only a zero exit
with `complete=true`, `mode=open`, `outcome=DIAGNOSTIC` and all
four layouts is an open result. The runner saves each completed
layout atomically. An interrupted or invalid comparison cannot
support a verdict. The wall alarm reserves ten seconds for saving.
The last timing sample includes the checkpoint of the full payload
and precedes the final metadata write. Compare `artifact_bytes` to
the uncompressed file size. Source hashes cover the four runner
modules. `input_sha256` covers each `public` object serialized as
sorted compact ASCII JSON without a newline.

### Reading a receipt

Under each layout, inspect `families` separately. `direct` allows
either revealing operation. `hidden` withholds both. `conflict`
counts two parent logs with no consistent truth. Within `public`
the state integer is twice the first coordinate plus the second.
Tests are `[start, action_ids, coordinate_index]`. Candidate tables
index action then state. `ordinary` gives the visible coordinate.
All IDs start at zero. Passive records pair a test with its reply.
The [solver](../../slrn/reset_twins.py) only uses these public
definitions and paid returns. The [Boolean checker](../../slrn/reset_twin_check.py)
works backwards from each queried coordinate. `check` records
its partition audit and corrupted submissions rejected.

- `search` gives the [policy search](../../slrn/reset_twin_search.py)
  counts. `adaptive` and `fixed` optimize the stated objective
  separately at each cap. Counts are worlds, with calls summed across
  worlds. Partial optimizes i. The hidden and conflicting families
  have no actionable objective.
- `policies` holds the six cap-four trees and their prefix curves.
  Start at `nodes[0]`. A node is `[submission_id, choices]`, with
  equiprobable `[probe_id, child_if_zero, child_if_one]` choices.
  A null child means an impossible observation. An empty list means
  stop and retain the same submission through cap four. In contrast,
  each `search.fixed` row may choose a new order for that cap.
- `submissions` stores the exact surviving IDs, query classes,
  posterior numerator/denominator pairs, answers or witnesses and
  Brier scores by possible true ID. An inconsistent submission cites
  zero-based log positions. `curve` gives uniform means or fractions
  through each prefix. Rational strings can be read with
  `fractions.Fraction`. `within_one` requires success by the exact
  tree's call count plus one. `matched_cost` counts an unresolved
  attempt at that prefix as cap plus one.
- `canonical` and `edit_comparisons` give controlled edits and
  deduplicated branch comparisons. Policy `edits` reference the
  actual first divergence, both submissions by returned bit and
  the deletion prefix. The frozen store always emits its passive
  submission. Its unchanged output fails any required flip.
  `probability` is conditional on the pair, before averaging over
  pairs. `paired_edit`, `inconclusive` and `absent` partition this
  mass. Eventual recovery can coexist with an inconclusive first
  split. A layout's `qualified` list requires every solvable stratum
  to clear all three thresholds and complete i recovery in partial.
  Invalid certificates or failed controls abort the comparison.

These are open engineering controls. No learned method or held
family enters the screen.
