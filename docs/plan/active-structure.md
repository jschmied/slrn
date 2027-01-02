# Active structure discovery · AS-1 through AS-4

**P0 proposal, 2027-01-02.** [Owner steering](steering-2027-01-02.md)
· [R-033 and evidence links](../research/ideas/r-033.md)
· [RD-J1 analysis](rd-j1-causal-analysis.md). All designs, thresholds
and prices below are hypotheses or estimates. No registration, seed use,
training allocation or permission to expose held data.

The unit of success is a newly acquired rule that survives an independent
check and answers a new question. Report separately what the transcript
identifies, what the learner actually submits and what the executor does
with that submission. A perfect replay of a supplied rule earns no discovery
credit. Give the best direct method the same tools, prior and budget.

## Representation ladder

**Motivation from [I-036](../results/rd-j0-2027-01-01/README.md) and
[I-037](../results/rd-j1-2027-01-01/README.md).** Known inversion and
disclosed classes can work. Blind prediction failed even with many
transitions. Start with the [six-way diagnosis](rd-j1-causal-analysis.md).
Change one information source at a time in a new factorial fixture.
Keep the state, actions, starts and answers paired across sensors.

Use a bounded two-dimensional state on the unit disk, rotations and a
noncommuting rotation/reflection pair. For the continuous group use
angles in a fixed public interval. For the discrete action variant use
two fixed angles and a reflection. Hide action labels by permutation
and a shared change of basis. Include off-centre starts, both orders,
inverse, repeated actions and held products. Reject accidental commuting
fixtures in the **design**, e.g. choose a quarter turn and a reflection
in the horizontal axis with nonzero starts. Include separate identity
and commuting controls. Never condition held inclusion on fit quality.

| Rung | Information available | What changes and what would falsify the diagnosis |
|---|---|---|
| 0 | True coordinates and exact actions | Verify inverse, rollout, invariant and witness checker. Failures are engineering faults. Hide the law next and give full-rank spanning transitions to a fitted linear baseline. |
| 1 | Supplied, well-conditioned invertible linear matrix, then the same matrix hidden | Compare known inversion, direct conjugated operator fit and blind coordinate recovery. A solver may recover the law without recovering the original axes. |
| 2 | Known triangular warp (x,y) ↦ (x,y+αx²), then only the class, then observations alone | Pair the two-channel sensor with an eight-channel embedding containing x² as in J1. Explicit inversion and a disclosed dictionary are positive controls. Remove the extra linear recovery channel to test dependence on it. |
| 3 | Unknown smooth invertible observation map | Compose alternating triangular shifts with hidden invertible mixing. Fit on polynomial shifts, test a hidden composition using sine and tanh shifts with fresh scales and order. The generator and inverse remain evaluator-only. Reveal the inverse solely to the oracle. |
| 4 | Deliberate fold (x,y) ↦ (x,abs(y)) | Opposite y signs have the same view. A quarter turn exposes the sign in the first component. Test single view, paid second view and an action menu preserving the alias. Only the last warrants a permanent ambiguity certificate for a sign-sensitive query. |

Start with 64 four-step snippets per cell for fitting, 16 for validation,
and 128 new starts per depth for evaluation. Count every transition and
every validation label. Keep complete trajectories disjoint. Never let
the tested encoder see state targets, simulator code or sensor family ID.
Use an explicit privileged channel for state diagnostics. Fit normalization,
basis choices and inverse maps on training observations only. Give all
methods equal validation access. Score raw units after undoing scaling.

**Comparators.** Include identity/raw, PCA, whitened ICA, kernel PCA with
out-of-sample extension, and a reconstruction-only autoencoder. Give each
a linear and a nonlinear readout where feasible. Compare direct RBF kernel
ridge and residual prediction, DMD with control, action-conditioned
Koopman/EDMD with a disclosed polynomial and trigonometric dictionary,
kernel EDMD, sparse discrete-time SINDy and bounded expression search
with the same primitives. Expose action–state products to avoid an
additive-only straw man. Include a dynamics-aware autoencoder, an
equivariant encoder with a representation appropriate to the disclosed
group, and SLRN normalized geometric states with an explicit scale channel
when magnitude matters. Charge scale, history, decoder and dictionary.
Include a generic recurrent control for partial observation. Report a
privileged group or dictionary prior separately unless available to all.

**Joint versus separate.** Pair initialization, input order, bottleneck,
decoder, action model, validation calls and total update/FLOP envelopes.
Compare (a) reconstruct, freeze, then identify, (b) same model trained
jointly on reconstruction, one-step and four-step prediction and latent
consistency, (c) same forward losses with transition gradients blocked
at the encoder, and (d) a common fresh operator fit on each frozen map.
After development lock, give every baseline its own selected configuration.
Cross selected maps with the same free and structured heads. A gain lost
on the common refit supports co-adaptation only. A map advantage needs
held behavior gains after refit against both separate and blocked arms.
Use a known realizable reference at equal capacity, training and validation
curves, shuffled actions and a broken coordinate transform as controls.
No automatic sweep if the reference fails.

**Metrics.** Report normalized reconstruction and state round-trip p95,
state recovery after calibration-only linear and smooth alignment, pair
collisions and local conditioning. Check equivariance under change of
basis, norm, inner products, order and inverse laws where applicable.
Compare teacher restarts with free d1/4/16/64, new starts, held action
intervals and novel compositions. Use RMS training radius about the mean
as unit with floor 1e−8. Require ≥122/128 within .005 for initial and
.005/.01/.02/.05 respectively for free predictions per panel. Include
invalids and abstentions as misses. Require invariant and inverse residual
p95 ≤.01 in reference units and ≥95% correct paired order decisions on
separated targets. Report all metrics if one fails. A poor alignment
alone cannot reject a sufficient code. On folds score correct refusal
or identified answers separately. Retain the full-state diagnostic even
when only a quotient of the state is required for a query.

## Common contract

- A public reset, legal experiment menu, observation alphabet, per-query
  cost and budget define access. Each method submits its next experiment
  from its own transcript. Charge resets, probes, failed attempts, history,
  pretraining and simulator calls. Never supply the hidden candidate set
  narrowed by the verifier. A method may compute its own from the public
  prior at full cost. Run the independent checker offline at each prefix
  without feedback. Also log the policy's autonomous commit or refusal.
- For finite tasks, canonicalize hypotheses by all requested behaviors
  on the named inputs. Independent enumeration and a separate constraint
  solver must agree on consistency, remaining classes and distinguishing
  witnesses in tiny controls. CERTIFIED requires a submitted rule matching
  the unique surviving behavior on the full domain. AMBIGUOUS needs two
  surviving rules with different required outputs. INCONSISTENT requires
  no admissible fit. UNKNOWN covers timeout, incomplete proof or open
  model class. Budget exhaustion never proves impossibility. Report
  identifiability ceiling, false certification and missed opportunities.
- Include a direct exact solver, a best fixed design and adaptive classical
  baselines with cached sufficient statistics. Compare query policies
  once with a common paid identification backend and once end-to-end.
  Cross policy and solver, replay identical logs, permute names consistently,
  shuffle returns, withhold informative actions and test out-of-prior laws.
  Never let the scorer complete the learner's submission.
- Freeze families, query and solver budgets, observable channels, selection
  rule and verifier before the first held block. Split by complete worlds,
  law classes and sensor programs. Group isomorphic copies, relabels,
  paths and edits with their parents. Use four development blocks and,
  only after a separate decision, eight independent confirmation blocks
  per claimed stratum, 32 worlds each. Treat independent training seeds
  as part of each block for trained methods. No held adaptation except
  the declared paid observations and fitting procedure. Publish all
  blocks, paired differences and 95% paired whole-block bootstrap intervals.
  Require replication on fresh held families before a general claim.

## AS-1 · Observation efficiency

**Hypothesis.** When only a few physical experiments are possible,
adaptive choices may identify a rule with fewer resets than the strongest
classical policy. [I-041](../results/i041-2027-01-01/README.md) measured
a different regime with cheap probes, dominant shared work and a failed
proxy before training. Keep its cost decision closed. Here compare exact
recovery under a hard call limit without imposing artificial sleep.

**Mathematical null.** Three independent unknown permutations on four
named states have 24³=13,824 possible rules. One call reveals one chosen
successor. Three different source rows per action determine its fourth.
With fewer than nine calls at least one action leaves two rows whose
destinations can be exchanged. Direct recovery is optimal. Test budgets
8 and 9 and verify ambiguity witnesses. A claimed saving signals leakage.

**Discriminating arm.** Use the same state and action counts. A call
loads a named input into a reset apparatus, executes a chosen word of
length one or two and returns only the named endpoint. Charge one reset
and the actual number of transitions. Compare reset-limited and equal
transition budgets separately. Use a public finite prior of all triples
(A,B,C) where A is a 4-cycle, B a transposition, and C equals AB or BA
(apply left letter first). Deduplicate by the full table. This couples
actions and includes noncommuting alternatives. In an additional stratum
C is unconstrained. Do not mix the priors. Enumerate the legal test
partitions and the optimal worst-case decision tree on the small coupled
prior by memoized minimax over strictly shrinking subsets. Separately
minimize mean calls by weighting successor costs by surviving class
counts. Compare each objective to its best fixed query order with early
stopping. A minimax tie alone leaves expected savings open. Use bounded
search with explicit gaps on larger priors. A four-symbol response gives a worst-case
lower bound ceil(log₄ M) calls for M possible behavioral classes.

**Positive control for adaptivity.** Four hidden machines indexed by
two bits (i,j) expose three legal reset tests. The first returns i.
The other two return j only on branch 0 or 1 respectively and a fixed
0 otherwise. A rule is the three-output vector. First read i, then the
matching test. Two calls suffice and one binary response cannot identify
four rules. For every fixed pair of tests at least two rules produce the
same transcript. Test the hard cap of two before scoring the larger priors.
Permute test names publicly and hide the sampled rule.

At budgets 1…9 compare random without replacement, stratified coverage,
greedy expected information gain under the published uniform prior,
worst-split and exact or bounded active identification, symbolic constraint
elimination and a discrimination tree over distinguishing suffixes.
Compare a generic learned query policy and a matched SLRN geometric
query policy reading typed observation records. Both rank only legal
experiments from the transcript and train on independent development
instances. Give them the same loss on calls to verified recovery plus
a fixed failure penalty. No privileged eliminations at inference. Keep
any policy using a paid enumerator in a separate assisted tier. For the unassisted SLRN proposal, write each
(test, result) pair once to keyed slots. Read with query embeddings,
update a bounded recurrent state and score the legal menu from that
state. Use a matched recurrent network with the same record access and
output heads. Both must emit the rule or two ambiguity witnesses from
their own state. Hold the solver fixed when isolating slot selection.
Test permuted records and remove the recurrent update separately.

**Decision.** First test whether optimal adaptive design has headroom.
At the common nine-call cap require ≥95% exact certified recovery
on the permutation priors (two calls on the positive control). Primary observation
benefit is ≥20% fewer mean calls than the strongest feasible baseline at
matched recovery (within one point), counting unsolved cases as cap+1.
Show the whole certified fraction curve, median, tail, transition counts
and each autonomous stop. Separate a gain over random from a gain over
classical identification. Exact optimal ties end the policy claim on
that family. They still quantify what expensive observations can buy.

## AS-2 · Discovery through intervention

**Proposed engineering screen.** The [intervention twins design](as2-twins.md)
specifies the finite menus, impossible and inconsistent logs, contingent
probes, component certificates and paired edits for the first classical
comparison. Learned policies and editable learned state remain future arms.

**Hypothesis.** A policy can detect a consequential ambiguity, request
a separating experiment and update its representation without disturbing
unrelated facts. Use four named states (b,h), two bits. A passive sensor
returns b. Both candidate systems start at (0,0). Action U toggles h in
one system and leaves it unchanged in the other. Action V toggles b in
both. All U,V transcripts under this sensor coincide by construction.
The request concerns the hidden successor after U. Ask also for the
visible successor after V, already identifiable.

Offer a paid read of h, a reset to a chosen start, a distractor measurement
of b and a paid action W that exchanges b and h followed by a visible
read. U followed by W distinguishes the systems. W on the untouched
start does not. Hide both revealing options in the impossible stratum.
Include a noisy-looking but deterministic conflicting duplicate record
with the same reset and actions. Verify the empty consistency set. Vary
names, hidden bit and location of the useful intervention. Include
multi-candidate extensions and a pair requiring two contingent probes.
Use exact partition checks before giving any variant a label.

Test passive inference, random and open-loop interventions, expected
information gain, minimax decision trees, active symbolic counterexample
search and the paired learned policies from AS-1. Compare a frozen
representation with append-only posterior updates and with a learned
editable state. Replay the same logged action but swap the informative
outcome between consistent twins. The answer must change for U and
stay fixed for V. Remove that outcome and require refusal again. Record
version counts, first distinguishing call, valid split chosen when one
exists, recovered rule, changed and preserved answers, posterior calibration
and unnecessary calls. A split is useful only if it separates different
answers to the requested query.

**Decision.** On fully enumerated fixtures require exact certificates,
no false commitments and correct refusal on every impossible or inconsistent
case. On identifiable variants require ≥95% certified rule and paired edit
success, within one paid intervention of the exact policy on ≥95% of
solvable cases at cap four. Report passive and active curves separately.
If the transcript never identifies the query, fix the observation design.
If it does but the learner fails, investigate representation and update.
An exact tie favors the simpler active solver.

## AS-3 · Representation transfer

**Hypothesis.** A shared acquisition procedure can form useful coordinates
and operators for a new family from limited evidence. Keep family
recognition, paid adaptation and zero-shot performance separate.

| Axis | Development | Locked transfer |
|---|---|---|
| Discrete | Cyclic actions and commuting products, plus noncommuting square symmetries | Same-size six-state cyclic and triangle symmetry regular actions, plus two new generator assignments with identical individual cycle types but different mixed products |
| Continuous | Planar rotations, reflections and scalar contractions | Noncommuting bounded shears on short declared domains and coupled damped rotations, with unseen parameter intervals and reverse orders |
| Observation | Fresh relabels, linear mixing and single triangular shifts | Independently composed hidden nonlinear maps from rung 3, with a separate folded negative |
| Rule change | Replace one action and preserve the others | Unannounced switch at a declared episode boundary, reacquire from post-switch evidence, test old and new memories separately |

One explicit mixed-word control fixes A=(01)(23)(45) and pairs it
with B=(02)(13)(45) or B′=(12)(34)(50). Both partners have the same
cycle type. Starting at 0, AB and BA both end at 3. AB′ ends at 2 and
B′A at 4. Hide the labels under a common permutation. Test transfer
on unseen assignments separately from this public control.

For the discrete family holdout exclude order six and its isomorphic
copies from development. Match order and public signature within the
held pair. Include a separate same-size development/held split with
class overlap for recognizing known families. Distinguish unlabeled
families from unseen parameters. In the discrete closed track permit
any permutation per action and certify the entire named model independently.
Use two generators in the six-state pilot, at most (6!)²=518,400 candidate
pairs. Decompose single-step consistency by generator and compare with
full enumeration before using that shortcut.
In the continuous track fix a bounded domain, normalize by the training
scale and keep unsafe paths as explicit failures. For exact claims use a
finite public candidate class with a proof checker. For a genuinely open
map report empirical extrapolation only. Never infer unique identification
from finite prediction accuracy.

Give each method the same initial evidence and extra-call ladder (0, 4,
16, 64 single transitions for discrete, 0, 16, 64, 256 four-step snippets
for continuous). No validation feedback from new families. Compare
nearest-family retrieval plus alignment, a library selector with an unknown
class, independent fitting from scratch, strong direct identification,
the representation ladder and both query policies. Freeze shared weights
and charge any allowed per-world fit. Record law ID accuracy separately.
Include a test that removes the correct family from the selector and
requires submission of a new operator verified on withheld mixed words.
Counterfactually replace the action, scramble family names and hold the
sensor fixed. A reused label that cannot follow the edit fails.

**Decision.** Require ≥95% exact discrete certification and witness
success at the top budget per family, the ladder gates on every continuous
stratum and ≥95% correct changed and unaffected answers. For evidence of
transfer require ≥5 percentage points more solved worlds at a locked
intermediate budget (16 transitions or 64 snippets) versus the best
from-scratch and retrieval controls, or ≥20% fewer observations at matched
success. Lock one comparison during development. Report failures per
axis and the crossed holdout. A win on familiar labels alone closes the
transfer claim.

## AS-4 · Analytical model extraction

**Hypothesis.** Given a verified acquisition, exporting a compact operator
can improve held composition or reduce the total cost of reliable answers.
[I-035e](../results/i035e-2026-12-31/README.md) retains two-factor SU(2)
exponentiation as an engineering control. Its 18-coefficient approximation
missed native parity. [I-035h](../results/x5g1-2026-12-31/README.md)
and [I-035i](../results/x5op-2026-12-31/README.md) remain open or unresolved.
No kernel work follows from a fit.

Freeze accepted maps, observation units, precision and action interface.
Keep failed acquisitions in the end-to-end denominator. Separately report
extraction conditional on identical eligible inputs. Test typed exports
of permutation generators, affine laws and sparse expressions with a
bounded grammar, then a group generator where justified. Check the
exported coefficients, inverse maps, scale and domain after serialization.
Compare predicted operator vs source operator, both vs independent truth,
and the executable vs its mathematical export. Use a known representable
law, a broken sign or inverse, a nonrepresentable law and a mismatched
schema. Require exact agreement on finite domains and rejection of the
last three defective submissions. Allow explicit unsupported results.

| Arm | Acquisition and execution | Contrast |
|---|---|---|
| 1 | Direct classical solver with caching and indexed lookup | Best practical answer without an export requirement |
| 2 | Generic end-to-end learned predictor | Does an explicit representation help? |
| 3 | Learned encoder and generic latent executor | Match the encoder and examples used by 4 |
| 4 | Same learned encoder with analytical extraction | Isolate extraction by changing only the head |
| 5 | Classical identification with analytical extraction | Is learning the coordinates necessary? |
| 6 | SLRN acquisition and native frozen execution | Charge the real adapter, materialization, verification and memory |

Use the same observations and goals for all arms in a fixed-log comparison
and repeat end-to-end with their own charged acquisition policies. No
external interpreter may stand in for arm 6. If unsupported, state which
contrasts remain possible. Score new action words, shortest permitted
goal witnesses or impossibility certificates by independent graph search
on small finite worlds. For continuous goals check supplied witnesses by
independent forward evaluation, with no global impossibility claim unless
the search space is exhausted.

**Decision.** Require AS-3 task quality after export, zero invalid accepted
certificates and no more than one point loss versus arm 3 in any stratum.
For continuous fidelity require p95 export-to-source discrepancy ≤10% of
the corresponding ladder tolerance. Report truth-improving but unfaithful
substitutes separately. Compactness alone buys no capability credit.
Only after verified acquisition consider P1 X2 storage, application to
unseen compositions, refusal on ambiguity, reversible edits and retention on unrelated rules
with the same frozen executor. A supplied-table run is a harness check.

## Gates and price

1. **Engineering feasibility.** Reproduce exact tiny controls and expected
   refusals with independently written checks. Require agreement under
   relabeling, no hidden channels, and bitwise restoration of unchanged
   finite records. Include corrupted witnesses and one complete direct
   solver before judging a learner. A checker disagreement, missing
   positive control or truncated comparison leaves the contrast unresolved.
2. **Capability.** Apply each section's behavioral gate in ≥7/8 independent
   held blocks in every claimed stratum. Require zero false certificates
   throughout. To claim superiority require the preselected paired gain
   with a 95% block interval excluding zero. Compare to the strongest
   equal-access baseline at its own development choice. Report absolute
   capability even without a speed win. A failed optimizer or unsupported
   interface limits that recipe only.
3. **Efficiency.** Compare all competent arms at Q=1,16,64,256 queries per
   rule, primary Q=64. Charge shared training across a stated number of
   worlds (show one-world and actual amortization), tuning, all observations,
   acquisition, fitting, compilation, verification, storage, execution,
   edits, refusal and answer checks. Show CPU/GPU time, calls, bytes,
   peak memory, total cost per solved request and break-even separately.
   Plot total cost as compute + reset price × resets + step price × steps
   for explicit price scenarios including zero. A cap on observations is
   real even when latency is simulated. Require ≥2× lower measured total
   cost at matched quality within one point for an efficiency claim.
   Do not infer measured speed from hypothetical prices.

**Sizing estimates only.** Single CPU thread, ≤4 GiB RSS per pilot, no
GPU allocation. Each row is a separate upper budget for a future decision.
First measure a complete small batch including verification. Stop and
reprice incomplete rows if the cap binds. No pilot was run to estimate these rates.

| Engineering pilot | Bounded work and rate assumption | CPU ceiling |
|---|---|---:|
| D1 | [Archived-map breakdown](rd-j1-causal-analysis.md), only if original inputs are recoverable | 15 min |
| Ladder | 5 rungs × 2 laws × 2 cells × 8 inexpensive fits × 5 s plus 400 s for controls | 20 min |
| AS-1 | ≤13,824 candidates × 48 queries, ≤100,000 memoized nodes at 5 ms, 400 s for checks | 15 min |
| AS-2 | 32 paired fixtures × 6 policies × 4 calls × 0.5 s plus 216 s for checking | 10 min |
| AS-3 | 4 strata × 4 worlds × 8 fits × 8 s plus 476 s for checks | 25 min |
| AS-4 | 4 compatible fixtures × 6 arms × 4 query loads × 5 s plus 240 s for validation | 12 min |

These 97 core-minutes cover engineering screens only. First use exact
fixtures, small fits and untrained interface checks. No learned verdict
from proxies. For a later development comparison budget at most four
configurations per method, one locked choice per stratum. As a planning
example for **one** contrast per stratum across the four development and
eight held blocks, 32 worlds per block, two methods, four fits per
development world and one per held world give 1,536 fits. At 10 s each
plus 25% verification allowance that is 5 h 20 min on one core. Multiply
by actual arms, families, adaptation budgets and views, removing only
genuinely shared work from scheduling. For a shared trained policy add
four development fits per development block and one independent fit per
held block, 24 fits per policy. At an assumed 5 minutes each add 2
core-hours per policy before evaluation. Replace assumptions with measured
pilot rates and price the exact matrix before any broader run. No seeds
requested. The historical [closed directions](../research/CLOSED.md)
stay closed.
