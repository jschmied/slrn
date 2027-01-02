# Integrated reasoning · IG-1 and IG-2

**Proposed, E0 · 2027-01-02.** Test whether a small recurrent system can
infer a rule from examples, use it repeatedly, revise one rule without
losing others and stop on the first valid solution. Start with real
coordinates. Geometry earns its place only through paired interventions.
No new run, seed, or change to B, C or the X5 verdict.

[Roadmap](roadmap-ig.md) · [Mechanisms](integrated-mechanisms.md) · [Option D](integrated-bridge.md) · [Prior art](../research/sources/s-032.md) · [Costs](#compute-envelope)

## Evidence that changes this test

- **Measured.** [I-047](../research/DASHBOARD.md#i-047) separated fresh
  decoding from local transition errors. [I-048](../research/DASHBOARD.md#i-048)
  recovered hiddenD with a metric and scalar. In [I-049](../research/DASHBOARD.md#i-049)
  even oracle rescaling failed the square restart gate. [I-050](../research/DASHBOARD.md#i-050)
  passed both with direct bilinear dynamics in the recovered coordinates.
  Measure direction error, log-radius error, decoder loss and the effect
  of masking each branch on the same prefixes. Compare raw and projected
  updates. Freeze the map and refit the same linear and bilinear heads.
- **Measured.** [I-060](../results/i060-2027-01-02/README.md) erased
  the I-058 advantage when conservation got multiple starts. Use equal
  numbers of starts and tuning budgets across comparable methods, keep
  zero-start controls and include the validation-selected pipeline.
  [I-059](../results/i059-2027-01-02/README.md) verified writes and
  execution with externally supplied stop flags. Here evidence must
  induce the record and the model has to decide when to stop.
- **Measured.** [X1 / I-033](../results/ec5-x1-2026-12-28/README.md)
  detected first hits on already correct trajectories. [I-025](../research/DASHBOARD.md#i-025)
  found 98% of answers flipped without a latch. Keep a hard latch and
  test wrong but stable trajectories. [E-B / I-029](../results/eb-selector-2026-12-28/README.md)
  passed 8/8 per family with combined selector controls. Compare matched
  positive and neutral read initializations before blaming recurrence.
  [I-032](../research/DASHBOARD.md#i-032) used a forced start. Here the
  actual observation initializes the state.
- **Proposal.** [E-R #151](https://github.com/jschmied/slrn/issues/151)
  raises productive depth. Treat update residual as one candidate HALT
  feature and test whether depth is a bottleneck at all. Connect
  [X2 / R-030](../research/ideas/r-030.md) and [X5](../exp-ec7.md)
  through an explicit writer, common read interface and an independently
  tested transformation. [AS-1–4](active-structure.md) respectively
  constrain evidence cost, adaptive versus fixed or greedy reads,
  transfer after edits and verifiable operator export. Charge all
  support even when a reader ignores part of it.

## IG-1 · Smallest cell

```text
observed triples (before, token, after)   edit batch + record identifier
               |                                      |
        shared encoder and set pooling  <--------------+
               |             replace only that record
               v
       persistent X2 bank of key/value records
               |                 ^
               | weighted read   | query from state + task
               v                 |
start ---> [direction | log radius | residual] <----+
              |    shared update once per tick     |
              +--> real block map + low-rank mix --+
              |
              +--> decoded state + goal test + refusal
                         |         |
                    first STOP   continue to cap
                         |
                  latched answer ---> external scorer only
```

**Proposed specification.** A support episode contains visible triples
$(o,a,o')$ and a public namespace. Query $q$ describes a routing
predicate and a goal, plus the namespace. No transition list, stop bit,
answer, true sensor, step counter, future observation or verifier signal
enters the loop. Encode each observation with a shared two-layer SiLU
network $E$ (hidden width 32). Use a separate decoder $D$. Fit all
weights across episodes. Freeze them for new systems and edits.

* Map the first eight outputs of $E(o_0)$ to four planar vectors $x_i$.
  Store $d_i=x_i/\|x_i\|$ and $l_i=\log\|x_i\|$ with a floor of
  $10^{-6}$ before normalization. At the floor use $(1,0)$ and log
  the event. Store the last eight outputs as residual $r$. The working
  state $h=(d,l,r)$ uses **20 real slots**, including redundant unit
  coordinates. Expose both $h$ and reconstructed $x_i=e^{l_i}d_i$
  to readouts. Decode the initial state too.
* Use four records (two namespaces × two action labels). Encode the
  random public token and namespace into an 8-vector key. For each
  record average a width-32 MLP's 16-vector output on
  $[E(o),E(o'),E(o')-E(o),a]$ across its examples. Include no query
  examples. Store this value and the key, 96 persistent reals in all,
  plus the four IDs and occupancy bits. Replace the whole value from
  fresh support on edit. Take no gradient or running-statistic update.
  Hash the other records. Discard support after writing and reset the
  workspace between questions. Charge retained support in replay arms.
* Compute an 8-vector $u=Q[h,q]$ and weights
  $w_j=\mathrm{softmax}_j(u^T k_j/\sqrt{8})$ over valid records
  of the requested namespace. Set $m=\sum_j w_j v_j$. A missing bank
  returns abstention. The namespace mask is a supplied prior shared by
  every matched arm. Also test learned routing without it. Resolve ID
  collisions by rejection. A control determines the requested token
  from the decoded state by the public predicate and indexes it exactly.
* Let $z=[h,m,q]$, $b=(Uz)\odot(Vz)$ with rank four and
  $g=[z,b]$. Use learned affine projections including biases.
  This permits cross-mode interactions selected by the learned rows.
  Decode $\theta=\pi\tanh(W_\theta g)$ and set
  $d'_i=R(\theta_i)d_i$ with the ordinary real planar rotation.
  Update $l'=\mathrm{clip}(l+0.25\tanh(W_l g),-14,4)$,
  $r'=r+\sigma(W_g g)\odot(\tanh(W_r g)-r)$.
  Log saturation. One shared cell is used at every step. Compare an
  unrestricted real update, a norm-only branch with fixed radius, and
  a parameter-matched additive replacement of $b$. Map ablations
  through trained replacements and frozen interventions separately.
* A shared scalar head on $[h',q,D(h'),w]$ predicts first goal entry.
  Stop at the first probability ≥.5 and latch. A second head estimates
  insufficient support from the bank and query before execution.
  Distinguish refusal from reaching the cap with no observed hit.
  No gradient through discrete readout decisions. Train on unlatched
  trajectories with masks through first hit or censoring. Audit shadow
  rolls after STOP separately. Neither stability nor a small update is
  accepted as a solution certificate.

**Guarantee.** Each finite real planar rotation preserves its input norm
in exact arithmetic. The state-conditioned composition need not preserve
distances between trajectories. Magnitudes and residuals can change.
Bytewise preservation of an untouched record alone says nothing about
the predictions of a shared reader.

## One task with three independently scored splits

**Proposed generator.** A system has two noncommuting maps on a hidden
two-vector. Start with $F_a(s)=c_a R(\phi_a)J_a s+t_a$,
$J_0=I$, $J_1=\mathrm{diag}(1,-1)$, $c_a$ uniform in [.93,.99],
translations in the radius-.08 disk, angles uniform on the circle.
Use a visible identity view first. In the hidden split apply two
invertible triangular shears and a rotation as in
[I-058](../results/i058-2027-01-02/README.md), with disjoint parameters.
Use a new smooth shear family for later replication only. Assign
random action tokens per system. Supply 32 independent one-step triples
per action from the radius-1.5 disk, charged again for each edited rule.
A second independent system supplies preservation queries. Hold out
whole parent systems, edit pairs, relabelings, sensors and query starts
together. Never split by trajectory row.

At every tick the sign of a public linear form on the **current
visible state** chooses one of the two tokens. A second public half-plane
defines the goal. The query contains both normalized normals, offsets,
the two token roles and start. Sample normals uniformly, offsets in
[−.6,.6], starts in the unit disk, initially outside the goal.
Predict the visible state at first positive entry. This forces
state-dependent composition and hides the required depth. Generate
fresh systems and queries until fixed quotas are met. Record rejections
and uncensored natural rates. Keep boundary cases as a separate stress
panel. Use double precision simulation and an independent complex
implementation with conjugation, then sensor rendering. Reject evaluator
disagreement before exposing any examples. Score near-boundary errors
separately at signed margins below .01.

| Split | Change | What would count |
| --- | --- | --- |
| Variable depth | Same system, paired shallow and long queries at equal input size | A correct new intermediate state at each tick and a verified first hit |
| Adaptation | Unseen system, then one action replaced by fresh support | Correct changed and unchanged queries, independent namespace intact, restore from saved bytes |
| Hidden structure | Same latent maps under unfamiliar invertible views | Better long composition after refitting the same simple operator on a frozen encoder |

Use original and edited truths to separate changed answers, changed routes
with equal answers and unaffected routes. Include matched wrong-record,
removed-record and restored-record queries. For ambiguous support give
two explicitly compatible maps with different required outputs and
indistinguishable evidence, score refusal separately. Do not equate
failure to find a second map with uniqueness. Report a classical
least-squares affine solver on raw observations, kernel regression,
nearest neighbors, a validation-selected structured fit with several
starts and exact execution, and an inverse-view oracle. Mark the oracle
privileged. Any known-class baseline receives the same class disclosure
as its learned counterpart. On hidden views check where rolled states
leave calibration support.

## Training and fair comparison

**Proposal.** Begin with 128 training and 32 development systems per
split, four starts per depth stratum per system for scoring. Sample
fresh training queries online in balanced bins 1–2 and 3–4 plus
censored prefixes with no hit by four. Train at most four shared
updates, including backpropagation. Use 1,000 AdamW steps, batch 32
queries, learning rate .001, gradient clip 1, common data order, three
paired initialization seeds for the screen. Select by development joint
score at depth ≤4 at steps 500 and 1,000, earlier on ties. Reserve
long development queries for diagnosis after freezing. Equal initial
search budget for every arm. One-seed runs are feasibility checks only.
Use the same three starts for each learned family and at least three
for every nonlinear classical fit. Choose hyperparameters only on
short development queries. Keep all seed outcomes. Stop and reprice before a second recipe.

Primary training uses mean squared visible-state error at initial and
each valid predicted step, first-entry binary cross entropy and
support-refusal binary cross entropy, equal weights per mean. Free roll
from the actual initial state. No teacher forcing. Intermediate labels
are supervision and must be charged. Repeat with terminal state and
hit/censor labels only before attributing answer-only capability.
Never label a model's erroneous trajectory as solved because the
reference stopped. Evaluate the joint event against the reference.
For new tasks report learning curves at 4, 8, 16 and 32 supports
per action with nested subsets. Count repeated examples and target edits.

**Controls.** Share the support encoder, bank, query visibility, head,
training labels, optimizers and budget across GRU, residual recurrent
MLP, tied one-block Transformer (four workspace tokens with total width
20, no growing cache), diagonal selective state-space model with input
gates, and IG. Allow every comparator the same state and query inputs
including the rotation arm's reconstructed features via a learned map.
Use a separate native control with its best development read strategy.
Include one-step prediction, copy/identity, indexed execution,
no-memory, shuffled read and conventional real bilinear controls. Compare fixed, greedy and
query-conditioned retrieval at identical read budgets. Ablate each of
direction, magnitude and residual using retrained, capacity-matched
real channels as well as a frozen zero or mean replacement.

Inventory actual trainable parameters (including all heads), persistent
and working bytes, multiply-adds, nonlinearities, reads, writes and
training updates before looking at outcomes. Count attention and support
costs. For each family search integer widths and useful projection ranks
by dry shape counts alone. Match trainable totals and core totals within
5%, and measured operations per complete four-step query within 10%.
Keep 20 recurrent reals and the bank fixed. Report separate parameter
and work frontiers when simultaneous matching fails. Never pad with
unused weights or compute. Time identical batches and single queries
separately after warmup, with and without acquisition. Report peak
memory and latency at matched verified accuracy, including failures.
A capability gain alone earns no speed or sample claim.

## IG-2 · Productive depth and stopping

**Proposed scoring.** Evaluate each frozen model at caps 1, 2, 4, 8, 16
and 32. Split reference hit depth into 1–2, 3–4, 5–8, 9–16 and 17–32,
plus censored through 32. Fix all queries across caps. Primary success
requires correct token choices (argmax), every decoded prefix within
.02 Euclidean error in visible units, correct first STOP and terminal
answer. A too-short cap is a miss on a later-hit query. On censored
queries report premature commitments separately. Never certify global
impossibility from censoring. Report terminal-only, exact depth, routing,
first error tick, survival, false STOP, missed hits, coverage, calibration,
stable wrong states, oscillations, norm tails, clipping and NaNs.

1. Plot score by cap **and** true depth. Log per-step distance to the
   verified terminal answer and to the corresponding true prefix separately. Because a hard latch makes a
   later hit impossible at an earlier cap by definition, a rising curve
   alone proves nothing. At the same final readout tick replace extra
   updates by identity, replay the last read, permute the read sequence,
   repeat a score-only head, or let a matched feedforward model use the
   full compute. Separately allow early prediction of final state and
   depth by a direct predictor. Require improvement in verified state
   and outcomes over these shortcuts. Log novel correctly used evidence,
   incremental held probe error given the prior decoded state and query,
   and intervention effects. A deterministic step adds no independent
   information conditional on its full inputs.
2. At a fixed pre-hit tick (2 or 4) rotate one plane by ±.1 radians,
   offset one log radius by ±.1, swap the residual with a matched donor,
   or force one wrong read. Inject on paired clean-correct and all
   eligible queries. Match perturbation energy in real controls. Report
   return to the correct prefix within two steps, final recovery,
   false confidence, time cost and collateral. Compare passive contraction,
   recomputation from the start and an oracle one-step repair. For a
   changed world use its new truth. Reward correction of transient
   corruption and adaptation to genuine edits separately.
3. Compare the latch with goal-on-decoded-state, similarity, margin,
   residual-only, calibrated combined head and an oracle on the predicted
   state. Shuffle residuals within matched depth and margin. Expose
   wrong fixed points and no-hit trajectories. Cross train/evaluate
   learned residual, real orthogonal, unconstrained affine and structured
   transitions with the same heads. Report forced execution, oracle
   routing and autonomous results separately.

**Proposed screen decisions.** First invalidate broken reference, split,
edit, output-channel or latch controls. On ≥2/3 paired seeds require ≥90%
joint shallow and ≥80% joint at 5–8, ≤2% false STOP on censored prefixes,
≥80% changed-query success and ≥99% unaffected retention. For depth
credit require ≥10 points over the strongest extra-step replacement on
5–8 terminal state plus depth and ≥50% recovery on initially disrupted
clean successes. Require at least 32 disrupted examples per intervention
or mark it unresolved. Publish 9–16 and 17–32 independently. For a
geometry claim require ≥5 points over the strongest matched conventional
arm and a selective interaction ablation loss. A conventional winner
can still demonstrate productive depth. If indexed routing alone repairs
failure, diagnose retrieval first. If teacher restarts fail, diagnose
transition or representation first. If only stopping fails, freeze useful
dynamics and revisit calibration. A recipe miss limits that recipe.

**Confirmation proposal.** Freeze one configuration per family before
any confirmation. Use eight independent paired blocks of 32 new systems
per claimed split, each with a fresh training seed and parent-disjoint
queries. Preselect one endpoint per claim, require its margin in ≥7/8
blocks and a paired 95% block bootstrap lower bound above zero (20,000
whole-block draws). Repeat on a new generator family before broad claims.
No confirmation is booked.

## Compute envelope

**Proposed ceilings, unmeasured.** Use one thread and 4 GiB for CPU
diagnostics and one accelerator with ≤16 GiB for any later approved
neural run. Charge validation, failed jobs, baselines and compilation.

| Decision | Smallest diagnostic | Proposed cap |
| --- | --- | ---: |
| Is the task informative? | CPU generator, double evaluator, ambiguity, classical baselines, one batch per shape | 15 CPU min |
| Is shallow learning viable? | IG, GRU, recurrent MLP, looped Transformer, selective SSM, real bilinear and direct predictor, one seed each | 7 × 3 accelerator min |
| Is more depth productive? | Only after shallow and edit gates, two further paired seeds for all seven arms plus frozen interventions | 42 + 12 accelerator min |
| IG-3 or IG-4 | First isolate a failure, test only its targeted control, then consider the full factorial | 10 CPU min to plan shapes, separate 24 accelerator min per first contrast |
| IG-5 | Frozen trace fit and closed-loop replay, only after success | 20 CPU min |
| D | Check split-forward identity and donor isolation on a small frozen receiver | 10 accelerator min, separate training decision |

Time 50 training steps plus a complete evaluation first. Extrapolate
with startup and 25% reserve. If an arm cannot fit, report cost and
stop before comparing unequal runs. The first screen mixes all splits
within each run and scores each separately. Do not spend later stages
on a ceiling task, a broken control or to rescue a failed comparison.
Report verified accuracy, training and support sample counts, trainable
and stored bytes, and measured time as separate columns.
