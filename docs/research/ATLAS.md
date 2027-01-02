# SLRN research atlas

One map of the evidence, failed directions, external research and next experimental decisions. Initial snapshot: **2026-12-27**, based on main at `850f6245` (through PR #132).

- [Dashboard](DASHBOARD.md) — priorities, current blockers and internal studies.
- [Mechanism map](MECHANISMS.md) — linked hypotheses, experiments and sources by research track.
- [Closed and inconclusive directions](CLOSED.md) — avoid re-running failed branches without new evidence.
- [Source catalog](SOURCES.md) — attributed external research and caveats.
- [Complete history index](HISTORY_INDEX.md) — every level-2/3 entry in the existing chronological log, including negative results.
- [Machine-readable index](INDEX.json) — stable IDs and graph edges for Claude, Codex and Neon.
- [Collected cirnosad technical posts](sources/cirnosad-research-2026-12-14-to-27.md) — partial two-week archive, public links and recovered media references.

## After I-067

**Current priority.** [IG-4S](ideas/r-040.md) measured the support
plateau and packing cost. [IG-2V](ideas/r-041.md) measured visible
depth in [I-068](../results/i068-2027-01-02/README.md). [IG-4F](ideas/r-042.md)
found an extrapolation advantage but no formal qualifier in
[I-069](../results/i069-2027-01-02/README.md). [IG-C](ideas/r-043.md)
stopped on 15 lost HALTs in [I-070](../results/i070-2027-01-02/README.md).
[Matched restarts](../results/i071-2027-01-02/README.md) qualified cubic,
geometric and joint in class. [Paired sensor transfer](../results/i072-2027-01-02/README.md)
failed for every blind arm on the twist. [Direct supervision](../results/i073-2027-01-02/README.md)
also failed on disposable systems. Pause blind IG-4F expansion. Keep
[Option D](../plan/integrated-bridge.md) independent. Prior STOPs stand.

**Evidence chain.** [I-047](DASHBOARD.md#i-047), [I-048](DASHBOARD.md#i-048),
[I-049](DASHBOARD.md#i-049) and [I-050](DASHBOARD.md#i-050) separate decoder,
calibration, coordinate and action errors. [I-058](DASHBOARD.md#i-058)
and [I-060](DASHBOARD.md#i-060) require matched multistart.
[I-059](DASHBOARD.md#i-059) links [X2](DASHBOARD.md#i-032) to edits.
[X5](../exp-ec7.md) motivates geometric controls. [I-062](DASHBOARD.md#i-062),
[I-063](DASHBOARD.md#i-063), [I-064](DASHBOARD.md#i-064),
[I-065](DASHBOARD.md#i-065), [I-066](DASHBOARD.md#i-066) and
[I-067](DASHBOARD.md#i-067) motivate separating acquisition, execution
and stopping. [R-035](ideas/r-035.md) and [R-036](ideas/r-036.md)
supply the cell and task. [R-037](ideas/r-037.md), [R-038](ideas/r-038.md)
and [R-039](ideas/r-039.md) stay conditional.

## Integrated reasoning · 2027-01-02 afternoon

**Earlier proposal, E0.** [Original roadmap](../plan/roadmap-ig.md).
First test [IG-2 productive depth](ideas/r-036.md) in the minimal
[IG-1 cell](ideas/r-035.md). [IG-3 spectral computation](ideas/r-037.md),
[IG-4 operator selection](ideas/r-038.md), [IG-5 extraction](ideas/r-039.md)
and [Option D](../plan/integrated-bridge.md) remain conditional.
[Prior art](sources/s-032.md) · [Costs](../plan/integrated-reasoning.md#compute-envelope).

**Measured.** [I-060](../results/i060-2027-01-02/README.md) closed B
before confirmation. [I-059](../results/i059-2027-01-02/README.md)
verified the finite interface. Neither demonstrates productive depth.
The earlier priorities below retain their original scope.

**[Measured · I-061](../results/i061-2027-01-02/README.md).** Structured solved 120/128 hidden queries at depth 5–8 and 386/412 changed hits. It retained 122/122 initially correct untouched cases. Two systems account for all original structured misses. No eligible arm reached the ceiling.

**[Measured · I-062](../results/i062-2027-01-02/README.md).** All seven arms solved 0/256 shallow hits per view at both checkpoints. Every arm missed all 256 first transitions on identity at the selected checkpoint. The additive first read cannot reverse the token ordering across starts when roles swap. Depth stays closed.

**[Measured · I-063](../results/i063-2027-01-02/README.md).** No arm passed. IG got the first route right on 251/256 identity and 252/256 hidden hits. Median first-state errors of .131 and .185 exceeded .020. All arms scored zero at depths 3–4 in both views. Depth stays closed.

**[Measured · I-064 · STOP](../results/i064-2027-01-02/README.md).** Assisted execution with the chart family supplied. Indexed solved 256/242 identity and hidden hits. IG solved 243/227. No learned arm passed both views. The post hoc public goal test would pass four arms. Prefer blind acquisition next.

**[Measured · I-065 · STOP](../results/i065-2027-01-02/README.md).** All six recurrent arms passed identity but failed hidden. Indexed solved 174/256 hidden hits and unpacked indexed 172/256. IG solved 155/256, rising to 175/256 with correction disabled. Depth stays closed.

**[Measured · I-066 · STOP](../results/i066-2027-01-02/README.md).** Indexed hidden hits rose from 162 to 212 to 211 at 32, 64 and 128 pairs. At 128, unpacked degree ten solved 255/256 versus 212/256 for unpacked degree six. No learned arm passed. Stop escalating support.

**[Measured · I-067 · IG-4S](../results/i067-2027-01-02/README.md).** At 128 pairs, degree ten reached 97.51% inside the hidden calibration disk and 48.17% outside. Identity through 64 fixed operations fell from 1024/1024 to 775/1024 after degree-six coefficient packing. No new training.

**[Measured · I-068 · IG-2V](../results/i068-2027-01-02/README.md).** On 446 visible first hits beyond four ticks, unpacked indexed solved 446, packed indexed 319 and GRU 122 versus 108 with hidden state frozen. No arm recovered the strict perturbed path at cap 64. Prior joint STOPs stand.

**[Measured · I-069 · IG-4F](../results/i069-2027-01-02/README.md).** Cubic at 32 pairs reached 3842/4096 outside and 480/512 on each long test. No blind fit passed every 95% threshold. More starts resolved one failed system post hoc. I-071 tests replication on fresh systems.

**[Measured · I-070 · IG-C · STOP](../results/i070-2027-01-02/README.md).** Selective correction rescued 5459 queries without damaging a joint solution but lost 15 previously correct HALTs. STOP under the registered rule. Preserve operator-only execution.

**[Measured · I-071 · IG-4F](../results/i071-2027-01-02/README.md).** Cubic at 32 passed all eight pooled gates with 16212/16384 outside and 2016/2048 on each long test. Geometric was perfect at 32. Joint passed only with nine starts. I-072 tests the same procedure on a different sensor.

**[Measured · I-072 · IG-4F](../results/i072-2027-01-02/README.md).** At 32 pairs cubic fell from 16384/16384 outside on the original sensor to 36/16384 on the twist. Every blind arm failed on every twisted system at all three sizes. Factorisation helps in class. Blind chart discovery remains unsolved.

**[Exploratory · I-073 · IG-4F](../results/i073-2027-01-02/README.md).** On eight disposable systems, supervised twisted support reached 17/1024 then 22/1024 with a wider, deeper chart. All 64 selected neural fits exhausted 80 iterations. Pause blind expansion. Capacity remains unresolved.

## Representation discovery first · 2027-01-02

[Owner steering](../plan/steering-2027-01-02.md) set the morning
priorities. Earlier rankings below are historical. The evidence and
experimental dispositions stand. [R-033](ideas/r-033.md) links all four
directions to their internal studies, external memory work and RFCs.

**Measured · CPU diagnostics.** [I-042](../results/i042-2027-01-02/README.md)
found an optimization gap on all five open ladder cells. Decoder refits
recovered initial observations on seven of eight hidden linear maps.
[I-043](../results/i043-2027-01-02/README.md) measured 8.397% fewer
calls for optimal adaptation at full recovery, below 20%.
[I-044](../results/i044-2027-01-02/README.md) replayed the original
I-037 development split. All four frozen maps missed the reconstruction
gate after refitting. Encoder information loss remains unresolved.

**Measured · [Follow-up design](../plan/reset-next.md).**
[I-045](../results/i045-2027-01-02/README.md) met the training target
only on the hidden linear frame. A polynomial reader recovered both
hybrid square-sensor maps. Neither blind recipe passed the full task.
[I-046](../results/i046-2027-01-02/README.md) found two-step planning
used 889 noisy calls versus 879 for greedy information gain at full
free-C sample recovery.

**[Measured · I-047](../results/i047-2027-01-02/README.md).**
Hybrid polynomial readouts recovered freshly encoded observations on
all 20 square-sensor panels. One local transition missed the gate on
every panel. The hiddenD hybrid passed with a privileged scalar radius
correction under both readers.

**[Measured · I-048](../results/i048-2027-01-02/README.md).**
A quadratic metric fitted to calibration observation pairs plus one
stored scalar recovered the full hiddenD hybrid task with both readers.
The first-order expansion already missed all 1,305 new hybrid failures
on square sensors. A bilinear refit recovered 0/20 restart panels.

**[Measured · I-049](../results/i049-2027-01-02/README.md).**
The restricted square metric recovered calibration radius and improved
hybrid polynomial restart hits to 1,584/2,560. Even target-optimal
nonnegative output scaling passed 0/20 restart panels. Decoder cycling
also failed every restart panel.

**[Measured · I-050](../results/i050-2027-01-02/README.md).**
A direct bilinear fit in the recovered coordinates passed both full
square tasks. Even with observed radius the projected hybrid passed
0/20 restart panels. The comparison leaves the component responsible
for the direction error unresolved.

**[Measured · I-051](../results/i051-2027-01-02/README.md).**
Greedy information gain, EC² and minimax qualified on all four AS-2
layouts. Two adaptive calls identified all four contingent rules
versus two for a fixed pair. The selected fixed order reached full
recovery at three calls. Its paired edit rate depended on ID order.

**[Measured · I-052](../results/i052-2027-01-02/README.md).**
At ten calls the two-sided quaternion prior uniquely recovered four
representable pairs per layout but gave a wrong conditional answer
on an indistinguishable impostor. Its completion sets matched the
union of the relation and left-only sets on all tested prefixes.
At fourteen calls 60 of 90 fits were eligible and all 60 exports
passed exact checks.

**[Measured · I-053](../results/i053-2027-01-02/README.md).**
The finite census found 1,982 correct conditional singletons in
2,072 logs. All 1,222 gains over the union came from the 23 extra
classes. Short-cycle checks matched the two-sided sets here but
admit an outside counterexample. Signed pairing is exact throughout
this eight-state family.

**[Measured · I-054](../results/i054-2027-01-02/README.md).**
With two merged state pairs the two-sided rule constraint uniquely
recovered 6,840 of 7,770 in-family rules versus 6,588 for the joint
cycle fingerprint. The fitted reader preserved every tied label set.
Identical observations admitted outside twins. At four merges the
two-sided fit gave two unique wrong answers on the outside control.

**[Measured · I-055](../results/i055-2027-01-02/README.md).**
Action sequences certified 23,879 of 29,032 named rules and disproved
both I-054 outside errors. The 5,153 refusals retained alternatives
indistinguishable under every word. At two merges the adaptive optimum
saved 2.574% of calls over the best fixed order and 1.083% over
greedy to identify the observable class.

**[Measured · I-056](../results/i056-2027-01-02/README.md).**
Frozen least squares and classical differences both certified
48/48 at 17 transitions. Independent target fitting needed 18 or 20.
The saving was 6.17% at equal reset and transition prices across
the batch. A single target cost more with source calibration.

**[Measured · I-057](../results/i057-2027-01-02/README.md).**
Pooling earlier targets gave the lowest unit cost in every stratum
and order. Source calibration saved 43 repeats across 80 streams,
all in first episodes, at a cost of 1,280 resets per calibrated
reader. The fitted and classical readers tied.

**[Measured · I-058](../results/i058-2027-01-02/README.md).**
Joint fitting solved 16/16 open worlds after a fresh action fit.
Conservation solved 13. An exploratory validation choice between
conservation and kernel solved 15. The sensor family was supplied.

**[Measured · I-059](../results/i059-2027-01-02/README.md).**
The frozen core matched direct execution on 36,720 programs.
Editing B changed 900 answers per layout and preserved every unrelated
answer. Search was external and the program supplied stop flags.

**[Measured · I-060](../results/i060-2027-01-02/README.md).**
Joint and multistart conservation each solved 128/128.
All ten single-start conservation misses were recovered. The apparent
I-058 advantage disappears with multistart. STOP before confirmation.

**Recommendation.** Keep these finite [intervention controls](../plan/as2-twins.md)
as a classical baseline. The [square fixture](../plan/reset-ranking.md)
remains retired. Independent acquisition evidence remains a prerequisite
for P1 X2 × X5.

**P0 · Research questions.** [Diagnose RD-J1](../plan/rd-j1-causal-analysis.md)
and compare known invertible through unknown nonlinear sensors on the
[representation ladder](../plan/active-structure.md#representation-ladder).
Test [AS-1 observation efficiency](../plan/active-structure.md#as-1--observation-efficiency),
[AS-2 intervention](../plan/active-structure.md#as-2--discovery-through-intervention),
[AS-3 transfer](../plan/active-structure.md#as-3--representation-transfer)
and [AS-4 analytical extraction](../plan/active-structure.md#as-4--analytical-model-extraction).
Establish capability independently of speed. Charge the complete cost
of any claimed savings.

**P1 · Conditional.** After independent acquisition, combine [X2 memory](ideas/r-011.md)
and [X5 extraction](ideas/r-014.md) for editable, witnessed reasoning.
For [R-018](ideas/r-018.md) require later Transformer layers to use a
new rule to derive conclusions. Noun copying and final-answer changes
alone are insufficient.

## Research steering directive — capability first

**Owner direction, 2026-12-28.** This is the overarching research objective and priority policy, not a new experiment authorization, budget, or additional review gate. It applies to future experimental choices and does not invalidate already registered protocols or alter historical evidence.

### Mission

The objective of SLRN is not to build a more elegant recurrent network, a faster associative memory, or a more physically inspired Transformer. The objective is to discover an architecture capable of learning, remembering and reasoning in ways that could eventually match or surpass conventional LLMs. No such superiority has been established.

Organize the research around three fundamental breakthroughs:

### G1 — Generalizable learned execution

Develop a reusable reasoning core that can acquire new computational behavior from memory without modifying its weights.

- Execute previously unseen operation systems supplied through interchangeable memory cartridges.
- Compose operations into procedures that were never explicitly stored or trained.
- Transfer execution behavior across unfamiliar algebras, rules and domains.
- Learn how to execute a program rather than memorize particular operations.

Use E-C and I-028–I-031 as the starting point; investigate why successful seeds generalize while others fail. Apply the E-B selector findings where relevant, but do not assume selector collapse explains every remaining failure.

**Decisive question:** does the architecture learn a reusable computational mechanism?

### G2 — Autonomous latent reasoning

Develop an internal reasoning process in which additional computation produces additional capability.

- Select appropriate operations autonomously.
- Maintain coherent intermediate states and recover from incorrect intermediate decisions.
- Allocate more computation when genuinely necessary.
- Recognize semantic completion and HALT without an externally supplied stopping bit.

Use [RFC #137](https://github.com/jschmied/slrn/issues/137), [#140](https://github.com/jschmied/slrn/issues/140) and [#142](https://github.com/jschmied/slrn/issues/142) as candidate mechanisms, not mandatory implementations. Distinguish numerical stability, semantic convergence and answer correctness. A decreasing energy function, stable norm, or low residual is not sufficient evidence of reasoning.

**Decisive experiment:** increased inference-time computation enables correct solutions to previously unsolved problems at a smaller computation budget, under a fixed model, memory, task distribution and information access. Compare matched explicit search/algorithmic and conventional learned controls; report exact route, terminal answer, first STOP, wrong stops and actual compute. Distinguish extrapolation to a longer prescribed procedure from deciding to think longer on the same task.

### G3 — Independent knowledge acquisition

Develop a mechanism through which the frozen reasoning core acquires and applies genuinely new knowledge through observation, language or environmental interaction.

- Acquire unfamiliar rules and relationships.
- Store them in editable, transferable memory.
- Retain previously acquired knowledge.
- Combine independently acquired knowledge to derive new conclusions.
- Adapt without retraining the entire architecture.

Use explicit tables and symbolic interpreters as strong controls. Interchangeable memory is useful only if the executor can do something meaningful with acquired knowledge.

**Decisive experiment:** supply observations, not the completed table or answer; freeze the reasoning core and demonstrate accurate held-out derived behavior after acquiring the missing rule and retaining prior rules. Compare interaction budget, priors and total compute. A pretrained cartridge swap is a necessary interface test, not itself knowledge acquisition.

### Research priorities and compute discipline

Prioritize experiments by their ability to change our understanding of the architecture. Before proposing one, answer:

1. Which breakthrough does it address?
2. What previously unavailable capability could it establish?
3. What competing explanations would it eliminate?
4. What is the cheapest decisive experiment?
5. Would either a positive or negative result change architectural direction?

If an experiment provides no meaningful answer, deprioritize it. Do not confuse an improved component metric with a breakthrough.

- Begin with mathematical analysis, existing checkpoint inspection, frozen replay, causal interventions and small CPU diagnostics.
- Train new models only when cheaper approaches cannot resolve the question. Prefer discriminating experiments over broad hyperparameter sweeps; use small models/minimal datasets until a mechanism is established. Increase scale only to test a specific scaling hypothesis.
- Preserve strong classical, symbolic, recurrent and Transformer controls with matched information, priors and budgets.
- Stop unpromising branches early. Do not repeatedly optimize a failed mechanism hoping for a favorable seed. Confirm selected methods on fresh seeds and disjoint tasks; report all failures.
- Respect current compute budgets and explicit experiment authorization. Do not launch pending RFCs merely because they exist.

Avoid substantial compute on marginal retrieval accuracy or kernel speed gains; more rotation/spinor variants without an identified functional limitation; quantization before functional capability; physical analogies without distinct mathematical predictions; or gains on already-solved synthetic tasks without transfer to harder problems.

### Architectural freedom

SLRN is a research hypothesis, not a doctrine. SO(4), spinors, spectral representations, M8b, particular integrators and even the present reasoning core are replaceable components. If a simpler mechanism performs equally well, use it. If conventional attention, explicit slots, discrete state machines, learned programs or another architecture provide a necessary capability, incorporate them rather than defending architectural purity. Do not optimize the architecture merely to preserve its original identity.

### Evidence and next decision

Every claimed breakthrough must survive independent seeds, held-out task structures, counterfactual interventions, strong simpler baselines and explicit accounting of supervision, memory, compute and prior knowledge. Distinguish measured results, mathematical guarantees, external reports and speculation. Preserve negative results; do not silently relax failed gates. The research atlas remains collaborative memory, not administrative bureaucracy.

Review latest E-A/B/C evidence and identify the principal bottleneck. Recommend at most three candidate experiments, each with target capability, existing evidence, mechanistic hypothesis, cheapest decisive test, expected information gain, estimated compute and success/termination criteria. Use the existing protocol/issue workflow, not another mandated document. Select the highest-information work within the authorized budget. Pending RFCs are a library of possible mechanisms, not a queue that must be executed.

**Ultimate criterion:** discover whether intelligence can be decomposed into reusable reasoning mechanisms, independently acquired knowledge and autonomous latent computation. Optimize for discoveries, not benchmark increments.

## Recovery priorities — 2026-12-31

**Owner steering, documentation only.** Review of negative, mixed and parked work at `c028823` identified three high-information priorities:
(1) recover the late-to-early LLM bridge ([R-018](ideas/r-018.md), I-006–I-008);
(2) resolve first-layer evidence interference on both X4-R checkpoint families (I-034c–f / [R-030](ideas/r-030.md));
(3) extract and benchmark learned L-orth generators (I-035o / [R-014](ideas/r-014.md), [R-005](ideas/r-005.md)).
See the [current frontier and recovery dispositions](FRONTIER.md#current-priorities-owner-steering-2026-12-31).
This order is a recommendation for selecting the next work within authorized resources, not a change to any registered protocol,
historical result, hypothesis-card metadata, pending RFC authorization or compute allocation.

An experiment may reject a specific mechanism, implementation or recipe; it may instead be optimization/budget limited, readout limited,
task mismatched, or deliberately parked. Record these distinctions in the narrative beside the original result, not by retrospectively
changing its verdict. Require a materially different, falsifiable intervention for any reopening; preserve negative controls and held-out splits.
The eventual capability gate is an existing LLM with internal latent computation that improves end-to-end capability or cost against the
unchanged LLM, ordinary retrieval/tools and matched learned adapters. Component gains are necessary diagnostics, not that gate.

### What failed and what remains open · 2026-12-31

The [recovery plan](../plan/recovery-2026-12-31.md) ranks follow-ups and separates the R-018 user decision from standing work.

| Finding | Evidence and limit |
|---|---|
| X4-R · [I-034g](../results/i034g-2026-12-31/README.md) | Joint selection and residual exchange rescued more than either alone on I-034c. The path is unresolved. A binding-pair miss alone cannot distinguish failed binding from failed composition. |
| X4-R · [I-034h](../results/i034h-2026-12-31/README.md) | On I-034d, identical records scored differently by layout. Endpoint, span and spacing remain confounded. Separate forced readout from abstention and wrong commitments. No safe suppression emerged. |
| X4-R · [I-034i](../results/i034i-2026-12-31/README.md) | Slot 20 was unnecessary. Gap placement mattered on 891815. Record swaps carried most of the effect there, query swaps on 891816. Neither layout pair passed the cross-fit screen. |
| X4-R · [I-034j](../results/i034j-2026-12-31/README.md) | Fixed spacing reached 27 and 31.75 of 32 offq W3 pairs. All four fits lost one-hop successes. Hold X4-R until the capability question changes. |
| T1 · [I-035c](../results/i035c-2026-12-31/README.md) | Drift persists in fp32. Transported learned dynamics dominate the error accounting. The role of off-plane motion remains open. |
| T1 · [I-035f](../results/i035f-2026-12-31/README.md) | Stable latent norms coexist with increased decoder visibility. Coupling and phase effects differ across reliable fits. T1 remains a negative control. |
| T2 · [I-035e](../results/i035e-2026-12-31/README.md) and [I-035d](../results/i035d-2026-12-31/README.md) | The compact fit reduced d64 validation error against truth but failed native parity. Structured execution passed parity and saved wall time on measured traces. Neither establishes new capability. |
| X5-G0 · [I-035g](../results/x5g0-2026-12-31/README.md) | HARNESS_PASS separates truth from fidelity on one synthetic world. This releases only a G1 design for one nonorthogonal challenger. No induction claim. |
| X5-G1 · [I-035h](../results/x5g1-2026-12-31/README.md) | COMPARISON_OPEN. C and three classical controls passed all eight packets. Faster full fits used more storage and arithmetic. No SLRN-specific advantage established. |
| X5 operator replacement · [I-035i](../results/x5op-2026-12-31/README.md) | UNRESOLVED. Native passed 8/8. Of 56 replacement decisions, 46 abstained and 10 failed after submission. All seven distinct submissions missed d1 fidelity. Pause X5-G pending a different capability question. |
| R-018 · [I-008s](../results/i008s-2026-12-31/README.md) | The same bridge lost ground on fresh nouns. Fewer noun repeats at epoch 12 coincided with worse forced category discrimination. Close selection for this recipe. |
| R-018 · [I-040](../results/i040-2027-01-01/README.md) | Measured CLOSE_BOTH. Typed K/V reads failed validation. Receiver LoRA gained 13 quartets over the bridge but trailed text by 31 and missed the category gate. Exclude both defective mixed-read swaps. |

Keep S32, unchanged M1, Coherence Capital and frozen additive/delta splitting closed.

### X5 priority refinement — generalisation before kernel optimisation (2026-12-31)

**Owner steering, documentation only.** [I-035e](../results/i035e-2026-12-31/README.md) extracted a compact approximate T2 operation map; [I-035d](../results/i035d-2026-12-31/README.md) measured faithful structured execution on GB10. Neither establishes extraction beyond the supplied SU(2) family. Prioritise [X5-G / R-014](ideas/r-014.md#x5-g--generalisation-and-blind-structure-discovery-before-kernel-optimisation-e0-owner-steering-2026-12-31): frozen blind harness, materially different teacher/operation families and independent truth/counterfactual tests against direct system identification, symbolic and low-rank baselines. **Defer custom kernel optimisation until generalisable extraction has evidence.** Do not alter the original X5 verdicts, reopen sealed panels, or authorize training/compute. The bridge and X4-R priorities are unchanged.

### Joint X5-X2 capability direction — representation discovery (2027-01-01)

**Owner steering, proposal only.** [I-035h](../results/x5g1-2026-12-31/README.md) and [I-035i](../results/x5op-2026-12-31/README.md) leave X5-G paused; [I-034j](../results/i034j-2026-12-31/README.md) leaves X4-R on hold. The materially different shared question is whether a learner discovers a task-sufficient representation from observations, extracts an executable rule and uses that rule on a previously unseen goal. See [R-030 / RD-J0–J2](ideas/r-030.md#joint-x5-x2-representation-discovery-e0-2027-01-01), linked from [R-014](ideas/r-014.md) and existing RD-1–3. Begin with a CPU identifiability harness, then hidden nonlinear coordinates with strong classical/learned controls, then conditional X2 witnessed planning, verified cartridge transfer and protected edits. This is a capability-first proposal across G1/G3, not a new experiment or a change to the LLM bridge, X4-R hold, I-035 verdicts, allocation or existing X2-A protocol.

**[Measured, I-036 / RD-J0](../results/rd-j0-2027-01-01/README.md).** The CPU
harness passed oracle, deterministic refusal and targeted leakage checks on
one paired fixture. With the renderer class disclosed, independent fits per
cell matched 96/96 goal sets each. Blind discovery and transfer remain open.

**[Measured, I-037 / RD-J1](../results/rd-j1-2027-01-01/README.md).** The
blind CPU comparison closed **UNRESOLVED**. No pipeline passed all gates
even in one cell at either budget. Sparse extraction improved fresh d64
accuracy on the same E2 map but missed the all-panel margin and 2× total
cost target. No native SLRN runtime participated. Stop J1. Revisit G3 only
with independent evidence of rule acquisition before testing new goals.

**[Measured, I-038 / ORL-1](../results/orl-1-2027-01-01/README.md).**
Only exact enumeration passed under the announced finite prior, solving
40,608/40,608 ordered-64 words on original labels across eight supported
blocks. The selected GRU, HAE and kernel ridge abstained throughout the
scored list. Ordered returns improved on shuffled counts in only four
twin blocks. Outcome B stops this acquisition claim. S2 stays closed.
The owner approved a separate transfer-only S3.

**[Measured, I-039 / ORL-3](../results/orl-3-2027-01-01/README.md).**
Frozen execution passed correctness, swaps, retention and refusal on
exact-certified rules. Direct CPU and CUDA interpreters beat native on
total and job cost in all 96 cells each. Zero of eight blocks cleared
the cost gate. TRANSFER_ONLY ends S3. The 36 deferred external settings
remain unmeasured. S4 stays closed pending a new owner decision.

**[Measured, I-041 / G3 stage 0](../results/i041-2027-01-01/README.md).**
Direct recovery was fastest on 48/48 development worlds. The optimistic
proxy took 1.31–1.55× direct across cell medians against a 0.50× ceiling.
Both cost screens failed on every block at order 64. STOP retires this
learned proposer before fitting. Keep direct recovery as the reference
under these prices.

### PhaseAttn — post-hoc shared KV subspaces, portable memory and causal routing (2027-01-01)

**E0 candidate, E2 external reports/static source review, not reproduced.** [RFC #167 — PA-1–PA-5](https://github.com/jschmied/slrn/issues/167), [PhaseAttn pinned source](https://github.com/jacksonjp0311-gif/phase-attn/tree/de8fdf29553c64b7e152aabf3e66c40d7a77299a) (MIT). [v13 receipt](https://github.com/jacksonjp0311-gif/phase-attn/blob/de8fdf29553c64b7e152aabf3e66c40d7a77299a/benchmarks/phaseattn_v13_criticality_mla_and_hypersphere_receipt.json): rank-512 joint V_nope SVD retained 10/10 facts vs 0/10 independent per-head on one 9,045-token vault, but reconstructed full FP16 slots. [v14 receipt](https://github.com/jacksonjp0311-gif/phase-attn/blob/de8fdf29553c64b7e152aabf3e66c40d7a77299a/benchmarks/phaseattn_v14_live_vulkan_mla_receipt.json) reports actual latent allocation 0.951 GiB cache at 256K (55 MiB basis excluded) and separate 14K 9/10 case-sensitive and 5/5 traps. Extreme E8 degrades to 3/10 + 3/5; code 19/24 vs historical FP16 22/24. HF materializes O(T) full cache every decode. Neither compression nor variance establishes reasoning or constant state. Pre-speech threshold calibration uses the evaluated suite; not independent confirmation. Prior art: [RoFormer](https://doi.org/10.1016/j.neucom.2023.127063), [KVQuant](https://arxiv.org/abs/2401.18079), [KIVI](https://proceedings.mlr.press/v235/liu24bz.html), [Palu](https://arxiv.org/abs/2407.21118), [Eigen Attention](https://arxiv.org/abs/2408.05646), [DeepSeek MLA](https://arxiv.org/abs/2405.04434), [QuIP#](https://arxiv.org/abs/2402.04396), [StreamingLLM](https://arxiv.org/abs/2309.17453), [CacheBlend](https://arxiv.org/abs/2405.16444), [semantic entropy](https://doi.org/10.1038/s41586-024-07421-0). Full code anchors, caveats, matched controls and provisional gates in #167.

| Candidate | Existing direction | Decision |
|---|---|---|
| PA-1 | [X4-R / R-030](ideas/r-030.md), [X5 L-orth / R-014](ideas/r-014.md), [L-orth recommendation](../plan/x5-lorth-recommendation.md) | Joint vs per-head and rank-allocated/group PCA, budget matched, held-out task truth and one-hop guards. X4-R HOLD and X5-G PAUSE remain. |
| PA-2 | [R-005](ideas/r-005.md), [R-014](ideas/r-014.md) | Relative phase checks vs explicit timestamps/full re-encoding; distinguish position from content; no H2-T rerun. |
| PA-3 | [X2-A / R-030](ideas/r-030.md), [swappable latent memory / R-011](ideas/r-011.md), [protected edits / R-012](ideas/r-012.md) | Independently acquired typed records, order/conflict controls, exact slots and witnessed novel goals; fold into X2-A only. |
| PA-4 | [R-018](ideas/r-018.md) | I-040 closed the tested typed K/V carrier and receiver rank budget. Keep the text and category gates for any new mechanism. |
| PA-5 | [E-B / FRONTIER](FRONTIER.md), [X1 / R-029](ideas/r-029.md) | Pre-decision calibrated signals vs margin/semantic stop, stable wrong attractors, matched compute; no clean-ceiling rerun. |

Park E0; prefer capability-first integration, not kernel optimization. Keep existing hypotheses, verdicts and authorization unchanged. No I-record until a separately approved experiment is registered. No run, allocation or status change.

### Kronecker–Bierman fast state — covariance-aware writes and online acquisition (2027-01-01)

**E0 candidate; external report E1, inspectable research note E2 provenance, not replicated.** [RFC #168 — KB-1–KB-5](https://github.com/jschmied/slrn/issues/168); [ecto / Muni Research Note 01](https://gist.github.com/ecto/f66928e4934c6f4043ca6e3cc9f8bdf7) (2026-12-27). Claimed implementation `muni-works/mu` returned 404; no source-code verification, license verification or import. Reported: 512/512 cold anchors after ~470k idle steps, 100% raw four-hop vs 14.71% chunkwise Kronecker DeltaNet at 1,589,760 B, CPU f64 88 vs 187 µs/step token-wise. Long hidden linear-rule verifier task ungated 100/100/79/67% solved under clean/random30/adversarial30/random50, while capped windows and DeltaNet scored zero; uncapped exact buffer outperformed it. Cold-start outlier rejection failed, short exact window won, and unstructured lookup failed under fixed state. Factored late-shift and ungated corruption gates missed. Directional RLS precision is not automatically functional payload protection; exact chunk parity is relative to token-wise factored recursion, not dense RLS. Prior art: Bierman (1977), Kulhavý (1987), [K-FAC](https://proceedings.mlr.press/v37/martens15.html), [Benna–Fusi](https://doi.org/10.1038/nn.4401), [Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html), [chunkwise DeltaNet](https://arxiv.org/abs/2406.06484). Full source scope, mathematical caveats, controls and provisional gates in #168.

| Candidate | Existing direction | Decision |
|---|---|---|
| KB-1 | [Swappable latent memory / R-011](ideas/r-011.md), [R-012](ideas/r-012.md), [E-C #134](https://github.com/jschmied/slrn/issues/134) | Narrow test: correlated-key online RLS vs delta, slots, M8b, ridge and exact dense solve at matched byte/compute tiers; no clean lookup rerun. |
| KB-2 | [E-B / I-029](../results/eb-selector-2026-12-28/README.md), [X2-A / R-030](ideas/r-030.md), [X1 / R-029](ideas/r-029.md) | Raw h=1,4,8,16,32 composition, matched one-hop strength, route vs selector and semantic STOP; exact interpreter and cleanup controls. I-033 ceiling unchanged. |
| KB-3 | [R-012](ideas/r-012.md), [protected writes #153](https://github.com/jschmied/slrn/issues/153) | Selective forgetting and retention under correlated nonstationary streams; one-bank vs three-bank, warm vs cold rejection, transport of precision and payload. |
| KB-4 | [X2-A / R-030](ideas/r-030.md), [E-D #135](https://github.com/jschmied/slrn/issues/135) | Typed observations, frozen executor, identifiable unseen rule and witnessed derived goals; exact constraint solver/buffer, batch ridge, kernel regression and noise controls. I-034/I-037 verdicts stand. Fold into existing X2-A/E-D only if relevant. |
| KB-5 | [X5 / R-014](ideas/r-014.md), [X5 L-orth](../plan/x5-lorth-recommendation.md), [X2 / R-030](ideas/r-030.md) | Full vs diagonal/block/Kronecker/low-rank precision, separable vs entangled keys, held-out learned coordinates and real frozen activations; truth first, causal parity and costs second. X5-G remains paused. |

P2 conditional; no I-record, no change to current priorities, registered protocols, verdicts or allocations. KB-1 is the narrowest prospective discriminator; KB-4 is a conditional existing-line arm only, KB-2/3/5 depend on an isolated capability bottleneck. Do not equate higher memory fidelity, linear-class fitting or synthetic pointer chains with general reasoning or autonomous law discovery. No experiment started.

## Current capability review — 2026-12-28

> **Status note (2026-12-28, post-review update):** The review below was added in `83605d1` and describes `main` at `19bb50d` (preserved verbatim). Subsequent merged evidence: `I-032` Stage 2 (G1 forced-start confirmation on 8 fresh seeds, `slot-factored`) was independently recounted and merged `scoped-pass` at `64fc6da` (`docs/results/ec4-phaseB-2026-12-28/README.md`), and `I-033` (Phase C / X1 semantic HALT readout on frozen `I-032` cores) is recorded as `scoped-pass` (`docs/results/ec5-x1-2026-12-28/README.md`, preserving the caveat that `H-sem == decoded-sym` is a `33p` similarity readout on an already exact near-simplex state code, not new multi-step search/recovery).

Snapshot of main `19bb50d` (I-001–I-031) and the [#134 I-032 development report](https://github.com/jschmied/slrn/issues/134#issuecomment-8154998249). I-032 is agent-reported in the issue, not a merged result in the reviewed tree; referenced runner `bbf20e9` was not accessible from the repository at review, so no independent verification or E4 promotion is made here. [PR #139](https://github.com/jschmied/slrn/pull/139) remains an open atlas-only proposal, not measured evidence. The following priority assessment is advisory, not a change to registered experiment status, gate, compute allocation or active executor plan.

| Goal | Strongest evidence | Missing breakthrough | Priority |
| --- | --- | --- | --- |
| G1 execution | I-023/I-029 held-out D4 routing; I-028 programmable D4; I-030 two perfect but same-seed fits on unseen order-8 algebras; I-031 descriptive in-span generator composition; reported I-032 dev convergence | Reliable independent fresh-seed generalization to genuinely unfamiliar procedures; learn primitive/action semantics rather than merely execute supplied next-state/branch transitions | P0 confirm and diagnose |
| G2 latent reasoning | I-023 depth extrapolation; I-025 first-hit absorption; I-031 D4 decoder-return diagnostic | Semantic HALT without stored bit, adaptive compute that actually improves correctness, correction/replanning; no established general capability | P0 (diagnosis), after G1 valid execution for full test |
| G3 acquired knowledge | I-017/I-018 protected edits; I-028 frozen cartridge swaps; I-006–008 scoped LM retrieval/communication | Learn missing rules from observations or language, retain/edit, compose without supplied tables, transfer with no core gradients | P1 after usable G1 interface; cheap exact control may calibrate earlier |

### G1: current active direction is well aligned — but confirm before extending

- [Measured I-023](../results/exp23-long-grid-2026-12-26/README.md): 12/12 privileged scalar-B D4 seeds, novel identity d1–8 after d1–2 training; untreated answer-only 2/12. [Measured I-029](../results/eb-selector-2026-12-28/README.md): combo 8/8 each for scalar and MLP, identity-transfer gate only; positive identity initialization contributes structure; full coverage alone insufficient when parity fails.
- [Measured I-027](../results/ea-executors-2026-12-28/README.md): no tested classical arm passed either tier; this bounds tested GRU/LSTM/other implementations/recipe, not all classical or attention architectures. Indexed interpreter remains exact, important baseline.
- [Measured I-028](../results/ec1-stage1-2026-12-28/README.md): frozen programmable core executed held-out D4 cartridge swaps, 4/4 privileged and 3/4 answer-only, no test gradients. Memory-carried semantics established within familiar algebra; slots tie M8b.
- [Measured I-030](../results/ec2-stage2-2026-12-28/README.md): no arm met >=3/4 seed gate; cayley-B/group-only-B 1/4 each (same seed 891501, both perfect across eight panels); cayley-A/GRU 0/4. The 14 failures also failed fresh/replayed d1/d2 before transfer, and storage choice did not change pass sets. The next-state + branch bit supplied in Cayley records is an execution interface, not proof of planning or discovery. 222 minutes GB10; the slot-factored store used fewer bytes and was much faster to build than dual M8b.
- [Measured I-031](../results/ec3-stage3-2026-12-28/README.md), **run_valid=false, no registered gate passes:** seven eligible frozen cores composed two in-span D4 generators exactly (510/510 branch-free including 424 unstored, 1,728/1,728 routed); unseen Q8/Z4xZ2 generator transfers failed. Counterfactual identity collisions invalidate the old baked-control threshold; preserve it and use a collision-aware control in a future separately registered test rather than reinterpret the failed gate.
- [Agent-reported I-030 post-hoc mechanistic replay](https://github.com/jschmied/slrn/issues/134#issuecomment-8152300225): 9/12 B-type fits trapped in wrong initial-state addresses and branch BCE ~0.685 before answer loss; 3 escaped to true slot 0 by pass 4–5. This describes the observed initial-state trap, not universal cause or guarantee.
- **Latest [agent-reported I-032 screen](https://github.com/jschmied/slrn/issues/134#issuecomment-8154998249):** 53 min GB10; 64 development fits, 3,000/12,000 updates. B0-start0 and B6b (tied recurrence + fixed start, 220 parameters) each 4/4 qualifying in A and B, whereas B0 0/4 in both; all 16 forced-start fits 1,536/1,536 at d1/d2. Prior fixes initial state *by task design*, not learned discovery of arbitrary initial state. Recurrent-only B6r 1/4 B, 0/4 A; some arms early-cut, not a full-budget rejection. B4-A occupancy auxiliary is not strictly answer-only. Confirmation on fresh seeds 891601–891608 at 12k, with locked ranking, control arms, frozen transfer/counterfactual/wrong-table panels, awaits compute go per issue. No claim of independent unseen-algebra transfer until that confirmation.
- **Recommendation:** prioritize the already designed I-032 confirmation if authorized. It is the most informative currently proposed spend; keep slot-factored storage and the locked baseline/GRU controls, do not add geometry arms, do not redesign the test after reading outcomes. Distinguish a known-start prior from arbitrary start discovery by a later separately registered variable-start task with same permitted start metadata for controls. If transfer remains negative despite training convergence, separate wrong state, retrieved transition, branch, readout and stop before new training. If transfer passes, challenge the executor with genuinely novel primitive/composed procedures, not another rerun of familiar D4.

### G2: do not confuse correct absorption or stable repeated dynamics with semantic reasoning

- [Measured I-025](../results/exp5-halt-2026-12-27/README.md): first-hit hard absorption prevents post-STOP flips (98% without latch, 0% with); learned stop-bit detection extrapolates under tested clean records. It establishes how to stop after finding STOP, not how to infer when a task is complete.
- I-031 zero-halt-bit return task native head: 0/144 on all 12 cells, every group; D4 decoder-return read-only diagnostic 48/48 triples on all seven eligible cells, but Q8 0/48 and Z4xZ2 8–16/48. Descriptive only because I-031 gate invalid. Correct latent goal evidence already exists in familiar D4 for a narrowly defined completion detector; do not mistake oracle/read-only diagnostic for autonomous HALT.
- I-010 tied latent iteration functional miss; I-013 symplectic variation negative. Do not reopen simply to improve norm or energy. I-023/I-029 show longer correct execution under fixed task structure, not solving additional problems by deciding to think longer.
- **Recommendation:** after valid G1 execution, reuse frozen correct D4 and mixed-success cross-algebra trajectories; separate reachability from detection under zero halt bits. Start with a simple declared task-goal predicate or state/decoder/margin signal as diagnostic upper bound and matched alternative; train a tiny completion detector only if necessary. Test first-hit recurrence, wrong stable state, legal loops, unreachable goals (abstention is not success), changed goal and held-out path length. Then introduce a task with short/long budgets on identical examples, where extra reasoning must fix previously wrong solutions, not blindly execute more steps. Use #140 H6/#142 and #137 only if residual failures motivate a particular inner solver. Hard latch remains mandatory.

### G3: direct target is under-tested — protect it from unrelated optimization

- I-017/I-018 show bounded protected edit/selective memory correctness given prescribed information/keys; I-003 highlights old-fact loss/capacity trade-offs. These are storage mechanisms, not newly acquired semantic rules.
- I-006–008 frozen LM adapters: scoped retrieval/communication and late-head injection; generation/composition not established. A pre-output logit change is not evidence that the facts become available for downstream reasoning. Avoid spending on further marginal adapter accuracy absent a causal demonstration of newly derived behavior.
- I-028 validates frozen same-interface cartridge use, but supplied complete tables are not observations. #135 E-D specifically proposes to learn a cartridge from observations (D0 exact adaptive learning baseline; D1 frozen executor, compare indexed slots/M8b; D2/D3 conditional). #138 E-F tests discovering useful action geometry from interaction; no need to assume geometry before data. #140 E-G concerns uncertainty/episodic memory; #136 growth is conditional on demonstrated capacity limitation. None are authorized by this review.
- **Recommendation:** once the frozen executor has a reliable interface, use the smallest observation-to-cartridge task (learn a hidden D4 operation mapping via interaction, same observation budget and prior for exact indexed solver), with zero-write, full-table oracle, strong explicit matching/interpreter and held-out counterfactual tests. Test derived answers absent from stored records and no core gradients. D0 cheap exact calibration could be considered first when authorized; a full RL/continual/world-model run is premature. If slots match SLRN storage, keep slots and pursue learned execution/knowledge, not a forced M8b advantage.

### Whole-atlas triage against the three goals

| Studies / pending RFCs | Capability contribution | Disposition (recommendation only) |
| --- | --- | --- |
| I-001–005 pilot/retrieval, I-017–018 protected/selective writes | G3/G1 enabling controls | Reuse as needed; no standalone small-table capacity or binding sweeps without a demonstrated obstacle. |
| I-006–008 LM adapters | G3 and eventual LM integration | Park marginal adapter metrics; reopen only with causal memory-to-reasoning intervention or a meaningful real language task. |
| I-009–010 and I-015–016 geometry/readout | G1/G2 mechanism/control | Keep real orthogonal and simple alternatives; no lane/rotor sweeps without an implicated failure. |
| I-011–014, I-020 bounded writes/resonance/symplectic/curvature/coherence | Component hypotheses; negative/inconclusive | Preserve closed/inconclusive evidence, no generic reruns. |
| I-019 compilation/kernel | Efficiency only | Defer until capability limits or deployment make it a bottleneck. |
| I-021–023, I-027–031, reported I-032 | Direct G1/G2 evidence | Highest-value active line: confirm simple start prior, generalization, then semantic HALT. |
| I-024, I-026 static M8b | Efficiency and baseline | Retire failed static speed claim; no M8b victory required, use slots for G1/G2. |
| I-025 | G2 enabling invariant | Preserve first STOP hard latch, not another latch tuning study. |
| #134 E-C | G1 | Active plan; prioritize confirmation/causal diagnosis, not parallel RFC launches. |
| #135 E-D, #138 E-F | G3 (also G1) | High relevance but larger stages conditional, begin with cheap rule-learning discriminator using a proven interface. |
| #137 two-clock, #140 E-G6, #142 E-I | G2 | Targeted follow-up to valid execution, prioritize simple semantic-HALT diagnostics over physical solvers; avoid duplicate experiments. |
| #136 E-E, #140 E-G1–5, #141 E-H, #143 E-J; open #139 | Mostly enabling mechanisms | Defer pending explicit functional bottleneck (capacity, reliability, archive scale, nuisance noise, topology). No experiments from documentation-only proposals. |
| #146 E-M, #147 E-N, #151 E-R (triaged 2026-12-29) | G2/G3 ideas, E0 | Parked, no separate lines. #146: EM-4a's description-cost (MDL) arm merges into X2-A; EM-0–2 wait behind X5; EM-3/EM-4b parked ([triage](https://github.com/jschmied/slrn/issues/146#issuecomment-8190461255)). #147: causal peeling only as an optional post-hoc screen on an X2-A learned arm that passes its gate (frozen blind split, identity replay, one change at a time, equal-norm and spectrum-preserving controls, per-item decision, value and exact-execution checks, predeclared tolerances, real serialized cost incl. adapter bytes); an independent audit found the source's contraction figures are not bounds and its structured replacement not lossless ([triage](https://github.com/jschmied/slrn/issues/147#issuecomment-8200546258), [audit](https://github.com/jschmied/slrn/issues/147#issuecomment-8202077046)). #151: low priority, depth bottleneck not demonstrated; inner residual only as one HALT feature in #144, key-dependent survival only as one control arm in #148 ([triage](https://github.com/jschmied/slrn/issues/151#issuecomment-8202477168)). Sources of #147/#151 are ideas only: no code, text or derived artifacts. |
| #152 E-S (triaged 2026-12-31) | E0 external mechanism audit | Parked, no run. A1–A3 audit external code defects that change no SLRN decision. A4 settled analytically: two order-8 XOR worlds with identical pairwise role co-occurrence but different ternary maps, so pairwise role counts alone cannot recover the observed triple bindings. **X2-A design rules:** memory for rule acquisition stores typed (state, action, successor) records; only committed observations enter memory, provisional-rule inference does not mutate it, and query labels never enter it ([triage](https://github.com/jschmied/slrn/issues/152#issuecomment-8252814138)). Source: ideas only, no code, text or derived artifacts (access notice unclear at the pinned commit). |
| #158 Arbiter1 (triaged 2026-12-31) | E0, author-reported evidence | Parked, no run, no new line. Upstream numbers are source-reported only (screenshots; no code, configurations, commits or seeds) and never enter validated results. To resolve first: 8,186 tok/s above a 5,723 tok/s roofline (possibly L2-resident; residency not measured), +58.5 pp BAOAB vs Cayley, a 50 % (chance) S³ routing baseline, and HellaSwag falling while memory fired on 72.8 % of tokens. Folded: AR-6 → #134/#157; AR-7 stable-wrong-attractor control → #144/E-B/X1; AR-8 randomized-K as at most one matched control arm in X4-R Stage B (prior art: recurrent-depth training with sampled iteration counts); AR-9 matching checklist → X5 L-orth; AR-10 supplied-program / goal-only / swapped-cartridge conditions → X2-A; AR-11 → #135; AR-12 dropped (kernel/cache engineering, out of scope) ([triage](https://github.com/jschmied/slrn/issues/158#issuecomment-8253902212)). Author follow-up (issue body addendum, 2026-12-31, E1): composition chains are supplied by the harness (execution, not discovery); extra ticks cut the equilibrium residual 23.5× while fluent-text loss rose 42.5 %; cartridge memory affects only the readout; source unpublished. This answers the four source questions in the RFC; the four triage concerns above (roofline, BAOAB baseline, routing baseline, HellaSwag) remain unanswered. Decision unchanged. The linked evaccorp/spinorflow carries MITNC-1.0 and is not used. Capacity follow-up (E1, [S-003](sources/s-003.md#arbiter1-capacity-follow-up--2026-12-31), [#158](https://github.com/jschmied/slrn/issues/158)): effective rank 260.8 → 232.8 → 226.1 of D=960, projected synthetic headroom increased (orthogonal 598.0 → 707.9; manifold 379.5 → 440.3), yet WT2 K=3× loss 2.63 → 3.68. Rank complement is not unused functional capacity. Link to [E-E #136](https://github.com/jschmied/slrn/issues/136) and [protected writes #153 / R-031](https://github.com/jschmied/slrn/issues/153): validate if rank/headroom predicts new-skill acquisition and prior-skill retention before using it as a growth trigger, only within an explicitly selected existing line. No new run or allocation. |
| #159 Active latent interrogation (triaged 2026-12-31) | E0 | Parked, no run. The collision and deletion identities check out; single and pair probe contrasts are ablation and interaction contrasts (activation patching, interchange interventions), and I-034e already measured the single-mask form (reported as masked minus unmasked). Into the X4-R Stage B design: (1) a linear probe on frozen checkpoints as a first screen for whether the failed distinction is still decodable from state; failure leaves nonlinear decodability open, and only identical states under the same available query/context are indistinguishable by state-only probes; (2) joint-mask interaction contrasts, e.g. word slots × fillers, to test whether the word-slot mask effect depends on filler access (filler count and content still vary jointly). HALT point → #144. CR-1–CR-5 deferred until (1) shows a retained but unused distinction ([triage](https://github.com/jschmied/slrn/issues/159#issuecomment-8253902491)). |
| [#161 CliffordNet × SLRN](https://github.com/jschmied/slrn/issues/161) | E0 conditional proposal; E2 source [S-031](sources/s-031.md) | [R-034](ideas/r-034.md), CG-1–CG-5: grouped bivector interactions, state-dependent skew rotation, compact gFFN, causal cartridge reads and held-out composition. CG-1 only after X4-R diagnostics; CG-2 after X5 L-orth disposition; CG-4 linked to X2-A / R-011. No triage override, no run. (Identifiers renumbered from R-033/S-030 on 2027-01-02, which went to the reset records.) |
| #148 E-O (triaged 2026-12-31) | E0, E1 source (private screenshots) | Parked, no run. O0 would confirm textbook CRT and redundant-residue decoding (Fiete et al. 2008; Goldreich, Ron & Sudan 2000), and the RFC itself keeps CRT if it ties. The measured SLRN bottleneck is payload write/read (I-004 H2-T, I-002/I-003 A-K), not address range. **Design rule:** a temporal or spectral memory proposal passes single-write full-label payload retrieval before any address or capacity claim ([triage](https://github.com/jschmied/slrn/issues/148#issuecomment-8255829327)). |
| #149 E-P (triaged 2026-12-31) | E0 | Parked as a line. P0 restates established algebra (Hurwitz, sedenion zero divisors, C/H order and bracket collisions); I-032 already executes supplied associative and nonassociative tables, so the open question is acquisition (X2-A / R-030). **Into X2-A:** order twins (AB vs BA) and bracket twins ((AB)C vs A(BC), nonzero associator) as counterfactual pairs, law-equal pairs as consistency checks, abstention on nonidentifiable queries. P2 needs #136 and a P1 bottleneck ([triage](https://github.com/jschmied/slrn/issues/149#issuecomment-8255829597)). |
| #150 E-Q (triaged 2026-12-31) | E0 | Parked, no run. CGL-0 restates frame and fusion-frame theory (ker T = ∩ ker T_i); no current failure points to a missing complementary view (I-015: copies of a blind representation keep its kernel). CGL-1 may later be one R-030 arm. **Design rule:** a complementarity claim must vanish when the second view is replaced by a duplicate at equal width; test redundant-capacity controls before adding capacity. RH/GLn references are motivation only ([triage](https://github.com/jschmied/slrn/issues/150#issuecomment-8255829961)). |
| #157 Beast Box (triaged 2026-12-31) | E0, static source review | Parked, no run. BB-1/BB-2 wait for native-LM coupling after the latent-computation milestone; BB-3 overlaps A-K retention; BB-4 is arithmetic bias, not X2-A; BB-5 waits for an isolated recurrent-state failure. **Design rules:** (1) future native-LM coupling: a recurrent read must beat prefill-only and a repeated identical residual on full-answer exactness; (2) cartridge swaps pin exact bytes, record count and unchanged unrelated records, with byte identity reported separately from recall ([triage](https://github.com/jschmied/slrn/issues/157#issuecomment-8255830314)). Source: ideas only (access notice reserves AI/ML evaluation use). |
| #161 CliffordNet (triaged 2026-12-31) | E0, E2 external (not replicated) | Parked, no run. CG-1 waits on X4-R (I-034f UNRESOLVED; layer-1 interventions planned first); CG-2 waits on the X5 L-orth follow-ups; a single wedge generator has rank ≤ 2 and is not a drop-in for L-orth's learned skew. **Design rule:** an oriented or bilinear interaction claim beats a generic learned bilinear term and an elementwise-product + MLP control at equal parameters and MACs. Source: CAN has no LICENSE file; ideas only ([triage](https://github.com/jschmied/slrn/issues/161#issuecomment-8255829014)). |

### Ranked next decisions (at most three; not new protocols or approvals)

1. **G1, highest IG — I-032 locked fresh-seed confirmation.** Test whether the known-start architectural prior fixes the training trap and yields reliable transfer, not just d1/d2 development accuracy. Use the existing locked confirmation arms, controls, 8 fresh seeds and 12k schedule. Estimate workload using the registered plan/project command before approval (7 arms × 8 seeds × 12k updates = 672k maximum scheduled updates if all run full length; actual runtime not verified here; do not equate development 53 min or I-030's 222 min to this run). Existing gate and scope take precedence over this review; stop new directions if current simple control passes and only marginal geometry improvements remain. If confirmation misses, frozen causal diagnosis of converged vs failed cells before larger training.
2. **G2 — semantic completion and useful extra compute.** After valid executor trajectories, reuse #140/#142 frozen tests first; CPU/no new training initially, exact predicate and state-only controls, then small detector mandate only if evidence shows detection bottleneck. Candidate success = joint goal reachability + first semantic STOP without external halt bit, no premature STOP or post-STOP drift, held-out depth/goals, compare simple predicate. Separately require measurable correct-answer gains on identical tasks with additional compute at matched information. Estimate new training only after diagnostics, no large run authorized.
3. **G3 — acquire, store, apply missing rules.** Conditional on reliable interface; #135 D0/D1 observation-driven hidden-rule identification with frozen core, explicit solver and identical prior. CPU exact-control calibration first, no large RL training. Gate = held-out derived behavior from observations without finished table, preserved earlier rules, gradient-free core, reported interaction/compute totals and controls. Stop if task reduces to literal recall or executor cannot apply known rules.

This review covers all registered study families through I-031 and the latest reported I-032 screen but not private checkpoint/ledger contents or still-unpublished experiment receipts. No new experiments have been initiated. **Do not use the rankings as compute authorization.**

## Evidence is not a leaderboard

| Level | Meaning |
|---|---|
| E0 | Hypothesis, analogy, or untested proposal |
| E1 | Reported result or screenshot; not independently reproduced |
| E2 | Inspectable paper/code/artifact or public receipts exist; results not independently validated here |
| E3 | Scoped, independent artifact verification; does not imply reproduction of all claims |
| E4 | Controlled SLRN experiment supports a specific, preregistered claim |
| E5 | Replicated end-to-end capability on realistic independent evaluations |

Source levels describe the provenance available here, **not** the truth of every claim in the source. Internal status records distinguish completed, scoped-pass, mixed, inconclusive, closed-negative, open, and protocol-merged. A merged protocol is not an experiment result. No E5 claim is made by this atlas. Raw metrics, budgets, seeds, protocols, and known limitations live in linked primary records, not in duplicated tables.

## Agent workflow (lightweight)

1. Read the dashboard and existing results relevant to the hypothesis. Search stable IDs and synonyms before proposing duplicate work.
2. Add or update a source card (`S-NNN`) for a new lead. Record attribution, URL or unavailable status, date, exact scope, evidence level and limitations. Do not equate an LLM-written summary with data.
3. Link a single hypothesis card (`R-NNN`) to sources and internal study IDs (`I-NNN`); use the existing cards for related variants. Specify a baseline, discriminator and go/no-go criterion. A new experiment is not authorized by an atlas entry.
4. Execute the current approved protocol and retain actual receipts. Update `internal.json` with the result, status, and primary paths; add the normal project history entry. Distinguish oracle/privileged from autonomous results. Report all memory tiers, state/weights, compute and seeds as applicable.
5. Update the hypothesis status/priority only when evidence changes. Regenerate and check the atlas:

   ```sh
   python scripts/build_research_index.py
   python scripts/build_research_index.py --check
   ```

6. Keep old negative evidence and superseded IDs. Reopen a closed direction only with a materially different intervention or a demonstrated confound. Avoid creating a new approval bureaucracy: this is a navigation map, not a second experimental ledger.

## Scope and public-repo hygiene

The source cards preserve research-related paraphrases and public reference links, not private receipts, third-party code/model weights, original screenshot files or unrelated social posts. Recovered image URLs are links, not a permanent local mirror. Missing sources are identified as missing; do not infer withheld architecture details. Check each upstream license and our actual rights before importing code/data. The source archive is a best-effort snapshot, not an assurance of a complete X feed.

Priorities P0–P3 are recommendations, not new compute allocations: P0 inspect/resolve the blocking path, P1 plausible next controlled intervention, P2 conditional or exploratory, P3 defer. The chronological log remains the historical record of execution; this atlas is a cross-index.
