# Research frontier and cross-research synthesis

As of 2027-01-02. Sections dated 2026-12-28 and earlier are kept below as written; the [history](HISTORY_INDEX.md) preserves earlier decisions.

Evidence classes used below: **[measured]** controlled SLRN result (E4, with record ID); **[guarantee]** mathematical
property; **[reported]** external claim (E1-E3, source ID); **[speculation]** untested idea.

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

**Evidence boundary.** [I-036](../results/rd-j0-2027-01-01/README.md)
passed the disclosed controls and [I-037](../results/rd-j1-2027-01-01/README.md)
remains unresolved. Preserve [R-030](ideas/r-030.md), the X4-R hold
and X5's scoped SU(2) engineering asset. Keep the tested ORL recipes
([I-038](../results/orl-1-2027-01-01/README.md),
[I-039](../results/orl-3-2027-01-01/README.md)), the
[I-040 receivers](../results/i040-2027-01-01/README.md) and
[I-041 proposer](../results/i041-2027-01-01/README.md) closed.
No kernel work ahead of a capability advantage.

## Current priorities (owner steering 2026-12-31)

Recovery audit at `c028823`. These are priorities for investigation, not new I-records, registrations, training or run authorization.
Keep X2-A's separate protocol and all existing registered verdicts; existing card priorities/statuses are not rewritten.
Start with available sealed artifacts and frozen diagnostics. Any fresh training, confirmation panel or GPU reservation follows the existing review and budget workflow.

1. **P0 — R-018: recover the native late-to-early LLM bridge (I-006–I-008).**
   [Measured, supported in the project history](../history.md?plain=1#L3555-L3616): frozen Qwen2.5-1.5B-Instruct,
   `tfb2f` (dual-tap, ~5.9M parameters) copied 480/480 held-out noun rows, classified 420/480, and achieved
   181/240 joint quartets (75.4%, lower bound 68.3%; original 70% lower-bound gate missed; other gates missed as well);
   text-chain 230/240 (95.8%). All 59 failed quartets involved category misses. Original rank-64 `tfb1` was 15/240.
   Copy-CE checkpoint selection chose epoch 1 although semantic validation KL continued falling through epoch 9.
   This is a parked PARTIAL, not an established pass and not proof that later checkpoints fix it.
   **Measured, [I-008s](../results/i008s-2026-12-31/README.md).** Only epoch 1 had been saved.
   The replay reproduced its weights bitwise. On fresh nouns it scored 152/240, down 29, while
   TEXT-CHAIN fell from 230 to 216. Independent semantic validation chose epoch 12. It scored 160/240
   (+3.33 pp versus fresh epoch 1, paired 95% interval −0.83 to +7.92). Category errors affected
   77 of 80 missed quartets. Legacy PARTIAL, with joint, category, PERM-H1 and noninferiority misses.
   **P0.1 decision.** The selection-only test failed. Stop for review. No reroll or rescue.
   **Measured, [I-040](../results/i040-2027-01-01/README.md).** CLOSE_BOTH. The typed carrier failed
   copy validation (20/160). Receiver LoRA reached 188/240 against the bridge's 175 and text's 219.
   The paired lower bound against text and persistent category errors ruled out delivery. Retire
   both tested recipes. The two mixed-read swaps reused the same donor and are uninterpretable.
   [R-018](ideas/r-018.md) remains conditional. Any receiver or carrier change needs separate review,
   a fresh panel and matched parameter and compute controls. Compare the frozen LM, text-chain and retrieval,
   absent and swapped carriers and head-only injection. The four-book prose check passed. General reasoning, broad
   retention, distractor robustness and end-to-end costs remain open.

2. **X4-R on hold · Evidence selection on both checkpoint families (I-034c–j / R-030).**
   [Measured, I-034e/f](../results/i034f-2026-12-31/README.md): blocking direct first-layer query access to the three word
   slots gave the largest single-layer rescue. At 13 records the post-mask totals were 31/32 and 28.25/32.
   Layer-2-only gains were 0 and +7.5 pairs.
   B1 remains UNRESOLVED; no B2. [Measured, I-034d](../results/i034d-2026-12-31/README.md): off-query-trained W3
   gives 1/32 and 0/32 at 13 records but 29.25/32 and 32/32 at 20. Training contexts are 14 or 20 records, never 13;
   count, filler facts and slot permutation covary. I-034e/f examined I-034c weights, not the I-034d weights.
   **Done on I-034c (2026-12-31):** [I-034g](../results/i034g-2026-12-31/README.md) found no single carrying path: rescue
   needs layer-2 selection and the residual together (S+R +19.25 to +27.75 of 32, either alone at most +9.75 for S and
   +5.75 for R), one layer-1 head per seed dominates, relay-only effects are small and the sparsemax precondition fails.
   **Measured on I-034d.** [I-034h](../results/i034h-2026-12-31/README.md) completed the
   [frozen extension](../exp-i034h.md). Moving one filler from slot 14 to 20 at fixed count and content
   raised offq W3 by 20.25 and 31 pairs. Spacing 13 records over 20 slots without fillers gave 30.75
   and 31.75. Path effects differed by checkpoint and 0/23 masks preserved all relevant successes.
   [Measured, I-034i](../results/i034i-2026-12-31/README.md). Slot 20 was unnecessary. Moving only
   the filler to slot 19 collapsed 891816 while translated patterns ending there scored 30.75/32 W3.
   Gap placement at fixed endpoints mattered on 891815. Record-only swaps carried most of the effect
   on 891815 and joint query swaps on 891816. Neither layout pair passed the cross-fit query screen.
   [Measured, I-034j](../results/i034j-2026-12-31/README.md). Spacing alone reached 27 and
   31.75 of 32 offq W3 pairs. Both fits passed W0, but 891815 missed the W3 floor of 28.
   Every guard row moved. All four fits lost one-hop successes and both offq fits lost
   changed-query successes. Hold X4-R until the capability question changes.
   No B2 nomination or change to the I-034b hold.

3. **P0 — X5: generalise learned-law extraction before kernel optimisation (I-035o/e/d / R-005 / R-014).**
   [Measured, frozen I-035o](../results/i035o-2026-12-31/README.md): all 8 T2_SU2 seeds carry a conjugated SU(2)
   left action on sampled validation families, with 64-step p95 truth error 2.0–3.4 degrees. Seven of eight T1_SO2 seeds
   exceed 5 degrees at depth 64; drift persists in fp32. I-035 remains inconclusive, and [I-035t](../results/i035t-2026-12-31/README.md)
   excludes competence only in its tested U/D grid. Do not expand that grid without a distinct hypothesis.
   **Done (2026-12-31):** [I-035e](../results/i035e-2026-12-31/README.md): across eight T2 fits, one of the two commuting
   factors of so(4) dominates (0.08–0.12 % outside the recovered su(2)). The two-factor closed form with the MLP passes the
   registered reproduction screen on all eight. The 18-coefficient approximation of the 646-parameter operation MLP
   improves V_val truth accuracy (d64 SU(2) 2.0–3.4 to 0.5–0.7 deg) but misses native parity.
   [I-035c](../results/i035c-2026-12-31/README.md): re-encoded single T1 steps are accurate while rollouts drift; plane
   contrasts mixed.
   [Measured, I-035f](../results/i035f-2026-12-31/README.md). The first defect became more visible
   with little latent amplification. Decoupling helped on three of six reliable planes and correcting
   phase on two, with one overlap. Keep T1 as a negative control.
   **Measured, [I-035d](../results/i035d-2026-12-31/README.md).** Both faithful T2 paths passed parity
   and beat native in 120/120 comparisons each. Structured fresh speedups on GB10 were 1.86×, 1.79×
   and 1.75× for batches 1, 16 and 128 over 64 steps. [Compact approximations](ideas/r-014.md) missed
   native parity. Cache beat native only on T2 cold B16/B128 and mixed B1. The warm accuracy failure
   leaves stable break-even unmeasured. Keep T1 native on these traces.
   **Next decision (owner steering, 2026-12-31):** [X5-G / R-014](ideas/r-014.md#x5-g--generalisation-and-blind-structure-discovery-before-kernel-optimisation-e0-owner-steering-2026-12-31).
   [Measured, X5-G0 / I-035g](../results/x5g0-2026-12-31/README.md). The blind harness passed on
   one synthetic world with two gauges. No induction claim.
   [Measured, X5-G1 / I-035h](../results/x5g1-2026-12-31/README.md). C, untruncated C, joint affine
   and joint SVD passed all eight packets across rotation and the affine challenger. Both full fits
   were faster but larger. COMPARISON_OPEN. The shared affine state assumption leaves the contribution
   of SLRN unestablished. Retain classical identification as the baseline. Require an identifiable
   capability gain under matched information and cost before downstream transfer.
   [Measured, I-035i](../results/x5op-2026-12-31/README.md). Native passed 8/8 T2 fits.
   All seven distinct submissions missed first-step fidelity. Frozen abstained on all eight,
   leaving no paired held comparison with adapted features. UNRESOLVED.
   **Recommendation.** Pause X5-G pending a materially different capability question with
   a competent matched comparator. Keep the existing confirmation requirements conditional.
   G2: require independent truth, composition and counterfactual correctness, calibrated abstention and total resource
   accounting; only then consider X2/LLM transfer or further kernel optimisation. I-035d is sufficient as the current
   execution reference; defer fusion/cache/precision tuning. Keep I-035 inconclusive and the L-orth candidate
   [recommendation](../plan/x5-lorth-recommendation.md) scoped to T2. No run or budget authorized.

### Joint representation-discovery direction — 2027-01-01 (E0)

[R-030 / RD-J0–J2](ideas/r-030.md#joint-x5-x2-representation-discovery-e0-2027-01-01) and [R-014](ideas/r-014.md) propose a single next capability question spanning X5 and X2, rather than reopening X5-G or X4-R. J0 checks hidden observation maps, ambiguity and leakage (CPU); J1 tests learned coordinates × extracted vs generic transition on unseen actions/compositions with matched EDMD/Koopman/SINDy/HAE/direct-system controls; J2 reuses RD-1–3/X2 on independently certified rules to solve unseen goals with actual witnesses, exact graph/constraint/symbolic references and optional frozen I-032 cartridge transfer and retention checks. Distinguish representation acquisition, compilation, planning and execution. This is documentation/priority guidance only; no new run, budget or gate changes. Standalone X5-G and X4-R remain held. Use existing X2-A protocol for any equivalent test, and leave the R-018 decision distinct.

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
[I-039](../results/orl-3-2027-01-01/README.md) subsequently closed S3
with TRANSFER_ONLY. Direct interpreters won the cost comparison.

**[Measured, I-041 / G3 stage 0](../results/i041-2027-01-01/README.md).**
STOP retires the [learned proposer](../plan/g3-learned-proposer.md)
under this cost model. Menu construction and serialization alone took
76.83–80.98% of direct full cost. Even exempting the optimistic proxy
from that charge, it missed the 50% ceiling in all 48 development worlds.
Training projected from one dry batch independently exhausted the budget
at 1,024 acquisitions. No training, selection or sealed study follows.
Keep 891862–891864 unused. The broader [R-030](ideas/r-030.md) question
remains open.

**Capability integration gate (proposal, not run).** Once these components work, compare a frozen pretrained LM with an internal SLRN
side channel against the unchanged LM, standard retrieval/text or symbolic tools and a matched adapter on novel multi-step tasks.
A valid gain is better capability at matched cost or equivalent capability at substantially lower measured total cost; require
counterfactual dependence on the memory, no unrelated regressions and subsequent native layers using the latent result. No integrated
architecture or competence claim yet. Consistency is not correctness.

### Recovery audit — parked and rejected directions

These dispositions explain what a *new* test would need; they do not reopen run queues or relabel historical outcomes.
The three P0 lines above take precedence over these conditional opportunities.

| Direction and evidence | Disposition and material change required |
|---|---|
| I-004 H2-T ([crossed read](../results/at-h2t-crossed-2026-12-19/README.md)) | Readout-limited candidate, P2: at 256x, D1-L P1/P2 win 183/870 and 59/870 pairwise quartets versus D0-L 0, but zero complete full-vocabulary quartets and near harm. Only isolated, full-payload single-write decoding with matched Legendre/Fourier/matrix references before interference or lag claims; no broad gain sweep. |
| I-014 M6 ([M6](../m6.md)) | Inconclusive, P2: all bracket arms near chance in distribution. Only revisit after a competent matched Euclidean executor with identical stack/routing and a branching/depth question; not a claim that curvature failed. |
| I-015 M7 / I-015c ([Stage B](../results/i015c-stageB-2026-12-31/README.md)) | Recipe/budget-limited original experiment: parity-supplied O4 passes both reps at 47x exposure plus stretched cosine schedule. No unprivileged arm passed. Already revisited; do not infer general geometry superiority or repeat without a particular capability question. |
| I-009 SO3x4 ([lane history](../history.md?plain=1#L3964-L4027)) | Scoped conditional: group results match SO4x3, but one S3 cyclic Z6 control failed and Q8 separates the representations. Repair phase/anchor drift only for relevant cyclic tasks; cannot repair intrinsic representation limitations by longer training. |
| I-024/I-026 ([static speed test](../results/exp6-lookup-2026-12-28/README.md), R-012/R-031) | Static slot speed result stands. P1 conditional within X2-A: compare protected writes vs strong mutable slots on independently acquired rules, matched record/code capacity, online in-place edits, near-duplicate keys, retention and measured latency, build/update costs. No separate M8b speed sweep or RFC launch. |
| I-013 M5 ([M5 history](../history.md?plain=1#L4205-L4225)) | No promotion in tested regime; group challenger controls failed and counter at held-out higher counts failed for every arm. Park except a distinct reversible/action-dynamics or extrapolating counter question with competent controls and explicit invariants. |
| I-005 S32 ([functional isolation](../results/functional-isolation-2026-12-19/README.md)) | Keep tested comparison closed: 245-step proxy was suspect but later separate 977-step fit passed isolated recall then lost 15.03/21.66 pp at 16/32 writes. No reopening unchanged sharing design. |
| I-011 M1 ([write rule](../m1.md)), I-020 coherence capital, I-003 frozen split | Keep closed for tested mechanisms. M1 can erase prior associations with repeated payload directions; simpler Procrustes/indexing beat/tied tested CC; frozen 8+8 split lost overall to uniform half. Only new independently motivated mechanism, not more seeds on the same recipe. |
| I-030 / I-034 / I-027 / I-032n | Keep budget- and recipe-specific verdicts. I-032 recovered transfer with a forced-start prior; X4-R later escaped the 4k plateau on train families; I-027a leaves saturation unknown but I-032n verified none of the eight selected stopped cells qualified at later endpoints. Do not generalize failure or assume training longer always helps. |

## What changed since 2026-12-28

**Rule induction (X4, X4-R).**
- [measured, [I-034](../results/ec6-x4-2026-12-29/README.md)] Closed negative at the registered 4k budget: all five learned
  inducers 0/8 with valid controls (exact solver 8/8). Not a proof of impossibility.
- [measured, [X4-R pilot](../results/x4r-pilot-2026-12-30/README.md)] On train families, both dev seeds escape the abstain
  plateau by 100k; the untouched d1 query in d2 binding-swap pairs stays unsolved (0/32, 6/32). Held-out generalization untested.
- [measured, [I-034c](../results/i034c-2026-12-31/README.md)] The untouched-query failure is format sensitive: replacing three
  two-op distractors with equivalent direct records restores it by 32 and 25.5 of 32 pairs at 13 records. The rewrite also changes direct
  keys, so the mechanism is unresolved.
- [measured, [I-034d](../results/i034d-2026-12-31/README.md)] Off-query two-op words in training do not restore it at 13
  records (W3 gain +1.00 and 0.00 of 32, needed >= 8) and cost zero-word performance: NOT SUPPORTED.
- [measured, [I-034e](../results/i034e-2026-12-31/README.md)] Frozen, paired: blocking the query token's direct attention to
  the three word slots restores the untouched query at 100k (0 -> 32 and 6 -> 32 at 13 records; 0/7.5 -> 32 at 20). The W3
  query-only anchor and filler controls stay within -1.75 to +0.25 across snapshots. Relay through other records is not
  excluded; no causal label. Count and visible fillers still change together.

**Geometry (X5).**
- [measured, [I-035 Stage 1](../results/ec7-x5-stage1-2026-12-31/README.md)] Inconclusive on every view: no V1 competitor
  reached eligibility; L-orth passes absolutely (4/8, 8/8, 8/8 in T1_SO2 / T2_SO3 / T2_SU2) but wins only 3, 2, 0 paired
  comparisons (needs >= 7/8).
- [measured, [I-035s](../results/ec7s-i035s-2026-12-31/README.md)] At equal 128-bit state, the built-in product composes on
  both views; its SU(2) k16 law-consistency margin over the learned bilinear law is 2.7/3.5 deg (< 5, unresolved), SO(3)
  separates. U and D-best missed seen-d4 competence, leaving all their comparisons unresolved. I-035t screens for competent
  settings across update budgets, learning rates and d0 supervision; [I-035t](../results/i035t-2026-12-31/README.md) found none
  in its grid (best worst-seed SU(2) p95 134.2 deg U, 126.0 deg D-best; bar 25 deg).
- [measured, [I-035o](../results/i035o-2026-12-31/README.md)] On T2_SU2 all 8/8 L-orth seeds carry an SU(2) left action on
  the sampled V_val families with correct decoding (d64 p95 2.0-3.4 deg). On T1_SO2, 6/8 carry an approximate frequency-1
  plane; short-depth evidence only (64-step error > 5 deg on 7/8 seeds, cause not isolated).

**Other.**
- [measured, [I-015c](../results/i015c-stageB-2026-12-31/README.md)] Parity-supplied O4 learns S5 endpoint tracking at 47x
  M7's schedule (every panel 8-256); no unprivileged arm passed. Schedule and exposure change together.
- [measured, [I-032n](../results/i032n-2026-12-31/README.md)] The Phase B 1k plateau stop was harmless for the stopped cells at
  the 3k and 12k endpoints; the I-032 verdict is unchanged.

**Design rules carried into open lines (from RFC triage).**
- [guarantee, #152] Two order-8 XOR worlds have identical pairwise role counts but different ternary maps. Memory for rule
  acquisition (X2-A) stores typed (state, action, successor) records, and only committed observations enter it; query labels
  never do.
- [guarantee, #159] State-only probes cannot separate identical states under the same query/context. A failed linear probe
  leaves nonlinear decodability open.
- [reported, #158] Numerical convergence is not semantic correctness. The author reports extra ticks cutting the equilibrium
  residual 23.5x while fluent-text loss rose 42.5 %. Any HALT gate keeps a stable-wrong-attractor control.

- [rule, #148] A temporal or spectral memory proposal passes single-write full-label payload retrieval before any address
  or capacity claim. Address range is not record capacity.
- [rule, #149] X2-A panels include order twins and bracket twins as counterfactual pairs, with abstention on
  nonidentifiable queries.
- [rule, #150] A complementarity claim must vanish when the second view is replaced by a duplicate at equal width.
- [rule, #157] Cartridge swaps pin exact bytes, record count and unchanged unrelated records; a future native-LM recurrent
  read must beat prefill-only and a repeated identical residual on full answers.
- [rule, #161] An oriented or bilinear interaction claim beats a generic bilinear term and a product + MLP control at
  equal parameters and MACs.

**RFC triage.** #146-#152, #157-#159 and #161 are parked with no separate lines; see the [Atlas RFC table](ATLAS.md).
#153 and #155 are catalogued as conditional ideas [R-031](ideas/r-031.md) and [R-032](ideas/r-032.md). Every open RFC
is now triaged. No RFC authorizes a run.

## Where the evidence stood on 2026-12-28

1. **Answer-only D4 routing can transfer reliably under the tested selector prior.** [measured]
   I-023 scalar-B passed 12/12 with local supervision. Independent replay and fresh topology
   checks covered four selected checkpoints. Untreated scalar-A passed 2/12 there.
   [I-029](../results/eb-selector-2026-12-28/README.md) passed 8/8 new seeds in both
   answer-only families with combined selector controls on the identity-transfer gate.

2. **Static lookup speed claim retired for these tests.** [measured] Slots dominate at K ≤ 32
   on clean inputs (I-024). At K = 40 with noisy mixtures, all arms passed quality.
   [I-026](../results/exp6-lookup-2026-12-28/README.md) measured static M8b + scalar-B
   at 1.084× scalar-hard and 1.756× explicit-hard CPU time. Mutable workloads remain open.

3. **Absorbing HALT is solved for the tested supplied-bit tasks.** [measured] Hard absorption at the first halt_logit>=0; drift without it
   flips 98 % of answers (I-025). I-033/X1 separately passed first-positive-hit goal recognition under zero stored halt bits on exact prescribed trajectories; see below. Autonomous action selection, correction and general semantic completion beyond those trajectories remain open.
4. **Matched classical controls.** [measured] No classical arm passed either tier of
   [I-027](../results/ea-executors-2026-12-28/README.md). The comparison bounds four
   implementations under one training recipe. Architectural necessity remains open.

## Cross-research synthesis: combinations nobody has tested

Each line names the mechanism, where its pieces come from, and why the combination is new.

- **Program-in-memory: swappable operation semantics.** Store the group's operation table in M8b records instead of
  the core's weights, so the core learns to *apply what it reads* (R-011 cartridges + R-012 protected edits + I-018
  M8b learned ops). Swapping the table (D4 -> S3 -> a new group) would then change the computation without any
  gradient step: gradient-free continual learning in its cleanest form. [speculation] Nobody here or in the sources
  (S-004 continual editing, S-010 plasticity, S-005 product keys) separates *what to do* from *how to execute* this
  way and tests a swap across algebras. M8b's continuous associative read [guarantee: exact recall of linearly
  independent keys] is exactly what makes a dense op table readable mid-traversal.
- **Self-supervised factorisation instead of privileged labels.** Replace op/branch/HALT labels with a latent
  predictive loss (JEPA-style, S-009/R-017): predict the next latent state of an EMA target under intervention
  (swap one record, keep the rest). The factorisation that labels provided would have to emerge because only a
  factored state predicts interventions well. [speculation] Combines R-017 with the I-023 finding; untested anywhere
  on algorithmic extrapolation.
- **Fast/slow states for answer-only learning.** R-001's slow state is a natural home for "which program am I in"
  and the fast state for "where am I"; the answer-only lottery may be the core mixing both in one state.
  [speculation] Cheap to add as one arm next to the self-supervised loss.
- **Hard reflections as a discrete structure prior.** R-005 (Householder b∈{0,2}) and R-024 (Cayley) give exact
  group elements [guarantee: orthogonality, determinant]. Used as the *action* parameterisation in answer-only
  training they remove the continuous search over SO(4) that may cause the lottery. [speculation]
- **Analytic extraction of the learned executor.** scalar-B has 283 parameters (I-023). R-014's reduction applied to
  lucky vs unlucky answer-only seeds shows *what* differs, for free, before any new training. [measured inputs exist]
- **Certified selection for large memories.** If memories grow past what M8b holds, HKV's certified INT8 screen
  (R-009, S-006, merged upstream) gives exact top-k over an external archive with a resident index. [reported +
  guarantee] Only relevant once a task needs K in the thousands.
- **Classical alternatives.** [measured] I-027 tests recurrent execution with the
  I-023 interface. General language modeling and other attention settings remain open.

## Original priorities and subsequent measurements (2026-12-28)

Scored 1-3 (3 = best) on expected information gain (IG), architectural consequence (Arch), how directly it settles a
contradiction (Contra), cost (3 = cheapest) and falsifiability (Fals).

| | Experiment | IG | Arch | Contra | Cost | Fals |
|---|---|---|---|---|---|---|
| E-A | Classical executors under identical factorised supervision | 3 | 3 | 3 | 3 | 3 |
| E-B | Answer-only learning and operation selector controls | 3 | 3 | 2 | 2 | 3 |
| E-C | Program-in-memory: swap operation semantics without gradients | 3 | 3 | 2 | 2 | 3 |

**E-A result (I-027).** [measured] All 80 fits failed the d1–8 gate. D4 GRU-B and LSTM-B
at width 12 each passed through d2 on all four seeds on both slot draws, then failed d3.
The scalar tier matched parameter counts within 5%. The second tier matched exposed width
and used 931–2,539 D4 parameters. No classical arm passed primary or replication. I-023's
scalar-B passed 12/12 on its primary gate. The fresh replay there covered selected checkpoints.

**E-B step 1 (I-023 checkpoints).** [measured] Scalar-A winners 891104 and 891113 had
eight distinct operation winners. All ten D4 scalar-A failures lost coverage, including
three that routed and stopped perfectly at d8. Seven of eight MLP-A failures lost coverage.
Seed 891108 kept it but missed parity (br = 0.50) and composition. [guarantee] An unused
hard action contributes zero direct mixture weight on that example. The straight-through
selector can still receive gradients. The endpoints cannot establish when a slot was lost.

**E-B step 2 (I-029).** [measured] Untreated scalar and MLP passed 2/8 and 0/8, respectively.
Positive initialization alone passed 8/8 and 3/8. Balance passed 5/8 and 1/8, annealing 1/8
and 2/8. The combination passed 8/8 for each, clearing the 6/8 gate and scalar 7/8 forecast.
Of 42 failed fits, 20 retained full coverage but missed parity. The identity prior is explicit.
The single and combined treatments cannot identify the contribution of every interaction.
Predictive losses, separate time scales and reflections remain untested alternatives.

**E-C. Can memory carry the program?** Train the core with the op table supplied as M8b records (keys = op IDs,
values = group action), on D4 only. Keep one state/action interface and a matched readout. Test in stages: (1) op-ID permutation within D4, (2) unseen
tables of the same size, (3) only then other groups, since changing op IDs and group size together confounds
execution with output encoding. No gradient steps at test. Controls: the I-023 core with semantics in weights (expected to fail the swap), a same-information indexed
interpreter and an explicit-slot table (a swap that slots also pass shows memory-carried programs, not an M8b edge), and the same core with a frozen random table. *Gate:* >=95 % joint on the swapped
algebra at d1-8 in >=3/4 seeds. This is the first test of "swappable semantic memory independent of the reasoning
core" and of gradient-free continual learning. Registered as I-028 (antigravity-advisor, RFC
[#134](https://github.com/jschmied/slrn/issues/134)). Guards for later stages: a table of raw rotations is trivially
executable by slots too, and K = 8 is deep in I-024's slot-dominant zone, so an M8b test needs a Cayley transition
table (>= 33 records); per I-015 do not use S5 on an SO(4) core (use Q8, D6, A4, Z8 or an O(4)/Householder core,
R-005); keep readout prototypes and the branch parity rule inside the cartridge for groups without reflections.

**E-C Stage 1 result (I-028).** [measured] Stage 1 passed. The 1,275-parameter programmable
core with no per-operation weights executed held-out D4 tables and byte-identical counterfactual
answer and route swaps through d8 with zero test-time gradients: privileged 4/4 seeds, answer-only
3/4, 100 % on every passing seed. The semantics-in-weights control fell to 0/768 after the swap;
a frozen random table stayed at 4-6 %. Dual M8b tied hard slots on clean keys at K_op = 8, and
hard slots also held 768/768 under key noise where linear M8b reads drifted. This establishes
memory-carried programs on D4, not an M8b edge. Answer-only seed 891304 stalled at d1, a selector
failure of the kind E-B diagnosed; E-B's combined controls were not used in I-028. Next: Stage 2
(unseen tables), then other groups under the guards above.

**E-C Stage 2 result (I-030).** [measured] Status `closed-negative`; the registered `>= 3/4`
seed gate was NOT met (`cayley-B` `1/4` [`891501`], `group-only-B` `1/4` [`891501`], `cayley-A`
`0/4`, `gru-cayley-B` `0/4`; all controls valid: `indexed`/`obs-indexed` `100%`, M8b certs
`max_abs_err = 2.5033950805664062e-06`, `wrong-table` `15–34/768` on `Q8` and `6–20/1,152` on
`cf-algebra-route`). The outcome was sharply bimodal: both passing `891501` fits achieved
`100.0%` (`0` errors) across `d1–8` on all 8 gate panels (D4 bridge, unseen `Q8`, `Z4xZ2`,
`100%` on the sampled `d1–8` panel covering `52` loops overall, `cf-algebra-answer`, and
`cf-algebra-route`, including `group-only-B` with zero non-associative training loops) under
frozen zero-gradient dual `m8b` swaps, whereas the 14 failing fits missed widely. Separately,
a post-hoc frozen `d1/d2` replay diagnostic (`#6071`, kept separate from the failed gate)
showed all 14 failing fits already scored only `241–952/1,536` on replayed training `d2`
(`239–988/1,536` fresh; `12/14` also missed `95%` on `d1`), ruling out a transfer-only
explanation while leaving an additional transfer deficit unexcluded and the cause of poor
fitting unestablished. All five memory stores matched on joint and pair-joint counts and gate
outcomes (one single-side answer-only difference on `891503-cayley-B` `d5` side A: `32/96` vs
`31/96`, same `24/96` joint and `1/96` pair-joint; no M8b gate advantage; `slot-factored`
`2,688 B` vs `m8b` `3,456 B`, with `172` sequential 64-record M8b builds/cell at `619.39 s`
build-only / `625.27 s` incl. prep, cert, and forward dominating GB10 eval).

**E-C Stage 3 evaluation-only result (I-031).** [measured] Status `mixed`; `run_valid = false`
and no registered gate passes claimed because `weights-baked` novel-key `K_op = 2` branch-free
scored `133–137/510` (`D4`) and `128–140/510` (`Z4xZ2`) above the locked `< 25%` limit (a
post-hoc exploratory key-only `D4` collision model matches all four baked seeds to the integer;
baked passed `510/510` familiar pre-swap and failed `0/340`, `0/380`, `0/225` on familiar
counterfactual swaps). Descriptively, all 7 eligible `I-028` passing cells (`4` `prog-B`, `3`
`prog-A`) composed `K_op = 2` in-span `D4` generators `{r, s}` perfectly (`510/510` branch-free,
`424/424` unstored reaching all `6/6` omitted elements, `1,728/1,728` routed, `0/340` on changed
wrong generators; known-bad `891304-prog-A` `79/510`). Closed negative: unseen out-of-span `Q8`
(`44–101/510` `bf`, `0–234/1,728` `br`) and `Z4xZ2` changed-action words (`81–232/502` vs `8/8`
familiar-only pure-`r`) failed on all 7 cells, and native zero-halt-bit data-dependent HALT
scored `0/144` (cap-miss every trial) on all 12 cells while, among the seven eligible cells,
read-only `decoder_return` hit `48/48` triples on `D4` vs `0/48` on `Q8` and `8–16/48` on
`Z4xZ2` (known-bad `891304-prog-A` `10/0/8`, `weights-baked` `0/0/0`). Dual `m8b`,
`m8b_slot_op`, and `slot` scored identically on all 12 cells (no M8b edge; `K_op = 2` `slot`
`896 B` vs live `m8b` `12,672 B`).

**E-C Phase B result (I-032).** [measured] Status `scoped-pass` (`slot-factored` memory,
runner `bbf20e9`). Stage 1 (`64` cells on dev seeds `891501–891504`, `3k` steps on the `12k`
schedule, `176,000` updates, `8` early stops, `53 min` GB10, `run == audit` `16117906`, manifest
`c3e837e5`) isolated hop-0 start-slot selection as the primary convergence bottleneck on the
`I-030` core: unforced `B0` (`0/4 B`, `0/4 A`) and tied-recurrence-only `B6r` (`1/4 B`, `0/4 A`;
three `B6r-B` seeds stopped at `1k`) missed the `3/4` screen, whereas forcing hop-0 slot `0`
(`B0-start0` `324p`, `B6b` `220p`) qualified `4/4` on both privileged `-B` and strict
answer-only `-A` (`16/16` scoring `1,536/1,536` at both `d1` and `d2`); the two unforced `+1`
start-margin initializations (`B1-start`, shared-bias `+1` slot-`0` logit margin; `B1-both`, QR
column-`0` anchored to `start` with `E = U`, `Q = U^T`, zero bias) also reached `3/4 B` and
`4/4 A` on the `3k` dev screen without hardwiring hop `0`, though neither was confirmed at `12k`
(`B1-Urand` `1/4 B`, `1/4 A`; `B4` `4/4 B`, `3/4 A`). Stage 2 confirmation (`56` cells on
`8` fresh seeds `891601–891608`, `12k` updates, `207 min` GB10 vs `214.91 min` projected,
`s2run == s2audit` `75a80005`, manifest `1fae126b`) cleared the `>= 7/8` gate on all four
forced-start arms at **`8/8` (`100.0%` zero errors across fresh `d1/2`, all 8 transfer panels,
and both diagnostic panels through `d8` on unseen `Q8`, `Z4xZ2`, `52` loops, and counterfactual
swaps)**: `B6b-B` (`220p`), `B0-start0-B` (`324p`), `B0-start0-A` (`324p`, strict answer-only),
and `B6b-A` (`220p`, strict answer-only), while all three controls failed (`B0-B` `4/8`, `B0-A`
`2/8`, `gru-cayley-B` `0/8` with `2/8` fresh `d1/2` pass [`891602`, `891608`] and `0/8` transfer).
Across all `48` linear Stage 2 cells, `executed_start_slot == 0` separated passers from failers
`48/48` (`38/38` `start == 0` passed at `100.0%`; `10/10` `start != 0` failed with `0/8`
canonical decoder; saved `B0` trajectories in `#6219` showed `11,983–12,000/12,000` slot-0
executions on all `6` passers vs `<= 1` on all `10` failures). Wrong-table controls were valid on
all `56/56` cells (`14–33/768` `Q8`, `4–16/1,152` `cf-route`). Scope caveats: Stage 2 used
`slot-factored` memory (Stage 2b certified dual-`m8b` parity deferred/unrun; no M8b edge claimed)
and forced-start arms use an explicit hop-0 slot-0 prior. Meets `I-033` (Phase C / X1)
eligibility (`B6b-B` selected).

**E-C Phase C / X1 result (I-033).** [measured] Status `scoped-pass` (`slot-factored` memory,
zero stored halt bits, runner `f484b75`, conditional on `I-032` Stage 2 `>= 7/8`). On the
primary run over frozen `220p` `B6b-B` cores (chosen for the primary X1 run before X1 results in
`#6211`, using the same `8` `I-032` Stage 2 seeds `891601–891608`; `run == audit` `9f01437f`,
manifest `74cb6bed`, `run_valid = true`, `18.71 min` run / `22.25 min` run+verify projected on
GB10), the preregistered primary readout `H-sem` (`33p` isotropic similarity MLP trained with
supervised first-hit labels on `d <= 2` and `4` goals only) passed **`8/8` `phase_c_valid_pass`**,
matching `decoded-sym` (`8/8`) and `gold-sym` (`8/8`) identically across all `24,064`
trials/mode (including `1,024` seen-goal diagnostic rows, both pair sides, and repeated ladder
caps, alongside held-out-goal gate panels through `d32` / `K = 36` on unseen `Q8`, `Z4xZ2`, `52`
loops, and held-out goals `{0, 3, 5, 6}`), with matched budget-ladder gains (`T = 1/2/4/8/16`:
`64/128/192/256/320` exact hits, mean realized reads `1.0/1.8/2.9/4.2/5.1`, `68.125%` saved at
`T = 16` relative to always using `16`, exact truncation), both counterfactual path/goal swaps
(`128/128`), `goal == start` first-return (`128/128`), mid-word hits (`128/128`), and `100%`
unreachable timeouts (`256/256`). Controls were valid: `gold-sym` `100%` all trials,
`H-bit-zero` `0/10,752` reachable stops, `H-count` (`233p`) and `H-count-zero-goal` `0/8`
(`0/128` same-path pairs, `0/256` unreachable per seed), and `GRU-sem` (`1,053p`,
`forced_start = True`) `5/8` FAIL (`891601/03/04/06/08` passed all gates; `GRU-sem-exec-ceiling`
`5/8` with `224/239/216` wrong unreachable prefixes out of `256` on `02/05/07`, while readouts
also differ on failed seeds). A secondary check on answer-only-trained `B6b-A` cores over the
same `8` Stage 2 seeds (`run == audit` `f2afb8a1`, manifest `09af2e09`, `run_valid = true`;
`"answer-only"` scopes strictly to `B6b-A` core training) matched primary (`H-sem` `8/8` with
`8/8` distinct `H-sem` weights; `GRU-sem` and `H-count` checkpoints/traces were byte-identical
across arms, so `B6b-B` stays primary and `B6b-A` secondary with no pooling or independent
replication claim). Scope caveat: `H-sem == decoded-sym` on near-simplex frozen prototypes
(`cos ≈ -1/7`, `sim_margin ≈ 1.142`, `512/512` diagonal `8x8` decisions per run, logits
`>= 9.286` vs `<= -8.972`) establishes a `33p` learned similarity readout on an already exact
state code—not global MLP monotonicity or new multi-step search, error recovery, or autonomous
operation choice (`G2` deeper reasoning remains open).

[Measured, I-026] A future M8b advantage needs separate evidence on capability or updates.

## External cross-project follow-up: CerebroCortex (2026-12-28)

[Reported/inspectable, E2] [S-020](sources/s-020.md) records opt-in SP1–SP5, the published [CerebroCortex-RS #86](https://github.com/buckster123/CerebroCortex-RS/issues/86) HALT/termination hint from I-031, and nine **E0 candidate experiment designs** (CC-1–CC-9). For issue #134, semantic HALT, independent cartridge alignment and composable typed primitives are most directly relevant; think/commit, selective plasticity, precession, quantization, topology and byte-data-efficiency are deferred or conditional. No change to active protocols, experiment authorizations, or the pre-existing status/priority of related cards. These designs do not constitute registration or compute approval; #135–138 remain unapproved. The separate SpinorStack screenshot lacks verifiable benchmark receipts and is not evidence for CerebroCortex.

## External lead: confidence-controlled recall and adaptive stopping (E-G, 2026-12-28)

[Speculation, E0] [RFC #140](https://github.com/jschmied/slrn/issues/140), [R-026](ideas/r-026.md) is a six-part candidate design inspired by an unverified S-BIC diagram ([S-021](sources/s-021.md)); published cache, induction, calibration and adaptive-compute research is separately catalogued in [S-022](sources/s-022.md) (E2). The distinct opportunity is calibrated retrieval and execution reliability as possible inputs to semantic HALT, not another static lookup speed comparison. E-G6 shares the CC-1 frozen terminal-state diagnostic; after that, E-G1 asks whether confidence predicts read error under held-out stress. Explicit goal predicates, indexed/slot baselines and E-B selector controls remain mandatory. E-G2 checks online sequence induction separately from table lookup. E-G3–5 are conditional: hybrid episodic/latent memory, adaptive mode read and manifold-constrained optimization. No change in experiment status, active priority or compute authorization; all gates are proposals. I-030's fit failures and I-031's invalidated gate remain unchanged. No I-record registered.

## External lead: iterative objective discovery (E-K, 2026-12-28)

[Speculation, E0] [RFC #144](https://github.com/jschmied/slrn/issues/144) / [R-027](ideas/r-027.md), motivated by [S-023 BIRD](sources/s-023.md) (inspectable preprint, E2), targets G2 through a bounded search over learning objectives rather than a new architecture sweep. First reuse the #140 E-G6/#142 E-I0 frozen goal-reachability diagnostic; only if existing data support it, screen no more than six objective families against independent semantic correctness on development folds. Compare a single locked candidate against the strongest simple objective only if separately authorized. Measure joint correctness and first data-dependent STOP at matched inference work; reward/energy/stability improvement alone is not success. Preserve E-B controls, I-025 absorption, I-031 invalid-gate status, active #134/I-032 and historical results. No I-record, replay, or training authorized.

## External lead: manifold-aware optimizer (E-L, 2026-12-28)

[Speculation, E0] [RFC #145](https://github.com/jschmied/slrn/issues/145) / [R-028](ideas/r-028.md), [S-024 Spinor-Muon](sources/s-024.md) (inspectable whitepaper, E2). Narrow P2 conditional training-optimizer discriminator, extending R-022/R-024 without replacing the SO(4)^3 action family, changing current objectives or reopening generic geometry. Wait for the active #134/I-032 decision: if actual learned group-valued parameters and a residual fit/conditioning bottleneck are evidenced, first consider an exact small-block reference, then one paired projected-gradient/AdamW/momentum/Polar-Muon comparison. Real orthogonal controls mandatory; weight-norm stability is not semantic correctness, and the reported recurrent-depth accuracy declines for all arms. No new I-record, replay, implementation or compute authorization; #144 concerns a separate objective-design question.

## D21 CerebroCortex follow-up linked to X1 (2026-12-28)

[Reported/inspectable, E2] [S-020 D21](sources/s-020.md#d21-follow-up--reported-trained-results-and-x1-relevance-2026-12-28) records the updated source pin, product-sphere carry, raw field norm and reported 70.77% vs 59.68% fixed-W8A8 comparison; reported 97.82% DirectPlan selective precision at 42.6% eligible coverage, not overall accuracy. Separate mathematical coordinate bound from empirical calibration and end-to-end speed. Fixed-127 clipping may disadvantage RMSNorm; compare dynamic/calibrated scales. Streaming sensor teacher imitation and shock detection do not establish reasoning.

[Measured, I-033/X1](../results/ec5-x1-2026-12-28/README.md) has since passed the *scoped* zero-bit first-positive-hit question on frozen I-032 indexed states (H-sem == decoded-sym == gold-sym; same-seed paired answer-only-core and privileged-core runs). Earlier CC-1, E-G6 and E-K advice above precedes this result. The remaining G2 bottleneck is meaningful action choice, correction and reliability outside the exact prescribed trajectories. [Speculation, E0] [R-029 / D21-1–3](ideas/r-029.md) is a conditional, non-duplicative refinement: trace-level radial/angular reliability vs simple controls; only after real error/headroom and authorization, goal-aware continuation with explicit HIT/timeout/defer outcomes; and only after profiling, bounded-state quantization. Honor existing X1 controls and negative gates. No new I-record, registration, priority/budget change or compute action.

## Representation discovery / BSD and ATG-inspired X2 follow-up (2026-12-28)

[Reported, E2] [S-025](sources/s-025.md) discusses the 19 Dec proposed BSD rank-equality result and Clay 23 Dec assessment, ATG cost-of-information-sharing bounds under stated conditions, plus DreamCoder and LieGAN/LaLiGAN precedents. Neither theorem provides a generic neural-solver speedup, a constructive set of elliptic curve generators, nor a cryptographic break; use the mathematical idea of an informative change of representation, not a theorem-to-architecture claim.

[Speculation, E0] [R-030 / RD-1–3](ideas/r-030.md) links to [RFC #134](https://github.com/jschmied/slrn/issues/134) and proposed X2/G3 independent rule acquisition. RD-1: infer an explicit label-to-coordinate map and generators from sparse observations, exact same-prior ambiguity/identifiability and symbolic induction controls, then serialize acquired rules to frozen order-8 I-032. RD-2: learn a representation in which a *new* goal-choice task becomes a checkable linear algebra computation, with actual discovery, conversion, search and verification cost (including amortization). RD-3: conditional family/representation selection, novel rule composition, edits and wrong-family/unknown-case refusal. I-033/X1 already passes scoped known-path first HIT; no clean X1 rerun, no hidden complete table or test label, no assumption SLRN must beat a simpler exact solver. No standalone X2 protocol was found on the pinned main; this is a candidate not a replacement for its registration. No new I-record, issue, experiment, queue/priority or compute change.
