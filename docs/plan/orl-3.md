# ORL-3 · Can a frozen executor run an exact-certified rule at lower cost?

**S3 transfer-only design on `abab727`.** Follow the B path of the
[ORL roadmap](orl.md#s3--orl-3-transfer-into-the-frozen-executor-after-a-or-b-with-owner-go)
and [R-030](../research/ideas/r-030.md). The input is the exact solver's
submission from [I-038](../results/orl-1-2027-01-01/README.md).
Acquisition is closed. S2 stays closed. No fit, seed draw, GPU run,
new result or change to R-018 or S4 accompanies this design.

**Decision.** First test exact execution, including refusal and retention.
Then ask whether the same frozen native pipeline costs at most half as
much as **each** competent competitor at **both** 64 and 1,024 requests.
A successful transfer with no speed advantage is a useful interface
result. It cannot establish independent learning or an SLRN advantage.

## 1. Prior evidence and scope

- **Measured.** [I-032](../results/ec4-phaseB-2026-12-28/README.md)
  passed supplied order-eight transfer through d8 with forced start zero.
  [I-033](../results/ec5-x1-2026-12-28/README.md) found the exact decoded
  first-HIT predicate matched its supervised head on the prescribed paths.
  [I-034](../results/ec6-x4-2026-12-29/README.md) already ran induced
  rows through a masked frozen core. Its [cartridge builder](../../slrn/ec6.py)
  supplies a successor-dependent branch bit. S3 forbids that channel.
- **Measured.** Only enumeration passed I-038. It supplied 144 complete
  valid maps across three labelings of 48 cases. The new comparison takes
  those exact bytes through a branch-free interface, varies the start,
  tests fresh compositions and swaps, and prices the whole transfer.
  [I-037](../results/rd-j1-2027-01-01/README.md) illustrates why the
  external method needs its own tuning and a stand-alone cost.
- **Reported external work.** [Mytkowicz, Musuvathi and Schulte](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/asplos302-mytkowicz.pdf)
  parallelize finite-state computations by evaluating transitions for
  possible incoming states. [Speculative DFA matching](https://arxiv.org/abs/1210.5093)
  exploits chunking and SIMD. Here eight states permit exact short-word
  summaries, and independent queries also admit parallel table walks.
  Those techniques motivate controls. No published speedup is assumed
  for this workload.

## 2. Establish the transfer input before exposing test queries

A separate offline exporter verifies the [formal receipt](../results/orl-1-2027-01-01/formal.json)
(SHA-256 `e4296b7f4ffd7185316284ac73979f3728633a4adca621ad8c3262aaacfe0c9e`),
its freeze, and the original **formal** `raw.jsonl.gz`
(`ce993c88ca8d55e4403b0106f03e994560654ead92444ba58e674a283237321a`).
Use [the I-038 audit](../results/orl-1-2027-01-01/verify.py) and match
the [primary score rows](../results/orl-1-2027-01-01/primary.jsonl.gz)
by full key. The repository summaries alone cannot supply transitions.

1. Select `exact`, budget 64, `ordered`, blocks 0–7, E3/E2/D4/Q8/T0/T1.
   Require all 48 original submissions and the corresponding 96 relabelings
   exactly once. Require complete, compatible, valid maps, no rejection,
   full definition and one distinct transition table per submission.
   Decode only the [submitted rule field](../../slrn/orl_score.py) as
   24 signed bytes in C order `T[state,action]`. Require values 0–7 and
   each column a permutation. Allow equal images under different actions.
   T1 requires this. Never complete the remaining five columns by assuming
   a group or Latin square.
2. Freeze an allowlist binding opaque IDs, generations and rule digests to
   the source hash and row keys. Keep source keys private to the verifier.
   Original labels are primary. The others are correctness controls.
   Never send simulator rows, scores, case IDs, seeds, answers, XOR codes,
   starts used during acquisition, version spaces or branches to an engine.
   Do not regenerate S1 or use the scoring oracle to repair a submission.
3. Give every engine the same immutable record. Use four ASCII bytes
   `ORL3`, four unsigned bytes `[1,8,3,0]` for version, states, actions
   and flags, a little-endian uint64 generation, a 32-byte opaque ID,
   the 24 bytes above and SHA-256 of the preceding 72 bytes. Total 104 B.
   Validate against the independently pinned allowlist, including requested
   ID and generation. A fresh checksum alone cannot authorize a replacement.
   Reject all malformed or unbound requests before execution. Distinguish
   `INVALID` from a valid no-hit. Do not retain decoded query answers.
4. Save the archive, exporter, allowlist and serialized-record hashes.
   Archive verification and extraction are common, once-only work. Report
   their measured time, bytes and peak memory separately and also in the
   all-in sensitivity below. Each pipeline pays for its record validation,
   materialization and copies. The upstream S1 study is sunk for all arms.

## 3. Native path and the forced start

Pair block `i` with Stage 2 `B6b-A` seed `891601+i`, in order, all eight.
Freeze the 220-parameter strict answer-only core. Use the original
`ec4-s2-{seed}-B6b-A/final.pt` files. Bind to the [Stage 1 and Stage 2
manifests](../results/ec4-phaseB-2026-12-28/README.md) using
[the eligibility check](../../slrn/ec4_run.py) and match each I-033
`core_final_sha256`. Follow [the strict loader](../../slrn/ec5_run.py).
Record all hashes before development. No retraining, checkpoint choice,
analytical substitute, head fit or learned fallback. Keep evaluation mode,
FP32, deterministic operations, no autocast, TF32 or gradients. Verify
parameters and buffers stay byte-identical.

**Start adapter.** [B6b forces its first slot to zero](../../slrn/ec4.py).
For each public start x build a view using the transposition P swapping
x and zero (identity for zero). Write slot `[P(s),a]` with
`[one_hot_8(P(T[s,a])),0]` for a = 0,1,2. Keep the ninth lane zero.
Columns 3–7 are zeroed, invalid, and rejected before lookup. Decode with
the same P and transport the goal too. The transformed transition
satisfies `T′(P(s),a) = P(T(s,a))`, so arbitrary starts need neither a
synthetic input edge nor a changed core. Prebuild and charge all eight
views once per installation.

Use [slot-factored storage](../../slrn/ec2.py) with eight distinct
`op_dictionary()[512:520]` keys. One FP32 key bank costs 384 B. Each
8 × 8 × 9 view costs 2,304 B. Sharing keys yields **18,816 B** per
eight-view bank before metadata, masks, permutation storage, checkpoints,
temporary batches and copies. Count actual allocations, including any
retained 24-byte table. Charge construction, certification, lookup and
disposal. Decode every valid cell back to the original bytes.

**Execution.** Use a slot graph for the supplied word only. Node t uses
`node_dictionary()[512+t]`, both successor keys point to t+1 (last to
itself), the action key comes from the word and the halt lane is zero.
Start at node zero. Bypass the graph on empty inputs. For length one add
a second, unreachable node with its own distinct key and zero payload
because [unique](../../slrn/routing.py) takes the top two scores. Reject
any read of this node. Use length buckets or the same distinct-key padding
rule in batches. The graph costs 628 B per node plus 192 B per initial query
before sharing. Charge packing and actual sharing. Equal links deliberately
remove branching. The old [I-033 graph validator](../../slrn/ec5.py)
rejects equal links, so use a separate straight-line validator and
independent reference. Never invent a second route or supply a branch label.

Execute the actual [EC4CayleyCore](../../slrn/ec4.py) inference steps.
At each live hop read the graph by address, force the first slot or use
the frozen tied recurrent selector, call `read_op_cartridge`, normalize
the embedded successor and uniquely decode the core logits. Compute the
original gate with zero branch input and identical links. Ignore the
learned halt logit. Only decoded states may answer or trigger HIT. No
direct carry of a table index to the next step. Fail ties, nonfinite
values, wrong addresses or padding reads. The live-row loop follows
[I-033](../../slrn/ec5.py). Compare every executed prefix on calibration
and audit probes against stock `forward` in hard eval, which emits K+2
steps. Compare addresses, selected slots and predictions exactly, and
hidden states within maximum absolute error 1e−5. Extra stock steps
belong only to this parity check. Require the actual recurrent path on
timed calls. A host table loop, lookup-only compiled substitute, cached
answers or wrapper that merely invokes a core earns no native credit.

**Checkpoint pins.** The dispatcher reported these full-file SHA-256
values for B6b-A. Recheck them against the local files, plans and reports.
A mismatch stops the study before either draw.

```text
891601 03f8254c60fe8ba8b09a173c3f9d61abb4e8d3315578acbbad07afcb8aaec69b
891602 927f076fc92c53b0299dd7a0f8bee33b3e29e5f216d90187eea2a4a1bf718fa9
891603 bee8d19756a1ad25a0349cc876195da248bfece5c4e217947379d65f7ba61cdd
891604 b52ce411049ecf549f37ddce3c8c16815172bc93f736bfe307544eb9a2f880c6
891605 8db9a221ca1baf3722975185a7e22692b9ddcedf6dd9f02dc89b83ddf6da8328
891606 2534ed1d125bdb76d8e35adad4181b15e9595327e87bfc8b908c93ad3da05ac7
891607 80f0d5fbb3918594ee19e052e7400677bd2cf79a85a6030d3d4abfe1122332e3
891608 cebfaaf556429db37dfb5bfe9d8a6fe3808ea6f545e33fcffa0d57743175587f
```

## 4. Requests, exposure and falsification

**Public interface.** Given a bound rule, start x and word w, END returns
the final opaque state and read count. HIT also takes a goal and returns
the first positive step reaching it, that state and the actual read count,
or `NO_HIT` with the length consumed. No t=0 hit even if x is the goal.
An empty word returns x or `NO_HIT` with zero reads. Stop a HIT lane on
the first match. The suffix cannot change the result. No subsequent graph
or transition read for that lane. Input validation and packing may
inspect the whole word. No-hit refers only to the supplied word.
A separate scalar checker walks the original certified bytes, independent
of all timed implementations. Compare whole outputs and audit prefix
states and read addresses. Commit predictions and counters before grading.

**Exposure.** Use 891823 for local smoke only. The reserved development
root is 891852 and the reserved sealed root is 891855. Neither is drawn
by this document. Pin the code, tools, compiler flags, device, model,
packet manifest, comparator grid, clock calibration and reservations.
Maintain a distinct smoke namespace.
Use the [one-use ledger guard](../../slrn/frozen_study.py) separately for
each formal root. Mark DRAWN atomically before generation, retain partial
results on failure and forbid replacement seeds. Use separate NumPy PCG64
streams via `SeedSequence([root,3,block,case,tag])`. Number cases in
section 2 order from zero. Use tags 1–6 for calibration permutations,
starts and goals, words, request order, control probes and timing order.
Use case index 4 for both twins on tags 1–5. For timing, use the
actual case index. Save every generated permutation and request digest.

- Development uses 24 calibration records. Take the certified submissions
  from blocks 0–3, conjugate their states and permute their actions by
  independently sampled nonidentity permutations, shared within each
  twin pair. Give these records new opaque IDs and verify transport of all
  24 cells. Use corresponding checkpoint indices 0–3. This deliberately
  reuses laws while holding out requests. Only global implementation
  choices may change. No specialized code, result cache, rule-specific
  table or per-ID policy may survive the split. No simulator transitions
  or new acquisition run are needed.
- Before opening the test root, seal the native and direct settings,
  binaries, timing repetitions, resource forecast and hashes. For the
  external grid freeze the winners or the complete blind selection
  procedure in section 6, according to the development result.
  Use **only the 48 existing base I-038 submissions** for test timing.
  No S1 root is touched. Count
  eight paired blocks. Relabelings do not add independent replications.
- For each rule form sixteen shuffled tiles of 64 requests.
  Each tile crosses eight starts, lengths 9, 15, 31 and 63, and END/HIT
  once. Assign HIT goals by a fresh permutation of 0–7 per length and tile.
  Draw words uniformly without replacement within each start and length
  from the three letters, independent of answers. Exclude calibration
  words at that length across all starts, including transported versions,
  from test sampling. Use rejection sampling of letter tuples without
  enumerating long-word spaces. These lengths occur in neither S1
  calibration nor its test list. Q=64 uses the first tile and
  Q=1,024 uses all sixteen. Freeze request hashes before execution. Give
  every engine identical host integer inputs, ordering and output schema.
  No answer-conditioned sampling, cross-request answer cache or query
  disclosure during installation. Keep test probes outside tuning. Report
  by length, task, case and block.

**Mandatory controls outside the timed mix.** Run each chosen pipeline
with the same adapter and binary as in timing. Audit all 24 edges from
all eight starts, empty words, every ordered pair and all words of lengths
3 and 4. For every start and letter use four repetitions and all eight
goals to test first positive return, a repeated earlier hit, last-only hits
where present and absent goals. Include capped prefixes ending immediately
before and at a hit. Replay the first tile under fresh,
independent nonidentity state and action permutations with the rule, goals
and requests transported together. Undo the permutations and demand exact
equality, including refusals. Also check the archived I-038 relabelings
against their own certified bytes. Inspect all eight slot prototypes,
recurrent selectors and decoder winners. Compare to the original frozen
path on the valid probes before relying on an optimized loop.

- Install all six rules under independent handles. Snapshot bytes and
  outputs. Replace T0 by T1 under the same logical handle with an approved
  generation increment and then restore T0 under another increment.
  Replay the *same* exhaustive edge list, HIT probes and first tile after
  each change. Require exact agreement with the incoming rule everywhere,
  an actual change on every distinguishing edge, and identical unaffected
  transitions. The independent checker must find at least one distinguishing
  edge. Include its new endpoint as a one-step goal. Reject stale generations.
  Check all five other handles byte-for-byte and replay their probes after
  each change. Synchronize outstanding work before publishing replacements.
  Report installation, swap, invalidation and retention cost separately.
- Challenge validation with an empty candidate set, multiple distinct
  completions from a known ambiguous S1 plant, truncation, duplicate IDs,
  wrong dimensions, out-of-range values, nonbijective columns, a changed
  record with recomputed checksum but no authorization, invalid actions
  and wrong bindings. Require explicit refusal and no partial writes.
  With the audit harness alone, inject a valid but different authorized
  rule in place of the intended one and separately corrupt a reachable
  stored cell after validation. The checker must detect each substitution
  or the engine must reject it. Disable one recurrent selection in a fault
  copy to force a wrong slot on a two-step probe. Require a trace failure.
  These positive controls must fail as intended. No injected fault is used
  for tuning or counted as a normal query.

## 5. Strongest alternatives and timing

Use the GB10 host and GPU under the same dispatcher allocation. All arms
receive the certified record directly. Let simpler competitors use the
24 bytes as their runtime and skip needless conversion. No graph, branch
or kernel overhead is imposed on them. No Python scalar timing baseline.

| Pipeline | Fixed development choices |
|---|---|
| Native B6b-A | FP32 live-row evaluation on CPU or CUDA, whole list or microbatches of 64. One CPU thread for the host path. |
| Direct exact interpreter | Compiled C++ byte-table walk on one CPU core and a fused CUDA walk with one thread per request, 128 threads per block. Run both. |
| Own-tuned external CPU | Compiled scalar, four-way interleaved or 16-lane vector lookup with active masks. For END compare base-three chunk tables of widths 1, 2 and 4. Cross each with one and four pinned worker threads. |
| Own-tuned external GPU | Compiled CUDA, independent requests, 64/128/256 threads per block, shared or read-only global table, END widths 1, 2 and 4. Include packing, launches and transfers. |

Chunk entries map each starting state and k-letter word to its endpoint.
Build them from the submitted bytes only. Charge `8 × 3^k` bytes for
a uint8 layer plus dictionary, packing, remainder and scratch costs.
Walk remainders normally. HIT uses a direct, masked, per-letter walk
with immediate retirement in every variant. Vectorization must never
allow an inactive lane to issue another logical read. Include a plain
compiled CPU loop even if tuning is costly. An unsupported required path
makes the comparison incomplete. No fallback to a slow emulation.

Give each tunable family its own development search. Keep every attempt
and reject settings with any error or missing output. For each family
choose **one** setting across both workloads by minimizing the larger
of its two ratios to the family's fastest correct median development
job at the corresponding Q, then summed medians, peak bytes and listed
grid order. Collapse identical native batch choices at Q=64 for execution,
charging shared measurements to both settings. Use the median across
all 24 calibration rules for each Q.
No test result may select a device, batch size, checkpoint, method or
cutoff. A win requires comparison against both direct interpreters and
both external winners. Section 6 permits a conclusive negative decision
against the direct interpreters alone. Publish all measured curves,
failed settings and omissions. Identify the cheapest correct alternative
only among the measured pipelines.

**Clock protocol.** Use host monotonic nanoseconds, synchronized at both
boundaries, from host inputs to complete host outputs. Capture aggregate
process CPU and GPU events separately. Include allocation, scheduling,
packing, dispatch, copies, synchronization, decode and validity checks.
Keep clocks, affinity, concurrency, compiler, precision and power policy
fixed and logged. Use one process per pipeline with the same warm-service
policy, no competing job, and no resident rule or query state between jobs.
Time process/context startup and artifact loading separately. Use two untimed
warm-up jobs on smoke fixtures per setting and Q before measurement. No test warm-up.

A job starts with one host record. Validate, build and install once, then
serve the Q requests as one list. Return results in supplied order and
release the rule. Repeat the **whole** job, including setup. Use three
interleaved rounds per setting during development and seven paired rounds
on test. Within a round use a precommitted random rotation of engine order
and reverse on alternate rounds. Fix per-setting repeat counts from smoke
so an aggregate interval spans at least 5 ms, 1,000 clock ticks and 100
empty timer pairs. Divide by repetitions. Consume and check all outputs.
No subtracting timer overhead, retaining rule-specific caches or timing
only a fast suffix. A zero or unresolved primary interval invalidates
the timing comparison. Archive raw intervals and flags for every round.

**Cost rule.** For each arm, rule and Q let D be the median complete
job wall time. Let F charge once the full standalone development search,
including unsuccessful trials, preprocessing, compilation, specialization,
verification and process/runtime startup and loading. Charge shared work
in full to each standalone arm. Pre-existing frozen training and the
upstream S1 acquisition are outside transfer. Include the 104-byte input,
expanded tables, dictionaries, graph, model, code, buffers, host/device
copies and peak live allocations in a separate storage ledger. Price
per-block cold checkpoint loads explicitly. No fold or query amortization
of tuning in the primary comparison.

- Primary standalone cost `C(Q) = F + D(Q)`. Require `2 C_native ≤ C_alt`
  at both Q against every alternative on the same rules. Separately
  test `2 D_native ≤ D_alt` on those rules. If only C clears, attribute
  the advantage to total cost including tuning and withhold a deployment
  speed claim. Report both ratios and paired round spread. For the
  archive-inclusive sensitivity add the same measured
  export cost once and sum all 48 jobs with one search and each required
  runtime/checkpoint load once. Also report batch-one and device-resident
  timing on the first d63 END request per rule as diagnostics only.
  No credit for a kernel-only ratio.
- Equal risk means full exact coverage with no wrong answers, false
  commitments, missed stops, read-cap errors or retention regressions.
  Require correctness on **all eight blocks**, every case and every valid
  control. Require the primary paired inequalities on all six cases of
  the same **at least seven of eight blocks**. Show all exceptions. No
  pooling endpoints, HITs, seeds or repetitions into extra block votes.
  Report the number of paired rounds clearing each ratio per comparison.
  Flag sensitivity if fewer than five of seven agree with a median win.

## 6. Dispatcher budget and stop rule

**Prior, unmeasured.** Expect **transfer only**. At each hop the frozen
220-parameter core reads the graph and slot-factored cartridge, embeds
the state and decodes it. A compiled CPU walk indexes a 24-byte table.
Expect native D to be orders of magnitude larger and little setup F for
the direct interpreter. Charge actual compilation, startup and validation
even there. A native win on C would be surprising. Before accepting one,
audit the raw timings, standalone F charges, synchronization, actual
recurrent reads, comparator builds and output consumption. Recount from
the frozen evidence without changing the gate or rerunning the draw.

### When the direct comparisons suffice

1. **Development first.** On the same 24 records and both Q, run the four
   native settings and both direct interpreters first. Select native by
   section 5. Fix each standalone F independently of whether another
   family runs. The fixed interpreters pay their own setup and checks,
   never a search over other methods. Exclude study-only timing repetitions
   from F for every arm. Charge actual selection work in full, including
   all calibration rounds used to select a setting.
2. **Choose the schedule.** For each calibration rule, Q and direct
   interpreter compute the three paired gaps
   `gᵣ = 2(F_native + D_native,r) − (F_direct + D_direct,r)`,
   using complete job times per round. Flag a block if any one comparison
   has all three gaps positive and the median gap exceeds their range
   (maximum minus minimum). Count distinct blocks once. This conservative
   spread check only schedules work. It gives no sealed votes.
   With fewer than two flagged blocks, complete both external searches
   before test exposure and run all five pipelines together as planned.
3. **With at least two flagged blocks, defer both external searches.**
   Freeze their exact grids, toolchains, inputs, selection code, tie breaks
   and both possible timing schedules before drawing 891855. Run the full
   sealed transfer, HIT, swap, retention, refusal and fault checks for the
   native winner and both direct interpreters. Complete all eight blocks,
   six cases, both Q and seven paired rounds. Use the section 5 C gate
   without a spread adjustment. Require valid, competent direct controls.
   Missing or invalid evidence cannot trigger a cost rejection.
4. **Decide from sealed evidence.** Intersect the passing block sets
   across both direct interpreters and both Q for all six cases per block.
   If fewer than seven blocks survive, skip the 36 external settings.
   Adding competitors can only shrink that intersection. Record exactly
   which blocks and comparisons failed and mark external costs unmeasured.
   A development loss alone cannot settle this result. The test requests
   and four additional checkpoint pairings can reverse it.
5. **If seven or eight survive, finish the comparison.** Automatically
   execute the precommitted external searches in isolation on the saved
   891852 inputs only. Give the selector no sealed records, timings,
   outputs or operator choices. Bind its two winners by hash before they
   receive the original sealed requests. Run their full controls and
   seven paired rounds with the unchanged native winner on those same
   jobs. Use this second native measurement only for the two external
   comparisons. Keep the original direct comparisons binding. Intersect
   all four passing sets on the same blocks. No new draw, timing choice,
   second tuning charge or replacement of an unfavorable result. If
   isolation or completion is impossible, mark advantage unresolved.

### Dispatcher allocation

**Planning estimate, unmeasured.** Request one exclusive GB10 allocation,
up to four pinned host workers, no training, **30–50 minutes** expected
and **60 minutes hard wall** including calibration and receipt writing.
Allow 5 minutes for intake and smoke projection, 15 for development, 25
for sealed checks and timing, 5 for audit and 10 contingency. All GPU
work goes through the dispatcher. Log GPU active time as well as wall time.

- At Q=1,024 even a rectangular full-length graph uses at most
  `1024 × (63 × 628 + 192)` bytes, under 39 MiB. Replicating a selected
  view with keys adds 2.625 MiB. Keep one pipeline and one rule active
  during timing. Run the six-handle audit separately. Stream traces to
  disk. Budget **4 GiB device and 6 GiB host**, including context and
  libraries, with a combined 8 GiB ceiling on shared memory. Log process
  RSS, system free memory and CUDA allocated/reserved peaks separately.
  Avoid double-counting shared pages. Record the observed high-water mark.
- **Pre-draw amendment, 2027-01-01.** The dispatcher reported
  4,195,749,888 B sampled host PSS on smoke 891823 at 4ce0c1d. This
  leaves 94.6 MiB under the original 4 GiB host cap. Five services stay
  resident while one executes. Smoke covers both Q and a six-handle
  block. Retaining both formal splits, exclusion sets and serialization
  buffers can increase memory further. Raise only the host allowance.
  Enforce the unchanged 8 GiB combined ceiling as well as both individual
  ceilings. Conservatively check the sum of sampled host and device
  peaks, which may overcount unified memory. The runner enforces caps only at samples.
  The dispatcher checks available memory at admission and has no per-job
  cgroup limit here. Require fresh smoke on the amended
  pins before either draw. Timing, choices, gates and seeds are unchanged.
- At most 42 development settings (4 native, 2 direct, 18 external CPU,
  18 external GPU) give 6,048 timed groups before sharing. Five frozen
  implementations give 3,360 test groups. A direct rejection after
  deferral takes 864 development and 2,016 test groups. A reversal takes
  all 6,048 development groups and 4,032 test groups including the second
  native series. Budget for the full continuation before exposure even
  when deferring. Time both Q sizes on smoke,
  including the slowest microbatch, complete setup, repetitions and checks.
  Project each group's measured duration times its count, add separately
  projected verification, diagnostics, loading, tuning and I/O, and add
  25% headroom. Recheck remaining wall and memory with actual development
  costs before claiming the sealed root. If projected time or memory
  exceeds the allocation, report infeasible before the next exposure.
  Do not remove competitors, cases or repeats to fit.

### Stop in this order

1. Missing provenance, malformed fixtures, failed independent controls,
   contamination, absent native path, unavailable required comparator,
   unusable clocks or cap exhaustion prevent a comparative win. Preserve
   completed correctness evidence separately. Report the reason and last
   completed stage. No substitute checkpoint, redraw or automatic retry.
2. With a valid fixture, a wrong native output, refusal on a valid input,
   missed first hit, wrong swap, change to an untouched rule or acceptance
   of an invalid input fails transfer. Stop the advantage claim immediately.
   A failed alternative cannot create a win by disappearing.
3. If transfer passes but the common block set for both workloads falls
   below seven, record **transfer only** and stop. Report measured ties
   and any strict classical dominance. A tie gives no advantage.
4. Only correct native execution clearing the total C gate at both Q
   against all four alternatives earns a **scoped transfer advantage**
   for these existing rules and request distribution.
   Report the frozen core, adapter and exact supplier separately. No
   acquisition, planning, learned HALT, retention under training, LM or
   broader runtime claim follows. S4 requires a new owner decision.

Archive the pre-draw pins, exposure events, split and request hashes,
transport checks, chosen and rejected settings, raw predictions, timing
groups, failures, memory ledgers and a per-block gate table. Require an
offline recount from those artifacts, including the input binding and
all control outcomes, before publishing a result.
