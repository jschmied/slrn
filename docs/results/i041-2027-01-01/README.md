# I-041 · G3 learned proposer stops before training

**Measured in SLRN, 2027-01-01 · STOP.** Retire the proposed learned
query policy at this budget. Direct recovery was the fastest certified
method in all 48 development worlds. Even with the correct table supplied
for free after one untrained score pass, the proxy took **1.31–1.55×**
the full direct cost across cell medians. To justify a training proposal
it needed to take at most **0.50×**. Both cost screens failed on all four
blocks of every order-64 cell.

This is the [stage 0 engineering decision](../../plan/g3-learned-proposer.md#cpu-stage-0-and-stop-rule)
for [R-030](../../research/ideas/r-030.md). There were no optimizer
updates, held-family draws or transfer tests. Keep 891862–891864 unused.
The result gives no general lower bound on learned acquisition.

## What was measured

A world has two sets of m = n/2 named states. Public access pairs
the sets. Each of the remaining k − 1 actions hides a matching on a
disclosed graph with four possible destinations per row. A paid two-step
probe tests one edge. Three negative answers suffice to determine the
fourth possibility, so direct recovery costs at most 6m(k − 1) transitions.
All ten bounded comparators used two-step probes. Direct recovery used
67.86–81.94% of this bound across worlds.

Four blocks each crossed three orders, two action counts and two
development families. Family 0 uses disjoint complete 4 × 4 tiles and
family 1 uses connected circular support. Each comparator ran once
before the screen. Then ten comparators and the proxy ran in seven
interleaved rounds per world. A full cost adds the world's common
menu construction and public serialization time once to median
acquisition wall time, including paid replies, certificate construction,
serialization and independent checking. The best full cost was direct
in every world.

The optimistic proxy read the public input and scored once with the
untrained 6,594-parameter model. It then received the true table,
serialized it and checked shape and support. It paid for no menu
construction, teacher, observations, retries or uniqueness proof.
The separate empty-transcript check rejected every such proposal as
uncertified. The proxy measures cost with those advantages. It earns
no credit for acquisition.

## Decision by cell

Entries are medians over four blocks. Each ratio is computed within
a world before taking the median. Times are milliseconds. Fit/direct
is the projected training charge per acquisition divided by direct
cost. Miss columns count blocks out of four. Only order 64 gates the
decision.

| Family | n | k | Direct | Proxy | Proxy/direct | Fit/direct | Proxy misses | Fit misses | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tiles | 16 | 4 | 1.134 | 1.760 | 1.552 | 701.0 | 4 | 4 | — |
| Tiles | 16 | 8 | 2.612 | 3.572 | 1.372 | 304.3 | 4 | 4 | — |
| Tiles | 32 | 4 | 2.230 | 3.147 | 1.413 | 356.5 | 4 | 4 | — |
| Tiles | 32 | 8 | 5.228 | 6.966 | 1.331 | 152.1 | 4 | 4 | — |
| Tiles | 64 | 4 | 4.477 | 6.041 | 1.348 | 177.6 | 4 | 4 | STOP |
| Tiles | 64 | 8 | 10.520 | 13.828 | 1.315 | 75.6 | 4 | 4 | STOP |
| Circular | 16 | 4 | 1.153 | 1.763 | 1.527 | 689.4 | 4 | 4 | — |
| Circular | 16 | 8 | 2.611 | 3.591 | 1.371 | 304.5 | 4 | 4 | — |
| Circular | 32 | 4 | 2.246 | 3.147 | 1.399 | 353.9 | 4 | 4 | — |
| Circular | 32 | 8 | 5.247 | 6.961 | 1.333 | 151.5 | 4 | 4 | — |
| Circular | 64 | 4 | 4.485 | 6.090 | 1.358 | 177.2 | 4 | 4 | STOP |
| Circular | 64 | 8 | 10.517 | 13.882 | 1.326 | 75.6 | 4 | 4 | STOP |

**The proxy alone stops the line.** Let D be the best full cost and P
the optimistic proxy. More than one block with 2P > D in any order-64
cell suffices. P/D ranged from 1.307 to 1.574 over individual worlds.
Since D − 2P was negative in all 48, no finite reuse count can reach
the 2× target at these measured prices, even with zero training cost.

**Training is a separate estimate.** One forward/backward batch over
16 worlds and 64 prefixes took 529.927410 ms with synthetic ranking
targets and unchanged weights. The planned 3,072 worlds × eight passes
at batch 16 imply 1,536 batches, or 813.969 s at that throughput.
At 1,024 acquisitions that is 794.891115 ms each before teacher or
optimizer cost. This estimate alone exhausted the half-cost allowance
in every world. No full training time was measured.

**Why fewer queries did not suffice.** Menu construction and public
serialization consumed 76.83–80.98% of direct full cost across worlds.
At the measured common charge even a free downstream procedure would
miss the half-cost target. The proxy failed despite its exemption.
The active table used a median 48.8% of direct's queries across paired
worlds and still took 119.4% of its full time. Direct remains the
reference under this observation price. More expensive observations,
other implementations and other priors were outside this screen.

## Verification and records

- The CPU run at `27f0bdaacb7f58c86805b4556a3d24f3c7df3234` used
  engineering root 891861 once. One Linux logical CPU (5), one thread,
  no CUDA, 4 GiB cap, 3,600 s limit. The controller reported 46.396 s
  including build and internal recount, peak RSS 834,629,632 bytes.
  The external verification ran separately. No comparator timed out.
- The small exhaustive check covered 576 two-action products and 2,304
  decisions and rejected 1,728 planted bad proofs. The runner verified
  support separation, public-input isolation, simulator agreement,
  deterministic transcripts and the resource caps.
- The archive digest and all nine listed checksums matched. At the
  runner commit, `python -B -m slrn.g3_stage0 --recount "$OUT/stage0.json"`
  returned `STOP` from the saved evidence. This replay hashes the
  producer binary without loading it. Keep the report and its sibling
  `stage0.json.d` together.
- A separate standard-library check read 480 preliminary records and
  3,696 interleaved records. It verified each reported table against
  the saved truth, evaluated paid replies directly from access pairs,
  and independently checked all 480 distinct comparator/world transcripts.
  Repeatedly assigning rows with a single remaining destination and
  deleting their columns exhausted every graph. This establishes
  uniqueness for these transcripts. Recomputing seven-round medians,
  charging the menu once and applying both inequalities reproduced
  every fastest method, block decision and cell stop. No world was
  regenerated and no timing was repeated.

[Block decisions](screen.csv) give the 48 paired ratios and costs in
nanoseconds. [Method costs](method-costs.csv) contain all 528
world/method summaries, including CPU, proof time, queries, transitions,
serialized bytes, search counters and peak RSS. The `oracle` rows omit
full cost and search counters. Their proof time is the separately timed
rejection check. Node and width counters depend on the method. Cache
counts are entries and peak RSS is a process high-water mark.

| Receipt | SHA-256 |
|---|---|
| Archive | `ece2e4f6e759d66989567e726bf45394761df21893a70039f75004f20ff8d565` |
| Report | `a8c3859d8fe20e704058e5abcac74a3f17e4caea14d18aa0e42c070a4d39700d` |
| Worlds | `f034fce01777de7ab87ce18e3a013ff82f91af38a2fbba4257d75601705ed5f8` |
| Preliminary tape | `062cb1412915d946edb645aafc0e345cee663856b7d1b019d84a6c16c6b2f78b` |
| Interleaved tape | `405d75472696ffb10f1014615f2343c907359c776b61f8681df5517caf81eb82` |
| Dry batch | `be2a104685502c2fce4ae399730f74c4c600dfa5c56141704c3209eb5e7fa1d4` |
| Decision | `158006a6ef2532cd138b03716260367d86c0d783cf918624d748337c32b5b557` |
