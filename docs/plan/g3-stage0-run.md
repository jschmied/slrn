# G3 proposer · stage 0 run notes

For the [approved design](g3-learned-proposer.md) on `e73225b`.
This runner has no later training, selection or held mode. Run from
the repository root in the SLRN Python 3.12 environment with a C11
compiler named `cc`. Use an existing ledger directory outside Git for
`OUT`. Keep the report and its sibling `.d` directory together. Use a
new output name for every invocation that writes evidence.

## Commands

Optional synthetic plumbing check on a single block with fixture key
zero. This cannot produce a stage decision or touch the exposure log.

```bash
python -B -m slrn.g3_stage0 --smoke --out "$OUT/smoke.json"
python -B -m slrn.g3_stage0 --recount "$OUT/smoke.json"
```

For the authorized engineering run, set `LEDGER` to the existing
authoritative exposure file containing the reservation for **891861**.
Use the CPU allocation only, one physical core, 4 GiB, hard 3,600 s
including build and audit. The Linux runner pins itself to the first
allowed logical CPU before importing numerical libraries. It hides
CUDA, checks for unwanted initialization, sets library and Torch thread
counts to one, limits the data segment, checks peak RSS and arms
process alarms for the five phases and the overall limit. Keep the
allocation's memory limit in place. Peak RSS monitoring alone cannot
prevent a transient spike. The compiler runs synchronously. There is
no worker pool.

```bash
python -B -m slrn.g3_stage0 --exposure-log "$LEDGER" --out "$OUT/stage0.json"
python -B -m slrn.g3_stage0 --recount "$OUT/stage0.json"
```

Only the engineering root can be claimed, once, under the shared
ledger lock after compilation and the small exhaustive checks.
On interruption keep the partial receipts. A hard alarm may leave
only the last phase checkpoint and an unfinished tape. A missing
completion or failed recount means **UNRESOLVED**. Never repeat a
consumed root. The command above already includes an in-process
recount. The independent command reads saved files, checks source
and manifest digests, verifies the tiny cases, timing order and
transcripts, re-solves the paid constraints and recomputes the table.
It hashes the shared object without loading it. Replay does not need
producer hardware and never regenerates the development worlds.

## What is timed

The 48 worlds cover four blocks × both development families × three
orders × two action counts. Family 0 uses disjoint tiles and family 1
uses circular support. No held world is sampled. A deterministic
community graph checks the design's separation invariant. Exact
integer assignment uses 53-bit priorities and a primal/dual equality
check. The generator and checker use independent step semantics.

First run all ten bounded comparators once. Then interleave all ten
with the untrained proxy in seven deterministically shuffled rounds
per world. They share public wire bytes, paid reply service, table
validation, independent replay, uniqueness proof and serialization.
The native C function propagates column exclusions and batches one
test per unresolved row. It receives only public residual domains.
Every simulator transition is still charged. All engineering policies
choose the guaranteed two-step route. Mixed-word evidence is checked
in the exhaustive phase. This screen does not price a later learned
policy or the complete sealed alternative portfolio.

- Direct and batched direct, singleton propagation with a domain
  reduction heuristic, and random probing provide cheap recovery paths.
- Pruned component search counts the small residual spaces up to six
  rows. Larger components use two completions from a randomized
  traversal with matching feasibility and bounded memoization.
- The active observation table and red-blue merging use named
  one-hot endpoint signatures. These are bounded adaptations. They
  receive no equivalence or hidden counterexample service.
- The all-different path probes a disagreement on an alternating
  cycle. Incremental exact-one SAT uses row and column clauses,
  matching-guided phase order and a local rival block. At the 384-node
  limit per probe it hands the surviving rows to direct recovery.
  The fallback count and the entire elapsed time stay in the row.
  Sampled variance uses 16 feasible random-priority assignments.
  Node counters measure different work by method. Cache counts are
  entries, proof sizes are bytes and peak RSS is process high water.

## Reading the decision

`result.json` contains the world costs and the table keyed by
`order/actions/family`. The fastest correct full comparator includes
the measured common menu construction and serialization charge once
plus median acquisition wall. The optimistic proxy reads the public
input, scores once, then gets a perfect table for free, serializes it
and checks its shape and support against the empty transcript.
A separate untimed-for-gating check rejects uniqueness. The optimistic
time omits menu generation, teacher work, queries, retries and proof.
`same_menu_proxy_miss` also charges menu construction to the proxy.

The one dry batch accumulates gradients across 16 engineering inputs
at four prefix lengths. Synthetic ranking targets omit the teacher
cost. There is no optimizer update. A weight digest brackets the
measurement. Extrapolate 1,536 such batches at 1,024 acquisitions.
The break-even field is the minimum reuse for the optimistic fit and
proxy to meet the 2× threshold, or null if there is no positive margin.

The order-64 screen stops if either the proxy exceeds half the
best full cost or the amortized training estimate exhausts that
allowance on more than one of four blocks in a cell. Count the two
failures separately. **STOP** retires the proposal at this budget.
**PROPOSE_ONLY** permits preparing a priced follow-up for review.
Neither decision authorizes further roots. Preserve `worlds.json`,
`paths.gz`, `screen.gz`, `pins.json`, `dry.json`, `batch.so`, the result
and the top-level report for independent checking.
