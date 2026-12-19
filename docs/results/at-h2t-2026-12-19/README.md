# H2-T · shifted A-T matrix · 19 December 2026

**Inconclusive at the retrieval floor.** The controls passed. On the
2,000 distant histories in the primary comparison, each D1-L permutation
answered 12 correctly and the shared D0-L answered 13. The mean paired
difference was **−0.05 percentage points** (descriptive 95% interval
**−0.15 to 0.00**). Both permutations and the reference were below the
10% floor at both loads. The [preregistered rule](../../at-h2t-proposal.md)
leaves H2-T unanswered. This result cannot establish equivalence or
support choosing a model, permutation, seed or checkpoint.

M0 showed a different pattern. Enabling its reads helped identify stored
values on distant histories and hurt near retrieval at high load. No
hybrid answered both requests correctly on even one of the paired distant
intervention histories at either load.

## Distant retrieval

Each number is a top-1 hit count out of 1,000 for one load, with 250
histories per original lag (128, 160, 192, 224). The last two columns
are independent replications. Uniform guessing among 256 values gives
3.91 expected hits per 1,000.

| Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | Rep 2 | Rep 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 |
| T1 | 4 | 6 | 6 | 4 | 4 | 2 | 4 | 6 | 2 | 3 |
| A0 | 4 | 6 | 7 | 4 | 3 | 2 | 0 | 8 | 2 | 3 |
| D0 | 4 | 6 | 7 | 4 | 3 | 4 | 2 | 4 | 2 | 3 |
| D0-L | 4 | 6 | 7 | 4 | 4 | 5 | 1 | 4 | 2 | 3 |
| D1-L-P1 | 4 | 6 | 6 | 4 | 3 | 3 | 4 | 3 | 2 | 3 |
| D1-L-P2 | 4 | 6 | 6 | 4 | 3 | 2 | 4 | 6 | 2 | 3 |
| L16-L | 5 | 5 | 6 | 2 | 1 | 4 | 3 | 3 | 3 | 2 |
| M0 | 7 | 8 | 18 | 13 | 5 | 8 | 8 | 8 | 10 | 11 |
| M0-d | 9 | 4 | 6 | 1 | 4 | 3 | 2 | 4 | 3 | 1 |

The primary comparison uses only the sweep at two and four writes.
Both permutations tied D0-L at two writes and trailed by one hit at
four. P2 minus P1 was 0.00 pp (0.00 to 0.00). The analysis weights
the four lags, two loads and two permutations equally, with the same
D0-L observations for both comparisons. The two replications stay
separate. At 16 writes all eight hybrids scored at most 5/1,000.
Every hybrid missed 50% and 90% even at one distant write.

Intervals use 10,000 paired history draws with resampling seed 11
within 88 stream, load and original-offset groups. Each draw keeps
requests, models, read modes and permutations together. These intervals
condition on one training seed (13). Secondary comparisons are
descriptive and have no correction for multiplicity.

## What the read ablation shows

Each replay starts at position zero with both memory reads suppressed
and the same fitted weights. The local path can reach at most 62 positions.
A read-off replay therefore cannot see any requested distant value through
local attention. All 10,000 distant target edits for T1 and for each
suppressed hybrid gave zero maximum absolute query-logit change.

- For A0, D0, D0-L, D1-L P1 and P2, L16-L and M0-d, enabling reads
  changed each distant sweep cell's hit count by at most two and mean
  negative log likelihood by less than 0.00085 nats. Similar hit counts
  alone do not establish identical predictions. Poor retrieval already
  at one write means competition among writes cannot fully explain it.
- At four writes, M0 with reads enabled predicted one of the three
  candidate values 39 times versus 14 with reads off. Correct answers
  rose from 7 to 18, a paired gain of 1.1 pp (0.5 to 1.8). Mean target
  negative log likelihood fell from 5.950 to 5.355 nats. The separate
  four-write replication rose from 3 to 11 correct (gain 0.8 pp,
  0.2 to 1.5). At two writes the replication rose from 2 to 10.
- M0 near accuracy at 128 writes fell from 952 to 876 with reads
  enabled, a loss of 7.6 pp (5.8 to 9.4). Its near K90 fell from
  at least 128 to 64. Every other hybrid reached at least 999/1,000
  in every near sweep cell with reads enabled.

For M0, all time writes have the same key. Its
[unit-decay matrix](../../../slrn/matrix_state.py) sums their projected
values against that key. Swapping the values of two distant writes
leaves this sum unchanged in exact arithmetic. The backbone receives
the requested lag, but this read cannot identify which of those two
values occupied which time. Better recognition of stored values is
consistent with that constraint.

## Changing only the request

Each load has 1,000 fresh histories with distinct candidate values.
Two writes give two questions per history. Four writes give three.
The pair uses the original request and one frozen alternative.
The columns count correct individual requests and histories with
both paired answers correct. Requests on the same history are dependent.

| Model | 2 writes / 2,000 | Both / 1,000 | 4 writes / 3,000 | Both / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| T0 | 2000 | 1000 | 3000 | 1000 |
| T1 | 7 | 0 | 14 | 0 |
| A0 | 7 | 0 | 14 | 0 |
| D0 | 7 | 0 | 14 | 0 |
| D0-L | 7 | 0 | 14 | 0 |
| D1-L-P1 | 7 | 0 | 14 | 0 |
| D1-L-P2 | 7 | 0 | 14 | 0 |
| L16-L | 7 | 0 | 9 | 0 |
| M0 | 21 | 0 | 31 | 0 |
| M0-d | 10 | 0 | 9 | 0 |

At four distant writes M0 changed its winner on 341 pairs. Its mean
within-history log-probability lift for the correct request was
0.0068 nats (−0.0032 to 0.0169). All eight hybrids' lift intervals
included zero at both distant loads. T0 answered all requests correctly
in both bins. All ten models answered every near intervention correctly.

## Controls and execution

- T0 seen and T1 near each reached 1,000/1,000 at four writes in
  validation. Both locked at 977 updates. T0 was perfect on all
  near and distant sweep and replication cells. T1 scored 999/1,000
  near at 128 writes, 1,000/1,000 at the other near loads and
  1,000/1,000 on edited near labels at four writes.
- T1 distant originals scored 41/10,000. The pooled upper endpoint
  was 0.54%, below 1.390625%. No cell exceeded six hits. The veto
  starts at 11. All [v2 gates](../../at-redesign-proposal.md#confirmation-amendment-for-at-shift-v2)
  passed before hybrid fitting.
- The [runner](../../at-h2t-matrix.md) used commit
  `b01c72ab5bf480dea0acd89af74969435360d86f`. All 12 parity queries
  matched for each model, with maximum FP32 logit error 1.79e−6.
  Each model used the same 7,816 training histories, 16,000 validation
  histories and 22,000 screen histories. The audit counted 51 repeated
  public prefixes at one write and none at other loads. Repeats stayed
  in the sample.
- The operator reported one GB10 attempt from 05:07:59 to 05:57:59
  CET, dispatcher and client exit 0, client duration 2,997.9 s.
  The runner recorded 2,997.7 s against 4,169 s internally and
  4,200 s for the whole job. Training totaled 1,479.6 s and validation
  plus screening 1,489.5 s. The remaining time includes startup,
  audit, checkpointing and reporting.
- The matrix charged 40,017,920 training positions. Including
  36,012,032 earlier positions and 409,600 for the preflight gives
  **76,439,552 of 100,024,320**, leaving 23,584,768. No extension
  follows. Holdout and spacing stay sealed. G2b remains unchanged.

## Aggregate evidence and limits

[Summary](summary.json) includes the primary result, control decisions,
per-model training and validation records, stream commitments and hashes
of the six source receipts. The original report SHA-256 is
`7fc6faaf113e2987052fd216a99fa5d2f71d2fc130688080820781a16aba414e`.
The [near](near.json), [seen](seen.json), [replication](replication.json),
[near intervention](intervention-near.json) and
[seen intervention](intervention-seen.json) files retain all 364
model cells and their per-offset metrics. [Paired contrasts](contrasts.json)
use the direction in each label, including **off minus on**.
[Capacity curves](capacity.json) retain the K90 and K50 bounds.

The review reconciled the six aggregate receipts, counts by offset,
control gates, contrast point estimates and capacity cutoffs. The
reported intervals come from the runner. The review did not replay
private checkpoints, rehash raw rows or reconstruct paired bootstrap
draws. Timing outside the runner and the attempt count come from the
operator. The recorded gradient norms cover all parameters together.
The receipts contain no per-block gate values, read norms or gradients
specific to memory. They cannot establish why the other seven hybrids
showed so little benefit from their reads.
