# IG-1 / IG-2 · Paired shallow feasibility screen

**[I-062 · STOP](../results/i062-2027-01-02/README.md).** The watchdog interrupted
891894 before any scored checkpoint. The replacement used 891897 once.
Both receipts are preserved. The original lock follows.

**Development lock after [I-061](../results/i061-2027-01-02/README.md).**
[Design](integrated-reasoning.md) · [Task](ig-task-check.md) ·
[Data](../../slrn/ig_shallow_data.py) · [Models](../../slrn/ig_cells.py) ·
[Runner](../../slrn/ig_shallow.py). One paired initialization, no
confirmation or depth exposure. The structured shortfall was concentrated
on two systems. A shallow failure limits this recipe.

## Data and access

Use 891894 exactly once for all arms in one invocation. Assign unique
primary and unrelated systems to 128 training and 32 development pairs.
For each pair render identity and hidden views, with disjoint queries.
Keep both views and edits with their parents. Retain the I-061 generator,
double evaluator, 32 supports per token and two namespaces. In a separate
CPU process set the simulator cap to four before any examples. No
longer labels, unobserved chart coefficients or true matrices reach a
model. Reject duplicate starts. The precomputed shuffled stream contains
32,000 distinct single-use training queries, balanced to rounding over
view, original or edited support and bins 1–2, 3–4 and censored by four.
Each update consumes 32 queries. Alternate namespace positions within
each batch. Count both views and all edited records as support, 40,960
unique training and 10,240 development transitions, plus all writer
replays. Intermediate states are supervised.

For development use four queries per bin per view and pair, exactly
replayed on edit. Include a second namespace with its own 12 queries.
Each view has 256 shallow hits and 128 censored originals. A query
contains two start coordinates, two lines with offsets and two public
token roles. Only the start initializes the state. Labels occupy columns
10–22 of the example array and only enter the loss and evaluator.

## Shared contract and matching

All arms use the same initialized support and state encoders, token and
namespace keys, initial decomposition, memory reader, decoder, STOP and
refusal heads. The reader scores the two valid namespace records.
The writer pools encoded before, after and difference features per token.
Every bank contains 96 float32 scalars plus implicit slot identifiers.
Train the refusal head with an extra copy in which one action has 32
zero-to-zero pairs (the ambiguity construction in I-061). A refusal
on an ordinary case is a miss. Report ambiguous rejection separately.
Replace only the edited record value in development. Require unchanged
protected records, identical unrelated predictions, restored bytes
and identical original predictions after restoration.

| Arm | Update | Core parameters | Dense MACs per four-step query after writing |
| --- | --- | ---: | ---: |
| IG | Four real rotations, log scale, gated residual, rank-four products | 1,792 | 16,272 |
| GRU | Projected input, standard gated cell | 1,785 | 15,872 |
| MLP | Residual update, width 24 | 1,772 | 16,144 |
| Loop | Tied attention block, four five-wide tokens, context injection | 1,768 | 18,464 |
| SSM | Diagonal input-dependent decay and gated drive | 1,755 | 15,952 |
| Bilinear | Six real products, bounded residual | 1,816 | 16,368 |
| Direct | Four independent output positions from one initial state and read | 1,760 | 16,096 |

No recurrent arm receives a tick input. The direct control receives an
output-position indicator and has no feedback. All use 20 working state
scalars. The direct predictor emits its own token scores. Count the
shared 417,920 dense multiply-adds for building the four-record bank once
per complete query for matching. Check actual dense module calls plus
attention products and weighted reads. Require max/min ≤1.05 on core and
total parameters and ≤1.10 on complete dense work before training.
Query-only work spans a wider range. These counts omit elementwise
operations, nonlinearities, normalization, backward and the extra
refusal example. Record actual times and memory separately. No speed
or exact instruction-count parity claim follows.

## Decision and receipts

Float32, deterministic PyTorch, no TF32. Train each arm for 1,000
AdamW updates (lr .001, default weight decay .01), clip norm at 1.
Sum three mean losses with equal weights, initial plus active-prefix
visible MSE, first-entry binary cross entropy and balanced refusal
binary cross entropy. No teacher forcing or direct token loss. At
steps 500 and 1,000 select the larger total original shallow joint
hit count across both views, earlier on ties. Recheck the selected
weights. Count only prefixes through the first reference hit. Score
first predicted STOP by thresholding at logit zero and latching the
first occurrence, including in shadows that later change.

Require **each view** to reach ≥90% joint on original hits, ≥80% joint
on changed edited hits, ≥99% retention on initially correct untouched
queries, and ≤2% premature stops on censored originals. Empty denominators
cannot pass. Use the same change and untouched definitions as I-061 at
cap four. Report all seven verdicts. Only IG passing triggers DEPTH_REVIEW.
Otherwise STOP. This one-seed diagnostic cannot establish superiority.
No automatic continuation, tuning, retries or partial comparison.

Run CPU smoke with 891823 and four updates per arm. Dispatch formal on
one GPU with 16 GiB maximum and 1,260 s total outer wall limit. Share
setup equally. Each arm gets at most 180 seconds cumulative. Time
the first update and following 49 separately plus a full development
evaluation. Project remaining work with 25% reserve. Every arm must
complete preflight before continuing beyond 50 updates. Pilot updates
are counted. Use fresh paths.

```sh
python -m slrn.ig_shallow --smoke --out shallow-smoke.json
python -m slrn.ig_shallow --exposure-log "$LEDGER" --out shallow.json
```

The JSON contains loss and gradient traces, chosen state dictionaries,
dev examples and banks, and selected raw predictions. Base64 numeric
arrays are contiguous float32. Development rows have shape
(64,3,12,23), alternating identity and hidden, then original, edited,
unrelated. Banks are (64,2,4,32,4). Output lists follow those same
three query sets, each with 768 rows and trailing shapes (2), (4,2),
(4,2), (4), scalar for initial state, predictions, token scores, halt
logits and refusal. Archive the entire file even if incomplete.
