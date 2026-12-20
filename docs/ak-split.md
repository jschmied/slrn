# Frozen A-K channel split

Can a fixed split recover older answers while preserving the recent answers
that uniform half subtraction lost? This diagnostic reuses seed 196 at 32
writes and seed 198 at 64 writes, including the original edits and their
slot allocations. These samples are open. Treat every interval as exploratory.
The experiment has no fit stage, no promotion rule and zero training positions.

## Dispatch

Use one clean revision on the original single GB10 environment. Fix BLAS
and PyTorch to one thread. Use separate complete archives, including weights,
for wide (`48b2823`), capacity (`fa6ec6f`) and load (`acc09f7`). The load
archive has two stages. Reserve a fresh private destination outside the
checkout and all three archives. Allow at least 1 GiB free for evidence.
The plan SHA256 is
`004051b6b5b7d54cec0ddd0b31d37b941fba7f86d29ec2fdb91e4d7f42ba94c0`.

Each invocation needs its own dispatcher ticket and current remaining
seconds. Allow 900 seconds for preflight and 5,400 for screen. The caps
include archive checks and 30 seconds for cleanup. Admission uses at least
240 and 1,800 seconds respectively plus guard overhead. Screen also reserves
1.35 times its estimated work plus 300 seconds. The estimate apportions the
two prior screen durations by archived per-model forward cost and prices
twelve passes per b10 in place of four. It includes no new timing probe.

```sh
python -m slrn.split_run --stage preflight --root "$OUT" \
  --wide-root "$WIDE" --capacity-root "$CAPACITY" --load-root "$LOAD" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Preflight authenticates all three report chains and inventories, verifies
frozen model states and original gains, then checks each of twelve b10
blocks. The serial comparison covers both splices, both endpoints and
uniform half subtraction with repeated keys, reset plus write, and padding.
All five modes run on the first 32 histories of each load. Require the
archived b10 scores to match exactly. Advance only after a passing
preflight, with its printed **report** SHA256.

```sh
python -m slrn.split_run --stage screen --root "$OUT" \
  --wide-root "$WIDE" --capacity-root "$CAPACITY" --load-root "$LOAD" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING" \
  --prior-sha256 "$PREFLIGHT_SHA256"
```

Keep logs, both stage directories, reports, both screen JSONL files and
any partials. Stop on failure or interruption. A pass certifies evidence
integrity only.

## Intervention

The update adds β k (vᵀ − λ kᵀ S) with one λ per value column. Keep
the key projection, learned gate, payload projection, output projection
and read gain of each b10 block frozen. Use the same rule in both blocks.

| Mode | Columns 1–8 | Columns 9–16 |
| --- | ---: | ---: |
| full | 1 | 1 |
| add | 0 | 0 |
| left | 0 | 1 |
| right | 1 | 0 |
| half | 0.5 | 0.5 |

The additive endpoint retains β and the b10 weights. M0 is the separately
trained archived reference. Each column's prediction depends only on that
column of the prior state. In A-K both blocks receive public event features
independent of prior reads. Therefore splicing the two endpoint states
before query contraction reproduces the per-write split. All writes precede
every query here. The runner retains final states only and reuses them
within one batch, keeping original and edited states separate. Each mode
runs its own full downstream computation. Memory-off bypasses the splices,
so all modes share the same two native leakage forwards per fit and batch.

The runner holds multiple states temporarily for diagnosis. One deployed
matrix would cost 2,048 FP32 storage bytes per block at K=32 or 4,096 at
K=64. The 8+8 split itself adds no state or learned parameters. The diagnostic
cannot measure the benefit of learning dedicated channel roles.

## Read the evidence

Each screen replays 16,384 histories in batches of 32. Match the entire
history, edit and full b10 score records against the corresponding archive
on every row. Each `split-{load}.jsonl` line holds the case ID and the 24
additional score records. Join to the corresponding pinned `natural.jsonl`
for events, targets and both references. The parent reconstructs all
summaries from these files and checks shared leakage against the original.

In `screens[load].comparisons[width]` read each contrast as the first mode
minus the second. Triples contain the point estimate and lower and upper
95% limits. Accuracy and strict switches use percentage points, NLL uses
nats. Counts give eligible queries and contributing histories, or edit
opportunities and histories for switches. Sum eligible numerators and
denominators separately on each of 10,000 PCG64(3726) history resamples.
Share draws within load, weight pairs equally and take linear percentiles.
These estimates condition on three fits. The two samples have independent
histories. Do not pair across loads.

Read both complementary splits side by side. Look for higher oldest-quarter
accuracy and lower NLL than full, with smaller losses than half on newer
answers, aggregate accuracy and strict switches. Check absolute ranks 1–8
at 64 writes, all three pairs and the residual against M0. A benefit on
only one orientation could depend on channel ordering. Do not select the
better mask on these rows. A negative result leaves learned specialization
open. Any training decision needs separate funding and fresh evaluation.
