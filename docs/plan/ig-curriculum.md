# IG · Second shallow feasibility screen

**[I-063 · STOP](../results/i063-2027-01-02/README.md).** See the per-tick error audit. The original lock follows.

**Development lock after [I-062](../results/i062-2027-01-02/README.md).**
One new paired draw 891898. This is a joint intervention to see whether
the first-step failure can be relieved within 21 accelerator minutes.
Changes to data, reader, training duration and losses preclude attributing
any difference to one factor. Keep the prior STOP on record.

## Contract

Carry over the [original screen](ig-shallow.md) including its task,
four-tick cap, seven matched cores, support, writer, optimizer, namespace
placement, ambiguous twins, edits, latch, evaluation and gates. Use
[288,000 fresh training queries](../../slrn/ig_curriculum_data.py), batch
32 without reuse, same 128 training and 32 development pair counts,
new systems. Balance bins 1–2, 3–4 and censored within each system,
view and edit to rounding. Charge all 288,000 writer replays and twin
writes per arm, plus evaluations. No longer labels or held draws.

**[Reader](../../slrn/ig_curriculum.py).** At tick one use the decoded
start, then the previous prediction for recurrent arms. Compute the
continuous routing margin (dot product with public normal minus offset).
Multiply it by the difference between the positive-side and negative-side
public token IDs (±1). Replace the first normal component in the reader
input with this oriented margin. The full public query still enters
the core. This supplies predicate geometry. The projection, keys,
soft read, transition and STOP remain learned. No threshold, reference
state or target action enters the reader. Direct independently reads
from the decoded start for every position and reports its actual read
at tick one, then its position logits at ticks two through four.
No feedback to Direct. Parameter and dense work counts stay unchanged.
Extra pointwise arithmetic counts toward measured time.

**Loss.** Run four ticks throughout. Mask prefix supervision at the
earlier of first reference hit and curriculum cap. Use cap one on updates
1–1,000, two on 1,001–3,000 and four on 3,001–9,000. Include the
reference STOP only when reached. All starts contribute even if the
goal lies beyond the current cap. No teacher forcing. Use

    2 × initial MSE + 8 × active predicted state MSE
    + active token CE + 0.25 × active STOP BCE + 0.1 × balanced refusal BCE

This separates initial reconstruction from trajectory length and gives
state learning a larger weight while preserving positive pressure on
both classifiers and refusal. Record the five unweighted means in that
order and the preclip norm for each update. AdamW .001, weight decay .01,
clip norm 1. Evaluate on all four ticks at updates 1,000, 3,000, 6,000
and 9,000. Record tick-one route, state and intersection counts and
median initial and first-state errors on original shallow hits in both
views. Only 6,000 and 9,000 are eligible for selection. Maximize pooled
original shallow solves, earlier on ties. Archive selected outputs and
weights and report every checkpoint, including failures.

**Decision.** Each view must reach ≥90% shallow joint, ≥80% changed
joint, ≥99% retention on initially correct untouched cases and ≤2%
premature on censored originals. Empty denominators fail. Only IG passing
both views opens DEPTH_REVIEW. Otherwise STOP. No automatic continuation.

## Dispatch

I-062 pilot milliseconds per step ranged from 7.60 to 10.30. At the
slowest observed rate, 9,000 steps with 25% reserve cost about 116 s
before setup and evaluation. Recheck on device. Charge the first 50
updates to each arm and project using steps 2–50 plus seven evaluation
allowances and 25% reserve on that variable cost. Complete all pilots
before continuing. Enforce 180 s per arm including its setup share and
1,260 s outer dispatcher limit, one GPU, ≤16 GiB. Keep the watchdog quiet
interval longer than the outer limit. Keep all partial receipts. Any
incomplete arm precludes a decision. No retries on the same draw.

Use separate new output paths. CPU smoke uses 891823 and eight updates.

```sh
python -B -m slrn.ig_curriculum --smoke --out curriculum-smoke.json
python -B -m slrn.ig_curriculum --exposure-log "$LEDGER" --out curriculum.json
```
