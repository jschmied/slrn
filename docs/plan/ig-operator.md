# IG · Shallow execution with support-fitted operators

**[I-064 · STOP](../results/i064-2027-01-02/README.md).** See the assisted execution audit and STOP diagnostics. The original lock follows.

**Development lock after [I-063](../results/i063-2027-01-02/README.md).**
One new paired run, 891899. Test whether a precise transition from public
support lets the cells route, revise and stop on shallow tasks. The fit
uses the known chart family. Success measures assisted execution. It
provides no evidence by itself for learned acquisition, geometric
superiority or productive depth. Keep the two earlier STOP results.

## Support and controls

[CPU construction](../../slrn/ig_operator_data.py) uses the same
four-tick task, parent split, identity and hidden views, edited and
unrelated records, balanced bins and distinct starts as the
[curriculum screen](ig-curriculum.md). Use 160,000 single-use training
examples and 32 development pairs. No held inputs or long labels.
Each view contributes five unique records per pair (two primary, one
replacement and two unrelated). Fit each record **independently** from
its own 32 visible pairs. The fitter sees neither the system parameters
nor the other token, role assignment, query or view flag.

Use the I-061 profile objective for one record. At each proposed chart
fit an affine map by least squares in the inferred coordinates. Use the
four fixed starts in order with the same bounds, 60 function evaluations
per start and tolerances 1e-10. Choose lowest support sum of squares,
earlier on ties. Stop searching a record below 1e-15. Reuse unchanged
records. Fitting is shared setup, 1,600 fits including development.
The [runner](../../slrn/ig_operator.py) archives development banks with
shape (64,2,4,35,4). The first 32 rows are support. Flatten the last
three rows to get cosine, sine, two shears, six row-major affine
coefficients (translation last), fit loss and a reserved zero. Only
the first ten enter the bank alongside six learned pooled features
and eight key coordinates, retaining 384 bytes. The zero-pair twin
has a zero fit. Each edit replaces only the specified slot.

- **Indexed** applies these fits with exact public routing and goal
  predicates on its own predictions. It identifies a missing record by
  the zero fit. Report this shared baseline separately.
- **Without correction** replays each selected recurrent arm with the
  neural additive correction set to zero. Freeze weights and rerun
  routing, transitions and STOP. Compare original and edited solves
  and premature stops against the same selected model. Preserve raw
  predictions for both controls. These are diagnostic comparisons.
  Neither participates in selection or the seven-arm gate.

## Learned execution

Use the original public start as a two-coordinate feedback register
alongside the 20 cell coordinates (88 bytes total). The initial decoder
is an auxiliary reconstruction target. At each tick put eight times
the oriented routing margin of the feedback register in the reader
feature used in I-063. Select the higher learned logit (slot zero on
ties). Train token logits with CE, with no derivative through the
discrete choice. The selected value conditions the cell. Apply its
fitted inverse chart, affine map and chart to the feedback register.
Clip post-affine coordinates to ±2 and rendered coordinates to ±8
to bound faulty trajectories. Add 0.1 times the tanh of the two
decoder outputs and feed this prediction back. The learned STOP head
receives eight times the continuous goal margin of that prediction
in place of the first routing normal component. It receives no stop bit.

Direct has no feedback. It uses the fitted step and correction for
position one and predicts later states and tokens directly from the
start read and output position. This preserves the open-loop control
and gives it only one operator application per query. All seven keep
the same access to support. Trainable totals span 6,693–6,754, cores
1,755–1,816 and dense MACs 392,704–395,296 including a bank write.
These counts exclude the explicitly shared nonlinear fits, pointwise
operator execution and other elementwise work. Charge these in time.
No speed parity claim follows.

## Decision and cost

Keep I-063 optimizer, five loss weights, batch size 32, edit and
restoration checks, checkpoint diagnostics and raw output format.
Use 5,000 updates with prefix caps one through update 500, two through
1,500 and four thereafter. Log checks at 500, 1,500, 3,500 and 5,000.
Select only between 3,500 and 5,000 on total original shallow joint
hits over both views, earlier on ties. Use the [same gates](ig-shallow.md)
on each view individually, ≥90% shallow joint, ≥80% changed joint,
≥99% retention, ≤2% premature. Empty denominators fail. Only IG passing
opens DEPTH_REVIEW. Otherwise STOP. Review an indexed ceiling before
spending on depth. No automatic continuation, tuning or retries.

One GB10, 16 GiB maximum and 1,260 s outer limit. Keep the watchdog quiet
interval longer than this limit. Share setup including indexed evaluation
equally. Cap each arm at 180 s. Time the first 50 updates and one full
evaluation, extrapolate with nine evaluation allowances and 25% reserve
on variable work. All pilots precede continuation. At 20 ms per step
the training projection alone is 125 s. Preserve every partial receipt.

Use fresh paths. Smoke uses 891823 and eight updates.

```sh
python -B -m slrn.ig_operator --smoke --out operator-smoke.json
python -B -m slrn.ig_operator --exposure-log "$LEDGER" --out operator.json
```
