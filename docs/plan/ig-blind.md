# IG · Blind shallow acquisition from visible support

**[I-065 · STOP](../results/i065-2027-01-02/README.md).** See the hidden transition audit. The original lock follows.

**Development lock after [I-064](../results/i064-2027-01-02/README.md).**
One new paired draw 891900. Can a generic transition estimator support
accurate composition without the generating chart family? Here blind
refers only to the information available to the estimator and cells.
A successful shallow run alone cannot establish discovery under
[IG-4](integrated-mechanisms.md). The query still supplies both public
predicates. The simulator still needs its own ground truth for generating
examples and scoring. Keep the prior assisted result separate.

## Generic support estimator

The [fitter](../../slrn/ig_blind_data.py) receives just 32 visible
before/after pairs per record. No family, inverse transform, orientation,
latent parameters, view tag, sister record, role, query or future state
enters that fit. Fit independently on edit. Reuse unchanged records.
The support and parent split, four-step simulator cap, changed and
unrelated questions and paired views follow the [operator screen](ig-operator.md).
Charge 1,600 record fits plus writer replays. Use 160,000 distinct
training examples and 32 development pairs.

Fit two outputs by generic regularized least squares in the monomials
of two visible inputs. Use total degree six, the highest full basis
with fewer than 32 columns (28 terms). Order by increasing total
degree then increasing second-coordinate exponent. Round the inputs
and observations to float32 before a float64 solve with rcond 1e-12.
Append a diagonal penalty with entries 1e-5 times degree squared from
degree two upward and zero targets. Leave intercept and slopes unpenalized.
Prior development probes on I-063 informed the choice of polynomials.
This run uses a fresh development split.

Store 56 signed coefficient bytes with a shared scale for each of
seven total degrees. Round each degree's peak absolute coefficient
up to a power of two in quarter steps with floor 2^-32, then divide
by 127. Round to nearest, offset signed values by 128 and append the
seven biased exponent bytes. Pack triples as exact little-endian
24-bit integer values in 21 float32 slots. All-zero support uses the
zero sentinel. The receipt's development bank shape is (64,2,4,38,4).
The first 32 rows are support, followed by 21 packed numbers and three
unused transport positions. The actual bank has three learned pooled
features after each packed payload. Keys are computed from slot IDs
on read. Total persistent bank size remains 4 × 24 float32, 384 bytes.
Unpacked coefficients and expanded monomial arrays are query temporaries.

## Predictions and controls

The [runner](../../slrn/ig_blind.py) retains the I-064 hard read, 20
cell coordinates plus two visible feedback coordinates, learned margin
heads and bounded additive correction. The learned 16-value context
contains the first 12 coefficients, peak higher-order magnitude and
three pooled features. Evaluate the selected polynomial with visible
inputs clipped to ±4 and outputs clipped to ±8 before correction.
Direct receives a single fitted application at position one and no
feedback. Other arms reevaluate at every tick.

- **Indexed** uses the same packed coefficients with explicit public
  routing and goal tests. This is the matched generic identification
  control. **Unpacked indexed** scores a second CPU evaluation with
  float32 coefficients directly after fitting. These take 896 bytes
  for four records before any learned features. Report it separately
  to diagnose quantization and evaluation precision. Only aggregate
  metrics survive for this larger control.
- Preserve the frozen correction-off replay for every recurrent arm.
  No refitting or checkpoint change. Compare solved counts, retention
  and premature stops to the selected model.
- **Paired public goal** latches the first nonnegative signed public
  goal margin on the exact archived predictions. Recompute all gates
  including the retention denominator for that decision. Preserve all
  routes, states and refusal outputs. Report this diagnostic alongside
  learned STOP for every selected arm and correction-off replay.
  Only learned STOP participates in checkpoint selection and decision.

## Budget and decision

Repeat I-064 training with the [curriculum losses](ig-curriculum.md),
AdamW .001, batch 32, clip norm 1 and 5,000 updates. Prefix caps one,
two and four apply through updates 500, 1,500 and 5,000 respectively.
Record diagnostics at 500, 1,500, 3,500 and 5,000. Select from the last
two on pooled original shallow joint count, earlier on ties. Require
each view to achieve ≥90% shallow, ≥80% changed, ≥99% retention and
≤2% premature under the [original definitions](ig-shallow.md). Empty
denominators fail. Only IG passing both opens DEPTH_REVIEW. Otherwise
STOP. No automatic continuation, tuning or retries.

Trainable counts 6,594–6,655 and core counts 1,755–1,816. Dense MACs
380,738–383,400 include the bank write, key projection, hard reader
scoring and dense 7 × 7 evaluation for each predicted operator step.
The count excludes pointwise work, packing and fitting. Charge all
setup including the CPU control across arms. Keep first 50 updates,
full evaluation, nine evaluation allowances and 25% reserve on variable
cost. All pilots precede continuation. One GB10, 16 GiB, 180 s per arm,
1,260 s outer dispatcher cap, watchdog quiet interval longer than the
cap. Preserve partial receipts. Use new paths. Smoke uses 891823.

```sh
python -B -m slrn.ig_blind --smoke --out blind-smoke.json
python -B -m slrn.ig_blind --exposure-log "$LEDGER" --out blind.json
```
