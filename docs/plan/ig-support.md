# IG · Does the blind fit need more support?

**[I-066 · STOP](../results/i066-2027-01-02/README.md).** See the paired support audit. The original lock follows.

**Development lock after [I-065](../results/i065-2027-01-02/README.md).**
One new paired shallow draw 891901. Separate the effect of more visible
support on the same polynomial estimator from the effect of a richer
basis. Keep the generating family hidden from every fit and learner.

**Measured motivation.** Every recurrent neural correction hurt hidden
shallow performance in both [I-064](../results/i064-2027-01-02/README.md)
and I-065. Removing it improved the selected hidden count for all six
recurrent arms in each run. So far the learned parts have shown no
reliable advantage over the indexed fit. In I-065 three correction-off
replays reached 175/256 against 174/256 indexed. That single-hit
difference on one draw cannot establish an advantage. IG-1 has no
demonstrated edge here.

## What changes

The [generator](../../slrn/ig_support_data.py) preserves the 32-pair
stream and appends 96 fresh pairs per operator from an independent
stream with the same sampling distribution. Render both views and
reuse unchanged operators on edit. Take the first 32, first 64 and
all 128 pairs of each record. Keep all queries, labels, parents, edit
pairs and unrelated questions fixed across the three evaluations.

- Train once per arm using the 128-pair generic fit. The neural writer
  always sees the same first 32 raw pairs. Only the fit receives the
  additional support. The [runner](../../slrn/ig_support.py) imports
  the I-065 models and update rule unchanged. Preserve degree six,
  regularization, coefficient packing, three learned pooled features,
  384 persistent bank bytes and 88 state bytes.
- Select solely at 128 pairs. Freeze each selected state dictionary
  and refit the generic coefficients from the smaller prefixes. Report
  each arm with learned STOP, paired public-goal scoring on identical
  trajectories, and both STOP scores with correction disabled for
  recurrent models. The smaller panels measure inference-time support
  sensitivity of the 128-trained models. They do not estimate the
  outcomes of separately retraining at smaller sizes.
- Compare packed indexed execution and the unpacked float32 degree-six
  control at every size. At 128 only, add a float32 degree-ten indexed
  diagnostic with the same degree-weighted penalty rule, 66 monomials
  per output and 2,112 coefficient bytes over four slots versus 896
  for unpacked degree six. Compare these two unpacked controls to
  diagnose a basis limit. The larger diagnostic is outside the matched
  memory budget and cannot qualify an arm.

The archived `support_f32` array has shape (64,2,4,128,4). The primary
`dev_banks_f32` and each `nested` panel use shape (64,2,4,38,4) with
the same raw prefix and the appropriate packed fit. The primary scores
are at the top level and each arm's `final`. The 32 and 64 panels sit
under their string keys in `nested` at both levels. Archive packed
control and learned predictions. Unpacked controls have summary scores.

## Cost and decision

Charge 160 primary/unrelated system pairs × two views × five unique
records × 128 transitions = 204,800 rendered support transitions,
four times I-065. Count each view separately. The smaller panels reuse
prefixes. Pay for every refit, including the 1,600 primary packed fits,
640 additional development packed fits and all unpacked evaluations.
Each arm uses 160,000 single-use training queries, their four-record
writer replays and erased twins. Keep the [blind protocol](ig-blind.md)
for training and selection. Use 5,000 updates with prefix caps 1/2/4
through updates 500/1,500/5,000. Select from 3,500 and 5,000 by total
original shallow joint hits, earlier on ties.

Require each view at 128 with learned STOP to reach ≥90% shallow joint,
≥80% changed joint, ≥99% retention and ≤2% premature stops. Empty
denominators fail. Only IG passing opens DEPTH_REVIEW. Otherwise STOP.
Compare the same queries and report paired gains and losses, including
the hidden first-state failures and changed hits. No automatic depth,
further support escalation, tuning or retries.

**Next design if the hidden gap persists.** Test one shared encoder
that learns a coordinate system end to end across records from visible
support and training trajectories. Supply no generating family, true
parameters or test-time labels. Fit record-local transitions in the
learned coordinates, decode back to visible space, and compare with
the same indexed regression on identical systems, support and edits.
Evaluate indexed and learned routing separately and keep the paired
public-goal control. Use withheld interventions and compositions before
claiming discovery. A support plateau alone cannot prove a basis limit.
An advantage for degree ten over degree six at fixed support would make
that explanation more plausible. This follow-up requires its own lock.

I-065's slowest pilot step was 12.95 ms, projecting about 81 s per arm
for training including 25% reserve. Charge setup equally. Recheck all
50-step pilots with 14 evaluation allowances and the same reserve on
variable work. One GB10, 16 GiB, 180 s per arm and 1,260 s outer limit.
Keep watchdog quiet time above that limit. Preserve partial receipts.
Use fresh paths. Smoke uses 891823 and eight updates.

```sh
python -B -m slrn.ig_support --smoke --out support-smoke.json
python -B -m slrn.ig_support --exposure-log "$LEDGER" --out support.json
```
