# I-034c · Missing-symbol queries in mixed contexts and delayed learning

**Independent train-family diagnostic registration.** Two descriptive experiments,
with no tuning, continuation, seed replacement or confirmation decision.
The [I-034b pilot](results/x4r-pilot-2026-12-30/README.md) fixes the questions
and the replay reference. Its horizon and the [I-034](exp-ec6.md) verdict stand.

## Motivation and scope

[Measured, I-034b] At 100k updates both changed queries were correct on both sides
of 31/32 and 32/32 binding pairs. Including the untouched query reduced those counts
to 0/32 and 6/32. The counts alone leave abstention and incorrect values unresolved.
On seed 891692 at 40k, d1_7of8 forced accuracy was 121/128 while d2_hop1 had
36 forced correct, 2 exact and 4 commits out of 128. At 50k the latter had
122 forced correct. Changing only the abstention threshold at 40k cannot recover
more than those 36 correct value rankings.

[Measured, I-034] All five learned arms failed both held-out stages at 4k on all
eight seeds. The [CPU diagnostic](ec6-diag.md) jointly changed renaming and
record order. At 20k inverse-prior weighting kept forced accuracy at 74/344
while reducing correct abstentions from 161 to 12 of 168. Here we separate
those augmentations and test extra value supervision at fixed capacity.

[Hypotheses] The input format may interfere with missing-symbol deduction.
Joint augmentation may delay useful value ranking. Positions or the relative
learning signal for determined values may contribute. See [R-030](research/ideas/r-030.md),
[R-011](research/ideas/r-011.md), [R-012](research/ideas/r-012.md) and
[S-026](research/sources/s-026.md) for rule acquisition, retention and prior
work on relabeled algebra and certified ambiguity. I-032 supplies the frozen
220-parameter B6b-B executor. I-033 addresses traversal with supplied records.
This diagnostic stops at the inducer, with no executor updates or downstream claim.

## Fixed controls

Use the original transformer-inducer, mixed 400-per-slice train pool, batch 64,
AdamW at 0.003 with weight decay 0.0001, gradient norm clip 1, and nine-way
cross-entropy (CE) except for the explicit interventions below. Use the same
deterministic settings and fixed check inputs at all snapshots. All draws use
train strata only. No validation, test, reserved confirmation draws, or sealed
overlap check. Check seed 891673 gives 128 singles per slice and 32 pairs per
type using the pilot check builder. Keep matched d2 twins together. Use the
original check seed 891695 solely for pilot parity. Fail on cross-pool or
check input collisions using the original visible multiset fingerprints.
Retain these development fingerprints for later exclusion. They cover base
pools and check views. Per-draw training transforms are reproducible from the
stream, outside this fingerprint list.

## A · Baseline regeneration and binding probe

Regenerate 891691 and 891692 once through 100k. Verify the pinned pilot SHA-256,
runner sources, pool digests and recorded first lock before training. Save model
weights at all 12 pilot checkpoints. Compare every single and paired integer
count on 891695 at every checkpoint, storing differences as [reference, observed].
Any difference labels the run a replication. Keep it and report both seeds.
Matching counts alone cannot establish weight identity. Run the new panels
at 4, 12, 20, 40, 50, 60, 90 and 100k. **Primary read at 100k.**

1. Score all six queries on each original binding pair. Separately count
   changed queries correct on both sides, untouched query correct on both sides,
   and all six correct. Keep other pair types, including changed targets.
2. On each side retain the untouched query and its seven direct records.
   For each two-operation word (s, [a,b], y) the same side supplies the direct
   record (s, [a], t). Replace any subset of the three words in place with
   (t, [b], y). [Guarantee] Given that anchor the two constraints are equivalent
   for every compatible table. Recompute t on each side. Check satisfiability,
   certify the same forced answer and exclude direct disclosure. Evaluate only
   the untouched query after substitution. The changed answers may be explicit.
3. Keep the 13 original slots. Also test 20 slots by adding seven distinct
   witness-consistent direct records, same keys across sides, fixed through
   the eight masks. Avoid query row and column, the final word operation and
   new 7/8 lines. This jointly changes length and evidence. Use original order
   (append fillers), four random common orders after aligning on original
   (start, ops) keys and four independent A/B orders. Reuse orders across masks.
4. Save logits and per-side forced, exact, abstain and wrong-commit counts,
   true minus best other value logit and best value minus abstain logit. Report
   A/B disagreement and both-correct. Group by remaining word count. For each
   base pair average over all masks of that size and draws. Side counts pool
   these equal-size cells and give their denominator. Both-correct, rescues
   and harms are mean counts out of 32. Draws and masks are repeated measures.
5. Primary contrast is both-correct with zero words minus three words under
   common orders. Flag format sensitivity only if **each seed** has at least
   eight net pairs rescued at 13 records, positive net rescue at 20, and
   original d1_7of8 exact accuracy at least 90%. Otherwise unresolved.
   Compare the first added word with later additions, common vs independent
   order, and forced vs exact descriptively. A positive flag cannot identify
   a word counter because the direct keys also change.

## B · Early learning

Seeds 891671 and 891672 each get six independent initializations from the
same per-seed weights. Train to 12k, saving 0, 4, 8 and 12k. Index streams
and transformation draws match across arms, including discarded permutations.
The two digits indicate fresh consistent state and operation renaming, then
observation reshuffling. Run all four combinations 00, 01, 10, 11. The two
additional arms separately change 11 as follows.

- **no_position** zeros and freezes observation position embeddings, retaining
  the query embedding, original mask, depth and width.
- **auxiliary** adds 0.5 times the mean eight-way CE using the existing value
  logits on determined items. An all-ambiguous batch contributes zero extra loss.

Evaluate every snapshot on original, renamed, shuffled and joint single views.
Invert label permutations for logits and targets, fixing class 8. Report
probability total variation and decision changes, d1 controls, matched d2
twins, false and high-confidence wrong commits on each ambiguous slice, changed
and binding pairs, the A panel and original pool vs fresh accuracy gap.
Single-view exact counts include correct abstentions on ambiguous examples.
Forced counts apply only to determined values.

**Primary read at 12k on fresh joint d2_hop1.** With F the forced accuracy,
flag adverse interaction if F11 − F10 − F01 + F00 is at most −10 percentage
points on each seed. Flag a variant rescue only if both forced and exact improve
by at least 10 points over 11 on each seed, with at most 2 points additional
false commits on each joint ambiguous slice on each seed. Compare integer counts
before rounding. A commitment change alone may reflect a threshold shift.
Discordant and flat outcomes are unresolved. No inference beyond the two seeds
or selection of a winner for confirmation.

## Operation and evidence

Run from the repository root with a fresh output directory outside the checkout.
Use the same device, environment and source revision for verification.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m slrn.i034c run --device cuda --root "$OUT"
python -m slrn.i034c verify --device cuda --root "$OUT"
```

Append `--smoke` to both commands and use CPU for a separate wiring check.
Smoke reuses 891681/82 for A and B, a reduced 891695 check, 24 items per
training slice and two updates per trajectory. It yields no study signals.

The manifest binds every artifact by SHA-256. Keep its printed digest externally.
Verification regenerates the data, sampler index hashes and RNG states, reloads
each checkpoint, reruns inference and checks raw NPZ logits, targets and the
entire report. It does not retrain. Each NPZ key pairs with its _target array.
Original pairs are pair-major, then A/B, then query. The untouched array stacks
report.binding_keys blocks (length, order, draw, substitution bit mask) with
two consecutive rows per pair. Bit zero denotes the first word sorted by
original key. There is no resume. Preserve interrupted output separately.

[Extrapolated] The pilot rate of about 6.05 ms/update suggests about 20.5 GPU
minutes for A and 14.5 for B. Additional transformation, generation, evaluation,
I/O and verification costs are unmeasured. Registration conveys no launch approval.
