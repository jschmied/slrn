# M7b · Can a train-only readout expose a learned S5 lane?

Parent 5bd0b5a. The original shared cosine head is the paired baseline.
Forecast a gain for a lane close to a representation and inconsistent gains from
longer training alone. A lift confined to the already known HH4 seed would
leave the explanation unreplicated. Both models receive parity and only
endpoint labels for training. No changes to the earlier retention verdict.

## Protocol

Repeat M7 gen seeds 871100 and 871200 as references. Assess fresh seeds
871300, 871400 and 871500 separately. Use the original first 1,250 steps,
carry AdamW state through 750 further steps at the final learning rate
0.001 and use the same test panels twice. Reject any continuation batch
overlapping test words. No checkpoint selection. Repeat observations in the
two checkpoints share one training trajectory.

Freeze each fit. Replay its last four batches at L12/16/24/32 (960 labeled
training words, eight per answer). Fit a normalized centroid per class per
lane. Score leave-one-out accuracy by subtracting each query from its own
class sum before normalizing. Choose the most accurate lane, breaking ties
by mean centroid norm divided by that lane's initial norm, then lane order.
Recompute the winning inference head on all 960 words. The 2D plane of O5 is
eligible. No codebook, group products or test outcomes enter the selection.
Ties in final logits miss. Each panel has 3,840 examples and 1,920 pairs.
Report ≥99% example and strict both-correct accuracy at all lengths through
256 per seed and checkpoint. L512 is descriptive. Separately inserting an
identity at each word's midpoint preserved the state exactly in the CPU run.

## Results

L256 strict pairs out of 1,920. Each entry gives the shared head then
selected lane on the same weights.

| Seed | HH4 1250 | HH4 2000 | O5 1250 | O5 2000 |
|---|---:|---:|---:|---:|
| 871300 | 54 / 1601 | 53 / 1815 | 4 / 4 | 5 / 6 |
| 871400 | 0 / 0 | 0 / 0 | 593 / 1881 | 580 / 1919 |
| 871500 | 17 / 1904 | 16 / 1877 | 3 / 4 | 3 / 4 |
| 871100 reference | 618 / 1920 | 612 / 1920 | 0 / 1 | 0 / 0 |
| 871200 reference | 1 / 0 | 3 / 0 | 8 / 1 | 9 / 2 |

HH4 871500 at 1250 got 3823/3840 and 1904/1920 at L256, then
3644 and 1758 at L512. O5 871400 at 2000 got 3839 and 1919 at
L256, then 3828 and 1910 at L512. Both had perfect selected reads
through L128. Their selected-lane product RMS residuals were 0.00953
and 0.00307 respectively. All other fresh cells missed the 99% criterion.
No original shared head passed. Readout interference repeats, but convergence
is unreliable. Extra training helps O5 871400 and hurts HH4 871500. Reporting
the best checkpoint per seed would overstate success.

## Cost and replay

HH4/O5 train 1512/1524 parameters including the 1440-weight shared head.
The FP32 recurrent state is 48 B. The cached operators including identity
occupy 960/1080 B. Allow another 48 B for the fixed start. Shared FP32
weights take 5760 B versus 1920/2400 B for the chosen 4D/5D centroids.
These are alternative deployed readouts. Costs exclude host metadata.
The implementation still advances all lanes at 96/108 dense FLOPs per
token plus 2880 per shared read or 960/1200 per selected read.

Training processes 3.612M then 6.924M cumulative tokens per fit. Count
multiply-add as two FLOPs. Forward and backward dense recurrence and head
products cost 3.603/3.730 GFLOPs by step 1250 and 6.095/6.339 GFLOPs by
step 2000 (three forward equivalents less the initial-state gradient).
Calibration replays 20,160 tokens plus 2.765M class dot-product FLOPs per
checkpoint. These estimates omit map construction, normalizations, loss,
optimizer, centroid reduction, leave-one-out corrections and indexing.
On one CPU thread the ten complete fits took 24.67 s total in training
loops, 0.053 s in calibration and 5.73 s evaluating all heads. The timings
exclude stream generation, seals and relation checks.

    python -m slrn.m7b "$OUT"
    python -m slrn.m7b "$OUT" --verify "$PRINTED_SHA"
    python -m pytest -q tests/test_m7.py tests/test_m7b.py

Use a fresh external output path. Verification replays the selected and
shared reads from all 20 saved states. It compares counts exactly. Backend
rounding near ties may affect cross-platform comparisons. The earlier
pilot with seeds 1–3 gave identical saved weights and training traces in
the overlapping cells. It supplies no additional independent seeds.
