# D6 CPU runner · open diagnostic only

From [D6](reset-ranking.md) and [the ladder](active-structure.md).
Use one CPU thread and the external 4 GiB, 1,200 s unit limits.
The runner reserves ten seconds for shutdown. Use a new output path.

```sh
python -m slrn.reset_ladder --smoke --out smoke.json
python -m slrn.reset_ladder --exposure-log "$LEDGER" --out ladder.json
```

Smoke uses 891823, 12 rows and four optimizer steps. Formal uses the
reserved 891871 through `frozen_study`, 64 training and 16 validation
snippets and 128 evaluation starts per panel. No model selection or
redraw. Require DIAGNOSTIC, complete=true and matching pins before
reading the full comparison. Any dropped cell makes the receipt
INCOMPLETE (exit 2). A failed exact control invalidates the run.
A fitted arm may fail any task metric. Never promote a smoke score.

The continuous input is a rotated cosine/sine pair, training angles
in [−1,1] and shifted absolute angles in [1.2,2.4]. Discrete action
names permute quarter turns of either sign and horizontal reflection.
All cells of a law share actions and points. The supplied-frame
identifier in Batch A undoes the known frame before fitting. The blind
controls receive the same arrays in either disclosure. The exact
inverse and raw-to-state tests have privileged access. A quadratic
readout can recover y even without the explicit square feature.

Batch B uses CPU FP64, full batches and 800 Adam steps at .004.
The small chart has a two-coordinate projection, learnable triangular
correction, a polynomial/trigonometric decoder dictionary with both
powers, and residual networks. This is a strong shared prior.
The analytic reference instantiates the same chart with known weights
and estimates the action operator by least squares. It uses no optimizer.
Only this reference receives the sensor. Compare the four common MSEs
(reconstruction, first and last prediction, code consistency) with
training and validation tails. They exclude the exploratory auxiliary
loss. Separate trains reconstruction for half the steps then freezes the
maps. Blocked stops both transition gradients to the encoder. AE uses the
fresh bilinear fit even in its native column. The exploratory arm predicts
action from neighboring codes, without an ICA identification claim.
Koopman carries four coordinates. O(2) learns a straight-through parity
for discrete actions. The SLRN-style comparator carries a unit vector
plus radius through two reflection writes and learned discrete parity.
These are small mechanism comparisons, without a pretrained runtime.

Score initial reconstruction and free endpoints in original observation
units divided by training input RMS radius. Report restart and latent
gap on snippets, radius and paired order checks. Divergent paths count
as misses. A panel summary with a nonfinite p95 uses JSON null. Probe
readers use calibration predecessors only. The kernel solve jointly fits
observable and privileged state targets with independent RHS columns.
Only observable columns feed the decoder-only contrast. The common head
replaces only the operator. Count each fit, the refits and their total
time inside the first timed Batch B cell. This engineering screen supplies
neither independent confirmation nor attribution to the archived I-037 fits.
