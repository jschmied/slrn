# IG-4F · Does a shared representation save observations and work?

[IG-4S](../results/i067-2027-01-02/README.md) motivates a separate
identification screen. No depth gate, training recipe or STOP changes.
One CPU thread, outer limit 4 GiB and 600 s. Run once with
`python -B -m slrn.ig_factor --exposure-log "$LEDGER" --out "$NEW"`
on reservation 891903. Replace the exposure argument with `--smoke`
for one disposable system. No selection using formal results.

## Access and candidates

16 new hidden systems, two public operations per system. All blind fits
get the same nested 32, 64 and 128 float32 input/output pairs per operation.
No queries, compositions, edit rows or refit rows enter discovery. Fit
from scratch at each size. The blind module has no generator dependency.
The designers know the broad task class. This tests identification under
those priors. It cannot establish discovery without any prior.

- Compare affine, I-066 regularized monomials at degrees six and ten
  (also underdetermined ridge at 32 and 64), scaled total-degree ten
  Chebyshev and a sparse refit retaining the low three and strongest
  25 remaining terms. Include Gaussian kernel ridge at median distance.
- Learn a common invertible E. Each slot evaluates
  `inverse_E(A E(x) + b)`. Classical uses I-067 bounded couplings.
  Neural uses three additive layers with learned projection axes and
  three-unit tanh subnetworks. Cubic uses three low-degree invertible
  layers with learned axes. Profile affine slots by least squares.
  Joint fits cubic coordinates and affine slots simultaneously.
  Geometric constrains cubic-chart slots to scaled plane rotations or
  reflections plus translation via orthogonal Procrustes. This is the
  structured geometric SLRN operator hypothesis without a trained cell.
  All five get three deterministic L-BFGS-B starts, 80 iterations each,
  selection by penalized support error. Count every start and failure.
- Separately report known-family multistart and supplied inverse ceilings.
  Neither is eligible. Their parameters stay outside the blind interface.
  No fitted sensor parameters are published.

## Evidence and decision

Report support reconstruction, independent in-disk and outer-annulus
probes (128 per operation each), inverse round trip and coordinate design
conditioning. Freeze E. Fit both slots independently from a disjoint
equal-size second sample. Separately replace one original slot using a
new operation, keeping the other slot and chart fixed. Check exact
preservation and restoration, report untouched accuracy, and score edited
outputs where truth moved by more than .040. Each parent supplies a fresh
64-token word shared by 32 independent-of-fit grid starts. Score every
prefix through 1/4/8/16/32/64 for original, refit and edited banks.
An error above .020 in observed Euclidean distance or nonfinite output
kills that trajectory permanently. No clipping. This isolates execution
under supplied token sequences. Routing and stopping belong to IG-2V.

Show pooled counts and paired parent differences including worst parents.
For each arm report the smallest support attaining ≥95% pooled accuracy
on inside, outside, independent refit, changed and untouched probes and
all three 64-step prefix tests. Require inverse ceiling sanity and no
restoration fault. If none qualify, report the failures. Compare smallest
qualifying support to qualifying direct alternatives. A sample saving and
a time saving are separate claims. Charge all discovery CPU including
failed starts, independent refit, edit, evaluation, input bytes (2n pairs
for acquisition, another 2n for refit, n for edit), persistent float64
arrays and indices, shared chart once, and peak process RSS. Restoration
requires retaining the original slot as well. Evaluation includes scoring.
This single draw can motivate replication only. No automatic scale-up.
