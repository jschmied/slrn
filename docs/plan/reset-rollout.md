# Decoder replacement and radius drift on frozen open-ladder fits

**Proposed · 2027-01-02.** Two CPU diagnostics for [R-033](../research/ideas/r-033.md)
and [R-030](../research/ideas/r-030.md). [S-030](../research/sources/s-030.md)
places these tests within system identification. No active learner,
new prior, held confirmation, I-037 attribution or change to I-046.

**Measured motivation.** [I-042](../results/i042-2027-01-02/README.md)
had no full blind pass on the learned cells. In
[I-045](../results/i045-2027-01-02/README.md) a polynomial reader
recovered both hybrid square-sensor charts on pooled starts. The
hiddenD hybrid passed the training target but missed radius at d64
and both radius and endpoint on repeated actions. The new tests change
one readout at a time and examine propagation on the original paths.

## Shared replay and costs

The [replay helper](../../slrn/reset_replay.py) checks both original
uncompressed receipts, source pins, packages, sensor and panel hashes.
The receipts store weight hashes. To recover the actual weights, repeat
the open 891871 training computation in the original environment.
Reconstruct the shared 400-step Adam prefix, then the Adam and hybrid
branches for 400 evaluations each. Verify prefix, final parameter
hashes, optimizer exit, component losses and all original panel scores
before the cell comparison. Freeze every parameter and recheck hashes
afterward. No new initialization search, data, exposure or selection.

Fit the prespecified 21-term degree-five decoder from frozen codes to
observations on the 256 calibration predecessors only. Use training
means and scales, SVD cutoff 1e−11 and full rank. Require I-045 probe
adequacy and reproduce its pooled direct counts and quantiles within
1e−9. No simulator state targets enter this decoder. The observation
metric divides Euclidean error by the original calibration RMS radius.
Reuse all [ladder gates](reset-ladder-run.md) including shifted actions,
initial errors, invariants, endpoint tails and paired order checks.

Each command uses a new output file. Use one CPU core, 4 GiB MemoryMax
and a 900 s wall cap per unit. The helper reserves ten seconds for
shutdown. Count replay, fitting, analysis and reporting. The two
square cells require 2,400 gradient evaluations and four decoder fits.
The one hidden cell requires 1,200 and two. No fresh seed or ledger edit.

```sh
python -m slrn.reset_decode --smoke --out decode-smoke.json
python -m slrn.reset_radius --smoke --out radius-smoke.json
python -m slrn.reset_decode --ladder "$I042_JSON" --opt "$I045_JSON" --out decode.json
python -m slrn.reset_radius --ladder "$I042_JSON" --opt "$I045_JSON" --out radius.json
```

Smoke uses synthetic 891823 with a two-step prefix and two evaluations
per branch. It cannot support findings. Require exit zero, complete=true
and DIAGNOSTIC on the pinned replay. Stop on any drift. No inference
from a partial run. Compare rows within their original panels. Shared
starts, paired actions and repeated prefixes are dependent.

## A · Does the better decoder carry through rollout?

[reset_decode](../../slrn/reset_decode.py) tests squareD and squareC
separately. Hybrid is primary. Adam provides the original optimizer
contrast. Fit neither a new encoder nor a new operator for the contrast.
One latent path starts at E(o₀) and advances only with F. At its initial
and final codes evaluate native D and polynomial D′. Check both pairs
against the full ladder evaluator. Store the path hash and per-row
changes in normalized error (D′ minus D), counts improved, rescued and
lost at each gate. A negative change favors D′.

At the same endpoint also decode a fresh encoding of the true final
observation and a single step restarted from the true last predecessor.
The former checks readout on supported codes. The latter tests a local
update. Both are privileged diagnostics and never feed the free path.
Compare free and restarted codes to the final true observation's code
in calibration code units. Report decoded free versus fresh distance
under each reader. Code distances are descriptive within each chart.

**Decision.** Read `cells.<cell>.hybrid.full_rescue`. Require a native
failure and a full replacement pass in that cell. Require both cells
for a cross-law claim. Separate a better initial tail from an endpoint
pass. If fresh decoding passes but restart fails, investigate local
transition error. If both pass but the free path fails, investigate
accumulation and the decoder's behavior away from encoded states.
A failed fresh readout leaves the two sources confounded. Do not select
an alternative decoder or infer that information has been lost.

## B · Is radial drift sufficient to explain the hiddenD miss?

[reset_radius](../../slrn/reset_radius.py) uses the same hiddenD
hybrid and Adam fits. The primary contrast is the native hybrid
with and without radius correction. Repeat the comparison under D′
to test decoder dependence. All radius diagnostics use the known
inverse sensor. A norm in unconstrained latent coordinates would depend
on the learned frame.

**Mathematical identity.** At each prefix let p be the decoded state in
the true frame and s the true state. The squared state distance equals
the squared radius difference plus the product of the two radii times
the squared distance between the unit directions. The runner verifies this identity
and reports the square root of the second term as direction error.
The mixed observation norm has its own metric. The state-space terms
cannot be added to reconstruct the normalized observation error.

Report every prefix for d1, d4, d16, d64, repeat and inverse. Compare
free signed radius error to decoding the actual observation at that
prefix. Report final drift relative to the decoded start. Group signed
one-step increments by public action on both the free path and fresh
predecessors. Check that increments telescope. On repeated actions,
verify exact return every four steps in the true frame. These checks
separate initial bias, local expansion or contraction and accumulated
drift. They do not identify a unique cause of the learned weights.

**Intervention.** Carry one extra scalar, the radius of the decoded
start in the known frame. At readout rescale the decoded state to that
radius and render again. The action update still sees exactly its original
two latent coordinates. No correction feeds back into the dynamics.
Also report an endpoint-only oracle using the true initial radius.
It uses extra information and cannot pass the model on its own.

**Decision.** In `cells.hiddenD.hybrid.variants.native` require
`corrected.pass` and recovery of the original repeated endpoint,
repeated radius and d64 radius gates. At least 122/128 must pass each.
Radius recovery alone follows from anchoring and is insufficient.
If the endpoint still fails with the oracle radius, direction error
remains. If only the oracle clears it, check initial radius estimation.
A correction pass establishes diagnostic sufficiency with frame access
and extra state. Preserve the blind verdict. The corrected latent gap
includes the carried scalar and is incomparable to the native two-vector
gap.
