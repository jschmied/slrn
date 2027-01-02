# RD-J1 · Where did the error enter?

[2027-01-02 steering, D1](steering-2027-01-02.md) · [I-037](../results/rd-j1-2027-01-01/README.md)
· [R-030](../research/ideas/r-030.md) · [proposed diagnostic ladder](active-structure.md#representation-ladder)

**Finding from archived scores.** The selected E2 width-2 sparse pipeline
missed the initial reconstruction tolerance on every scored start at both
budgets. The frozen observation-to-code-to-observation path alone blocks
the joint gate. Its encoder may still retain the entire state. The raw
sensor even admits a linear left inverse on its image. The available
receipts cannot tell whether the encoder found it or an equally useful
alternative. Keep RD-J1 **UNRESOLVED and closed**. No new fits, probes,
world generation or simulator replay underlie this analysis.

## Evidence and how to check it

[Stage A](../results/rd-j1-2027-01-01/j1a.json) and
[Stage B](../results/rd-j1-2027-01-01/b.json) bind the same split
`eac3e604…`. Both archived score sidecars match their sealed hashes.
The closed comparison `71b2b22d…` matches the
[summary](../results/rd-j1-2027-01-01/summary.json). The four files in
[SHA256SUMS](../results/rd-j1-2027-01-01/SHA256SUMS) verify. For the primary
maps the stored program bytes match their per-program hashes. No private
program or score file is added here.

**Measured, I-037.** In `b.json.sealed` take `selected["e2.2.sparse"]`
separately per budget. In `scores` use each world/law, that arm/index,
both `trials` and `refits`, then all 16 `panels.*.initial` summaries.
Sum `within`, `covered` and `n`. Do not mix in transferred indices.
The [public panel file](../results/rd-j1-2027-01-01/panels.csv) gives
the p95 cross-check with `own_dev_choice=1`. Counts and medians below
require the closed scores. Each budget has two worlds × two laws ×
two labelings × 16 panels × 128 starts. These are repeated assessments
with shared inputs, including paired relabels, **not independent draws**.

| Transitions | Trial | Valid starts | Within 0.005 | Fresh d1 start median range | Fresh d1 start p95 range |
|---|---|---:|---:|---:|---:|
| 256 | 3 | 16,384 | 0 | .02527–.03509 | .08069–.1099 |
| 1,024 | 1 | 16,384 | 0 | .03147–.04311 | .07506–.1047 |

[Scoring](../../slrn/rdj1a_score.py) compares D(E(o)) to the rendered
start before any transition. Divide Euclidean error by calibration RMS
distance to the mean. Every initial panel needs 122/128 within .005.
A changed transition with E and D frozen **cannot change that count**.
No subtraction of marginal quantiles estimates the contribution of later
steps. Errors can cancel. The [validation score](../../slrn/rdj1b_score.py)
selects on d1 and d4 predictions. It has no separate initial term.

**Measured contrasts at 1,024**, each method at its own selected trial
unless marked. The two ranges use the same eight checks.

| Representation and head | Fresh start p95 | Fresh d1 endpoint p95 | Interpretation |
|---|---:|---:|---|
| Raw 8, affine | ≤8.64e−8 | .0435–.0623 | Keeping the input still leaves a dynamics problem |
| Raw, kernel ridge | ≤8.64e−8 | .00313–.00774 | Local prediction can be competitive without a compact code |
| PCA 2, affine | .629–.810 | .663–.805 | Large reconstruction error with a linear decoder |
| E1 2, sparse | .0539–.0596 | .0612–.0872 | Lower start error than E2, still far outside tolerance |
| E2 2, sparse | .0751–.105 | .0851–.115 | Both stages require diagnosis |
| E2 8, generic | .0444–.0617 | .0492–.0665 | Equal input and latent width alone did not rescue this recipe |

At 1,024 the E2 sparse head improved fresh d64 p95 over a generic refit
on the **same map** in 8/8 checks. Six checks broke short-panel
noninferiority. The generic pipeline with its own map choice beat the
primary at d64 in 7/8. E2 beat E1's own sparse winner in 2/8, versus 8/8
using E2's index for E1. Thus the local head effect survives a map hold,
while an end-to-end preference does not. E2 sparse matched 0/128 AB and
0/128 BA sets but 128/128 unreachable sets in each check. Rejecting
everything can mimic that last result. The [I-035h interface](../../slrn/rdj1b_score.py)
rejected the FP32 submissions. Native SLRN was unmeasured.

## What is identified?

**Mathematical observation.** The [J1 generator](../../slrn/rdj1a_world.py)
uses the square shift in the [renderer](../../slrn/rdj0_world.py). For a
row observation o, the first three columns of oQ are x, t=y+αx², x².
Hence x=oQ₁ and y=o(Q₂−αQ₃) in real arithmetic. The columns and α
are hidden. The inverse exists even though learning the correct linear
combination from action snippets may be hard. A two-dimensional code
can suffice. The reverse map includes products, a cubic and sine terms.
A linear decoder can miss them even with a perfect state code.
This does not extend to an arbitrary unknown sensor.

**Measured limits.** [I-036](../results/rd-j0-2027-01-01/README.md) passed
a narrower disclosed-class fixture. J1's exact, inverse, random linear
frame and disclosed-class controls passed all cells at both budgets.
Recorded maximum action design condition was 24.42 or less and augmented
state design condition below 7.91. The span control detects rank two on
a line versus three on the full affine design. These checks constrain
specific model classes. A law can agree on all observed inputs and
differ elsewhere in an unrestricted nonlinear class.

| Candidate explanation (hypothesis) | What the archive establishes | Discriminating result to seek |
|---|---|---|
| Encoder information loss | Zero flagged collisions in the primary at either budget. The test only checks 128 AB starts per check, closeness at 1e−6 relative to scale and common-action futures separated by >.02. | Find identical deployed codes for distinct inputs needing disjoint answers under a common continuation. This proves loss at that precision. Near collisions and ill-conditioning imply sensitivity only. Negative probe results alone leave loss unresolved. |
| Decoder cannot access retained information | Initial errors implicate the composed maps. No independent state readout was tested there. | Recover state and re-render accurately from frozen code, or replace D alone and rescue held reconstruction. The first is privileged evidence of retention. Only the second demonstrates an observable readout repair. |
| Wrong coordinates for the chosen law | Correct signed-permutation conjugation had zero maximum output change for the selected primary. This tests implementation consistency. | Linear state recovery fails, smooth recovery succeeds, then the same constrained identifier succeeds in the corrected chart with its inverse applied. Compare with an equally flexible direct predictor. An arbitrary invertible gauge is harmless if the law transforms with it. |
| Missing algebraic structure | A head swap changes rollout quality with E fixed. Raw affine also misses d1 despite excellent initial fidelity. | With reconstruction and one-step restarts controlled, measure identity, inverse, AB vs BA, phase/radius or affine residual and long composition. Only credit structure when its enforcement improves unseen words and witnesses over a matched free head. |
| Non-identifiability | Passing known-class fits and bounded condition numbers establish feasibility under a prior. They cannot establish uniqueness of the hidden rule. | Exhibit two admissible models consistent with the complete transcript that disagree on a requested output. A supported intervention should split the pair. If none can, require ambiguity. Gauge-equivalent models with identical answers are one behavioral class. |
| Optimisation or objective failure | [E1](../../slrn/rdj1b_net.py) includes prediction. E2 adds rollout, consistency and a variance floor. Both optimize standardized squared errors. Neither directly minimizes the raw tail gate. Trial, map and budget effects are coupled. | On an open fixture with a realizable reference at the same capacity compare achieved training loss with the reference and the held tail. A worse fit on training supports optimisation trouble. Good training and poor held results suggest generalisation. Low objective but bad gate implicates objective mismatch. |

## Optional frozen-map probes · price only

**Proposed, separately authorized CPU work.** Use only the four original
world/law maps for the selected 1,024 E2 primary. Read the bound numeric
programs and normalizers. The score archive lacks paired raw observations
and state targets. Require archived snippets, validation and evaluation inputs or a separately
permitted exact replay matching the split and source pins. Never generate
replacement worlds. Without them stop at the evidence above. No second
use of development scores as confirmation.

1. Audit raw, standardized and restored units, finite precision duplicates,
   nearest-code pairs and common-future conflicts. Verify stored fresh d1 start p95 on the exact archived panel and
   identity transport before attributing an error. Compare observation,
   true state, frozen E2 and a deliberately folded code. Freeze whole
   snippets together. Use calibration only for fitting and scaling, the
   original separate validation snippets for diagnosis. Keep simulator
   truth on the diagnostic side. No endpoint labels into a deployable arm.
2. On each representation fit affine ridge and Gaussian kernel ridge to
   the two true coordinates and separately to the eight observations.
   Use training-median nonzero distance for bandwidth and fixed ridge
   1e−6 on mean loss after scaling. Solve both targets with the same
   factorization. Report condition, p95 state error, re-rendered p95,
   direct reconstruction and count within .005. Include raw-to-state
   linear recovery as a positive control and shuffled targets as a negative.
   Treat success on ≥95% within .005 after re-rendering as evidence of
   usable retention on that support. Compare independently fitted D′(E(o))
   with D(E(o)) on exactly those rows. No tuning on evaluation.
3. For each held transition compare D(E(o′)), D(F(E(o),a)) and their
   D′ counterparts. Restart from the true observed predecessor at each
   step, then compare free four-step predictions. Report paired per-row
   differences and the gap between F(E(o),a) and E(o′) in both code and
   decoded space. Use the same affine action fit on true, linearly
   recovered and nonlinearly recovered state with the known renderer
   only as a diagnostic. Report errors in both chart directions.
   If a probe fails its positive control, leave attribution open.

**Estimate, unmeasured.** Four cells × four views × two readouts = 32
multi-output solves, plus eight shuffled fits sharing factors. At most
1,024 fit rows and 256 diagnostic transitions per cell. One FP64 Gram
matrix is 8 MiB. Sixteen dense Cholesky factorizations cost roughly
5.73 billion floating-point operations at n³/3 each. Budget 4 minutes
for loading and parity, 5 for solves and collision checks, 4 for
counterfactual replay and 2 for reporting. Hard ceiling 15 single-core
minutes, 2 GiB RSS, no accelerator. Account for replay inside the cap.
Stop incomplete on overrun. No training of the original model, new seed,
confirmation, width sweep or reopening of J1.
