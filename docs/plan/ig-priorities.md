# After I-070 · Proposed CPU priorities

**Decision.** Replicate the cubic result on fresh systems, then measure
how far it transfers when the coordinate family changes. [I-069](../results/i069-2027-01-02/README.md)
had no formal qualifier. Its successful restart check reused the failed
panel. [I-070](../results/i070-2027-01-02/README.md) stops correction
on 15 lost HALTs. Keep [I-068](../results/i068-2027-01-02/README.md)
separate from hidden discovery. No accelerator use, new training or prior
gate changes are proposed.

## Next two jobs

These are estimates and design proposals. Neither reservation has been
drawn by the reviewer. Lock the implementation and smoke checks before
exposure. Use the existing single-use ledger and serial one-thread CPU
wrapper. Keep incomplete runs and all failed attempts in the evidence.

| Priority | Reserved seed | Independent systems | Estimated CPU | Wall ceiling | RAM ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Matched restarts | 891907 | 64 | 110 s | 600 s | 4 GiB |
| 2 · Sensor transfer | 891908 | 64 paired, two views | 220–330 s | 900 s | 4 GiB |

**Combined** about 5½–7⅓ CPU minutes, with a 25-minute serial wall
ceiling and 4 GiB peak. No parallel runs. Counts and timings only in
the reports. Budget 16 MiB per compressed receipt. Verify on disposable
smoke inputs that projections fit before drawing. Never reduce the panel
or change thresholds after opening a result.

**Basis for pricing.** The 16-parent I-069 process took 13.666 CPU s.
Across the three sizes the five iterative blind fits spent 5.426 s
on discovery and 2.599 s on refits, edits and scoring. Nine starts cost
roughly three times the three-start fits. Rescoring the nested three-start
winner adds one evaluation pass. Four times (13.666 + 2 × 5.426 + 2.599)
gives 108.5 CPU s including conservative repetition of startup. Price two
views in job 2 and allow up to 50% extra for sensor evaluation and search
variation. These estimates depend on convergence and host libraries.
The I-069 process peaked at 757 MB. Stream per-parent results. The
ceilings include headroom for slower runs, with no automatic retry.

### 1 · Confirm the restart effect

Reuse the [IG-4F protocol](ig-factor.md), estimator code, 32/64/128
nested observations, disjoint refits, changed probes and a fresh held
64-token word per system. All five iterative blind arms (classical,
neural, cubic, joint and geometric) receive the same **nine starts × 80**
iteration ceiling per fit. Keep the three original starts and six fixed
perturbations from [the effort audit](../results/i069-2027-01-02/effort.py).
Use its exact order and bounds. Record the original three-start winner
as a paired diagnostic using the same attempts. Rank by training objective
alone. Count all evaluations, convergence flags, failed starts, CPU, peak
RSS, slot and chart bytes. Equal starts do not imply equal FLOPs.

Retain all six direct baselines and both labelled positive controls.
The primary test is cubic at 32 with nine starts. Keep the eight ≥95%
pooled gates and inverse and restoration sanity checks. Also report
every arm and size, parent failure counts and worst parents. Use paired
differences versus three starts, degree ten and Chebyshev ten at matched
support and 128 pairs. Give 95% paired bootstrap intervals using 10,000
resamples of entire parents, shared across arms. Keep every start and
all probe rows of a parent together. Predeclare the analysis stream
before exposure. A pass supports in-class identification only. Claim
lower data or CPU only against another qualifier, counting discovery,
refits and edits separately. A failure closes this fixed budget without
escalating starts. The transfer question remains independently informative.

### 2 · Separate the sensor prior from factorisation

Use fresh systems, pairing identical latent operations, calibration
points, edits, words and evaluation probes across two views. The first
is the original in-class view. The second uses a separately implemented
smooth non-polynomial invertible sensor outside the finite cubic chart
class. A bounded radius-dependent rotation is a candidate. Freeze its
parameter distribution and evaluator before drawing. Keep sensor code,
latent values, true inverse and parameters out of all blind fitters.
Use evaluator-only round-trip, distortion, radius and displacement
summaries to expose changes in task difficulty. A change of family can
also change conditioning. Avoid a causal claim about polynomial degree
alone. Include a supplied inverse and a separately labelled known-family
fit for each sensor. Require independent truth and exact edit alignment.

Freeze the job 1 methods, starts, budgets and eight gates before either
formal run. Do not select a new winner using job 1 results. Primary
transfer question is whether cubic at 32 qualifies on the second view.
Report paired changes in outside accuracy, edited probes and every
64-step survival curve alongside the original view, all direct and
factorised baselines, and the same parent intervals. If the inverse
ceiling or restoration fails, mark that comparison invalid. If only
the original view passes, constrain the claim to the favorable prior.
If both pass, replicate before wider claims. If neither passes, report
the failures without changing the learner on those systems.

## Other work

Keep the operator-only path. Any new correction proposal must directly
protect first-hit decisions near thresholds and retain all I-070 harm
checks. Treat [Option D](integrated-bridge.md) as independent interface
work under its separate receiver budget. Defer spectral tasks, algebra
selection and extraction until their existing prerequisites are met.

## Historical proposal after I-067

The three earlier diagnostics below are complete. Their previous hold on
the two spare seeds is superseded only by the two reservations above.

Preserve the [original gates](integrated-reasoning.md#compute-envelope).
Only the following distinct questions move forward. The new diagnostics
are development work. No expansion of training depth follows from a pass.

| Order | Question | Incremental budget | Decision |
| --- | --- | --- | --- |
| P0 completed · [IG-4S](../results/i067-2027-01-02/README.md) | Does more support rescue degree six? | Archived CPU replay, 12.72 CPU s | Stop the support-only sweep. Degree ten improves interpolation but falls to 48.17% outside. |
| P0 first dispatch · [IG-2V](ig-visible.md) | Is longer execution productive with visible states? | 891904, one CPU, ≤600 s, 4 GiB | Compare newly reached bins against matched reset and hidden freeze. Check unpacked execution and residual-off before attributing a depth failure. |
| P0 central test · [IG-4F](ig-factor.md) | Can a shared chart save both observations and acquisition time? | 891903, one CPU, ≤600 s, 4 GiB | Compare qualifying support and total CPU to direct fits. Check worst parents, independent refits and edits. Retain the simpler direct method on a tie. |
| P1 · [IG-C and editable memory](ig-correction.md) | Can calibrated residuals improve execution without damage? | 891906, one CPU, ≤600 s, 4 GiB | Require net gains in both perturbed regimes and no protected losses. Otherwise prefer operator only. |
| P1 independent · [Option D](integrated-bridge.md) | Does the injection reach later native layers? | Tiny CPU wiring test now. Pinned receiver preflight proposed separately below. | Require cache parity first, then test delayed use. No automatic fit. |

Run the three CPU jobs serially. Their combined ceiling is 30 minutes,
4 GiB peak, zero accelerator minutes. Each reservation is single use.
The two spares were held for a subsequent decision. A replicated
advantage, paired parent uncertainty and a new costed proposal are
needed before scaling. Retain [IG-3](../research/ideas/r-037.md) for a
specific frequency failure, [IG-4](../research/ideas/r-038.md) for
selection among competent operators, and [IG-5](../research/ideas/r-039.md)
for extraction after verified productive recurrence.

## Option D preflight

`python -B -m slrn.ig_bridge` builds a small random frozen Qwen2 locally.
It verifies a binary permutation on both inputs, applies it to a fixed
start, projects the two-component result through a fixed mean word embedding
map at the last prefix position after half the blocks and completes the
remaining native layers. Only then are two alternative final instructions
created. Each uses a separate copy of the same prefix cache. Swapping the
latent donor changes the required intermediate under the recipient's suffix.
The unassisted zero write, explicit intermediate text, forced tool text,
matched dense bank read with identical output map and output-head-only
bias are controls. The matched read is algebraically equivalent on this
fixture. The forced tool tests transport only. Full-sequence reference
passes use a causal mask and the fixed prefix injection.

**Measured wiring smoke, 2027-01-02.** With torch 2.15.0 and transformers
4.57.3, the four-block fixture passed upstream and nonmarker cache checks,
downstream marker change, receiver hash and zero-write identity. All 28
cached/full greedy pairs agreed. Maximum last-token logit difference was
5.97e-8 or less (absolute and relative tolerances 2e-4). Each route got
2/4 restricted digit choices. This establishes plumbing only. The random
model showed no quartet success.

The pinned Qwen2.5-1.5B weights were unavailable on the review host.
`python -B -m slrn.ig_bridge --local "$PINNED_DIR"` verifies the existing
offline files against `slrn/adapter/models.json` before loading. Propose
one CPU, 16 GiB, 10 minutes for that separate FP32 check. Do not fetch
weights or train automatically. Require both text and latent quartets,
correct donor answers and parity before considering wider tests. If text
fails, inspect instruction following first. If only latent fails, inspect
the return map. A four-case check has no reasoning or generalization claim.
Keep [I-040](../results/i040-2027-01-01/README.md) closed. The full
[bridge protocol](integrated-bridge.md) still requires held systems,
learned tool selection, trained matched adapters, mediation and unrelated
controls before any capability conclusion.
