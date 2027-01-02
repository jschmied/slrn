# I-058 · Joint acquisition after replacing the action head

**Later evidence · [I-060](../i060-2027-01-02/README.md).** The acquisition
advantage is superseded. Multistart conservation matched joint at
128/128 on development. STOP before confirmation.

**Measured · DIAGNOSTIC.** [Protocol B](../../plan/reset-joint.md) passed its
open screen at [3dad503](../../../slrn/reset_joint.py). On the same 16
worlds, joint fitting solved three more than the strongest single
comparator (+18.75 percentage points). The screen required one extra
world and ≥5 points. This warrants considering a [separately priced
comparison](../../plan/joint-confirmation.md). No held sample was drawn.

| Fit | Solved | Missed world indices (zero based) | Fit ms, total |
| --- | ---: | --- | ---: |
| Inverse reference | 16 | none | — |
| Joint | 16 | none | 57.74 |
| Radius conservation | 13 | 5, 9, 10 | 36.40 |
| Kernel | 7 | 0–5, 8, 11, 14 | 30.93 |
| Separate Gaussian density | 0 | all | 124.58 |
| Neighbor retrieval | 0 | all | 18.76 |

**Access audit.** Each world supplies 64 four-step snippets and 16 for
validation. All arms get the same 256+64 transitions and permuted
one-hot actions. No test starts overlap training. AB and BA intentionally
share starts. The chart fits receive the correct order and degrees of
both shears and rotation, matched bounds and a zero start. Structured
also knows that actions preserve radius. Direct methods receive no
coordinate template. They tune four settings each by validation alone.
Training data access is paired. Prior information, compute and tuning
opportunities differ.

In `training → fit_chart → residual`, the separate branch returns twice
the flattened encoded predecessors before any use of actions or targets.
Its sum of squares is invariant to predecessor order. Later predecessors
are visited states, so they carry occupancy information and are dependent
within a snippet. The Gaussian is a working approximation for disk samples.
The volume term is constant. The density never sees clean states or
ordered transition errors. All three maps get the same training-only
least squares refit. Clean states, sensor parameters and privileged probes
are confined to generation, reference and diagnostics. The oracle ran
before fitting with broken-transform and shuffled-action checks. Folded
signs remain indistinguishable under all sign flips and split on the
quarter turn.

**Sensitivity, exploratory.** Choose the lower summed four-step
validation MSE of structured and the already validation-tuned kernel
in each world. That policy solves 15/16, reducing the advantage to one
world. It was devised after seeing the results. The three structured
misses ended at conservation sums of squares 7.1044, 2.1547 and 2.8002
even though the true inverse is feasible at zero up to rounding.
This points to optimization sensitivity. A single initial guess cannot
establish an intrinsic advantage over conservation. Joint parameters
were within 0.000480 of the generating parameters componentwise.
The supplied sensor family and the density mismatch limit attribution.
A blocked-gradient arm is still needed for a causal comparison.

## Independent check

Run `python verify.py` here with NumPy 2.5.5 and SciPy 1.18.1.
[The verifier](verify.py) reconstructs all ten panels per logged
subseed using real matrices, consumes archived chart parameters,
refits three independent action matrices, recomputes initial and final
objectives, and rebuilds both direct grids. It checks validation choice,
panel hit counts for reconstruction, round trip, endpoint, radius,
applicable inner products and last restarts, paired order counts and
all 96 world verdicts. The eight test panels need ≥122/128 each.
Training, validation and last restarts never gate. It does not rerun
the nonlinear optimizers or audit privileged probe values.

An optional first argument accepts the original x86 NPZ with
`{index}_{panel}_{s|u|v}` keys. During review, all 160 shape, dtype
and byte digests matched, and independent reconstruction agreed to
5e−14 absolute tolerance. Both paths reproduced the table. Trig
rounding can change hashes across machines. The auxiliary export
(SHA-256 `fa2b8d12acfbc42d0f11979d4763e194a5d57e2af402c7e278bf6037e473b633`)
is unnecessary for numerical replay and is omitted.

[Raw receipt, gzip](joint.json.gz), uncompressed SHA-256
`1ce3d32851db0a300306dad13a7e628ef220fafe33b9f72509364f48f330440f`.
All five source hashes matched. Formal open seed 891875, single use.
Python 3.12.3, one CPU thread, 3.168 s CPU, 3.208 s wall, peak
772,317,184 bytes. Timing includes diagnostics and output. No speed claim.
