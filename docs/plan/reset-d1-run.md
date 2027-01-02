# D1 development diagnostics on frozen I-037 maps

Follow the [D1 analysis](rd-j1-causal-analysis.md) under a one-core
900 s CPU unit with MemoryMax 4 GiB. The runner checks 2 GiB peak RSS
at checkpoints and reserves ten seconds for shutdown. Use a new output.
No exposure reservation or new scientific draw. The archive inspected
for this work contains scores and programs but lacks paired inputs.

```sh
python -m slrn.reset_d1 --smoke --out smoke.json
python -m slrn.reset_d1 --stage-b "$CLOSED/b.json" --replay --out d1.json
```

Prefer `--inputs inputs.npz` in place of `--replay` if the original
arrays exist. The numeric NPZ keys have a world/law prefix such as
`0/affine/` followed by q, alpha (scalar), gauge, frame, rows, dev_x,
dev_a, dev_y, fresh_x, fresh_a, fresh_y. Fresh denotes fresh/1 only.
A mismatch stops the run. There is no automatic replay fallback.

The adjacent b.json.sealed is required. Check Stage A and B, original
source and package pins, pre-score freeze and numeric program hashes.
Replay uses only the original Stage A development generator (891846)
with manifest verification. Check calibration, validation, frame and
parity input digests before using any cell. Load the original 1,024
E2 sparse trial 1 per cell with its own normalization and weights.
Module construction is isolated from the caller's Torch RNG. All weights
are overwritten. There is no refit of E, D or F and no use of 891873.
Smoke runs a deterministic disclosed synthetic chart.

Require a complete DIAGNOSTIC, all four fresh/1 initial parity checks
(p95 absolute tolerance 1e−10), unchanged identity transport and passing
controls before interpretation. Fresh serves only for parity. Fit on
1,024 calibration predecessors, score 64 intact validation snippets in
snippet-major order. State labels on calibration invert the known FP64
renderer. Each view uses training scales. The folded control rounds
absolute state coordinates to tenths. Collision checks use all validation
predecessors with the same first calibration action. Equal codes with
future separation above .010 calibration observation units conflict.
The FP64 column for E2 widens its deployed FP32 outputs. A close pair
alone cannot establish aliasing.

Affine and Gaussian ridge use centered, scaled inputs and targets,
mean-loss penalty 1e−6 and a shared factorization for independent
state and observation columns. Report regularized condition estimates.
Raw controls include a one-snippet circular permutation of the targets.
Use ≥95% within .005 on re-rendered observations for accessible state.
Use direct reconstruction for the independent decoder contrast. State
and code errors use their respective calibration RMS radii. Each paired
difference subtracts the named baseline before summarization. Free
fourth endpoints use .010. The same cubic-action affine-in-state fit
on true and recovered coordinates uses calibration transitions only.
These are privileged, in-support diagnostics. A probe miss leaves
untried inverses open. No confirmation, deployment or new family claim.
