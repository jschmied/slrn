# RD-J1 Stage A CPU protocol

**Implementation lock for [RD-J1](rd-j1.md) at 60275ee.** This screen asks whether
a blind classical predictor suffices for the paired development task. Keep the
parent's Stage B architectures, grids, selection, cost and decision rules fixed.
This runner does no neural training, confirmation, GPU work or depth-256 study.
The prerequisite is the frozen [I-036 harness](../results/rd-j0-2027-01-01/README.md).

## Run on a single host

Use the repository Python environment and a private existing output directory.
Use new output names. Run from the repository root.

```sh
python -m slrn.rdj1a --smoke --out "$DIR/j1a-smoke.json"
```

Only the reservation holder should run the next command, once, after `SMOKE`.

```sh
python -m slrn.rdj1a --smoke-report "$DIR/j1a-smoke.json" \
  --exposure-log "$LEDGER" --out "$DIR/j1a.json"
```

Smoke uses 891823 and the full matrix. Formal uses 891846 only. The ledger
must have RESERVED and no DRAWN for that seed. The runner locks and appends
DRAWN before generating either world. Keep both output pairs and any failure
record. Never redraw. The formal preflight checks the smoke receipt, private
file hash, code, plan, prerequisite and numerical library versions.

Each JSON receipt has a mode-0600 `.sealed` sibling. This is access-controlled
plaintext. Keep it private, including on failure. Share only the decision until
the comparison closes. `STOP_CLASSICAL` requires the single dev winner at 1,024
to pass all required gates in all four cells, original and relabeled.
`CONTINUE_REVIEW` leaves the question open and grants no further compute.
`INCOMPLETE` precludes a conclusion. The 256 decision is descriptive only.

## Split and checks

Use NumPy default_rng with entropy [seed,731,world,stream]. Worlds 0 and 1
each have one J0 square sensor and one hidden action frame shared across
both laws. Stream 0 draws frames and the sensor, 1 draws calibration, 2 draws
check snippets, 10+d draws each assessment depth, 100 draws identity, inverse
and order probes, and 110 drives the leakage control. The sine family stays
held out. Follow the parent for all counts, support intervals and depths.
Use four distinct offsets of a shuffled 16-pair list per block and independently
orient each pair at each step. The other half gets opposite signs. Check 8 or
32 distinct predecessors per action in FP32, condition number below 1e6 on
each affine design and on the cubic action design, and both FP64 recurrences
at every prefix. Abort on a broken fixture.

Only a copied FP32 array of 64 or 256 four-step snippets reaches a fit.
Each row holds eight observations, two actions and eight successor values.
Compute means and population deviations on predecessor/action columns only,
floor deviations at 1e−6 and apply the same observation map to successors.
A separate evaluator returns one validation scalar per trial on the 64 extra
four-step snippets. The 256 validation transitions never enter the fits.

## Frozen blind implementations

All six fit residual updates. Use FP32 augmented least squares with GELSY,
including the constant in ridge regularization. The two ridge values are
1e−6 and 1e−3 unless specified. The grids below are Cartesian products.

| Family | Features and four trials |
|---|---|
| DMDc | Augmented 8-state by complete linear or quadratic action dictionary (27 or 54 columns) × ridge. |
| Polynomial | Complete joint degree 2 or 3 (66 or 286 columns) × ridge. |
| Kernel | Joint 128-center RBF Nyström, bandwidth multiplier 0.5 or 2 × ridge. |
| EDMD | Quadratic state lift (45 columns), uncentered SVD rank 8 or 16 × ridge. |
| Kernel EDMD | 64-center state RBF Nyström, SVD rank 8 or 16 × bandwidth multiplier 0.5 or 2, ridge 1e−5. |
| Symbolic | Basic or expanded grammar × 8 or 16 nodes per output. |

Choose landmarks farthest first, starting at greatest squared norm, ties by
row order. Multiply the median pair distance over the first min(n,512) rows
by the bandwidth multiplier. Floor median squared distance at 1e−8 and kernel
eigenvalues at 1e−5. Fold whitening into deployed weights. Both EDMD models
cross augmented carried coordinates with six quadratic action features and fit
an affine decoder. They never re-encode predictions. Direct models carry the
eight standardized observations. No clipping.

Symbolic search shares 512 proposals over outputs in source order. Start with
all degree 1–3 monomials. Fill the basic list with products of a sum or
difference and a variable, the expanded list with sines and cosines of
monomials. Charge all nodes including coefficients, multiplications and sums.
Greedily maximize one-term calibration MSE reduction less 1e−6 per added node.
Refit signed coefficients jointly by least squares after each accepted term.
Stop at no positive gain or exhausted nodes. Carry the selected indices and
weights. Apply this same search to compatible Stage B inputs.

## Selection and audit

For each budget choose one index per family and a single overall winner by
minimum worst-cell mean of d1 and d4 normalized p95 divided by the respective
gates. Nonfinite dev values rank last. Break ties by summed fit time, summed
bytes, family name then index. Refit each family winner on actions (v,−u)
and transform the evaluation actions identically. No second choice on failure.

The 16 KiB program includes a length-prefixed JSON schema, family and trial,
and little-endian FP32 payloads including preprocessing, supports and indices.
Reload and compare predictions before validation. Freeze the 48 pairs of
selected programs, hashes and choices before blind assessment. To verify
`frozen_sha256` offline, remove `sufficient` and empty `scores` and `diagnostics`
in both budget records of the final private file, then use `frozen_study.save`.
The public `sealed_sha256` covers the complete private file.

Use the parent gates, nearest-rank p95 and separate 128-row panels. Invalid
prefixes count as infinite endpoint errors (JSON null for infinite statistics).
Check initial reconstruction on every panel. Judge AB and BA by exact sets
of both words within normalized radius 0.01 for each goal, including the
unreachable rendered (3,3) goal. Report their endpoint errors separately.
Use the first AB action on all twin starts for collision diagnostics.

Check exact dynamics and the known-inverse cubic affine head in canonical
and random frames before blind fitting. Report disclosed-class abstention or
failure separately. Run J0 finite consistency once per cell as a shared checker.
Use eight repeated origins crossed with all actions for the missing-action
and corrupted-label challenges. These probes are private. No learned refusal
claim follows. Persistence, constant, additive and shuffled-action DMDc are
diagnostics only.

Use the CLI to set one CPU thread before importing numerical libraries.
Each invocation has 1,800 s wall and CPU timers, a 2 GiB peak RSS check and
a 5 s fit/check limit. Native calls can delay signal delivery. Preserve any
overrun as incomplete. Log tuning plus relabel time, median of five d64
rollouts at batch 1 and 128, and projected acquisition plus batch-one query
costs. These screen timings cannot establish a Stage B cost advantage.
