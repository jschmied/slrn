# IG-2 · CPU task check before learning

**[I-061 · SHALLOW_REVIEW](../results/i061-2027-01-02/README.md)**. The hidden-view ceiling was missed on two systems.

**Open diagnostic lock** for [IG-1/IG-2](integrated-reasoning.md),
[R-035](../research/ideas/r-035.md) and [R-036](../research/ideas/r-036.md).
[Generator and solvers](../../slrn/ig_task.py) · [Runner](../../slrn/ig_check.py).
This tests task difficulty with classical solvers. No neural or held data
use. An informative task is necessary for the proposed learning screen.

## Units

Use 32 paired systems with independent unrelated banks and a single
replacement action per primary system. Render the same underlying
systems under identity and hidden composed views. Queries differ
between views. Give all solvers the public routing and goal functions,
action token roles, the sensor class, 32 independent support pairs per
token and the current namespace. Only the inverse reference sees true
coefficients of the sensor. Rerunning the fit on an edited bank may use
the retained unchanged support. Charge 64 + 32 + 64 = 160 unique support
transitions per pair and view. No simulator state or test truth enters
the four candidate fits. A second initialization is never chosen on
test outcomes.

Use the generator in the design. For each primary and unrelated panel
sample in batches of 1,024 to fill four initially unsolved queries per
bin (1–2, 3–4, 5–8, 9–16, 17–32, censored through 32). Record first
batch natural counts conditional on the initial filter and all
rejection totals. Fail after 32 batches. Shuffle the 24 queries and
keep the same inputs on edit. Independently validate every selected
trajectory by complex multiplication and conjugation, including token
and goal decisions. Preserve all margins below .01 as a reported subset.
Inputs to a solver consist of two 32 × 4 arrays and a 24 × 10 query
matrix. Score the first stop and every prefix through the first hit,
or 32 steps for censoring. A later error after the latch cannot revoke
an answer. Record whether a rollout leaves the radius-1.5 support disk.

## Equal access and controls

- Direct affine least squares on visible coordinates, one-nearest
  neighbor, and per-token Gaussian kernel ridge with the I-058 ridge grid.
- Structured identification fits a shared chart by minimizing affine
  transition residuals in latent space. Use the four I-060 starts,
  bounds and 100-evaluation limit. For chart and kernel selection
  train on 24 pairs per action, minimize visible one-step MSE on the
  remaining eight (first tie), then refit the operator on all 32 with
  the chosen map or regularizer. This solver uses the correct map
  family as an explicit prior. It remains eligible for the ceiling.
- Fit the inverse reference's action maps from the same support.
  Require full accuracy on original, edited and unrelated cases.
  Require a wrong-bank miss and failure of stale inverse predictions
  on every genuinely changed hit. A changed answer means different
  depth or terminal distance above .02 at equal uncensored depth.
  Report changed routes separately from changed answers.
- Replace a namespace, refuse missing reads, preserve every unrelated
  output and restore the old solver. These are external bank controls.
  A separate twin uses identical zero inputs for one token. Opposite
  quarter turns with the same contraction agree on support but give
  different first-hit decisions. Check rank-based refusal. It is a
  sufficient reason to withhold this fit, not a complete ambiguity test.

## Disposition

An incomplete matrix, failed evaluator, reference, refusal or edit
control blocks progression. Otherwise **TASK_CEILING** if a single
nonprivileged candidate in hidden views attains ≥95% joint success on
5–8, ≥95% on changed queries with an edited hit, ≥99% retention on
initially correct queries that never used the edited token (at least
32 such cases), and ≤2% premature stops on originally censored queries.
Require ≥32 changed hits and ≥32 unaffected queries in each view.
Publish all bins regardless. Ceiling ends neural spending on this task
only. Otherwise SHALLOW_REVIEW calls for an independent audit ahead
of the seven-arm learning screen. No automatic launch.

One CPU core, 4 GiB, outer limit 900 seconds, fresh paths. Smoke uses
891823, one pair and one case per bin without a verdict. Draw 891893
once from the reserved ledger. No retries or seed overrides.

```sh
python -m slrn.ig_check --smoke --out task-smoke.json
python -m slrn.ig_check --exposure-log "$LEDGER" --out task.json
```
