# Two CPU diagnostics after the reset

**Proposed · 2027-01-02.** [R-033](../research/ideas/r-033.md)
· [R-030](../research/ideas/r-030.md) · [S-030](../research/sources/s-030.md)
· [original ranking](reset-ranking.md). Prepare these two questions
before any AS learner. Neither screen evaluates an SLRN policy.
Keep [I-041](../results/i041-2027-01-01/README.md) closed. No held
family, GPU work, J1 replay or AS-2 through AS-4 runs here.

## 1. Can optimization close the training gap?

**Measured motivation.** [I-042](../results/i042-2027-01-02/README.md)
had a realizable reference and a worse joint training loss in all five
open cells. On nonlinear sensors even that reference failed the Gaussian
decoder refit. In [I-044](../results/i044-2027-01-02/README.md) a
Gaussian decoder given true state missed all four direct reconstruction
gates. These observations motivate separate optimizer and probe checks.

**Protocol.** [reset_opt](../../slrn/reset_opt.py) requires the original
uncompressed I-042 receipt. Verify its SHA-256, source pins, NumPy and
Torch versions. Replay only the open 891871 fixture. Check every sensor
and panel hash and the final baseline parameter hash for each cell.
A drift invalidates the run. Use the same five Batch B cells, calibration
observations, actions, FP64 joint chart, parameter count and four-term
loss. No checkpoint selection or new data. No state labels or sensor
parameters in either blind fit.

- Reproduce Adam for 400 full batches, then copy the parameters.
  Continue Adam with its moments to step 800 on one branch. On the other
  spend at most 400 full loss/gradient evaluations on L-BFGS-B without
  bounds, including line-search trials. Keep the last accepted iterate
  on a cut. Adam retains the original clipping. The quasi-Newton branch
  uses the actual derivative. Compare the complete optimization recipes.
  Count the shared prefix for each independent cost. Report convergence
  message, accepted iterations, evaluations and wall time.
- Instantiate the exact privileged chart and require its full task pass.
  Also perturb each parameter tensor element j by .01 sin(j+1), indexed
  from zero within that tensor, and allow 800 L-BFGS-B evaluations.
  This local test asks if a good solution can be reached from nearby.
  It cannot demonstrate blind acquisition. No optimization of the sensor.
- Keep the original [evaluation](reset-ladder-run.md), including
  validation, shifted continuous actions, order, radius and long free
  rollouts. Report each cell. The primary optimizer contrast is the
  hybrid versus Adam on common training loss, paired with calibration
  all-initial, restart and four-step endpoint p95. Require at least 10×
  loss reduction and all three training tails within .005, .005 and
  .010 respectively for a practical rescue in that cell. Reserve a
  full task pass for the original evaluator. Report every miss. The receipt flags this contrast as
`practical_rescue`.

**Interpretation.** If the local arm succeeds and both blind fits fail,
initialization or access to the good basin remains a candidate cause.
If even the local arm misses, inspect conditioning and line-search exits
first. Lower loss alone is partial optimization progress. Flag potential
objective mismatch only when training loss reaches the reference to
within 1e−10 absolute and training tails still miss. Good calibration
with poor validation is consistent with generalization trouble. These
are single-fixture diagnostics. Never generalize them to I-037.

### Probe adequacy

Freeze every final map. Compare affine least squares, the I-042 Gaussian
kernel and degree-five bivariate least squares with 21 monomials,
training-only standardization and relative SVD cutoff 1e−11. Report
polynomial rank and conditioning. State and observation targets occupy
independent output columns. Fit only the 256 calibration predecessors.
Use pooled non-training starts exactly as in I-042. This includes paired
and repeated starts, so there is no independent-sample inference.

For each reader and cell require ≥95% within .005 on **both** direct
reconstruction and re-rendered state for true state, an invertible linear
change of frame and the exact chart. Require each metric to fail on
absolute-coordinate folding and a one-snippet target shift. Read
`probes.<reader>_adequate` first. The prespecified primary reader is
`poly5`. The other two diagnose sensitivity. Do not select by evaluation
performance. A fifth-degree polynomial includes the displayed powers
but only approximates sine. Even its success on known frames cannot
guarantee adequacy on every learned chart.

If an adequate reader clears both gates where the native initial
decoder fails, information is usable on those starts. Report the two
directions separately on a partial pass. Failure leaves representation
and readout confounded. Without incompatible futures at identical codes,
avoid attributing information loss. Address the earliest unresolved
training or probe failure before adding a learned query policy.

## 2. Is there classical headroom with noisy observations?

**Measured motivation.** [I-043](../results/i043-2027-01-02/README.md)
found an 8.397% saving at complete recovery on the clean coupled prior.
At three calls the attainable recovery fractions differed. Preserve
both findings. Change the observation channel while keeping exact
verification and the original legal reset menu.

**Protocol.** [reset_noisy](../../slrn/reset_noisy.py) uses the uniform
72-rule coupled and 864-rule free-C priors separately. Each reset tests
a named source and a word of length one or two. The device returns the
true endpoint alone with probability 1/2. Otherwise it returns an
unordered pair containing the endpoint and a uniformly chosen different
state. Only the bit set is public. Repeated queries cost another reset
and get fresh independent noise. Every policy sees the same noise for
the same world, query and repeat index. Public query order is permuted.
Draw four independent engineering blocks of 32 worlds with replacement
per prior. Repeated rules are possible. No confirmation inference.

**Mathematical guarantee.** For k states, each compatible rule assigns
likelihood 1/2 to a singleton or 1/[2(k−1)] to a specified pair.
All incompatible rules have likelihood zero. The posterior is uniform
over the surviving full tables. A singleton certifies a unique rule.
Two survivors witness ambiguity. At the hard cap a policy must refuse
with witnesses if unresolved. The bit-mask policy submits indices into
the public tables. Independent vector filtering checks those witnesses,
the actual rule and earliest stop. A false certificate invalidates the
run. The clean nine-call null, adaptive binary control and a contradictory
transcript are preflight checks.

For a uniform prior of M rules, a policy with ≥95% exact recovery and
zero false certificates needs at least .95 log₂(M)/(log₂(k)−.5)
expected calls. A refusal leaves at most log₂(M) bits. A response
carries at most log₂(k)−.5 bits by bounding entropy separately on
singleton and pair outcomes and subtracting the channel entropy.
Apply the bound conditionally to each paid query. This population
bound does not constrain every finite sample.

### Policies and decision

- Random order without replacement, short-word coverage and a fixed
  greedy design. The latter minimizes expected surviving rivals at
  each extension. For each pair of distinct rules multiply its weight
  by 1/[2(k−1)] when their endpoints differ. The resulting order has
  no global optimality guarantee.
- Adaptive greedy information gain, expected residual pair count
  (an edge-cut baseline), and worst surviving block with entropy ties.
  All account for overlapping noisy labels.
- Primary candidate `two_step` minimizes expected posterior entropy
  after the next two tests, optimizing the second test independently
  per answer. Zero entropy branches stop. Replan after every response.
  This is a feasible classical comparator with bounded lookahead.
  Global optimality and the value of longer planning remain open.

Primary comparison is **free-C at 16 calls** (`free_C.two_step_gate`). Require ≥95% certified
recovery on each side and at most one percentage point difference.
Compare two-step planning to the lowest mean penalized cost of the
other eligible policies. Charge cap+1 on refusals. Require ≥20% fewer
calls, improvement in all four paired blocks and an upper paired interval
endpoint below zero to motivate deeper planning. A missing comparator
leaves the comparison open. A miss supplies no evidence for adding a
learner. A pass establishes a stronger classical baseline for any future
learner to beat. Neither outcome estimates the optimum.

Report coupled separately. Include caps 6, 9, 12 and 16 and transition
budgets 9, 12, 16 and 24. Transition comparisons truncate the same
16-call policies before a word would exceed budget. They do not optimize
the order again. Report per-block recovery, means, median and p95.
The difference interval enumerates all 4⁴ resamples of the paired
blocks for the chosen comparator. It is descriptive after comparator
selection. Keep setup (including fixed design), policy plus verifier
time and overall CPU/wall separate. No wall-speed claim.

## Running after authorization

Use fresh output paths, one CPU core, 4 GiB and 900 s per unit. The
internal clock reserves ten seconds for shutdown. Require the exact
receipt outcome DIAGNOSTIC and complete=true. INCOMPLETE or INVALID
cannot support a decision. Smoke is synthetic, using 891823, up to four
optimizer evaluations per blind path and three states in the noisy arms.

```sh
python -m slrn.reset_opt --smoke --out opt-smoke.json
python -m slrn.reset_noisy --smoke --out noisy-smoke.json
python -m slrn.reset_opt --ladder "$I042_JSON" --out opt.json
python -m slrn.reset_noisy --exposure-log "$LEDGER" --seed "$RESERVED" --out noisy.json
```

The first formal command replays open inputs and needs no new seed.
For the second, bind `RESERVED` to one separately reserved, unused
engineering seed before the run. The exposure ledger is locked and
marked once. Leave 891873 spare. Cache policy computations within each
arm only. Budget at most 10,000 optimizer evaluations across five cells
with shared prefixes, 120 probe solves and 28,672 noisy reset calls,
plus preflight, verification and reporting. No expansion on a cut.
