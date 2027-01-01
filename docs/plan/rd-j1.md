# RD-J1 · Do learned coordinates improve blind operator acquisition?

**Design proposal, CPU first.** No run, seed, GPU time or model change is
authorized by this document. [R-030](../research/ideas/r-030.md) sets the
question. [R-014](../research/ideas/r-014.md) separates representation from
compilation. Leave X4-R, I-035, I-035i, R-018 and the X2-A protocol unchanged.

**Decision first.** Spend at most 30 single-thread CPU minutes testing whether
a blind classical predictor already solves the development task. If so, retain
the simplest competent fit and stop this per-world benchmark. Only a distinct
transfer or acquisition question would justify more work. A miss licenses no
inference about learned methods. Stage B is a separate proposal for that case.

## 1. What changes after J0

**Measured.** [I-036 / RD-J0](../results/rd-j0-2027-01-01/README.md) recovered
every tested path with a disclosed feature dictionary, fitting each sensor
separately. Raw affine fitting missed every fresh path. [I-035h](../results/x5g1-2026-12-31/README.md)
had affine state coordinates supplied and a competitive classical joint fit.
[I-035i](../results/x5op-2026-12-31/README.md) had no faithful T2 replacement.
No result establishes a blind advantage.

**Primary contrast.** Under identical observed data, can a dynamics-aware
encoder E2 with an independently compiled operator (a) beat an ordinary E1
encoder with the same compiler, (b) retain quality against a generic transition
on that very same E2 and (c) beat the strongest matched external pipeline?
Separate answers are required. No teacher in J1. Truth is independent simulator
output. Re-fitting a rule per world counts as acquisition cost.

## 2. Freeze before any development exposure

- Use two independent paired development worlds. Each crosses rotation and
  I-035h shear/translation under a fresh J0 square sensor with hidden mixing,
  coefficient and orthogonal action frame. Pair starts and actions across laws
  within each world. No new seed is chosen here. Require fresh reservations,
  immutable source and split hashes, a single draw per world, preserved aborts
  and no replacement of hard worlds. Run synthetic preflight before claiming
  a panel. Keep evaluation code and keys separate from calibration.
- Blind input is eight observed coordinates, two continuous public action
  components and eight observed successor coordinates. Give everyone the
  same sequence boundaries. No canonical state, law or sensor ID, feature
  list, Q, inverse, coefficient, future label, validity flag, seed or privileged
  same-state pairing. Hold back the entire sine sensor family for confirmation.
  Freeze all candidates before exposing any test scores. If CPU Stage A runs
  first, seal the Stage B recipe and all selection rules first too. Reveal only
  the stop/continue decision until all submissions are locked.
- **Calibration.** Use 16 uniform action pairs ±a in [−0.8,0.8]². Take eight
  blocks of 32 independently started four-step snippets. At each step assign
  a new random permutation of the 32 actions across the snippets.
  Exclude repeats and opposite pairs within a snippet by construction
  (permute 16 pairs, use four distinct cyclic offsets and balanced signs). This gives
  32 different predecessor states per action, 1,024 transitions. The first
  two blocks give 256 with eight predecessors per action. Check distinctness.
  The two budgets are paired. Each arm gets the same snippets with no extra
  transition query. Sample origins uniformly in [−0.75,0.75]². Check affine
  span and action design conditioning before fitting.
- **Tuning only.** A separate 64 four-step snippets use 256 fresh transitions
  and fresh actions. Count these observations separately, including at the
  smaller budget. A sealed scorer returns one scalar per trial. No gradient,
  normalization, refit or library construction on check data. Select once per
  family, width and budget across both laws and worlds by lowest worst-cell
  mean of normalized d1 and d4 p95 divided by their respective gates. Break
  ties by total fit time then bytes. Reuse the selected fits. No routing by
  law, test regime or answer.
- **Assessment.** For each d in {1,4,16,64} generate 128 disjoint free paths
  per regime from fresh origins. Use I-035h waypoint differences in
  [−0.4,0.4]² for fresh in-support actions. Use its [−0.5,0.5]² construction
  with the first step outside support for extrapolation. Additionally test
  held starts with calibration actions in new orders, using balanced
  four-step blocks A,B,−A,−B for this panel (shuffle pairs and signs and truncate
  the final block).
  Reject duplicate random splits except declared repeats. Check all prefixes
  with both independent recurrences and require |state coordinate| ≤ 4.
  A split or oracle failure invalidates the fixture. Never clip or redraw.
  Depth 256 is secondary only after short competence on a separately frozen
  panel.
- Add 128 paired identity, inverse and AB/BA fixtures using J0's construction,
  plus consistent signed permutations of all public actions with paired
  recalibration charged separately. Demand the same gates under relabeling.
  Maintain a separately scored J0 finite ambiguity/contradiction suite,
  including folded observations with and without permitted history.
  Explicitly distinguish a shared finite consistency checker from learned
  refusal. Feed the same candidate evidence to all in this diagnostic only.

## 3. Baselines and proposed factorial

**Reported precedents.** [EDMD](https://arxiv.org/abs/1408.4408),
[DMDc](https://arxiv.org/abs/1409.6358) and [kernel Koopman methods](https://arxiv.org/abs/1411.2260)
motivate controlled linear prediction in expanded coordinates.
[Koopman autoencoders](https://arxiv.org/abs/1712.09707),
[SINDy-AE](https://arxiv.org/abs/1904.02107) and
[HAE](https://proceedings.mlr.press/v202/keurti23a.html) motivate distinct
learned controls. [Symbolic regression](https://arxiv.org/abs/2305.01582)
motivates a direct grammatical search. Below are discrete, action-conditioned
adaptations. See [S-025](../research/sources/s-025.md) and
[S-027](../research/sources/s-027.md).

Each row gets **four independent dev configurations** from its own two-by-two
grid. Standardize by calibration statistics only. Floating-point constants,
normalization and selected features count toward storage. Publish the exact
per-row implementations, dimensions and grids before preflight. Preflight can
reduce batch size for all arms together, never remove a strong comparator.

| Stage A · blind CPU controls | Fit and dev grid |
|---|---|
| Controlled DMDc | Ridge on [1,o,a,o⊗a] with a free intercept. Action degree 1/2 × ridge 1e−6/1e−3. Additive-only is a diagnostic. |
| Direct polynomial | Joint state-action polynomial residuals, degree 2/3 × ridge 1e−6/1e−3. Include all cross terms. |
| Kernel ridge | RBF on joint inputs, median distance scale ×0.5/2, ridge 1e−6/1e−3. Calibration-only Nyström centers, fixed pivot order, up to 128 as bytes permit. |
| Controlled EDMD | Polynomial dictionary including state-action products, projected to rank 8/16 × ridge 1e−6/1e−3. Fit lift, controlled operator and decoder. |
| Kernel EDMD | RBF Nyström state lift, action-dependent matrices with quadratic action features. Rank 8/16 × scale 0.5/2. Ridge 1e−5. |
| Direct symbolic regression | Sparse residual equations with the same grammar, constant fitting and search budget as the extracted symbolic arm below. |

Report persistence, shuffled-action and constant-latent diagnostics. Separately
run exact law + true coordinates, known inverse + the best blind identifier
in canonical coordinates, and J0's disclosed-class method adapted to the same
32-action design. The latter uses the same affine interpolation head as J1
in place of J0's 64-node grid. Use the full cubic-action joint affine
identifier (head 2) for the inverse ceiling, with no law-specific switch. Include random-frame controls. Oracle controls
are privileged and ineligible for selection. A failed exact or inverse ceiling
blocks interpretation. Log a disclosed-class failure separately.

| Stage B · neural pipelines | Architecture and own dev grid |
|---|---|
| Direct residual MLP | Two hidden layers on observed state and action, SiLU/tanh × LR 3e−4/2e−3. |
| Direct GRU | Initialize from the observed start, update with actions and decode every step. One/two layers × same two LRs. |
| Small causal Transformer | Recurrent state token plus current action token, causal attention with a projected carried state. One/two heads × same LRs. No hidden prefix cache. |
| Koopman-AE | Reconstruct and predict with a lifted action-conditioned linear operator. Bilinear/quadratic action dependence × same LRs. |
| SINDy-AE style | Joint AE and sparse discrete residual dynamics, thresholded refit on the shared polynomial library. Sparsity weight 1e−5/1e−3 × same LRs. |
| HAE style | Multi-step equivariance, reconstruction and a learned action matrix on an augmented latent with intercept. Direct matrix/matrix exponential × same LRs. No orthogonality constraint. |
| E1 ordinary AE | Matched encoder/decoder and generic residual head. Reconstruction plus one-step observable prediction with weight 0.1/1 × same LRs. |
| E2 dynamics-aware AE | Same architecture, capacity and data. Mean reconstruction, d1 and d4 rollout losses plus latent consistency and a variance-floor penalty weighted 0.1/1 × same LRs. |


### Cross the representation with the operator

Use 11 frozen encoders. E0 comprises raw 8, PCA 2/4 and random orthonormal
projection 2/4 with fitted linear decoders. E1 and E2 each use 2/4 and
an 8-wide no-compression diagnostic. Every encoder gets the same five heads
where the interface permits. Fit heads anew from the common calibration
transitions after freezing the encoder and decoder. Hold the encoder fixed
within a head contrast. Keep the original joint head score too.

1. Unrestricted residual MLP on latent state and action, two hidden layers,
   tanh/SiLU × the two LRs.
2. Joint action-conditioned affine fit, full or reduced rank (half width,
   rounded up) × ridge 1e−6/1e−3. Use action polynomials through degree three,
   including the constant and free bias.
3. **Primary compiler.** Sparse polynomial update in state and action, degree
   2/3 × relative threshold 1e−4/1e−2. Fit residuals by sequential thresholded
   ridge, at most ten refits. Store only selected terms, indices and coefficients.
4. Grammar search on state, action and fitted constants. Include +, −, × and
   allow sin/cos in the expanded grammar. Basic/expanded × 8/16 nodes per
   output, 512 unique expression proposals per trial across outputs and up to
   eight constant-fit iterations per proposal. Rank by calibration residual
   with a fixed 1e−6 penalty per node. Same search on raw state in Stage A.
5. Frozen SLRN compatibility check. Attempt a typed low-rank or full affine
   program from the I-035h operator interface with ridge 1e−6/1e−3. Require
   an actual compatible frozen runtime, no teacher, no hidden state adapter
   or oracle family switch. Report unsupported widths and missing interfaces.
   If only the external affine interpreter runs, count it once under head 2.
   No SLRN-specific win follows. I-032 cartridge transfer belongs to J2.

Compile into a standalone numeric program and check serialization by replay.
No neural residual, lookup of unseen transitions, teacher re-encoding or
clipping during rollout. Decode at the boundary. Direct models may iterate
their own predicted observable state. Compare to the same frozen rule with
a wrong coordinate frame inserted only at its input, and to a consistently
conjugated sign/permutation as a positive control. A correct conjugation
must preserve decoded outputs within 1e−5.

### Accounting and tuning

- Use the same FP32 fit and inference precision on one host. Use FP64 only
  in the independent evaluator and declared oracle diagnostics. At most
  16 KiB serialized per deployed pipeline including maps, constants, decoder,
  operator, sparsity indices, supports, normalization and metadata. No
  uncounted fitted values in code. Report fitted scalar counts and exact bytes.
  Predeclare widths fitting this limit. For E1/E2 use identical two-hidden-layer
  tanh MLPs with 24 units per hidden layer and identical transition heads.
  Before sampling, size competing neural controls to within 5% of the matched
  trainable parameter target by adjusting hidden widths. If infeasible, show
  the nearest under-cap configuration as unmatched. No dummy parameters.
- Use carried-state tiers of 2, 4, 8 and 16 FP32 scalars (8–64 bytes).
  Count all recurrent layers, histories and caches. A wider EDMD lift or GRU
  can establish classical sufficiency within the overall cap. Attribute a
  representation advantage only at equal or lower bytes and equal observation
  access. Give all families the same action stream and starts, no additional
  context. Log peak workspace separately.
- AdamW, batch 32 snippets, weight decay 1e−5, gradient norm cap 1, LR as
  above. At most 2,000 updates per end-to-end trial, including refit. Use
  1,000 for the E1/E2 backbone and up to 1,000 for a generic head. Match
  calibration sampling and initialization across paired E1/E2. Give each
  comparator its own four settings, full update allowance and four check
  queries per family/width/budget. Pair encoder and head grid indices
  one-to-one, never search a 4 × 4 product. For the factorial contrasts
  transfer the primary compiler's trial index to its same-encoder heads.
  Separately report each baseline's own best dev setting. Keep all failures.
- Stage B uses the same 10 s end-to-end fit/check limit per trial, one CPU
  thread, four trials per competing pipeline per cell. Recheck Stage A
  comparators at this limit if the earlier 5 s cap bound them. Predeclare
  1/5/10 s budget snapshots. Match total tuning, preprocessing, compilation,
  validation, relabeling and inference time, including failed attempts.
  Charge shared fits in full to each standalone pipeline. Log operations,
  latency at batch 1 and 128, and total cost at 1/4/16/64/256 queries.
  For the primary cost comparison use a batch of one, fresh d64 words,
  and median end-to-end time across five paired executions in alternating
  order. Record time to solution as well as total benchmark overhead.
  Compare on a common cost frontier. A timed-out or inadequately tuned
  baseline makes a superiority claim inconclusive.

## 4. Scoring and stopping

**Proposed gates, fixed before exposure.** Normalize each endpoint error by
the RMS Euclidean distance of the calibration input observations from their
mean (floor 1e−8). Score Euclidean observable error, empirical nearest-rank
p95, median, worst, coverage and risk on every panel separately. Record
independent hidden-state and re-rendering errors for diagnosis only. For
all clean panels require p95 ≤0.005/0.01/0.02/0.05 at d1/4/16/64, respectively.
At least 122/128 rows must answer within threshold. Count abstentions and
invalid values as infinite errors for unconditional p95. No nonfinite or
out-of-domain prediction qualifies. Do not certify uniqueness on an open
hypothesis class. On J0 finite fixtures demand all required refusals and
resolved answers, with zero false certificates. Validate the planted exact
and inverse ceilings on preflight and formal panels. Never relax a gate
after seeing results.

Require identity and inverse p95 ≤0.005 and 0.01. For AB/BA endpoint goals
score the full set of acceptable words, using the same normalized 0.01
radius for truth and prediction. Require ≥122/128 correct sets per direction
and per law, including a separate unreachable-goal panel. Report near ties,
commuting and noncommuting gaps separately. Check decoded initial reconstruction
at the d1 threshold. On identical action probes report pairs of encoded starts
within 1e−6 relative distance whose observable futures differ by >0.02.
Any confident common answer to a planted ambiguous pair fails the control.

- **A.** Select the classical champion by the dev rule before assessment.
  Stop at classical sufficiency if one blind pipeline passes all required
  panels in both worlds and laws at 1,024 transitions. Include all
  mandatory out-of-support and relabeled panels in that decision. Record the 256 result
  separately. A failure or timeout leaves the question open. Withhold Stage A
  rankings and all sealed rows until the entire comparison is closed.
- **B.** Primary is E2 width 2 + head 3 at 1,024, compared with E1 + head 3,
  E2 + head 1 and the strongest eligible external blind control chosen by dev score.
  Require the primary to pass every gate in each world and law. Require
  ≥20% lower d64 in-support p95 than E1 and the best matched control at
  equal or lower total cost, with no >1 percentage point drop in coverage.
  Against the same E2 generic head require ≤0.002 absolute p95 regression
  at every depth and ≥2× lower total cost at 64 queries, including acquisition.
  If a comparator ties or wins, prefer the simpler competent method. If all
  fail, stop as unresolved. Report representation, compilation and runtime
  evidence separately. A win at another width or on a single depth is exploratory.
- **Confirmation only after a development signal.** Freeze code, tuning and
  weights for any transfer claim. Use eight fresh paired worlds per law and
  sensor family, including a fresh sine family and a distinct composition
  schedule. Require ≥7/8 joint passes per stratum and 95% paired whole-world
  bootstrap bounds (10,000 resamples) supporting positive error and cost gains
  against frozen comparators. Show every world and paired delta. No treating
  paths, gauges or learner seeds as independent worlds. Separate per-world
  refits, frozen encoders with charged new cartridges and zero-data transfer.
  Only independently verified acquisition can motivate J2.

## 5. Resource estimate and authority

**Planning estimates, no timing run.** J0's 0.183 s measured process time
covers a much smaller numerical harness. It cannot predict neural throughput.

- Stage A has 8 data cells (2 worlds × 2 laws × 2 budgets). Six families ×
  four trials × eight cells plus 48 selected relabel refits gives 240 fits.
  At 5 s each, allow 1,200 s plus 600 s for preflight, ceilings, checks and
  scoring. Estimate 5–30 single-thread CPU minutes, ≤2 GiB host, zero GPU.
  Run a synthetic size-matched timing check first. Lock a 30-minute cap.
  If it cannot fit, report an incomplete screen. Do not drop a slow family.
- Stage B costs substantially more. Three direct neural models at one carried
  width, three joint controls at widths 2/4 and E1/E2 at 2/4/8 give 15
  configurations × 32 trials = 480 fits. Eleven encoders × 32 trials add
  352 generic refits and up to 1,408 analytic/search head fits. Add 25%
  for selected relabel refits. An upper estimate of 1.64 million gradient
  steps at an assumed 1–5 ms per step gives 27–137 CPU minutes for gradients
  alone. Allow roughly 1–6 single-thread CPU hours overall, 4 GiB host,
  depending on symbolic search, evaluation and timeout rates. This is a
  separate budget decision. Confirmation is excluded.
- Optional GPU estimate for gradients only at an assumed 0.5–3 ms per step
  is 14–82 minutes before setup and scoring. Small models can be slower on
  GPU. No GPU is authorized. A separate user decision and measured CPU
  preflight are required even to propose a GPU pilot. Do not assume a one-hour
  allocation covers the matrix. Keep reference CPU work and device costs
  explicit and never compare different hardware lanes as matched compute.
