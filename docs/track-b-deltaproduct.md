# Track B · DeltaProduct on the D4 and S3 lane streams

Draft B for review on SLRN `eed43bbeaa15d193a1cc764bd76b918b67b24348`.
No fitting or probe results. The [lanes](track-b-lanes.md) outcomes
are known. This is a paired comparison on those same words and seeds.
It cannot provide fresh held-out replication.

## Forecasts before any fit

For each of the two seeds per task I predict the following absolute
passes through length 256. Group and cyclic predictions are independent
of whether the comparison qualifies. My primary prediction is that DP2
will retain S3 on both seeds and miss D4 retention on at least one,
so cross-task retention will fail. I expect more strict pair hits for
DP2 than DP1 at 256 on both groups in each seed. I predict fewer D4 strict pair hits for DP2-small
than DP2 at 256 on each seed. A learned contraction can accumulate over
long words even with signed factors. All these forecasts are falsifiable
and none changes a gate.

| Arm | D4 | Z8 | S3 | Z6 |
| --- | --- | --- | --- | --- |
| DP2 | Miss | Pass | Pass | Pass |
| DP1 | Miss | Miss | Miss | Miss |
| DP2-small | Miss | Pass | Pass | Pass |
| SO4x3 | Pass | Pass | Pass | Pass |
| Q | Miss | Pass | Miss | Pass on 837300 only |
| C | Miss | Pass | Miss | Pass |

## Scope and source

**End-to-end, single-layer recurrence baseline.** Learn the entire
mapping from opaque IDs through signed DeltaProduct updates, including
the affine writes and terminal query, to class logits. There is no SLRN
rotation inside a DP arm and no C4 transplant. The only external source
is Siems et al., [DeltaProduct, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1ea2520fbf9cd1600b287dde67e0a3c-Paper-Conference.pdf),
§2 Eq. 2 and §4 Eq. 3. Implement directly from the mathematics without
consulting external code, supplements containing code or checkpoints.

The task adapter, widths, starts, optimizer and endpoint are choices
for this screen. The paper's permutation experiments (Appendix C.1)
used 12 heads of dimension 32 and length-128 training. Here we retain
the lane curriculum and final-only labels. Limit conclusions to these
small models and this recipe. No paper reproduction, C3/C4 transfer,
capacity, throughput or architecture-wide ranking follows.

## Model to implement

Let m be the number of independent heads, n the key dimension, d the
value dimension and f the factor count per head. The tuple (m,n,d,f)
is (2,3,2,2) for primary DP2, (2,3,2,1) for DP1 and (1,3,4,2) for
DP2-small. All carry 12 FP32 scalars. DP1 deletes just the second
factor from each primary head. DP2-small brackets the total parameter
budget below SO4x3 while keeping two steps and the same read width.
It also changes how many independent transitions act, so it is a
descriptive budget check.

Each head has its own n × d matrix H. Let x be the current token's
six-way one-hot vector. Use separate bias-free maps for every head
and factor. In chronological order, for j = 1,…,f compute

```text
k = unit(SiLU(W_j x))       v = V_j x       β = 2 sigmoid(U_j x)
r = β (v − Hᵀ k)
H ← H + k rᵀ
```

W, V and U have n, d and one row respectively and six columns each.
The second factor reads the first factor's updated state. Its linear
part multiplies on the left and transforms the earlier write too.
For unit k the key-direction eigenvalue is 1−β. All DP arms permit
negative values. The endpoints ±1 are limits for finite real logits.
A product can have complex eigenvalues. No independent forget gate,
clamping, hard reflection, weight sharing across factors or hidden
state normalization.

After the final update each head computes q = unit(SiLU(Q x_last))
with its own n × 6 map and returns Hᵀq. Concatenate the m reads in
head order. Use the lanes bias-free classifier with four times the
linear output and unit weight rows, retaining read magnitude. No
learned embedding, convolution, residual, MLP, additional output
projection, query token, prefix loss or position input. Internal swaps
keep the final token identical across twins. Record any norm at or below
1e−12 before unit normalization as a numerical failure. Reject nonfinite
values. Report sigmoid saturation and all observed β and 1−β by token,
head and factor.

### Starts and pairing

Use fixed H₀ in each two-head arm, [e₁,e₃]/2 in head one and
[e₂,e₃]/2 in head two, with eᵢ standard basis vectors in R³. For the
single head use [e₁,e₃,e₂,0]/√3. Total squared Frobenius norm is one.
These are task-independent nonzero starts. A zero start combined with
zero writes would erase every input.

Reset the CPU generator to base+1 per arm. Draw the lanes linear head
first at width four. Then draw independent standard normal FP64 tensors
of shape (m,3,6) for Q, followed in factor order by (m,3,6) for W and
(m,d,6) for V. Scale Q and W by 1/√3 and V by 0.1/√d. Initialize all
trainable U entries to log(199), giving β=1.99. Cast to FP32 before
training. This starts factors near reflections to preserve information
over many steps. It can slow gate learning. It does not match the lane
identity-centered displacement. Report initial linear RMS displacement,
RMS write norm and read norms. No scale search or special identity ID.
Require identical heads across DP arms, identical Q and first-factor
parameters for DP1/DP2 and identical starts across the two laws of each
arm. Reset optimizer state each fit. Build Q, C and SO4x3 unchanged
from lanes including their own starts. Refit all references.

## Resource ledger

P = 6m[f(n+d+1)+n] + mdK for DP with K=8 or 6. The four projection counts are
key, value, step-size and query scalars. The next column counts the
classifier. There are no learned initial states or extra biases.
At deployment recurrent state excludes immutable parameters, starts,
tables, input IDs, work buffers and batch axes. Report those separately.

| Arm | W / V / U / Q or operator | Head | Total D4 / S3 | State bytes | Update MAC/token | Terminal MAC/word |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DP2 | 72 / 48 / 24 / 36 | 4K | 212 / 204 | 48 | 48 | 12 + 4K |
| DP1 | 36 / 24 / 12 / 36 | 4K | 140 / 132 | 48 | 24 | 12 + 4K |
| DP2-small | 36 / 48 / 12 / 18 | 4K | 146 / 138 | 48 | 48 | 12 + 4K |
| SO4x3 | 108 | 12K | 204 / 180 | 48 | 48 | 12K |
| Q or C | 96 | 16K | 224 / 192 | 64 | 64 | 16K |

DP2 adds 8 or 24 trainable scalars over SO4x3. DP1 saves 72 versus
DP2, so the factor contrast also changes the parameter and compute
budgets. The table uses serial dense block applies for the references
and a dot plus rank-one accumulation for DP. Per DP word of length L
charge 2L·m·f·n·d MACs plus Lmfd subtractions and Lmfd multiplications
for the residual, then mnd read MACs and mdK classifier MACs. Also
charge K output scales and classifier row normalization for all arms.
For DP2, DP1 and DP2-small respectively, the residual work per token
is 8+8, 4+4 and 8+8.
Count both factors as sequential operations.

Use the one-hot structure to gather columns. Dense-equivalent projection
cost per word is 6Lmf(n+d+1) + 6mn MACs, i.e. 144L+36, 72L+36 and
96L+18. Column selection replaces these products. Report actual table
traffic and build time separately. For a cached six-ID build charge
6mf key normalizations, 6m query normalizations, 6mn(f+1) SiLUs,
6mf sigmoids and doublings, with raw V columns. Each unit operation on
p entries costs p squares, p−1 adds, a square root and p divisions
or the measured equivalent. The processed key, value, step and query table occupies
720, 432 or 456 FP32 bytes respectively if fully materialized. Rebuild
with gradients once per training batch. Charge the corresponding
six-token skew exponentials (18 blocks for SO4x3) or normalized rotor
construction for references, plus gathers, dense tables and head work.
Record actual parameter, gradient and optimizer bytes, peak allocation,
forward/backward, clipping and step times, supported FLOPs and omissions.
Measure latency and training cost independently of the serial MAC count.

## Locked streams and fitting

Import the [lanes protocol](track-b-lanes.md) and
[transfer sampler](track-b-d4-s3.md) at the base above. Use exactly
their D4 and S3 arrays, codebooks, item order, quotas, swap sites,
orientations, internal twins and cyclic labels. Retain the trainable
S3 identity. Check independent permutation oracles, disjointness and
the original lane stream digests before scoring. A different generator
with the same distribution is insufficient.
For scored cells require the original sealed lanes manifest.

| Task | CPU fixture | Disposable probe | First | Second |
| --- | ---: | ---: | ---: | ---: |
| D4 / Z8 | 836100 | 836200 | 836300 | 836400 |
| S3 / Z6 | 837100 | 837200 | 837300 | 837400 |

Use offsets 0…6 in lanes order for codebook, model, main, diagnostic,
final, bootstrap and warm. Seal before fitting. Train in serial FP32
with deterministic settings. Use 125 ordered cycles of lengths 1…4,
192 iid words per update, then 150 fresh permutations of 8,12,16,24,32
with 96 shuffled pairs per update. No pair information given to models.
Use all 1,250 updates per fit, 240,000 words and 2,889,600 input tokens.
Keep lanes mean terminal CE, AdamW (0.9,0.999), epsilon 1e−8, zero decay,
global norm clip 1 and LR 0.001 + 0.0095(1+cos(πi/1249)) for i=0…1249.

Diagnostics use 288 pairs plus 288 ordinary words per main length.
Final panels use 2,304 pairs plus 2,304 ordinary words per length,
adding 64,128,256,512 to the main lengths. Retain equal early and
remaining strata at L≥64. Keep 512 as stress only. No replacements,
tuning, pooled seeds, best checkpoint or automatic expansion to new tasks.

## GB10 determinism check before final scoring

Bind each expanded cell to its original lanes `report.json` by SHA-256.
Use these fixed digests for the scoring run and offline verification.

| Task | Seed | Lanes report SHA-256 |
| --- | ---: | --- |
| D4 | 836300 | `cafb81fc2aa67fd58f4dedd32ce13b13c66afde43bf32a2322532cfae1cd34d6` |
| D4 | 836400 | `8b36a9333ad690b301e5d5e68db4d351929413e34ef999e497e8ebe529ca9d18` |
| S3 | 837300 | `3fb679185b356d5e78f2a2dccb1e7ab2da2a79551eb845bad60067fc0f380cd5` |
| S3 | 837400 | `e674cc606afd0c60d80ff2505e54aae202a48b1bd9c4010175aca1f5973325dd` |

After all scheduled fits in an expanded cell, save serial GB10 test
logits before computing any final metrics. Check the original report,
its sealed `plan.json`, task, replicate, seed, full stream manifest and
all six sealed `{arm}-{law}-test.npz` files for SO4x3, Q and C on group
and cyclic laws. Require exactly the nine length keys 8, 12, 16, 24,
32, 64, 128, 256 and 512 in each file. For each key require finite
little-endian FP32 arrays of shape (6912,K) in the original item and
class order. Compare the refit and original logit payloads byte for byte
in C order, including signed zeros. Container metadata is irrelevant
to this comparison. Accuracy agreement and tolerance checks cannot
satisfy it.

Seal the report link and both payload digests per array. Require 54
matches per expanded cell, 216 across four expanded cells. Repeat this
check from the sealed arrays before offline scoring. On missing or
invalid evidence or any difference, preserve the attempt, withhold
final scores for that cell and block the aggregate. Report the affected
seed, arm, law, length and reason before scoring. For comparable arrays
include differing scalar count, first row and class with both FP32 bit
patterns, and maximum absolute difference. Keep the original diagnostic
stop intact. A cell closed before final evaluation has no refit check
and cannot qualify. CPU replay remains diagnostic.

## Decision and reporting

1. Require integrity, finite values and numerical checks first. In each
   cell fit Q and C on both laws. A C group both-correct pair requires
   FP64 count replay and margin review. Require C cyclic paired-item
   and ordinary accuracy each ≥95% at every diagnostic length. Close
   failures before opening final panels. Otherwise finish SO4x3, DP2,
   DP1 and DP2-small on both laws before final scoring, regardless of
   early outcomes. Complete the other cells independently unless they
   share an integrity issue. Require the GB10 determinism check above
   before final scoring. Keep all failures.
2. Count ties as misses. Apply thresholds to integer counts. Through
   256 require ≥99% paired-item and ≥99% ordinary accuracy at every
   final length separately for each law. The group pass also requires
   ≥99% strict both-correct at each of those lengths. Publish raw
   group outcomes even on a cyclic miss. For a qualified primary
   comparison require C, SO4x3 and DP2 cyclic passes and SO4x3 group
   pass. A failed control or reference makes that comparison inconclusive.
3. Primary X and Y are aligned DP2 and SO4x3 group both-correct indicators
   at 256. Report the four joint counts and 100 mean(X−Y) pp. Require
   DP2 group pass and a paired 2.5th percentile **strictly above −1 pp**
   for retention in a qualified cell. Both seeds per task and all four
   cells must retain for cross-task retention. Report inconclusive cells
   distinctly from qualified misses. A miss implies no reverse ranking.
4. Use the lanes default_rng(base+5) stream once in ascending final-length
   order including stress. At each length share a (10000,2304) array of
   uniform replacement indices over whole pairs across contrasts. Report
   linear-interpolated 2.5th and 97.5th percentiles. Flag degeneracy,
   reference-only win fraction and further joint hits that must turn
   into reference-only wins to reach −1 pp (24 at joint ceiling).
   These intervals condition on the trained fits and observed panels.
5. Also give DP2−DP1, DP2-small−SO4x3 and DP2−DP2-small with the
   same paired statistics. Label the cyclic qualification of both
   participants and C separately for each. DP1 cyclic failure can
   obscure a factor interpretation. Neither descriptive arm can rescue
   or veto the primary comparison. Report every arm, length and law,
   denominators, ties, margins, NLL, item, ordinary, strict, ordered
   relation and early vs remaining results as in lanes.

## Diagnostics and verification before any scored use

* Test signed steps, factor order, reset, all six token IDs, nonzero
  writes and a nonzero second-factor action on the first write.
  Independently expand the affine maps in FP64. For earlier (A,B)
  followed by (C,D), use (CA, CB+D). Compare states, terminal logits
  and gradients of all maps and the classifier against the residual
  implementation on short well-conditioned CPU fixtures at rtol=atol=1e−8.
  Test a constant terminal query and zero writes separately. For a
  positive DP2 fixture take the polygon action lifted to SO(3) as in
  lanes. Resolve each rotation into two plane reflections with normals
  half the rotation angle apart in the plane perpendicular to the axis.
  Set β=2 directly in this algebra test only. Use identical fixed
  queries proportional to (1,0,1) and the normalized orbit as head
  rows. Check distinct classes and products on both tasks, with no
  fixture weights reused in training.
* On trained models log affine linear singular values, write norms,
  state and read norms, and minimum answer margins by length. Report
  FP64 word-product contraction and the distance between final twin
  states before the common query, split by swap stratum. Check transfer
  multiplication with composed affine maps, reporting linear and write
  residuals separately. Compare the direct S3 identity to (I,0).
  Use explicit inverse-token words for inverse checks. A transpose is
  generally invalid here. Retain lane diagnostics on references.
* Exercise gate closure, ties, discordances, joint ceilings, strict
  boundary equality and tampered receipts. Require separately reviewed
  matching source and disposable probe pins per task before scoring.
  Follow [lanes timing](track-b-lanes-run.md) for all nine update and
  nine evaluation lengths, batch 192, including table, serial, tree,
  inclusive prefix and isolated terminal costs. For DP build the dense
  affine table for tree and prefix paths, count its construction,
  composition and scratch explicitly and decode the last prefix.
  Per token and head build each (A,B) from t = βk, A = I−tkᵀ and
  B = tvᵀ at n+n²+nd multiplies and n² subtractions. Combine factors
  with f−1 affine compositions. The composed six-token table holds
  6m(n²+nd) floats before queries. Each composition per head costs
  n³+n²d MACs plus nd additions. Count actual combine calls and charge
  n²d MACs and nd adds per head to apply the final map to H₀.
  Require both alternative logits against serial at rtol=atol=1e−3 on
  the first 192 probe words per length. Only serial determines scores.
* Price four initial or twelve expanded fits per cell, up to 48 fits
  across four cells. Full evaluation costs 36 batches per length per
  fit. Add diagnostics, dispatch, staging, CPU and verification time.
  Record unsupported operations and synchronized timings separately.
  Get cost review before screening. Keep pinned sources, environment,
  probes, arrays, starts, weights, traces, logits, scores, timings,
  status and failed attempts sealed outside the checkout. Regenerate
  and recount offline, checking both probes and all four cells.
  Distinguish exact platform verification from diagnostic CPU replay.
