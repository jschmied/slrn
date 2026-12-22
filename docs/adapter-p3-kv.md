# Stage 1 · What does the ridge matrix buy over explicit memory?

Compare three readers at 16 facts per history. Use the same frozen
addresses, centered contextual values, direct-fit projection and H2
scalar for each head. Change only the read and the shared query.
This is a development diagnostic. Keep test and confirmation sealed.

## Starting point

Pin the [sensitivity panel](adapter-h2-sensitivity.md) from `5917f07`
by report SHA-256
`97c286ca488e5821acf4cb52d85bb054e68bae89b52ed3cad00140f33ac14926`
and check the full parent chain. GADD, GDELTA and COMMON got these
full-vocabulary counts out of 4096 on original histories.

| Read | GADD | GDELTA | COMMON |
| --- | ---: | ---: | ---: |
| DD, known slot | 2151 | 2078 | 2544 |
| TDR, ridge with direct-fit W and H2 scale | 1976 | 1902 | 2390 |
| TDRM, ridge with matched additive norm | 2046 | 1987 | 2449 |

TDRM retained 92.47%, 92.30% and 93.63% of the particular DD hits.
P3 uses **TDR** to hold scale fixed. As λ fell from 1/64 to 1/256,
median worst-direction relative read gains rose from 7.31, 7.48 and
7.00 to 10.54, 10.89 and 10.19. Measure actual changes in predictions.

All 512 archived Gram matrices have full row rank. At zero penalty,
q equal to key i yields coefficient vector eᵢ. The largest observed
FP64 coefficient error using actual queries was below 8.6e−7 in L2.
That closes the analytic endpoint. Near ties can still move a top ID.
On these keys, hard dot chose the right slot 4096 times with minimum
winning margin 0.09076. Finite softmax needs its own evaluation.

## Memory and reads

Count persistent FP32 payload per history per reader. The common cap
is 65536 bytes. Fixed model parameters, temporary write and read
workspace, other experimental conditions and audit files are separate.
Report peak device memory too. This experiment makes no streaming claim.

- **T** stores one 128 × 128 matrix, 64 KiB. Use the same FP64 dual
  solve at λ = 1/256 and FP32 state and query as TDR. Check every
  read against an independent feature-axis solve at relative Frobenius
  tolerance 1e−5.
- **Hard** stores 16 pairs of 128-wide keys and values, 16 KiB.
  Return U[argmax(q Cᵀ)] with first slot winning a tie.
- **Soft** uses the same 16 KiB. Return softmax(β q Cᵀ) U. Choose
  one global β by 40 bisections on [0, 256] for mean winning mass
  0.99 over the 512 original calibration questions. Use 256 and flag
  saturation if unreachable. Archive calibration dots and attained
  mass. No answer labels or dev tuning enter this rule.

## Shared perturbations and controls

Use clean q unchanged. For the other two modes normalize q and rotate
by θ toward a unit tangent v using cos(θ) q + sin(θ) v. Project the
direction off q before normalizing. Draw one isotropic Gaussian vector
per query on CPU with seed 83 for θ = 0.10 radians. For θ = 0.40 use
the second-ranked clean key by stable descending dot order. The latter
is a targeted stress case chosen with knowledge of development margins.
It does not estimate naturally occurring noise. A single random draw
per query cannot characterize variability across noise seeds.

Generate the three query tensors once. For all heads and conditions
use the recipient query, even when swapping the whole memory with the
adjacent donor. Search donor keys and read donor values together.
For wrong assignments re-encode values. For row only replace the
edited row alone. For full edit re-encode the entire history and
require identical preceding rows. Both edit scores use the edited
target. Check clean hard against DD for aligned original, wrong and
edited conditions when all slots match. The DD shuffle uses the known
slot and serves only as a replay check.

Recount full vocabulary and the 512-answer list independently. Keep
the [edit partitions](adapter-h2-interference.md), strict edits,
wrong-assignment binding, donor effects, NLL and top-1. Retain the
512 changed edit targets, 1774 earlier, 1810 later and 4088 changed
assignment targets. For each reader compare original predictions under
each perturbation with clean, splitting flips into losses, gains and
changes between misses. Pair these indicators between readers. Also
compare edits on common initial hits, reporting null intervals if a
resampled denominator vanishes. Use 10000 shared bootstrap draws of
256 adjacent history pairs, seed 65, with 2.5 and 97.5 percentiles.
Treat intervals as descriptive on previously inspected data.

## Budget and invocation

Allow 3–6 minutes on one idle GB10. Estimate 59.5 s for planning and
cache, 157 × 0.39 s for scoring and 65–200 s for checks, recount and
I/O. Keep the 900 s wall guard. The 120 new list tensors take 480 MiB
before compression plus about 25 MiB of scores and address evidence.
Enforce less than 600 MiB across the 25 hashed artifacts. Use a fresh
output directory in the same pinned offline environment. Retain logs.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.p3_kv --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --h2-ridge "$RUN2/h2-ridge" \
  --h2-assignment "$RUN2/h2-assignment" \
  --h2-interference "$RUN2/h2-interference" \
  --h2-sensitivity "$RUN2/h2-sensitivity" \
  --out "$RUN2/p3-kv" >"$RUN2/p3-kv.out" 2>"$RUN2/p3-kv.log"
```

## Verification

1. Require worker and command exit 0, `stop_for_review`, matching
   plan, completed, source and report hashes, no interruption and
   true `diagnostic_only`, `baseline_verified` and `frozen`. Expect zero
   updates and training passes. Keep the 64 calibration and 512 dev
   histories separate.
2. Before temperature and perturbations, replay off plus per head four
   DD, five TDR and one T reset, 31 scores and 240 field digests
   including inputs and reads. Then score eight new cells per head
   with five conditions each plus six KV resets. Expect 157 passes
   and 276 replay digests. Check reset scores against off.
3. Check every SHA-256 and history index. In `address.npz` inspect
   runner-up indices, rotations, calibration dots and both own and
   donor slots and weights. Each new cell stores six fields per
   condition. Only list logits are packed. Require zero low 16 bits
   on float32 input and exact round trip to BF16 bits. Expand with
   `(x.astype(np.uint32) << 16).view(np.float32)`. Load with
   `allow_pickle=False`.
4. Call `slrn.adapter.p3_kv.metrics.recount(shared, baseline, new)`
   per head with direct-panel dev, the parent's TDR archive and the
   eight packed archives keyed by reader-mode. Compare every result
   and the clean T cell against the parent. Stop for review.

## Proposed load study · plan only

**Question.** At which history sizes, if any, does T improve full
top-1 within the same persistent cap? Predeclare 16, 32, 64, 96 and
128 facts per history. Run 128 fresh development histories (64 donor
pairs) at each size, eight queries each. Freeze P3 projections, β,
λ, perturbation rules and edit conditions. No sweep or model fitting.

**Construction.** Use a separate deterministic development generator.
The current sampler needs N/2 distinct relation words from 16 and the
assignment permutation assumes N = 16. For each history draw N distinct
name components from the 400 development combinations, pairing them
into N/2 two-part names. Form N/4 rectangles of two names × two
different relation words. Shuffle the 16-word deck once per eight
rectangles and cycle through independently shuffled decks. Never
repeat a name across rectangles. Shuffle all facts. Report relation
multiplicity and same-relation foil counts as load increases. A
within-load comparison shares that difficulty across all readers.

Keep the same token template, 512-position gap, isolated addressing,
causal value write and query-only readout. Check token boundaries,
lengths and position limits before running any load. Sample the 512
labels with replacement. Choose two query positions per quartile,
shuffle and rotate the edit quartile with history index. Force a
different edited label. Use a seeded length-N derangement for wrong
assignments and report label collisions. Pin all seeds and histories
before scoring. Keep donor pairs within load and derive directed noise
from the full key set before any eviction.

**Cap controls.** All FP32 KV records fit through 64. Above 64,
compare last-64 FIFO and a deterministic seeded uniform reservoir of
64. Apply identical retained positions across edits. Report retained
and evicted queries separately. Add uncapped all-row FP32 KV as a
diagnostic (96 or 128 KiB). Also compare all-row BF16 KV at every
load, converting back to FP32 for dots and reads. That baseline fits
128 rows in 64 KiB and tests whether an apparent win depends on FP32
eviction. Run hard and soft for each KV policy. Use packed rows in
fixed order, with no persistent per-row index or label. Report write
workspace, latency and any extra persistent metadata explicitly.
Ridge uses a batch solve over all rows. Its fixed final size alone
cannot establish streaming feasibility.

**Decision.** For COMMON clean full top-1, require a positive lower
bound against every capped comparator at a load, using paired donor
resampling with multiplicity adjustment across loads and comparators.
Predeclare one-sided Bonferroni bounds at family level 5% over 24
comparisons (3 × 4 + 2 × 6), with 100000 draws. Otherwise report
inconclusive or worse. Show other heads, uncapped gap, address margins,
binding, edit damage, noise and list scores as diagnostics. A win
limited to overflow against FIFO alone is evidence about eviction.
One pilot cannot establish a universal crossover.

**Cost estimate.** One idle GB10, roughly 10–25 minutes total, pending
a longest-history memory preflight. There are 33 reader/load combinations
(3 × 5 + 2 × 9 including uncapped). Three heads × three query modes ×
five conditions gives 1485 quarter-size scores, about 145 s at linear
throughput. Scaling a 25 s dev cache by 21/4 to 121/4 for linear to
quadratic length cost suggests 131–756 s. Allow about 160 s for data
and 150–400 s for controls, I/O and checks. Shard by load. Full packed
list arrays alone would require about 2.9 GiB across loads, so price
storage separately before execution. No load-study code or runs here.
