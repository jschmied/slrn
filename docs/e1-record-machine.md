# E1a · Autonomous record traversal

Exploratory design on SLRN `eed43bb`. Test whether a recurrent core can
choose a sequence of reads, transform a latent state and decide to stop
from the final answer alone. Records are immutable. Autonomous writing
and register reuse belong to E1b. This screen cannot establish the full
milestone. Keep failures. Replicate any promising comparison independently
on fresh seeds under a separate registration before making a claim.

## Task

Each row holds a key, two ordered successor keys, an operation and a
HALT bit. Query with the start key alone. Start g at identity. Apply the
current operation on the left, then return g if HALT, else take successor
0 for a rotation and 1 for a reflection. Use D4 first, then S3 as the
triangle group, code 2r+b with action x ↦ r + (−1)ᵇx mod n. Branching
requires only parity. To probe dependence on the selected edge, swap
only the second record's successors in paired three-step graphs with
different terminal answers. Score both correct. Passing these pairs
alone still allows shortcuts.

Plant a random path in shuffled rows with distinct outgoing edges and
random distractors. Training paths visit distinct rows, though unused
edges can form cycles. For every example an independent indexed interpreter
composes vertex permutations and checks the planted path, length and
answer. A model sees 48-D random unit key vectors, two such successors,
eight op bits and HALT. It gets no row IDs, trace, length or intermediate
targets. Draw unique identities per graph from a fixed 512-key pool.
Pair familiar and disjoint 512-key tests on the same graphs.

Train uniformly over 1–8 steps, cycling K=8,12,16 records. Exclude
executed branch prefix 0101. Each identity condition has 14 ordinary
panels (K=8,16,32,64 crossed with depths 4,8,16,32,64 where depth≤K)
and four at K=16. These are the paired fork, held-out 0101 at depth 8
and cycles at depths 8 and 17. In cycles, the third read revisits the
start and must take the opposite edge. Compare capacity at fixed depth
and depth at fixed K. K=64 exceeds the linear bank's address dimension.

## Models and measurement

* The core loads a 48×129 matrix as a sum of key–payload outer products.
  A normalized query reads it linearly. A shared MLP selects a mixture
  of eight learned action codes from read features and the previous
  12-D state. Mix angles before the ordered Givens rotations in SO4×3
  or SO3×4. Alternatively use two successive rank-one delta updates per
  3×1 lane or a GRU cell. The updated state and controller features
  determine STOP and a continuous gate between the two retrieved
  successor vectors. Only state feeds the classifier. This gives the
  core a successor-copy bias and exposes it to interference.
* Compare a three-layer full set Transformer with query token and an
  adaptive shared Transformer loop with cached keys and values, four
  attention heads, residual query state and FFN. Both use width 48.
  There are no position cues. The loop can mix arbitrary records.
* Unroll all recurrent models for T=K+2, independent of actual length.
  Train expected final-label cross-entropy under conditional sigmoid
  halting with remaining mass at T, plus 0.001 per expected step.
  Initial STOP bias is −2.2. At inference take the first hazard ≥0.5,
  else use T and flag a miss. Charge every dense step, including those
  after the logical exit. The fixed Transformer predicts once.
* Report strict autonomous accuracy (ties miss), STOP error, cap misses,
  post-start routing, per-step and whole-route accuracy, and joint exact
  route, STOP and answer. Missing reads count wrong. Score dot products
  against keys or mean attention over heads. The latter is a proxy.
  Fixed-depth routing and STOP are undefined. The first core address
  is supplied. Inspect its later reads separately.
* Diagnose execution at true time on the autonomous trace, then with
  true keys through the linear bank and with exact indexed values
  (one-hot attention for Loop). Also score these interventions with
  learned stopping, repeating the last row after HALT. These diagnostic
  paths never train or count as autonomous capability.

## Running and cost

From the repository root in the project environment, use a fresh output
path outside the checkout for each invocation.

```sh
python -m pytest -q tests/test_e1.py
python -m slrn.e1_run smoke /tmp/e1-small --arm SO4x3 --law S3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m slrn.e1_run probe /tmp/e1-cost --arm SO4x3 --law D4 --device cuda
python -m slrn.e1_run explore /tmp/e1-fit --arm SO4x3 --law D4 --device cuda --seed 841301
```

Arms are SO4x3, SO3x4, DeltaProduct, GRU, Transformer and Loop. Probe
each first on an idle device. Seed 841201 uses one warm and two measured
K cycles plus a monitor and one panel per test K for projection. Budget
a few GB10 minutes per arm and review overruns before scaling. Smoke
841101 uses tiny batches. Neither supplies capability evidence.

For each law pair all arms on seeds 841301 and 841302. Use 600 AdamW
updates of 96 examples, lr 0.001, weight decay 0.01, gradient clip 1.
Log first observed ≥90% on a fixed independent 288-example ID set
at initialization and every 5,760 examples. Null means never reached.
No early selection. Preserve each attempt, report hash, plan, training
digest, checkpoints, progress, all 36 panels (96 items each) and costs.

For each fit, `report.json` includes the signed ID accuracy slope
(`id_slope_pp_per_check`) over the final three checks at 46,080,
51,840 and 57,600 training examples. With equal spacing, least squares
gives half the endpoint change in percentage points per 5,760 examples.
Flag `plateau` only if the absolute slope is ≤1 point per check and
the three-check range (`id_span_pp`) is ≤3 points, guarding against
a transient swing. Smoke and probe have two checks and return null.
These exploratory cutoffs describe short-run stability. A flat trace
cannot establish a capability ceiling. Report the signed trend for
each arm and seed, especially if controls are still improving. Never
change the schedule or select a checkpoint based on this flag.

The runner checks ±5% trainable parameters and ±10% dense FLOPs against
SO4x3 for each K, including backward for training sizes. Count CPU math
attention and matrix contractions with PyTorch FlopCounterMode at two
FLOPs per MAC. Exclusions include elementwise work, trigonometry, norms,
softmax, optimizer and diagnostics. Report synchronized forward seconds
and training wall separately. This approximates compute matching.
Different kernels, overheads and unoptimized controls limit inference.
No automatic promotion, replication or adapter run.
