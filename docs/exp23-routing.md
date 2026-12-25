# Exp 2+3 · Autonomous routing with three learned decisions

Base `f56d0de`. The branch stands alone. Exp 1 is the frozen E1 reference
at `76beb8d`. Its four fitted controllers often stop at the root and also
fail when given correct routes and timing. It did not identify specific
learned channels as group operations.

Hypothesis: explicitly selecting a token, composing its action, and copying
one existing successor can generalize from depth 1–2. Test whether local
supervision or progressive rollout helps. Reject a family at pilot budget
if either seed misses the strict intervention threshold. Diagnose which
substitutions help and retain all failures. An improved strict answer alone
does not demonstrate correct traversal. A capability claim also requires
fresh seeds, unseen identities, depth 4–8 and a measured capability, memory
or compute advantage over explicit traversal and slots. This pilot alone
cannot establish that advantage.

## GB10 runbook

Use the SLRN Python 3.12 environment with torch 2.15.0 on one assigned
device. Use a new output directory outside the checkout. The runner is
serial. Keep the final weights and all machine-readable outputs, including
unsuccessful runs. Budget before confirmation is 46 graph fits, 79,000
updates in all, plus four 1,250-update standalone word fits. Each newly
promoted combination adds three graph fits. GPU time is unmeasured.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(mktemp -d "${TMPDIR:-/tmp}/slrn-exp23.XXXXXXXX")
echo "$root"
python -m pytest -q -p no:cacheprovider tests/test_routing.py tests/test_e1*.py tests/test_m8b.py
python -m slrn.routing_run pilot "$root" --device cuda --list
python -m slrn.routing_run pilot "$root" --device cuda --index 0
python -m slrn.routing_run pilot "$root" --device cuda --resume
python -m slrn.routing_run select "$root" --device cuda > "$root/selection.json"
python -m slrn.routing_run long "$root" --device cuda
python -m slrn.routing_run isolated "$root" --device cuda
python -m slrn.routing_run schedule "$root" --device cuda
python -m slrn.routing_run confirm "$root" --device cuda
python -m slrn.routing_audit "$root" --device cuda > "$root/audit.json"
```

Record stdout and stderr. The first pilot is a real cell to estimate cost.
Use `--index N` to schedule one zero-based cell. `--resume` verifies completed
directories and skips them. It will refuse a partial directory. Preserve it
separately before retrying. Audit in the same environment. Return the
selection, audit, printed digests, reports and plans first. Keep the NPZ
files, trace logs and checkpoints available for replay. To test locally use
a separate directory, replace `--device cuda` with `--smoke` throughout and
omit the single-index warm start. Smoke uses six updates of eight examples,
K=8 evaluation, shortened word training and no promotion.

## Cells and comparisons

* **pilot** runs 18 all-learned fits. Seeds 891101/2, D4, three families
  × three regimes, 1,250 updates of 96 examples, half d1 and half d2.
  Cycle K=8,12,16. Pair init within family and graph order within seed.
  Shared cosine AdamW rate 0.020 to 0.001, no weight decay, clip 1.
  Report these as pilot-budget results.
* **select** checks all 18 receipts, including init and stream pairing.
  Use the last checkpoint. The promotion metric is both answers correct
  for each middle3 pair, autonomous hard slot, familiar identities,
  pooled over K. Require ≥95% separately on **both** seeds (≥183/192
  per seed). Also report pair_route and pair_joint. Exclude substituted,
  single-head, schedule, transfer and long controls from promotion.
* **long** compares the best A and best B/C combination using a separate
  validation namespace 715, pooled strict pair hits across both seeds
  and all K. Break ties lexicographically by family then regime. Use
  seed 891101, K=12 and 12,000 updates on each side. The two sides
  may have different families. Report which ones were selected.
* **isolated** runs 18 privileged controls. Learn one local head under
  its own loss with the other two supplied and analytic execution.
* **schedule** fixes MLP and recipe A. For each seed run d1 then d2 vs
  permuting exactly the same 1,250 single-depth batches. Separately test
  privileged word pretraining with the #124 sampler and SO4×3 model
  vs shuffling those same word batches. Use 125 cycles of lengths 1–4
  then 150 cycles of 8/12/16/24/32, 192 examples, same optimizer clock.
  Check endpoint hits on 192 random words per length. Map token and
  decoder slots back to canonical IDs, then run mixed graph training.
  D4 operations 0 and 4 retain fresh parameters. The outside_alphabet
  field gives hits and total on paths containing either. This transfer
  sees long compositions and extra data. Keep it separate from d1–2-only
  training. The shorter standalone endpoint probes can contain seen words.
* **confirm** runs only promoted combinations on D4 seed 891103 and
  S3 seeds 891104/5, familiar and disjoint identities. Matched graphs
  cover d1–4/6/8 for K=8/12/16 and include fork2 and middle3. Empty
  promotion implies zero confirmation cells. No adaptive extra trials.

## What changes in each cell

The same cell reads two successors, op bits and HALT from immutable records.
An op head selects a discrete transition from a learned table of three
4D skew-exponential rotations per token. A branch head sees the updated
12D state and copies one of the two successor vectors. The payload stays
outside that state. The STOP head sees the retrieved HALT scalar and the
updated state. It has no length, clock, identity, oracle pointer or label.
Scalar uses per-token scales and biases plus linear binary heads. MLP uses
32 hidden GELU units, cosine uses learned prototypes. The semantic op
score for answer-only can penalize a permutation compensated by the table.

Training uses hard forward choices with soft straight-through gradients
(slot softmax scale 8). Regime A has only the E1 final-answer stopping
objective and 0.001 ponder cost. B and C are privileged. Use unit-weight
local op, branch and halt losses on correct addressed prefixes, ignoring
post-terminal padding and allowing unmasked continuations past bad early
stops. Add the answer objective after 20% of training. B always uses its
own decisions. C initially supplies token, branch and stopping choices,
then linearly reduces teacher probability from 1 to 0 between 20% and 80%.
The last fifth runs autonomously. Teacher choices are sampled per item
and step. Inference always excludes teacher inputs.

The default arm uses hard slot lookup. Evaluate the same checkpoint on
streaming dual M8b at K slots, threshold 0.999 and no eviction. This
measures transfer, with no separate M8b fit. For paired tests cross all
eight exact-head subsets on the learned table and decoder. Exact op uses
the retrieved bits, exact branch tracks parity of **retrieved** ops in
an isolated register and exact halt thresholds the read bit. The analytic
ceiling also replaces the table and decoder using the dihedral action
diag(R F^b, (-1)^b, 1) in each lane. Gold execution probes the learned
table and decoder directly on true tokens. Explicit indexed traversal
checks the reference. These diagnostics are privileged.

## Reading the reports

Each panel records counts including errors from unvisited steps. The first
STOP logit ≥0 selects the answer and state. A miss falls back to K+2 and
fails stop accuracy. The unmasked trace continues for drift analysis.
The Exp 5 hook is `model.halt_head(halt_read[B,1], h_new[B,12]) -> [B]`.
Trace fields raw_h, raw_logits and raw_halt_logits have shapes [B,T,12],
[B,T,C] and [B,T]. Score joint as correct answer, route and exact STOP.

Read by_hop[0] and [1] separately for root and middle. branch/branch_n
counts outgoing choices on continuing correct prefixes. gate/gate_n also
probes unused gates on those stopping early. op, halt and prefix_answer
use prefix_n. Zero denominators are unavailable. Confusion rows are true
tokens, column zero is ties and later columns are predicted IDs + 1.
The audit reports [strict hits, rescues, losses] vs base for each view.
Retain denominators and show the effect of replacing each head, including
interactions. Failure even after all three substitutions implicates the
remaining learned execution/readout path or an incorrect retrieved payload.

The ledger reports FP32 module and state bytes, idealized search/read
FLOPs and separate dense operations. Timings include dense K+2 rollout
and instrumentation, with synchronization and no latency claim. Audit
keys and full traces consume extra memory. These are partial operation
counts, excluding matrix exponentiation, nonlinearities and workspace.
Use Exp 4 for the complete store comparison. Slots already have a byte
and lookup advantage in this immutable regime. Whether mutable in-place
updates change that result remains open. No mutable runs are included.
