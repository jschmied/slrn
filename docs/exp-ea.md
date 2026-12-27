# E-A · Matched classical executors for autonomous routing

Registration on ea4e839, I-027. No results or model selection in this commit.

## Question and scope

[Measured, I-023](results/exp23-long-grid-2026-12-26/README.md) Scalar-B
passed the D4 identity-transfer gate in four grid seeds and eight further
seeds. Scalar-A passed two of twelve. Independent fresh-topology replay
covered four selected checkpoints. It did not cover all seeds.
[Measured, I-021/I-022](e1a-3.md) The old GRU and attention floor lacked
the new supervision. Exp 1 replayed SO4 fits. I-024 motivates the common
slot control and I-025 the first-hit latch. CLOSED.md's mixed I-009/I-010
and closed I-020 do not settle this comparison. R-002 and R-004 are the
targets. S-003, S-007, S-008, S-011, S-016 and S-017 supply context only.

[Speculation] Another executor may learn this algorithm when given the
same factorized interface. A classical B pass falsifies the necessity of
SO4x3 for the I-023 gate. Failure of all four bounds these implementations
under a shared recipe. It cannot prove necessity. No claim about learned
memory selection, an unrestricted Transformer, speed or language follows.

## Original scalar-matched tier

Use the original long grid, hard slots for training and primary inference,
M8b on the same weights for transfer. Replace only the executor and adapt
the width of its readouts. Keep scalar TokenScale, straight-through hard
op and successor selection, hard slot forward with scale-8 soft gradient,
cosine answer head, linear branch and linear HALT on [bit,new state].
No graph index, length, clock, label, gold route or future record as input.
Outside the core only the current copied key travels between hops.

Total trainable counts include all heads, learned initial states and
embeddings. Require within 5% of scalar SO4 (D4 283, S3 219) before any
fit. No padding. The S3 settings accommodate the smaller reference.
Widths, computation, state capacity and architectural priors differ.

| Executor | D4 | S3 |
| --- | --- | --- |
| GRUCell on selected one-hot | h5, biases, 294 | h5, bias-free, 220 |
| LSTMCell on selected one-hot | h4, biases, 283 | h4, bias-free, learned h0/c0, 215 |
| Two independent Transformer layers | d4, FF4, 283 | d3, FF8, 225 |
| Universal Transformer with ACT | d5, FF7, 285 | d4, FF10, 220 |

Initial h is the first unit coordinate, c zero. Carry both for LSTM and
expose h to heads. Attention variants are recurrent executors. Each hop
attends over two tokens, previous h and a bias-free projection of the
selected op. Read the updated first token. Single head, bias-free QKV/O,
pre-LayerNorm without affine parameters, residual attention and residual
two-linear GELU FFN, no dropout. Reuse the executor at every graph hop.
Universal uses one shared layer for up to four internal refinements.
Each token accumulates sigmoid mass from a learned affine projection of
its updated vector. At cumulative mass ≥0.99 or refinement four assign
the remainder. Freeze completed tokens, return the weighted sum and
report internal update counts. Charge all four dense rounds. ACT is
internal and independent of graph STOP. No extra training loss.

## Registration amendment before training · width12

Keep the original 40 scalar-matched cells unchanged. Add 40 disjoint
receipt directories with the same law, seed, executor and regime order.
The new tier matches the 12 exposed state coordinates of I-023 SO4x3.
GRU and LSTM use h12, and LSTM also has c12. Both attention executors
use d12, FF24. Preserve the per-law biases, initial state rules, single
attention head, layer counts, ACT, readouts, scaffold and hard first-hit
STOP above. The scalar parameter tolerance applies only to tier scalar.

| width12 trainable parameters | D4 | S3 |
| --- | ---: | ---: |
| GRU | 931 | 759 |
| LSTM | 1,195 | 999 |
| Transformer | 2,539 | 2,487 |
| Universal Transformer with ACT | 1,400 | 1,348 |

[Speculation] Width may limit the scalar-matched tier. A width12 B pass
would refute necessity at that width. It cannot establish parameter
parity or isolate width from parameter count. Report both tiers even
if the first passes. Apply every primary and replication rule within
each tier separately. Never combine winners or seeds across tiers.
Pair A/B initialization within each tier, family, law and seed. Require
identical graph streams and evaluation inputs across both tiers.

## Budget and execution

* Cross four executors with B and A separately for D4 891103–891106 and
  S3 891104. Same initial state dict within executor, law and seed across
  A/B. Check graph order and multiset against I-023. Use the last fit only.
* Use routing_fit.fit unchanged. Each fit gets 12,000 updates with 96
  K12 examples each, half d1 and half d2. Cosine AdamW 0.020 to 0.001,
  no decay, gradient clip 1. A uses answer and ponder only. B uses unit
  op/branch/HALT losses on correct addressed prefixes, plus the same
  answer and ponder loss starting at update 2,401. No teacher forcing.
  Keep unmasked K+2 training rollouts. At inference absorb at the first
  halt_logit ≥0 after the current op. A cap miss fails. Charge dense work.
* Each tier has 40 fits, 480,000 updates and 46,080,000 training examples. Planning
  estimate ~2.2 GB10 hours at the earlier scalar rate of ~200 seconds/fit
  per tier before width, attention and ACT overhead. Combined 80 fits,
  960,000 updates, 92,160,000 examples and ~4.4 hours at that reference
  rate. Project each family in both tiers on a separate
  dev seed 892000 before full execution. Smoke and projection cannot score.
  Log time, parameters, recurrent bytes, model buffers, memory and work.
  Preserve all failures, hashes, traces and checkpoints. No retuning.

## Locked evaluation

Use I-023 confirm panels. Independently replay the same final weights on
novel graphs from the same generator at seed + 900000 (the replay
convention in I-023). This is a new draw, without a guarantee of
graph non-isomorphism. The original novel IDs shift familiar IDs by 512
on paired graphs. Never count them as independent structural evidence.

Joint requires correct answer, entire route and exact STOP together.
For each fixed executor, regime and seed pool ordinary novel slot panels
over eligible K within each depth only. Require ≥95% separately at d1–8,
i.e. 274/288 each at d1–4, 183/192 at d5–6 and 92/96 at d7–8.
A primary pass requires ≥3/4 D4 seeds for the same executor and regime.
Report fresh-graph passes separately and require ≥3/4 **same seeds**
passing both suites to call the result replicated across graph draws.
List every B and A result. No mixing arms, depths, seeds or stores.
S3 is descriptive. Also show per-K panels, strict twin pairs at d2/d3
(both answers and both joint), route, answer, STOP and misses. These
diagnostics and M8b cannot rescue a primary failure. No interim promotions
or verdicts from partial receipts.

## Runbook

Use the SLRN Python 3.12 environment. Set ROOT to a fresh persistent
directory outside the checkout. Use separate roots for smoke and real
runs. Keep stdout and stderr logs outside the runner's cell directory.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m slrn.ea_run project --device cuda
python -m slrn.ea_run full "$ROOT" --device cuda --resume
python -m slrn.ea_run verify "$ROOT" --device cuda
```

The full command also verifies. Standalone verify recounts saved decisions.
For a CPU smoke use full with --smoke and a different root. Use --index
0–39 for scalar and 40–79 for width12 to run or resume a single cell. Retain interrupted cells
outside the active root before restarting them. No overwrites.
