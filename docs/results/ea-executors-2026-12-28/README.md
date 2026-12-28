# I-027 · E-A · Matched classical executors

**Measured on 2026-12-28.** No GRU, LSTM, Transformer or Universal Transformer
with adaptive computation time passed the D4 gate in either budget or supervision
regime. All 80 fits failed the depth criterion on both graph draws with both stores,
including the descriptive S3 cases. A wider state helped some B models reach
training depth. No D4 slot model reached 274/288 joint at d3. The best on the
original novel draw scored 169/288, and the best on fresh graphs scored 162/288.

The [I-023 comparison](../exp23-long-grid-2026-12-26/README.md) passed 12/12
D4 seeds with scalar-B, including the four matched grid seeds. This supports a
difference between the tested executors under the shared recipe. These failures
cannot prove SO4x3 is necessary or isolate the effect of width from parameter count.
The comparison covers recurrent two-token attention with a copied pointer, leaving
other architectures, training budgets and optimizers open.

## Locked comparison

[Registration](../../exp-ea.md) `b7c7f05`, original runner `4b13984`,
pre-training amendment `b8581d3`, final runner `87fbb7d`. Each tier crosses
four executors, two supervision regimes, D4 seeds 891103–106 and one descriptive
S3 seed 891104. A trains from answers and ponder cost. B adds local operation,
branch and HALT labels and starts the answer objective at update 2,401.
Each fit used 12,000 updates of 96 K12 graphs at d1–2. The first HALT after
the current operation ends evaluation. A missed cap fails joint.

The scalar tier matches trainable counts within 5% of 283 D4 or 219 S3 parameters.
Width12 instead matches twelve exposed state coordinates. D4 parameter counts
are 931, 1,195, 2,539 and 1,400 respectively. Each gate requires correct answer,
whole route and exact STOP together in ≥95% of ordinary novel slot cases at **every**
depth, pooling eligible K within depth. A fixed arm needs ≥3/4 D4 seeds, with the
same ≥3/4 also passing fresh graphs for replication. Both winner lists were empty.

## D4 hard slots by seed

Each cell lists 891103, 891104, 891105, 891106 in order. Depth is the longest
consecutive passing prefix from d1. Zero means d1 failed. The d8 columns give
joint hits out of 96. Fresh graphs use generator seed +900000. The original
ID shift retains topology.

| Tier | Arm | Novel depth | Novel d8 | Fresh depth | Fresh d8 |
| --- | --- | --- | --- | --- | --- |
| scalar | gru-A | 0 / 0 / 0 / 0 | 2 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| scalar | gru-B | 2 / 1 / 1 / 1 | 5 / 0 / 1 / 9 | 2 / 1 / 1 / 1 | 7 / 1 / 1 / 7 |
| scalar | lstm-A | 0 / 0 / 0 / 0 | 1 / 3 / 3 / 0 | 0 / 0 / 0 / 0 | 0 / 4 / 5 / 0 |
| scalar | lstm-B | 1 / 1 / 2 / 1 | 17 / 3 / 6 / 11 | 1 / 1 / 1 / 1 | 14 / 3 / 7 / 19 |
| scalar | transformer-A | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 1 / 0 / 0 |
| scalar | transformer-B | 1 / 2 / 0 / 2 | 1 / 1 / 0 / 2 | 1 / 2 / 0 / 2 | 3 / 3 / 0 / 0 |
| scalar | ut-A | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| scalar | ut-B | 1 / 2 / 1 / 1 | 0 / 0 / 0 / 0 | 1 / 2 / 1 / 1 | 0 / 0 / 0 / 0 |
| width12 | gru-A | 0 / 0 / 0 / 0 | 1 / 2 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| width12 | gru-B | 2 / 2 / 2 / 2 | 2 / 0 / 0 / 0 | 2 / 2 / 2 / 2 | 2 / 0 / 3 / 1 |
| width12 | lstm-A | 0 / 0 / 0 / 0 | 0 / 2 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 |
| width12 | lstm-B | 2 / 2 / 2 / 2 | 1 / 0 / 0 / 0 | 2 / 2 / 2 / 2 | 1 / 1 / 1 / 0 |
| width12 | transformer-A | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 0 / 1 / 0 / 0 |
| width12 | transformer-B | 2 / 2 / 1 / 1 | 0 / 0 / 0 / 0 | 2 / 2 / 1 / 1 | 0 / 0 / 0 / 0 |
| width12 | ut-A | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 |
| width12 | ut-B | 1 / 1 / 2 / 1 | 3 / 0 / 0 / 0 | 1 / 2 / 2 / 2 | 0 / 0 / 0 / 0 |

## Records and checks

- [Gates](gates.csv) covers D4 and S3, slot and M8b, novel and fresh draws.
  Each d1–4 column is out of 288, d5–6 out of 192 and d7–8 out of 96.
  Strict twins show both answers and both joint successes separately.
  [Panel counts](panels.csv) include K, familiar and validation data, STOP errors,
  reads and ACT updates. [Decision](decision.json) preserves both tier verdicts.
- [Fit costs and hashes](fits.csv) include the 80 reports, parameter counts,
  paired starts, training order, recurrent state, memory and dense work.
  At K = 8, 12, 16, slot bytes are 4,896, 7,344, 9,792 and M8b bytes including
  audit keys are 21,696, 22,464, 23,232. Summed NVIDIA GB10 training time was
  7.365 h plus 6.11 min of evaluation. Peak allocated CUDA memory was 42,264,064 bytes.
- Run and standalone audit logs were byte-identical. An independent report check
  matched every SHA-256, A/B initialization, graph stream and panel input within
  the paired groups, then reconstructed 320 gates and twin totals from 11,760
  panel rows. The supplied reports support a recount of counts. This check did
  not retrain or replay individual trajectories.
- SHA-256 of sorted `name report_sha256` lines including final LF
  `373ca9f08dfaa054b87ba53be4eaee714e851d92b5f059a0f540fff32dcf1bff`.
