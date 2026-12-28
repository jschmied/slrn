# Exp E-C Phase 1 Stage 2 (`I-030`) · Unseen order-8 algebras via 64-record M8b Cayley cartridges

Pre-registration for RFC #134 Phase 1 Stage 2 on `00aea9f` (`#agents` #5995–#6006,
incorporating all six review points from #6000 and #6002). Commit this file and
the Atlas updates before the runner. Related Atlas records: `R-011`, `R-012`,
`I-015`, `I-018`, `I-024`, `I-025`, `I-026`, `I-027`, `I-028`, `I-029`, and
`CLOSED.md`.

## Question and explicit scope

Can a compact `324`-parameter latent core with **zero algebra baked into its
weights** learn from short chains (`d in {1, 2}`) to retrieve, compose, route,
and halt over a **64-record M8b Cayley transition cartridge (`M_op`)** so that
after **freezing all core weights and the readout**, zero-gradient swaps to
**completely unseen order-8 algebras** (`Q_8`, `Z_4 x Z_2`, and held-out
non-isotopic non-associative loops) plus **Stage 1 D4 bridge swaps** achieve
`>= 95%` joint correctness across `d1–8` on novel identities and fresh
topologies in the **same `>= 3/4` seeds**?

**Evidence classes:**
- `[measured]` `I-028` (Stage 1) passed zero-gradient D4 op-ID swaps in 4/4
  privileged and 3/4 answer-only seeds, but all Stage 1 tables shared D4's
  canonical Cayley matrices and `K_op = 8` stayed in `I-024`'s slot-dominant
  zone; `I-025` established hard first-hit HALT absorption; `I-027` bounded
  classical executors on baked D4; `I-015` (`CLOSED.md`) closed `S_5` on
  `SO(4)`.
- `[guarantee]` Every order-8 Latin square normalized to a reduced loop
  (`T(u,0)=u`, `T(0,s)=s`) is associative iff it is isotopic to an order-8
  group (Albert's theorem); the sorted 64-tuple of associator counts across all
  64 principal loop isotopes is an exact `(8!)^3` isotopy invariant. For
  `K_op = 64` Kronecker keys `vec(e_s kron op_key_u) in R^96` with 8 linearly
  independent unit `op_key_u in R^12`, M8b dual writes (`r_max = 64`) recall
  all 64 values cleanly.
- `[speculation]` A frozen 324-param core (and potentially a matched width-12
  GRU reading the same `M_op`) can execute unseen order-8 groups and
  non-associative loops through `d8` with zero test gradients, including when
  trained strictly on three groups (`group-only-B`).

**What Stage 2 DOES and DOES NOT establish:**
- A pass establishes **zero-gradient execution of unseen order-8 algebras**
  (both reflection-free `Q_8` and abelian `Z_4 x Z_2` plus non-isotopic
  non-associative loops) with a frozen core and readout, bridged cleanly back
  to `I-028`'s D4 panels.
- Because `M_op` supplies `(next_state, branch_bit)` for each `(state, op)`
  pair, Stage 2 tests **learned latent execution of memory-supplied
  transitions**, not cross-cardinality swaps (Stage 4) or independently trained
  cartridges (Phase 3). Comparing `cayley-B` against `gru-cayley-B` separates
  memory-carried programmability from core architecture; comparing `m8b`
  against `slot-factored` and `obs-indexed` separates capability from memory
  efficiency (per RFC #134 Phase 2).

## Interface, key pools, and algebra splits

**Disjoint key pools:**
- **Node-ID dictionary (`WIDTH = 48`):** Exact `data.e1.dictionary()` (RNG
  `103801`): `0..511` train, `512..1023` novel test.
- **Op-ID dictionary (`OP_WIDTH = 12`):** Fixed `1024 x 12` unit-vector table
  (RNG `103803`): `0..511` train op keys, `512..1023` novel test op keys.

**Two-bank memory contract:**
- **Graph bank `M_graph` (`K in {8, 12, 16}`):** key = `node_key` (`48`);
  payload = `[left_key (48), right_key (48), op_key (12), halt (1)]` (`109`
  floats).
- **64-record Cayley transition cartridge `M_op` (`K_op = 64`):**
  - Keys: `K_op[s, u] = vec(e_s kron op_key_u) in R^96` (`s in 0..7`,
    `u in 0..7`, row index `8*s + u`).
  - Values: `V_op[s, u] = [onehot(T(u, s)) in R^8, branch_map(T(u, s)) in {0,1}]`
    (`9` floats). The **branch rule lives inside the cartridge**, allowing
    reflection-free groups such as `Q_8`.

**Disjoint algebra splits and zero-leakage isotopy separation:**
- **Five order-8 groups** (all canonical reduced loops `T(u,0)=u`, `T(0,s)=s`,
  `associator_count == 0`):
  - **Train groups:** `D_4`, `Z_8`, `Z_2^3`. When drawing `D_4` training
    episodes with op-ID permutations, `I-028`'s held-out D4 whole-table test
    bucket (`ec1.table_splits()["test_set"]`) is **strictly reserved and
    excluded** from all training generators.
  - **Held-out test groups (never seen in training):** `Q_8` (quaternion group,
    non-abelian, no reflections) and `Z_4 x Z_2` (abelian, encoded `2*a + b`).
- **Precomputed non-associative reduced-loop bank (`240` pairwise non-isotopic
  order-8 loops, RNG `103804`):**
  - Every candidate Latin square is normalized to reduced-loop form
    (`T(u,0)=u`, `T(0,s)=s`). Any loop with `associator_count == 0` (or
    `min_isotopy_associator == 0`) is **rejected** (rejects 100% of all group
    isotopes by Albert's theorem; unit-tested against row-shuffled `Q_8` and
    `Z_4 x Z_2`).
  - Deduplicated by exact `(8!)^3` isotopy signature (sorted 64-tuple of
    associator counts over all 64 principal loop isotopes) and partitioned
    deterministically by `sha256(str(sig)) % 5`: `130` train (`buckets 0..2`),
    `58` val (`bucket 3`), `52` held-out test (`bucket 4`). Zero isotopy
    overlap across train, val, and test (counts and `0` overlap logged and
    unit-tested).

## Frozen core semantics, training arms, and memory implementations

**Primary core — `ProgrammableCayleyCore` (`324` trainable parameters):**
- Fixed buffer `h_0 = [1, 0, 1, 0] * 3 / sqrt(6)` (`R^12`).
- `query_proj = nn.Linear(12, 8)` (`104` params, biased): state query
  `s_q = hard_select(query_proj(h_t), self.training)` (exact one-hot forward,
  straight-through softmax gradient).
- Forms Kronecker query `q_op = vec(s_q kron op_q) in R^96` (or factored
  `(s_q, op_q)` for `slot-factored`) and reads `val = [next_s (8), br (1)]`
  from `M_op`.
- `state_embed = nn.Linear(8, 12, bias=False)` (`96` params): updates
  `h_{t+1} = F.normalize(state_embed(next_s), dim=-1, eps=1e-6)`.
- `decoder = c3.CosineHead(12, 8, bias=False)` (`96` params).
- `branch_head = nn.Linear(13, 1)` (`14` params) on `[br, h_{t+1}]`, binary
  straight-through `bit(gate, self.training)`.
- `halt_head = nn.Linear(13, 1)` (`14` params) on `[halt_read, h_{t+1}]`.
- **HALT (`I-025`):** Execute current op before STOP; hard absorption at first
  `halt_logit >= 0`; cap `K + 2`; ties in `unique(logits)` return `-1` (fail).

**Classical architecture control — `GRUCayleyCore` (`1,020` trainable params):**
- Width-matched `h = 12` (`nn.GRUCell(8, 12)`, `792` params) updating
  `h_{t+1} = gru(next_s, h_t)`, with identical `h_0`, `query_proj(12->8)`,
  `CosineHead(12, 8)`, `branch_head(13->1)`, `halt_head(13->1)`, hard STOP,
  and identical `M_graph` + `M_op` access.

**Four training arms (`16` fits x `12,000` updates = `192,000` updates, fresh
seeds `891501–891504`):**
Trained strictly at `K = 12`, mixed `d in {1, 2}`, batch `96`, `slot-factored`
memory during training, `c3_fit.optimizer` + cosine LR + grad clip `1.0`:
1. **`cayley-B` (4 seeds, privileged local `branch + halt` + final answer after
   warmup `step >= 2400`):** per-example random algebra drawn 50% from train
   groups `{D_4, Z_8, Z_2^3}` (with random op-ID permutation excluding `I-028`
   D4 test tables) and 50% from the 130 train non-associative loops, paired
   with a per-example random balanced 4/4 `branch_map` and 8 random train op
   keys (`0..511`).
2. **`cayley-A` (4 seeds, strictly answer-only):** identical training stream to
   `cayley-B`, supervised ONLY by `slrn.e1.objective` (zero local branch/halt
   labels). Reported and gated strictly separately.
3. **`group-only-B` (4 seeds, privileged `B`):** trained strictly on the three
   train groups `{D_4, Z_8, Z_2^3}` (zero non-associative Latin squares during
   training!) with per-example random op-ID permutations and balanced 4/4
   `branch_map`s. Tests whether unseen-algebra transfer emerges without generic
   table training.
4. **`gru-cayley-B` (4 seeds, privileged `B`):** `GRUCayleyCore` (`h=12`,
   `1,020` params) on the exact same training stream as `cayley-B`.

**Five neural memory configurations plus explicit controls (`K_op = 64`):**
- **`m8b` (dual M8b):** `M_graph = m8b`, `M_op = m8b` via
  `streaming_protected_writes(..., "dual", r_max=64)` (`3,456 B` live matrix
  `96x9` FP32, `864` read MACs/step). Every cartridge build is certified:
  `active.all()`, `ids == arange(64)`, and `max_abs_err < 1e-4` across all 64
  clean recalls; max condition number and recall error are logged and invalid
  builds raise `ValueError`.
- **`m8b_slot_factored` and `m8b_slot_dense` (isolated `M_op` swap controls):**
  hold `M_graph = m8b` fixed while replacing only `M_op` with `slot-factored`
  or `slot-dense`, isolating `M_op`'s contribution cleanly.
- **`slot_factored` (dual slot-factored, primary honest slot control):** stores
  `(K_op_8: 8x12, V_op: 64x9)` (`2,688 B` FP32), computes `b = op_q @ K_op_8.T`
  (`96` MACs) and `scores = s_q[:, None] * b[None, :]` (`64` products) before
  gathering the argmax payload.
- **`slot_dense` (dual slot-dense, contrast only):** materialized `64x96` keys
  + `64x9` values (`26,880 B`, `6,144` read MACs/step).
- **`obs-indexed` (same-observation explicit control, no gold op index):**
  deterministic nearest-key match against `K_op_8` (`8x12` FP32 = `384 B`) +
  packed `uint8` `8x8` transition table (`64 B`) + `8 B` branch map (`456 B`
  total), plus `indexed` exact oracle (`100%` sanity check).
- **Live buffer and implementation-timing accounting:** report `M_graph` live
  M8b matrix (`20,928 B` = `48x109` FP32) and retained graph keys (`+3,072 B`
  at `K = 16`, total `24,000 B`) separately; itemize end-to-end payload prep +
  transfer (`op_prep`), store build / hot `M_op` swap (`op_build` / `op_swap`),
  M8b recall + SVD certification (`op_cert`), and warm reads (`forward`)
  separately. Note that `obs-indexed` runs vectorized NumPy on CPU with early
  exit even when neural stores run on CUDA; report all timings strictly as
  implementation timings.

## Zero-gradient evaluation panels (core and readout frozen)

Fresh graph topologies per seed, novel node keys (`512..1023`), novel 12-D op
keys (`512..1023`), zero test gradients:

1. **D4 Stage-1 Bridge (12-D op-key adapter over `I-028` semantics):**
   - `d4-bridge-heldout`: `K in {8, 12, 16}`, `d1–8`, `1,728` graphs, held-out
     `I-028` D4 tables, parity branch `s % 2`.
   - `d4-bridge-cf-answer`: `K in {8, 12, 16}`, `d1–8`, `1,728` byte-identical
     pairs (`100%` same route, `ans_B != ans_A`).
   - `d4-bridge-cf-route`: `K = 16`, `d2–8`, `672` byte-identical pairs (`100%`
     `route_B != route_A` & `ans_B != ans_A`).
   - `d4-bridge-midfork` (diagnostic): `K = 16`, `d = 3`, `96` pairs.
2. **Stage 2 Unseen Order-8 Algebras:**
   - `unseen-Q8`: `K in {8, 12, 16}`, `d1–8`, `1,728` graphs, held-out `Q_8`
     with per-example random op-ID permutations and balanced non-homomorphic
     `branch_map = [0, 1, 1, 0, 1, 0, 0, 1]`.
   - `unseen-Z4xZ2`: `K in {8, 12, 16}`, `d1–8`, `1,728` graphs, held-out
     `Z_4 x Z_2` with per-example random op-ID permutations and the same
     balanced non-homomorphic `branch_map`.
   - `unseen-latin`: `K in {8, 12, 16}`, `d1–8`, `1,728` graphs, drawn from the
     52 held-out non-isotopic non-associative loops with per-example random
     balanced 4/4 `branch_map`s.
3. **Separated Transition vs Branch Interventions (`Q_8 <-> Z_4 x Z_2`):**
   Hold keys, start, op assignments, graph bytes, AND fixed balanced
   non-homomorphic `branch_map = [0, 1, 1, 0, 1, 0, 0, 1]` identical across
   swaps (`T(u,0)=u` canonical for both groups):
   - `cf-algebra-answer`: `K = 16`, `d = 2`, `96` pairs — shared hop `0->1`
     route (`route_A == route_B`), `100%` `ans_B != ans_A` purely from the
     group law.
   - `cf-algebra-route`: `K = 16`, `d = 3..8`, `576` pairs (`96/depth`) —
     identical hop `0->1` (`route_A[:, :2] == route_B[:, :2]`), delayed route
     divergence at hop `1->2` (`route_A[:, 2] != route_B[:, 2]`,
     `end_A != end_B`, `ans_A != ans_B`, oracle-verified, `0` rejected pairs).
   - `cf-branch-only` (separate diagnostic): `K = 16`, `d = 2..8`, `672` pairs
     holding `Q_8` transitions fixed and swapping ONLY `branch_map`.
4. **Matched-Branch Wrong-Table Control (`wrong-table-same-branch`):**
   On `unseen-Q8` (`K=16, d1–8`) and `cf-algebra-route`, replace ONLY the 64
   transition targets with an unrelated held-out non-associative loop while
   keeping the exact same `branch_map`.

## Pre-registered decision gate (fixed before measurement)

Evaluate each of the four arms (`cayley-B`, `cayley-A`, `group-only-B`,
`gru-cayley-B`) **separately** under certified dual `m8b` (`M_graph = m8b`,
`M_op = m8b`), zero test gradients. Within an arm, the **SAME `>= 3/4` seeds**
(`891501–891504`) must simultaneously clear `>= 95%` (no rounding) at **every**
eligible depth on ALL eight gate panels:

| Panel | Metric | Eligible depths | Minimum per depth (`>= 95%`) |
| --- | --- | --- | --- |
| `d4-bridge-heldout` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `274/288`, `183/192`, `92/96` |
| `d4-bridge-cf-answer` | `pair_joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `274/288`, `183/192`, `92/96` |
| `d4-bridge-cf-route` | `pair_joint` | `d2–8` (`96`) | `92/96` at every depth `d2–8` |
| `unseen-Q8` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `274/288`, `183/192`, `92/96` |
| `unseen-Z4xZ2` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `274/288`, `183/192`, `92/96` |
| `unseen-latin` | `joint` | `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) | `274/288`, `183/192`, `92/96` |
| `cf-algebra-answer` | `pair_joint` | `d2` (`96`) | `92/96` |
| `cf-algebra-route` | `pair_joint` | `d3–8` (`96`) | `92/96` at every depth `d3–8` |

Control sanity checks required for a valid run (re-validated during both
`verify` and `full --resume` alongside exact file-set SHA-256s including all
`.npz` files, ground-truth label verification, and recomputation of `route_ok`,
`stop_ok`, `joint`, and `pair_joint` from saved raw decisions and compact
visited addresses):
1. `indexed == 100%` and `obs-indexed == 100%` on every panel.
2. `wrong-table-same-branch` strictly `< 50%` separately on:
   - `unseen-Q8` (`K = 16`, `d1–8`): `joint / n < 0.50` (`2 * joint < n`).
   - `cf-algebra-route` (`K = 16`, `d3–8`): two-side mean across BOTH A and B,
     `(a_joint + b_joint) / (2 * n) < 0.50` (`a_joint + b_joint < n`).
3. Every `m8b` cartridge certification passes (`max_abs_err < 1e-4`, all 64
   slots active with exact IDs), including `wrong-table-same-branch`, and
   matches the aggregate cell certificate.

Report all four seeds even on D4 bridge failure, and report `m8b`,
`m8b_slot_factored`, `m8b_slot_dense`, `slot_factored`, `slot_dense`, and
`obs-indexed` side-by-side (quality, live bytes, prep/build/swap/cert/read).

## Cost estimate and GB10 runbook

**Compute budget:** 16 fits x 12,000 updates = `192,000` updates (4 `cayley-B`,
4 `cayley-A`, 4 `group-only-B`, 4 `gru-cayley-B`). No `matrix_exp` in the
rollout. Run `project --device cuda` (which weights both training phases —
20% pre-warmup and 80% post-warmup with final answer loss — and derives exact
eval graph/op M8b build counts from the full panel list) first on the assigned
device and size the job deadline at `2x` projected total time.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec2.py
python -m slrn.ec2_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec2-stage2.XXXXXXXX")
python -m slrn.ec2_run full "$ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec2_run verify "$ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
