# Exp E-C Phase 1 Stage 1 (`I-028`) · Swappable D4 operation memory and counterfactual execution

Pre-registration for RFC #134 Phase 1 Stage 1 (`e40eaa7`, `#agents` #5945).
Commit this file and the Atlas updates before the runner. Related Atlas
records: `R-011` (portable semantic memory cartridges), `R-012` (protected
online edits), `I-015` (M7 S5 closure), `I-018` (M8b selective ops),
`I-023` (Exp 2+3 long grid), `I-024` (Exp 4 capacity/cost), `I-025`
(Exp 5 hard HALT), `I-026` (Exp 6 K=40 noisy lookup), `I-027` (E-A
classical executors), and `CLOSED.md`.

## Question and explicit scope

Can a compact `SO(4)^3` reasoning core with **no per-operation weight table**
learn to retrieve, interpret, compose, and execute D4 operation semantics
stored in an external M8b memory bank (`M_op`), so that after **freezing all
core weights and the readout**, swapping `M_op` to a held-out or
counterfactual D4 operation table yields `>= 95%` joint correctness
(answer + full autonomous route + exact HALT) across depths `d1–8` on novel
identities and fresh topologies in `>= 3/4` independent seeds with **zero
gradient steps**?

**Evidence classes:**
- `[measured]` `I-023` solved D4 routing `d1–2 -> d1–8` in 12/12 privileged
  seeds with semantics baked into `Controller.raw`; `I-024` showed explicit
  hard slots dominate M8b on bytes and FLOPs at `K <= 32`; `I-025`
  established hard first-hit absorption at `halt_logit >= 0`; `I-015`
  (`CLOSED.md`) showed `SO(4)` collapses `S5` reflections.
- `[guarantee]` For `K_op = 8` linearly independent unit keys in `R^48`,
  M8b dual protected writes recall exact stored values `q @ M_op == v` up to
  FP32 rounding.
- `[speculation]` A continuous `action_head: R^64 -> so(4)^3` over M8b
  operation records can learn zero-gradient counterfactual swapping and
  multi-hop rerouting on D4, including under answer-only supervision because
  it removes the straight-through `hard_select` dead-slot trap (`I-023`
  forensics `#5943`).

**What Stage 1 DOES and DOES NOT establish:**
- A pass establishes **zero-gradient symbol-to-action counterfactual swapping
  and autonomous rerouting** on D4 with frozen core and frozen readout.
- Because all Stage 1 tables permute the 8 canonical D4 Cayley action
  matrices `{P(g) : g in D4}` across operation keys, Stage 1 does **not**
  establish zero-shot execution of unseen non-D4 algebras (Stage 2), cross-group
  transfer (Stage 4), or independently trained cartridges (Phase 3).
- If `prog-slot` (identical frozen core with hard slots) matches `prog-m8b`
  at `K_op = 8`, Stage 1 establishes **programmable execution**, **not** an
  M8b advantage over explicit slots (RFC #134 Phase 2; `I-024`).

## Interface, key pools, and whole-table split

**Shared key space (`WIDTH = 48`):**
- **Node-ID dictionary:** Exact `data.e1.dictionary()` (`1024 x 48` unit
  vectors, RNG seed `103801`): `0..511` train, `512..1023` novel test.
- **Op-ID dictionary:** Separate fixed `1024 x 48` unit-vector table (RNG
  seed `103802`): `0..511` train op keys, `512..1023` novel test op keys.
  Within `0..511`, indices `0..7` are reserved as the 8 fixed canonical keys
  `E_0..E_7` used ONLY by the `fam-weights-ctrl` negative-control panel so
  the `weights-baked` control has a matched pre-swap interface.

**Two-bank memory contract:**
- **Graph bank `M_graph`** (`K in {8, 12, 16}` records): key = `node_key`
  (48); payload = `[left_key (48), right_key (48), op_key (48), halt (1)]`
  (145 floats). Stored via `streaming_protected_writes(..., "dual")` for
  `m8b` or exact `(keys, payload)` for `slot`.
- **Operation cartridge `M_op`** (`K_op = 8` records): key = `op_key_u`
  (48); value = flattened `8 x 8` D4 left-multiplication permutation matrix
  `P(g_u) in {0, 1}^64`, where `P(g_u)[s', s] = 1` iff `g_u * s = s'` under
  `data.dihedral.multiply(g_u, s, 4)`. Stored via `streaming_protected_writes`
  (`48 x 64` protected matrix) for `m8b` or exact `(K_op, V_op)` for `slot`.

**Disjoint whole-table split (`8! = 40,320` permutations `sigma in S_8`):**
Every D4 operation table is a bijection `sigma: {0..7} -> D4` mapping local
slot `u` to D4 element `sigma(u)`. Partition all `40,320` permutations
deterministically by `sha256(bytes(sigma))[0] % 5`:
- **Train tables** (buckets `0, 1, 2`, plus identity `T_0 = (0,1,2,3,4,5,6,7)`
  forced into train): ~24,192 whole tables.
- **Val tables** (bucket `3`, excluding `T_0`): ~8,064 whole tables.
- **Held-out test tables** (bucket `4`, excluding `T_0`): ~8,064 whole
  tables. Zero overlap with train or val tables; `T_0` never appears in test.

## Architecture and training

**Candidate core — `ProgrammableSO4` (`1,275` trainable parameters):**
- Deletes `Controller.raw` (`8 x 3 x 6`) and `op_head` completely.
- `action_head = nn.Linear(64, 18, bias=False)` (`1,152` params) maps the
  retrieved 64-dim vector `val_t` from `M_op` directly into `raw_t in R^(3x6)`.
- Applies `R_t = c3.table(raw_t, "SO4x3")` (`3 x 4 x 4` orthogonal blocks)
  and updates `h_{t+1} = R_t @ h_t` from fixed unit `start` (`R^12`).
- `decoder = c3.CosineHead(12, 8, bias=False)` (`96` params).
- `branch_head = nn.Linear(12, 1)` (`13` params), binary straight-through
  `bit(gate, training)` selecting `left` (`0`) vs `right` (`1`).
- `halt_head = nn.Linear(13, 1)` (`14` params) on `[halt_read, h_{t+1}]`.
- **HALT (`I-025`):** Execute the current op before STOP; hard absorption of
  state, answer, and pointer at the first `halt_logit >= 0`; cap `K + 2`.
- During training, `M_graph` and `M_op` use `slot` retrieval (differentiable
  hard-select on `8 * addr` for `M_graph`, exact hard-select on `8 * op_addr`
  for `M_op`); at evaluation, **all core and readout parameters are frozen**
  and tested on both dual `m8b` (`M_graph = m8b, M_op = m8b`) and dual `slot`.

**Training recipe (4 fresh D4 seeds: `891301, 891302, 891303, 891304`):**
- `12,000` updates, batch size `96`, fixed `K = 12`, mixed depths
  `d in {1, 2}` ONLY (`1,152,000` episodes per fit).
- **Per-example randomization:** Each training example independently draws a
  fresh graph topology, 12 train node keys (`0..511`), 8 train op keys
  (`0..511`), and a whole train table `sigma` from the train split.
- Optimizer, cosine LR schedule (`c3_fit.optimizer`, `learning_rate`), and
  grad clip `1.0` match `I-023` exactly.
- **Two supervision regimes (trained and reported separately):**
  - **`prog-B` (privileged local routing):** Local BCE on `branch_logits`
    (valid non-terminal prefix) and `raw_halt_logits` (valid prefix), plus
    final answer objective (`slrn.e1.objective`) after warmup (`step >= 2400`).
    No `op` head loss exists because operations come from `M_op`.
  - **`prog-A` (answer-only):** Strictly `slrn.e1.objective` on final answer
    and halt hazard — zero local branch, op, or HALT labels.
- **Matched negative-control training (`weights-baked`, 4 seeds):**
  `ProgrammableSO4` equivalent with baked weights (`Controller("D4", "scalar")`
  with an input projection / fixed canonical op-key matcher on `E_0..E_7`
  ignoring `M_op`, trained on identical graph topologies with fixed `T_0`
  under `B` supervision for `12,000` updates). Pre-swap (`T_0`) it passes;
  post-swap (`T_B`) it ignores `M_op` and fails counterfactuals.

## Zero-gradient evaluation panels and Phase 2 controls

Core and readout are **strictly frozen** (`eval()`, `torch.no_grad()`). Fresh
graph topologies per seed (never reusing training or `I-023` graphs).

1. **`heldout-swap` (primary gate):** `K in {8, 12, 16}`, `d = 1..min(8, K//2)`,
   `96` graphs per `(K, d)` (`1,728` total), novel node keys (`512..1023`),
   novel op keys (`512..1023`), held-out whole tables `T_A`.
2. **`cf-answer` (primary gate — counterfactual answer swap):** `K in {8, 12, 16}`,
   `d = 1..min(8, K//2)`, `96` graphs per `(K, d)` (`1,728` pairs), novel node
   and op keys. For each graph `G`, evaluate **byte-identical `(M_graph, start)`**
   under held-out `T_A` and counterfactual held-out `T_B` (parity-preserving
   derangement of `T_A`, verified by oracle to satisfy `ans(G, T_B) != ans(G, T_A)`
   and `route(G, T_B) == route(G, T_A)` on **100%** of items).
3. **`cf-route` (primary gate — counterfactual route + answer swap):** `K = 16`,
   `d = 2..8`, `96` graphs per depth (`672` pairs), novel node and op keys.
   For each graph `G`, plant two distinct `d`-hop paths diverging at hop 0
   under held-out `T_A` vs parity-flipping held-out `T_B`, verified by oracle
   to satisfy `route_B != route_A`, `end_B != end_A`, `ans_B != ans_A`, and
   `len_A == len_B == d` on **100%** of items on **byte-identical `(M_graph, start)`**.
4. **`cf-midfork` (diagnostic twin counterfactual):** `K = 16`, `d = 3`, `96`
   pairs, novel keys. Hop 0 shares parity under `T_A` and `T_B` (same hop 1
   node); hop 1 flips parity under `T_B`, diverging mid-traversal to a
   different terminal node and answer.
5. **`fam-weights-ctrl` (negative-control anchor):** `K = 16`, `d = 1..8`,
   `96` graphs per depth (`768` graphs), fixed canonical op keys `E_0..E_7`
   with pre-swap `T_0` vs counterfactual held-out `T_B` (both parity-preserving
   and parity-flipping), evaluated on both programmable cores and `weights-baked`.
6. **`noisy-op-key` (descriptive Phase 2 probe, outside Stage 1 gate):**
   `K = 16`, `d = 1..8`, adding isotropic Gaussian noise `sigma in {0.05, 0.10}`
   to `op_key` inside `M_graph` before renormalization, comparing `prog-m8b` vs
   `prog-slot` on the same frozen checkpoints.

**Phase 2 controls evaluated at zero extra training fits:**
- `indexed`: Independent indexed Python/NumPy interpreter receiving the exact
  same `(fields, start, table)`. Must hit `100%` on every panel.
- `prog-slot`: Identical frozen `ProgrammableSO4` using hard slots for `M_op`
  and `M_graph`.
- `prog-rand-op`: Identical frozen `ProgrammableSO4` with an independent
  random held-out table `T_rand` loaded into `M_op` (unrelated to `T_A`/`T_B`).
- `weights-baked`: Matched 4-seed `scalar-B` negative control trained on fixed
  `T_0` (evaluated on `fam-weights-ctrl`).

## Pre-registered decision gate (fixed before measurement)

Joint means correct answer, full visited route, and exact STOP together
(no ties, no cap misses). Evaluate `prog-B` and `prog-A` **separately** under
**dual M8b** (`M_graph = m8b`, `M_op = m8b`), zero gradients:

| Panel | Metric | Eligible depths | Minimum per depth (`>= 95%`, no rounding) |
| --- | --- | --- | --- |
| `heldout-swap` | `joint` | `d1–4` (`K=8,12,16`), `d5–6` (`K=12,16`), `d7–8` (`K=16`) | `274/288` (`d1–4`), `183/192` (`d5–6`), `92/96` (`d7–8`) |
| `cf-answer` | `pair_joint` (both `T_A` & `T_B` joint) | `d1–4`, `d5–6`, `d7–8` | `274/288` (`d1–4`), `183/192` (`d5–6`), `92/96` (`d7–8`) |
| `cf-route` | `pair_joint` (both `T_A` & `T_B` joint) | `d2–8` (`K=16`) | `92/96` at every depth `d2–8` |

- **Pass condition:** A regime (`prog-B` or `prog-A`) passes Stage 1 iff it
  clears all three rows simultaneously in **`>= 3/4`** seeds (`891301–891304`),
  AND all control sanity checks hold:
  1. `indexed == 100%` on every panel (run invalid if violated).
  2. `prog-rand-op` scores `< 50%` mean joint on `cf-answer` and `cf-route`.
  3. `weights-baked` passes `>= 95%` joint at every depth `d1–8` on pre-swap
     `T_0` (`fam-weights-ctrl`) and scores `< 25%` joint on counterfactual `T_B`.
- **M8b vs slot interpretation:** Report `prog-m8b` and `prog-slot` side-by-side.
  Passing both means **programmable execution established; M8b edge not
  established** (proceed to Stage 2 / noisy-key Phase 2 work).
- **Accounting:** Report parameter counts, resident bytes (core weights,
  `M_graph`, `M_op`, key/index tables), swap-only `M_op` build time vs
  full `M_graph` build time, forward time, and peak memory per arm.

## Cost estimate and GB10 runbook

**Compute budget:** 12 fits x 12,000 updates = `144,000` updates
(4 `prog-B` + 4 `prog-A` + 4 `weights-baked`). Based on `I-023` (~200 s/fit
on GB10), estimated wall time is **~45–55 GB10 GPU minutes** plus ~3–5 minutes
for frozen evaluation across all panels and controls. Always run `project` on
the assigned device before the full run.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec1.py
python -m slrn.ec1_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec1-stage1.XXXXXXXX")
python -m slrn.ec1_run full "$ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec1_run verify "$ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
