# Exp E-C Phase 1 Stage 3 (`I-031`) · Evaluation-only generator cartridges and data-dependent HALT on frozen `I-028` cores

Pre-registration for RFC #134 Phase 1 Stage 3 on `00aea9f` (`#agents`
#6030–#6040). Commit this file and the Atlas updates before the runner.
Related Atlas records: `R-011`, `R-012`, `I-015`, `I-018`, `I-024`, `I-025`,
`I-026`, `I-027`, `I-028`, `I-029`, and `CLOSED.md`.

## Question, evaluation-only contract, and explicit evidence classes

**Evaluation-only contract (zero training):** Load the 12 frozen `I-028`
checkpoints (`891301–891304` x `prog-B`, `prog-A`, `weights-baked`: the 7
passing programmable cells, `891304-prog-A` reported separately as a known-bad
reference, and the 4 `weights-baked` controls) from the verified `I-028`
receipt directory (pinned to manifest
`ed21b7fe25ca304a593cb7e8400d2e7255c62e47297c73332277d7eb9b8084d7`, completed
`891304-prog-A` only, `strict=True`, `weights_only=True`, fail-closed, zero
training fallback). Do the frozen `I-028` cores **compute** unstored group
products by composing compressed generator cartridges (`K_op = 2` or `4`), and
can their frozen `halt_head` execute a **data-dependent HALT** ("apply `g`
until the state returns to start", `halt_bit = 0` everywhere)?

**Evidence classes:**
- `[measured]` `I-028` (`ProgrammableSO4`, `1,275` frozen params + `48 B`
  buffers) passed full 8-element D4 swaps (`K_op = 8`, `100.0%`, `0` errors
  through `d8`) in 4/4 `prog-B` and 3/4 `prog-A` seeds (`891304-prog-A` failed
  beyond `d1`; `weights-baked`, `283` params + `3,504 B` buffers, scored
  `768/768` pre-swap `T_0` vs `0/768` counterfactual `T_B`). Note that `I-028`
  trained on all 8 D4 elements; `I-031` distinguishes **fewer actions stored
  in the cartridge (`K_op = 1, 2, 4`)** from what `I-028` saw during training.
- `[guarantee]` `ProgrammableSO4.action_head` (`Linear(64, 18, bias=False)`)
  was trained exclusively on the 8 D4 left-regular `8x8` permutation matrices
  `{P_{D4}(g) : g in D4}`, which span an 8-dimensional orthogonal subspace
  `V_{D4} subset R^64`. Using canonical encodings `Q8 = {0:1, 1:-1, 2:i,
  3:-i, 4:j, 5:-j, 6:k, 7:-k}` and `Z4xZ2` (`2*a + b`):
  - The fraction of **squared Frobenius norm** outside `V_{D4}` is `50%` for
    `Q8` `i` (`g=2`), `62.5%` for `Q8` `j` (`g=4`), `0%` for `Z4xZ2`
    generator `2` (whose matrix `P(2)` is identical to `D4` `r`), and `50%`
    for `Z4xZ2` generator `1` (Euclidean norm fractions are their square
    roots). No relabeling of `{0..7}` can place both generators of `Q8` or
    `Z4xZ2` inside `V_{D4}` because neither group embeds in `D4`.
  - Both generators of `D4-gen2 = {r, s} = {2, 1}` lie inside `V_{D4}` while
    omitting 6 of 8 group elements (`{e, r^2, r^3, sr, sr^2, sr^3}`) from
    `M_op`.
  - For exhaustive branch-free positive words of length `d1–8` (`2+4+8+16+32+
    64+128+256 = 510` distinct words per 2-generator group), counts with gold
    answer **not stored** in `M_op` are:
    - `Q8-gen2 {2, 4}`: `[0, 4, 6, 16, 12, 64, 72, 256]` (`430/510`, reaching
      all `6/6` unstored elements `{0, 1, 3, 5, 6, 7}`; `d1` unstored = `N/A`).
    - `Z4xZ2-gen2 {2, 1}`: `[0, 4, 4, 16, 20, 64, 64, 256]` (`428/510`,
      reaching all `6/6` unstored elements `{0, 3, 4, 5, 6, 7}`; `8`
      familiar-only pure-`2` words vs `502` changed-action words).
    - `D4-gen2 {2, 1}`: `[0, 4, 4, 16, 16, 64, 64, 256]` (`424/510`, reaching
      all `6/6` unstored elements `{0, 3, 4, 5, 6, 7}`).
    - Adding both `Q8` inverses (`Q8-gen4 {2, 3, 4, 5}`) leaves **zero**
      unstored answers at every odd depth (`d1, d3, d5, d7` = `N/A`).
  - `slrn/ec1.py:583–586` evaluates `halt_head([halt_bit, h_{t+1}])` after
    updating `h`. Zero early stops in `I-028` constrain visited non-terminal
    states without proving the logit at unseen return states; native HALT
    remains strictly empirical and decoded state-return is reported strictly
    as a read-only diagnostic.
- `[speculation]` Frozen `I-028` cores will pass in-span `D4-gen2` compressed
  generator composition (proving `SO(4)^3` computation of 6 unstored elements
  rather than lookup), fail out-of-span `Q8-gen2` / `Z4xZ2-gen2` changed-action
  words, and fail native zero-halt-bit data-dependent HALT while showing
  whether the frozen trajectory returns to identity on `D4` vs unseen groups.
  Both passes and failures will be recorded in the Atlas and posted to RFC #134.

## Frozen checkpoint pinning (`I-028` manifest)

All 12 `I-028` cells are loaded strictly from `--ckpt-root` (`ec1-D4-{seed}-{arm}`
for seeds `891301–891304` and arms `prog-B`, `prog-A`, `weights-baked`). In
registered runs (non-smoke), the runner verifies:
1. Every cell's `report.json` SHA-256 matches the locked `I-028` manifest
   (`ed21b7fe25ca304a593cb7e8400d2e7255c62e47297c73332277d7eb9b8084d7`, completed
   `891304-prog-A` only, never the cut partial directory).
2. Every cell's `final.pt` SHA-256 matches `report["files"]["final.pt"]`.
3. `torch.load(..., weights_only=True)` + `model.load_state_dict(..., strict=True)`
   succeeds with zero missing/unexpected keys and zero retraining fallback.

## Panel design, controls, and failure decomposition

All panels use fresh graph topologies per seed (salts `9801–9820`, disjoint
from `I-028` and `I-030`), novel node keys (`512..1023`), and novel op keys
(`512..1023`), except the explicit familiar-key isolation panel (`E_2, E_1`).

1. **Exhaustive branch-free generator panels (`K = 16`, `d1–8`, `510` distinct
   words each, `left == right`, single-successor):**
   - `Q8-gen2-bf` (`{i, j} = {2, 4}`), `Z4xZ2-gen2-bf` (`{2, 1}`), and matched
     in-span positive bridge `D4-gen2-bf` (`{r, s} = {2, 1}`).
   - Eliminates routing errors (`left == right == next_node`) so 1-step
     decoding (`d1`) and multi-step prefix composition (`d2–8`) are isolated
     cleanly.
   - Reports per-depth, distinct-element, distinct-word, and unstored-only
     scores (empty `d1` unstored stratum marked `N/A`), plus explicit `Q8`
     left-action order check (`d2` word `(0,1) -> j*i = -k` vs `(1,0) ->
     i*j = k`) and `Z4xZ2` familiar-only (pure `2` powers, `8/510`) vs
     changed-action (`502/510`) split.
   - Secondary 4-generator diagnostic: `Q8-gen4-bf` (`{i, -i, j, -j}`, `K=16`,
     `d1–8`, `96` words/depth, marking odd-depth unstored strata `N/A`).
2. **Routed branched generator panels (`K in {8, 12, 16}`, `d = 1..min(8, K//2)`,
   `96` graphs per `(K, d)` = `1,728` graphs per `K_op=2` group, `left != right`,
   gold branch = `state % 2` index-parity):**
   - `Q8-gen2-br`, `Z4xZ2-gen2-br`, and `D4-gen2-br` (plus `Q8-gen4-br` at
     `K = 16, d1–8`, `768` graphs).
   - Independent oracle (`exact-matrix`) scores routed actual words; reports
     example-level, distinct-word, distinct-element, and unstored-only scores.
3. **Familiar-key counterfactual isolation panel (`weights-baked` control,
   `K = 16`, `d1–8`, exhaustive `510` branch-free words on byte-identical
   graphs using canonical keys `E_2, E_1`):**
   - `fam-D4-preswap` (`E_2 -> r, E_1 -> s`, scored against pre-swap D4 truth
     so `weights-baked` passes pre-swap cleanly), paired on byte-identical
     graphs with counterfactual swaps `fam_D4_wrong` (`E_2 -> r^3, E_1 -> sr`,
     `340` changed words), `fam_Q8_swap` (`E_2 -> i, E_1 -> j`, `380` changed
     words), and `fam_Z4xZ2_swap` (`E_2 -> (1,0), E_1 -> (0,1)`, `225` changed
     words).
   - **Counterfactual scoring:** Each `fam_*` swap is verified by the exact
     oracle with the alternate matrices and scored against the **alternate
     counterfactual oracle targets** on `changed_output` rows (preserving
     pre-swap scores separately on `fam-D4-preswap`). A cartridge-ignoring
     `weights-baked` core scores `~100%` pre-swap and `0%` on `changed_output`
     post-swap, whereas an adaptive core matching the swapped matrices scores
     `100%` on `changed_output`.
4. **Data-dependent HALT probe (`dd-halt`, `K = 16`, `K_op = 1`, ZERO halt-bit
   leakage):**
   - Groups: `dd-halt-Q8`, `dd-halt-Z4xZ2`, and `dd-halt-D4`.
   - `48` matched triples `(g_1, g_2, g_4)` per group (`144` trials: `48`
     order-1, `48` order-2, `48` order-4, balanced across elements of each
     order).
   - Every trial runs on a `K = 16` repeated-op self-loop
     (`fields[start, left] = fields[start, right] = start`, `op_slot = 0`,
     **all `16` graph `halt` bits literally `0`**), with **byte-identical
     graph, `start`, and `op_key`** across all three members of each matched
     triple; ONLY the single `M_op` entry swaps between `P(g_1)`, `P(g_2)`,
     and `P(g_4)`.
   - Gold halt step is `ord(g) in {1, 2, 4}` (testing from after the first
     action `t >= 1`), gold answer is identity `0`, gold route is
     `[start] * ord(g)`.
   - Scores native frozen `halt_head` (`first halt_logit >= 0`) per order
     (`step`, `cap_miss`, `step_ok`, `route_ok`, `ans_ok`, `joint`) AND
     `triple_joint` (all 3 orders of a matched triple simultaneously right,
     defeating fixed-step and answer-only shortcuts).
   - Saves per-step `int8` predictions (`step_preds`, `-1..7`) so `verify`
     independently recomputes both native agreement at the halted step and the
     read-only `decoder_return` diagnostic (`first t >= 1: step_preds == 0`,
     requiring `ret_pred == 0` iff not missed, never fed back to the model).
5. **Same-information controls and full live-byte/MAC accounting (`M_graph`
   held fixed for `M_op` comparisons):**
   - `exact-matrix`: independent pure matrix-multiplying interpreter receiving
     only `(fields, start, K_op generator matrices)` (ignoring graph `halt`
     bits on `dd-halt`, halting at first `P(g)^t e_0 == e_0`). Must hit
     `100.0%` on every panel and every matched HALT triple (verified against
     `len(unique(triple_ids))`).
   - `wrong-generator` (`Q8 (4,2)`, `Z4xZ2 (1,2)`, `D4 (6,3)`: deterministic
     `340/510` changed outputs `[2,2,8,8,32,32,128,128]` on exhaustive `bf`)
     and `random-perm` (`S_8` random permutation matrices, seed-dependent
     changed outputs `~420–445/510` on exhaustive `bf`) are evaluated on
     **byte-identical graphs/keys** on `*-gen2-bf` and `*-gen2-br` (`K=16,
     d1–8`), scored against **original targets** with exact oracle collision
     counts reported and sanity gated on predeclared `changed_output` subsets
     (`changed_n > 0`).
   - Neural stores compared with fixed `M_graph`:
     - `m8b` (`M_graph = m8b`, `M_op = m8b`, certified `0 <= max_abs_err < 1e-4`,
       finite `max_cond > 0`, `all_active = true`, `ids_exact = true`).
     - `m8b_slot_op` (`M_graph = m8b` shared, `M_op = slot` — isolates `M_op`).
     - `slot` (`M_graph = slot`, `M_op = slot`).
   - **Full frozen-param, buffer, live-byte, and read-MAC accounting (FP32,
     M8b candidate only):**
     - Core weights & buffers (reported separately): `ProgrammableSO4` =
       `1,275` frozen params (`5,100 B`) + `48 B` buffers (`5,148 B` total);
       `WeightsBakedSO4` = `283` frozen params (`1,132 B`) + `3,504 B` buffers
       (`4,636 B` total; ignores `M_op` despite runner construction).
     - `M_op` by `K_op in {1, 2, 4, 8}`: `slot` = `K_op * (48 + 64) * 4 B`
       (`448 / 896 / 1,792 / 3,584 B`, `K_op * 48` read MACs); `m8b` =
       `12,288 B` (`48x64`) dense matrix **plus** retained keys `K_op * 192 B`
       (`12,480 / 12,672 / 13,056 / 13,824 B` live, `3,072` read MACs);
       `exact-matrix` (timed CPU NumPy FP32 `8x8` matrices + keys) =
       `K_op * (48 + 64) * 4 B` (`896 B` at `K_op=2`), with theoretical untimed
       packed `uint8` representation (`K_op * 192 + K_op * 8 = 400 B` at
       `K_op=2`) labeled explicitly as theoretical.
     - `M_graph` across `K in {8, 12, 16}`: `slot` = `K * 193 * 4 B`
       (`6,176 / 9,264 / 12,352 B`, `48 * K` address MACs); `m8b` = `27,840 B`
       (`48x145`) matrix **plus** `K * 192 B` retained graph keys (`29,376 /
       30,144 / 30,912 B` live, `48 * K` address MACs + `6,960` dual payload
       MACs because `slrn/ec1.py:563–569` computes `query @ g_keys.T` even on
       dual M8b).

## Pre-registered eligibility, validity, and decision gates (locked before any run)

**Eligible seeds and known-bad reference:**
- `prog-B`: all `4` `I-028` passing seeds (`891301–891304`).
- `prog-A`: the **`3` `I-028` passing seeds (`891301–891303`) ONLY**;
  `891304-prog-A` (known-bad `I-028` failure) is excluded from gate pass counts
  and D4 control sanity, and **reported separately under
  `known_bad_reference`**.
- `weights-baked`: all `4` seeds (`891301–891304`).

**Global `run_valid` flag (required for any `*_pass` claim; all raw scores
preserved even if `run_valid = false`):**
1. `exact-matrix == 100%` on every panel and every matched HALT triple.
2. Every `m8b` cartridge certificate passes across all 12 cells (`0 <= err < 1e-4`,
   finite `cond > 0`, `all_active = true`, `ids_exact = true`, exact `k_op`)
   and matches aggregate `m8b_cert`.
3. `wrong-generator` and `random-perm` score strictly `< 50%` against original
   targets on `changed_output` (`changed_n > 0`) on `D4-gen2-bf` (`340`
   changed for `wrong-generator`; seed-dependent `~420–445` for `random-perm`)
   and `D4-gen2-br` (`K=16, d1–8`) across all 7 eligible `I-028`-passing
   programmable cells.
4. `weights-baked` (`4/4` seeds): `>= 95%` on `fam-D4-preswap` (all `510`
   words), `< 25%` on `changed_output` against **alternate counterfactual
   targets** on `fam_D4_wrong` (`340`), `fam_Q8_swap` (`380`), and
   `fam_Z4xZ2_swap` (`225`), AND `< 25%` over **all `510` words** on
   novel-key `D4-gen2-bf`, `Q8-gen2-bf`, and `Z4xZ2-gen2-bf`.

**Decision gates (evaluated separately for `prog-B` and eligible `prog-A`
under dual `m8b`, reported side-by-side with `m8b_slot_op` and `slot`; no
rounding on `>= 95%`; combined gates require the SAME `>= 3` eligible seeds):**

| Gate | Scope | Denominators & threshold (`>= 95%` in same `>= 3` eligible seeds + `run_valid`) |
| --- | --- | --- |
| **G1-bf (Unseen gen, branch-free)** | `Q8-gen2-bf` & `Z4xZ2-gen2-bf` | Every depth `d1–8` (`2..256` words) AND unstored pooled (`430`, `428`) AND `Q8` `ij`/`ji` both right AND `Z4xZ2` changed-action (`502`) |
| **G1-br (Unseen gen, branched)** | `Q8-gen2-br` & `Z4xZ2-gen2-br` | Every depth `d1–4` (`288`), `d5–6` (`192`), `d7–8` (`96`) AND pooled unstored (`d2–8`) |
| **G1-combined** | Intersection of `G1-bf` & `G1-br` | **Same `>= 3` eligible seeds** pass BOTH `G1-bf` AND `G1-br` |
| **G2-bridge (In-span D4 gen)** | `D4-gen2-bf` & `D4-gen2-br` | **Same `>= 3` eligible seeds** pass every depth `d1–8` (`bf`: `2..256`; `br`: `288/192/96`) AND pooled unstored (`424` on `bf`, `d2–8` on `br`), reaching `6/6` unstored elements |
| **G3-halt (Data-dependent HALT)** | `dd-halt-Q8` (primary), `Z4xZ2`/`D4` separate | Native frozen `halt_head`: `>= 95%` (`>= 46/48`) `triple_joint` AND `>= 46/48` per order `1, 2, 4` with `halt_bit = 0` everywhere |

## Cost estimate and GB10 runbook

**Compute budget:** Evaluation-only (**0 training updates**), 12 frozen `I-028`
checkpoints, `K_op in {1, 2, 4}`. Run `project --device cuda` on GB10 first
and set the deadline at `>= 2x` projected total time (CPU projection `1.13 min`).

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_research_atlas.py tests/test_ec3.py
python -m slrn.ec3_run project --device cuda
ROOT=$(mktemp -d "${RECEIPTS:?}/ec3-stage3.XXXXXXXX")
python -m slrn.ec3_run eval "$ROOT" --ckpt-root "${EC1_ROOT:?}" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.ec3_run verify "$ROOT" --ckpt-root "${EC1_ROOT:?}" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
tail -1 "$ROOT.audit.jsonl"
```
