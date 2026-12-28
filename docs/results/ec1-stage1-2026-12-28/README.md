# Exp E-C Phase 1 Stage 1 (`I-028`): results (2026-12-28)

Protocol: [exp-ec1.md](../../exp-ec1.md) (RFC #134 Phase 1 Stage 1). Executed on
GB10 GPU from runner commit `e6bc4130d15ddf1fd211cddd1bdad47c3a1626db`
(`slrn-ec1-run3`, `rc=0`, standalone `verify rc=0`, `run.jsonl == audit.jsonl`
byte-identical across all 12 cells).

- **Verified receipts:** `slrn-results-1228.tar.gz` SHA-256
  `8c49b194299490bff1b5ceaa8b00053013814474bc93b9e0f1ebef77eb620c01`; sorted
  `name report_sha256` manifest SHA-256
  `ed21b7fe25ca304a593cb7e8400d2e7255c62e47297c73332277d7eb9b8084d7`;
  `ec1-project.txt` SHA-256
  `00d6a3acd5f9b4112769dcfdd578ea2fc0bc9ed73e40de6744a3e9824878b7c1`.
- **GB10 throughput projection (`project --device cuda`):** `167.73 min` total
  for 12 fits / 144,000 updates (`prog-B`: `858.8 s/fit`, `prog-A`:
  `1382.6 s/fit`, `weights-baked`: `274.4 s/fit`).
- **Resume provenance (`891304-prog-A`):** The initial 120-min job timed out
  mid-fit on `ec1-D4-891304-prog-A`. The cut directory was moved outside
  `$ROOT` (`ec1/partial/`, retained) and `slrn-ec1-run3` retrained
  `891304-prog-A` from scratch with identical `init.pt` SHA-256, `plan.json`,
  and byte-identical first 167 trace lines vs the cut attempt (confirming the
  failure is not a resume artefact).

## Verdict (`[measured]`, `I-028`)

- **Privileged `prog-B`: STAGE 1 PASS (`4/4` seeds: `891301–891304`).** Every
  seed cleared `100.0%` (`0` errors across `heldout-swap`, `cf-answer`,
  `cf-route`, `cf-midfork`, and `fam-weights-ctrl`) on both dual `m8b` and
  `slot` with frozen core & readout and zero test-time gradients.
- **Answer-only `prog-A` (reported separately): STAGE 1 PASS (`3/4` seeds:
  `891301–891303`).** All 3 passing seeds cleared `100.0%` on every panel on
  both dual `m8b` and `slot` with zero branch, op, or HALT supervision during
  training. Seed `891304` failed beyond `d1` (`d1 = 288/288`, `d2 = 144/288`
  branch-parity saddle, `cf-route = 0/672`).
- **Negative controls (`4/4` sanity OK):**
  - `weights-baked` (`scalar-B` trained on fixed `T_0`): `768/768` (`100%`)
    pre-swap on `T_0`, **`0/768` (`0.0%`)** on counterfactual `cf-answer T_B`
    and **`0/672` (`0.0%`)** on counterfactual `cf-route T_B`.
  - `prog-rand-op` (frozen random table in `M_op`): `69–107/1,728`
    (`4.0–6.2%`) on `cf-answer` and `6–27/672` (`0.9–4.0%`) on `cf-route`.
  - `indexed` interpreter: `100.0%` on every panel.
- **Phase 2 read (`m8b_ties_slot = true`):** Dual `m8b` and hard `slot` tie
  at `100.0%` on clean keys across all 7 passing checkpoints (`K_op = 8`).
  This establishes **programmable execution and zero-gradient counterfactual
  rerouting**, **not** an M8b efficiency or capability edge over hard slots
  (per RFC #134 Phase 2 and `I-024`).

## Full 12-cell results (dual `m8b` and `slot`, zero gradients)

| Cell | Store | `heldout-swap` (`/1728`) | `cf-answer` `pair_joint` (`/1728`) | `cf-route` `pair_joint` (`/672`) | `cf-midfork` `pair_joint` (`/96`) | `rand_op` (`cfa` / `cfr`) | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `891301-prog-B` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `69/1728`, `20/672` | **PASS** |
| `891302-prog-B` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `84/1728`, `24/672` | **PASS** |
| `891303-prog-B` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `94/1728`, `27/672` | **PASS** |
| `891304-prog-B` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `107/1728`, `18/672` | **PASS** |
| `891301-prog-A` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `69/1728`, `20/672` | **PASS** |
| `891302-prog-A` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `84/1728`, `24/672` | **PASS** |
| `891303-prog-A` | `m8b` / `slot` | `1728` / `1728` | `1728` / `1728` | `672` / `672` | `96` / `96` | `94/1728`, `27/672` | **PASS** |
| `891304-prog-A` | `m8b` / `slot` | `542` / `542` | `519` / `519` | `0` / `0` | `0` / `0` | `89/1728`, `6/672` | FAIL |

`891304-prog-A` depth breakdown (`heldout-swap`, identical on `m8b` and
`slot`): `d1=288/288`, `d2=144/288`, `d3=67/288`, `d4=29/288`, `d5=10/192`,
`d6=1/192`, `d7=2/96`, `d8=1/96` (`cf-answer pair_joint`:
`288, 123, 72, 25, 5, 6, 0, 0`).

### Semantics-in-weights control (`fam-weights-ctrl`, `K=16`, `d1–8`)

| Arm | Pre-swap `T_0` (`/768`) | Counterfactual `cf-answer T_B` (`/768`) | Counterfactual `cf-route T_B` (`/672`) | Sanity |
| --- | ---: | ---: | ---: | --- |
| `weights-baked` (4/4 seeds, `m8b` & `slot`) | `768` (`100%`) | `0` (`0.0%`) | `0` (`0.0%`) | OK |
| `prog-B` (4/4 seeds, `m8b` & `slot`) | `768` (`100%`) | `768` (`100%`) | `672` (`100%`) | — |
| `prog-A` (`891301–891303`, `m8b` & `slot`) | `768` (`100%`) | `768` (`100%`) | `672` (`100%`) | — |
| `prog-A` (`891304`, failed seed) | `170` | `170` | `80` | — |

## Descriptive `noisy-op-key` probe (`K=16`, `d1–8`, `n=768`, outside Stage 1 gate)

Frozen checkpoints trained on clean keys only, evaluated with Gaussian noise
`sigma in {0.05, 0.10}` added to `op_key` in `M_graph` before renormalization:

| Cell | `sigma = 0.05` (`m8b` / `slot`) | `sigma = 0.10` (`m8b` / `slot`) |
| --- | ---: | ---: |
| `891301-prog-B` | `581` / `768` | `197` / `768` |
| `891302-prog-B` | `664` / `768` | `276` / `768` |
| `891303-prog-B` | `430` / `768` | `136` / `768` |
| `891304-prog-B` | `712` / `768` | `348` / `768` |
| `891301-prog-A` | `707` / `768` | `393` / `768` |
| `891302-prog-A` | `714` / `768` | `368` / `768` |
| `891303-prog-A` | `724` / `768` | `390` / `768` |
| `891304-prog-A` | `161` / `191` | `107` / `191` |

Hard-slot nearest-key argmax snaps clean under isotropic key noise (`768/768`
across all 7 passing checkpoints), whereas un-snapped linear `m8b` reads leak
perturbation into `action_head` and accumulate drift over `d1–8`.

## Parameter and memory accounting (`K = 16`, FP32)

| Arm / Store | Trainable params | Core bytes | `M_graph` bytes/item | `M_op` bytes/item |
| --- | ---: | ---: | ---: | ---: |
| `ProgrammableSO4` (`m8b`) | `1,275` | `5,100` | `27,840` (`48x145`) | `12,288` (`48x64`) |
| `ProgrammableSO4` (`slot`) | `1,275` | `5,100` | `12,352` (`16x(48+145)`) | `3,584` (`8x(48+64)`) |
| `WeightsBakedSO4` (`m8b` / `slot`) | `283` | `1,132` | `27,840` / `12,352` | `12,288` / `3,584` (unused) |

## Scoped takeaway and next stage

- **Established:** A `1,275`-parameter `SO(4)^3` core with no per-operation
  weight table learns to execute and autonomously reroute over swappable D4
  operation cartridges (`M_op`) across `d1–8` with zero test-time gradients
  (`4/4` `prog-B`, `3/4` `prog-A`, `0` errors on all passing seeds; `0%`
  post-swap on `weights-baked`).
- **Not established:** Zero-shot execution of unseen non-D4 algebras (Stage 2),
  cross-group swaps (Stage 4), independently trained cartridges (Phase 3), or
  an M8b advantage over hard slots at `K_op = 8` (hard slots are smaller and
  strictly better on zero-noise-trained isotropic key noise).
