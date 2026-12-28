# Exp E-C Phase 1 Stage 3 (`I-031`): results (2026-12-28)

Protocol: [exp-ec3.md](../../exp-ec3.md) (RFC #134 Phase 1 Stage 3,
evaluation-only on the 12 frozen `I-028` checkpoints pinned to `I-028`
manifest `ed21b7fe25ca304a593cb7e8400d2e7255c62e47297c73332277d7eb9b8084d7`).
Executed on GB10 GPU from commit `62a0bc7ab1e2ba7005ea192ad3ac5a67f4c21c53`
(`slrn-ec3-run`, `6 min`, `rc=0`, standalone `verify rc=0`,
`run.jsonl == audit.jsonl` byte-identical across all 12 cells; zero training
updates).

- **Verified receipts:** `ec3-receipts.tar.gz` SHA-256
  `7fa97f09f808f6aa5076101b21e74678a5edcc6471aa34a2309c548e7b15c235`;
  `run.jsonl` and `audit.jsonl` SHA-256
  `a8c8adccbb870e1288f25ef5ccf1f73058110dd3f9aebb85e50afc3a17d943e2`
  (byte-identical); sorted `name report_sha256` manifest SHA-256
  `4c41f4369820d9000c23823a764908f6ea7e3e2c17880c3d483f62ff321d72af`;
  `ec3-project.txt` SHA-256
  `e9667e6235e3f69dc9e6088d0e36cc38ceb719eaf107e8682e1afcdc467ae013`.
- **GB10 throughput projection (`project --device cuda`):** `7.05 min` total
  across all 12 cells (`35.25 s/cell`, `105` panels, `9,192` examples, `120`
  cartridge control evals/cell; actual wall time `6 min`).

## Verdict (`[measured]`, `I-031`, Atlas status: `mixed`)

- **`run_valid = false` — NO registered gate passes may be claimed.** Under
  the locked validity rule (`slrn/ec3_run.py:703–710`), `weights-baked` on
  novel-key `K_op = 2` branch-free words had to score strictly `< 25%`
  (`<= 127/510`) on every seed and group. All four `weights-baked` seeds
  exceeded `127/510` on `D4-gen2-bf` (`135, 136, 137, 133 / 510`) and
  `Z4xZ2-gen2-bf` (`140, 128, 131, 139 / 510`) while staying below on
  `Q8-gen2-bf` (`125, 117, 110, 112 / 510`). Every other registered validity
  check passed (`all_certs_ok = true`, `d4_controls_sanity_ok = true`,
  `weights-baked` `preswap_ok = true` at `510/510`, and `fam_swaps_fail = true`
  at `0/340`, `0/380`, `0/225` across all 4 seeds). The failed gate is
  preserved verbatim with no threshold change; raw measured scores follow.
- **Scoped descriptive positive — in-span `D4` generator-only composition
  (`7/7` eligible `I-028` passing cells: `4/4` `prog-B`, `3/3` eligible
  `prog-A`):** With `M_op` storing only `K_op = 2` generators `{r, s}` (`6/8`
  group elements omitted from the cartridge), all `7` eligible frozen cores
  achieved **`510/510` (`100.0%`)** on exhaustive branch-free `d1–8`
  (including **`424/424` (`100.0%`)** unstored words reaching all **`6/6`**
  distinct omitted elements `{e, sr, r^2, sr^2, r^3, sr^3}`),
  **`1,728/1,728` (`100.0%`)** on routed branched `K in {8, 12, 16}, d1–8`,
  `340/340` on `fam_D4_wrong` changed counterfactuals, and `0/340` (`bf`) /
  `0/576–596` (`br`) on `D4` `wrong_generator` changed rows. Note that
  `I-028` trained on all eight `D4` actions, so this establishes in-span
  composition from fewer stored actions (`K_op = 2`) rather than unseen-group
  generalization. Known-bad reference `891304-prog-A` failed (`79/510` `bf`,
  `67/424` unstored, `436/1,728` `br`).
- **Closed negative — unseen-group generator cartridges (`Q8`, `Z4xZ2`,
  `Q8-gen4`):** All `7` eligible frozen cores failed `G1-bf` and `G1-br` (`0/7`
  passing seeds):
  - `Q8-gen2-bf` (`{i, j}`): `44–101/510` (`8.6–19.8%`), `ij_and_ji_ok = false`
    on `7/7` cells, `d1` = `0/2` (`4/7` cells) or `1/2` (`3/7` cells);
    `Q8-gen2-br`: `0–234/1,728` (`0` beyond `d4` on `7/7` cells).
  - `Z4xZ2-gen2-bf` (`{2, 1}`): **`8/8` (`100.0%`)** on `familiar_only`
    pure-`2` words (since `P_{Z4xZ2}(2) == P_{D4}(r)`) on all `7/7` eligible
    cells, versus **`81–232/502` (`16.1–46.2%`)** on `changed_action` words
    involving out-of-span generator `1`. Two eligible cells (`891303-prog-B`
    and `891302-prog-A`) achieved `2/2` joint at `d1` on `bf` and `288/288` at
    `d1` on `br` yet still failed from `d2` onward (`d2 = 3/4` and `2/4`, `br
    d8 = 2/96` and `9/96`); note `audit.jsonl` logs `d1` joint counts rather
    than separate `d1` `per_element.answer` vs `stop`/`route` components.
- **Closed negative — native data-dependent HALT (`dd-halt`, all graph
  `halt` bits `0`):** Native frozen `halt_head` scored **`0/144`
  (`cap_miss = 144/144`, `triple_joint = 0/48`)** on every cell (`12/12`) and
  every group (`D4`, `Q8`, `Z4xZ2`). Because `halt_head` receives
  `[halt_bit, h]` (`slrn/ec1.py:586`), this proves the frozen head never fired
  on zero-halt-bit return trials without establishing exclusive bit
  dependence. Separately, the read-only `decoder_return` diagnostic
  (`first t >= 1: unique(logits) == 0`, never fed back to the model) hit
  **`144/144` (`48/48` triples, `48/48` at orders `1, 2, 4`)** on `D4` across
  all `7/7` eligible cells, **`48–56/144` (`0/48` triples, `[48, 0, 0–8]`)** on
  `Q8`, and **`88–112/144` (`8–16/48` triples, `[48, 16, 24–48]`)** on `Z4xZ2`
  (where exactly `1/3` of order-2 elements `{4}` = `r^2` and `2/4` of order-4
  elements `{2, 6}` = `{r, r^3}` lie inside `V_{D4}`, matching `16/48` on all
  7 cells and `24/48` on 5/7 cells!).
- **Store comparison (`M8b` candidate only):** Task scores were **bit-for-bit
  identical across `m8b`, `m8b_slot_op`, and `slot` on all `12/12` cells**
  (`max_abs_err ≈ 2.98e-7` [exact max `2.980232238769531e-7`], `max_cond <= 2.178`,
  `all_active = true`, `ids_exact = true`). Equal task scores with `M_op`
  `slot` (`896 B` at `K_op = 2`) `14.1x` smaller than live `M_op` `m8b`
  (`12,672 B` including retained keys) give **no evidence of an M8b
  advantage**.

## Exploratory post-hoc diagnostic on the `weights-baked` control (`run_valid = false`)

*(Post-hoc exploratory analysis from `#6048`; no threshold changed and
`run_valid = false` preserved.)*

`WeightsBakedSO4` ignores `M_op` completely (`slrn/ec1.py:603–604`) and maps
each novel op key to its nearest canonical key `E_0..E_7`, then composes
those two fixed `D4` elements along every branch-free word. An idealized
cartridge-ignoring nearest-`E_0..E_7` `D4` interpreter (with zero checkpoint
weights) predicts for seeds `891301–891304`:

| Group (`bf`, `/510`) | Idealized key-only prediction (`301..304`) | Measured `weights-baked` (`301..304`) | Exact match |
| --- | --- | --- | --- |
| `D4-gen2-bf` | `135, 136, 137, 133` (pair-mean `140.87`) | `135, 136, 137, 133` | **4/4 exact** |
| `Z4xZ2-gen2-bf` | `140, 128, 131, 139` (pair-mean `137.48`) | `140, 128, 131, 139` | **4/4 exact** |
| `Q8-gen2-bf` | `125, 117, 110, 112` | `125, 117, 110, 112` | **4/4 exact** |

Repeated generator symbols reuse the same `D4` action and involutions square
to identity (`72/85` `D4` and `76/91` `Z4xZ2` identity-target collisions on
seed `891301`), so a 100% cartridge-ignoring `D4` executor naturally exceeds
`25%` (`127/510`) on novel-key `K_op = 2` branch-free words without reading
`M_op` — confirmed simultaneously by its `510/510` familiar pre-swap score
and `0/340`, `0/380`, `0/225` (`0.0%`) scores on the three familiar
counterfactual swaps.

## Full 12-cell generator results (`m8b == m8b_slot_op == slot` identical)

| Cell | Group | `D4-gen2` `bf` (`/510`, unst `/424`) | `D4-gen2` `br` (`/1728`) | `Q8-gen2` `bf` (`/510`, `d1`) | `Q8-gen2` `br` (`/1728`) | `Z4xZ2-gen2` `bf` (`/510`, `fam` `/8`, `chg` `/502`) | `Z4xZ2-gen2` `br` (`/1728`) | `Q8-gen4` `bf`/`br` (`/768`) |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | --- |
| `891301-prog-B` | elig `prog-B` | `510` (`424`) | `1728` | `62` (`1/2`) | `172` | `89` (`8`, `81`) | `362` | `131` / `53` |
| `891302-prog-B` | elig `prog-B` | `510` (`424`) | `1728` | `44` (`0/2`) | `0` | `101` (`8`, `93`) | `409` | `80` / `12` |
| `891303-prog-B` | elig `prog-B` | `510` (`424`) | `1728` | `52` (`0/2`) | `0` | `240` (`8`, `232`) | `689` | `115` / `41` |
| `891304-prog-B` | elig `prog-B` | `510` (`424`) | `1728` | `54` (`0/2`) | `0` | `155` (`8`, `147`) | `488` | `99` / `17` |
| `891301-prog-A` | elig `prog-A` | `510` (`424`) | `1728` | `59` (`0/2`) | `0` | `138` (`8`, `130`) | `659` | `127` / `51` |
| `891302-prog-A` | elig `prog-A` | `510` (`424`) | `1728` | `101` (`1/2`) | `234` | `217` (`8`, `209`) | `641` | `189` / `88` |
| `891303-prog-A` | elig `prog-A` | `510` (`424`) | `1728` | `78` (`1/2`) | `223` | `124` (`8`, `116`) | `325` | `142` / `39` |
| `891304-prog-A` | **known-bad ref** | `79` (`67`) | `436` | `90` (`0/2`) | `110` | `70` (`4`, `66`) | `209` | `87` / `4` |
| `891301-weights-baked` | baked ctrl | `135` (`124`) | `186` | `125` (`0/2`) | `30` | `140` (`2`, `138`) | `198` | `97` / `15` |
| `891302-weights-baked` | baked ctrl | `136` (`124`) | `202` | `117` (`0/2`) | `28` | `128` (`3`, `125`) | `225` | `79` / `12` |
| `891303-weights-baked` | baked ctrl | `137` (`125`) | `218` | `110` (`0/2`) | `32` | `131` (`3`, `128`) | `180` | `107` / `23` |
| `891304-weights-baked` | baked ctrl | `133` (`124`) | `202` | `112` (`1/2`) | `37` | `139` (`2`, `137`) | `206` | `121` / `14` |

`891303-prog-B` (best unseen-group cell) `Z4xZ2-gen2-bf` depth breakdown
`d1..8`: `[2, 3, 4, 9, 18, 33, 58, 113]` of `[2, 4, 8, 16, 32, 64, 128, 256]`
(`Z4xZ2-gen2-br`: `[288, 205, 105, 46, 22, 15, 6, 2]`). `891302-prog-A`
`Z4xZ2-gen2-bf`: `[2, 2, 3, 6, 13, 27, 56, 108]` (`br`: `[288, 154, 81, 51,
26, 26, 6, 9]`). `891304-prog-A` `D4-gen2-bf`: `[2, 3, 2, 4, 5, 11, 19, 33]`
(`br`: `[288, 148, 0, 0, 0, 0, 0, 0]`).

## Familiar-key isolation, wrong/random controls, and data-dependent HALT

| Cell | `fam-D4-preswap` (`/510`) | `fam_D4_wrong` (`/340`) | `fam_Q8_swap` (`/380`) | `fam_Z4xZ2_swap` (`/225`) | `D4-bf` `wrong`/`rand` (`chg`) | `dd-halt` native (`D4/Q8/Z4xZ2`) | `decoder_return` triples (`D4 / Q8 / Z4xZ2`, `/48`; `Z4xZ2` hits by order `[1,2,4]`) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `891301-prog-B` | `510` | `340` | `40` | `33` | `0/340`, `48/431` | `0 / 0 / 0` | `48 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891302-prog-B` | `510` | `340` | `31` | `56` | `0/340`, `55/442` | `0 / 0 / 0` | `48 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891303-prog-B` | `510` | `340` | `40` | `108` | `0/340`, `57/442` | `0 / 0 / 0` | `48 / 0 / 16` (`Z4xZ2` ord `[48,16,48]`) |
| `891304-prog-B` | `510` | `340` | `41` | `66` | `0/340`, `53/421` | `0 / 0 / 0` | `48 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891301-prog-A` | `510` | `340` | `39` | `58` | `0/340`, `52/431` | `0 / 0 / 0` | `48 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891302-prog-A` | `510` | `340` | `85` | `91` | `0/340`, `68/442` | `0 / 0 / 0` | `48 / 0 / 12` (`Z4xZ2` ord `[48,16,36]`) |
| `891303-prog-A` | `510` | `340` | `57` | `43` | `0/340`, `58/442` | `0 / 0 / 0` | `48 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891304-prog-A` | `79` | `37` | `62` | `23` | `35/340`, `45/421` | `0 / 0 / 0` | `10 / 0 / 8` (`Z4xZ2` ord `[48,16,24]`) |
| `891301–304` `weights-baked` | `510` (`4/4`) | `0` (`4/4`) | `0` (`4/4`) | `0` (`4/4`) | `37–43/340`, `96–119/421–442` | `0 / 0 / 0` | `0 / 0 / 0` (`48/144` each) |

`D4-gen2-br` controls across all `7/7` eligible cells: `wrong_generator`
`0/576–596` (`0.0%` on changed rows, `172–192` oracle collisions);
`random_perm` `12–52/735–746` (`1.6–7.1%`). `exact-matrix` oracle hit
`100.0%` on every panel, alternate counterfactual target, and HALT triple.

## Frozen-core, store, and timing accounting (FP32, GB10 `K=16, B=96, d=8, K_op=2`)

- **Core weights + buffers (frozen `trainable_params = 0`):**
  `ProgrammableSO4` = `1,275` params (`5,100 B`) + `48 B` buffers (`5,148 B`,
  `uses_op_bank = true`); `WeightsBakedSO4` = `283` params (`1,132 B`) +
  `3,504 B` buffers (`4,636 B`, `uses_op_bank = false`).
- **`M_op` at `K_op = 2` (fewer stored actions != M8b byte savings):**
  `slot` = `896 B` (`96` MACs); `m8b` = `12,288 B` matrix + `384 B` retained
  keys (`12,672 B` live, `3,072` MACs); `exact-matrix` timed FP32 CPU NumPy =
  `896 B` (theoretical untimed packed `uint8` = `400 B`).
- **`M_graph` (`K = 8 / 12 / 16`):** `slot` = `6,176 / 9,264 / 12,352 B`
  (`384 / 576 / 768` address MACs); `m8b` = `27,840 B` matrix +
  `1,536 / 2,304 / 3,072 B` retained keys (`29,376 / 30,144 / 30,912 B` live;
  `384 / 576 / 768` address MACs + `6,960` dual payload MACs).
- **GB10 sample implementation timings (`K=16, B=96, d=8, K_op=2`):**
  `m8b` (`graph_build 67.3 ms`, `op_build 1.4 ms`, `op_cert 100.7 ms`,
  `forward 23.0 ms`), `m8b_slot_op` (`graph_build 67.3 ms`, `op_build 0.0 ms`,
  `forward 23.0 ms`), `slot` (`graph_build 0.0 ms`, `forward 22.8 ms`),
  `exact-matrix` CPU NumPy (`forward 0.41 ms`, total incl. graph/key prep
  `0.52 ms`).

## Verified 12-cell receipt hashes (`manifest 4c41f436...`)

| Cell | `report.json` SHA-256 | Loaded `I-028` `final.pt` SHA-256 |
| --- | --- | --- |
| `ec3-S3-891301-prog-B` | `b2385cdf5560ded2d45385f8f57129d475fdf418341915395f71e0fbb83d3c49` | `09e3be7cd788e603e34df9227f2da12b8e2b59d8e597d420c53fecaf1db5313b` |
| `ec3-S3-891301-prog-A` | `23084a06b037ae8ca1032aa5818f75246bfe596c9b53404fafe09089df45246b` | `db96e138a1d64cc4dbec03692e149fb93eaf2588d56b4a3dcd3af3f0cdf078b2` |
| `ec3-S3-891301-weights-baked` | `a3fd5b48e4a510e32f1c7abfb615747f8d2f6e4312dd093386d12a74d0a8e709` | `752b4adb7923974431d4bdf52c308f9107b4367256b3b6d93ddb43f31e59077c` |
| `ec3-S3-891302-prog-B` | `f3a998fd60943b605981f5fbad9534a10f89b44d6d8617c143a2dd4379a0570d` | `cfc240e8c8e693f288b4d419cc3540f027ba010697705efed7dec500d37b1560` |
| `ec3-S3-891302-prog-A` | `d7da0c1e21f53b0ce3922cdadd08ebad4a9dcc07954ac7e35469977b9169974c` | `b6907e12db411f589cae3b1076db33b65f2849f132bdae79b80de1c8db6a9fdd` |
| `ec3-S3-891302-weights-baked` | `c870b46b8f8a0a571bfd2468e6c8176ff4e946a8c4a89312330d0b5cc9416d28` | `f8ae70df4a42f0331b071c1ee86db2b432e9bd84f0efc9c6816153654a3f164a` |
| `ec3-S3-891303-prog-B` | `3274fef341f5cd70de709f2cbda639f80017f47a2ddff85235f7d08c7a1b851e` | `5e97acafd14d984bcb447a09afeccb4202ec0d9cee42e51b6c2e7fe207c08bcf` |
| `ec3-S3-891303-prog-A` | `87a0f02b428dbe9bfb3748b9569e7b4c9cf2d5bfb8a47d0e17ebcd42e1f02614` | `6816860de5e171d3f5de37eef3e76373abd0d365feaab681ffd2539bc29a59dd` |
| `ec3-S3-891303-weights-baked` | `3b667f940f2e4fec15ac380a43e0a26f49d0aa3f17aeb905a1c7d3c1617a9fe9` | `752ed45db342c22ab49b6ff29cad1d060c7f525a2a758021e838face9caff60f` |
| `ec3-S3-891304-prog-B` | `ab563fba5796bb320cf31660024d6f240dfd8f9cda4fb0ae08dc5d042020d710` | `951cb449bbc66b3de976c42351ac7621b0211fa70e701f1bfe1711b8f96d08a6` |
| `ec3-S3-891304-prog-A` | `68e61ed4b9ea5a89459fb6a7b08c3bcd346bc78a8d25e4eedb8174dfa83d76c3` | `394e5b2de7471bf53a2525c0ef70b7a5dcde7eb47e828268aa127790e7d825e2` |
| `ec3-S3-891304-weights-baked` | `c99dae53ce7f183b7e3631656cc89e5cd949a60a6da880e0a657ad63a64b96a2` | `ae300a60d9869eef3739dada36bf25cf97ee41afd4fa9dc21eca11e3cdf315e9` |

## Scoped takeaway

- **Established descriptively (`run_valid = false`, no registered pass):**
  Frozen `I-028` cores genuinely compose `K_op = 2` in-span `D4` generators
  through `d8` (`510/510` `bf`, `424/424` unstored, `6/6` omitted elements,
  `1,728/1,728` routed across `7/7` eligible cells; `0/340` on changed wrong
  generators) without storing the 6 non-generator elements in `M_op`.
- **Observed negative bounds on these frozen `I-028` checkpoints (`run_valid =
  false`, no registered passes):** All `7` eligible frozen cells missed the
  `Q8` and `Z4xZ2` thresholds (`44–101/510` `Q8-gen2-bf`, `81–232/502`
  `Z4xZ2-gen2-bf` changed-action), and all `12` cells never fired native
  `halt_head` on zero-halt-bit probes (`0/144` across `D4`, `Q8`, and
  `Z4xZ2`). This evaluation bounds the frozen `I-028` checkpoints only and
  does not establish architectural or training necessity for either capability.
