# Exp E-C Phase C / X1 (`I-033`): results (2026-12-28)

Protocol: [exp-ec5.md](../../exp-ec5.md) (RFC #134 Phase C / X1:
goal-conditioned first-positive-hit semantic HALT on frozen `I-032` Stage 2
cores, `slot-factored` memory, zero stored halt bits). Executed on GB10 GPU
from reviewed runner commit `f484b7551fc1b3a6d1a2be4084413fe003578066`,
conditional on `I-032` Stage 2 passing `>= 7/8` fresh seeds (bound to Stage 1
manifest `c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a` and
Stage 2 `final.pt` checkpoints).

- **Primary run (`B6b-B`, `220p` privileged-trained frozen cores, using the
  eight `I-032` Stage 2 fresh seeds `891601–891608`; `H-sem` is the
  preregistered primary readout in `ce93faf`, and `B6b-B` was chosen for the
  primary X1 run before X1 results in `#6211`, matching `project`'s default
  while `run` requires `--core-arm`):**
  - `run.rc = 0`, `audit.rc = 0`, `run.jsonl == audit.jsonl` byte-identical,
    `run_valid = true`.
  - Receipts archive SHA-256:
    `530accc8c52b4ad5ff1ad22c185f7d05a8d0637c0067ec365d6b7da9533d460e`
  - `run.jsonl` / `audit.jsonl` SHA-256: `9f01437f7fe5633b3ce9fa435b142075e51b71606098c203aa359e0eb0d7f60b`
  - Sorted 8-cell `name report_sha256` manifest SHA-256: `74cb6bed76618f7432d713b5fa127096f132d47ac2d823b16d9da31e594f7b87`
  - `project.txt` (`--device cuda --core-arm B6b-B`) SHA-256: `29e3c79fa6a46e09fdec2aa41c0c5a78185384dd9937393ad426193018b6ba37`
    (`18.71 min` projected run total / `22.25 min` run + standalone verify:
    `trace_extraction 3.41`, `head_training 0.57`, `gru_training 10.99`,
    `long_eval 0.20`, `run_internal_recount 3.54`,
    `standalone_verify_recount 3.54`; reporting-only, no cap).
- **User-approved secondary check (`B6b-A`, `220p` strict answer-only-trained
  frozen cores, using the same eight `I-032` Stage 2 seeds `891601–891608`):**
  - `run.rc = 0`, `audit.rc = 0`, `run.jsonl == audit.jsonl` byte-identical,
    `run_valid = true`.
  - Receipts archive SHA-256:
    `ce4caa4587bf9ff8c17ff7385f7adeb400e0d6803053c358d2d153ec28b3cecc`
  - `run.jsonl` / `audit.jsonl` SHA-256: `f2afb8a1a34efe36a25e451b15c95ecc7800da3b9998b114cb4fe9ce651740c7`
  - Sorted 8-cell `name report_sha256` manifest SHA-256: `09af2e0970e44b2b0982cbce4a7d3f1ee2797b6d8e6d4193c39f3444e8d7264d`
  - *(Scope note: `"strict answer-only"` applies strictly to `B6b-A` core
    training in `I-032`; `I-033` itself fits the `33p` semantic halt head
    `H-sem` with supervised first-hit labels on `d <= 2` and `4` training
    goals.)*

## Verdict (`[measured]`, `I-033`, Atlas status: `scoped-pass`)

- **Primary run (`B6b-B`, with preregistered primary readout `H-sem`) MET the
  registered `>= 7/8` gate with `run_valid = true`:**
  - **`H-sem` (`33p` preregistered primary isotropic similarity MLP on frozen
    `220p` `B6b-B`):** **`8/8` `phase_c_valid_pass`**, matching `decoded-sym`
    (`8/8`) and `gold-sym` (`8/8`) on **every single saved stop, realized-read
    count, answer, and address across all `24,064` trials per mode** (the
    `24,064` total across all `8` seeds includes `1,024` seen-goal diagnostic
    rows from `diag-seen-goals`, both pair sides, and repeated budget-ladder
    caps, alongside all held-out-goal gate panels; `100.0%` zero errors across
    all `10` panels and all `8` seeds, trained only on `d <= 2` and
    `TRAIN_GOALS = {1, 2, 4, 7}`, tested zero-shot on unseen `Q8`, `Z4xZ2`,
    `52` non-associative loops, held-out `TEST_GOALS = {0, 3, 5, 6}`, and
    varying-op depths up to `d32` / `K = 36`).
  - **Matched budget ladder (`320` rows = `5 x 64` strata at `T in {1, 2, 4, 8,
    16}`, hidden `T`):** Per seed across all `8` seeds, `H-sem` achieved
    `64 -> 128 -> 192 -> 256 -> 320 / 320` exact hits with all remaining rows
    exact timeouts, mean realized reads strictly increasing
    `1.0 -> 1.8 -> 2.9 -> 4.2 -> 5.1` (`5.1` vs `16` reads at `T = 16`,
    `68.125%` saved relative to always using `16`), `64/64` newly solved on
    every transition (`T1->T2`, `T2->T4`, `T4->T8`, `T8->T16`), `100%` exact
    prior-row retention, and exact full-row truncation identity.
  - **Controls (`run_valid = true`):**
    - `gold-sym`: `100.0%` per trial across all `8` seeds.
    - `H-bit-zero`: `0` stops across all `7` registered reachable panels
      (`0/10,752` reachable trials).
    - `H-count` (`233p` matched non-state cues) and `H-count-zero-goal`:
      **`0/8` FAIL**, scoring `0/128` on `pair-same-path-diff-goal` and `0/256`
      on `adv-unreachable` (`t16` + `t32`) on every seed.
    - `GRU-sem` (`1,053p`, `forced_start = True`): **`5/8` FAIL** (`891601`,
      `891603`, `891604`, `891606`, `891608` passed all gates; `891602`,
      `891605`, `891607` failed); `GRU-sem-exec-ceiling` also **`5/8` FAIL**.
- **Secondary check (`B6b-A`, strict answer-only-trained frozen cores) matched
  primary:** **`H-sem` `8/8` `phase_c_valid_pass`**, `H-sem == decoded-sym ==
  gold-sym` on all `24,064` trials per mode, `0/10,752` `H-bit-zero` stops,
  `H-count` and `H-count-zero-goal` `0/8`, `GRU-sem` `5/8`.
  - **Cross-run independence note (`#6258`):** `gru_sem.pt` (`8/8` seeds) and
    `h_count.pt` (`8/8` seeds, plus their training traces, because both `B6b-B`
    and `B6b-A` frozen cores produce exact identical `d1/d2` non-state
    `br_read`/`op_q` traces) are byte-identical across `B6b-B` and `B6b-A`, and
    all `296` ground-truth and `4,840` rollout arrays match across arms. Keep
    `B6b-B` primary and `B6b-A` secondary with **no pooling and no independent
    replication claim**. All `8/8` `h_sem.pt` weight sets differ between `A`
    and `B`, showing the `33p` supervised readout (`slrn/ec5.py:893–929`)
    converges equally cleanly on the separately trained answer-only `B6b-A`
    frozen cores.

## Honest scientific reading and scope caveats

1. **Learned similarity readout on an already exact near-simplex code (not new
   search or reasoning):** Across all `512` (`8 seeds x 8x8`) state-goal
   prototype pairs, frozen prototype off-diagonal cosines lie in
   `-0.143831` to `-0.142308` on `B6b-B` (`-0.143375` to
   `-0.142269` on `B6b-A`, regular 7-simplex `-1/7 = -0.142857`), with
   `sim_margin ≈ 1.142`. `H-sem` learns an exact diagonal `8x8` decision matrix
   on all `8/8` seeds (`min_match_logit >= 9.286` vs
   `max_nonmatch_logit <= -8.972` [exact max `-8.9728775`, `≈ -8.973`] on
   `B6b-B`; `>= 9.286` vs `<= -8.972` on `B6b-A`). Because `H-sem == decoded-sym` identically,
   this result establishes a `33p` learned similarity readout on an already
   exact near-simplex state representation—**not** global monotonicity of the
   MLP outside the 8 prototypes, and **not** new multi-step search, error
   recovery, replanning, or autonomous operation choice (`G2` deeper reasoning
   remains open).
2. **GRU control failure attribution (`#6250`):** `GRU-sem` and
   `GRU-sem-exec-ceiling` pass the same `5/8` seeds (`01/03/04/06/08`). On the
   three failing seeds (`02/05/07`), `GRU-sem-exec-ceiling` itself has `224`,
   `239`, and `216` wrong address prefixes out of `256` unreachable trials.
   Execution failures are real, but because `GRU-sem` and `GRU-sem-exec-ceiling`
   also differ on failed seeds (e.g., `adv-goal-eq-start` and
   `adv-midword-hit`), failures should not be attributed solely to execution.
3. **Memory store and supervision scope:** Both runs use `slot-factored` memory
   (no M8b edge claimed). `H-sem` is trained with supervised first-hit labels on
   `d <= 2` and `4` goals; `"answer-only"` applies only to the upstream `I-032`
   training of the frozen `B6b-A` core.

## Primary run (`B6b-B`, same eight `I-032` Stage 2 seeds) — 7-mode summary

| Mode | Gate | Ladder | `l16` (`/128`) | `l32` (`/128`) | `pair-p` (`/128`) | `pair-g` (`/128`) | `g==s` (`/128`) | `mid` (`/128`) | `u16` (`/128`) | `u32` (`/128`) | `diag` (`/128`) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gold-sym` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `decoded-sym` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `H-sem` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `GRU-sem` | `5/8` | `5/8` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `10–128` | FAIL |
| `GRU-sem-exec-ceiling` | `5/8` | `5/8` | `0–128` | `0–128` | `0–128` | `0–128` | `2–128` | `3–128` | `0–128` | `0–128` | `10–128` | FAIL |
| `H-count` | `0/8` | `0/8` | `0–0` | `0–0` | `0–0` | `0–1` | `5–13` | `13–20` | `0–0` | `0–0` | `6–10` | FAIL |
| `H-count-zero-goal` | `0/8` | `0/8` | `0–0` | `0–0` | `0–0` | `0–1` | `6–12` | `11–18` | `0–0` | `0–0` | `2–8` | FAIL |

### Primary (`B6b-B`) `8x8` frozen prototype similarity & `H-sem` probe

| Seed | Off-diag cos range | `sim_margin` | Max non-match logit | Min match logit | `exact_8x8` |
| --- | --- | ---: | ---: | ---: | --- |
| `891601` | `-0.143305` to `-0.142377` | `1.1424` | `-10.052` | `10.034` | `True` |
| `891602` | `-0.143305` to `-0.142308` | `1.1423` | `-9.878` | `9.812` | `True` |
| `891603` | `-0.143219` to `-0.142385` | `1.1424` | `-9.114` | `9.348` | `True` |
| `891604` | `-0.143831` to `-0.142464` | `1.1425` | `-8.973` | `9.918` | `True` |
| `891605` | `-0.143249` to `-0.142409` | `1.1424` | `-9.939` | `9.827` | `True` |
| `891606` | `-0.143360` to `-0.142371` | `1.1424` | `-9.392` | `9.286` | `True` |
| `891607` | `-0.143289` to `-0.142424` | `1.1424` | `-9.472` | `9.369` | `True` |
| `891608` | `-0.143474` to `-0.142418` | `1.1424` | `-10.758` | `9.493` | `True` |

### `GRU-sem` vs `GRU-sem-exec-ceiling` per-seed detail (identical across `B6b-B` and `B6b-A`)

| Seed | `GRU-sem` | `exec-ceiling` | `l16` (`GRU / ceil`) | `l32` (`GRU / ceil`) | `pair-p` (`GRU / ceil`) | `unreach` `/256` (`GRU / ceil`) | Ceiling wrong prefix (`unreach`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `891601` | `PASS` | `PASS` | `128` / `128` | `128` / `128` | `128` / `128` | `256` / `256` | `0/256` |
| `891602` | `FAIL` | `FAIL` | `0` / `0` | `0` / `0` | `0` / `1` | `0` / `0` | `224/256` |
| `891603` | `PASS` | `PASS` | `128` / `128` | `128` / `128` | `128` / `128` | `256` / `256` | `0/256` |
| `891604` | `PASS` | `PASS` | `128` / `128` | `128` / `128` | `128` / `128` | `256` / `256` | `0/256` |
| `891605` | `FAIL` | `FAIL` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `239/256` |
| `891606` | `PASS` | `PASS` | `128` / `128` | `128` / `128` | `128` / `128` | `256` / `256` | `0/256` |
| `891607` | `FAIL` | `FAIL` | `0` / `0` | `0` / `0` | `0` / `2` | `0` / `0` | `216/256` |
| `891608` | `PASS` | `PASS` | `128` / `128` | `128` / `128` | `128` / `128` | `256` / `256` | `0/256` |

## Secondary run (`B6b-A`, strict answer-only-trained frozen cores) — 7-mode summary

| Mode | Gate | Ladder | `l16` (`/128`) | `l32` (`/128`) | `pair-p` (`/128`) | `pair-g` (`/128`) | `g==s` (`/128`) | `mid` (`/128`) | `u16` (`/128`) | `u32` (`/128`) | `diag` (`/128`) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gold-sym` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `decoded-sym` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `H-sem` | `8/8` | `8/8` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | `128–128` | **PASS** |
| `GRU-sem` | `5/8` | `5/8` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `0–128` | `10–128` | FAIL |
| `GRU-sem-exec-ceiling` | `5/8` | `5/8` | `0–128` | `0–128` | `0–128` | `0–128` | `2–128` | `3–128` | `0–128` | `0–128` | `10–128` | FAIL |
| `H-count` | `0/8` | `0/8` | `0–0` | `0–0` | `0–0` | `0–1` | `5–13` | `13–20` | `0–0` | `0–0` | `6–10` | FAIL |
| `H-count-zero-goal` | `0/8` | `0/8` | `0–0` | `0–0` | `0–0` | `0–1` | `6–12` | `11–18` | `0–0` | `0–0` | `2–8` | FAIL |

### Secondary (`B6b-A`) `8x8` frozen prototype similarity & `H-sem` probe

| Seed | Off-diag cos range | `sim_margin` | Max non-match logit | Min match logit | `exact_8x8` |
| --- | --- | ---: | ---: | ---: | --- |
| `891601` | `-0.143315` to `-0.142507` | `1.1425` | `-10.053` | `10.034` | `True` |
| `891602` | `-0.143279` to `-0.142391` | `1.1424` | `-9.879` | `9.812` | `True` |
| `891603` | `-0.143351` to `-0.142269` | `1.1423` | `-9.113` | `9.348` | `True` |
| `891604` | `-0.143316` to `-0.142306` | `1.1423` | `-8.972` | `9.918` | `True` |
| `891605` | `-0.143187` to `-0.142410` | `1.1424` | `-9.939` | `9.827` | `True` |
| `891606` | `-0.143164` to `-0.142553` | `1.1426` | `-9.393` | `9.286` | `True` |
| `891607` | `-0.143120` to `-0.142301` | `1.1423` | `-9.471` | `9.369` | `True` |
| `891608` | `-0.143375` to `-0.142416` | `1.1424` | `-10.758` | `9.493` | `True` |

## Independent audit notes (`#6250`, `#6258`)

- **Primary `B6b-B` recount (`#6250`):** Verified both archive and `run.jsonl`
  hashes, `rc = 0` twice, byte-identical GB10 `run == audit`, Stage 1 manifest
  and Stage 2 checkpoint bindings on all `8` plans, regenerated stream digests,
  file hashes, trace cadences, and decisions. CPU frozen replay matched all
  `4,840` saved rollout arrays exactly, with probe float differences
  `<= 2.01e-6` (within `1e-5`). Independent raw scoring confirmed `H-sem ==
  decoded-sym == gold-sym` across `24,064` trials per mode and `0/10,752`
  `H-bit-zero` stops.
- **Secondary `B6b-A` recount (`#6258`):** Verified both archive and `run.jsonl`
  hashes, `rc = 0` twice, byte-identical GB10 `run == audit`, `run_valid =
  true`, Stage 1 manifest and Stage 2 `B6b-A` checkpoint bindings on all `8`
  plans, file hashes, stream digests, and trace cadence, plus sorted manifest
  `09af2e0970e44b2b0982cbce4a7d3f1ee2797b6d8e6d4193c39f3444e8d7264d`. CPU
  frozen replay reproduced all `4,840` rollout arrays exactly (max probe diff
  `~2e-6` within `1e-5`); all `512` prototype/goal decisions matched equality
  (min similarity margin `1.142269`). Paired comparison with `B6b-B` confirmed
  all `296` ground-truth and `4,840` rollout arrays matched across arms, all `8`
  `H-sem` weight sets differed between `A` and `B`, and `GRU-sem`/`H-count`
  checkpoints and training traces were byte-identical across arms per seed.

## Verified receipt hashes

### Primary (`B6b-B`, manifest `74cb6bed7661...`)

| Cell | `report.json` SHA-256 | `h_sem.pt` SHA-256 | `h_count.pt` SHA-256 | `gru_sem.pt` SHA-256 | Bound core `final.pt` SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `ec5-x1-891601-B6b-B` | `c07e1cc486dcf9b742a9fbb5d7b8572a1946b86683ea7c578df08b215c84c828` | `da5ecd318a670a02444af90102ac4b5fc5bcce5d45330fa9a63fff6fe71653b1` | `baee0c54a2e75559cf23c5a510a6793aa605b8846e6db2cd4a3f7cb4dcfb5aeb` | `aea786ce6b4278ce46fd83044ee4b21ea0046d1f9d24c1a1d3feac22ca7d3f6b` | `10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d` |
| `ec5-x1-891602-B6b-B` | `dba539e752c53137d7118a0ecf6690debc88b221e01964485ee92632cf326135` | `4de08f2e66685c43c6bd1ef4899ec589474e8ddccf3c52aa8992b70c87170957` | `09e345379906455b71af1452149d2a27f9fb18c447c3e6cbad0bad59a14a4c29` | `11f900aeb27edfc39052e9b001f2861c1f758532207a5c25e17c8b8bcfdd93dc` | `3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa` |
| `ec5-x1-891603-B6b-B` | `ed69a5874f881208b7d847334c1c7d2b9f73b6ffe6135e965a11365770bf0e16` | `8d6e5f92b2ffc6edc701dc7052a82ff4aafc053da1ddc1c98990af92d5f0964e` | `4c9c40f6fbcf81a1242eec8fd72e6cd1132e299eb54b19c7d83c6d4e1f02609d` | `2fffc23ddc04faf5e1802ab9eb7494c58b0263ad8ce4614ab284135932adeaad` | `f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1` |
| `ec5-x1-891604-B6b-B` | `b3d6f4281dd6b805b0a0369a2302c74c3f37cb8b0abd41b3d83b460454108a9a` | `55f53d8dc53666b72d89ff31540ba160dd21ba185788060c15b396711462ae0b` | `2f357aa0e104afc1acd8e7148f3c79709b0bdf5fbf525cd69253aad711f7532e` | `4cf429235b5a72282420fc872e15da509a2aea02b2494968079c455f59f55220` | `7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395` |
| `ec5-x1-891605-B6b-B` | `7c2470b0712a422602b4fe49e6c0da97b7d7be63d30d208d8dfcb9f3e7d94bc9` | `597d51e89a7d590fa139cd5b766df220aeb4c39e06b2dbddf7b98f0bfad6cf39` | `1f7eb5a42f90fd99a11af9ed291683c13a26c50aff99d9e75ba92c9711ac1314` | `1110141372262c652f301e327279bd669b9811b8ec0c480dccab20fae5c48255` | `175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc` |
| `ec5-x1-891606-B6b-B` | `64e651c6b904fe7a61c5a40bef40c0df179c45f0ebad1321de6dc9dd9c01b28a` | `2c55cc7578a7455fe245bdcc7b5a832642354d3b94c77edba727177f67f8007e` | `c1510b2f807a27441aa5e57eefd788a82e11b54b68da3308e724f7fa6767072b` | `569a34e533a88a9a33ceb788ccdd316cd8f7125bb7cb1fffa4a5016af04e4a14` | `f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86` |
| `ec5-x1-891607-B6b-B` | `954a0cd1c84940a81dbcf5a96a0cd9ef5a5c2c14e9aa3a0baf17bc0926210603` | `301dac2641c9858d7384532212f1dbb7a14920f326c3d8890f030586508039cb` | `76cd61e34e0c46ec53a715b1eb152ca74b339e19b03b6385f523628e631d8872` | `f32b74aaa32bba7fb3f9b4fbf1ce560505b12e4db1e03f9a6e966cb24a95c206` | `77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d` |
| `ec5-x1-891608-B6b-B` | `e19d93c30d6feb80ec534c03f8028df0b188078152e519b01410f48f2e0d7190` | `46c44537d73c614b0fe3f75969f4008a789305d38fdb0643cd951986ac881e69` | `5fb25f41abebf45b922261374599002d010ba5bbcb44edce0f3a5a8ac04ebf8d` | `6a8c0f99903759ff43c25477c829a8f688f34042758bb0098be1b6c63b1e7e14` | `7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3` |

### Secondary (`B6b-A`, manifest `09af2e0970e4...`)

| Cell | `report.json` SHA-256 | `h_sem.pt` SHA-256 | `h_count.pt` SHA-256 | `gru_sem.pt` SHA-256 | Bound core `final.pt` SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `ec5-x1-891601-B6b-A` | `8372194106d19999104797961d9572411b7f97b74e48b5ddceacb03c87581472` | `535cffa44372e8230ec67feee6061f0d09ae05629f1214d06a617f251086a1e6` | `baee0c54a2e75559cf23c5a510a6793aa605b8846e6db2cd4a3f7cb4dcfb5aeb` | `aea786ce6b4278ce46fd83044ee4b21ea0046d1f9d24c1a1d3feac22ca7d3f6b` | `03f8254c60fe8ba8b09a173c3f9d61abb4e8d3315578acbbad07afcb8aaec69b` |
| `ec5-x1-891602-B6b-A` | `d29202085ac30a66abb076e4d50276ea395dae9daa97405d791ec6a91148384b` | `86b8ca5f28bcd8b0d81d350454041d3de61c4c86c4dccc4b8a6470e37c7cc21b` | `09e345379906455b71af1452149d2a27f9fb18c447c3e6cbad0bad59a14a4c29` | `11f900aeb27edfc39052e9b001f2861c1f758532207a5c25e17c8b8bcfdd93dc` | `927f076fc92c53b0299dd7a0f8bee33b3e29e5f216d90187eea2a4a1bf718fa9` |
| `ec5-x1-891603-B6b-A` | `d9586c9a481bf26b50e14108043f92cf0cb1dda5c77bba29043ab7c583a1f654` | `e936c99dcaaf486b3120e76bcb618d4e6bb6346a390b2b8fda9a8463426f438f` | `4c9c40f6fbcf81a1242eec8fd72e6cd1132e299eb54b19c7d83c6d4e1f02609d` | `2fffc23ddc04faf5e1802ab9eb7494c58b0263ad8ce4614ab284135932adeaad` | `bee8d19756a1ad25a0349cc876195da248bfece5c4e217947379d65f7ba61cdd` |
| `ec5-x1-891604-B6b-A` | `ff382e3c9c9c129815f5764caecfc16d6ea5cd0d350084b9d5f885fcfe47934c` | `6d6298ea13891d47fbbe522f21d0c8a0be547528357385f2d0dc5fa2abd67d2b` | `2f357aa0e104afc1acd8e7148f3c79709b0bdf5fbf525cd69253aad711f7532e` | `4cf429235b5a72282420fc872e15da509a2aea02b2494968079c455f59f55220` | `b52ce411049ecf549f37ddce3c8c16815172bc93f736bfe307544eb9a2f880c6` |
| `ec5-x1-891605-B6b-A` | `c22e49a479ae59bfa20ac2f0fa9ea540cf52e03398bfc38a605d455484c5945e` | `dd4e6f4c4bcad70b2b4a3d750daa356bf45f04af548afc62d6da81915de83ea6` | `1f7eb5a42f90fd99a11af9ed291683c13a26c50aff99d9e75ba92c9711ac1314` | `1110141372262c652f301e327279bd669b9811b8ec0c480dccab20fae5c48255` | `8db9a221ca1baf3722975185a7e22692b9ddcedf6dd9f02dc89b83ddf6da8328` |
| `ec5-x1-891606-B6b-A` | `be10f5562b4ed8197a9dac6a8338d5f7d1e1c88a1e6fc3bc18d512b8a3acdccc` | `fbf413af4b726e1593742be7edc5039aa9cfb28315973c6efb6c331b7286957a` | `c1510b2f807a27441aa5e57eefd788a82e11b54b68da3308e724f7fa6767072b` | `569a34e533a88a9a33ceb788ccdd316cd8f7125bb7cb1fffa4a5016af04e4a14` | `2534ed1d125bdb76d8e35adad4181b15e9595327e87bfc8b908c93ad3da05ac7` |
| `ec5-x1-891607-B6b-A` | `a68e3dd37f2c88e1fa19cd0066b278abdd6b83411579766a02947f0cbb507a70` | `05060285ca211c45df96905602554469f6be286c6246ed0d335a0c3cb2e77636` | `76cd61e34e0c46ec53a715b1eb152ca74b339e19b03b6385f523628e631d8872` | `f32b74aaa32bba7fb3f9b4fbf1ce560505b12e4db1e03f9a6e966cb24a95c206` | `80f0d5fbb3918594ee19e052e7400677bd2cf79a85a6030d3d4abfe1122332e3` |
| `ec5-x1-891608-B6b-A` | `536790ad59797ced62c4476a066aacdb392ce7ef340a725ef42546636f00d270` | `8f53723507806857b0f40b20b30be725b5ea7ebd901c21750a038bd5db9b01bd` | `5fb25f41abebf45b922261374599002d010ba5bbcb44edce0f3a5a8ac04ebf8d` | `6a8c0f99903759ff43c25477c829a8f688f34042758bb0098be1b6c63b1e7e14` | `cebfaaf556429db37dfb5bfe9d8a6fe3808ea6f545e33fcffa0d57743175587f` |
