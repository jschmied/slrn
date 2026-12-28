# Exp E-C Phase B (`I-032`): results (2026-12-28)

Protocol: [exp-ec4.md](../../exp-ec4.md) (RFC #134 Phase B: convergence recipe
transfer and architectural 2x2 on the `I-030` core, `slot-factored` memory).
Executed on GB10 GPU from runner commit
`bbf20e901858148924729a32c6e819e715186bfa`.

- **Stage 1 receipts (`64` cells, `53 min`, `176,000` updates, `8` early stops,
  `rc=0`, `run == audit` byte-identical):**
  - Archive `i032-s1.tgz` SHA-256:
    `2588030509c9623944ca78be7fa471a93c3373cd7e82756e8ae36e08b306d588`
  - `run.jsonl` and `audit.jsonl` SHA-256:
    `1611790636491daec5f9e54e6e4faec7765eb85dd15393e62b9300efdaf94f0c`
  - Sorted 64-cell `name report_sha256` Stage 1 manifest SHA-256:
    `c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a`
- **Stage 2 receipts (`56` cells, `207 min` vs `214.91 min` projected,
  `672,000` updates, `s2run.rc=0`, `s2audit.rc=0`, `s2run == s2audit`
  byte-identical, bound to Stage 1 manifest `c3e837e5...`):**
  - Summary receipts archive SHA-256:
    `8fb5ba6c8913c598451f07ca66ef02f283ddfaf49a32f2e71b4c22f19854d7aa`
  - `s2run.jsonl` and `s2audit.jsonl` SHA-256:
    `75a80005dc6da48315dbf5834ad9a048303153c29fd08dc8ded19f5445151763`
  - Sorted 56-cell `name report_sha256` Stage 2 manifest SHA-256:
    `1fae126b89a5c59380ccb0bf561742a3c13a864891c2cd1d88fa9b89f35be92b`
  - Sorted 56-cell `name final_pt_sha256` manifest SHA-256:
    `3ac811364e517da7062d7a9b4f1a31b0423580fcfddc43c6990be3219f634fed`
  - `project.txt` SHA-256:
    `75f9c3982e4cab59483d12043a7ce94647dc91b88885b3bcf8fdfed8525105b6`

## Verdict (`[measured]`, `I-032`, Atlas status: `scoped-pass`)

- **Registered Stage 2 gate MET (`>= 7/8` fresh seeds `891601–891608` at
  `>= 99%` fresh `d1`/`d2` and `>= 95%` `d1–8` frozen transfer across all 8
  panels) on ALL FOUR forced-start arms, each at `8/8` (`100.0%` zero errors
  across every single fresh, transfer, and diagnostic panel):**
  - `B6b-B` (`220` params, tied recurrence + forced hop-0 slot `0`, privileged
    `B`): **`8/8` PASS** (`100.0%` on all 8 seeds).
  - `B0-start0-B` (`324` params, forced hop-0 slot `0`, privileged `B`):
    **`8/8` PASS** (`100.0%` on all 8 seeds).
  - `B0-start0-A` (`324` params, forced hop-0 slot `0`, strict answer-only):
    **`8/8` PASS** (`100.0%` on all 8 seeds).
  - `B6b-A` (`220` params, tied recurrence + forced hop-0 slot `0`, strict
    answer-only): **`8/8` PASS** (`100.0%` on all 8 seeds).
- **All three Stage 2 controls FAILED:**
  - `B0-B` (`324` params, unforced baseline, privileged `B`): **`4/8` FAIL**
    (passed `891601`, `891604`, `891605`, `891607` at `100.0%`).
  - `B0-A` (`324` params, unforced baseline, strict answer-only): **`2/8`
    FAIL** (passed `891601`, `891605` at `100.0%`).
  - `gru-cayley-B` (`1,020` params, width-12 GRU control, privileged `B`):
    **`0/8` FAIL** (`2/8` passed fresh `d1`/`d2` [`891602`, `891608`, both
    `1,536/1,536`], yet `0/8` passed frozen transfer; on unseen `Q8`, both
    fresh-passing GRUs hit `288/288` at `d1` and `d2` and then collapsed
    monotonically with depth through `d8`).
- **Control sanity checks (`56/56` cells valid):**
  - Both indexed controls (`indexed`, `obs-indexed`) scored `100.0%` across all
    `896` seed/panel sets (independently verified in `#6219`).
  - `wrong-table-same-branch`: `14–33/768` (`1.8–4.3%`, `< 50%`) on
    `unseen-Q8` and `4–16/1,152` (`0.3–1.4%`, `< 50%`) two-side total on
    `cf-algebra-route`.
- **Mechanistic separation (`48/48` Stage 2 linear cells):**
  - Every one of the `38` passing linear cells (`32` forced-start + `4` `B0-B`
    + `2` `B0-A`) executed start slot `0`, reached `8/8` round-trip, `8/8`
    canonical decoder, `0` branch truth-table errors, `0` halt truth-table
    errors, pairwise prototype minimum angle `98.17–98.20°` (regular 7-simplex
    geometry `arccos(-1/7) = 98.213°`), and `100.0%` (`0` errors) across all
    `d1–8` unseen `Q8`, `Z4xZ2`, `52`-loop, and counterfactual swap panels.
  - Every one of the `10` failing linear cells (`4` `B0-B` + `6` `B0-A`)
    executed a nonzero start slot (`1–6`) and decoded `0/8`.
  - Saved training trajectories inspected in the independent raw recount
    (`#6219`) showed that all `6` passing unforced `B0` cells executed slot `0`
    on `11,983–12,000` of `12,000` training passes, whereas each of the `10`
    failing `B0` cells did so at most once (`<= 1/12,000`).
- **Conditional `I-033` (Phase C / X1) eligibility met:** All four forced-start
  arms clear the `>= 7/8` prerequisite; `B6b-B` (the registered CLI default,
  tied at `8/8`) is selected for `I-033`.

## Stage 1 results (64 cells, dev seeds `891501–891504`, `3k` steps on `12k` schedule)

Stage 1 (`53 min` GB10 vs `60.03 min` projected, `176,000` total updates, `8`
valid `1k`-step early stops, `40` qualifiers) cleanly separated start-slot
selection from recurrence tying:

| Arm | Params | Qual (`/4`) | Early stops | `start == 0` | Fresh `d1` (`/1536`) | Fresh `d2` (`/1536`) | Min–max qual gap | Stage 2 status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B0-B` | `324` | `0/4` | `3` | `1/4` | `82–1536` | `105–1331` | `—` | Control |
| `B0-A` | `324` | `0/4` | `0` | `0/4` | `743–977` | `246–429` | `—` | Control |
| `B0-start0-B` | `324` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `3.678–4.423` | Advanced |
| `B0-start0-A` | `324` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `4.923–6.177` | Advanced |
| `B6r-B` | `324` | `1/4` | `3` | `1/4` | `176–1536` | `110–1536` | `4.557–4.557` | Screened out |
| `B6r-A` | `324` | `0/4` | `0` | `0/4` | `271–977` | `114–456` | `—` | Screened out |
| `B6b-B` | `220` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `4.559–4.563` | Advanced |
| `B6b-A` | `220` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `4.562–4.566` | Advanced |
| `B1-Urand-B` | `324` | `1/4` | `2` | `2/4` | `13–1536` | `112–1536` | `3.670–3.670` | Screened out |
| `B1-Urand-A` | `324` | `1/4` | `0` | `1/4` | `595–1536` | `185–1536` | `4.830–4.830` | Screened out |
| `B1-start-B` | `324` | `3/4` | `0` | `4/4` | `1536–1536` | `1339–1536` | `2.678–4.678` | Screened out |
| `B1-start-A` | `324` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `3.115–4.955` | Screened out |
| `B1-both-B` | `324` | `3/4` | `0` | `4/4` | `1536–1536` | `1345–1536` | `3.224–4.227` | Screened out |
| `B1-both-A` | `324` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `1.708–4.725` | Screened out |
| `B4-B` | `324` | `4/4` | `0` | `4/4` | `1536–1536` | `1536–1536` | `0.654–0.778` | Screened out |
| `B4-A` | `324` | `3/4` | `0` | `4/4` | `1536–1536` | `785–1536` | `0.142–0.164` | Screened out |

**Stage 1 notes (including `#6155` independent recount checks):**
- In the primary architectural 2x2, tied `B` rose from `1/4` (`B6r-B`, which
  qualified on `891501`) to `4/4` (`B6b-B`), while the other three forced-start
  contrasts rose from `0/4` to `4/4` (`B0-B` -> `B0-start0-B`, `B0-A` ->
  `B0-start0-A`, `B6r-A` -> `B6b-A`). All `16/16` forced-start Stage 1 fits
  scored `1,536/1,536` at both `d1` and `d2`.
- Recurrent-only arms (`B6r-B`, `B6r-A`) and `B1-Urand` missed the `3/4`
  screen. Three `B6r-B` seeds (`891502–891504`), three `B0-B` seeds
  (`891502–891504`), and two `B1-Urand-B` seeds (`891502`, `891504`) stopped at
  `1,000` steps under the pre-registered early-stop rule, so Stage 1 does not
  claim full-12k failure for those cells.
- Two unforced `+1` start-margin initializations without hardwiring hop `0`
  also qualified `3/4` (`B`) and `4/4` (`A`) on the `3k`-step dev screen:
  `B1-start` (adjusts the shared bias to give a `+1` initial slot-`0` logit
  margin) and `B1-both` (anchors the first QR column to `start`, sets `E = U`,
  `Q = U^T`, and zeros the entire bias; `slrn/ec4.py:352–363`). Neither was
  confirmed at `12k` updates. `B4-B` (`4/4`) and `B4-A` (`3/4`, carrying the
  occupancy loss) qualified with smaller margins (`0.654–0.778` and
  `0.142–0.164`).
- Fresh `d1`/`d2` floors alone yield the exact same `40` qualifiers, so the
  start-slot criterion did not drive the Stage 1 ranking.
- Locked Stage 1 ranking advanced top-2 per tier by qualifying count, min `d2`,
  and min qualifying `min_top2_gap`: Tier `B` selected `B6b-B` (`4.559`) and
  `B0-start0-B` (`3.678`); Tier `A` selected `B0-start0-A` (`4.923`) and
  `B6b-A` (`4.562`), plus mandatory controls `B0-B`, `B0-A`, and `gru-cayley-B`.

## Stage 2 results (56 cells, fresh seeds `891601–891608`, `12k` updates)

### Per-arm summary (`slot-factored` memory)

| Arm | Params | Gate (`/8`) | Fresh `d1/2` (`/8`) | Transfer (`/8`) | Fresh `d1` (`/1536`) | Fresh `d2` (`/1536`) | Pass `min_top2_gap` | Wrong-table (`Q8 /768`, `cfr /1152`) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `B6b-B` | `220` | `8/8` | `8/8` | `8/8` | `1536–1536` | `1536–1536` | `4.569–4.570` | `14–33`, `6–16` | **PASS** |
| `B0-start0-B` | `324` | `8/8` | `8/8` | `8/8` | `1536–1536` | `1536–1536` | `3.032–4.561` | `14–33`, `6–16` | **PASS** |
| `B0-start0-A` | `324` | `8/8` | `8/8` | `8/8` | `1536–1536` | `1536–1536` | `2.701–6.038` | `14–33`, `6–16` | **PASS** |
| `B6b-A` | `220` | `8/8` | `8/8` | `8/8` | `1536–1536` | `1536–1536` | `4.569–4.570` | `14–33`, `6–16` | **PASS** |
| `B0-B` | `324` | `4/8` | `4/8` | `4/8` | `228–1536` | `130–1536` | `0.854–3.444` | `17–33`, `6–16` | FAIL |
| `B0-A` | `324` | `2/8` | `2/8` | `2/8` | `536–1536` | `98–1536` | `0.327–2.921` | `17–33`, `5–16` | FAIL |
| `gru-cayley-B` | `1020` | `0/8` | `2/8` | `0/8` | `110–1536` | `64–1536` | `—` | `16–31`, `4–15` | FAIL |

Every one of the `38` passing Stage 2 cells (`8/8` each on `B6b-B`,
`B0-start0-B`, `B0-start0-A`, `B6b-A`; `4/8` on `B0-B` [`891601`, `891604`,
`891605`, `891607`]; `2/8` on `B0-A` [`891601`, `891605`]) scored **`100.0%`
(`0` errors)** on fresh `d1` (`1,536/1,536`), fresh `d2` (`1,536/1,536`), all
`8` transfer gate panels (`d4-h` `1,728/1,728`, `d4-a` `1,728/1,728`, `d4-r`
`672/672`, `Q8` `1,728/1,728`, `Z4xZ2` `1,728/1,728`, `latin` `1,728/1,728`,
`cf-a` `96/96`, `cf-r` `576/576`), and both diagnostics (`d4-midfork` `96/96`,
`cf-branch-only` `672/672`).

### Non-passing Stage 2 cells (`18/56`: `4` `B0-B`, `6` `B0-A`, `8` `gru-cayley-B`)

| Cell | `d1` (`/1536`) | `d2` (`/1536`) | `start` | `dec` | `d4-h` (`/1728`) | `d4-a` (`/1728`) | `d4-r` (`/672`) | `Q8` (`/1728`) | `Z4xZ2` (`/1728`) | `latin` (`/1728`) | `cf-a` (`/96`) | `cf-r` (`/576`) | `mf /96`, `cb /672` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ec4-s2-891602-B0-B` | `858` | `362` | `5` | `0/8` | `899` | `715` | `123` | `240` | `288` | `150` | `0` | `0` | `22`, `12` |
| `ec4-s2-891603-B0-B` | `228` | `130` | `3` | `0/8` | `0` | `0` | `0` | `46` | `0` | `100` | `0` | `0` | `0`, `2` |
| `ec4-s2-891606-B0-B` | `875` | `341` | `1` | `0/8` | `961` | `619` | `135` | `914` | `985` | `121` | `64` | `154` | `28`, `153` |
| `ec4-s2-891608-B0-B` | `958` | `352` | `4` | `0/8` | `288` | `288` | `0` | `217` | `749` | `117` | `0` | `1` | `0`, `8` |
| `ec4-s2-891602-B0-A` | `608` | `158` | `6` | `0/8` | `189` | `30` | `0` | `135` | `228` | `126` | `0` | `0` | `0`, `0` |
| `ec4-s2-891603-B0-A` | `575` | `98` | `5` | `0/8` | `190` | `147` | `0` | `97` | `203` | `96` | `0` | `0` | `0`, `0` |
| `ec4-s2-891604-B0-A` | `769` | `189` | `2` | `0/8` | `236` | `148` | `0` | `164` | `343` | `97` | `10` | `0` | `0`, `0` |
| `ec4-s2-891606-B0-A` | `536` | `208` | `6` | `0/8` | `352` | `130` | `11` | `94` | `202` | `105` | `0` | `0` | `3`, `0` |
| `ec4-s2-891607-B0-A` | `848` | `244` | `1` | `0/8` | `478` | `330` | `18` | `561` | `564` | `118` | `55` | `0` | `0`, `38` |
| `ec4-s2-891608-B0-A` | `563` | `220` | `2` | `0/8` | `534` | `283` | `24` | `175` | `236` | `100` | `1` | `1` | `0`, `0` |
| `ec4-s2-891601-gru-cayley-B` | `944` | `519` | `4` | `0/8` | `288` | `288` | `0` | `214` | `708` | `134` | `15` | `0` | `0`, `10` |
| `ec4-s2-891602-gru-cayley-B` | `1536` | `1536` | `0` | `8/8` | `818` | `745` | `160` | `822` | `832` | `822` | `96` | `44` | `54`, `151` |
| `ec4-s2-891603-gru-cayley-B` | `1536` | `1451` | `0` | `8/8` | `947` | `747` | `151` | `931` | `971` | `913` | `96` | `77` | `43`, `178` |
| `ec4-s2-891604-gru-cayley-B` | `1536` | `815` | `0` | `8/8` | `560` | `416` | `40` | `494` | `528` | `475` | `12` | `1` | `0`, `34` |
| `ec4-s2-891605-gru-cayley-B` | `110` | `64` | `7` | `0/8` | `72` | `3` | `2` | `13` | `23` | `79` | `0` | `2` | `1`, `0` |
| `ec4-s2-891606-gru-cayley-B` | `875` | `341` | `1` | `0/8` | `535` | `452` | `22` | `490` | `554` | `114` | `41` | `4` | `3`, `65` |
| `ec4-s2-891607-gru-cayley-B` | `843` | `435` | `5` | `0/8` | `698` | `615` | `101` | `213` | `288` | `139` | `0` | `0` | `1`, `10` |
| `ec4-s2-891608-gru-cayley-B` | `1536` | `1536` | `0` | `8/8` | `1061` | `910` | `211` | `1069` | `1056` | `1079` | `96` | `93` | `58`, `208` |

Notably, the two `gru-cayley-B` seeds that cleared fresh `d1`/`d2` at
`1,536/1,536` (`891602` and `891608`) also scored `96/96` on `d2`
`cf-algebra-answer` and `288/288` at both `d1` and `d2` on `unseen-Q8`, but
collapsed monotonically beyond training depth (`891602` `Q8` `d3..d8`:
`222/288`, `24/288`, `0/192`, `0/192`, `0/96`, `0/96`; `891608` `Q8` `d3..d8`:
`240/288`, `146/288`, `54/192`, `42/192`, `7/96`, `4/96`), whereas all `38/38`
linear cells that cleared `d1`/`d2` transferred at `100.0%` through `d8`.

## Independent audit and CPU replay notes (`#6155`, `#6218`, `#6219`)

- Independent raw recount (`#6219`) verified all five archive part hashes, all
  `64` Stage 1 directories, all `56` Stage 2 plans (binding `c3e837e5...` and
  `bbf20e9`), `172,032` fresh examples, `387,072` single and `215,040` paired
  transfer/diagnostic rows, `107,520` wrong-table side scores, and `896`
  indexed control sets with zero blocking findings.
- **CPU frozen replay caveats (separate from byte-identical GB10 `run ==
  audit`; GB10 counts preserved as recorded):**
  - All `48/48` linear Stage 2 cells matched every decision and address on CPU
    replay.
  - `gru-cayley-B` `891601` wrong-table `unseen-Q8-k16-d8` row `60` had an
    exact CPU top tie at step `8` (`5` vs `6`), giving `-1` on CPU vs `6` on
    GB10 (`25/768` vs `26/768`, safely `< 50%`); `gru-cayley-B` `891608` fresh
    row `2142` differed only at post-stop addresses `13–14` after stopping at
    step `1`. No gate changed.
  - Across `32/56` Stage 2 cells (`35/64` in Stage 1), CPU SVD singular-value
    and angle diagnostics drifted slightly beyond the runner's `1e-5`
    tolerance (max Stage 2 deltas `3.052e-5` and `0.001023°`; Stage 1
    `3.44e-5` and `0.001035°`), while all discrete probes and occupancies
    matched exactly.

## Scope caveats

1. **Memory store (`slot-factored`, no M8b edge claimed):** Stage 1 and Stage 2
   ran on `slot-factored` memory per `docs/exp-ec4.md`. Optional Stage 2b
   certified dual-`m8b` parity (`84.23 min` projected per 8-seed arm in
   `project.txt`) is deferred/unrun and out of current scope; `I-032`
   establishes reliable zero-gradient unseen-algebra transfer on
   `slot-factored` cartridges, not an M8b advantage.
2. **Explicit hop-0 prior:** All four Stage 2 passing arms (`B6b-B`,
   `B0-start0-B`, `B0-start0-A`, `B6b-A`) enforce hop-0 slot `0`
   architecturally. On the `3k`-step dev screen, both unforced `+1`
   start-margin initializations—`B1-start` (shared-bias `+1` slot-`0` logit
   margin) and `B1-both` (QR column-`0` anchored to `start`, `E = U`,
   `Q = U^T`, zero bias)—also reached `3/4 B` and `4/4 A` without hardwiring
   hop `0`, but neither was advanced past the locked top-2 Stage 1 screen and
   neither was confirmed at `12k` updates in Stage 2.

## Verified 56-cell Stage 2 receipt hashes (`manifest 1fae126b...`)

| Cell | Gate | `report.json` SHA-256 | `final.pt` SHA-256 |
| --- | --- | --- | --- |
| `ec4-s2-891601-B0-A` | `PASS` | `79012647d2619bab2df6b1d060ab01bb40655f59aeb5cb4574125c1131cbc649` | `a0c44e5a1631483bed06bef2dd7f1882b66cae47f1f31dd865bb244e7ba12b8b` |
| `ec4-s2-891601-B0-B` | `PASS` | `65e3636431f3589d9678f00fbcb434e5bcb4406f49f572d79677a72114d5f9df` | `e7b9038a899c33246d6b6237d73a5dc9a7b30d9fbc7d1db69a228ed07f55c2d7` |
| `ec4-s2-891601-B0-start0-A` | `PASS` | `cf0cdfa7ce62f10f18b104ac2480ba5e9106b0f5b275da28946f2cf8568e001d` | `551cc4ec9852011f580df0b946f44d16352dc6c6e5ae6adf1c7543ddee9fdb27` |
| `ec4-s2-891601-B0-start0-B` | `PASS` | `26c0e42ec34602e652b1e1d78862ed908eec79b1d59ce783242611983954faee` | `7a1e018e5f01811af8114556a8c56a189bc4b1f4565ab60cd8bff226ad86a8fc` |
| `ec4-s2-891601-B6b-A` | `PASS` | `4500821d1f4375bad51dc680d06840fa540f31388a4bc32e92862767fa55f681` | `03f8254c60fe8ba8b09a173c3f9d61abb4e8d3315578acbbad07afcb8aaec69b` |
| `ec4-s2-891601-B6b-B` | `PASS` | `f749e4b0b4b28622ce8e5fbf4288d140486d133b932f2e601d58fcb1f4404f4c` | `10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d` |
| `ec4-s2-891601-gru-cayley-B` | `FAIL` | `0b8998d710ed5c56c53aa66e7a42091a6ff5916b4a5b0395d784a493c4128302` | `9bec993619f1269f1d5f27fe8db4dfd3394c4cb4e141b8be4cee3aa04e66f04e` |
| `ec4-s2-891602-B0-A` | `FAIL` | `2c0585d3e4a9e3768bce37987790303896ddd453ea066866b3572ebed92c2f4b` | `70b1ece2fe70f650cd4dfbaffff985f920b2d0161b8f691167e88f7d5cbcef35` |
| `ec4-s2-891602-B0-B` | `FAIL` | `61fa89d0b9f4b4684709ba4e2ca9392eb06755fb13d25ccfb177bdae6b458d5f` | `b906b8e1328326dec6e43590cd33aa3dcbfaffada779218582f68a0ff70a2574` |
| `ec4-s2-891602-B0-start0-A` | `PASS` | `f9cdaf1bacfc3cc3ebdca2e2f909472fddfbbc514eb9fbd80258551df2ef4e75` | `fe2e16c5683be1847ea46e820941c39d3c7ec5c598ba61c5cd1756d0ceaa5b18` |
| `ec4-s2-891602-B0-start0-B` | `PASS` | `b3fbd1f49a92e4d7a9c738540247cbf5f8bce72ca67e09045165c24428c995ab` | `2d369a2aa481ec664b514babdaabd5e9de9688cc41f4ebf1a64c37a64925de86` |
| `ec4-s2-891602-B6b-A` | `PASS` | `c7edf59abd5efaed6f619250daf27d494e5d63af8c803de8d986fa8c9da8aa56` | `927f076fc92c53b0299dd7a0f8bee33b3e29e5f216d90187eea2a4a1bf718fa9` |
| `ec4-s2-891602-B6b-B` | `PASS` | `525726fcb4c0fbed164f0d9958043835ddb95af2cefab7a79f948c439be2f745` | `3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa` |
| `ec4-s2-891602-gru-cayley-B` | `FAIL` | `2ed8acded136cd082d861ca4a96ca226d6b8cc429cde9e6643f82c463c1f1128` | `e98bf57730f40e58c2283e7b7db36a15560c3a71fb5ff7c98ee5e5c67cd1ea37` |
| `ec4-s2-891603-B0-A` | `FAIL` | `4bcd209a5422fac9f9ff54863318b1f8e4fc16dbdaae9968046fe17cd7319bbd` | `c00a5363a9e6a89678535eb907121854184803200f14c05c019a07346b99956d` |
| `ec4-s2-891603-B0-B` | `FAIL` | `a0a8895b89fbb5591b66f1b4b1019e4fb6624c90131352e989c74ae7b5dbe128` | `4ceb83c7f280e97f26dee2649e487c3e3642b2f8f3176985e0fb58d86727ebf7` |
| `ec4-s2-891603-B0-start0-A` | `PASS` | `726c34b63e514d59b15e01b23f108a49e776023c668ff6d1638aaa5748c173d4` | `2c12b500c861401b415a48026837eafebd17f4fe8079c84bf58612b6bac3daa4` |
| `ec4-s2-891603-B0-start0-B` | `PASS` | `544ec2ab2f50d87cf0cbbe90c2e237c8715c224b6fd25402cfad20095eb1df46` | `e1d0da083d04ea82612f54ffa96e46bed0891ecbd77eaee18fbb18226299603d` |
| `ec4-s2-891603-B6b-A` | `PASS` | `2bf0eb5b5fc5c94d42adb650ab5127fae50cb196820f9569ec2adb33f9c110b0` | `bee8d19756a1ad25a0349cc876195da248bfece5c4e217947379d65f7ba61cdd` |
| `ec4-s2-891603-B6b-B` | `PASS` | `90511637ed6442a12c59c58d12b36972cbef9f95308cb40929f3743e19c09d0d` | `f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1` |
| `ec4-s2-891603-gru-cayley-B` | `FAIL` | `bcd035994f20c22d32d4ad852504bba02a34029e50cc112a726f70cc93f1513a` | `0d047785339460539685ec041f828f9ead17657c0f4ba17a44ca8563b03a1e04` |
| `ec4-s2-891604-B0-A` | `FAIL` | `f745eac32673b39209e4a2f3e032cbbe4e6e5f0b312331798682765bb618be2b` | `ec132b3fa2d095ce6bdf1043183ce8013a849dfa52ca3846d4cf467b32e890ec` |
| `ec4-s2-891604-B0-B` | `PASS` | `80cc9fdf73bea4ff6ea3644cff5d3833ce45dcd466aa9553b132c14797f0a659` | `06d82c208e6721d394ac1d00755647e48a5e1535c09f3d2e0303dd89be9688ab` |
| `ec4-s2-891604-B0-start0-A` | `PASS` | `8fc86064edce1dc90047f2011ac0774e655d5af76b85729f8d1507e372fc7835` | `80b96e691fc7f1f0b66bc8a807cc90fa01bb40f3fb4302ef93c8aa5c1140a106` |
| `ec4-s2-891604-B0-start0-B` | `PASS` | `2683650852b5e5d52c34f6ea74ecb080c43b712f16b8ea4832b5b992f51ff061` | `7845826b738ebe723c8b3662bb13de43424bfe476327281e70cf81ef6481797a` |
| `ec4-s2-891604-B6b-A` | `PASS` | `2e36c925b1afda63d2901c8482420a670fe899ea7ea21b2967c862be7675bb49` | `b52ce411049ecf549f37ddce3c8c16815172bc93f736bfe307544eb9a2f880c6` |
| `ec4-s2-891604-B6b-B` | `PASS` | `06e19296a7414d5cab71e312888d54b5ecbce622285a8ecdf0946082e8ffc93a` | `7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395` |
| `ec4-s2-891604-gru-cayley-B` | `FAIL` | `aeb73d467cdf12a04562c3926cb394283d565b013c9db83c671f7edf8b7b4183` | `bca65b92a5fba65eb574e35024ee58a02411ce0ef71d9bd516d8d99a2d8cd5be` |
| `ec4-s2-891605-B0-A` | `PASS` | `25d432fff04f672f314a862956da432e8a04d8833f273d5e574bc30b3cddbc87` | `76e51940376386faf0074d17635573d6db6647c452d4feaeded448fcd9385d74` |
| `ec4-s2-891605-B0-B` | `PASS` | `1c340e6beaa366ba52281c3da1e760bc021945104247d5a08618ba85c95c4334` | `01cb0800005d8ba892122f7915bad6dd676ef67770fdd1e14ffcc0a8f5269630` |
| `ec4-s2-891605-B0-start0-A` | `PASS` | `0134831191767af7ea9bebdf139fc03d3b2557e212c4138932121e47b44c9deb` | `2873535dadb67c7fd7c82233cbdb08ffbd17c9009529a0fbd49131fed89a18f8` |
| `ec4-s2-891605-B0-start0-B` | `PASS` | `041f5391eaf050ad95a63eca979c2f423f17593f0fa4db393f5c3f22de3ac3ef` | `3d7b5edba2f96b0f7aa5019f269457822d7cabc037bbb68d960fecc0f9574598` |
| `ec4-s2-891605-B6b-A` | `PASS` | `e643e347aeed51a90ef18076643c5a563bebccc1bcc2d8532a9eed2bf271d8c1` | `8db9a221ca1baf3722975185a7e22692b9ddcedf6dd9f02dc89b83ddf6da8328` |
| `ec4-s2-891605-B6b-B` | `PASS` | `6a02c2d96dbcb7ae64ff8e2897d592b133be4723ecf648ebd2c8e661066c2361` | `175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc` |
| `ec4-s2-891605-gru-cayley-B` | `FAIL` | `17f5da4f5ab824bc6f9755572cc93b2c295c6ca3deaa2fab52c766275fc010e1` | `5e0ce40f9792094ba40750abb930146e4229c3dc3d96226a854f74545aa61a76` |
| `ec4-s2-891606-B0-A` | `FAIL` | `fd5d7f7aa17f4777b663596062b103ff9475b12c5fd0efaf0d3492ed8ee97f9a` | `b270c6a28cf1759337e8adda8c201b5c5f85a2ae8e52de5501a39f90586c9b7d` |
| `ec4-s2-891606-B0-B` | `FAIL` | `539364ad9e23059f7ad95194e8165fac6d94d08bacb4a0304e3fdfba9b56466d` | `1bd22d784afb8c0c2e869b516e9738418f1ba7e0328365e83f0348abe9d75ddd` |
| `ec4-s2-891606-B0-start0-A` | `PASS` | `8264a2e2e32eb85a8140c8db3cfca53052169d3cd33172db689a3a5977cfae46` | `8b8be5a152b3a5ffe5ed404adbc0923fe75a85f285af5362cc3f7919058e570d` |
| `ec4-s2-891606-B0-start0-B` | `PASS` | `6c2b8ab329e951263c31851b8d889c41e5f07b902beb349d8a79b5ec167ab687` | `019a2bd5b47a31ac86e582a8bd49e5db6985a36ed963ec7a371332aa8e8e9695` |
| `ec4-s2-891606-B6b-A` | `PASS` | `62f293065eda5e5f0bd8afc0d1ff814af6b54d3b69286a6518bdd659361903aa` | `2534ed1d125bdb76d8e35adad4181b15e9595327e87bfc8b908c93ad3da05ac7` |
| `ec4-s2-891606-B6b-B` | `PASS` | `b9173660f7abd79e99aa7690f0de3e2f327329b727d2c35d015c03e1e1b4f8ef` | `f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86` |
| `ec4-s2-891606-gru-cayley-B` | `FAIL` | `0ac49c6d92b0b033e7f9cabc3329647a75071da9fd86de8634b29986c39cfb71` | `19147d23e6feb7ebd140a1084ddd029330099e1d45c5f7a44d76b8f3bc18e4a8` |
| `ec4-s2-891607-B0-A` | `FAIL` | `3bc1637589813649ff40de3dba8fedc7eadfc1b7c22472f14c946cdf786db93f` | `7d4ddd03ac0256762c5fe1ae800165e647f62a6bcb9d9aad08c099a863d2b107` |
| `ec4-s2-891607-B0-B` | `PASS` | `48faef3aee5c48335e541d0c128922d53b710e44b6272edabf9fa4dd7edf0d4a` | `73c7e4b92099d4fb1dfeafb523361ab347f040f1a2f8bdc6950e6d9e59729d9f` |
| `ec4-s2-891607-B0-start0-A` | `PASS` | `9d2f406d660f38c55db254a840ce00e25e228425d892edb71be49b27b8ab90e1` | `03588f8db8a9a670efce756826f38684ea5dbcb3ffcba20afd3843343ec9591f` |
| `ec4-s2-891607-B0-start0-B` | `PASS` | `5419065a7eb5ea79b6bab4f726aa06b6db3753712a02552cade9beb13d234d6f` | `9cc99062c46030fe1d1928faae57c4e3e0d234a5f5c535562a95dea8e90b083f` |
| `ec4-s2-891607-B6b-A` | `PASS` | `c5fa97d72e6b8d3c9b3c3eb28dc90b4e25df282b0bb47c8d2671c08804e5b0f8` | `80f0d5fbb3918594ee19e052e7400677bd2cf79a85a6030d3d4abfe1122332e3` |
| `ec4-s2-891607-B6b-B` | `PASS` | `092fa84a1f12a3458228f7ab0a08386eb8e3e42d9cd208449e47cb3eae4a918e` | `77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d` |
| `ec4-s2-891607-gru-cayley-B` | `FAIL` | `fe6eb5fcf93fd1f2697cc7797a52668a3f1acba3d802d504ce9f993609f9dcf0` | `550c261be5292db9d6792939254cb072c099e12c1a8dbbcd83ecf94b89e298df` |
| `ec4-s2-891608-B0-A` | `FAIL` | `f40c6a6c85d3cc69b363155499f665ed2d00f828d229ac83dec8641a2c59ac18` | `0d58eb85de676e57762d003d646bbb37b4d19aedd46cce2c7cbd699f29a1b770` |
| `ec4-s2-891608-B0-B` | `FAIL` | `550a8cb46390b82079b009b4fac2ab5e512d62347b7219b0791808280dcd6ae4` | `2b2d76407445984f843a35d99507f1c8567bea3826a3c8d258f9375e91d19f25` |
| `ec4-s2-891608-B0-start0-A` | `PASS` | `0dfba2abfc558247ab68e169896e3ae61b846495fe79ab84cf5152ad3519e42c` | `164fa3cf6a4f59404a5e76e67516edfdbad605eac8f778056a4b656d005c0fe0` |
| `ec4-s2-891608-B0-start0-B` | `PASS` | `f9b9c0eb4a48f602d5a61cc3b457e5ffc1b6daf5a263daf6ca0f5ea89271c530` | `74888e479dd41bb61011e2ca1cb92253bf7490cf1acf005fbf393f57186d146f` |
| `ec4-s2-891608-B6b-A` | `PASS` | `d88bf59b11487d25d881cbcce74287e43774d9044014b1bdaa00ac925c58e43a` | `cebfaaf556429db37dfb5bfe9d8a6fe3808ea6f545e33fcffa0d57743175587f` |
| `ec4-s2-891608-B6b-B` | `PASS` | `52ba5b8d6efec5921de5a474e1e889cca696d2160ee7ea74ef987fbe3ccd6e8e` | `7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3` |
| `ec4-s2-891608-gru-cayley-B` | `FAIL` | `d2cc41fd517bb186f8c8fc2d5239c2c1e42bfb28a366fb84bef298920e05cd44` | `c827f615422442086a4e5280f3299b077b9d5c1d3865fb2ae121116fdde1d540` |
