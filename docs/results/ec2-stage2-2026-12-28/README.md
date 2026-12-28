# Exp E-C Phase 1 Stage 2 (`I-030`): results (2026-12-28)

Protocol: [exp-ec2.md](../../exp-ec2.md) (RFC #134 Phase 1 Stage 2, unseen
order-8 algebras via certified 64-record M8b Cayley cartridges). Executed on
GB10 GPU from runner commit `44f663a050d7290f823f256f0a7554270587d274`
(`slrn-ec2-run`, `222 min`, `rc=0`, standalone `verify rc=0`,
`run.jsonl == audit.jsonl` byte-identical across all 16 cells).

- **Verified receipts:** `i030-evidence.tgz` SHA-256
  `bd8a4f3ec053901e6f0d48e0f7be9c941cc557879f0f9231c76ec1071562686f`
  (`SHA256SUMS` `ae46ca11665e5a36c834f770b77735f95a7aa3cb2101e16a348d1c75f6e39571`);
  `i030-final-pt.tgz` SHA-256
  `49cf8f7b502b969eaca6574972b24b6403e6206329c42ab42efe0c93626a8c4d`
  (`FINAL-SHA256SUMS` `a258a815d829d4e83cae424f8126be4d2c0067f7d2aeea2f8fa111463b03e4a7`);
  `run.jsonl` and `audit.jsonl` SHA-256
  `584b4c23b2d16adf5ee06a4b6ab07bbe2a01d4a24c7209ab042631e256ff6b2d`
  (byte-identical); sorted 16-cell `name report_sha256` manifest SHA-256
  `22763ebc6848deaf879ec810ff3122bf8c3a6fb8649e52b1c23253c9c5384aa1`;
  `project.txt` SHA-256
  `f789559509239b1ff73bd2c77120e19d80f9aaa1dc0c7e8938fbb3c5f39409aa`.
  (Per-panel `.npz` arrays remain on GB10 and were verified there by
  `slrn.ec2_run verify`, matching `run.jsonl` byte-for-byte.)
- **GB10 throughput projection (`project --device cuda`):** `230.05 min`
  projected (`60.06 min` train + `169.99 min` eval, `192,000` total updates;
  actual wall time `222 min`). Evaluation time was dominated by `172`
  64-record M8b `M_op` operations per cell (`172 x 3.6011 s = 619.39 s` build
  only; `625.27 s/cell` including op prep, certification, and forward).

## Verdict (`[measured]`, `I-030`, Atlas status: `closed-negative`)

- **Registered Stage 2 gate NOT MET (`0/4` arms passed `>= 3/4` seeds under
  certified dual `m8b`):**
  - `cayley-B` (`324` params, privileged `B`, train groups + 130 non-associative
    loops): **`1/4`** seeds (`891501`) — **FAIL**.
  - `group-only-B` (`324` params, privileged `B`, train groups `{D4, Z8, Z2^3}`
    only): **`1/4`** seeds (`891501`) — **FAIL**.
  - `cayley-A` (`324` params, strictly answer-only): **`0/4`** seeds — **FAIL**.
  - `gru-cayley-B` (`1,020` params, width-12 GRU control): **`0/4`** seeds —
    **FAIL**.
- **Control sanity checks (all `16/16` cells valid):**
  - `indexed` and `obs-indexed` controls hit `100.0%` on every panel.
  - `wrong-table-same-branch`: `15–34/768` (`2.0–4.4%`, `< 50%`) on `unseen-Q8`
    and `6–20/1,152` (`0.5–1.7%`, `< 50%`) two-side mean on `cf-algebra-route`.
  - Every `m8b` cartridge build passed certification across all 16 cells (exact
    receipt maxima: `max_abs_err = 2.5033950805664062e-06 < 1e-4`,
    `max_cond = 42.555747985839844`, `all_active = true`, `ids_exact = true`).
- **Bimodal distribution across seeds:** Both passing fits
  (`891501-cayley-B` and `891501-group-only-B`) cleared **`100.0%` (`0`
  errors)** across `d1–8` on **all eight gate panels** (`d4-bridge-heldout`
  `1,728/1,728`, `d4-bridge-cf-answer` `1,728/1,728`, `d4-bridge-cf-route`
  `672/672`, `unseen-Q8` `1,728/1,728`, `unseen-Z4xZ2` `1,728/1,728`,
  `unseen-latin` `1,728/1,728`, `cf-algebra-answer` `96/96`,
  `cf-algebra-route` `576/576`) plus both diagnostics (`d4-bridge-midfork`
  `96/96`, `cf-branch-only` `672/672`) under frozen zero-gradient dual `m8b`
  swaps. Notably, `891501-group-only-B` saw zero non-associative loops during
  training yet achieved `100%` on the sampled `d1–8` panel covering `52`
  loops overall (`1,728/1,728`; `43` distinct loops sampled at `d8`). The
  remaining `14` fits missed the `95%` gate widely (with two partial
  single-family exceptions: `891504-group-only-B` cleared `d4-bridge` at
  `100%` while missing `Q8`/`Z4xZ2`/`latin`, and `891502-group-only-B`
  cleared `unseen-Z4xZ2` at `1,728/1,728` while missing `D4`/`Q8`/`latin`).
- **Store comparison (`M8b` candidate only):** All five neural memory
  configurations (`m8b`, `m8b_slot_factored`, `m8b_slot_dense`,
  `slot_factored`, `slot_dense`) **matched on joint and pair-joint counts and
  gate outcomes** across all `16/16` cells (across `1,792` panel records there
  was one single-side answer-only difference: in `ec2-O8-891503-cayley-B`
  `d4-bridge-cf-route-k16-d5` side A, `m8b` scored `32/96` answers vs `31/96`
  for each other store, with all five tied at `24/96` A joint and `1/96`
  pair-joint), giving **no evidence of an M8b gate advantage**. At
  `K_op = 64`, `slot-factored` (`2,688 B`, `0.0 ms` op build) is smaller and
  far faster to build on GB10 than `m8b` (`3,456 B`, `3.6011 s`/build via
  64-step sequential dual writes), while `m8b` is `7.8x` smaller than
  materialized `slot-dense` (`26,880 B`).

## Full 16-cell results (all 5 neural stores matched on joint/pair-joint counts)

| Cell | `d4-h` (`/1728`) | `d4-a` (`/1728`) | `d4-r` (`/672`) | `Q8` (`/1728`) | `Z4xZ2` (`/1728`) | `latin` (`/1728`) | `cf-a` (`/96`) | `cf-r` (`/576`) | `cf-br` (`/672`) | `wt` (`Q8 /768`, `cfr /1152`) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `891501-cayley-B` | `1728` | `1728` | `672` | `1728` | `1728` | `1728` | `96` | `576` | `672` | `26`, `14` | **PASS** |
| `891502-cayley-B` | `706` | `455` | `63` | `717` | `697` | `134` | `67` | `55` | `121` | `27`, `12` | FAIL |
| `891503-cayley-B` | `679` | `387` | `52` | `123` | `290` | `122` | `6` | `1` | `4` | `18`, `13` | FAIL |
| `891504-cayley-B` | `153` | `75` | `0` | `201` | `318` | `120` | `0` | `0` | `7` | `19`, `10` | FAIL |
| `891501-group-only-B` | `1728` | `1728` | `672` | `1728` | `1728` | `1728` | `96` | `576` | `672` | `26`, `14` | **PASS** |
| `891502-group-only-B` | `288` | `288` | `0` | `280` | `1728` | `139` | `14` | `0` | `19` | `28`, `10` | FAIL |
| `891503-group-only-B` | `212` | `183` | `0` | `166` | `321` | `108` | `0` | `0` | `2` | `29`, `20` | FAIL |
| `891504-group-only-B` | `1728` | `1728` | `672` | `294` | `288` | `125` | `0` | `0` | `17` | `24`, `6` | FAIL |
| `891501-cayley-A` | `452` | `390` | `0` | `237` | `448` | `114` | `26` | `0` | `0` | `24`, `9` | FAIL |
| `891502-cayley-A` | `334` | `249` | `0` | `419` | `379` | `100` | `48` | `0` | `5` | `23`, `8` | FAIL |
| `891503-cayley-A` | `443` | `394` | `0` | `193` | `463` | `98` | `4` | `0` | `0` | `34`, `9` | FAIL |
| `891504-cayley-A` | `446` | `323` | `13` | `449` | `705` | `118` | `19` | `16` | `4` | `24`, `10` | FAIL |
| `891501-gru-cayley-B` | `288` | `288` | `0` | `220` | `652` | `123` | `9` | `0` | `10` | `29`, `12` | FAIL |
| `891502-gru-cayley-B` | `288` | `288` | `0` | `250` | `578` | `128` | `4` | `0` | `14` | `33`, `14` | FAIL |
| `891503-gru-cayley-B` | `428` | `202` | `32` | `133` | `196` | `129` | `0` | `0` | `3` | `23`, `11` | FAIL |
| `891504-gru-cayley-B` | `627` | `438` | `53` | `570` | `628` | `505` | `46` | `23` | `60` | `15`, `6` | FAIL |

`d4-bridge-midfork` (`/96`): `96` on `891501-cayley-B`, `891501-group-only-B`,
and `891504-group-only-B`; `21` on `891504-gru-cayley-B`; `11` on
`891502-cayley-B`; `4` on `891503-cayley-B`; `0` on the remaining `10` cells.

## Post-hoc diagnostic on training-distribution convergence (separate from gate)

*(Post-hoc diagnostic from `#6071`, independently reproduced on CPU from the
16 frozen `final.pt` checkpoints in `i030-final-pt.tgz` with zero updates.
The registered gate remains failed. This evidence rules out a transfer-only
explanation for the 14 failing fits; it does NOT exclude an additional
transfer deficit and does NOT establish the cause of poor fitting.)*

Using `44f663a` `slrn/ec2.py` with training stores (`slot` graph +
`slot-factored` op) at `K = 12`, each frozen `final.pt` was evaluated on 32
replayed training batches (`np.linspace(0, 11999, 32, dtype=int)`) and 32
fresh same-distribution batches (`steps 12000–12031`, matching seed and
`group_only`, `96` examples/batch = `1,536` per depth per split). Last-25
logged composite trace losses (`trace.jsonl`; note `A` and `B` optimize
different objectives, so trace loss alone is insufficient) and descriptive
post-hoc `s_q = argmax(query_proj(h_1))` distinct-slot counts after hop 0
(endpoint observation only; does not establish causality) are also reported:

| Cell | Last-25 trace median | Replay `d1` (`/1536`) | Replay `d2` (`/1536`, `ans / rt / st`) | Fresh `d1` (`/1536`) | Fresh `d2` (`/1536`) | `s_q` after hop 0 (`/8`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `891501-cayley-B` | `0.072` | `1536` | `1536` (`1536 / 1536 / 1536`) | `1536` | `1536` | `8/8` |
| `891502-cayley-B` | `2.483` | `879` | `293` (`345 / 914 / 1025`) | `805` | `317` | `6/8` |
| `891503-cayley-B` | `2.449` | `712` | `260` (`349 / 878 / 1001`) | `723` | `250` | `5/8` |
| `891504-cayley-B` | `2.475` | `630` | `241` (`313 / 852 / 1003`) | `628` | `282` | `5/8` |
| `891501-group-only-B` | `0.072` | `1536` | `1536` (`1536 / 1536 / 1536`) | `1536` | `1536` | `8/8` |
| `891502-group-only-B` | `1.664` | `1536` | `847` (`920 / 847 / 958`) | `1536` | `857` | `8/8` |
| `891503-group-only-B` | `2.011` | `1145` | `387` (`467 / 873 / 989`) | `1159` | `360` | `5/8` |
| `891504-group-only-B` | `1.990` | `1309` | `734` (`808 / 883 / 996`) | `1289` | `749` | `8/8` |
| `891501-cayley-A` | `1.747` | `979` | `386` (`470 / 746 / 875`) | `976` | `376` | `7/8` |
| `891502-cayley-A` | `1.896` | `746` | `253` (`378 / 683 / 872`) | `711` | `239` | `6/8` |
| `891503-cayley-A` | `1.746` | `971` | `289` (`384 / 676 / 872`) | `942` | `290` | `6/8` |
| `891504-cayley-A` | `1.688` | `992` | `408` (`493 / 787 / 937`) | `996` | `387` | `7/8` |
| `891501-gru-cayley-B` | `2.239` | `979` | `482` (`573 / 897 / 1009`) | `976` | `417` | `7/8` |
| `891502-gru-cayley-B` | `2.204` | `1011` | `365` (`455 / 880 / 1011`) | `949` | `365` | `4/8` |
| `891503-gru-cayley-B` | `2.439` | `652` | `266` (`344 / 880 / 1000`) | `613` | `307` | `7/8` |
| `891504-gru-cayley-B` | `0.430` | `1536` | `952` (`952 / 1536 / 1536`) | `1536` | `988` | `4/8` |

Every failing fit already scored `241–952/1,536` on replayed `d2` (`239–988`
fresh), and `12/14` also missed `95%` on replayed `d1`. Even
`891504-gru-cayley-B`, which solved `d1` (`1,536/1,536`) plus `d2` route and
stop (`1,536/1,536`), got only `952` replay and `988` fresh `d2` answers.

## Memory, parameter, and GB10 implementation-timing accounting (`K = 16`, FP32)

- **Core weights:** `ProgrammableCayleyCore` = `324` params (`1,296 B`);
  `GRUCayleyCore` = `1,020` params (`4,080 B`). Peak GPU training memory:
  `35.9 MB` (`cayley-*`) / `36.5 MB` (`gru-cayley-B`); actual per-cell wall
  times `193.6–227.0 s` train and `622.8–630.7 s` eval.
- **`M_graph` (`K = 16`):** `m8b` = `20,928 B` (`48x109`) matrix + `3,072 B`
  retained keys (`24,000 B` live) vs `slot` `10,048 B`.
- **`M_op` (`K_op = 64`) and GB10 `K=16, B=96, d=8` panel implementation
  timings (`project.txt`):**
  - `m8b`: `3,456 B` (`96x9`), `864` read MACs; `graph_build 79.4 ms`,
    `op_build 3,601.1 ms`, `op_cert 28.6 ms`, `forward 5.4 ms`.
  - `m8b_slot_factored`: `M_graph = m8b` + `M_op = slot-factored` (`2,688 B`,
    `96` MACs + `64` products); `op_build 0.0 ms`, `forward 5.1 ms`.
  - `m8b_slot_dense`: `M_graph = m8b` + `M_op = slot-dense` (`26,880 B`,
    `6,144` read MACs); `op_build 0.0 ms`, `forward 5.0 ms`.
  - `slot_factored` / `slot_dense`: `graph_build 0.0 ms`, `forward 4.4 / 4.5 ms`.
  - `obs_indexed` (CPU NumPy, early exit): `456 B`; `table_pack 0.0 ms`,
    `forward 0.38 ms`, total incl. graph/key prep `0.58 ms`.

## Verified 16-cell receipt hashes (`manifest 22763ebc...`)

| Cell | `report.json` SHA-256 | `final.pt` SHA-256 |
| --- | --- | --- |
| `ec2-O8-891501-cayley-B` | `de6f4a6ea59bf40abc21503ae7d37f568f2dd6f1f83e08b481d9d5ca155661c5` | `2f716f7280d4c492cf2a7811123e1cd60ef5969a28090d8944786114fa5675f8` |
| `ec2-O8-891501-cayley-A` | `721d16499303be72999d0f068e5c53752b43a9d01f3a08a04880843a7536cc48` | `5fc50ef2cee68756950109032d0e0fc7fe9e89649875d6f266de2a471f7811a1` |
| `ec2-O8-891501-group-only-B` | `302ff32f19898deb79716f595e716885ef99a374ff6e466dd391df39a45d0541` | `5afb5ac4a3e6e613493e1c81015a850cc583af5c72d70b47a4f367083637915d` |
| `ec2-O8-891501-gru-cayley-B` | `11df0d5427518a3bb3e382e546879d969bfbfddbb8e0f5af24befdf9a88688b7` | `9f45bead10cb3d6f138bc4a15c248bc929714aadf49f27ef650d3034ac118f87` |
| `ec2-O8-891502-cayley-B` | `f928b8000018b8e8477e218564728bcf531702fb6cf25868f136b69e89d5fc03` | `10eb9b47a93306c7253fbd54e2e068eee1a183fd988a6ac5b1d1590e7ad883ea` |
| `ec2-O8-891502-cayley-A` | `ce8cc47858615cf42ab8e5f0026dc061757420201081eb1f0a470e3e3cf8b6bd` | `f4c437c2e7c4bba7bf3496b6ac3a4c75a53fe4d8d465fcc88ccc38e92999a710` |
| `ec2-O8-891502-group-only-B` | `cd0b76be6a8d4e3d31452ab2614eb7d6aea92413c47abdf253f9ec0369ce98ed` | `287a8c940240f733ad3d9e6a2387ca4d156271982f14d22dc7c042b1aafb58bf` |
| `ec2-O8-891502-gru-cayley-B` | `f0a01020fc1062e9808ad9b8646ec01f4dca7d77be7d4b7d7ed77cf54d327ecc` | `19ca6a7473fc7a9ca53da25ecc470df13623af76c7a33f8871121e5a2d0ba92a` |
| `ec2-O8-891503-cayley-B` | `a83c4c902a295c927a485ccfc18961fa0fc580278a22f0a7e9bdaaa0692ea62e` | `d12e0fa374096615a4c7fceea9f1b6a8bf6a15e7a8102992efe18db6194cab9e` |
| `ec2-O8-891503-cayley-A` | `7bb8b8bc48d1c29b4c7d18740825bf36b65e94b579821c909439780a178d109a` | `f151f87e1f13d8cb23eeedd1fef6640a98d26c92e135f7ae7d622d4eb9d025ef` |
| `ec2-O8-891503-group-only-B` | `496ef863f46c4017aba394c6374aa8c941a962e62c7bf36bb68e9ee343a632ed` | `8b4d6c416a265a3772d28f440bd54d107ac56e9dd865c38fcd0d2c95133c9dae` |
| `ec2-O8-891503-gru-cayley-B` | `add42090a9d24cf6aba82d2949fecedbde80759e5bba9e5d74e3fa2fb1c1154c` | `2c5f1a2ceb15f7ade2e4bc6d8306d708e92b627d3462e552812aa705ab9c9e40` |
| `ec2-O8-891504-cayley-B` | `7a61370ada76e9e02c2833e6326bc111d5d9a33052da0ef4752aa9415ae21b8d` | `959a19c46641b4d746dcb46fbdb79efdeb956a5b3bf15a528569b518cf6a6136` |
| `ec2-O8-891504-cayley-A` | `c88fd68418da98c9679f6a2eaf7c9041d724b98e17262585964de962e6206716` | `432464f41b4c2e835838a12e3c87894d6f4a39135793653a42bc3a6d50df4c99` |
| `ec2-O8-891504-group-only-B` | `9f23dc510e4277fc71671d58e77c77bcf24adc2570bc43f9db61556193ba8675` | `472674dc258d4fb9f3b415447adfb7fbab22300bbc483e00d40ff49c1193ff69` |
| `ec2-O8-891504-gru-cayley-B` | `cb9061cd9953d103b4f57a4fe64a33baacdf92d0ff34809c0df08873e2c19476` | `fd8419ab137ed0220114913b9a784b0c8468c5ac496885c686433f282620b829` |

## Scoped takeaway

- **Registered Stage 2 gate failed (`closed-negative`):** None of the four
  arms cleared `>= 3/4` seeds (`1/4` `cayley-B`, `1/4` `group-only-B`, `0/4`
  `cayley-A`, `0/4` `gru-cayley-B`).
- **Existence vs reliability:** The two converging fits (`891501-cayley-B`
  and `891501-group-only-B`) demonstrate that a frozen `324`-parameter core
  reading a certified 64-record M8b Cayley cartridge can execute unseen `Q8`,
  `Z4xZ2`, and achieve `100%` on the sampled `d1–8` panel covering `52` loops
  overall with zero test-time gradients, even when trained only on `{D4, Z8,
  Z2^3}`. However, the tested training recipe succeeded in only `1/4` seeds
  per privileged arm (`0/4` answer-only and GRU); post-hoc replay (`#6071`)
  rules out a transfer-only explanation while leaving the cause of poor
  fitting unestablished without a targeted follow-up.
- **No M8b gate advantage:** All five stores matched on joint and pair-joint
  counts and gate outcomes (one single-side answer-only difference on
  `891503-cayley-B` `d5` side A: `32/96` vs `31/96`, same `24/96` joint and
  `1/96` pair-joint); `slot-factored` (`2,688 B`, `0.0 ms` op build) remained
  smaller and much faster to construct than `m8b` (`3,456 B`, `619.39 s`
  build-only / `625.27 s` incl. prep, cert, and forward across `172` ops/cell
  on GB10).
