# Exp E-C Phase D (`I-034` / `X4`): results (2026-12-29)

Protocol: [exp-ec6.md](../../exp-ec6.md) (RFC #134 Phase D / `X4`: rule
induction of unobserved order-8 Latin transitions into frozen `220p` `I-032`
`B6b-B` cores; prior art [S-026](../../research/sources/s-026.md)).
Executed on GB10 GPU from runner commit `e70b768` (`ec6-i034`); post-run
CPU-only train-family diagnostic ([ec6-diag.md](../../ec6-diag.md)) executed
from commit `a4c3dba` (`ec6-i034-diag`).

- **GB10 confirmation receipts (`e70b768`, `8` fresh seeds `891601–891608`,
  `B6b-B`, `4,000` training steps, `run == audit` byte-identical):**
  - `run.jsonl` and `audit.jsonl` (`1,779,023` B) SHA-256:
    `7157d8b482b78aec5f32f71c34b7c70a7cb98c311718c727111dcee277325339`
  - `calib.json` (`25,570` B, `calibration_ok = true`, `real-frozen-B6b-B`,
    `16.84 s`) SHA-256:
    `b28025fc5ae9b2d29aad66df93e77b13a074390baf4f1b1fcf736f2400587ba7`
  - `project.txt` (`985` B; projected `43.79 min` run / `47.72 min`
    run+verify across `8` seeds) SHA-256:
    `1d70b261a02e4c7fe0116f8f6065e13862b33d82043ff52849db74b4dcd9f270`
  - `SHA256SUMS` (`156` lines) SHA-256:
    `b8a83b041a659eb1329de79e9be17470ba4b6eb14f3f5040b7937e150598ea03`
- **Post-run CPU diagnostic receipt (`a4c3dba`, train-family-only, seed
  `891601`, `2,875.41 s`, `status = completed`, `diag_ok = true`):**
  - `ec6-diag-a4c3dba-1229.json` (`293,158` B) SHA-256:
    `cbc3a13c964310d4a1804582b4b24437f9da49ed9eb8344eed290de44124fb9a`

## Verdict (`[measured, I-034]`, Atlas status: `closed-negative`)

- **Run validity MET (`run_valid = true`, `8/8` seeds valid):** All `13`
  registered controls behaved as designed on every seed (`891601–891608`):
  - `exact-solver`: **`8/8` Stage A and `8/8` Stage B** (`100.0%` exact on
    every determined single, ambiguous abstain, paired edit, and downstream
    frozen `B6b-B` rollout).
  - Shortcut and leak controls defeated across all `8/8` seeds:
    `observed-only` `0.0%` unobserved, `missing-symbol` isolated to `d1_7of8`
    (`100.0%`, `0.0%` elsewhere), `one-round-join` isolated to `d2_hop1`
    (`100.0%`, `0.0%` elsewhere), `endpoint-copy` `0.0%`, `prefix-coverage`
    `0.0%`, `op-overlap-copy` and `value-blind-skeleton` both `balanced_det_acc
    = 0.50` / `twin_pair_exact = 0.0` on matched twins with `redacted_byte_equal
    = 1.0`, `per-stratum-majority` max seed det acc `12.50%`, `query-only-prior`
    max seed det acc `0.0%` (forced value acc `13.89%`), and
    `structure-cue-audit` `cv_balanced_det_acc = 0.50` with positive leak
    control `1.0` and max seed det acc `2.26%`.
- **Registered Stage A and Stage B gates NOT met at the registered
  `4,000`-step budget (`passed Stage A and B on 0/8 seeds per learned arm`):**
  - `set-inducer` (`22,857p`, primary): **`0/8` Stage A, `0/8` Stage B**.
  - `set-inducer-group-only` (`22,857p`): **`0/8` Stage A, `0/8` Stage B**.
  - `transformer-inducer` (`21,001p`): **`0/8` Stage A, `0/8` Stage B**.
  - `gru-inducer` (`16,201p`): **`0/8` Stage A, `0/8` Stage B**.
  - `flat-mlp-inducer` (`25,877p`): **`0/8` Stage A, `0/8` Stage B**.
- **Failure signature at `4,000` steps:** All five learned neural arms
  remained overwhelmingly in the abstain regime across unseen algebras (`Q8`,
  `Z4xZ2`, `52` loops): mean determined commit rates stayed `<= 1.69%` on `D1`
  and `0.00%` on `d2_hop1..4` except `flat-mlp-inducer` `d2_hop3` (`2/1,536` =
  `0.13%`, `1` right), leaving paired counterfactuals near `0%` and downstream
  frozen `B6b-B` execution at `0.03%–0.85%` (`0–10/384` joint exact;
  `99.15%–99.97%` explicit missing-cell abstentions; `0` retained regressions).
- **Separate post-run CPU diagnostic (`a4c3dba`, train-family-only, seed
  `891601`):** All `12` tested wiring snapshots passed (`wiring_invariants_ok
  = true`), and the single `transformer-inducer` CPU trajectory stayed
  abstain-dominated through `20k` steps before climbing to `0.6777` overall /
  `201/344` (`58.43%`) determined exact at `40k` on train families (still
  rising, while `d1_7of8` plain CE alone hit `510/512 = 99.61%` at `4k`). This
  does **not** alter `I-034`'s registered `0/8`-pass `closed-negative` verdict
  and does not establish held-out Stage A/B generalization, cross-arm
  consistency, or convergence beyond `40k`.

## 18-arm GB10 results (`e70b768`, 8 seeds x 3 unseen families)

Mean across `8` seeds (`891601–891608`) x `3` unseen test families (`Q8`,
`Z4xZ2`, `52` non-associative loops):

| Arm | Params | Stage A (`/8`) | Stage B (`/8`) | `d1_7of8` exact (`commit`) | `d1_partial` exact (`commit`) | `d2_hop1` exact (`commit`) | `d2_hop2..4` exact | `d1_ambig` abstain (`hc_err`) | `d2_ambig` abstain (`hc_err`) | Pairs (`cf_chg`, `cf_unchg`, `det_amb`, `swap`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transformer-inducer` | `21,001` | `0/8` | `0/8` | `0.0078` (`0.0078`) | `0.0169` (`0.0169`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `0.9746` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0117 / 0.0039 / 0.0000` |
| `set-inducer` | `22,857` | `0/8` | `0/8` | `0.0052` (`0.0052`) | `0.0072` (`0.0072`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `0.9805` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0078 / 0.0000 / 0.0000` |
| `set-inducer-group-only` | `22,857` | `0/8` | `0/8` | `0.0013` (`0.0020`) | `0.0007` (`0.0007`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `0.9993` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0026 / 0.0000 / 0.0000` |
| `gru-inducer` | `16,201` | `0/8` | `0/8` | `0.0007` (`0.0007`) | `0.0033` (`0.0033`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `0.9915` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0013 / 0.0000` |
| `flat-mlp-inducer` | `25,877` | `0/8` | `0/8` | `0.0033` (`0.0052`) | `0.0026` (`0.0033`) | `0.0000` (`0.0000`) | `0.0000 / 0.0007 / 0.0000` | `0.9941` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0013 / 0.0000` |
| `exact-solver` | `—` | **`8/8`** | **`8/8`** | `1.0000` (`1.0000`) | `1.0000` (`1.0000`) | `1.0000` (`1.0000`) | `1.0000 / 1.0000 / 1.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `1.0000 / 1.0000 / 1.0000 / 1.0000` |
| `observed-only` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `always-abstain` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `missing-symbol` | `—` | `0/8` | `0/8` | `1.0000` (`1.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `endpoint-copy` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `one-round-join` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `1.0000` (`1.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `1.0000 / 0.0000 / 0.0000 / 0.0000` |
| `prefix-coverage` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `op-overlap-copy` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.5026 / 0.4837 / 0.4824` | `1.0000` (`0.0000`) | `0.2500` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `value-blind-skeleton` | `—` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 1.0000 / 1.0000` | `1.0000` (`0.0000`) | `0.5000` (`0.5000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `query-only-prior` | `841` | `0/8` | `0/8` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `per-stratum-majority` | `—` | `0/8` | `0/8` | `0.1250` (`1.0000`) | `0.1250` (`1.0000`) | `0.1250` (`1.0000`) | `0.1250 / 0.1250 / 0.1250` | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.1250 / 0.0000 / 0.0000` |
| `structure-cue-audit` | `1,994` | `0/8` | `0/8` | `0.1159` (`0.9648`) | `0.0000` (`0.0000`) | `0.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000` | `1.0000` (`0.0000`) | `1.0000` (`0.0000`) | `0.0000 / 0.0000 / 0.0000 / 0.0000` |
| `shuffle-ablation` | `22,857` | `0/8` | `0/8` | `0.0000` (`0.0085`) | `0.0007` (`0.0072`) | `0.0000` (`0.0098`) | `0.0007 / 0.0000 / 0.0007` | `0.9915` (`0.0000`) | `0.9922` (`0.0000`) | `0.0000 / 0.0000 / 0.0013 / 0.0000` |

## Downstream frozen `220p` `B6b-B` execution (`384` pooled words/seed, 8 seeds)

| Arm | `with_induced_target` joint (`min–max /384`, `explicit_missing`) | `with_induced_retained` joint (`regressions`) | `removed_target` joint (`explicit_missing`) | `swapped_target` joint (`1st-use div`, `final reconv`) |
| --- | ---: | ---: | ---: | ---: |
| `exact-solver` | `1.0000` (`384–384`, `0.0000`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `transformer-inducer` | `0.0085` (`0–10`, `0.9915`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `set-inducer` | `0.0036` (`0–10`, `0.9964`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `gru-inducer` | `0.0016` (`0–5`, `0.9984`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `flat-mlp-inducer` | `0.0013` (`0–3`, `0.9984`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `set-inducer-group-only` | `0.0003` (`0–1`, `0.9997`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |
| `observed-only` | `0.0000` (`0–0`, `1.0000`) | `1.0000` (`0`) | `0.0000` (`1.0000`) | `0.0000` (`1.0000`, `0.0846`) |

## Post-run CPU diagnostic (`a4c3dba`, train-family-only, seed `891601`)

Executed solely on CPU using train-family episode sampling (`data_scope =
train_only_episode_sampling`, `capability_verdict_claimed = false`,
`rerun_clearance_claimed = false`, `total_elapsed_s = 2875.41`,
`diag_ok = true`, SHA-256 `cbc3a13c964310d4a1804582b4b24437f9da49ed9eb8344eed290de44124fb9a`):

1. **Part 1 (Historical trace audit & primary-seed CPU replay):**
   - `16/16` pool digests matched across all `8` seeds (`full` + `group_only`);
     `40` historical trace files (`440` rows) validated with zero missing,
     duplicate, non-finite, or non-int steps.
   - Historical `trace_acc` differed from replayed batch `abstain_share` on
     `71/440` rows (including `6/40` at step `4,000`). Because historical trace
     logs did not save predicted class histograms, matching accuracy to abstain
     share cannot identify the original argmax. Direct `part1b` CPU replay on
     seed `891601` logged pre-update argmax counts at step `4,000`:
     `96.88%–100.0%` abstain predictions, `0.0%` determined exact accuracy,
     `18.18%–27.27%` forced 8-way value accuracy, and `ce_minus_pool_prior`
     between `-0.1092` and `-0.0460`.
2. **Part 4 (Observation-masking, gradient, and matched-pair wiring audit):**
   - All `12/12` snapshots (`4` core arms x `init`, `post_overfit_256`,
     `post_4k_replay`) passed `wiring_invariants_ok = true` on `64`
     six-slice-stratified train-family probes (`1,400` masked padding slots):
     masked-padding logit drift `0.0 < 1e-5`, masked-padding gradient norm
     exact `0.0`, and `set-inducer` valid-observation permutation drift
     `<= 4.77e-6 < 1e-5`.
   - At `post_4k_replay`, every one of the `4` arms flipped `0/32` (`0.0%`)
     matched-pair argmax decisions (vs `2–5/32` = `6.25%–15.63%` after
     `post_overfit_256`).
3. **Part 2 (Capacity overfit & joint augmentation isolation, seed `891601`):**
   - **2a (`tiny16` fixed, `depth0_direct`-only first `16` episodes of the
     balanced subset, `300` steps):** train / fresh train-family accuracy:
     `transformer-inducer` `1.0000 / 0.0918`, `set-inducer` `1.0000 / 0.0938`,
     `flat-mlp-inducer` `1.0000 / 0.0742`, `gru-inducer` `0.9375 / 0.1035`.
   - **2b (`frozen256` fixed, 6-slice mixed, `1,200` steps):** train / fresh
     train-family accuracy: `transformer-inducer` `1.0000 / 0.1973`,
     `set-inducer` `1.0000 / 0.2070`, `flat-mlp-inducer` `1.0000 / 0.1875`,
     `gru-inducer` `0.9297 / 0.2070`.
   - **2b -> 2c (`256` episodes, `1,200` steps, paired index stream with
     `relabel_episode` enabled):** isolates the **joint augmentation**
     (`relabel_episode` = random state/op relabeling + `rng.shuffle(obs)`) at
     fixed prior — not relabeling alone. All four arms collapsed to `0.3320` on
     the unrelabeled 256 snapshot and `0.3281` on fresh train-family episodes
     with `0.0000` fresh commits (`abstain_pred_rate = 1.0000`).
4. **Part 3 (Train-family learning curves, `transformer-inducer`, seed `891601`,
   `512`-episode fresh check sets):**
   - **3a (`d1_7of8`-only plain CE, `40k` steps):** Reaches `510/512`
     (`99.61%`, loss `0.0118`) at step `4,000` (vs `0/88` on `d1_7of8` inside
     the mixed `4k` run), `511/512` (`99.80%`) at `16k–20k`, and `512/512`
     (`100.0%`) at `28k` (loss `0.00079`) and `40k` (loss `0.00027`).
   - **3b (Exact CPU continuation `4k -> 40k` of the unchanged mixed plain-CE
     recipe — continuing the CPU `part1b` model, NOT historical GB10 weights):**
     Remains abstain-dominated through step `20,000` (`abstain_pred_rate =
     94.34%`, `det_exact_acc <= 0.0145`), then climbs at `28k` (`acc = 0.5273`,
     `det_exact_acc = 0.4302`, `d1_7of8 = 0.4773`, `forced_8way = 0.5407`) and
     `40k` (`acc = 0.6777`, `det_exact_acc = 201/344 = 0.5843`, `d1_7of8 =
     55/88 = 0.6250`, `d1_partial_line + d2_hop1` jointly bounded in
     `58–146/168 = 34.5%–86.9%` given `depth0_direct <= 88`, `tn_abstain =
     146/168 = 0.8690`, `231/344` determined committed [`201` right, `30`
     wrong, `113` abstained], `forced_8way = 0.6948`, `ce_minus_pool_prior =
     -1.1777` computed in `ec6_diag.py:646ff` against the `512`-item check-set
     empirical marginal `2.02997`).
   - **3c (Separate inverse-prior class weights `[1..1, 0.25]`, `20k` steps):**
     At step `20,000`, plain (`3b`) and reweighted (`3c`) reached the **same
     aggregate forced 8-way score `74/344` (`0.2151`)** (which does not
     establish item-level agreement); reweighting raised exact determined
     predictions from `5` to `70/344` (`1.45% -> 20.35%`) while cutting correct
     abstentions from `161/168` (`95.83%`) to `12/168` (`7.14%`), and was not
     run past `20k`.
   - **Diagnostic scope limits:** Train-family-only on one CPU Transformer
     trajectory (`seed 891601`); Stage B (`d2_hop2..4`) was never sampled; the
     saddle mechanism, cross-seed/cross-arm escape consistency, and eventual
     held-out performance remain unproven (`[speculation]` until tested in a
     separate frozen protocol amendment).

## Verified per-seed `e70b768` receipt hashes (`SHA256SUMS b8a83b04...`)

| Seed | Cell name | `report.json` SHA-256 |
| --- | --- | --- |
| `891601` | `ec6-x4-891601-B6b-B` | `44ea059d63a2927592458aa20c8d40cfa9a9b26a0e076e4d829bf4944e2f7864` |
| `891602` | `ec6-x4-891602-B6b-B` | `043504035b1d95b7e842ed168e6426067fbe5cdb18e238fdb83eb7c16cf81b76` |
| `891603` | `ec6-x4-891603-B6b-B` | `e43341edfe13ac14583580845c781ea396c6ed2fa54118ac6ce44368c5a7fce0` |
| `891604` | `ec6-x4-891604-B6b-B` | `7f7d89e2a265f0810c7c4d56dfa7607235c1f9d8763fb5549fea6ee98ce8bba5` |
| `891605` | `ec6-x4-891605-B6b-B` | `d2bc9a4eb8ba148e996662a1c0dbb6d1285ac433038ee8342fdddc127990d6cb` |
| `891606` | `ec6-x4-891606-B6b-B` | `a053f6bb2275f743345d2028871b401bb7d1477d92a61340a045f354d40b2a47` |
| `891607` | `ec6-x4-891607-B6b-B` | `3e009bf97f9002d13d7c3ce61d2216e43a252a485f79dfc012c19ec527fbb30f` |
| `891608` | `ec6-x4-891608-B6b-B` | `d601763ef8f2ed96fb1dd46d57ff14e1aa437d13a3c40f6461f162605579f39c` |
