# Stage 1 · Does the frozen read follow a reassigned value row?

The [H2 ridge panel](adapter-h2-ridge.md) changed the assignment of
value tokens and re-encoded the entire history. On 4088 changed questions,
RR followed the new target 1161, 1056 and 1380 times in GADD, GDELTA
and COMMON order. Only 3, 4 and 6 predictions retained the old target.
The contextual value vectors also changed. **Keep the same vectors and
move them between keys.** Check whether the read still follows the
assignment. Separately, measure the edit and donor costs of matching
the frozen DR norm.

## Fixed inputs

Pin the H2 ridge report from `195eaed` with SHA-256
`ac74220cfc4ca4466ba831915dfe0f066e7a2b2dfd2f61e52fa80f14d5531597`
and its ancestors. Regenerate only the 64 calibration and 512 dev
histories. Keep the supervised address, value heads, both learned
projections and the vocabulary head frozen. H2 injects once after final
RMSNorm. No optimizer, training scores, selection or new calibration
search. Test and confirmation stay sealed.

| Cell | Projection learned on | Read | Scalar |
|---|---|---|---|
| DD | Direct | Direct | H2 |
| DR | Direct | Ridge | H2 |
| RD | Ridge | Direct | H2 |
| RR | Ridge | Ridge | H2 |
| DRM | Direct | Ridge | Archived norm-matched DR |

The scalar is specific to the head. For DRM reload the identical direct
weights, recompute the ratio of DD to DR additive norms on the original
512 calibration questions and verify the archived multiplier and scale.
Use the archived matched scale for **every** DRM condition. Keep primary
DR unchanged. Never normalize each question separately.

## Interventions

Let C be the 16 isolated keys, q the eight queries and U the centered
contextual value vectors computed once from the original history.
The original derangement π maps destination slot i to donor slot π(i).
Labels y are original, z reassigned. Keep the recipient questions,
isolated keys and positions unchanged except for the joint order check.

| Condition | Inputs | Scored against |
|---|---|---|
| Original | C, U | y |
| Rebound | C, U[π] with no re-encoding | z |
| Joint | C[π], U[π] | y |
| Wrong | C, re-encoded deranged history | z |
| Shuffle | Adjacent donor's full state or direct bank | y |
| Edited | C, re-encoded single write change | One new answer and seven unchanged |
| Off | Clean delimiter | y |

Compute the ridge state by the existing FP32 Cholesky solve
`S = (17/16) Cᵀ (CCᵀ + I/16)⁻¹ U`. Only qS enters the ridge
projection. The direct comparator gathers the recipient slot, following
its key to the inverse-permuted location under joint reordering.

- Check every row permutation is a bijection with no fixed point.
  Reproduce the original read, then require per-history relative
  Frobenius errors at most 1e−5 for joint state and joint read against
  original. Independently check joint and rebound reads against FP64
  expansion in the original coordinates using U and U[π] respectively.
- Require byte-identical direct joint scores. Record ridge joint list
  logit changes and full and restricted top-ID flips. Even a small FP32
  drift can cross a BF16 rounding boundary. Report that numerical
  sensitivity alongside any effect of moving rows.
- If rebound follows z over y and joint stays stable, assignment affects
  output with the contextual vectors fixed. If only wrong follows z,
  investigate re-encoding. Individual contextual rows can still carry
  information about their original key or earlier writes. This diagnostic
  cannot establish generalization to fresh histories or online editing.

## Paired reading

Use full-vocabulary results first and 512-word list results alongside.
Full ties follow vocabulary order and list ties follow list order.
Measure original, donor and edited accuracy on all 4096 questions.
For rebound and wrong separately, exclude the eight y=z collisions
from paired assignment measures. On the same predictions count hits
for z and retained y. Report both assignments exact, strict preference
reversal (original y above z and reassigned z above y) and the original
target's NLL increase. Ties fail strict preference. Compare rebound
minus wrong on the same questions.

Strict edit recall requires both answers correct on each of 512 edits.
Report top-ID flips on the 3584 unchanged answers, splitting 1774
earlier and 1810 later by write slot. Count lost hits, gained hits and
changed misses. Inspect mean NLL changes even if the net hit count is
stable. A rebuilt ridge state can affect an earlier answer.

Contrast DRM with DR, RR and DD. Subtract within question and resample
256 intact adjacent history pairs 10000 times with seed 65. Give
descriptive 95% percentile intervals. Resample masked numerators and
denominators together. A positive change in `negative_nll` means the first
cell reduced NLL. More donor hits, retained old answers or collateral flips are
adverse. The original DRM dev scores have already been seen. Keep
each head and adverse control visible.

## Work and command

One sequential worker. Estimate **3–5 min on an idle GB10**, with
a 900 s wall limit. The earlier run spent 75 s planning all three
splits, 29 s caching and extending calibration plus dev and 24.87 s
on 64 dev passes. Budget 75 s for planning, 29 s for features, 39 s
for 100 dev scores and 35–120 s for staging, checks, archive I/O
and recounts. Queue contention can extend runtime. The 39 new list
logit arrays occupy 312 MiB uncompressed. Allow about 370 MiB raw
including read evidence and compact statistics. Hashed artifacts must
stay below 600 MiB.

Use the same pinned offline environment and a fresh output directory.
Preserve all parents and both external logs.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.h2_assignment --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --h2-ridge "$RUN2/h2-ridge" \
  --out "$RUN2/h2-assignment" >"$RUN2/h2-assignment.out" 2>"$RUN2/h2-assignment.log"
```

## Receipt checklist

1. Expect command and worker exit 0 and `stop_for_review` with the
   SHA-256 of `report.json`. Inspect `progress.jsonl`, `worker-stack.log`,
   `plan.json`, `completed.json`, completion and plan hashes, source
   hashes, writer hashes, `ridge_sha256` and earlier pins. A successful
   run has no `interrupted.json`. Retain any interrupted attempt separately.
2. Require `diagnostic_only`, `frozen` and `baseline_verified` true.
   Check `updates=0`, `train_passes=0`, `dev_passes=100`, `questions=4096`,
   `changed=4088`, `calibration_questions=512`, `total_s`, cache and peak
   memory. The baseline event follows 61 passes before new scores.
   Count one shared off, 48 archived originals and controls, three
   matched originals and nine zero-state checks. Verify 392 C-order
   array digests in `replay_sha256`. Then expect 30 rebound and joint
   passes, nine matched controls and three recounts.
3. Check all 19 hashes in `files` and `artifact_bytes`. Load NPZs with
   `allow_pickle=False`. Each includes the shared index. `address.npz`
   contains C, q and permutation. Three `<head>-reads.npz` files contain
   U and original, rebound and joint ridge reads. Verify against
   `checks[head].assignment`, and inspect scales, norms, anchor drift
   and expansion errors. Each of 15 `<head>-<cell>.npz` files contains
   logits, rank, top, rival, ties and log_z per new condition. Expect
   13 arrays per ordinary cell and 31 for DRM.
4. For each head use `h2_assignment.capture.parent(site, source, arm)`
   with site-scale and h2-ridge paths. Pass those archives, shared
   direct-panel/dev.npz and the five new cell dictionaries to
   `slrn.adapter.h2_assignment.metrics.recount(shared, archived, new)`.
   Compare to `results[head]` allowing reduction roundoff. Inspect
   `cells`, `switches`, `joint_flips`, `rebound_minus_wrong`, `edits`,
   `positions` and all three paired `contrasts`.
