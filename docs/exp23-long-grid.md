# Exp 2+3 matched long grid

This post-pilot grid starts at `36bf920`. It reuses long-confirm training,
full confirmation panels and raw-trace recount. All 15 cells fit from
scratch. Scalar-A on D4 891103 and S3 891104 repeats previous seeds.
Count each seed once and retain the prior results for comparison.

## GB10 runbook

Use the SLRN Python 3.12 environment on one assigned GPU. From a clean
private clone at the base, set BUNDLE to the downloaded bundle path.
Check the posted SHA-256 and commit ID before merging.

```sh
set -eu
test "$(git rev-parse HEAD)" = 36bf920208be027d6ed30f142eb9e8e2f00608c0
sha256sum "$BUNDLE"
git bundle verify "$BUNDLE"
git fetch --no-tags "$BUNDLE" refs/heads/exp23-long-grid
git rev-parse FETCH_HEAD
git merge --ff-only FETCH_HEAD
```

Set RECEIPTS to a persistent directory outside all checkouts and previous
experiment roots. Use a new directory for the CPU smoke if running it.
Keep all raw receipts, including failures and interruptions.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_routing*.py
grid=$(mktemp -d "${RECEIPTS:?}/exp23-grid.XXXXXXXX")
echo "$grid"
python -m slrn.routing_long_grid "$grid" --device cuda --list
python -m slrn.routing_long_grid "$grid" --device cuda --resume > "$grid/run.jsonl"
python -m slrn.routing_long_grid "$grid" --device cuda --verify-only > "$grid/audit.jsonl"
cmp "$grid/run.jsonl" "$grid/audit.jsonl"
tail -1 "$grid/audit.jsonl"
```

The runner takes 180,000 updates serially. Each seed runs scalar-A,
scalar-B, then mlp-B. Indices 0–11 use D4 891103–891106 in order.
Indices 12–14 use S3 891104. Each fit uses 12,000 updates at fixed K12,
96 examples per update, mixed depths 1 and 2. A uses answer-only
training and B adds privileged local labels. See [the recipe](exp23-routing.md).

Use `--index 0` for one cell. Omit the index for the full check.
Resume verifies completed cells and starts missing cells. If interrupted
mid-fit, retain the incomplete cell directory outside the grid before
restarting that cell. Use a new log filename on each restart. No cell
is overwritten. Keep the same environment and device flag for recount.
For a plumbing check use `--smoke` with the default CPU device, six
updates and reduced panels. Smoke and single-cell runs cannot issue a
grid verdict.

## Decision fixed before training

Joint requires the correct answer, full route and exact stop on the same
example. For each seed and configuration, use base slot predictions on
ordinary novel-identity panels. Pool counts over eligible K at each depth.
Require at least 95% at **every** depth without rounding.

| Depth | K | Minimum joint per depth |
| --- | --- | --- |
| 1–4 | 8, 12, 16 | 274/288 |
| 5–6 | 12, 16 | 183/192 |
| 7–8 | 16 | 92/96 |

One configuration must pass on at least three of the four D4 seeds.
S3 is descriptive. Report each K separately alongside the pooled scores.
Keep familiar panels, strict twins, M8b transfer and token mappings
separate. Each cell line includes the report hash, both stores' panels,
token counts and held-out scores. For twins, report both answers correct
(`both`) and both trajectories correct (`pair_joint`) over `pairs`.

The full audit checks plans, file hashes, regenerated inputs and raw
decisions. It compares training order and multiset hashes across all
three configurations per law and seed, plus initial weights for the
scalar pair. Inspect the final JSON line for passing seeds and winners.
Exit status zero means the run completed even if the decision is false.
