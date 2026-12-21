# Stage 1 · frozen layer 14 interference panel

At `0324fee` all three heads met the [selection probe](adapter-selection.md)
interference rule. This follow-up compares two ways of suppressing other
writes while holding the questions, value projections, address projections
and direct V decoders fixed. All numbers used to plan it came from development.
The intervals are exploratory. Keep test and confirmation sealed.

## Frozen panel

Replay all 512 development histories in the saved donor order. Verify the
screen, selection plan, report and files before reading the saved train
means and decoders. Use the same frozen Qwen2.5 model, layer 14 taps,
normalized pre-value keys K and suffix queries q. For each of GADD, GDELTA
and COMMON, center the projected writes by the saved all-write mean μ
to obtain U. The read adds μ back before the frozen direct V ridge decoder.
No training, rescaling, new gates or checkpoint choice.

1. Reproduce the additive anchor S = KᵀU and qS, including all prior
   selection controls. Require identical metadata, labels and top IDs,
   with maximum absolute numerical difference ≤1e−5 for each float field.
2. **Delta** starts with a zero FP32 matrix of shape 128×128. For each
   chronological row, update S ← S + kᵢᵀ(uᵢ − kᵢS). Read qS. The extra
   matrix read per write costs compute while the state remains 64 KiB.
3. **Quadratic** maps each x to its 128 squares and all √2 xᵢxⱼ for i < j.
   Write S = φ(K)ᵀU and read φ(q)S. This larger control uses 8,256×128
   FP32 entries, 4,227,072 bytes per history or 64.5 times the anchor.
   Squaring increases the prior original target share of squared
   coefficients from 34.67% to 62.41%. It changes coefficient signs,
   vector scale and capacity. Higher concentration need not improve answers.

Only S crosses from the new writes to prediction. Construct explicit
coefficients separately for audit. Delta uses qKᵀ(I + tril(KKᵀ,−1))⁻¹
via a right triangular solve and quadratic uses elementwise (qKᵀ)².
Compare the centered read to the FP64 expansion on each history with
relative Frobenius error ≤1e−5 and denominator floor 1e−8. Rebuild both
writes for edits and within-history derangements. Swap whole original
states for adjacent donors while keeping questions fixed. Verify the zero
state gives the mean and constant scores. Check reset, predecessor
independence, causal keys, invariant suffix features and frozen parameters.

## Decision fixed before the run

Use 10,000 seed-65 percentile resamples of the 256 donor pairs for
two-sided 95% limits as in the selection probe. Score original, reassigned
and edited on 4,096 questions. For wrong-original hits and gains use
the 4,088 changed labels. Strict requires both answers correct on the
512 edited questions. Collateral counts changed predictions on the
other 3,584. Keep all three heads separate and report all four write
quarters. No multiplicity correction.

- Stop for control review if the original suffix or any relevant zero
  or donor upper limit exceeds 1%. A failed receipt check interrupts
  the worker and leaves its journal.
- For a head to pass, require lower limits ≥0.20 for original gains
  over zero, donor and wrong-original, reassigned accuracy ≥0.20 lower,
  strict ≥0.30 lower, collateral ≤0.05 upper and paired original gain
  over the fixed additive anchor ≥0.20 lower.
- If delta passes all three, prioritize a separate same-size proposal.
  If only quadratic passes all three, investigate compression of that
  larger control. Otherwise keep partial passes as mixed, or record
  neither. All outcomes stop for review. Only the original model gate
  can advance a candidate.

## Run and receipts

Use the original 2M screen environment, pinned local 1.5B snapshot,
completed screen and selection directories, and a fresh output directory.
Allow 1.5–3 minutes on an idle GB10 and 100 MB for outputs. The 480 s
limit includes planning and worker startup after parent imports.
There are 501,276 useful lower positions (511,680 padded) plus 7,298
useful for the first-batch check. Retain 163,577,856 bytes of BF16
dev features. Stream larger matrices in batches of 16 for one side and
head at a time. One wide batch takes 64.5 MiB before temporary copies
and workspace. No upper layers or vocabulary logits.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.interference --snapshot "$LARGE" --screen "$RUN2/screen" --selection "$RUN2/selection" --out "$RUN2/interference"
```

Expect exit zero, printed `stop_for_review` and the SHA-256 of
`report.json`, with no `interrupted.json`. Preserve the stdout, stderr,
`progress.jsonl`, `worker-stack.log` and any interrupted outputs.

- Verify `plan.json` pins screen `9bb58d7b…`, selection `6268ade4…`,
  probe file `d8f2b4e1…`, previous scores `4cf96560…`, manifests, heads,
  source, runtime and state sizes. Check report hashes for plan,
  completed and scores, staging, peak memory and elapsed time.
- Expect `updates=0`, `questions=4096`, `changed=4088`, `audit_positions=7298`,
  `cache_bytes=163577856` and true `frozen`, `anchor_reproduced`,
  `label_invariant` and `controls_checked`. Inspect `anchor_drift`.
- Recount `scores.npz` with `allow_pickle=False` via
  `slrn.adapter.interference.metrics.summarize(dict(archive))`. Compare
  every returned field to the report. Inspect `anchor`, `routes` (slot
  statistics, per-head probes, errors, quarters and paired gaps
  `over_fixed` and `value_remaining`), `clean`, `passes` in GADD, GDELTA,
  COMMON order and `interpretation`. A successful exit records a complete
  diagnostic regardless of which heads pass.
