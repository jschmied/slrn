# Running the frozen CG-K diagnostic

Use the original v2 host and Python environment on a clean, reviewed
checkout containing this runner. Run one CPU process. No GPU is needed.
Keep the [decision table](cg-read-path.md) fixed. The input is the
original private evidence tree with preflight, controls and signal
directories, including every checkpoint and full JSONL file. Compact
exports alone cannot reproduce the analysis.

Set WORK to a private directory outside the checkout. Use the existing
v2 root and a new sibling output directory. Preserve the client log
and exit status separately.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m eval.cg_read_path --root "$WORK/cg-k-v2" \
  --output "$WORK/cg-read-path"
```

The runner validates the stopped report and all three file inventories.
It matches all four freshly constructed initial states before loading
the 245 weights on CPU. A seed alone cannot establish that the initial
weights matched across hosts. Checkpoint loading leaves the saved
training RNG unused. AdamW displacement is an analytical reconstruction
from the last stored moments and is subject to FP32 rounding.

The runner checks native scores against v2 and reuses the causal
prefix when replacing the two projected reads. Every edited batch also
replays the native first query through the shortened path and checks
its logits. Each arm writes one file per milestone. Each of those
eight files contains 768 first-query rows. Keep them private.

Require a successful client exit and verify the printed SHA-256 against
`report.json`. Check the eight row digests in that report. The initial
and 245 sections record the per-cell and lag summaries, path medians,
dictionary separation and gradients. Missing cosines and M0 gate
statistics are null. The 245 section also includes CPU prediction
disagreements, update ratios and scan checks. Inspect every decision
flag, including failures superseded by a higher-priority rule.

Treat an exception, missing final report, failed verification or partial
output as a stop. Preserve the directory, including any progress and
error records. No decision triggers training automatically.
