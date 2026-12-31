# T2 inference for new runners

Recovery item 3 is an engineering check. Leave the pinned studies untouched.
Allocate one GB10 dispatcher slot on the I-035d environment (estimate 5–10 minutes,
600 s cap, no new draws). Use an existing output directory and new filenames.
Pass the assigned job ID and remaining wall time. A GPU smoke adds `--smoke`
to the command and uses its own output. Only a full run can enable structured T2.

```sh
python -m slrn.t2_replay --dispatcher-id "$JOB_ID" --remaining-seconds 600 --out "$OUT"
```

The replay checks the original accuracy archive SHA-256, runtime, source and
Stage 1 checkpoint pins, then decodes the original T2 validation arrays. All
eight fits must pass fresh, cold, warm, mixed and unseen at B1/B16 (first batch)
and B128 (all 512 paths). It stops at d256. It checks I-035d synthetic controls,
exact native instrumentation and skew, operator gap ≤1e-5, orthogonality error
≤1e-4 and no additional fresh antipode collapses at d64. At d1/16/64/256 it
requires no newly zero decode, both SU2 and SO3 p95 gaps to native ≤0.1°,
truth p95 increase ≤0.1° and retention of the native 10° pass in each view.
Smoke covers one fit at B1/B16. Local `--smoke --cpu-smoke` can substitute a
planted T2 when the Stage 1 ledger is absent.

The [GB10 replay](../results/t2-replay-2026-12-31/README.md) passed.
New runners default to the archived receipt and its independently pinned SHA-256.
For a replacement supply both `receipt` and `receipt_sha256` after verification.

```python
from slrn.orth_validation import T2
from slrn.t2_inference import load_runner

runner = load_runner(T2, 891701, "cuda:0")
backend = runner.path(len(starts), actions.shape[1])
decoded = runner(starts, actions)  # [B,4] starts and [B,D,3] actions
```

Use the pinned FP32 setup. The runner preserves the learned encoder, state cast
and decoder. T1 always runs native. T2 uses native for unsupported batches,
depths above 256, other hardware, autocast, changed matmul settings, or missing,
stale, partial or failed receipts. To roll back, pass `receipt=None`.
Checkpoint verification remains mandatory on both paths.
