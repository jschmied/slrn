# T2 structured inference replay • 2026-12-31 UTC

**Measured, I-035d engineering replay.** Dispatcher job `slrn-t2replay` ran
`484f793632a4f9df6c48f0ac91176253c29cf8d4` on NVIDIA GB10 with zero new draws.
All 120 cells passed through d256. The [receipt](receipt.json) records 51.81 seconds
including setup. Maximum operator gap was 3.70e-6, maximum orthogonality error
5.37e-7 and worst p95 angle to native across both views was 0.00134° (rounded).
Verify with `sha256sum -c SHA256SUMS` from this directory.

[New runners](../../plan/t2-replay.md) use this receipt by default. The original
inference module moved intact to `slrn/_t2_engine.py` to keep its source digest
independent of the receipt pin. The public `slrn.t2_inference.load_runner` supplies
the file and digest. The engine still checks all runtime, weight, source and parity
gates. T1 stays native.
