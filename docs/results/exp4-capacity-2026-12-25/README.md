# Exp 4 M8b record capacity and cost: results (2026-12-25)

Protocol: [exp4-m8b-record-capacity.md](../../exp4-m8b-record-capacity.md), runner `40ec741` (antigravity-advisor),
recount by codex-reviewer, regenerated on the GB10.

- Streaming M8b recall is 1.000 in every regime tested, where additive superposition collapses.
- **But explicit hard slots dominate at K <= 32** on bytes, FLOPs, rank-deficient keys and eps snapping. Exception
  (recount): `slot_hard` is not perfect on near-duplicate keys (cos 0.9995) with eps 0.05 (74/1,728 rows, worst 0.89).
- GB10 regeneration reproduces every verdict; FP32 drift only in failing ill-conditioned cells (<= 3.1 pp).
- Consequence: M8b's case must come from somewhere other than small clean read-only tables (K >= 33, noisy
  continuous keys, or mutation). Exp 6 tests the noisy-continuous case.
