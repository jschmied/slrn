# I-032n results: eight plateau-stopped Phase B cells rerun without early stop, 2026-12-31

Plan: [docs/plan/i032n-noes-rerun.md](../../plan/i032n-noes-rerun.md). Runs at `c127035`; verification
re-run on GB10 CUDA at `78b7f57` (02:16, rc 0, both tiers). Files: `verify-s3k-78b7f57.json`, `verify-x12k-78b7f57.json`; `SHA256SUMS`
covers both run roots (kept in the ledger) and the verify outputs. The I-032 Stage 1 manifest verified in both (`i032_manifest_verified`).

| tier | arm | seed | steps | qualifies | d1 joint | d2 joint | first-1k trace parity |
|---|---|---|---|---|---|---|---|
| s3k | B0-B | 891502 | 3000 | no | 852/1536 | 360/1536 | identical 40/40 |
| s3k | B0-B | 891503 | 3000 | no | 696/1536 | 233/1536 | identical 40/40 |
| s3k | B0-B | 891504 | 3000 | no | 279/1536 | 214/1536 | identical 40/40 |
| s3k | B6r-B | 891502 | 3000 | no | 88/1536 | 59/1536 | identical 40/40 |
| s3k | B6r-B | 891503 | 3000 | no | 977/1536 | 507/1536 | identical 40/40 |
| s3k | B6r-B | 891504 | 3000 | no | 373/1536 | 246/1536 | identical 40/40 |
| s3k | B1-Urand-B | 891502 | 3000 | no | 715/1536 | 242/1536 | identical 40/40 |
| s3k | B1-Urand-B | 891504 | 3000 | no | 740/1536 | 249/1536 | identical 40/40 |
| x12k | B0-B | 891502 | 12000 | no | 852/1536 | 304/1536 | identical 40/40 |
| x12k | B0-B | 891503 | 12000 | no | 703/1536 | 290/1536 | identical 40/40 |
| x12k | B0-B | 891504 | 12000 | no | 638/1536 | 234/1536 | identical 40/40 |
| x12k | B6r-B | 891502 | 12000 | no | 981/1536 | 487/1536 | identical 40/40 |
| x12k | B6r-B | 891503 | 12000 | no | 977/1536 | 507/1536 | identical 40/40 |
| x12k | B6r-B | 891504 | 12000 | no | 788/1536 | 371/1536 | identical 40/40 |
| x12k | B1-Urand-B | 891502 | 12000 | no | 723/1536 | 276/1536 | identical 40/40 |
| x12k | B1-Urand-B | 891504 | 12000 | no | 630/1536 | 273/1536 | identical 40/40 |

Trace parity per tier: s3k identical 8, incomplete 0, mismatch 0; x12k identical 8, incomplete 0, mismatch 0.

Qualifying seeds per arm:

| arm | I-032 non-stopped cells | s3k rerun only | s3k combined (of 4) | x12k rerun only |
|---|---|---|---|---|
| B0-B | 0/1 | 0/3 | 0/4 | 0/3 |
| B6r-B | 1/1 | 0/3 | 1/4 | 0/3 |
| B1-Urand-B | 1/2 | 0/2 | 1/4 | 0/2 |

**Reading (registered rule).** No rerun cell qualifies at s3k or at x12k. No arm reaches `>= 3/4` through the reruns. For these eight
cells and these two endpoints (3,000 and 12,000 updates) the 1k plateau stop was harmless. The finding does not extend to other cells,
seeds or longer schedules. The I-032 verdict is preserved.
