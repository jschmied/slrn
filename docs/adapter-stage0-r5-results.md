# Stage 0 results · revision 5 natural questions

**Stop and simplify the benchmark.** The 0.5B primary returned `try_1.5`.
The 1.5B fallback returned `stop_simplify`. Both models missed both
thresholds at both loads. Neither reached the adapter wiring checks.
These results measure a frozen full-context reference. They tell us
nothing directly about learned memory performance.

## Gate and receipts

The [stage 0 protocol](adapter-stage0.md) requires at least 3,277 of
4,096 original answers and 410 of 512 strict switches in **each** cell,
among 512 possible values. A switch requires correct answers both before
and after the edit on the one changed key. The 3,584 unchanged questions
per cell contribute only to the collateral flip diagnostic on edits.
Each load used 512 histories, eight questions per history and a 512-token gap.

| Qwen | N | Space | Original / 4,096 | Strict / 512 | Flips / 3,584 | Mean NLL original / edited |
|---|---:|---|---:|---:|---:|---:|
| 0.5B | 16 | Restricted | 2,408 (58.79%) | 245 (47.85%) | 452 | 1.4405 / 1.4366 |
| 0.5B | 16 | Full | 2,234 | 220 | 507 | 1.8926 / 1.8856 |
| 0.5B | 32 | Restricted | 1,798 (43.90%) | 177 (34.57%) | 327 | 2.7181 / 2.7030 |
| 0.5B | 32 | Full | 1,501 | 138 | 417 | 3.5798 / 3.5694 |
| 1.5B | 16 | Restricted | 3,078 (75.15%) | 345 (67.38%) | 198 | 0.8620 / 0.8780 |
| 1.5B | 16 | Full | 3,079 | 342 | 191 | 0.8938 / 0.9085 |
| 1.5B | 32 | Restricted | 2,957 (72.19%) | 335 (65.43%) | 148 | 1.0962 / 1.0999 |
| 1.5B | 32 | Full | 2,950 | 337 | 145 | 1.1343 / 1.1381 |

NLL averages all eight questions per history in each version. The
full-vocabulary comparison uses the recorded top token over all logits.
Restricting the answer set did little for the fallback.

## Where the errors occurred

Restricted hits by write quarter, oldest to newest. Each quarter has
1,024 original answers and 128 strict trials. The final two columns
partition strict trials by the relative positions of the target and
the other record with its relation.

| Qwen | N | Original hits | Strict hits | Target earlier | Other name earlier |
|---|---:|---|---|---:|---:|
| 0.5B | 16 | 746 / 637 / 597 / 428 | 84 / 70 / 59 / 32 | 159/265 | 86/247 |
| 0.5B | 32 | 777 / 522 / 282 / 217 | 87 / 49 / 26 / 15 | 145/272 | 32/240 |
| 1.5B | 16 | 971 / 879 / 698 / 530 | 123 / 101 / 69 / 52 | 242/265 | 103/247 |
| 1.5B | 32 | 945 / 830 / 657 / 525 | 113 / 95 / 70 / 57 | 241/272 | 94/240 |

For each incorrect restricted original prediction, count how many facts
had that value. Classify unique matches by the field shared with the
target. Multiple matches remain ambiguous. The last column is a subset
of same-relation errors where the other name appeared first.

| Qwen | N | Errors | Same relation | Same name | Neither | Multiple | Absent | Earlier same relation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 16 | 1,688 | 750 | 225 | 531 | 42 | 140 | 469/750 |
| 0.5B | 32 | 2,298 | 740 | 71 | 876 | 103 | 508 | 612/740 |
| 1.5B | 16 | 1,018 | 685 | 182 | 127 | 19 | 5 | 647/685 |
| 1.5B | 32 | 1,139 | 806 | 112 | 149 | 64 | 8 | 753/806 |

The fallback usually returned a value from the history. Its most common
error matched the relation but belonged to another name. Relative order
covaries with absolute position, so this association cannot establish a
copy mechanism. [Revision 6](adapter-r6.md) preserves both foils and
changes only the query.

## Provenance and verification

Implementation `20fa335163d531197d6be2933ad2bf96719f6ffb`, rendered data
`f5a22654a795926754c1922566e1befee5dd5df61f8d8bf08c81aeeb32888a59`.
Both receipts specify NVIDIA GB10, BF16, Python 3.12.3, PyTorch
2.15.0+cu132, CUDA 13.2 and the pinned model and tokenizer snapshots.
The reports include 957,168 and 1,203,876 forward positions for N16 and
N32 respectively.

| Qwen | N16 scoring s | N32 scoring s | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|
| 0.5B | 26.458 | 31.223 | 1,109,938,688 | 1,203,765,248 |
| 1.5B | 66.354 | 81.712 | 3,330,098,688 | 3,611,295,744 |

Scoring includes logging and excludes setup. Memory figures come from
the process allocator. Private report SHA-256 digests are recorded below.

- 0.5B primary `a230e2384b30f583e94078ad187f03d6c9b290bd136b0520dce69a6b2688b8e9`
- 1.5B fallback `3fa9f960a968f4c7e718848f689f081c105bf8e79f7cc3c18fc39d630bf0d45a`

The fallback links the primary digest. Both plans, source hashes, cell
summaries, indexed prediction files and their digests were checked.
Regenerating each draw and joining it to the recorded top tokens reproduced
the decisions, flip counts and diagnostics. Aggregating the saved NLLs
reproduced the reported means. Raw logits and dispatcher logs were
unavailable for independent verification.
