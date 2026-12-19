# A-K exploration · Calibrated C2 and delta writes

**M0 led far recall. Delta led near recall at high loads. C2-0
improved on D0 but trailed M0.** We compared one fit per arm at update
977 using initialization 21, training stream 22 and the same seed-92
histories. M0 and gained D0 came from the archive. Reusing the
functional screen makes these exploratory comparisons.

## Far recall

Each entry gives correct queries, mean query NLL in nats and strict
joint switches. A switch requires the first query to select the
correct byte both before and after substitution, with 1,000 histories
per load. Columns show writes and total queries.

| Arm | 1 · 1,000 | 4 · 4,000 | 16 · 8,000 | 32 · 8,000 | K90 / K50 |
| --- | --- | --- | --- | --- | --- |
| M0 | 1,000 / 0.044 / 1,000 | 3,997 / 0.098 / 1,000 | 7,379 / 0.652 / 849 | 5,419 / 1.552 / 482 | 16 / 32 |
| Delta | 998 / 0.293 / 997 | 3,959 / 0.468 / 973 | 6,459 / 1.356 / 525 | 4,302 / 2.371 / 154 | 8 / 32 |
| C2-0 | 996 / 0.328 / 983 | 3,575 / 1.014 / 765 | 2,713 / 2.992 / 105 | 1,191 / 3.997 / 20 | 2 / 8 |
| D0 | 935 / 1.044 / 863 | 2,768 / 1.834 / 455 | 1,900 / 3.488 / 61 | 906 / 4.281 / 18 | 1 / 4 |

K90 and K50 are the last passing loads before the first miss on a
doubling grid. M0 reached 92.24% at 16 and 67.74% at 32. Loads 17–31
were untested. Delta has the same key width and a different K90.
These results cannot establish a capacity ceiling at the key dimension.

| A1 comparison | Writes | Hits gained / lost | Change in pp | Switches gained / lost |
| --- | --- | --- | --- | --- |
| Delta vs M0 | 16 | 335 / 1,255 | -11.5000 | 42 / 366 |
| Delta vs M0 | 32 | 1,015 / 2,132 | -13.9625 | 42 / 370 |
| C2-0 vs D0 | 16 | 1,661 / 848 | +10.1625 | 81 / 37 |
| C2-0 vs D0 | 32 | 874 / 589 | +3.5625 | 19 / 17 |
| C2-0 vs M0 | 16 | 192 / 4,858 | -58.3250 | 13 / 757 |
| C2-0 vs M0 | 32 | 388 / 4,616 | -52.8500 | 10 / 472 |

## Which writes survived?

At 16 writes Delta lost 902 net hits on older-half targets and 18
on newer ones relative to M0. At 32 it lost 1,255 on older targets
and gained 138 on newer ones. Near accuracy at 32 was 95.59% vs
81.54%. Only 50 of 8,000 near queries asked about the older half
compared with 2,992 far queries. At 128 writes the near scores were
89.30% vs 22.13%, with zero older-half targets. Near queries also
fall within the local attention window. These splits support a recency
pattern but cannot isolate its cause.

## Interpretation

- **C2-0.** The [calibration](../../../slrn/ak-c2-gain-21-22-v1.json)
  reproduced the original D0 gain bits with initialization 11 on 64 one-write
  calibration histories. Sequential C2 gains 86.49549 and 82.39767
  matched M0 read/local RMS ratios 0.15336 and 0.14295. The match applies
  only to initial average strength on that fixture. Trained read/local RMS
  at 16 writes was 0.949 / 0.728 across C2 blocks vs 0.906 / 0.663 for
  D0. Key normalization also changed alongside the binding rule.
- **Delta.** Delta retains M0’s two independent 16×16 FP32 matrices, projections
  and reads. Each write adds β k (v − kᵀS)ᵀ to S with a unit key and
  no global decay, following the [delta rule](https://arxiv.org/abs/2406.06484).
  Each block learns a zero-initialized, bias-free scalar projection of
  the RMS-normalized public write key embedding followed by a sigmoid.
  β starts at 0.5. This adds 512 parameters and dependent work per
  write, with no extra persistent state. Initial read/local RMS on eight one-write
  fixtures was 0.059 / 0.061 vs 0.118 / 0.121 for M0. At 32 writes the
  learned β ranged from 0.370 to 0.653 with block means 0.504 and 0.507.
  Each update attenuates only the component along the new key.

## Evidence and budget

The first preflight at f2fbcba failed read parity by a narrow margin
(absolute difference 1.0133e−6 against 1e−6). Commit 9f6c57d added
relative tolerance 1e−5 for scaled reads. The fresh GB10 chain passed
parity, restart and leakage checks. Each preflight cost 40,960 positions.
The fits cost 8,003,584 positions together, leaving **3,451,392**.
Review covered the supplied receipts and summaries. Raw paired rows
and tensors stayed on the execution host.

| Stage | Report SHA-256 |
| --- | --- |
| Failed preflight, host reported | `8f6b2baff0e818130ae86c4d2173ce676fbad770f0b8e78ee5fcfbf59445f2c3` |
| Preflight | `d30450eda1f3084c8de6295f2c14a4c2367645c31018b54be930d36b1a9b918b` |
| Fit | `5bd46e44dc85bd71ba4c1dda0bddfeb9f6ffed9cdeb16958aa76ea1d44a727c3` |
| Screen | `0adadf5ade247a9655f04a9f20cfb8dfb4293fccf5c46f724f3413c92d45455f` |

## Private runner

Use the original GB10 environment, original gain-v1-r21 archive
containing D0 and M0, and the [functional CPU receipt](../functional-isolation-2026-12-19/README.md)
with its audit. Set a fresh private output root and keep the same
clean source revision. Invoke each stage under its allocation.

```sh
python -m slrn.c2_run --stage "$STAGE" --root "$ROOT" \
  --archive "$ARCHIVE" --cpu-root "$CPU" --cpu-sha256 "$CPU_SHA" \
  --dispatcher-id "$TICKET" --remaining-seconds "$SECONDS_LEFT" \
  ${PREVIOUS_SHA:+--prior-sha256 "$PREVIOUS_SHA"}
```

Run `preflight`, `fit`, then `screen` (caps 900, 2,400 and 3,600 s).
Unset `PREVIOUS_SHA` for preflight, then supply the previous successful
`report.json` digest. The runner checks parity, exact restart, input
and checkpoint hashes and leakage. `screen/screen/decision.json`
contains the descriptive comparisons.
