# I-066 · Support size and polynomial approximation

**Measured DIAGNOSTIC · STOP · 2027-01-02.** No trained arm passed
the [locked gates](../../plan/ig-support.md). Stop increasing support.
On hidden observations most gains came by 64 pairs. At 128 pairs the
higher-degree indexed control nearly solved the task. This motivates
testing whether a shared representation can attain comparable accuracy
with less evidence, compute or storage. The earlier STOPs stand.

## Hidden hits on the same 256 queries

Train and select at 128 pairs only. Replay identical weights with
each nested support prefix passed to the generic estimator. The neural
writer always sees the first 32 pairs. Each gain/loss pair counts
newly correct and newly incorrect queries when changing support.
The correction-off column uses the frozen 128-pair models. The public
goal column changes only STOP on the selected 128-pair predictions.

| Arm | 32 | 64 | 128 | 32→64 +/− | 64→128 +/− | First state misses 32/64/128 | Correction off | Public goal |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| Indexed | 162 | 212 | 211 | 63/13 | 18/19 | 53/16/17 | — | 211 |
| IG | 150 | 205 | 201 | 66/11 | 20/24 | 53/17/16 | 204 | 204 |
| GRU | 156 | 207 | 209 | 63/12 | 18/16 | 53/19/14 | 210 | 210 |
| MLP | 156 | 207 | 209 | 62/11 | 19/17 | 55/20/16 | 209 | 207 |
| Loop | 158 | 209 | 202 | 63/12 | 17/24 | 52/17/17 | 208 | 203 |
| SSM | 160 | 209 | 211 | 63/14 | 18/16 | 53/17/16 | 210 | 212 |
| Bilinear | 154 | 209 | 204 | 65/10 | 18/23 | 55/17/17 | 208 | 205 |
| Direct | 61 | 78 | 77 | 22/5 | 6/7 | 76/39/37 | — | 79 |

The packed indexed fit missed at least one hidden hit in 30, 15 and
17 of 32 systems respectively. The 64→128 net loss of one masks 37
flips. For changed hidden hits indexed scored 70, 89 and 89 of 109
(gains/losses 25/6 then 6/6). IG scored 67, 82 and 81 (20/5 then
7/8). SSM tied indexed for original hits at 128. No clear incremental
learned advantage emerged. This is one initialization and one draw.

## Primary gate at 128

Pairs give identity / hidden. Shallow requires ≥231/256 in each view,
changed ≥115/143 and ≥88/109, premature ≤2/128 each and retention
≥99% with a positive denominator. All retained every initially correct
untouched case. The denominators below show the size of that subset.
Every learned arm exceeded the premature limit in both views.

| Arm | Step | Shallow | Changed | Premature | Retention denominators |
| --- | ---: | --- | --- | --- | --- |
| IG | 3500 | 248/201 | 134/81 | 3/7 | 115/114 |
| GRU | 3500 | 251/209 | 137/83 | 4/4 | 117/122 |
| MLP | 3500 | 248/209 | 136/79 | 4/4 | 115/120 |
| Loop | 5000 | 252/202 | 138/86 | 4/8 | 117/111 |
| SSM | 3500 | 252/211 | 132/84 | 3/5 | 116/120 |
| Bilinear | 5000 | 250/204 | 138/84 | 4/8 | 116/115 |
| Direct | 5000 | 97/77 | 71/37 | 11/6 | 44/43 |
| Indexed | — | 255/211 | 143/89 | 1/2 | 119/120 |
| Unpacked degree 6 | — | 256/212 | 143/90 | 0/1 | 119/126 |
| Unpacked degree 10 | — | 256/255 | 143/108 | 0/0 | 119/135 |

Unpacked degree six scored 164/210/212 hidden hits as support grew.
At fixed 128, raising degree to ten improved the unpacked score by
43 hits, reaching 127/128 at depths 1–2 and 128/128 at depths 3–4.
The coefficient budget rose from 896 to 2,112 bytes, compared with 384
persistent bytes for the packed models. This supports a degree-six
approximation limit here. It cannot establish an asymptotic error floor
or credit any learned cell for the larger classical control.

## Verification

[Receipt](support.json.gz) at `6d7f370`, seed 891901, GB10, PyTorch
2.15.0+cu132, NumPy 2.5.5. Wall 368.94 s and 42.17–62.02 s charged per
arm. 204,800 rendered support transitions and 160,000 training queries
per arm with shared setup. All four part hashes and the gzip hash matched.
Uncompressed SHA-256 `ae86fdb9e83468ff152a2e2b96b6b0a78f94ae7fdc3dedf0a26217e9bde6f8d2`.

Run `PYTHONPATH=. python -B docs/results/i066-2027-01-02/verify.py`
from the repository root. The [verifier](verify.py) checks pins,
inventory, checkpoint selection, finite traces and recorded limits,
refits nested banks from archived support and reruns the unpacked
controls. CPU replay matched metrics for all 42 packed predictions
(seven selected, six correction-off and one indexed at each size).
Raw predictions agreed within atol .0002 and rtol .00002. Independent
scoring reproduced the paired public-goal counts. Other checkpoints
and unpacked controls have aggregate scores only. The audit does not
rerun training, generation, clocks or the seed ledger.
