# I-065 · Blind shallow acquisition from 32 visible pairs

**Measured DIAGNOSTIC · STOP · 2027-01-02.** All six recurrent arms
passed every gate on identity. None passed hidden. Direct failed
both. Depth remains closed. The [locked estimator](../../plan/ig-blind.md)
saw no generating chart family. It used a generic degree-six polynomial
basis chosen after earlier development probes. Blind here describes
access to the family. Discovery, replication and depth remain untested.

## Selected scores

Pairs are identity / hidden. Shallow joint requires ≥231 of 256 per
view. Changed joint needs ≥108 of 134 and ≥114 of 142 respectively.
At most two of 128 censored cases can stop early per view. Retention
must reach ≥99% among initially correct untouched answers. Every arm
retained all such answers, with denominators shown. Each hidden bin
has 128 hits. Direct selected update 3,500, all recurrent arms 5,000.

| Arm | Shallow | Changed | Premature | Retention denominators | Hidden bins 1–2 / 3–4 |
| --- | --- | --- | --- | --- | --- |
| Indexed | 253/174 | 132/106 | 0/4 | 129/77 | 98/76 |
| Unpacked indexed | 256/172 | 134/108 | 0/5 | 130/79 | 96/76 |
| IG | 240/155 | 131/92 | 2/11 | 115/68 | 89/66 |
| GRU | 239/161 | 129/92 | 2/12 | 118/75 | 93/68 |
| MLP | 232/144 | 128/87 | 2/12 | 119/64 | 84/60 |
| Loop | 240/166 | 131/92 | 1/9 | 119/74 | 95/71 |
| SSM | 241/151 | 132/89 | 2/13 | 115/66 | 92/59 |
| Bilinear | 245/157 | 132/90 | 2/12 | 123/73 | 90/67 |
| Direct | 63/50 | 54/42 | 8/9 | 29/21 | 50/0 |

## Where the hidden misses start

Count the first tick with visible error above .020 through the reference
hit, including trajectories with an earlier predicted STOP. This
post hoc decomposition includes the effects of earlier wrong reads.
The public goal column replaces only STOP on the original predictions.
Correction off uses the frozen learned reader and STOP on a fresh replay
of the same inputs with the decoder correction removed.

| Arm | First state miss at 1 / 2 / 3 / 4 | Full state prefix correct | Public goal joint | Correction off joint |
| --- | --- | ---: | ---: | ---: |
| Indexed | 45 / 20 / 8 / 3 | 180 | 174 | — |
| IG | 56 / 20 / 16 / 4 | 160 | 153 | 175 |
| GRU | 49 / 24 / 14 / 3 | 166 | 159 | 173 |
| MLP | 60 / 23 / 16 / 7 | 150 | 145 | 174 |
| Loop | 48 / 20 / 14 / 4 | 170 | 164 | 175 |
| SSM | 49 / 26 / 20 / 5 | 156 | 150 | 173 |
| Bilinear | 51 / 27 / 12 / 4 | 162 | 156 | 175 |
| Direct | 115 / 89 / 0 / 0 | 52 | 51 | — |

Indexed missed 82 hidden joint cases across 24 of 32 systems.
Its median first error was .00447, yet 45 queries failed immediately.
It got 253/256 hidden route prefixes right. Full-precision coefficient
storage gave 172/256 joint, two fewer than packed. These controls
implicate the shared fit on this support distribution. They cannot
separate sample size from approximation error.

IG got 251/256 hidden route prefixes right. The public goal reduced
premature stops from 11 to 7 while losing two joint solves overall.
Even perfect stopping cannot rescue the 96 state-prefix failures.
Removing correction improved hidden joint scores in every recurrent
arm. Three such replays reached 175, illustrating that the indexed score
is a reference rather than a strict bound. Loop had the highest observed
learned hidden count. One paired draw cannot establish a ranking.

**Decision.** Test nested support sizes once on a fresh paired split
with fixed model weights at evaluation. Compare the same estimator
at 32, 64 and 128 pairs per record and charge every extra pair.
An unpacked higher-degree control can reveal a basis limitation.
Keep the learned gate unchanged. A failure to improve would argue
against further support escalation.

## Receipt and replay

[Receipt](blind.json.gz) at `80fc3f1`, seed 891900, GB10, PyTorch
2.15.0+cu132, NumPy 2.5.5. Wall 361.27 s, charged 42.09–65.59 s per
arm. Both parts, gzip and uncompressed bytes matched transport hashes.
Raw SHA-256 `8f842029d257acc93af386902e5a5cf4e5188d24339375a2e9fa0942decddd16`.

Run `PYTHONPATH=. python -B docs/results/i065-2027-01-02/verify.py`
from the repository root. The [audit](verify.py) checks source and
weight hashes, inventory, finite traces, recorded budgets and selection.
It refits the archived development records, verifies packed values,
decodes coefficients independently and reruns the unpacked control.
CPU replay of the seven selected arms, six correction-off controls and
indexed control matched all archived metrics. Raw predictions agreed
at atol .0002 and rtol .00002. Independent scoring reproduced the learned
and paired public-goal counts. Training, data generation, timing and
the exposure ledger were not rerun. Unselected checkpoints and the
unpacked control have aggregate metrics only.
