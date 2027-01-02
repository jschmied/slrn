# I-063 · Supervised routing and prefix curriculum

**Measured DIAGNOSTIC · STOP · 2027-01-02.** No arm passed the
[second shallow screen](../../plan/ig-curriculum.md). Each selected
model solved zero of 128 depth 3–4 hits in each view. No depth run,
ranking or confirmation follows. This joint change in data, training
and reader does not identify a causal effect of the curriculum.

## Selected outcomes

Each pair lists identity / hidden. Original hit denominators are
256 per view, changed hits 123 / 139, premature STOP 128 / 128.
Route and state require the entire active prefix. The gate uses the
first predicted STOP. Retention uses initially correct untouched cases.

| Arm | Step | Route | State | Exact STOP | Joint | Changed | Premature | Retained (identity, hidden) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| IG | 6000 | 226/220 | 2/1 | 136/134 | 1/1 | 1/1 | 7/19 | 1 of 1, empty |
| GRU | 6000 | 226/220 | 1/2 | 125/120 | 1/1 | 1/0 | 12/17 | 1 of 1, empty |
| MLP | 6000 | 231/219 | 3/0 | 140/126 | 2/0 | 0/1 | 9/20 | empty, empty |
| Loop | 9000 | 229/217 | 1/1 | 148/126 | 0/1 | 0/0 | 26/24 | empty, 1 of 1 |
| SSM | 9000 | 231/224 | 3/3 | 157/144 | 3/1 | 3/0 | 12/19 | 2 of 3, empty |
| Bilinear | 6000 | 223/218 | 1/0 | 143/122 | 1/0 | 2/0 | 10/16 | empty, empty |
| Direct | 6000 | 172/172 | 5/0 | 85/84 | 3/0 | 1/0 | 13/12 | 1 of 2, empty |

## Post hoc transition diagnosis

Median Euclidean errors at the decoded start and ticks 1–4 use original
hits active at that tick, even after an incorrect predicted STOP. Initial
reconstruction is diagnostic only. The state threshold is **.020** at
each active tick. Identity sample sizes are 256, 256, 163, 128, 35.
Hidden sizes are 256, 256, 157, 128, 37.

| Arm | Identity start → 1 → 2 → 3 → 4 | Hidden start → 1 → 2 → 3 → 4 |
| --- | --- | --- |
| IG | .043 .131 .220 .265 .316 | .046 .185 .206 .298 .339 |
| GRU | .038 .128 .207 .266 .312 | .039 .187 .248 .329 .376 |
| MLP | .038 .113 .168 .211 .265 | .037 .181 .231 .324 .386 |
| Loop | .043 .126 .198 .295 .439 | .046 .176 .253 .359 .417 |
| SSM | .056 .109 .154 .212 .316 | .057 .162 .188 .274 .359 |
| Bilinear | .041 .133 .189 .249 .299 | .042 .206 .249 .325 .366 |
| Direct | .042 .149 .376 .483 .485 | .040 .201 .404 .481 .427 |

The active set shrinks. Holding the depth-four cohort fixed, IG tick
medians still grow from .108 to .316 on identity and .148 to .339 on
hidden. IG got the first route right on 251 / 252 of the 256 cases
per view, yet only 7 / 4 first states fell within tolerance. Even on
correct first routes the medians are .128 / .183, over six and nine
times tolerance. The improved routes relative to [I-062](../i062-2027-01-02/README.md)
leave a large transition error before compounding. Later routing and
premature stopping also remain unresolved.

**Support-only probe.** Fit a visible affine map by least squares to
each token's 32 pairs. Use the actual public start and the archived
first read logits. Mixing the two predictions by softmax gets 175–204
identity cases within .02 across the seven arms. Using the argmax
gets 247–253, including 251 for IG. On hidden, the argmax gives just
7/256 for every arm. This tests one step and replaces the decoded
start and learned transition together. It motivates testing a
support-fitted nonlinear operator and discrete read, with a separate
control for what the operator alone buys.

## Receipt and replay

[Raw outputs and weights](curriculum.json.gz) at `09c3ccd`, one paired
development seed 891898, GB10, PyTorch 2.15.0+cu132, NumPy 2.5.5.
Wall 556.46 s, charged 67.14–106.17 s per arm. Uncompressed SHA-256
`9f976bcb496483c605283f2b7e2eecaa7b753817fbb8a6798bfaa0bdf63b5dc1`.
Both transport parts and the reassembled gzip matched the sender's hashes.

From the repo root run `PYTHONPATH=. python -B docs/results/i063-2027-01-02/verify.py`.
The [audit](verify.py) checks source and weight pins, the four checkpoints'
aggregate selection accounting, loss traces, budgets and selected output
metrics. CPU replay of selected weights reproduced every metric including
edits, with raw predictions compared at atol .0002 and rtol .00002.
Independent scoring of the archived predictions agreed. Other checkpoints
have summary counts only. Ledger, timing and generation were not rerun.
