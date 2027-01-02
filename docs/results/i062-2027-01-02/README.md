# I-062 · Can the paired cells solve four-step queries?

**Measured DIAGNOSTIC · STOP · 2027-01-02.** All seven arms scored
0/128 in both depth bins of both views at the selected checkpoint,
0/132 and 0/139 on changed hits, and 0/0 on retention. Empty retention
fails the [lock](../../plan/ig-shallow.md). Both checkpoints had zero
original shallow solves, so the tie rule selected 500 for every arm.
No depth run, ranking or confirmation follows.

## Selected checkpoint

Each pair lists identity / hidden counts on the 256 original hits per
view. Premature STOP uses 128 censored cases per view. The first state
column measures tick one alone within .02. Route requires the full prefix.

| Arm | Start within .02 | First route | First state | Route | Exact STOP | Premature | Charged s |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| IG | 42/54 | 133/126 | 0/0 | 86/82 | 36/46 | 24/29 | 10.36 |
| GRU | 14/12 | 132/126 | 0/1 | 85/83 | 8/3 | 4/6 | 8.47 |
| MLP | 16/11 | 133/126 | 0/0 | 87/84 | 9/10 | 14/14 | 7.13 |
| Loop | 37/29 | 130/119 | 0/0 | 79/77 | 14/13 | 5/15 | 8.92 |
| SSM | 15/16 | 137/120 | 0/0 | 85/77 | 1/1 | 0/1 | 7.10 |
| Bilinear | 13/18 | 140/126 | 0/0 | 87/83 | 14/18 | 13/27 | 6.99 |
| Direct | 18/19 | 119/124 | 0/1 | 76/77 | 46/39 | 21/24 | 6.90 |

All accepted every original hit and refused all 384 erased twins per
view. Median first-step error ranged from .702 to .728 on identity
and .711 to .736 on hidden. This failure already appears before
accumulated rollout error. In the last 100 updates, mean state loss
spanned .137–.149, STOP .476–.494 and refusal <.0004. Scales alone
cannot identify gradient competition. The fixed 1,000 updates consumed
3.8–5.8% of each 180 s limit. The limit never cut training short.

**Mechanism diagnosis.** For a fixed namespace the first two keys are
constant. The [linear query](../../../slrn/ig_cells.py#L158) gives a
logit difference of the form f(start) + g(lines, roles). Take two
starts on opposite sides of the same line. Swapping public token roles
must reverse which start scores higher. An additive offset preserves
their ordering. Even unlimited steps and a route loss cannot give this
reader the general first decision. Direct emits separate action scores
but its memory read has the same limitation. Training omitted explicit
route loss. This does not isolate a cause for poor state reconstruction
or measure the quality of the writer given correct reads. A new shallow
screen should test the first transition separately and supply an interaction
between decoded state, routing line and role order before reading.

## Attempts and verification

- [Interrupted](killed.json.gz) at `0cb93c7`, 891894. The dispatcher
  reported a watchdog kill. Three pilot timing rows survive with no
  scored checkpoints. This draw remains consumed and INCOMPLETE.
  Raw SHA-256 `dd0c44bc1cda46b69825fdad381e39b7e66d4e730a6eb6f7245206b4058e9ce0`.
- [Replacement](shallow.json.gz) at `b568132` changed the seed only
  to 891897 in the runner. GB10, PyTorch 2.15.0+cu132, NumPy 2.5.5,
  55.879 s reported wall time and at most 64 MiB reserved by PyTorch.
  Raw SHA-256 `4c9b71bf838955203875178d5c85db971bc057e257f1f79f171cf7aa484b334f`.

From the repository root run
`PYTHONPATH=. python -B docs/results/i062-2027-01-02/verify.py`.
The [audit](verify.py) checks raw and source hashes, independently
scores the archived selected predictions, validates chosen weights and
replays edits, restorations and predictions on CPU. Every selected
metric matched, including unrelated results. Float comparisons use
atol .0002 and rtol .00002. Only summary metrics survive for step
1,000. Timing, dispatcher logs, exposure ledger and training are outside
this replay. It uses archived development targets without regenerating
the split. First-step diagnostics are post hoc.
