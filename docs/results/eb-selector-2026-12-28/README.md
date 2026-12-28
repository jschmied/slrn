# I-029 · E-B step 2 · Answer-only selector controls

**Measured on 2026-12-28.** The combined treatment passed all eight new D4 seeds
in each family. Scalar positive initialization alone also passed 8/8. All 24 of
these fits scored 1,728/1,728 joint on ordinary novel slots. For the MLP the best
single change was positive initialization at 3/8. No single MLP change cleared
the 6/8 gate. The combination exceeded the separate scalar forecast of ≥7/8.

## Paired outcomes

Seeds are 891401–891408, shown by final three digits. Gains and losses compare
each treatment to its same-family, same-seed base. Full coverage means eight
distinct unambiguous operation winners at the last checkpoint. Every slot
pass/fail decision agreed with transfer to M8b.

| Family | Treatment | Pass | Passing seeds | Gains / losses | Failed despite full coverage |
| --- | --- | ---: | --- | ---: | --- |
| scalar | base | 2/8 | 401, 402 | 0 / 0 | — |
| scalar | positive | 8/8 | 401, 402, 403, 404, 405, 406, 407, 408 | 6 / 0 | — |
| scalar | balance | 5/8 | 401, 403, 406, 407, 408 | 4 / 1 | 402, 405 |
| scalar | anneal | 1/8 | 407 | 1 / 2 | — |
| scalar | combo | 8/8 | 401, 402, 403, 404, 405, 406, 407, 408 | 6 / 0 | — |
| mlp | base | 0/8 | — | 0 / 0 | 401, 404, 408 |
| mlp | positive | 3/8 | 403, 405, 408 | 3 / 0 | 401, 402, 404, 406, 407 |
| mlp | balance | 1/8 | 405 | 1 / 0 | 401, 402, 403, 404, 406, 407, 408 |
| mlp | anneal | 2/8 | 406, 408 | 2 / 0 | 401, 402, 404 |
| mlp | combo | 8/8 | 401, 402, 403, 404, 405, 406, 407, 408 | 8 / 0 | — |

**Measured endpoint diagnostics.** All 38 passing fits had full coverage, perfect
one-operation branch parity and orbit RMS below 0.000790. Of 42 failures, 22 lost
coverage and 20 retained it. Those 20 (two scalar and eighteen MLP) had parity
accuracy from 0.50 to 0.875 and orbit RMS from 0.115 to 0.3471. This includes
all seven MLP balance failures. Full coverage alone was insufficient. Repeated
arms share seeds, so the 80 fits do not represent 80 independent graph draws.

**Scope.** The identity prior supplies substantial information about selector
structure while the rotation matrices remain random and trainable. The combined
effect does not isolate a necessary component. The design omits two-change
arms. Endpoints cannot date slot loss or establish irreversible starvation.
This experiment tests the I-023 synthetic identity shift. Novel and familiar
IDs share graph structure. Generalization to other groups and independent
topology draws remains open.

## Training and gate

[Registration](../../exp-eb.md) `c37d345`, runner `ea4f354`. Each family
used the same eight training streams across five arms. Each fit used 12,000
updates on 96 K12 graphs per step, half d1 and half d2. Only answers supplied
targets. All arms retained ponder cost. Positive sets scalar scales to +1 or
initializes an identity path through eight MLP units. Balance penalizes KL of
the mean first-read softmax against uniform. Anneal mixes operations at a
temperature decreasing geometrically from 1 to 0.1 over 6,000 steps before
6,000 hard updates. Combo applies all three. Every evaluation used hard choices.

Joint requires the answer, whole route and first STOP to be correct together.
Per seed require ≥95% separately at each d1–8 after pooling K within depth.
A fixed family and arm needs ≥6/8 seeds. Neither twins nor transfer affect this gate.

## Records and checks

- [Gates by fit and memory](gates.csv) shows ordinary hits out of 288 at each
  d1–4, 192 at d5–6 and 96 at d7–8, twin counts, branch counts on correct
  reached prefixes, cap misses and final diagnostics. [Panels](panels.csv)
  retains 7,920 rows including K, answer, route, STOP and strict twins.
  [Decision](decision.json) includes paired seed lists.
- [Endpoint probes](probes.csv) show initial and final selector maps, ties,
  unused slots, coverage u, one-operation parity accuracy br, decoder accuracy
  and orbit RMS across 64 ordered left products and 12 coordinates. The final
  rows also report maximum absolute raw parameter change for each slot.
- [Costs and hashes](fits.csv) covers all 80 fits. Scalar used 283 trainable
  parameters and MLP 1,722. Summed NVIDIA GB10 training time was 5.176 h plus
  3.76 min of evaluation. Peak allocated CUDA memory was 42,246,656 bytes.
- Run and standalone audit logs matched byte for byte. A separate report check
  verified all hashes, paired initializations, graph order, panel inputs,
  selector coverage from maps, 160 depth gates, twins and paired outcomes.
  Branch and orbit probes come from the runner's checkpoint audit. No independent
  retraining or weight replay was performed for this record.
- SHA-256 of sorted `name report_sha256` lines including final LF
  `b62de099bbddd392896eb3a1715452bdfc31c936e1004236678ff92ab00d26dd`.
