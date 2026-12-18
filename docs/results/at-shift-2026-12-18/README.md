# A-T shifted controls · 18 December 2026

**STOP after one completed screen.** At 32 writes, local T1-shift
answered 8 of 1,000 distant queries correctly. Its upper confidence
bound was **1.4000%**, above the **1.390625%** ceiling by 0.009375
percentage points. The [registered rule](../../at-redesign-proposal.md#proposed-decision-sequence)
requires every negative-control cell to pass. The run recorded
`passed=false`, `stop="screen failed"` and one reason,
`T1 seen N=32 upper95 exceeds 0.01390625`.

No retry, escalation, memory comparison or change to the gate follows.
The native A-T stop stands. Holdout and spacing remain sealed for this
experiment. H2-T remains unanswered.

## Registered results

The two seed-11 controls rotate each query at the requested time.
Keys, masks and cache positions retain chronological time. T0 has global
attention and T1 has two local blocks. Here **near** means lags
8, 16, 24 and 31, and **seen** means 128, 160, 192 and 224.

Both controls locked at **977 updates**. Each scored 1,000/1,000 on
its deciding validation cell at four writes (T0 seen and T1 near).
T0 scored 1,000/1,000 in each of 16 validation cells. T1 scored
1,000/1,000 in each near cell and 2–7/1,000 in the seen cells.
Training consumed 4,001,792 positions per control, bringing A-T to
28,008,448 positions including the native run. Neither control continued
to 2,442 updates.

The scored screen covered 22,000 histories. The [aggregate tables](summary.json)
give raw counts, per-offset estimates and intervals, NLL, candidate
hits and mass, wrong stored and unstored answers, capacity, training
records and evidence hashes. Each cell has 250 histories per original
offset. Repeated requests share a history.

- **Main sweep and replication.** T0 scored 1,000/1,000 in every near,
  seen and separate seen cell. T1 scored 1,000/1,000 in every near
  cell, including 1,000/1,000 on the edited labels at four writes.
  K90 and K50 both reached at least 128 writes on the T0 curves and
  T1 near. Both were below one write on T1 seen.
- **Interventions.** At two and four writes, T0 near, T0 seen and T1
  near each answered every request correctly on all 1,000 histories
  per cell. Every paired winner changed and both answers were correct.
  T1 seen answered 5/2,000 and 13/3,000 requests correctly, respectively,
  with zero fully correct pairs in either cell. These two descriptive
  intervention cells are outside the ten negative-control bounds.

### T1 seen negative control

Each row has 1,000 histories. The fourth column is the descriptive
two-sided 95% interval. The decision uses the last column, recomputed
with [the registered estimator](../../../eval/decision.py) from the four
offset counts. Both use 10,000 offset-stratified history draws and seed
11. Different random draw sequences can give different endpoints.

| Series | Writes | Hits at 128 / 160 / 192 / 224 | Accuracy [95% interval] | Gate upper bound |
| --- | ---: | --- | ---: | ---: |
| Sweep | 1 | 2 / 2 / 1 / 0 | 0.5% [0.1%, 1.0%] | 1.0% |
| Sweep | 2 | 2 / 1 / 0 / 2 | 0.5% [0.1%, 1.0%] | 1.0% |
| Sweep | 4 | 2 / 0 / 0 / 2 | 0.4% [0.1%, 0.9%] | 0.8% |
| Sweep | 8 | 3 / 0 / 1 / 0 | 0.4% [0.1%, 0.8%] | 0.8% |
| Sweep | 16 | 2 / 3 / 0 / 0 | 0.5% [0.1%, 1.0%] | 1.0% |
| Sweep | **32** | **4 / 0 / 1 / 3** | **0.8% [0.3%, 1.4%]** | **1.4%** |
| Sweep | 64 | 0 / 0 / 2 / 1 | 0.3% [0.0%, 0.7%] | 0.7% |
| Sweep | 128 | 2 / 2 / 1 / 1 | 0.6% [0.2%, 1.1%] | 1.1% |
| Separate | 2 | 0 / 2 / 1 / 0 | 0.3% [0.0%, 0.7%] | 0.7% |
| Separate | 4 | 0 / 0 / 4 / 0 | 0.4% [0.1%, 0.8%] | 0.8% |

Incrementing the distant target value modulo 256 changed **no T1
logit** across these 10,000 histories. The maximum absolute change
was 0 in every cell, below the 0.00001 tolerance. This edit check
passed independently of the statistical miss.

## Post-hoc analysis · no effect on the decision

### Could a visible write explain the eight hits?

Only **one of eight** hits had a matching value within reach. The
runner reported two predicted classes at 32 writes, 135 on 630 rows
and 3 on 370. The regenerated targets included six 135s and nine 3s.
Of those 15 opportunities, three 135s and five 3s matched the prediction.
The predictions were concentrated on two classes, but these counts do
not establish which input features selected between them.

We regenerated the ordered seed-11 `seen` stream with the
[committed generator](../../../data/at_shift.py), without running a model.
Both the 8,000-history digest and the 32-write cell digest matched the
CPU registry. The eight runner-supplied ID prefixes each matched a
unique row in the cell with the reported lag and target. Their zero-based
indices in the full stream were 5119, 5272, 5387, 5496, 5562, 5601,
5622 and 5771. Only row 5119 shared the target value (3) with a local
write, at lag 27. Even there the match alone cannot show copying.

Each T1 block can see back 31 positions because the 32-position
window includes the query. Two blocks can relay information from
at most 62 positions back. All three candidate writes lie beyond
both ranges. For each history let *m* count other writes in range.
With independent uniform byte values, the chance that **any** of
those writes matches the target is `1 − (255/256)^m`. Summing over
the actual positions gives the following expectations.

| Reach | Writes across 1,000 rows | Expected rows with a match | Observed | Among eight hits |
| --- | ---: | ---: | ---: | ---: |
| 1–31 | 2,044 | 7.95 | 7 | 1 |
| 1–62 | 4,135 | 16.03 | 22 | 1 |

A single prediction independent of the hidden target has one chance
in 256 to be correct, even if it always copies one local write. That
gives **3.90625 expected hits per 1,000**. The larger any-match counts
measure opportunities across several values. Seven correct predictions
had no matching local write at all.

### How often could ten chance-level cells stop the screen?

For independent uniform targets and predictions blind to each target,
the count X in one cell follows Binomial(1,000, 1/256).
The exact tail P(X ≥ 8) is **4.5412%**. Under independence across
ten cells the probability of at least one such count is
`1 − (1 − 0.04541177715)^10`, or **37.17%**.
A nominal 95% interval describes a single cell. Its 5% complement
does not give the stop probability for the ten-cell decision.

We also checked the actual gate, which depends on the distribution
of hits over offsets. With NumPy 2.5.5 we enumerated all 3,060 ordered
quadruples of nonnegative hit counts totaling 0 through 14. For each
offset with h hits we supplied h ones and 250 − h zeros to
`eval.decision._upper95` with one query per history, keeping the
zero-hit fallback. All splits through seven hits passed. Every split
from eight through fourteen missed, including all 165 splits of eight.
The unexamined tail P(X ≥ 15) is 0.00001437. Assigning that tail
either outcome bounds the ten-cell chance of a stop at **37.16% to
37.18%** under the same independence assumptions.

These are reference probabilities for a specified chance model.
Shared training and repeated inputs deserve attention when applying
the calculation to actual experiments. The result neither estimates
the probability of leakage nor overrides the observed STOP.

### What would require a separate decision?

Before any new data, specify the acceptable excess above chance,
the risk of clearing a leaky control and the risk of stopping a clean
one across the whole family. Predeclare the cells, dependence assumptions,
interval or test, behavior at zero hits and required sample size.
Check operating characteristics under chance and plausible leakage,
retain the target-edit check and decide how to handle repeated histories.
A new protocol would need fresh data, explicit budget and approval.
This run cannot serve as confirmation for a rule chosen after seeing it.

## Evidence and limits

One exclusive GB10 job at `3e5ec2fd174a00114441564328a88e2d53bb6d4e`
used the [documented procedure](../../at-shift-runbook.md) and
the reviewed CPU receipt. CPU geometry passed 432/432 requests.
The largest absolute FP32 parity errors were 1.55e−6 (T0) and
1.31e−6 (T1). The dispatcher reported 22:37:17–22:39:07 CET on
18 December, 110 seconds through process exit, within the 360-second
limit. Internal elapsed time was 107.204 seconds. Exit code 1 records
the completed negative decision. The timeout wrapper allowed a
ten-second termination grace period beyond 360 seconds, unused here.

The original report SHA-256 is
`734cb9e1e6249a933cf095e0222ec3b4cebdc649fe3153354fa4f5073334d852`.
The aggregate extract retains the five scored stream digests, the
paired-file hash and the attempt, preflight, lock and report hashes.
We checked the stage records against each other, the reviewed CPU
configuration and the stream commitments. All ten gate bounds
reproduced from the offset counts. Checkpoints, complete paired rows
and dispatcher logs stayed with the runner. Prediction frequencies,
hit identities and external times rely on its extracts. We did not
independently replay predictions or audit every private row.
