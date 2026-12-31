# I-035i · Can learned action features reproduce the frozen T2 operator?

**Measured verdict · UNRESOLVED.** Native passed 8/8. Every replacement
passed 0/8, for two different reasons. Of 56 procedure–checkpoint pairs,
46 abstained at the internal check and 10 submitted and failed. Three
submissions reused a selected baseline. All seven distinct replacements
already exceeded the 0.1° native discrepancy limit at the first step.

[Protocol](../../exp-x5op.md) · [design](../../plan/x5-operator-replacement.md) ·
[R-014](../../research/ideas/r-014.md) · [formal report](study.json) ·
[checksum](SHA256SUMS)

## What reached evaluation

**Measured, I-035i.** GB10 CPU, one thread, 2026-12-31. The operator ran
`7facfac` with runner `f634abe` and validation seed 891842. Eight frozen
T2_SU2 L-orth a1 checkpoints shared one action schedule. Each procedure
received the same masked latent transitions for its checkpoint. The state,
encoder, decoder and orthogonal recurrence stayed fixed. Only the replacement
operation map varied. The design supplies privileged latent probes.

Each cell is the selected **internal p95 Euclidean transition error** on
64 check actions × four probes, after fitting on 256 other actions × four
probes. **Bold** means submitted (≤0.005 before rounding). Plain values
mean abstention. For fixed bases the reported value is the best of three
ridge penalties. Regression chose among linear, cubic, sixth-degree and
projected matrix fits. Adapt used its final iterate at frozen's selected
penalty. It had no checkpoint search.

| Checkpoint | Linear | Cubic | Sixth | Matrix | Frozen | Regression | Adapt |
|---|---:|---:|---:|---:|---:|---:|---:|
| 891701 | 0.00545428 | 0.00613743 | 0.00903290 | 0.08566172 | 0.00781077 | 0.00545428 | 0.00584410 |
| 891702 | **0.00468362** | **0.00464343** | 0.01197132 | 0.09084073 | 0.00657667 | **0.00464343** | 0.00723181 |
| 891703 | 0.00527815 | 0.00620226 | 0.01218527 | 0.08898409 | 0.00863627 | 0.00527815 | 0.00662044 |
| 891704 | 0.00604681 | 0.00780370 | 0.01023517 | 0.08702302 | 0.01023962 | 0.00604681 | 0.00789579 |
| 891705 | **0.00474145** | 0.00534481 | 0.00816813 | 0.08705438 | 0.00540550 | **0.00474145** | **0.00431327** |
| 891706 | **0.00418499** | 0.00539398 | 0.00906987 | 0.08181396 | 0.00574085 | **0.00418499** | **0.00391200** |
| 891707 | 0.00530256 | 0.00572709 | 0.01114561 | 0.09140657 | 0.00680706 | 0.00530256 | **0.00402307** |
| 891708 | 0.00596843 | 0.00717763 | 0.01397801 | 0.08242680 | 0.01033398 | 0.00596843 | 0.00503285 |
| **Submitted** | 3 | 1 | 0 | 0 | 0 | 3 | 3 |
| **Abstained** | 5 | 7 | 8 | 8 | 8 | 5 | 5 |
| **Passed** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Regression selected cubic on 891702 and linear on the other seven.
Its three submissions reuse cubic on 891702 and linear on 891705 and
891706. Four checkpoints produced at least one replacement. Adapt reduced
internal error relative to frozen on 7/8 fits, but crossed the submission
threshold on only three. All eight adaptations reached the 200-iteration
limit with valid final iterates. No time, byte or memory cap was hit.

## Fidelity and truth after submission

**Measured, I-035i.** Each row below is a distinct submitted program on
512 paths. Values are signed SU(2) p95 angles in degrees. Gap compares the
decoded replacement with native. Truth compares each with the independent
Hamilton product. The frozen rule requires both SU(2) and SO(3) to pass at
d1, d16, d64 and on each ordering of the first pair. It requires gap ≤0.1°,
truth ≤10° and truth regression ≤0.1° in every cell. The 0.005 internal
threshold uses different units and different observations.

| Checkpoint | Procedure | d1 gap | d16 gap | d64 gap | d64 truth | d64 native truth |
|---|---|---:|---:|---:|---:|---:|
| 891702 | linear | 0.2272 | 0.7974 | 1.5714 | 1.9582 | 2.5410 |
| 891702 | cubic | 0.2698 | 0.8543 | 1.7218 | 2.6929 | 2.5410 |
| 891705 | linear | 0.2454 | 0.9144 | 1.6939 | 2.2109 | 2.9012 |
| 891705 | adapt | 0.2360 | 0.7911 | 1.4272 | 3.4132 | 2.9012 |
| 891706 | linear | 0.2306 | 0.8089 | 1.6086 | 1.6973 | 2.3416 |
| 891706 | adapt | 0.2043 | 0.5728 | 1.1063 | 2.5995 | 2.3416 |
| 891707 | adapt | 0.2103 | 0.9551 | 1.8740 | 2.6191 | 2.0541 |

Every submitted program missed signed fidelity at all five evaluations,
including both orders. All stayed within the absolute 10° truth limit in
both views. Only the three linear submissions also stayed within the
truth-regression allowance everywhere. They reduced d64 truth error while
missing parity, consistent with [I-035e](../i035e-2026-12-31/README.md).
On both shared fits (891705 and 891706), adapt was closer to native at d64
than linear but had higher truth error. There were no zeros or nonfinite
scores. The archive gives each view, order, maximum and p95.

**Decision accounting.** Frozen's d1 pass count of zero reflects eight
abstentions. Its zero deep misses have no evaluated denominator.
Regression had five abstentions, three d1 failures and three signed d64 gaps
above 0.2°. Adapt had five abstentions and three d1 failures. No classical
procedure passed all eight to settle the replacement question. Adapt also
failed to pass all eight, and neither primary control qualified at d1 on
all eight or recorded the required seven deep misses. Neither decision
condition was met. There is no paired held comparison of frozen versus
adapt because frozen never submitted.

## Audit and cost

**Measured, I-035i.** The report is complete. Its checksum, source hashes,
eight checkpoint hashes against I-035e, 128 fit attempts (120 fixed and
eight adaptive), choices and gate counts were checked using the archived
summaries. No redraw. All eight packets cleared probe and chart checks.
Maximum relative probe residual was 1.364e−6, minimum distance to the log
cut was 0.3718 and maximum exponential round-trip error was 7.09e−15.
The linear and constant positives passed. Ambiguous and random cases
produced no submissions. Only the matrix control submitted on the cut
fixture. The faithful biased copy failed independent truth as required.

The shared 10,240 calibration transitions took 9.68 ms and verification
replay took 6.82 ms. The evaluator ran 270,336 held native steps and
236,544 distinct replacement steps. All arms used a 16-byte recurrent
state. The operator reported 3.0 s for the process. The report recorded
2.072 s internal wall time and 657,498,112 bytes peak RSS.

| Procedure | Program bytes | Fit ms across eight | Submitted | Build + 1 batch ms | + 100 batches s | + 10,000 batches s |
|---|---:|---:|---:|---:|---:|---:|
| Native | 2584 | 0 | 8 | 25.982–28.308 | 2.598–2.831 | 259.817–283.085 |
| Linear | 101 | 7.034–8.152 | 3 | 29.966–30.203 | 2.277–2.306 | 226.971–229.913 |
| Cubic | 485 | 7.209–8.279 | 1 | 32.453 | 2.500 | 249.220 |
| Sixth | 2021 | 9.642–10.696 | 0 | — | — | — |
| Matrix | 2245 | 8.172–9.232 | 0 | — | — | — |
| Frozen | 2591 | 8.867–9.942 | 0 | — | — | — |
| Regression | 101 / 485 | 12.865–14.002 | 3 | 35.824–38.134 | 2.283–2.505 | 226.977–249.225 |
| Adapt | 2591 | 134.383–140.410 | 3 | 161.527–165.614 | 2.646–2.716 | 251.063–258.037 |

Fit times include preparation and search. Batch totals use only submitted
fits, with one timed batch of 512 d64 paths projected to each horizon.
Regression reuses its selected program's rollout and pays for all four
basis searches. Native lists operation weights only and zero incremental
fit cost. The common interfaces, gauges, acquisition, verification and
per-step costs are itemized in the report. Coverage differs and no
replacement met quality, so the timings cannot support a speed claim.

## Recommendation for X5-G

**Pause this line pending a materially different question.**
[I-035h](../x5g1-2026-12-31/README.md) found classical identification
sufficient when affine state dependence was supplied. Here even adaptation
with privileged probes did not reproduce the frozen operation map. That
leaves learned-feature necessity unresolved. The first-step misses also
rule out accumulated rollout drift as the sole explanation for the scored
failures. Relaxing admission would create more scores without repairing
those misses.

Retain [I-035d](../i035d-2026-12-31/README.md) as the faithful execution
reference. Reopen only for a distinct capability question with a matched,
competent classical comparator and an independently defined success
criterion. One such question is whether a frozen core can acquire a useful
state representation from observations when that representation is withheld.
No threshold change, repeat draw, new family, G2, X2, LLM or kernel work
is recommended from this result.
