# I-038 · ORL-1 S1 passes only through exact enumeration

**Measured, 2027-01-01. Outcome B.** The exact solver identified all
40,608 scored endpoints in the primary condition. Each frozen learned
method abstained on all 40,608. The eight held blocks all had sufficient
support. This establishes feasibility under the disclosed finite prior
and closes the tested SLRN acquisition claim. The separate information
test failed against shuffled returns.

[Design lock](../../plan/orl-1.md) · [Roadmap](../../plan/orl.md) ·
[Runner](../../plan/orl-1-run.md) · [R-030](../../research/ideas/r-030.md) ·
[Formal receipt](formal.json) · [Selection freeze](freeze.json)

## What passed?

**Measured.** At 64 paid steps in the ordered view, every solver received
the same public metadata, twelve named anchor transitions and paid return
measurements. None saw a named transition starting in H. Each of the eight
held blocks contained E3, E2, D4, Q8 and both matched twins. The independent
mask and the paid enumerator agreed. Every clean subcase had identified
queries at every depth. A pass required at least 95% short and 90% long
accuracy across every subcase and labeling on the same seven or more blocks,
with the refusal and relabeling checks across all eight.

The table counts **original labels** only. The first step is part of the
short band. Each of 48 clean cases has 558 short words and 288 long words.
An abstention misses an identified query. Diagnostic words and witness
sets have separate denominators.

| Frozen method | d1 correct / 288 | d1–8 correct / 26,784 | d16/32/64 correct / 13,824 | Words answered / 40,608 | Blocks meeting both bands |
|---|---:|---:|---:|---:|---:|
| Exact enumeration | 288 | 26,784 | 13,824 | 40,608 | 8 |
| RPNI-style merging | 141 | 8,134 | 1,483 | 18,969 | 0 |
| Partial table | 0 | 0 | 0 | 0 | 0 |
| First bijective completion | 0 | 0 | 0 | 0 | 0 |
| Forced edges | 0 | 0 | 0 | 0 | 0 |
| Kernel ridge | 0 | 0 | 0 | 0 | 0 |
| HAE | 0 | 0 | 0 | 0 | 0 |
| GRU, selected nominee | 0 | 0 | 0 | 0 | 0 |

- **Exact control.** The E-only GF(2) cross-check also got 8,928/8,928
  short and 4,608/4,608 long. Enumeration got 2,304/2,304 witness sets and
  42,144/42,144 trajectories including diagnostics. Across original, action
  and state labelings it submitted 144 valid complete maps, with zero wrong
  commitments, vetoes or relabeling failures. These are repeated checks of
  48 worlds in eight blocks.
- **Practical controls.** RPNI got 9,617 fixed words right and 9,352 wrong
  on original labels. Across all labelings it had 29,621 wrong clean
  commitments including diagnostics and witnesses, 60 unstable comparisons
  and 49 plant vetoes. First completion failed with 288 vetoes on the
  indistinguishable pair despite zero clean word answers. Partial and forced
  tables never committed on the scored words.
- **Learned methods.** All three had zero wrong commitments with zero
  scored coverage, so conditional risk there is undefined. Their 96 correct
  entries outside the fixed list came from the two empty-word identities
  per case. As a separate diagnostic, direct recurrent rollout got
  7,837/42,144 endpoints for HAE and 5,277/42,144 for GRU, including the
  diagnostic words. The frozen one-step maps decide the gate.

**Interpretation under S0.** Within the specified finite class, exhaustive
consensus must match the identifiable answers if implemented correctly.
The paid solver supplies the rule and the separate scorer checks it. This
is the expected harness result. Only the exact control passed. No learned
nominee qualified for the paired dominance comparison, so the empty
dominance list confers no advantage. S2 stays closed. Transfer-only S3
would require the owner's decision on transfer and separate GPU approval.
It would test execution of a supplied certified rule. No transfer ran here.

## What did ordering buy?

**Measured at d1 and budget 64.** Each entry is the number of additional
identified H edges out of six when replacing the comparison view with
ordered returns. No previously identified edge was lost.

| Comparison | T0 | T1 |
|---|---|---|
| Scalar | 4 in every block | 4 in every block |
| Duplicate | 4 in every block | 4 in every block |
| Shuffled counts | 0 in every block | 0, 0, 0, 4, 0, 4, 4, 4 in block order |

Shuffled counts already determined T0 throughout and T1 in blocks 0, 1,
2 and 4. Only four of eight twin pairs gained an edge over shuffled. Both
the per-block test and the stricter per-member test fail. The clean twin
checks still hold. This contrast concerns the available information,
independently of which method used it.

## Does validation establish chance performance?

**Measured.** Four-fold validation trained each fit on three blocks.
The refits used all four. There were 13,824 augmented clean examples in
the refit pool. Copies, views, words and labelings share worlds. They
cannot increase the number of independent training blocks.

| Method | Frozen grid / cutoff | Cut-zero validation accuracy across four settings | Cut-zero veto counts |
|---|---|---:|---:|
| Kernel ridge | 1 / 0.5 | 12.61–13.28% | 749–793 |
| HAE | 2 / 0.9 | 13.27–13.85% | 752–761 |
| GRU | 2 / 0.9 | 11.27–12.59% | 719–743 |

Each cut-zero setting answered all 60,912 validation words across the
three labelings. Every positive cutoff in the grid yielded zero fixed-word
answers. The selection rule minimized false certainty first. The three
selected configurations tied on zero vetoes and zero hits. The CPU
tie break selected GRU. Lowering the threshold in validation exposed many
errors. It offered no competent operating point.

**Interpretation.** A uniform guess among eight states has expected
accuracy 12.5%. The table pools depths, and the validation submissions
contain no separate d1 truth labels. These rates establish neither
chance-level d1 accuracy nor equivalence to a random predictor. The
experiment also lacks a training-size comparison. Record the observed
failure under this recipe. There is no basis here for a redraw, threshold
change or larger training run. Any claim about scaling needs independent
evidence under a new design.

## Receipt and audit scope

**Measured.** Runner `0e84af348c404b6d701c7fbeea8a6c0c0fb34037` used
development 891849 and held 891851. The run completed all 51 fit records
on one CPU thread in 360.28 s wall and 359.28 s process CPU, with 2.00 GiB
peak RSS. Harness, development and held phases took 4.32, 266.75 and
88.71 wall seconds. No GPU work or redraw was part of this audit.

**Timing limitation.** Of 720 primary batch-one d64 CPU readings for
exact enumeration, 712 registered zero. The timing resolution does not
support a fine-grained execution speed or amortization claim.

The archive contains the unchanged formal and freeze files,
[paired comparisons](paired.jsonl.gz) for all budgets and views,
[validation submissions](cv.jsonl.gz), and [3,294 primary score rows](primary.jsonl.gz)
retained in source order from 52,704 rows. The formal manifest pins the
full score file and other upstream artifacts, including raw decisions and
weights. This audit checked the supplied files and recomputed selection,
coverage, score counts, shared passing blocks, vetoes and twin contrasts.
It did not replay the learner, verify the external ledger or regrade raw
trajectories against simulator truth.

Run `python3 verify.py` here with the original pinned sources to check the
archive offline. Pass the original `scores.jsonl.gz` path as the optional
argument to verify its digest and extract byte for byte after decompression.
[Checksums](SHA256SUMS) cover the archived evidence and verifier.
