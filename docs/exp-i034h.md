# I-034h • Frozen access and query paths on the I-034d checkpoints

Amended after the pre-evaluation abort of 891832. Use reserved seed 891833 once. Train families only, one CPU thread.
No training, intervention selection or change to I-034b or the X4-R verdict.

## Question

[I-034d](results/i034d-2026-12-31/README.md) failed the 13-record test yet the
offq checkpoints succeeded with 20 records. Training used 14 or 20 records.
Length, extra evidence and absolute placement were confounded. Extend
[I-034f](exp-i034f.md) and [I-034g](exp-i034g.md) on both 100k arms of each
I-034d seed (891815 and 891816). Head indices identified on other checkpoints
are descriptive here. Do not select the best head, seed, size or arm.

## Locked design

Verify the archived I-034d manifest and four checkpoint hashes with strict CPU
loading. Require I-034f historical input checks and the pinned I-034f and g reports.
Draw one pilot suite. Use all 32 binding pairs with four common orders, original keys,
both sides and unchanged query. Retain the I-034e solver checks and optional exclusions.
Before the strict history check, exclude an unused I-034e OPTIONAL variant for a
pair if either side in any order overlaps history. Log each dropped variant in
`variant_exclusions` with reason `historical collision`. Keep F6_A and F6_B paired.
All retained views, including every primary, added and guard input, must still
pass the historical and cross-pair checks. No change to pair count or endpoints.
No regeneration of past panels. Store the fingerprints.

- Cross W3 with W0 rewrites. Primary views are 13 original slots, those slots plus the
  first certified filler, and all seven appended. Verify identical padded inputs at 13.
  Compare 14−13, 20−14, 20−13 and W0−W3. Compare each alternative single filler with
  the first, the first prepended or at position 20 with position 14, and all seven
  prepended or reversed with appended order. Include spaced core and words first/last
  at 13. No pure count attribution from adding evidence.
- At each primary size run I-034f query masks in both layers, by layer, head and
  leave-one-in. Match the three affected slots with anchors at 13/14 or first three
  fillers at 20. Include all-fill and joint masks at 14/20. Report joint minus filler
  minus word plus native. Test I-034g incoming and outgoing relay blocks separately
  and crossed with direct blocking, both directions, state/update, records, full,
  heads, S/V/R factorial and Q/K splits. Keep all four descriptive readings, grouped
  probes, marginal effects, interactions and pre-softmax ranks. No path nomination.
- Use fp32 measurements and a separate float64 audit. Require I-034g decision
  identities in fp32, absolute error <1e-6 in double, native/replay agreement,
  mass conservation, zero forbidden mass and sham, state, swap and invariance checks.
  Compare both-layer masks against independent query-row replay. Abort on failure.
- Preserve relevant evidence as a veto. Test all d2_hop1 singles and both changed
  queries on both sides of each binding pair (128 each). Keep their original records
  and labels. For each matching access or relay mask on composed records, require
  zero lost native exact or forced successes in every arm and seed. Report failures
  as harms. Passing is necessary only, especially for a weak native baseline.
  Patches using a donor or oracle slot labels cannot become a deployable policy.

Primary readout is both sides exact per base pair averaged over orders, summed out of 32.
Report both sides' forced results, abstentions, wrong commits and margins. Compare offq
minus base within seed. Use common 2,000 pair resamples for descriptive percentile
intervals. Keep all orders and sides together. No pooled claims or multiplicity-adjusted
inference. A successful diagnostic run may find no preserved intervention.

## Run

`python -m slrn.i034h --smoke --out NEW_FILE` uses four pairs from 891826.
For formal execution replace `--smoke` with `--exposure-log LEDGER` after review of this amendment.
Preserve partial reports on failure and never redraw. Only a complete formal report is usable. No GPU or held-out families.
