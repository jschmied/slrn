# I-034g: frozen first-query path exchanges on X4-R, 2026-12-31

Registration: [docs/exp-i034g.md](../../exp-i034g.md); plan section A of
[x4r-layer1-x5-cd.md](../../plan/x4r-layer1-x5-cd.md). Runner `slrn/i034g.py` at `8f4c7ea`, GB10 CPU, a single draw of
panel 891827 at 15:01 under the exposure ledger (54 s). Inputs: the I-034c 100k checkpoints of seeds 891691 and 891692,
pinned by sha256. 32 train-family binding pairs, 0 exclusions, four common orders at 13 and 20 records. Float64 audit:
the archived baseline parity is below 6.1e-14 (maximum 6.04e-14) and every other patch identity passed below 1e-6; fp32 forced, nine-class
and per-pair decisions are identical to the native model.
`study.json` is the full report; `SHA256SUMS` binds it. No training, no I-034b status change.

## Decision: UNRESOLVED (no single path)

The registered screen returned UNRESOLVED on both seeds and both sizes. No single layer-2 path (selection S, self-value V,
residual R) carries the format effect on its own. The large rescues need selection and residual together; self value and
self key have small isolated effects.

## Paired exchanges (both-correct of 32; 13 / 20 records)

W3 is the failing format (three two-operation words), W0 the matched direct format. "Rescue" patches the W0 query
quantity into W3 (W3 baseline 0 / 0 on 891691, 7 / 8.75 on 891692); "disruption" patches W3 into W0 (W0 baseline
31.5 / 31.5 and 31.25 / 32). Values are gains in both-correct pairs.

| | 891691 rescue | 891691 disruption | 891692 rescue | 891692 disruption |
|---|---|---|---|---|
| S, layer-2 query and self key | +9 / +9.75 | 29 / 28.25 | +2.75 / +0.75 | 0.25 / 0 |
| of which query vector only | +9.75 / +11.25 | 29.25 / 26.75 | +2.5 / +0.75 | 0.25 / 0 |
| V, self value | 0 / 0 | 0.25 / 0 | +0.5 / 0 | 0.25 / 0 |
| R, residual | +1.5 / +2 | 18 / 18.75 | +5.75 / +5.75 | 20.25 / 19.5 |
| S + R | +27 / +27.75 | 31.5 / 31.5 | +21 / +19.25 | 21.25 / 19.75 |
| S + V + R (= whole post-block-1 query) | +27.25 / +28.25 | 31.5 / 31.5 | +22.75 / +20.75 | 21.25 / 19.5 |
| S x R interaction | +16.5 / +16 | -15.5 / -15.5 | +12.5 / +12.75 | +0.75 / +0.25 |
| record rows only | 0 / 0 | 4.25 / 3.25 | +3 / +3.75 | 1.5 / 2.5 |
| records and query (full donor) | +31.5 / +31.5 | 31.5 / 31.5 | +24.25 / +23.25 | 24.25 / 23.25 |

Paired 95% base-pair bootstrap at 13 records, rescue: 891691 S [4, 14], R [0, 3.5], S+R [23, 30.5]; 891692 S [0.25, 6],
R [2.25, 10], S+R [16, 26]. The self key alone ranges from -0.75 to +1.25 (including disruption on 891692 at 13 records),
and V alone reaches +0.5, changing S+R by +1.75 on 891692 at 13 records: small isolated effects.

- **Layer-1 heads.** Swapping only layer-1 head 1 (891691) gives +28 / +29, close to the whole update (+27.25 / +28.25).
  On 891692 head 2 gives +17.5 / +17.25, short of the whole update by 5.25 / 3.5, and heads {2, 3} +21.75 / +21. One head
  per seed makes the dominant contribution, in line with the I-034f per-head masks.
- **Relay.** Blocking word rows from reading other records, or other records from reading words, with the query read
  intact gives 0 to +3 at W3; the matched relay-only controls give 0 to +3, and one of them (outgoing, 891692 at 13
  records, +3) exceeds the quiet bound. Relay-only gains stay far below the direct effect on this panel.
- **Layer-2 attention.** On 891691 the S patch moves the head-mean layer-2 query mass on the seven line records from 0.10 to
  0.76 (13 records) and from 0.08 to 0.74 (20), yet rescues only 9 to 10 pairs. On 891692 it moves 0.29 to 0.34 and 0.21
  to 0.32.
- **Sparse-read precondition.** In the implicated head all seven line records outrank every word slot in 0 % (891691
  head 1) and 6.25 % (891692 head 2) of W3 queries, far below the 75 % screen, so the precondition for a sparsemax arm
  fails and none follows. Amplification by a sparser read was not tested. On 891692 head 2 the best line still beats the
  best word in 47.7 % of rows.
- **Linear probe (descriptive).** On 891691 the linear probe on the post-block-1 query reaches only 11 to 23 % in either
  format, which does not rule out linear decodability. On 891692 within-format linear decoding is lower from the W3 query (60 % / 73 %) than from the W0
  query (100 % / 96.5 %). This does not establish destruction.

## The four readings

1. **Wrong first-read selection: supported.** One layer-1 head per seed reads the word slots, and swapping that head's
   update makes the dominant contribution (close to the whole on 891691, 3.5 to 5.25 short on 891692).
2. **Wrong encoded content: supported, jointly.** The W3 residual alone disrupts a correct W0 answer on both seeds (18 to 20
   pairs), but restoring only the residual rescues little (1.5 to 5.75).
3. **Destroyed distinction: not established.** Within-format linear decoding of the target is lower with W3 on 891692;
   on 891691 the probe accuracy (11 to 23 %) is uninformative.
4. **Interference that changes layer-2 selection: supported, jointly.** On 891691 the W3 query vector alone disrupts 29 of 31.5
   W0 pairs, and restoring it redirects layer-2 mass to the line records, but the answer needs the residual too.

The swaps measure where the format effect is carried, not which wrong fact is encoded. The paths interact: rescue is
synergistic (S x R +12.5 to +16.5). In disruption the paths overlap on 891691 (S 29 / 28.25, query vector alone 29.25 / 26.75, R 18 /
18.75, whole 31.5; negative interaction) and the effect is R-dominated on 891692. The two seeds differ in which single path dominates.

## What this changes

Both contributing paths start from the layer-1 query update produced by reading the word slots. On this evidence a
layer-2-only remedy is not supported (the S patch alone rescues at most 9.75 pairs; the query vector alone at most 11.25), though the swaps do not prove
that every layer-2 remedy must fail. The sparsemax precondition fails. The leading candidate is a mechanism acting on the
layer-1 query update, for example a query-conditioned attenuation of interfering record reads, without gold distractor
labels, fixed positions or head identities, and without suppressing composed records in general. That needs its own
design and review. Relay-only effects are small on this panel. The I-034b hold stands.
