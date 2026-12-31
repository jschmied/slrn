# I-034f: frozen layer and head localization of the X4-R distractor failure (Stage B1), 2026-12-31

Registration: [docs/exp-i034f.md](../../exp-i034f.md). Runner `slrn/i034f.py` at `bd8230c`, GB10 CPU, single draw of panel 891825
at 14:31 under the exposure ledger (150 s). Inputs: the I-034c checkpoints of seeds 891691 and 891692, all 12 snapshots each,
pinned by sha256 to the I-034c manifest; init seed 891823. 32 binding pairs, 0 excluded; replay parity 0.0 on every snapshot;
historical input overlap checked against I-034c, I-034d and the I-034e fingerprints (864). `study.json` is the full report;
`SHA256SUMS` binds it. This is a frozen diagnostic: no training, no I-034 or I-034b status change.

## Decision at 100k: UNRESOLVED (no B2)

The registered screen returned UNRESOLVED on both seeds and both sizes, so no B2 hypothesis is selected. The main reason is
that the failure needs the query's **layer-1** read of the word slots, not the layer-2 read the two B2 hypotheses address; the
plan routes a layer-1 result to its own design.

## Primary snapshot (100k, common orders, untouched query; both-correct of 32)

Query-row word-slot masks (matched anchor or filler controls in brackets):

| seed | size | W3 | W0 | both layers | layer 1 only | layer 2 only |
|---|---|---|---|---|---|---|
| 891691 | 13 | 0 | 32 | +32 ASSOCIATED | +31 ASSOCIATED (control 0) | 0 ONE-SIDED (control 0) |
| 891691 | 20 | 0 | 32 | +32 ASSOCIATED | +31 ASSOCIATED (control 0) | 0 ONE-SIDED (control 0) |
| 891692 | 13 | 3.75 | 31 | +27 ASSOCIATED | +24.5 ASSOCIATED (control -1.25) | +7.5 MIXED (control 0) |
| 891692 | 20 | 4.75 | 31 | +25.25 ASSOCIATED | +23.75 ASSOCIATED (control +0.5) | +7.5 MIXED (control -0.25) |

- **B1a.** Masking the query's layer-1 read of the three word slots restores the untouched query almost as fully as masking
  both layers; masking only the layer-2 read restores nothing on 891691 and 7.5 of 32 on 891692. The layer-1 condition of
  the registered rule ("layer 1 must be quiet") fails on every view.
- **B1b.** No single layer-2 head is implicated (single-head rescues 0-3 of 32, complement losses -1 to +4.5).
- **B1c.** On 891691 the target is not linearly decodable after block 1 even at W0 (held-out W0 -> W0 22-29 %; 88-94 % after
  the layer-2 read), so the calibration condition fails there; on 891692 it is (83-90 %), with W3 -> W3 at 70-78 % after
  block 1 and 51-60 % after block 2. W0 -> W3 transfer is low everywhere (0-45 %).
- **B1d.** On both seeds the same 12 pairs (13 on 891692 at 20 records) commit wrong answers at W3, and in those pairs every
  wrong commit equals a word or anchor endpoint (union excess +0.36 to +0.37 over the conditional uniform reference; word
  endpoints alone +0.60 to +0.61). The other pairs abstain, or on 891692 are partly correct. With 12-13 informative pairs,
  below the registered 16, the copy label is UNRESOLVED.
- **B1f.** The word x filler access interaction at 20 records is 0 (891691) and +1 (891692) pair units.

## Descriptive

- **Attention (B1e).** On 891691 at W3, layer-1 head 1 puts about 0.33 per slot on the three words, where at W0 it attends to
  the query's own slot (0.73); in layer 2 the query's total mass on the seven line records then falls to 0.00-0.20 per head,
  from 0.39-0.98 at W0. On 891692 the layer-1 word mass is small (<= 0.10 per slot) and layer-2 line mass also falls. Mass is
  descriptive and assigns no cause.
- **Snapshots.** The layer-1 rescue appears by 20k on both seeds (891691: +0.75 at 12k, +28 at 20k; 891692: +3.5 at 12k,
  +20 at 20k) and holds to 100k.

## What this changes

Neither registered B2 arm (sparse layer-2 query read, layer-2 gate) has a supported hypothesis, so B2 does not run. The
evidence points at the query's first read: when words are present, the layer-1 read of word slots is needed for the failure,
and wrong commits copy word or anchor endpoints. A layer-1 follow-up needs its own design and review; relay through other
records is still not excluded. The I-034b hold stands.
