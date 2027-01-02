# I-034h • Where the records sit changes X4-R performance

**Measured on I-034d checkpoints, 2026-12-31 · DESCRIPTIVE.** With the same 14 records, moving one filler
from slot 14 to slot 20 raised offq W3 by **20.25 and 31 pairs out of 32**. Spreading just the 13 core records
over 20 slots also gave 30.75 and 31.75. Record count alone cannot explain this. A filler in slot 20 is
unnecessary. The layouts leave absolute position, occupied span and gaps confounded.

**Decision.** None of 23 access or relay masks preserved all native successes on relevant evidence.
The two offq checkpoints respond differently even at the same layout. No path nomination, no B2 intervention
and no change to the I-034b hold or X4-R verdict. This train-family diagnostic provides no held-out estimate.

## Measured layout effects

The [registered study](../../exp-i034h.md) used the four frozen [I-034d](../i034d-2026-12-31/README.md)
100k checkpoints. W3 contains three off-query two-operation words. W0 replaces them with matched direct
records. The query and target stay fixed across binding sides A and B. Each order scores one if **both**
sides answer exactly, with abstention counting as a failure. We average four common orders per
pair and sum 32 pairs. Each cell below gives **W3 / W0**. Slot numbers start at 1 after the query.

| Layout | 891815-base | 891815-offq | 891816-base | 891816-offq |
| --- | --- | --- | --- | --- |
| 13 compact | 0 / 31.5 | 4 / 24.75 | 0 / 30.5 | 0 / 0 |
| 13 words first | 0 / 31.5 | 3.75 / 24.5 | 0 / 31.25 | 0 / 0 |
| 13 words last | 0 / 31.5 | 4.75 / 24.25 | 0 / 31.25 | 0 / 0 |
| 14 appended (add0) | 0 / 31.75 | 3.75 / 24.75 | 0 / 30.75 | 0 / 0 |
| 14 prepended | 0 / 31.75 | 3.25 / 24.25 | 0 / 31.75 | 0 / 0 |
| 14 last slot (tail14) | 0 / 31.75 | 24 / 28 | 0 / 30.75 | 31 / 31 |
| 13 spaced (F3gap) | 0 / 31.75 | 30.75 / 29 | 0 / 31.5 | 31.75 / 32 |
| 20 appended (F3vis) | 0.25 / 32 | 29.75 / 28.25 | 0 / 28.75 | 32 / 32 |
| 20 prepended | 0.75 / 32 | 30.75 / 28.25 | 0 / 30 | 32 / 32 |
| 20 reverse fillers | 0.25 / 32 | 30 / 28.25 | 0 / 29 | 31.25 / 32 |

The clean comparison is `tail14` against `add0`. Core slots 1–13 and filler identity are fixed.
Only the filler moves, leaving six empty slots between it and the core. Neither base checkpoint changed its
both-exact score in either format. The following offq contrasts use common percentile intervals from 2,000
paired bootstrap draws, keeping sides and orders together. Better and worse count pairs whose order average
rose or fell. Intervals are descriptive, without pooling or multiplicity adjustment.

| Checkpoint | Layout change | Format | Gain | 95% interval | Better | Worse |
| --- | --- | --- | --- | --- | --- | --- |
| 891815-offq | tail14 − add0 | W3 | 20.25 | [15.25, 25.00] | 22 | 0 |
| 891815-offq | tail14 − add0 | W0 | 3.25 | [-0.75, 7.75] | 5 | 1 |
| 891815-offq | F3gap − 13 | W3 | 26.75 | [23.00, 30.01] | 29 | 0 |
| 891815-offq | F3gap − 13 | W0 | 4.25 | [1.00, 8.25] | 5 | 0 |
| 891816-offq | tail14 − add0 | W3 | 31 | [29.00, 32.00] | 31 | 0 |
| 891816-offq | tail14 − add0 | W0 | 31 | [29.00, 32.00] | 31 | 0 |
| 891816-offq | F3gap − 13 | W3 | 31.75 | [31.25, 32.00] | 32 | 0 |
| 891816-offq | F3gap − 13 | W0 | 32 | [32.00, 32.00] | 32 | 0 |

- At 14 compact slots, varying the single appended filler across all seven choices gives W3 of 3.75–6
  on 891815-offq and zero on 891816-offq. Prepending one filler or grouping the three words first or last at
  13 also gives little change. Offq minus base on W3 at compact 13, compact 14 and appended 20 is
  +4, +3.75, +29.5 on 891815 and 0, 0, +32 on 891816.
- In `F3gap` the final slot holds a core record, as it does when all seven fillers come first.
  All high-scoring offq W3 layouts here reach slot 20. No comparison holds span and spacing fixed while
  moving that endpoint, or tests slot 19 against 20. A unique trigger at 20 remains untested.
- The W0 response differs by seed. On 891816-offq even the direct rewrites fail in compact layouts.
  On 891815-offq the W0 gain from moving one filler is much smaller than the W3 gain.

### Side outcomes

Each entry is A / B over 128 rows per side. Forced counts correct choices among eight values, including
abstained rows. Wrong counts incorrect commitments. Margin is the mean target logit minus the largest
other value logit, excluding abstention. The table converts primary `cells.base.sides` counts back from
order averages by multiplying by four. Other native layouts already store row counts.

| Checkpoint | Layout | Format | Forced | Abstain | Wrong | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| 891815-base | 13 | W3 | 7 / 12 | 96 / 96 | 32 / 32 | -7.08 / -7.68 |
| 891815-base | 13 | W0 | 127 / 127 | 1 / 1 | 1 / 0 | +28.61 / +28.88 |
| 891815-base | add0 | W3 | 7 / 12 | 96 / 96 | 32 / 32 | -7.07 / -7.60 |
| 891815-base | add0 | W0 | 127 / 127 | 0 / 0 | 1 / 1 | +28.82 / +28.99 |
| 891815-base | tail14 | W3 | 7 / 12 | 96 / 96 | 32 / 32 | -7.08 / -7.61 |
| 891815-base | tail14 | W0 | 127 / 127 | 0 / 0 | 1 / 1 | +28.82 / +28.97 |
| 891815-base | F3gap | W3 | 9 / 12 | 96 / 96 | 32 / 32 | -7.16 / -7.71 |
| 891815-base | F3gap | W0 | 127 / 127 | 0 / 1 | 1 / 0 | +28.49 / +28.91 |
| 891815-base | F3vis | W3 | 11 / 15 | 92 / 92 | 35 / 32 | -6.87 / -7.65 |
| 891815-base | F3vis | W0 | 128 / 128 | 0 / 0 | 0 / 0 | +28.09 / +28.04 |
| 891815-offq | 13 | W3 | 104 / 98 | 80 / 70 | 20 / 26 | +3.30 / +2.29 |
| 891815-offq | 13 | W0 | 124 / 124 | 19 / 25 | 2 / 4 | +11.35 / +11.10 |
| 891815-offq | add0 | W3 | 104 / 97 | 81 / 70 | 19 / 27 | +3.83 / +2.27 |
| 891815-offq | add0 | W0 | 124 / 121 | 21 / 25 | 0 / 4 | +11.39 / +11.02 |
| 891815-offq | tail14 | W3 | 123 / 119 | 23 / 20 | 4 / 6 | +10.36 / +9.99 |
| 891815-offq | tail14 | W0 | 120 / 121 | 4 / 6 | 8 / 6 | +12.97 / +12.91 |
| 891815-offq | F3gap | W3 | 127 / 127 | 3 / 1 | 1 / 1 | +12.55 / +12.62 |
| 891815-offq | F3gap | W0 | 124 / 124 | 4 / 4 | 4 / 4 | +12.84 / +12.66 |
| 891815-offq | F3vis | W3 | 120 / 124 | 0 / 1 | 8 / 4 | +10.78 / +10.36 |
| 891815-offq | F3vis | W0 | 117 / 124 | 0 / 4 | 11 / 4 | +11.22 / +10.84 |
| 891816-base | 13 | W3 | 33 / 35 | 128 / 128 | 0 / 0 | -2.64 / -2.68 |
| 891816-base | 13 | W0 | 125 / 125 | 0 / 0 | 3 / 3 | +11.03 / +10.15 |
| 891816-base | add0 | W3 | 34 / 35 | 128 / 128 | 0 / 0 | -2.60 / -2.74 |
| 891816-base | add0 | W0 | 126 / 125 | 0 / 0 | 2 / 3 | +11.09 / +10.01 |
| 891816-base | tail14 | W3 | 34 / 35 | 128 / 128 | 0 / 0 | -2.60 / -2.74 |
| 891816-base | tail14 | W0 | 126 / 125 | 0 / 0 | 2 / 3 | +11.08 / +9.99 |
| 891816-base | F3gap | W3 | 33 / 36 | 128 / 128 | 0 / 0 | -2.62 / -2.66 |
| 891816-base | F3gap | W0 | 127 / 127 | 0 / 0 | 1 / 1 | +11.03 / +10.18 |
| 891816-base | F3vis | W3 | 32 / 28 | 128 / 128 | 0 / 0 | -2.64 / -2.68 |
| 891816-base | F3vis | W0 | 122 / 121 | 0 / 0 | 6 / 7 | +10.21 / +9.30 |
| 891816-offq | 13 | W3 | 26 / 10 | 96 / 96 | 32 / 32 | -8.23 / -9.06 |
| 891816-offq | 13 | W0 | 30 / 24 | 128 / 128 | 0 / 0 | -2.46 / -2.68 |
| 891816-offq | add0 | W3 | 26 / 14 | 96 / 96 | 32 / 32 | -7.95 / -8.85 |
| 891816-offq | add0 | W0 | 21 / 18 | 128 / 128 | 0 / 0 | -2.48 / -3.02 |
| 891816-offq | tail14 | W3 | 124 / 128 | 0 / 0 | 4 / 0 | +12.51 / +12.85 |
| 891816-offq | tail14 | W0 | 124 / 128 | 0 / 0 | 4 / 0 | +14.63 / +15.59 |
| 891816-offq | F3gap | W3 | 128 / 127 | 0 / 0 | 0 / 1 | +13.55 / +13.16 |
| 891816-offq | F3gap | W0 | 128 / 128 | 0 / 0 | 0 / 0 | +15.09 / +15.52 |
| 891816-offq | F3vis | W3 | 128 / 128 | 0 / 0 | 0 / 0 | +13.27 / +13.46 |
| 891816-offq | F3vis | W0 | 128 / 128 | 0 / 0 | 0 / 0 | +14.74 / +15.55 |

Both forced accuracy and willingness to commit change. For example, 891816-offq abstains on every compact
W0 row at 13 and 14. Moving the filler to slot 20 gives 31 both-exact W0 pairs. On 891815-offq many compact
W3 abstentions already have the correct forced answer.

## Measured path exchanges at fixed layouts

These exchanges compare **formats within a layout**. They never patch `tail14` or `F3gap` into a compact
recipient. They cannot identify the mediator of the layout effect. Each entry below gives the resulting score
for **W3 receiving W0 / W0 receiving W3**, in pairs out of 32. S exchanges the layer-2 query and self key,
V its self value and R the residual into layer 2. SVR exchanges the entire first-block query state.
Records exchanges all first-block record states while keeping the recipient query.

| Checkpoint | Size | Native | S | V | R | SR | SVR | Records |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 891815-base | 13 | 0 / 31.5 | 4 / 0 | 0 / 31.5 | 0 / 7.75 | 24.5 / 0 | 24.5 / 0 | 0 / 24.5 |
| 891815-base | 14 | 0 / 31.75 | 3.75 / 0 | 0 / 31.75 | 0 / 7.5 | 25.25 / 0 | 25 / 0 | 0 / 25 |
| 891815-base | 20 | 0.25 / 32 | 2.75 / 1 | 0.5 / 32 | 1 / 6.5 | 27 / 1 | 27 / 1 | 1 / 27 |
| 891815-offq | 13 | 4 / 24.75 | 4.5 / 25 | 4.5 / 24.5 | 5.25 / 24 | 10.5 / 23.5 | 11.25 / 22 | 22 / 11.25 |
| 891815-offq | 14 | 3.75 / 24.75 | 4.75 / 25 | 4.25 / 24.5 | 5 / 24 | 9.5 / 22.25 | 10.75 / 21 | 21 / 10.75 |
| 891815-offq | 20 | 29.75 / 28.25 | 31 / 29 | 30 / 28.25 | 26.25 / 32 | 26.5 / 31.25 | 26.75 / 31.25 | 31.25 / 26.75 |
| 891816-base | 13 | 0 / 30.5 | 1 / 11.25 | 0 / 30.5 | 11 / 9.25 | 12.5 / 1.75 | 13.25 / 1.75 | 1.75 / 13.25 |
| 891816-base | 14 | 0 / 30.75 | 0.5 / 10.75 | 0 / 30.75 | 11 / 9.5 | 13.5 / 1.5 | 14.25 / 1.5 | 1.5 / 14.25 |
| 891816-base | 20 | 0 / 28.75 | 0 / 8.75 | 0 / 28.5 | 9 / 9.5 | 12.5 / 1 | 13 / 1 | 1 / 13 |
| 891816-offq | 13 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 891816-offq | 14 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 891816-offq | 20 | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 |

- **Second read and residual.** On 891815-base at 14, S raises mean layer-2 line attention from 0.134 to
  0.771 but scores only 3.75. Query alone scores 4.5 and self key alone zero. Adding R after S gains
  21.5, compared with zero for R alone. The W3 interaction SR − S − R + native is +20.5, +21.5 and
  +23.5 across sizes. In reverse, S alone takes W0 from 31.75 to zero at 14. On 891816-base R alone
  scores 9–11 on W3, S alone 0–1 and SR 12.5–13.5. V alone has little effect on either base.
- **Encoded content.** For compact 891815-offq, replacing records gives 22 and 21 on W3, exceeding
  11.25 and 10.75 for SVR. In reverse, replacing records leaves W0 at 11.25 and 10.75.
  At 20 SVR lowers W3 by 3. On 891816-offq both formats sit at the floor or ceiling throughout the
  factorial exchanges, so unchanged pair scores give little evidence about the relative paths.
- **First read.** On 891815-offq at 14, swapping layer-1 head 3 alone gives 13.5 on W3, versus 3–4
  for heads 0–2 individually. All seven lines outrank the best word before softmax on 100% of rows in each
  of heads 0–2 and 0% in head 3. Sparsifying by rank cannot rely on that ordering across heads.
  On 891816-base head 1 alone gives 15. Head indices are descriptive.
- **Decodability.** A leave-one-pair-out target probe on the first-block W3 query scores 84.4% on
  891815-offq at 14 despite only 3.75 both-exact pairs. Applied to the swapped query it scores 76.2%,
  versus 78.5% for a donor-trained probe. The full swap copies the donor query by construction.
  On 891816-offq W3 the native probe changes from 26.6% at 14 to 27.0% at 20 while mean layer-2 line mass
  rises from 0.271 to 0.938. Probe accuracy alone does not establish how the model uses target information.

## Measured access and relay effects

Scores below are W3 pairs out of 32 after masking. L1, L2 and Both block the query from reading the three
word keys at those layers. The controls block three anchors at 13/14 or filler slots 14–16 at 20.
In blocks word rows from reading other records in layer 1. Out blocks other non-word record rows from
reading words there. +D adds the direct L1 query block. W0 uses the corresponding direct rewrites.

| Checkpoint | Size | Native | L1 | Ctrl-L1 | L2 | Both | Ctrl-Both | In | In+D | Out | Out+D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 891815-base | 13 | 0 | 25 | 0 | 0 | 29.25 | 0 | 0 | 29.25 | 0 | 27.25 |
| 891815-base | 14 | 0 | 25.5 | 0 | 0 | 29.75 | 0 | 0 | 29.75 | 0 | 27.25 |
| 891815-base | 20 | 0.25 | 27.25 | 0 | 1 | 32 | 0 | 1 | 32 | 0 | 27.25 |
| 891815-offq | 13 | 4 | 13 | 6 | 4.5 | 13.75 | 12 | 2.75 | 9.75 | 18.5 | 26 |
| 891815-offq | 14 | 3.75 | 13.5 | 5 | 4.5 | 14 | 12 | 2.5 | 9.75 | 18.25 | 24.5 |
| 891815-offq | 20 | 29.75 | 28.5 | 29.75 | 29.75 | 28.25 | 30 | 23 | 24 | 31 | 30.5 |
| 891816-base | 13 | 0 | 15.25 | 0 | 0 | 14.5 | 0 | 0 | 14.25 | 1 | 31.75 |
| 891816-base | 14 | 0 | 15 | 0 | 0 | 14 | 0 | 0 | 13.75 | 1 | 32 |
| 891816-base | 20 | 0 | 13.25 | 0 | 0 | 13.25 | 0 | 0 | 13.75 | 1.25 | 31 |
| 891816-offq | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 891816-offq | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 891816-offq | 20 | 32 | 32 | 32 | 32 | 32 | 32 | 22.75 | 19 | 32 | 32 |

- **Direct access.** In both base models, L1 alone recovers many pairs while L2 alone recovers at most
  0.75. At 14 on 891815-offq, L1 gives 13.5 against 5 for its control. Blocking both layers gives
  14 against 12 for its control, so much of that gain also occurs when blocking anchors.
- **Relay.** At 14 on 891815-offq, Out raises W3 from 3.75 to 18.25 and Out+D to 24.5
  (matched controls 2 and 4.25). In lowers it to 2.5. On 891816-base Out gives 1 and L1 gives 15,
  yet together they reach 32. The corresponding W0 scores are 32, 32 and 32 from 30.75.
  At 20, In lowers offq W3 to 23 and 22.75 and gives W0 of 29.25 and 25.25.
- **Filler access.** Fill blocks query access to every filler key at both layers. Joint adds the three
  format slots. The interaction is Joint − Fill − Both + native. Entries below are W3 / W0.

| Checkpoint | Size | Native | Both | Fill | Joint | Interaction |
| --- | --- | --- | --- | --- | --- | --- |
| 891815-base | 14 | 0 / 31.75 | 29.75 / 31.75 | 0 / 31.75 | 29.75 / 31.75 | 0 / 0 |
| 891815-base | 20 | 0.25 / 32 | 32 / 32 | 0 / 32 | 32 / 32 | 0.25 / 0 |
| 891815-offq | 14 | 3.75 / 24.75 | 14 / 27.25 | 4 / 25 | 14.5 / 27.25 | 0.25 / -0.25 |
| 891815-offq | 20 | 29.75 / 28.25 | 28.25 / 29.75 | 30.75 / 30 | 31 / 32 | 1.75 / 0.5 |
| 891816-base | 14 | 0 / 30.75 | 14 / 32 | 0 / 30.5 | 14.5 / 32 | 0.5 / 0.25 |
| 891816-base | 20 | 0 / 28.75 | 13.25 / 30 | 0 / 30.25 | 14.5 / 32 | 1.25 / 0.5 |
| 891816-offq | 14 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 891816-offq | 20 | 32 / 32 | 32 / 32 | 0 / 0 | 0 / 0 | 0 / 0 |

At appended 20 on 891816-offq, blocking the first three fillers leaves 32 in both formats. Blocking
all seven gives zero in both, with 112 / 104 W3 abstentions and 16 / 20 wrong commitments on A / B,
and 128 / 128 W0 abstentions. On 891815-offq the same all-filler block leaves high scores.
This is a dependence on query access to the filler set in one layout on one checkpoint. A query mask
leaves record rows in place and changes attention normalization. It neither isolates slot 20 nor tells
which layer matters. The high scores without any fillers in `F3gap` remain compatible with this result.

## Measured preservation veto

Each checkpoint has 128 `d2_hop1` singles and 128 changed-query rows (both changed queries on both sides).
Masks target composed records in these original inputs. A mask fails if **any** native exact or forced
success is lost anywhere. Gains on other rows cannot compensate. Entries are exact / forced counts.
Native shows successes, the remaining columns show **lost native successes**.

| Checkpoint | Guard | Native | Both | Out | Out+D |
| --- | --- | --- | --- | --- | --- |
| 891815-base | d2 | 127 / 127 | 126 / 124 | 0 / 0 | 121 / 115 |
| 891815-base | changed | 127 / 127 | 126 / 123 | 0 / 0 | 119 / 117 |
| 891815-offq | d2 | 126 / 127 | 1 / 0 | 126 / 116 | 125 / 119 |
| 891815-offq | changed | 128 / 128 | 0 / 0 | 127 / 122 | 126 / 120 |
| 891816-base | d2 | 0 / 36 | 0 / 36 | 0 / 15 | 0 / 36 |
| 891816-base | changed | 4 / 52 | 4 / 52 | 1 / 21 | 4 / 51 |
| 891816-offq | d2 | 128 / 128 | 128 / 107 | 0 / 0 | 1 / 0 |
| 891816-offq | changed | 127 / 128 | 127 / 110 | 0 / 0 | 3 / 0 |

**0 of 23 passed globally** across both guard sets and all four models, including individual head blocks
and leave-one-in masks. Out preserves both guard sets on 891816-offq but loses 126 and 127 exact successes
on 891815-offq. The 891816-base d2 native score has zero exact successes to protect, yet Out+D loses
all 36 forced successes. These failures rule out adopting the tested static masks under the registered
guard. Oracle masks and donor exchanges remain diagnostics.

## Archive and checks

- [Formal report](study.json) and [SHA-256](SHA256SUMS) from the CPU run at `27d005b` (271 s).
  The report is byte-for-byte unchanged. Its filename in the checksum list is normalized to `study.json`.
  Seed 891832 stopped before evaluation. The amended run used 891833 once. Two optional `line_only`
  variants (zero-based pairs 1 and 7) collided with history. All 32 primary pairs remained.
- The report is complete with 2,014 distinct fingerprints. Source hashes match the runner and helpers,
  checkpoint hashes match the [manifest](../i034d-2026-12-31/manifest.json), and the fingerprints are disjoint
  from the archived [I-034f](../i034f-2026-12-31/study.json) and [I-034g](../i034g-2026-12-31/study.json) panels.
  The largest recorded baseline replay errors were 1.321 × 10⁻⁴ in fp32 and 1.253 × 10⁻¹³ in double
  (rounded up). Completion required the registered decision identities and double precision checks.
- Review recomputed pair totals, contrasts, percentile intervals and the preservation veto from archived
  rows without drawing new inputs. For all layouts see `cells → checkpoint → views` and `contrasts`.
  `paths → size → recipient` contains the full factorial, marginal effects, head and control masks,
  pre-softmax ranks, attention and probes. Patch gains use opposite signs for W3 rescue and W0 disruption.
  The tables above use resulting scores unless explicitly marked as differences.
