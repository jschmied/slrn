# I-054 · AS-4 ambiguous sensor readings

**Measured · DIAGNOSTIC · 2027-01-02.** With two merged pairs of
states, the two-sided model uniquely recovered **6,840 of 7,770**
in-family rules. The joint cycle fingerprint recovered **6,588**.
The gain of 252 answers (3.24 percentage points) survived an exact
check of the sensor decoder. All 252 gains were on logs for which
the fingerprint remained ambiguous. Every unique answer on a merged
sensor was conditional on the rule family.

[Protocol](../../plan/as4-alias.md) · [Runner](../../../slrn/reset_as4_alias.py)
· [Calibration](../../../slrn/reset_as4_sensor.py) · [Worlds](worlds.csv)
· [Sensors](sensors.csv) · [Logs](logs.csv) · [Set dictionary](sets.csv)
· [Outcomes](outcomes.csv) · [Comparisons](comparisons.csv)
· [Controls](controls.csv)

## Which constraint helped?

**Measured.** The same decoded observations went to all six methods.
The fingerprint checks the joint cycle types of A, B and B after A.
The two-sided method requires a common chart for both generators.
The union accepts either the symbolic relations or left-only actions.
Shared classes admit the union and the two-sided model. Extra classes
admit only the latter of these two priors.

| Primary stratum, two merged pairs | Logs | Fingerprint correct | Two-sided correct | Two-sided alone vs fingerprint | Different candidate sets | Union correct |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 2,940 | 2,248 | 2,344 | 96 | 216 | 2,596 |
| Extra | 4,830 | 4,340 | 4,496 | 156 | 213 | 0 |

All counts of correct answers require a unique pair. The two-sided
constraint changed 429 sets, leaving 177 of those still ambiguous.
The fingerprint had zero reverse wins. On shared classes the narrower
union separately recovered 252 more pairs than the two-sided model.
On extra classes it made 42 unique wrong predictions, retained
multiple candidates on 43 logs and refused 4,745. Membership of the
true rule in the union is known only to the scorer.

| Merged pairs | In-family logs | Even correct | Fingerprint correct | Two-sided correct | Two-sided ambiguous | Gain over fingerprint |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 37 | 37 | 37 | 37 | 0 | 0 |
| 1 | 1,036 | 1,036 | 1,036 | 1,036 | 0 | 0 |
| 2 | 7,770 | 0 | 6,588 | 6,840 | 930 | 252 |
| 3 | 15,540 | 0 | 10,400 | 11,712 | 3,828 | 1,312 |
| 4 | 3,885 | 0 | 1,944 | 2,352 | 1,533 | 408 |

The individual cycle and joint fingerprint filters produced identical
sets on all 29,032 logs, including the outside control. The direct
solver was unique only with zero merges. At one merge, parity alone
sufficed on these even worlds. The 37 representatives and all
764 partitions form dependent open controls. Each stratum weights
classes equally. There is no independent held test.

## What failed when the prior was false?

**Measured.** The [I-053 outside example](../i053-2027-01-02/README.md)
has A = `23106754` and B = `13456072` in image order from state 0.
The two-sided model refused 762 of its 764 logs. On the other two
it predicted the following unique wrong pairs. Both sensors merged
four pairs. The fingerprint retained the true rule on all 764 logs,
with 644 unique recoveries and 120 ambiguous sets.

| Panel | Visible classes | Predicted A | Predicted B |
|---:|---|---|---|
| 688 | `01034431` | `23106754` | `76543210` |
| 712 | `01230132` | `76543210` | `13456072` |

Swapping the first merged pair's destinations in B gave an odd
partner with identical readings on each of 28,994 merged logs.
The two-sided fit gave **21,942 wrong singletons** on those partners.
This includes 21,940 correct original in-family predictions and the
two original outside errors above. No twin exists at zero merges.
These deliberately paired examples establish non-identifiability
without the prior. Their frequency gives no real-world error rate.

## Calibration and independent audit

**Verified.** Each problem uses 16 labeled calibration resets and
14 single-step calls from named resets. The exact linear least-squares
decoder and projection reader preserved every tied label set across
406,448 successor readings. Raw nearest centroids missed 313,174 sets.
The calibration vectors span the class indicators and nuisance
directions by construction. The result isolates rule ambiguity in
this supervised linear setting. It leaves neural acquisition open.

The audit checked both transport digests, all six source pins at
`264dadb4879371fdeaaf50954846e9f1ad7d0bdb`, all sensor partitions,
anchor and input hashes, decoder scores and target indices. It
generated completions by independently swapping destination labels
inside each merged class. Complex matrix representations and
relabeling supplied the two-sided and union libraries. All 2,174,854
candidate instances, 174,192 sets, twin checks and 15 summaries agreed.

In `logs.csv` the method columns point to `sets.csv`. Parse the decimal
bitsets as arbitrary-precision integers. Sort each action's compatible
permutations lexicographically, then enumerate the product with B
varying fastest. The target and twin are zero-based bit indices.
Preserve leading zeros in class and action strings. The sensor input
digest covers the ordered array of all 38 input hashes in compact
JSON. Model digests cover the pivot list, scale and weight rows in
the same encoding. Sensor decode, search and check times sum all
38 worlds. The fit is shared per sensor.

Python 3.12.3, one core, 4 GiB, 720 s limit, no seed. Wall 47.486 s,
CPU 47.394 s, peak 142,778,368 bytes. Shared work prevents a speed
comparison. The 13,773,584-byte `alias.json` has SHA-256
`c6f609ca042188ac39a3a26cc09dc8239b0b23ef3f3efa4e5d0425b842a50b0d`.
The 2,160,661-byte gzip copy has SHA-256
`1456e20f03d9eeaf7755f09578e3e37229c34b58fd2b2ff8e692cec321fcb004`.

**Interpretation.** The [I-053](../i053-2027-01-02/README.md) tie
with short cycles depended on the observation regime. The signed
pairing characterization remains exact. The gain belongs to the
joint rule constraint and establishes no need for quaternion
arithmetic. Transfer, native SLRN and unconditional acquisition
remain open.
