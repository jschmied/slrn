# A-K single-write diagnosis · 18 December 2026

**A0's key signs and D1's unknown rotation angle both reduce alignment
with the stored value.** The effects appear in both blocks with one write
and no competing keys. In offline calculations, changing the sign or
undoing the rotation improved alignment. The projected read amplitudes
remained far below D0's. These measurements do not establish that either
change would improve accuracy.

This CPU analysis uses the three calibrated checkpoints from the
[original 11/12 screen](../ak-read-gain-v1-2026-12-18/README.md).
It uses handcrafted inputs only. There was no training, new screening
data, prediction scoring or change to the model.

## Measurements

Each row summarizes the same 512 cases. The [full table](measurements.csv)
also reports the 64 cases at each age. Higher cosine means closer alignment
in the specified coordinate system.

- **Match cosine** compares the key-matched memory vector before gating
  with the value factor `b` that entered the write. It tests recovery of
  value direction in the memory coordinates.
- **Read cosine** compares the projected, gain-scaled read with the stored
  token's input value embedding. These vectors both have width 256, but
  the learned projections and the separate classifier do not require
  them to align. Even the effective D0 control is close to zero here.
- **RMS ratio** is the square root of the sum of squared read coordinates
  divided by the sum of squared local residual coordinates at the queries.
- **Across keys** compares projected reads for the same value and age
  under different keys. For each key and age, subtract the mean read over
  the eight values. Average cosine over all 28 distinct key pairs per value
  and age. This measures whether the output represents a value consistently
  across keys in its own coordinates.

Cosines are means of individual cosines. Only the RMS ratio pools squared
coordinates before division. All corrected rows reuse the intact local
residual, gate, read projections and FP32 gain of that block. No diagnostic
read enters the next block.

| Arm | Block | Offline condition | Match cosine | Read cosine | RMS ratio | Across keys |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| D0 | 1 | Native | 0.5855 | -0.0195 | 0.4027 | 0.8263 |
| D0 | 2 | Native | 0.5797 | 0.0116 | 0.4479 | 0.8381 |
| A0 | 1 | Native | 0.0123 | 0.0010 | 0.0508 | -0.0492 |
| A0 | 1 | Sign | 0.4011 | -0.0053 | 0.0499 | 0.5429 |
| A0 | 1 | Remove bias | 0.0140 | -0.0004 | 0.0334 | -0.0492 |
| A0 | 1 | Remove bias + sign | 0.6552 | -0.0083 | 0.0312 | 0.5429 |
| A0 | 2 | Native | 0.0011 | -0.0038 | 0.0372 | -0.0360 |
| A0 | 2 | Sign | 0.3812 | 0.0007 | 0.0369 | 0.5027 |
| A0 | 2 | Remove bias | 0.0071 | 0.0097 | 0.0219 | -0.0360 |
| A0 | 2 | Remove bias + sign | 0.6405 | -0.0029 | 0.0212 | 0.5027 |
| D1 | 1 | Native | 0.1296 | -0.0011 | 0.0442 | 0.2258 |
| D1 | 1 | Fixed 192 | 0.2310 | 0.0115 | 0.0473 | 0.3126 |
| D1 | 1 | Oracle age | 0.5609 | -0.0074 | 0.0510 | 0.3860 |
| D1 | 2 | Native | 0.1068 | 0.0079 | 0.0316 | 0.2188 |
| D1 | 2 | Fixed 192 | 0.2251 | 0.0008 | 0.0340 | 0.3238 |
| D1 | 2 | Oracle age | 0.5604 | -0.0002 | 0.0366 | 0.4227 |

## A0 · the value term changes sign with the key

Let `a` and `b` be the learned key and value factors and `d` the decay at
the query. Products here are coordinatewise. With the tied query key,
the [native equations](../../../slrn/spectral_state.py) give

```text
D0 match = d · a² · b / 16
A0 match = d · (a² + a · b) / 32
```

D0 retains the sign of each value coordinate. A0 adds a key-only term
and changes the sign of the value contribution wherever the key factor
is negative. The four A0 rows separate those effects.

- **Sign** multiplies the entire native match by `sign(a)`.
- **Remove bias** subtracts only `d · a² / 32`.
- **Remove bias + sign** does both, leaving `d · |a| · b / 32`.
  This subtraction uses the known age of the isolated write.

Removing the key-only term alone left match cosine near zero. Changing
the sign alone raised it to 0.401 and 0.381. The centered agreement
across keys rose from slightly negative to 0.543 and 0.503. Centering
already removes a value-independent bias, which explains why subtracting
that bias has almost no further effect on agreement.

The sign result isolates a weakness of A0's matched read. The high
cosine after **both** changes is partly guaranteed by the algebra.
It cannot show that A0 could select the correct value from a sum of
many writes. Its additive write lacks D0's key–value product.

## D1 · rotation precedes the tied key match

For a coordinate pair at age `t`, the native contribution is
`d · a ⊙ R(tθ)(a ⊙ b) / 16`, where ⊙ is coordinatewise multiplication.
The [A-K feature path](../../../slrn/model.py) gives the memory read a
zero lag and no age features. Rotation preserves length within each pair
but changes which components the key subsequently multiplies.

**Fixed 192** applies an inverse rotation for 192 steps to every observed
state before key matching. **Oracle age** uses the actual write-to-query
distance instead. Neither reverses decay. Only the second diagnostic
supplies privileged age information. At age 192 the two calculations
agree exactly.

Native mean match cosine ranged from −0.160 to 0.332 in block 1 and
−0.145 to 0.333 in block 2 across the eight ages. Undoing the true phase
raised both blocks to about 0.56 on average, close to D0. The fixed
rotation reached only 0.231 and 0.225. **A constant phase adjustment
could not track the lag dependence on this grid.**

Even with oracle age, projected agreement across keys reached only
0.386 and 0.423 versus 0.826 and 0.838 for D0. RMS ratios were 0.051
and 0.037 versus 0.403 and 0.448. The residual gap leaves room for
differences in the learned factors, gates and projections. A-K has no
public target age, and a multi-write state can contain many ages at once.
Using the oracle as a deployed read would violate the task.

## What remains open

The observed states follow the intended transitions. These probes locate
a loss of alignment at matching and a remaining difference after projection.
They cannot tell whether training with another read rule would produce a
useful classifier. A separate proposal could compare A0's sign treatment
and an age-independent D1 read under a common budget. Any such proposal
should retain the public A-K interface and measure held-out accuracy as
well as geometry. No fix is included here.

## Reproduce the table

From the repository root with the project dependencies installed, set
`CKPTS` to the directory containing the three original checkpoint files,
or substitute their paths below. The trained weights are external.
The [CPU probe](../../../eval/single_write_probe.py) verifies each file
against the [run receipts](../ak-read-gain-v1-2026-12-18/runs.csv)
before a weights-only load. No run directory or sidecar is needed.

```sh
python -m eval.single_write_probe --d0 "$CKPTS/D0-checkpoint-0977.pt" --a0 "$CKPTS/A0-checkpoint-0977.pt" --d1 "$CKPTS/D1-checkpoint-0977.pt" > reproduced.csv
```

Compare the header and 144 rows with `cmp reproduced.csv docs/results/ak-single-write-2026-12-18/measurements.csv`.
The original CPU environment reproduced the file byte for byte. Other
CPU implementations may differ in the last digits of FP32 calculations.
Without the checkpoints, run `python -m pytest -q tests/test_single_write_probe.py`
with the test dependencies to check a small handcrafted grid.

## Protocol and checks

- Source revision `e2ff098bf25437c7fc89cd1305e58acc10f00ee6`. CPU arm64,
  Python 3.12.8, PyTorch 2.15.0, NumPy 2.5.5, deterministic FP32 inference,
  one thread. All three checkpoint SHA-256 values matched the
  [run receipts](../ak-read-gain-v1-2026-12-18/runs.csv). Weights-only CPU
  loads matched variant, A-K, P1, data seed 12, 977 updates, calibration
  digest and gain bits. Model state was loaded strictly.
- Cross eight keys `1 + 541i` and eight values `3 + 31j` for `i,j = 0…7`
  with ages 128, 144, 160, 176, 192, 208, 224 and 255. In 256 positions,
  write at position zero, query the same key at the chosen age and fill
  all other positions with empty events. All public lag entries are zero.
  Batches of eight vary the value at fixed key and age. No cache carries
  across cases. The output classifier was skipped.
- For each block, take the intact query state and pre-read local residual
  from its trace. Reconstruct the native key match, softmax gate, two
  read projections and gain. All reconstructed native reads matched the
  traces exactly. Compute inverse angles and analytic decay powers in
  FP64, cast back to FP32 for the match and learned projections, then
  aggregate metrics in FP64.
- Undoing phase and comparing with the analytically decayed original
  write gave maximum relative L2 state errors below 6.3 × 10⁻⁷ for A0
  and D0 and 1.03 × 10⁻⁵ for D1. An independent NumPy FP64 calculation
  from the checkpoint factors and closed-form transitions reproduced
  all 384 per-age cosine measurements within 1.1 × 10⁻⁶ absolute error.
  The RMS denominators use the actual forward traces.
- The cases deliberately reuse the same keys and values. They are
  diagnostic probes on one set of trained weights. They support no
  population confidence interval or claim about other seeds.
