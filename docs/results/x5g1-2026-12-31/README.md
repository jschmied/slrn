# X5-G1 / I-035h · Classical identification matches the compiler on both tasks

**Measured decision · COMPARISON_OPEN.** The two-stage low-rank compiler C passed
all eight packets. Joint affine least squares, joint regression followed by SVD,
and the untruncated two-stage fit passed the same gates. The two full fits were
faster across all three horizons but used more bytes and arithmetic. No method
established a practical extraction advantage. No promotion.

[Protocol](../../exp-x5g1.md) · [design](../../plan/x5-g1-affine.md) ·
[R-014](../../research/ideas/r-014.md) · [formal report](study.json) ·
[checksum](SHA256SUMS)

## What passed

**Measured, I-035h.** GB10 CPU, one thread, runner `e66ee53`, 2026-12-31.
Worlds 891839 and 891841 each paired a rotation with an order-sensitive affine
shear and translation. Each teacher appeared in an orthogonal and a condition-3
gauge. These are **two independent worlds**. The second gauge reuses the teacher.
All four teachers qualified on seen and fresh actions. The largest short-panel
truth p95 was 2.21e−6 at d1 and 7.25e−6 at d16. The exact fixture passed,
both rank-deficient cases and the random map drew abstentions, and the biased
copy passed fidelity while failing truth.

Each packet supplied 48 actions × 8 starts, shared by every fit. C estimated a
residual operator per action and then regressed its entries on a cubic action
basis. Joint affine regression fit the products of that basis with state and a
constant directly to the same observations. Joint SVD truncated that joint fit.
All three received affine state dependence by construction. The extractor saw
continuous actions and observed transitions, with no law labels or truth targets.

The table gives the **largest panel p95** over both worlds, both gauges and
both support panels per task. Each panel contained 128 free-running paths.
Truth compares decoded state with the independent oracle. Fidelity compares it
with the teacher. Both divide Euclidean error by max(1, truth norm).

| Task and measure | d1 | d16 | d64 | d256 |
|---|---:|---:|---:|---:|
| Truth limit | .005 | .02 | .05 | .10 |
| Fidelity limit | .01 | .01 | .01 | .01 |
| Rotation native truth | 2.17e−5 | 3.12e−5 | 4.77e−5 | 1.06e−4 |
| Rotation C truth | 6.89e−5 | 1.13e−4 | 2.52e−4 | 5.08e−4 |
| Rotation C fidelity | 8.25e−5 | 1.28e−4 | 2.51e−4 | 5.33e−4 |
| Affine native truth | 1.48e−5 | 1.81e−5 | 3.32e−5 | 7.30e−5 |
| Affine C truth | 4.77e−6 | 6.70e−6 | 1.21e−5 | 3.38e−5 |
| Affine C fidelity | 1.63e−5 | 2.38e−5 | 3.68e−5 | 8.91e−5 |

All scored arms had full coverage. C's largest zero, inverse and order-difference
errors were 1.53e−5, 5.76e−4 and 7.02e−7 respectively, each below .01.
Native passed every deep truth and control check. At d256 C reduced truth p95
relative to native in 6/8 affine panel comparisons and 0/8 rotation comparisons.
Fidelity therefore gives no general truth improvement.

## Where the other procedures failed

**Measured, I-035h.** Counts require every depth, both supports and all controls
within a packet. The byte column counts packets at or below C's serialized
size before applying any quality filter. No pooling or switching by task.

| Procedure | Rotation passes / 4 | Affine passes / 4 | Truth passes / 8 | Bytes ≤ C / 8 |
|---|---:|---:|---:|---:|
| C | 4 | 4 | 8 | 8 |
| Two-stage without truncation | 4 | 4 | 8 | 0 |
| Joint affine | 4 | 4 | 8 | 0 |
| Joint SVD | 4 | 4 | 8 | 7 |
| Joint linear without translation | 4 | 0 | 4 | 4 |
| Additive affine | 0 | 0 | 0 | 8 |
| OMP | 3 | 4 | 8 | 8 |
| Direct nested polynomial rule | 0 | 4 | 8 | 4 |
| Scratch, best internal rank | 4 | 2 | 8 | 7 |
| Scratch at C's rank | 3 | 2 | 7 | 8 |

- The direct rule chose degree two for both outputs on all affine packets.
  On rotation its d256 fidelity p95 reached .02176. OMP missed only rotation
  891839, condition 3, outside d256 at .01301. Both cleared independent truth
  everywhere. Neither failed on the affine challenger.
- Joint linear missed affine translation. Additive regression missed both tasks.
  Scratch's internally selected rank missed affine fidelity on 891839 orthogonal
  and 891841 condition 3. Enforcing C's rank added a rotation miss on 891839
  orthogonal. These are two views of the same search. Of 24 scratch fits, 18
  reached the 200-iteration limit, including every selected fit. The result
  describes this optimization budget. No arm hit the time or byte cap.

## Cost at matched quality

**Measured inputs and projections, I-035h.** Ranges span the eight packets.
Build includes calibration and search. One call averages the two timed d256
batches of 128 paths, including encoding and decoding. Totals project build plus
N calls from those timings. Each program uses a 16-byte recurrent state.
The native teacher also uses 32 tanh evaluations per step.

| Procedure | Program B | FLOPs / step | Build ms | N=1 ms | N=100 s | N=10,000 s |
|---|---:|---:|---:|---:|---:|---:|
| Native | 2362 | 655 | 0 | 11.32–11.43 | 1.132–1.143 | 113.21–114.25 |
| C | 266 / 394 | 75 / 106 | .825–1.006 | 4.71–4.93 | .388–.395 | 38.72–39.41 |
| Two-stage without truncation | 486 | 133 | .629–.714 | 4.35–4.42 | .370–.373 | 36.90–37.22 |
| Joint affine | 486 | 133 | .359–.438 | 4.07–4.14 | .369–.372 | 36.90–37.18 |
| Joint SVD | 266 / 394 | 75 / 106 | .475–.553 | 4.37–4.48 | .388–.394 | 38.73–39.32 |

C chose rank 2 for rotation and 3 for affine. Joint SVD matched seven ranks
and chose 3 on rotation 891839 condition 3. Its internal p95 was 5.42e−5 at
rank 3 versus 5.52e−5 at rank 2. C took the first passing rank. Joint SVD
was faster on 8/8 packets at one call and 2/8 at each longer horizon.
No competent control beat C on all time comparisons while using no more
storage or arithmetic. The timings are descriptive, with one timing per panel.

The four shared teacher fits took 22.73 ms for 8,192 training transitions,
eligibility took 8.55 ms for 16,384 transitions and calibration took 1.70 ms
for 3,072 transitions. The report records 1.305 s internal wall time and
619,823,104 bytes peak RSS. The operator reported 2.4 s for the process.
The source hashes, program sizes and hashes, 220 recorded fit attempts,
packet gates and cost comparisons were checked against the archive without
another draw. The report stores summaries rather than raw paths.

## What does SLRN add?

**Interpretation for R-014.** Joint regression already obtains the same pass
decisions from the same observations. C itself is classical identification
with a different factorization and rank selection rule. These teachers were
constructed with affine state updates, and no SLRN-specific memory or routing
mechanism was varied. The evidence supports compilation within this shared
model class. It gives no evidence that SLRN acquired the class, discovered a
law or added capability beyond classical identification.

Keep joint affine and joint SVD as the reference methods. A future capability
claim would need to isolate what a learned mechanism contributes at matched
information and cost, for example whether it acquires a useful representation
when the state dependence is withheld. This screen leaves that question open.
Two development worlds and one nonrotation family do not meet the independent
confirmation or breadth criteria. Keep [I-035d](../i035d-2026-12-31/README.md)
as the T2 execution reference. No G2, X2, LLM or kernel work follows.
