# Track B · Supplied-routing iteration with a learned SO(4) step

Second draft for advisor review on SLRN
`98e40890bdb3795deb2b3cb1a18af12d0c8b218c` after [C4](track-b-c4.md).
One proposed seed. No implementation or run requested.

**Question.** After training on at most two calls, can the same frozen step
solve three- and four-operation queries when given more calls and keep
its answer through eight calls? The primary claim covers learned actions,
order and stability with supplied routing. A separate arm learns how to
address memory. The link-following rule is built into both.

## One snapshot, two paths

D counts active operations to STOP. K counts calls including STOPs.
Randomly permute 16 opaque keys into two chains of seven active nodes
followed by one self-linked STOP each. Give each active node an iid
uniform token from the six [D4 operations](track-b-d4-s3.md). Present all
16 (key, successor, token) triples once in random order. Query a uniform
chain at distance D from its STOP with a uniform starting D4 value y.
For D=0 query STOP itself. Independently permute the six token IDs, eight
start IDs and eight output classes once per seed. STOP is a seventh ID.

Follow links and left-multiply y in traversal order. Independently check
every label with square-vertex permutations and every path with the
original chain construction. Keep D, path order, chain ID, twin flag and
intermediate answers private. Use separate forward calls or isolated
batch rows. No teacher forcing, step index, answer feedback or K-dependent input.

* **Last hop, primary.** Swap the final active token with the other
  chain's final active token, drawing the latter uniformly from the five
  alternatives. Only tokens change. The target must change by cancellation.
* **Order.** Plant a uniform ordered noncommuting pair at the final two
  active nodes and reverse it in the twin. Require different answers.
* **Irrelevant change.** Swap two distinct tokens on the other chain
  (first two positions, draw without equality). Require identical answers.

Keep keys, links, presentation order, query and global token counts fixed
within each pair. Randomize orientation. Also sample unmodified banks.

## Per-query computation

Use an additive M0 bank with fixed one-hot addresses for an exact access
test. Write M = Σ e(key) [e(successor) ⊕ e(token)]ᵀ once, where ⊕
concatenates columns. Freeze these 16 × 23 FP32 entries (1,472 bytes)
across calls, K values and independent queries. No other history access
or commits. Reset p = e(query), h = tanh(V[y])/4 before each sweep point.
Carry p and h (128 bytes). These rules describe S, U2 and U4.

    (p_next, r) = Mᵀ p
    h_next = (Σ_t r[t] T[t]) h

Update both simultaneously. Use four 4-vector lanes and C4's SO4x4r
planes for each of seven learned T, **including STOP**. No forced identity,
halting, state normalization or masking. Decode only final h by C4's
4 unit_rows(W) h. With exact one-hot routing each step picks one SO(4)
action. A hard cursor cannot see the last-hop change before K=D. Require
identical logits there. This is a leakage check. Success still requires
learning the actions, their order and stable STOP behavior. Routing is supplied.

| Fit | Training | Evaluation | Parameters |
| --- | --- | --- | ---: |
| S, primary | One tied core, K=0,1,2 | K=0,1,2,3,4,8 | 368 |
| U4 | Four independent cores, K=4 | K=4 | 704 |
| U2 | Independent A then B, K=2 | AB, ABA, ABAB | 480 |
| G | Parallel pointer-doubling shared-pair benchmark | Same graph | 1,471 |
| F, cost permitting | Global two-layer benchmark, untied | Same network | 3,694 |
| S-learned | Tied continuous read, K=0,1,2 | Same sweep as S | 880 |

Each fit has its own V and W (128 entries each). Each restricted core
adds 112. Compare S2 and S4 on identical banks. Last-hop strict success
before D is impossible for S. U4 matches S4 inference work, but cores
3 and 4 see only STOP in training. Record token exposure per core.
Expect poor transfer. A gap cannot isolate weight sharing. For U2, an
intermediate change of basis can cancel within each AB if the composed
actions are exact on the orbit. ABA may expose that basis. Accurate
classification alone does not imply the identity. Both replays are
diagnostics and ABAB already reuses weights.

## Why mix training depths?

For column states, suppose an orthogonal Q commutes with every action
including STOP and the transformed actions are representable. Replacing
each T by QT gives h′ₖ = Qᵏ hₖ. At fixed K=2, W′ = W Q⁻² preserves row
norms and every training logit. At test this leaves W Q^(K−2) acting on
hₖ, which may change the answer. Training the same D=0 support at
K=0,1,2 anchors the direct read and a single STOP as well as two STOPs.
A common full-space cancellation requires Q⁰ = Q¹ = Q², hence Q=I.
This removes the general fixed-depth compensation. Classification on
a finite support need not identify unused directions or force STOP to
identity. Check stability empirically. Apply this schedule to both tied
fits as a design precaution. Mixing before exponentiation need not admit
the same symmetry. At K=0 decode h₀ directly.

## G · Parallel pointer-doubling shared-pair benchmark

Give G the same shuffled triples, q and y. Use only supplied links and
learned graph filters. No attention or extra labels. Let s(i) and t(i)
be successor and token. Build by key scatter. Process all nodes in parallel.

1. For each i gather J(i) = s(s(i)) and concatenate the two learned
   9-channel embeddings H[t(i)] and H[t(s(i))] into row X[i].
2. Use a single dense two-row selector with rows e(q)ᵀ and e(J(q))ᵀ
   against X. The rows cover hops (1,2) and (3,4), with absorbing STOP.
   Map the first channel group of each row by F₁ and the second by F₂,
   two distinct 9 × 64 linear maps without bias. Reshape each output
   into a block-diagonal B with four dense 4 × 4 blocks.
   Label the four operators B₁,…,B₄ in hop order. Form B₂B₁ and
   B₄B₃ lane-wise in parallel. Decode (B₄B₃)((B₂B₁)h₀) with the common
   head convention, h₀ = tanh(V[y])/4.

G has 63 embedding and 1,152 filter entries. Filters are shared across
hops 1 and 3, and 2 and 4 respectively. This is parallel ABAB with
explicit link doubling. S4 versus G compares serial single-step reuse
with parallel pair reuse at matched dense work. G also changes the
operator family and routing schedule, so a gap cannot isolate scheduling
or establish an advantage over unshared weights. Both filters
see active tokens in the first pair during training. The second pair
sees STOP only. Using the same spatial filters gives it trained actions
at test. The blocks are unrestricted. This benchmark has an explicit
four-hop receptive field. Its D=7 score is descriptive. Check a fixture
where two chains have identical third tokens and different fourth tokens.
Exchange links from the second nodes to the third. G's selected fourth
token must change despite identical token and successor-token per key.

## F · Descriptive unshared global benchmark

Use the same key-indexed triples.
At each key concatenate two learned coordinates for its token and two
for its successor ID. Flatten all rows in fixed key order and append
the 16-way one-hot query. Compute z = ReLU(L x), L of shape 12 × 80.
Gather only the two local tokens t(q), t(s(q)). For each, concatenate
its seven-way one-hot with z and apply a separate 19 × 64 linear map.
Reshape into two four-lane operators, apply in sequence to h₀ and decode.
No pair reuse, two-hop link table, attention or depth input. The global
branch sees every token and link, including the link-exchange fixture.
The local path can implement U2 by ignoring z. Report D=4 scores with
and without z on the fitted model to check whether global context helps.
Training provides no direct incentive to follow distant links. Treat
any outcome as descriptive, including failure on D≤2.

F adds 46 embedding, 960 global and 2,432 action parameters to V,W.
Initialize embeddings at Gaussian scale 0.2, L at 1/√80 Gaussian scale,
token rows from the same first two flattened T tables and context rows
at zero, all trainable. Include F only if the disposable full projection
with F is ≤120 seconds. Record the decision before opening scored data.

## S-learned · Secondary only

Use 16 learned 32-vectors a(i) = unit(E[i]) with norm floor 1e−6.
Use the same floor for the cursor. Let w(t) contain the 16 restricted
skew coordinates, four per lane. Write once and freeze per bank.

    M = Σ a(i) [a(s(i)) ⊕ w(t(i))]ᵀ
    p₀ = a(q)
    (u, ω) = Mᵀ p
    p_next = unit(u)
    h_next = exp(skew(ω)) h

Use C4 planes and signs independently per lane, with the exponential
after mixing. The resulting action is orthogonal in exact arithmetic.
No snapping. Bank 32 × 48 (6,144 bytes), cursor and value 192 bytes.
Report nearest-key accuracy per hop, pre-normalization norms, Gram
off-diagonals, early twin sensitivity, orthogonality error and final
scores. Replay with exact symbolic links selecting w at each step as a
diagnostic. Crosstalk permits early differences. No primary leakage
gate on this arm. Any promotion requires a new registration.

## Work contract

Count dense FP32 inference per bank and query. Use two FLOPs per MAC.
Cache initial values, scaled heads and per-token T for hard routing.
Include returned cursors. Audit executed shapes before scoring.

| Path | Dense arithmetic in MACs |
| --- | ---: |
| Hard call | 16×23 read + 7×64 blend + 64 action = 880 |
| Hard K=0,1,2,3,4,8 including 128 head | 128 / 1,008 / 1,888 / 2,768 / 3,648 / 7,168 |
| G | 2×16×18 read + 4×9×64 filters + 2×4×4³ products + 2×64 actions + 128 head = 3,648 |
| F | 80×12 global + 2×19×64 actions generated + 2×64 applied + 128 head = 3,648 |
| S-learned call | 32×48 read + 32 norm dot + 64 action = 1,632 |
| S-learned K=4 | 24,576 bank build + 6,656 query including head |

S4, U4, ABAB, G and F match at 7,296 dense FLOPs. F adds 12 ReLU
comparisons, indexed gathers and 80 input floats. G gathers integer
links and embeddings and stores X (1,152 bytes) plus indices. Count
scatter, gathers, table preparation and traffic separately. Keep the
specified dense contractions for scoring. Disclose possible gather and
filter-table shortcuts. S-learned additionally needs a norm clamp, inverse
square root, 32 rescaling multiplies, skew assembly and four 4 × 4 matrix
exponentials **per call**. Measure separately, including actual exponential
work. Report training work, peaks, bytes, timings and correct answers per
second. No equal training budget or speed claim.

## Proposed freeze and decisions

* Reserve 834100, 834200 and 834300 for fixtures, disposable GB10 probe
  and screen. Use C4 RNG offsets (skip +3), drawing token, start and
  output permutations in that order. Draw V and W as in C4, then four
  independent restricted cores calibrated over seven tokens. Copy common
  starts by position, using core 1 for S and its raw skew entries for
  S-learned. Draw E at Gaussian scale 0.2. Initialize H with orthonormal
  rows by reduced QR of a 9 × 7 iid standard Gaussian with positive R
  diagonal, then transpose. Initialize Fⱼ = Hᵀ flatten(Tⱼ) from cores
  1 and 2, using shape 7 × 64 for each flattened table. Train H and F
  freely. Reset each optimizer.
* Use the same 1,250 fresh batches of 192 ordinary banks, 64 each at
  D=0,1,2 shuffled. For S and S-learned randomly assign counts at
  (K=0,1,2) within each batch as (16,32,16) at D=0, (0,32,32) at
  D=1 and (0,0,64) at D=2. Share assignments using base+6. Always
  D≤K≤2. No prefix losses or extra examples. Keep U2 at two calls,
  U4 at four, G and any F at fixed depth on the identical banks. Use the transfer
  deterministic FP32 AdamW schedule, clipping and mean final-label
  cross-entropy over all 192 examples, weighted equally. Per tied fit
  use 288 calls/batch or 360,000 total. Five fits, 2.16M recurrent
  training calls plus 240,000 graph examples. Optional sixth fit F adds
  240,000 examples including 480,000 local action applications.
  Draw F-only parameters last on a separate base+7 stream.
  Fingerprint streams before fitting. Reject repeated banks ignoring presentation
  order within and across splits except intended twins.
* Evaluate every setting at D=0,1,2,3,4,7 on common panels. Add K=7
  for S and S-learned at D=7. Use 1,024 ordinary banks and 1,024
  independent pairs per applicable type and depth (last hop D≥1, order
  D≥2, irrelevant all D). Report item and strict both-correct counts,
  margins and flips. Count ties as misses. D=7 is stress only.
* **Functional verdict for S alone.** Require ≥95% ordinary accuracy
  and ≥95% strict accuracy separately on every applicable panel at
  K=2 for D≤2, K=D for D=3,4 and K=4,8 for all D≤4. Of all 1,024
  D=4 last-hop pairs, at most 10 may go from both correct at K=4 to
  a miss at K=8. Report STOP drift after completion and all early stops.
* **Registered comparison of reuse strategies.** Require G to clear the same ≥95%
  ordinary and strict thresholds per panel at each D≤2 to qualify.
  Report S4 minus G on D=4 last-hop strict accuracy in percentage
  points with 2.5th and 97.5th percentiles from 10,000 paired whole-pair
  resamples. Publish even if unqualified, marking the comparison
  inconclusive. Neither G qualification nor any gap affects S's verdict.

Before scoring require review, a disposable end-to-end projection by arm
(target about two GB10 minutes overall), independent label, cursor and
intervention checks, constructed exact D4 and STOP fixtures, frozen-bank
and batch isolation, finite states, work audit and sealed replay of streams,
initial/final weights, logits and counts. Invalidate affected results on
integrity failures. No tuning, rerolls or automatic follow-up.
