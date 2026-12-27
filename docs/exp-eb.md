# E-B step 2 · I-029 · Can selector coverage rescue answer-only learning?

Registration on e40eaa7, before implementation. R-002 (routing) and
R-014 (post-training analysis). The controls keep I-023's learned SO4x3
execution, separate copied pointer, token and HALT interface. I-021
and I-022 predate this training recipe. I-025 motivates hard first-hit
STOP. The I-009 and I-020 controls in CLOSED.md do not test selector
coverage. S-003, S-007, S-008, S-011, S-016 and S-017 are context only.

[Measured, I-023 and FRONTIER step 1] Both scalar-A successes among
12 D4 seeds had full operation coverage. All ten failures had a collision.
One of eight MLP-A failures had full coverage but poor parity and
composition. Endpoint association cannot establish when a slot went
unused or whether it could recover. [Guarantee] A hard unselected action
has zero direct weight in that example's matrix mixture. This does not
imply zero selector gradient, a permanent dead slot or zero optimizer
momentum. [Speculation] Removing that bottleneck may make answer-only
training reliable. A full-coverage failure challenges sufficiency.

## Locked arms

Fresh D4 seeds 891401–891408, crossed with scalar and MLP, five arms
each. Pair identical training graphs and order across all ten cells of
a seed. Reset the model seed before each fit. Share all initial weights
within family/seed except the specified selector change. Use no local
targets, teacher, intervention, true length, route or privileged loss.
The graph contains observed op bits, successor keys and a HALT bit.
Only the final answer is a target. The original expected answer loss
and 0.001 ponder cost apply throughout.

1. **base**. Unmodified scalar-A or mlp-A.
2. **positive**. Set scalar scales to +1 and biases zero. For the MLP,
   route the eight input axes through the first eight hidden units using
   identity weights, zero their biases and initialize the output to
   select these units with unit diagonal, other output weights and biases
   zero. Retain the remaining random input rows. All weights train.
   This is a disclosed one-to-one identity prior. The action matrices
   remain random and trainable. No learned mapping or action labels enter.
3. **balance**. Add KL(mean softmax(z) || uniform) with coefficient 1,
   where z is the batch of first-read selector logits at unit temperature.
   The first read exists for every example, with no validity mask. No
   sample-level entropy target. Balance need not imply a bijection.
4. **anneal**. For the first 6,000 updates mix learned matrices with
   softmax(z/T). Geometric temperature 1 to 0.1 including both endpoints.
   This relaxed mixture need not be orthogonal. Finish with 6,000
   straight-through hard updates using the original unit-temperature
   backward rule. All other routing choices retain their hard forwards.
5. **combo**. Apply all three changes with exactly those settings.

Follow the I-023 long grid. AdamW without decay, cosine 0.020 to 0.001,
global clip 1, 12,000 updates per fit at K12 with 48 d1 and 48 d2
examples per batch. Hard slot forward, soft gradient scale 8. Use dense
K+2 training rollouts. Assess the last checkpoint only, always with
hard choices and first halt_logit ≥0 after executing the op. Ignore
all later states, predictions and pointers. A cap miss fails. No
test-time adjustment, early promotion, tuning or exclusions.

## Gate and forensic readouts

Use the original confirm panels. Primary gate is ordinary novel-identity
slot joint (correct answer, full route, exact STOP on the same example).
Pool K within each depth. Require ≥95% separately at each d1–8, i.e.
274/288 each at d1–4, 183/192 each at d5–6 and 92/96 each at d7–8.
A fixed arm and family passes at ≥6/8 seeds per FRONTIER. Primary
intervention is combo, single changes are ablations. The stronger
forecast is ≥7/8 for scalar combo. Show all counts and paired gains
and losses against same-seed base. No pooling across arms. At most
one pass in eight fails to beat the historical 2/12 descriptive rate.
Report separately per K, familiar panels, strict twin pairs, M8b transfer
and cap misses. Matched ID shifts do not add independent topologies.

Post-fit only, probe both saved endpoints on CPU. For each of the eight
canonical one-hot inputs g take the winning selector slot s(g), report
the map, ties, u (number of distinct unambiguous winners), unused slots
and maximum absolute raw parameter change per slot. Use the actual
argmax tie-break for orbit computation and flag ties. Let A(g) denote
the selected three-lane rotation and h(g) = A(g) h0. Report br as the
fraction of eight h(g) with the correct parity branch, decoder accuracy
on those states and orbit RMS over all 64 ordered pairs and 12 coordinates
of A(g) h(f) − h(g f), with g applied on the left. Also report actual
branch accuracy on reached correct prefixes. Keep u=8 failures visible.
These diagnostics cannot affect training, promotion or seed inclusion.

## Cost and runbook

80 fits, 960,000 updates, 92,160,000 examples. Planning estimate ~4.4
GB10 hours at the earlier scalar rate of ~200 s per fit, before MLP
and evaluation overhead. Project using dev seed 892100, outside tests.
Run in the existing SLRN Python 3.12 environment on one assigned device.
Choose a fresh ROOT outside the checkout. Preserve failed attempts.

```sh
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m slrn.eb_run project --device cuda
python -m slrn.eb_run full "$ROOT" --device cuda --resume > "$ROOT.run.jsonl"
python -m slrn.eb_run verify "$ROOT" --device cuda > "$ROOT.audit.jsonl"
cmp "$ROOT.run.jsonl" "$ROOT.audit.jsonl"
```

Full includes verification. Standalone verify checks sealed artifacts,
recounts decisions, reruns the endpoint probes and reconstructs the
decision. It does not retrain. Use --index 0–79 for a single cell or
--list to print the order. CPU full --smoke uses a separate root,
disjoint seeds and tiny batches, with no verdict. Retain partial
directories elsewhere before restarting interrupted fits. No overwrite.
