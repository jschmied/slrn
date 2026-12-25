# Track B · Can a soft identity penalty stabilize learned STOP?

Draft A for review on SLRN `bc20efd0f6f0a4348f11a3c0c31d457263a934c8`.
No runs requested. [Screen 834300](history.md) remains a functional miss.
It motivates the choice of intervention and contributes no votes.

## One change

Keep the supplied-routing S arm of the [iteration registration](track-b-iterations.md)
and pair it with S+ on each fresh seed. S+ adds one term to the batch loss.

    R = (1/16) Σ over four lanes ℓ of ‖Tℓ(STOP) − I₄‖²_F
    loss(S+) = mean final cross-entropy + R

Use the existing differentiable FP32 table after exponentiation, STOP ID 6.
Add R once per update after averaging over 192 examples, before backward
and global clipping. Coefficient 1, fixed throughout. R is the mean squared
displacement of the 16 unit basis vectors. Near identity it penalizes
movement even in directions poorly covered by short training histories.
For orthogonal T, ‖(T⁴−I)h‖ ≤ 4‖T−I‖_F ‖h‖. Classification still depends
on margins. STOP stays trainable. No masking, projection, extra examples,
coefficient search or inference changes. Both fits retain 368 parameters.
S uses the original loss. Log CE, R and total separately for both.

## Paired freeze

Reserve 835100 for fixtures, 835200 for a disposable two-arm cost probe,
then 835300 and 835400 for two independent paired screens in order.
Use the original generator, offsets, V/W/core-1 draws and optimizer.
Each seed shares identical starts, banks, orders, K assignments and
evaluation panels across S and S+. Reset all weights and optimizer state
between fits. Use all 1,250 updates per fit. Within each 192-example
batch use counts at K=(0,1,2) of (16,32,16), (0,32,32) and (0,0,64)
for D=0,1,2 respectively. Thus 288 calls per batch and 1.44M training
calls over four fits. Keep D≤K≤2 during training.

Reuse all 21 panels and the full K sweep, including early stops and
D=7 stress. Only the two supplied-routing fits address this question.
Keep the original routing, independent oracles, last-hop leakage check,
duplicate rejection, immutable bank and intervention checks. Check the
new term against a direct basis calculation and finite differences.
Pin separately, time disposable data before approval, seal inputs,
starts, training traces, final weights and logits, then verify and replay
both arms independently. No replacement seeds or early success stop.

## Decisions

Apply the original **47 accuracy checks and regression cap** to each
fit independently. Require ≥95% on ordinary items and separately on
strict both-correct pairs for every applicable intervention at K=2
for D≤2, K=D for D=3,4, and K=4,8 for all D≤4. Ties miss. On D=4
last-hop let Hₖ indicate both twins correct. Require at most **10 of
1,024** pairs with H₄=1 and H₈=0. Recoveries never offset losses.
The proposed fix passes the functional screen only on **2/2 S+ passes**.
An integrity failure leaves the claim unresolved. Report S separately.

Distinguish meeting the cap from improving on S. Publish all four
(H₄,H₈) counts, both endpoint accuracies and the paired change in losses.
A worse K=4 fit has fewer opportunities to regress. For a comparative
stability claim require the functional pass, no fewer S+ strict hits
at either endpoint and a positive lower bound for the reduction in
regressions on the common H₄-correct subset in each seed. Resample
1,024 whole aligned pairs 10,000 times at base+5, recomputing the
common-subset mean of H₈(S+)−H₈(S) each time. Use 2.5/97.5 percentiles.
Empty subsets leave the comparison unresolved. Intervals condition on
each fitted pair. Keep this comparison separate from the functional gates.

Report ‖T_STOP−I‖_F, ‖T_STOP⁴−I‖_F, per-lane residuals, logit drift and
margins on lost pairs. Replay K=4…8 in FP64 for diagnosis only. Keep
stress outside the verdict. A pass establishes stability to the tested
depths under supplied routing. Exact identity, learned routing and
indefinite halting remain open.
