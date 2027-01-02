# Owner decision · Where to invest after I-057

[January 2 steering](steering-2027-01-02.md) · [Evidence and ranking](reset-ranking.md) · [Costs and gates](active-structure.md#gates-and-price)

**Recommend A. Pause the current P0 classical screens.** No tested setting
shows a gap over the strongest method with equal access that warrants
training. If blind acquisition remains the priority, choose B as a
bounded test of a different hypothesis. No option has been launched.

## What changes the decision?

- **Acquisition.** In [I-044](../results/i044-2027-01-02/README.md)
  a decoder refit improved 1,024/1,024 validation examples. All four
  maps still missed tolerance. [I-050](../results/i050-2027-01-02/README.md)
  solved both square tasks using supplied structure. Whether joint
  learning discovers useful coordinates under an unfamiliar sensor remains open.
- **Planning.** At three calls [I-043](../results/i043-2027-01-02/README.md)
  recovered 51/72 with classical planning, 38 with greedy and 30 with
  fixed queries. At full recovery planning saved 4% over greedy.
  [I-055](../results/i055-2027-01-02/README.md) found only 1.083% on
  observable recovery. Neither supports a 20% matched saving.
- **Transfer.** In [I-057](../results/i057-2027-01-02/README.md),
  pooling target history reached the one-repeat minimum after episode
  one. Each calibrated reader saved 43 repeats for 1,280 source resets.
  At equal prices pooling cost 32,160 units versus 33,397 for either reader.

## Choose one next commitment

**A · Pause P0 on these fixtures · zero additional compute.**
Retain pooled identification, exact refusal checks and analytical
extraction. Reopen for a new observation regime or credible prices
that change the comparison. Keep the six-state holdout sealed.

**B · Test joint acquisition · up to 25 CPU minutes.**
In 16 open worlds with hidden polynomial sensor compositions, fit an
invertible encoder by density estimation alone or jointly with
rotation and reflection prediction. Refit the same operator on both
frozen maps. At 64 four-step snippets per world,
compare against the separate fit, direct kernel prediction, structured
identification and retrieval with equal inputs. Check the inverse oracle
and folded refusal control first. Advance only if joint fitting clears the [ladder](active-structure.md#representation-ladder)
and beats the strongest comparator by ≥5 percentage points in worlds
solved after refit (at least one extra world). Otherwise stop this recipe.
A pass merits a separately priced held comparison.

**C · Prepare the P1 X2 × X5 demo · up to 12 CPU minutes for interface checks.**
Require independently verified acquisition of an unknown rule before
starting the demo. Write the extracted rule into X2 memory with the
executor frozen.
Require valid witnesses for new goals, reversible edits, unchanged
unrelated rules and refusal on ambiguity. Compare with direct solving.
Supplied tables earn engineering credit only.

**D · Design the P1 LLM bridge · one design day, zero training.**
Hide a rule needed for a two-step inference. Edit memory before later
layers and ablate their access. Compare with frozen,
text, retrieval, matched LoRA, symbolic-tool and output-head controls.
Require evidence of downstream use and either better reasoning at
matched cost or equal quality at half the total cost. Preserve the [I-040 closures](../results/i040-2027-01-01/README.md).

**Planning estimates only.** B and C cover one core, 4 GiB, no GPU.
Price implementation and held runs separately. The plan estimates
5 h 20 min for development and confirmation per two-method contrast
per stratum.
