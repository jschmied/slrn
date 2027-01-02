# IG-4F · Can the generic chart fit when shown the coordinates?

**Proposal · CPU only · no formal reservation.** [I-072](../results/i072-2027-01-02/README.md)
found 137/4096 training hits for the neural arm on the twist at 32 pairs.
None of its selected fits converged on either sensor. First measure how
well the same model can fit the chart when given direct supervision.
This separates a practical approximation and optimisation limit from a
failure to infer useful coordinates from transitions alone.

## First decision for 5–8 CPU seconds

Use the eight existing disposable smoke systems (indices 0 through 7)
with both views from `ig_transfer.paired`. Freeze the panel and settings
before scoring. This is exploratory. The panel has already served in
tests and timing. Use one size, 32 pairs per operation. Share all inputs,
operators, held words, refits, edits and start indices across paired arms.

- **Blind.** Repeat the current three-layer neural additive chart, three
  tanh units per layer, using only the two observed transition batches.
  Minimise the same profiled affine residual as I-072.
- **Supervised diagnostic.** Keep that chart, expose the true latent
  coordinates of the same 128 observed endpoints to this branch alone
  and minimise mean squared Euclidean error mapping observed points to
  their latent coordinates. Use the same parameter penalty. Fit the
  affine slots on the resulting encoded public pairs exactly as in the
  blind arm. Never score this branch as a discovery success.
- **Controls.** Score supplied inverse and known-family fits. Require
  perfect inverse gates and exact restoration. Report family misses.
  Keep both controls and the supervised targets isolated from blind
  initialisation, model choice, gradients and scoring-time inputs.

Use the I-071 nine starts, bounds and 80-iteration L-BFGS-B limit, with
identical parameter starts for the two neural objectives. Select by each
arm's penalised training objective alone. Check analytic gradients by
central differences on disposable points. Log all convergence flags,
losses, costs, slot and chart bytes. Direct supervision adds 1024 bytes
per system per view for 128 float32 two-coordinate labels.

Report support hits, [eight pooled gates and full curves](ig-restarts.md),
per-system failures, round trips, local Jacobian conditioning and the
supervised chart's latent error on support, inside and outside probes.
Use the same .020 tolerance for diagnostic latent hits. Blind charts can
differ by a change of basis, so judge them by observable predictions.
Keep probe and refit data out of both fits. Eight systems cannot certify
a success rate. Show all paired counts.

## How to act on the screen

1. If the supervised arm passes every twisted gate at 95% while blind
   fails, prioritise the objective or identifiability. A next ablation
   would fit visible prediction error through the inverse chart while
   holding architecture and search effort fixed.
2. If supervised support hits reach 95% but held-out gates fail, inspect
   interpolation, extrapolation and error accumulation separately.
   If supervised support is also below 95%, the current fitting recipe
   struggles even with labels. Nonconvergence leaves capacity unresolved.
3. For that last case, price one **separate** capacity check. Repeat both
   objectives on both views with six additive layers, six tanh units per
   layer, learned axes and no sensor-specific primitives. Keep nine starts
   and 80 iterations. This uses 114 chart parameters versus 30. Attribute
   changes to the complete fitting recipe, since equal iterations cost
   different amounts and may optimise differently.
4. If blind passes on both views, seek independent confirmation with fresh
   systems and an unseen sensor family before expanding the claim.
   Success on one view alone stays conditional. Never promote smoke
   observations into the formal panel.

## Price and stop

On eight disposable systems the local CPU averaged .0113 s to build each
paired fixture, .0131 s for both twisted controls and .1287 s for the
twisted blind neural fit with nested scoring. I-072 measured .100 s per
system for a nine-start neural fit including scoring on the twist.
Allow .13 s for each objective per view. Eight times
(.0113 + 2 × (.0131 + 2 × .13)) gives 4.46 CPU s before startup and
reporting. The supervised fit is an estimate. **Request 5–8 CPU s,
one thread, 4 GiB, 60 s wall** for the first screen. The optional larger
comparison at roughly four times the neural cost would take **18–25 CPU s,
one thread, 4 GiB, 120 s wall** with separate routing. Check one
disposable fixture before either run. Keep incomplete runs and stop at
the cap. No GPU, automatic escalation or new formal draw.

## Disposable runner

Run `python -B -m slrn.ig_chart_fit --smoke --out "$NEW"` for index 0,
then `python -B -m slrn.ig_chart_fit --panel --out "$PANEL"` for indices
0 through 7. Both use the smoke seed and record `SMOKE`. Use fresh paths
and the external limits above. There is no ledger or seed argument.
Only for case 3, add `--wide` to each command with new output paths.
The wide run uses six evenly spaced axes per initial chart, the same
three angular offsets, and six evenly spaced slopes and biases spanning
the original ranges. All nine perturbation indices and bounds are shared
within each size. The runner never starts a follow-up automatically.

Read `scores["twisted/supervised"]["latent"]["support"]` as hits and
total over 1024 labelled endpoints for the capacity decision. The separate
`train` count scores 512 visible transitions. The two objectives use
the same observed inputs. Each label is a float32 latent point before
rendering. Both fits estimate the two slots from the encoded observations.
Only the supervised chart loss receives the labels. Solver rows record
loss, evaluations, iterations, status, convergence and CPU seconds.
All per-system probes and curves remain under `parents`.
