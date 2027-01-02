# I-073 · Direct supervision of the neural chart

**Exploratory smoke · 2027-01-02.** Pause blind IG-4F expansion.
Even with true coordinate labels the tested neural charts missed nearly
all twisted support points. Increasing depth and width together gave no
practical recovery. **All 64 selected fits hit the 80-iteration cap.**
Only 2 of 576 starts converged. These data leave capacity and optimisation
confounded. They also leave open whether the blind loss adds difficulty.

The [diagnostic](../../plan/ig-chart-fit.md) reused eight disposable
systems, both sensors and 32 pairs per operation. Entries give small
then wide results (3 layers × 3 tanh units, then 6 × 6). Both objectives
used the same nine starts per size. Only supervised fits received the
128 true latent endpoints per system. All hits use tolerance .020.

| Sensor | Fit | Latent support /1024 | Visible train /512 | Outside /2048 | 64-step survivors /256 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Blind | — | 458 → 455 | 223 → 244 | 121 → 154 |
| Original | Supervised | 688 → 471 | 246 → 165 | 49 → 33 | 42 → 0 |
| Twisted | Blind | — | 14 → 12 | 2 → 2 | 0 → 0 |
| Twisted | Supervised | 17 → 22 | 13 → 14 | 7 → 5 | 0 → 0 |

Every neural fit failed at least one observable gate on every system.
Family and inverse controls were perfect on all gates. Direct supervision
targets one coordinate choice. A blind fit could use another basis.
[In-class qualification](../i071-2027-01-02/README.md) and the
[transfer failure](../i072-2027-01-02/README.md) stand.

## One optional check before changing families

Hold the small supervised chart, both views, all starts, data and tolerances
fixed. Change only the iteration ceiling from 80 to 800. Compare the same
eight systems against the archived baseline. Report convergence, loss,
latent support and held-out hits, and all eight observable gates.
If twisted support reaches 95%, the earlier cap mattered. Check held-out
errors separately. Revisit blind fitting only if the supervised chart also
passes the eight pooled gates on both views. Otherwise keep IG-4F paused.
Failure still leaves representability unresolved.

Estimated 12–20 CPU s from .974 s measured small supervised fitting across
both views at 80 iterations, scaled tenfold plus overhead. Cap at one CPU,
4 GiB and 45 s wall. No new seed or automatic run.

## Verification

[Small](panel.json.gz) and [wide](wide.json.gz) receipts from `cefdb3d`
used 4.40 and 6.37 CPU s. Both used smoke seed 891823 without a ledger.
Run `python -B docs/results/i073-2027-01-02/verify.py` to check raw
hashes, source pins, pairing, solver selections, counts and curves.
