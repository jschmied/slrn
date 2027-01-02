# I-073 · Direct supervision of the neural chart

**Exploratory smoke · 2027-01-02.** Pause blind IG-4F expansion.
Even with true coordinate labels the tested neural charts missed nearly
all twisted support points. Increasing depth and width together gave no
practical recovery. **All 64 initial selections hit the 80-iteration cap.**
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

## Addendum · 800 supervised iterations

**IG-4F stays paused.** The [effort check](effort.json.gz) at `53a8595`
reused the small chart, same eight systems, both views and nine starts.
Only the iteration ceiling changed. Both privileged controls passed
perfectly. Every supervised system missed at least one observable gate.

| Sensor | Latent support / inside / outside of 1024 | Visible train /512 | Outside /2048 | 64-step original / refit / edit of 256 | Converged starts / winners |
| --- | --- | ---: | ---: | --- | --- |
| Original | 1015 / 993 / 319 | 494 | 345 | 200 / 196 / 203 | 40/72 · 5/8 |
| Twisted | 44 / 31 / 4 | 24 | 1 | 0 / 0 / 0 | 62/72 · 7/8 |

Median selected loss fell from 5.00e−4 to 1.42e−5 on the original sensor
and from .0276 to .0142 on the twist. More iterations recovered original
support accuracy but left extrapolation weak. Twisted support rose from
17 to 44 hits despite seven converged winners. The earlier iteration cap
alone cannot explain the failure. Local minima and limited expressivity
remain possible. A full two-dimensional flow is a future candidate only.

## Verification

[Small](panel.json.gz) and [wide](wide.json.gz) receipts from `cefdb3d`
used 4.40 and 6.37 CPU s. The addendum used 8.35 CPU s.
All three used smoke seed 891823 without a ledger.
Run `python -B docs/results/i073-2027-01-02/verify.py` to check raw
hashes, source pins, pairing, solver selections, counts and curves.
