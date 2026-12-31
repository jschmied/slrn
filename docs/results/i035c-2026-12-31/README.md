# I-035c: frozen T1_SO2 restart, trajectory and plane diagnostics, 2026-12-31

Registration: [docs/exp-i035c.md](../../exp-i035c.md); plan section C of
[x4r-layer1-x5-cd.md](../../plan/x4r-layer1-x5-cd.md). Runner `slrn/i035c.py` at `1a424a8`, GB10 CPU, a single draw of
panel 891829 at 15:02 under the exposure ledger (33 s). Inputs: the eight Stage 1 L-orth T1 checkpoints 891701–891708,
pinned through I-035o; validation operations only (B_val), 512 sequences of 64 steps, a separate 512-turn plane panel.
Planted controls (exact SO(2), 0.1 deg/step bias, plane mixing) recovered to at most 4.4e-13; the accounting identity
closes to at most 3.1e-15. `study.json` is the full report; `SHA256SUMS` binds it. No training, no X5 verdict change.

## Result: each learned step is accurate; the error builds up across the rollout

Decoded angular error, p95 in degrees (native fp16-rounded state unless marked):

| seed | plane E | fit reliable | d1 | d16 | d64 | restart d64 | 32-step window d64 | projected init d0 | init d64 | project d64 | ideal d64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 891701 | 1.0000 | yes | 0.06 | 2.3 | 26.6 | 0.06 | 8.9 | 15.0 | 20.0 | 16.1 | 15.0 |
| 891702 | 1.0000 | yes | 0.09 | 2.3 | 11.3 | 0.09 | 5.5 | 18.8 | 23.9 | 22.1 | 18.8 |
| 891703 | 1.0000 | no | 0.21 | 3.7 | 20.0 | 0.22 | 8.4 | 8.2 | 18.2 | 11.8 | 8.2 |
| 891704 | 0.8123 | no | 0.12 | 178.4 | 178.5 | 0.13 | 173.8 | 40.5 | 177.8 | 178.9 | 40.6 |
| 891705 | 1.0000 | yes | 0.11 | 1.9 | 5.0 | 0.11 | 2.9 | 7.3 | 10.2 | 10.0 | 7.3 |
| 891706 | 1.0000 | yes | 0.13 | 11.1 | 23.0 | 0.13 | 17.3 | 10.2 | 13.1 | 13.1 | 10.2 |
| 891707 | 0.9993 | yes | 0.36 | 44.2 | 34.9 | 0.36 | 28.2 | 10.8 | 16.3 | 16.0 | 10.5 |
| 891708 | 1.0000 | yes | 0.24 | 9.7 | 33.2 | 0.22 | 16.7 | 10.5 | 16.5 | 12.0 | 10.5 |

The last four columns use the fp32 shadow and start from the encoded state projected onto the fitted frequency-1 plane:
"init" then runs the learned steps, "project" projects back after every step, "ideal" applies the exact plane rotation.

- **Single steps are accurate.** Re-encoding the true state and applying one learned step gives 0.06–0.36 deg p95 at every
  depth, including on 891704. Longer uninterrupted windows grow monotonically on most seeds.
- **Not rounding.** The fp32 shadow changes d64 p95 by 0.01–0.04 deg. In the accounting identity the rounding term decodes
  to about 0.001 (median), against 0.05–1.45 for the transported learned-map defects.
- **Large latent defects, mostly invisible to the decoder.** The per-step latent defect `Q e_{j-1} - e_j` has median norm
  0.5–1.3 (states have norm about 2), yet decodes to 0.06–0.36 deg at restart. Transported through later steps, these
  defects largely cancel (norm of the sum 0.9–2.6 against a sum of norms 31–86), and what remains becomes visible to the
  decoder and drives the drift.
- **The plane carries the rotation, but not all of the decoded content.** Projecting the initial state onto the plane
  already costs 7–19 deg at d0 on the reliable seeds (40.5 on 891704). Once on the plane, the exact rotation adds nothing
  over depth, and repeated projection adds 1.1–5.2 deg over 64 steps on the reliable seeds, against 5–35 deg growth for the full native rollout.
  So most of the growth comes from content outside the fitted plane, but the projection comparison is confounded by its
  d0 cost and does not by itself identify a fix.
- **891704** has no usable plane (E 0.81, accumulated phase error over 600 deg) and fails by d16. **891703**'s plane fit is
  flagged unreliable, so no plane reading is drawn for it.

## What this changes

T1 drift is not one bad step, not fp16 state rounding, and not a systematic in-plane phase bias (accumulated phase error
between -2.1 and +6.9 deg p95 at d64 on the seven seeds other than 891704). It is the accumulation of per-step latent defects that the
decoder barely sees at the time but that later transitions expose. A remedy would have to keep the state on the encoder's
image (for example a periodic re-encode, or a constraint on the complement), and any such change needs its own design. T1
adoption stays open; the X5 verdict is unchanged.
