# I-035c: frozen T1_SO2 restart, trajectory and plane diagnostics, 2026-12-31

Registration: [docs/exp-i035c.md](../../exp-i035c.md); plan section C of
[x4r-layer1-x5-cd.md](../../plan/x4r-layer1-x5-cd.md). Runner `slrn/i035c.py` at `1a424a8`, GB10 CPU, a single draw of
panel 891829 at 15:02 under the exposure ledger (33 s). Inputs: the eight Stage 1 L-orth T1 checkpoints 891701–891708,
pinned through I-035o; validation operations only (B_val), 512 sequences of 64 steps, a separate 512-turn plane panel.
Planted controls (exact SO(2), 0.1 deg/step bias, plane mixing) recovered to at most 4.4e-13; the accounting identity
closes to at most 3.4e-15 native (4.3e-15 including the shadow). `study.json` is the full report; `SHA256SUMS` binds it. No training, no X5 verdict change.

## Result: re-encoded single steps are accurate; the error builds up across the rollout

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

- **Single steps are accurate.** Re-encoding the true state and applying one learned step gives 0.06–0.36 deg p95 at d64
  and 0.05–0.39 deg over all depths, including on 891704. At d64 the error grows with the uninterrupted window length
  monotonically on 6 of 8 seeds.
- **Not rounding.** The fp32 shadow changes d64 p95 by 0.012–0.037 deg. At d64 the transported learned-map terms of the
  accounting identity dominate the decoded vector discrepancy from reconstruction (median 0.047–1.45), against 0.00085–0.00138
  for the numerical term.
- **Accurate restarts despite large latent defects.** The per-step latent defect `Q e_{j-1} - e_j` has median norm 0.51–1.33
  at d64 (0.45–1.48 over all depths; states have norm about 2), yet restart angles stay at 0.05–0.39 deg. The restart angle
  measures agreement after decoding and normalization, so it does not show that the defect itself is invisible to the
  decoder. Transported through later steps, the local terms largely cancel (norm of the sum 0.9–2.6 against a sum of norms
  31–86); angular contributions do not add, and no single remedy follows from this accounting.
  At d1, the only depth that isolates one local term, that term decodes to a median 0.0011–0.0296 (0.107 on 891704)
  against latent norms 0.48–1.28; at d64 the decoded transported sum is 0.047–0.389 (1.45 on 891704). The d64 field
  measures the sum of 64 terms, so it does not show what happened to the first defect in isolation.
- **Plane contrasts are mixed.** Projecting the initial state onto the fitted plane already costs 7–19 deg at d0 on the six
  reliable fits (40.5 on 891704). From there, the exact plane rotation changes d64 by -0.23 to +0.05 deg and repeated
  projection by +1.1 to +5.2 deg, while the native rollout grows by 5.0 to 33.0 deg. Among the six reliable fits only
  891701 and 891708 meet the material init-to-project criterion (+3.85 deg, CI 2.47–4.98; +4.48 deg, CI 3.33–6.28), and
  project-to-ideal is material on 891702, 891705, 891706 and 891707 (+2.76 to +5.47 deg), roughly tracking the median
  signed accumulated plane phase at d64 (-3.18, +2.24, +2.97 and +5.29 deg). A small in-plane phase error is therefore
  present on those four fits, but it does not account for the full growth on the high-drift seeds. "Growth mostly outside
  the plane" is not established.
- **891704** has no usable plane (E 0.81; signed accumulated phase error p95 603 deg, median 573 deg) and fails by d16, at
  178.5 deg p95 at d64. **891703**'s plane fit is flagged unreliable, so no plane reading is drawn for it.

## What this changes

T1 drift is not one bad step and not fp16 state rounding: re-encoded single steps stay accurate while uninterrupted
rollouts drift, and the transported learned-map terms dominate the accounting. The plane contrasts are mixed, so the
mechanism within the state is not identified, and the accounting does not single out a remedy. Any change (for example a
periodic re-encode, or a constraint on the state) needs its own design. T1 adoption stays open; the X5 verdict is
unchanged.
