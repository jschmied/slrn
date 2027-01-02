# After I-067 · Compute priorities and decision rules

Preserve the [original gates](integrated-reasoning.md#compute-envelope).
Only the following distinct questions move forward. The new diagnostics
are development work. No expansion of training depth follows from a pass.

| Order | Question | Incremental budget | Decision |
| --- | --- | --- | --- |
| P0 completed · [IG-4S](../results/i067-2027-01-02/README.md) | Does more support rescue degree six? | Archived CPU replay, 12.72 CPU s | Stop the support-only sweep. Degree ten improves interpolation but falls to 48.17% outside. |
| P0 first dispatch · [IG-2V](ig-visible.md) | Is longer execution productive with visible states? | 891904, one CPU, ≤600 s, 4 GiB | Compare newly reached bins against matched reset and hidden freeze. Check unpacked execution and residual-off before attributing a depth failure. |
| P0 central test · [IG-4F](ig-factor.md) | Can a shared chart save both observations and acquisition time? | 891903, one CPU, ≤600 s, 4 GiB | Compare qualifying support and total CPU to direct fits. Check worst parents, independent refits and edits. Retain the simpler direct method on a tie. |
| P1 · [IG-C and editable memory](ig-correction.md) | Can calibrated residuals improve execution without damage? | 891906, one CPU, ≤600 s, 4 GiB | Require net gains in both perturbed regimes and no protected losses. Otherwise prefer operator only. |
| P1 independent · [Option D](integrated-bridge.md) | Does the injection reach later native layers? | Tiny CPU wiring test now. Pinned receiver preflight proposed separately below. | Require cache parity first, then test delayed use. No automatic fit. |

Run the three CPU jobs serially. Their combined ceiling is 30 minutes,
4 GiB peak, zero accelerator minutes. Each reservation is single use.
Do not spend 891907 or 891908 on retries or new variants. A replicated
advantage, paired parent uncertainty and a new costed proposal are
needed before scaling. Retain [IG-3](../research/ideas/r-037.md) for a
specific frequency failure, [IG-4](../research/ideas/r-038.md) for
selection among competent operators, and [IG-5](../research/ideas/r-039.md)
for extraction after verified productive recurrence.

## Option D preflight

`python -B -m slrn.ig_bridge` builds a small random frozen Qwen2 locally.
It verifies a binary permutation on both inputs, applies it to a fixed
start, projects the two-component result through a fixed mean word embedding
map at the last prefix position after half the blocks and completes the
remaining native layers. Only then are two alternative final instructions
created. Each uses a separate copy of the same prefix cache. Swapping the
latent donor changes the required intermediate under the recipient's suffix.
The unassisted zero write, explicit intermediate text, forced tool text,
matched dense bank read with identical output map and output-head-only
bias are controls. The matched read is algebraically equivalent on this
fixture. The forced tool tests transport only. Full-sequence reference
passes use a causal mask and the fixed prefix injection.

**Measured wiring smoke, 2027-01-02.** With torch 2.15.0 and transformers
4.57.3, the four-block fixture passed upstream and nonmarker cache checks,
downstream marker change, receiver hash and zero-write identity. All 28
cached/full greedy pairs agreed. Maximum last-token logit difference was
5.97e-8 or less (absolute and relative tolerances 2e-4). Each route got
2/4 restricted digit choices. This establishes plumbing only. The random
model showed no quartet success.

The pinned Qwen2.5-1.5B weights were unavailable on the review host.
`python -B -m slrn.ig_bridge --local "$PINNED_DIR"` verifies the existing
offline files against `slrn/adapter/models.json` before loading. Propose
one CPU, 16 GiB, 10 minutes for that separate FP32 check. Do not fetch
weights or train automatically. Require both text and latent quartets,
correct donor answers and parity before considering wider tests. If text
fails, inspect instruction following first. If only latent fails, inspect
the return map. A four-case check has no reasoning or generalization claim.
Keep [I-040](../results/i040-2027-01-01/README.md) closed. The full
[bridge protocol](integrated-bridge.md) still requires held systems,
learned tool selection, trained matched adapters, mediation and unrelated
controls before any capability conclusion.
