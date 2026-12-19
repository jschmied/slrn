# Shared A-K retrieval · Does the answer follow the byte?

**Review functional isolation. The update 245 study stays closed.**
Of 43 isolated distant answers that S32 got right despite a direct
read miss, **29** followed the substituted byte and also missed the
original byte when both reads were disabled. This supports a causal
role for the stored payload in those answers. The test leaves the
cause of the overall difference between models unresolved.

The [stopped screen](../shared-retrieval-2026-12-19/README.md) measured
the vocabulary head on the two added reads in isolation. That score
omits the feed-forward and attention operations between and after the
additions. The [frozen diagnostic](../../shared-causal.md) changed the
requested byte b to b XOR 85 in the memory contribution, holding
the address, other writes and local context fixed. The runner also
checked reconstruction against full public edits, memory-off forwards
and same-byte substitutions. A strict joint switch requires the
original and replacement to win uniquely on their respective inputs.

## What changed when each read was enabled?

Each entry gives S32 / M0 counts on the same 128 first queries per
load. Mask 10 enables the first injection, 01 the second and 11 both.
Mask 00 produced zero switches throughout. The final column measures
the mean reduction in the original-minus-replacement logit gap under
11, including misses.

| Distant writes | 10 | 01 | 11 | Mean gap change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 27 / 9 | 15 / 0 | 49 / 42 | 7.13 / 5.50 |
| 4 | 21 / 9 | 11 / 0 | 43 / 28 | 6.62 / 5.07 |
| 16 | 15 / 1 | 8 / 0 | 24 / 18 | 5.74 / 4.57 |

**Discarding M0’s second read based on 01 alone would be wrong.**
Adding it to 10 gained 33, 19 and 17 switches and lost none.
The corresponding gains for S32 were 22, 22 and 9 with no losses.
S32 uses the same vector at both sites. The downstream computation
depends on where the vector enters. These counts do not measure the
effect of training a model with a site removed.

## Frozen decision

Only far/1 decides. M0 cleared 16 reference switches with 42.
Of S32’s 43 recoveries, 30 switched and one of those already won
the original byte with both reads off. The remaining 29 exceed both
eight and one quarter of 43. S32 had 49 total switches versus 42 for
M0. All checks lead to `review_functional_isolation`. The analogous
M0 counts were 22 recovered, 10 switched and 10 qualified. The two
recovery subsets contain different histories. The arm comparison
below uses every matched pair.

| Load | Both switch | S32 only | M0 only | Neither | Difference in points [descriptive 95% interval] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27 | 22 | 15 | 64 | +5.47 [−3.91, +14.84] |
| 4 | 17 | 26 | 11 | 74 | +11.72 [+2.34, +21.09] |
| 16 | 6 | 18 | 12 | 92 | +4.69 [−3.91, +13.28] |

The intervals are a **post hoc** description of history variation.
For each load and mask independently, start NumPy’s default RNG at
85, draw a 10,000 × 128 array with replacement from the 128 paired
switch differences in stream order (S32 minus M0), take row means
in percentage points and use linear 2.5th and 97.5th percentiles.
No multiplicity correction or seed uncertainty is included. Two
intervals for 11 span zero. All three observed differences are positive.
The same validation prefixes informed the question, one fixed edit
samples only one alternative per byte, and only one fit pair was used.
No outcome changes the failed direct rank gate or grants continuation.

## Evidence

- [Mask scores](masks.csv) give both target margins against the best
  rival, mean ranks, NLL in nats, strict hits, signed gaps and joint
  rates for all and recovered histories. Mask names carry a prefix
  to preserve leading zeroes.
- [Paired switches](paired.csv), [recovered answers](recovery.csv)
  and [site comparisons](sites.csv) give all counts. Site comparisons
  go from the named single site to both sites.
- [Receipt summary](summary.json) binds the report, prior signal,
  code revision, environment, states and two private row files.

The original host reported exit zero on one CPU thread at `bb484ec`.
The review recomputed both file hashes, paired 384 rows per arm with
the archived signal, checked the original scores and direct ranks,
and reproduced the summaries and decision. The checkpoints stayed
on the execution host. The review did not rerun their forward passes.
Zero training positions were charged. **15,620,608 remain.**
