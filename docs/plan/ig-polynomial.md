# IG-4S · Why the visible law can have degree 36

**Analysis.** This is an evaluator-side complexity argument. The blind
estimators receive visible pairs only. No generator coefficients or
inverse routine enter the fit.

Write the latent operation as an affine map $L$ and the observation
map as $H$. The visible operation is $H\circ L\circ H^{-1}$. A
triangular additive polynomial update of degree $k$ has a polynomial
inverse of the same degree, since the argument coordinate is unchanged.
The sensor's two such stages have degrees two and three. Rotation is
linear. Both directions therefore have total degree at most six.
Composition multiplies these upper bounds, yielding $6\cdot1\cdot6=36$.

The bound can be attained. In inverse order a cubic leading term feeds
a square, producing a nonzero homogeneous component of degree six.
For generic mixing, the affine step sends some of it into the input
of the next square. Its degree-twelve term then feeds the final cube.
No lower-degree summand cancels that degree-36 term. An invertible
output rotation preserves a nonzero vector of leading terms. Zero
coefficients, special alignments and cancellations can reduce degree.
For example the identity operation conjugates to itself.

With one shared chart, the internal inverse/forward pairs cancel in a
fixed word of any length. Its latent composition remains affine and the
same visible degree bound applies. State-dependent branching instead
partitions inputs by word. A single global polynomial need not describe
the switched function. Numerical rollout errors can still accumulate
or change which word executes.

A complete bivariate basis through degree $d$ has $(d+1)(d+2)/2$ terms
per output. Degrees 6, 10 and 36 require 28, 66 and 703 terms. Even 128
pairs cannot uniquely determine arbitrary degree-36 coefficients by
unconstrained interpolation. The conjugated class is much smaller.
Degree alone cannot predict approximation quality on a bounded domain.
A well-fitted low-order projection can still fail outside it.

[IG-4S measurements](../results/i067-2027-01-02/README.md) separate
sample size, dense projection, conditioning, packing, clipping and
rollout. IG-4F should compare equal public evidence and charge the full
cost of learning, storing and applying a shared coordinate system.
