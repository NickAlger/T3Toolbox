# A Hessian beyond Gauss-Newton that uses only the data metric

_Written 2026-12-23, from a conversation with the maintainer: "just an idle curiosity; not something I'm interested in implementing"._

**The question.** The Gauss-Newton Hessian `JᵀMJ` needs no metric on the tensors, and the Riemannian Hessian does. Is there something between them?

**What is in the way.** The second fundamental form of the manifold needs no metric, but its values lie in (the whole space) / (the tangent space). Pairing it with
`df` needs a covector that vanishes on the tangent space, and `df` does so only at a critical point. A complement to the tangent space settles it, which is less than a metric.
Without any choice nothing is left: near a point that is not critical, `f` is linear in suitable coordinates of the manifold.

**The construction.** Least squares supplies the choice through the data metric `M`. With `f = ½ ⟨r, M r⟩`, `r = A X − y`, and `K_c` the corewise curvature seeded by `c`:

    JᵀMJ t = JᵀM r,      r⊥ = r − J t,      H = JᵀMJ + Lᵀ K_{AᵀM r⊥} L

`JᵀM r⊥ = 0`, so `AᵀM r⊥` vanishes on the tangent space and `H` does not depend on the lift `L`. `r⊥` is what is left of the residual, to first order, after a full Gauss-Newton step.

| | |
|---|---|
| In the engine | the same `Kp`, with `M r⊥` as its seed in place of `M r`. No `grad f` term, so no inner product of two chains |
| At a critical point | the usual Hessian, so Newton's method converges quadratically |
| If the tangent space explains the residual | `r⊥ = 0`, Gauss-Newton |
| If `J` is not injective | `t` is not unique, `J t` is, and `H` is still defined |
| Cost | a Gauss-Newton solve at each new point, before the Hessian can be applied. An inexact one leaves `H` slightly dependent on the lift |
| Like any exact Hessian | it may be indefinite |

**What it is.** For Gaussian noise of precision `M`, `JᵀMJ` is the Fisher metric, the Gauss-Newton step is the natural gradient step, and, where `J` is injective, `H` is the Riemannian Hessian
of the misfit in the Fisher metric. The curvature term is observed minus expected information, made independent of coordinates; its mean at the true tensor is zero. The metric depends on the samples, and
not on the units of a mode. For other noise models information geometry has a family of connections, which give different Hessians; for Gaussian noise of fixed precision they agree.

**Checked:** `data_metric_hessian.py` (numpy, rank-1 matrices, 30 noisy measurements): one value for three lifts of a tangent, where the plain seed gives three; and quadratic convergence. **Not checked:** anything on
T3s, many samples against few, an inexact solve, shared factors.

**To look up** (named from memory, not verified): Bates and Watts, "intrinsic" and "parameter-effects" curvature, about 1980; Efron, statistical curvature, 1970s; Amari, information geometry.

Related: the metric-free product with the covector to subtract as an input (`README.md` here), of which this would be one use; `docs/contributor/curvature_internals.md`, "Where the metric enters".
