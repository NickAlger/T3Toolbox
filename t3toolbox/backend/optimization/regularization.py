# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Backend regularization terms for the fitting objective ``min_x ½‖ω⊙(S(x)−y)‖² + ρ(x)``.

A ``Regularizer`` is an additive objective term ``ρ(X)`` folded into the local Gauss-Newton model
(:py:class:`t3toolbox.backend.optimization.fitting.LocalModel`) and :py:func:`~t3toolbox.backend.optimization.fitting.point_objective`, so
it composes with **every** optimizer, geometry, and representation with no changes to any of them. This
layer is **check-free** -- a raw-``.data`` user constructs and attaches a regularizer directly, exactly as
a frontend user does (design record + the razor check: ``docs/contributor/fitting_internals.md`` §Regularization).

The interface is **geometry-agnostic**: each method receives a geometry (one of :py:mod:`t3toolbox.backend.optimization.geometry`'s, e.g.
``ManifoldGeometryOps``) and leans only on its primitives (``point_norm_sq`` / ``point_tangent`` /
``inner``), so the SAME regularizer works on manifold or corewise. Extending to a new
regularizer (e.g. the Grasedyck-Kramer inverse-singular-value weighting of the matricizations and unfoldings)
is a new subclass with the same four methods -- ``LocalModel`` / the optimizers are untouched.

**Under minibatching the regularizer is not scaled**: a drawn batch's misfit is scaled by the draw's ``gamma``
(:py:func:`~t3toolbox.backend.optimization.fitting.local_model`'s ``misfit_scale``) to estimate the full misfit at
the same magnitude, and the regularizer is a term of the full objective, not a sum over samples.

``require_regularizer`` is internal to the library.
"""
import dataclasses as dc
from typing import Annotated, Optional, Sequence, Tuple

import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra.sharing import SharedFrameData
from t3toolbox.backend.base.common import *
from t3toolbox.backend.optimization.geometry import GeometryOps
from t3toolbox.backend.base.type_patterns import Spec, match_types


__all__ = [
    'Regularizer',
    'IdentityRegularizer',
]


class Regularizer:
    """The base class of a quadratic regularizer ``ρ(X)`` added to the fitting objective.

    A concrete subclass supplies the four contributions the local model needs, typed as the model's own: the gradient
    and the Hessian product are covectors (``T*``, coordinates read on gauged coordinates), the Hessian takes a
    vector. ``geom`` is a :py:mod:`t3toolbox.backend.optimization.geometry`'s geometry classes; ``frame`` =
    ``(D,U,L,R)`` and ``centers`` = ``(Vc, Hc)``, the point at that frame (a corewise frame is the point, with
    ``centers=None``); ``p`` the gauged coordinates ``(tucker_var, tt_var)`` of a vector (tied on a shared
    geometry), as the model's members require; ``x_cores`` = ``(tucker_cores, tt_cores)``."""
    def value(
            self,
            geom: GeometryOps,
            x_cores: Tuple[
                Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # any point
    ) -> Annotated[NDArray, Spec(shape='C')]:  # ρ(X), for point_objective and the line search
        raise NotImplementedError

    def gradient(
            self,
            geom:   GeometryOps,
            frame:  Tuple,  # of the geometry: a manifold frame or a corewise point, either layer
            centers: Optional[Tuple[
                Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ]],  # the point at a manifold frame; None on a point
            aux: Optional[SharedFrameData] = None,  # geom.precompute(frame, centers)
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ]:  # g_R = dρ, a covector at frame
        raise NotImplementedError

    def hessian(
            self,
            geom:   GeometryOps,
            frame:  Tuple,  # as gradient
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at frame; on a manifold geometry gauged, and tied if it is shared
            aux: Optional[SharedFrameData] = None,
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # H_R p, a covector at frame
        raise NotImplementedError

    def quadratic(
            self,
            geom:   GeometryOps,
            frame:  Tuple,  # as gradient
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at frame; on a manifold geometry gauged, and tied if it is shared
            aux: Optional[SharedFrameData] = None,
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # ⟨H_R p, p⟩, for gn_quadratic
        raise NotImplementedError


@dc.dataclass(frozen=True)
class IdentityRegularizer(Regularizer):
    """Identity (Tikhonov) regularization ``ρ(X) = ½·strength·‖X‖²`` in the geometry's own tangent metric.

    On the **manifold** this is the Hilbert-Schmidt ridge ``½λ‖X‖²_HS`` -- ``H_R`` is ``λ`` times the lowering map
    ``T -> T*``, whose coordinates on a gauged ``p`` are ``λp`` (a covector's coordinates act on gauged ones), which
    is the **exact** Riemannian Hessian (``∇ρ = X`` is fully tangent, so the
    curvature term vanishes). On **corewise** it is core weight-decay ``½λ Σ‖core_i‖²``, which also makes
    the gauge-singular corewise Gauss-Newton Hessian strictly positive-definite -- a better-conditioned
    Newton system (though CG already converges on the singular ``H`` since the gradient ``g = 𝒥ᵀr`` lies in
    ``range(H)``). ``X_ref = 0``. The ``point_tangent`` = ``v_X`` construction (the attachment point as a
    single gauged tangent term) is in ``docs/contributor/fitting_internals.md`` §"The base point as a tangent"."""
    strength: float                        # λ >= 0  (0 disables the regularizer)

    def value(self, geom, x_cores):   # the types of these four: Regularizer's
        return 0.5 * self.strength * geom.point_norm_sq(x_cores)

    def gradient(self, geom, frame, centers, aux=None):   # T*: λ·v_X, the lowered point (point_tangent is gauged)
        return cw.corewise_scale(geom.point_tangent(frame, centers), self.strength)

    def hessian(self, geom, frame, p, aux=None):   # T*: λ·p, the lowered p (p gauged; aux unused)
        return cw.corewise_scale(p, self.strength)

    def quadratic(self, geom, frame, p, aux=None): # ⟨λ·p, p⟩ = λ‖p‖² (p gauged)
        return self.strength * geom.inner(frame, p, p)


def require_regularizer(
        regularizer:  Regularizer,                                 # what the caller gave as one
        stack_shape:  Annotated[Sequence[int], Spec(value='C')],   # geom.stack_shape(x); must be (): a limitation
        who:          str,                                         # the calling operation, for the message
) -> None:
    """Structural guards of a regularized fit: the regularizer is a :py:class:`Regularizer` (a ``TypeError``), and the
    point has no stack (a ``NotImplementedError``).

    The refusal is a limitation: the terms keep the stack ``C``, one value per element, as the data misfit does.

    Structural (a shape question), so it raises in both safety modes and is jit-safe -- shapes are
    concrete at trace time. Unstacked fits, the overwhelmingly common case, are unaffected."""
    s = match_types(require_regularizer, locals(), who=who)
    if not isinstance(regularizer, Regularizer):
        raise TypeError('%s: regularizer must be a Regularizer (IdentityRegularizer, or a subclass of your own); got a %s'
                        % (who, type(regularizer).__name__))
    if s['C']:
        raise NotImplementedError(
            "%s: a regularizer on a STACKED point (stack C = %r) is not implemented. The data misfit "
            "keeps the stack (one value per element) but the regularization term collapses it, so the "
            "whole-stack total would be added to every element. Fit the stack elements separately, or "
            "drop the regularizer." % (who, s['C']))
