# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Backend geometries on raw data -- the *where you optimize* axis of a fit.

A geometry bundles the chart-level choices an optimizer needs and nothing else: the ``base_point`` at a point
(a frame and the point's centers at it), the Riesz map ``riesz`` (``Pi``), the ``retract``, the coordinate
``inner``, and the optional per-frame ``precompute`` companion. The members that need the point take the centers
beside the frame: the frame alone does not determine the point. The frontend twins are
:py:class:`t3toolbox.manifold.ManifoldGeometry` and ``CorewiseGeometry``, which serve both layers;
these are the check-free versions a raw-``.data`` user calls directly.

**What the members are.** ``base_point(x_cores)`` returns the point as the pair ``(frame, centers)``: the
linearization frame, and the point's centers ``(Vc, Hc)`` there (on the uniform layout the two supercores), from the
same sweep. The centers are not the point as a tangent (read so, ``(frame, centers)`` is ``2d`` times the point; the
point as a tangent is ``point_tangent(frame, centers)``). A corewise geometry's frame is the point itself and its
centers are ``None``. ``riesz(frame, coordinates, aux)`` is the Riesz map ``T* -> T``: the gauged coordinates of the
vector that represents a covector, ``inner(riesz(g), v) = g . v`` for every gauged ``v``. ``point_data(x_cores)`` is
the point as ``fit_variables`` reads it, a corewise frame (on the uniform layout with the geometry's shape and masks), so the
objective at a point with no model never samples the point through a frame of it. ``zero_base_point(frame)`` is the
zero tensor as a base point with ``frame``'s structure, the default reference of the relative stopping tests; the
corewise geometries return ``None`` (the zero cores are a critical point there). ``require_frame_structure``, on the
manifold geometries only, checks a given frame against a point from integers and held masks.

**Parameters are fields, not closures.** Each geometry is a frozen dataclass whose fields *are* its
defining data -- the mode ``shape``, the rank ``masks`` it is fixed at, and the sharing ``groups``. This
matters for more than tidiness: a geometry rides as jax ``aux_data``, so its ``__hash__``/``__eq__`` are
part of the jit compilation cache key. With the parameters sealed in closure cells a rebuilt-but-identical
geometry would always be a *new* key, and every rank-continuation level and every rebuilt model would recompile. Value-based hash/eq over the fields
(:py:class:`~t3toolbox.backend.base.common.ValueHashedFields`) makes the cache key reflect the geometry's
actual identity. Mathematically it is also the more faithful encoding: a uniform manifold *at a given
rank* is a different manifold from one at another rank, so the rank belongs in the object's data.

**The math stays reachable.** Per the backend rule, a method here only binds parameters and names a
role -- every line of actual math is also a standalone function, either in the operation modules
(:py:mod:`~t3toolbox.backend.algebra.tv_operations`, :py:mod:`~t3toolbox.backend.algebra.utv_operations`,
:py:mod:`~t3toolbox.backend.algebra.sharing`) or named in this module
(:py:func:`t3_left_orthogonal_norm_sq`, :py:func:`t3_alias_tied_tucker_factors`).

**Sharing is a field, not a wrapper.** ``groups=()`` is the ordinary geometry; a non-empty partition
restricts every projection to the TIED tangent subspace and keeps the retraction on the shared set
(SF-T3; ``docs/sharing.md``). One class, one code path. Build the canonical partition with
:py:func:`~t3toolbox.backend.algebra.sharing.validate_sharing`, or use the ``from_point`` /
``with_sharing`` constructors here.

**The exact Hessian's members** (``hessian='exact'`` only; a Gauss-Newton fit never calls them).
``curvature_precompute`` builds the per-frame curvature data once per local model -- on the manifold the
lift factors, the point's cores, ``grad f`` as a doubled-rank T3 and its inner-product sweep against the point
(:py:class:`ManifoldCurvatureData`); ``lift`` / ``lift_transpose`` map coordinates to raw core variations
and back (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`); ``tangential_curvature`` is the
``K_{grad f}`` term (:py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian_from_sweep`).
The corewise geometries need neither a lift nor a tangential term. The lift's damping is a solver option
(``curvature_damping``), not a geometry field: ``None`` resolves to :py:data:`DEFAULT_CURVATURE_DAMPING`
here, and a value on a corewise geometry (which has no lift to damp) raises; on the manifold at ``d = 1`` the
curvature data is ``None`` (the curvature term is exactly zero there), so a value is validated (``>= 0``) but
unused. The uniform geometries carry the same members on supercores
(:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors`,
:py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift`,
:py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep`), masking with the frame's
own masks -- shared (``groups``) included, through the uniform tied lift
(:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`).
"""
import dataclasses as dc
from typing import Annotated, Any, Optional, Sequence, Tuple, Union

import numpy as np

from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import _supercore_real_slots, _select_real_slots
from t3toolbox.backend.base.common import readonly_mask_copies
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.algebra import tv_operations as tops
from t3toolbox.backend.algebra import utv_operations as utv_ops
from t3toolbox.backend.algebra import ufv_conversions
from t3toolbox.backend.algebra import fv_operations
from t3toolbox.backend.algebra import ufv_operations
from t3toolbox.backend.algebra import ufv_masking
from t3toolbox.backend.algebra import sharing as sharing_module
from t3toolbox.backend.algebra import t3_linalg
from t3toolbox.backend.algebra import t3_operations
from t3toolbox.backend.algebra import ut3_linalg
from t3toolbox.backend.algebra import ut3_operations
from t3toolbox.backend.algebra import ut3_masking
from t3toolbox.backend.algebra import t3_orthogonalization as ragged_orth
from t3toolbox.backend.algebra import ranks
from t3toolbox.backend.algebra import augmented_frames
from t3toolbox.backend.algebra import uniform_augmented_frames
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
import t3toolbox.backend.base.corewise as cw

__all__ = [
    'GeometryOps',
    'ManifoldGeometryOps',
    'CorewiseGeometryOps',
    'UniformManifoldGeometryOps',
    'UniformCorewiseGeometryOps',
    'UT3ManifoldGeometryOps',
    'UT3CorewiseGeometryOps',
    'ManifoldCurvatureData',
    'DEFAULT_CURVATURE_DAMPING',
    'canonical_groups',
    't3_left_orthogonal_norm_sq',
    't3_alias_tied_tucker_factors',
]


canonical_groups = sharing_module.canonical_groups   # re-exported: the geometry's `groups` field is exactly this

DEFAULT_CURVATURE_DAMPING = 1e-6    # the exact Hessian's lift damping, RELATIVE to ||X||_HS (curvature_damping=None)


# --------------------------------------------------------------------------------------------------
# The math the geometries bind (named, so a raw-.data user can find and reuse it)
# --------------------------------------------------------------------------------------------------
def t3_left_orthogonal_norm_sq(
        x_cores: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            Spec(properties='orthogonal(tt[d-1])')
        ],  # fv_point_cores, or a retracted point
) -> Annotated[NDArray, Spec(shape='C')]:  # ‖X‖²_HS, per element of the stack
    """``‖X‖²_HS = ‖last TT core‖²`` -- exact for a left-orthogonal T3 (the point's cores at a frame or a
    ``t3svd`` retraction output), so no dense tensor and no re-orthogonalization. The left-orthogonal
    precondition is check-free here (backend) and is the caller's responsibility: on a raw point the value
    is simply wrong (measured 3 vs 1400 on a ``randn`` point -- the 2026-08-22 review). Use
    :py:meth:`ManifoldGeometryOps.point_norm_sq` for an arbitrary point; verify a point with
    :py:func:`t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual`.
    (``docs/contributor/fitting_internals.md`` §"The base point as a tangent".)"""
    match_types(t3_left_orthogonal_norm_sq, locals())
    last = x_cores[1][-1]                                    # stack + (rL, n, rR)
    xnp, _, _ = get_backend(False, tree_contains_jax(x_cores))
    return xnp.sum(last * last, axis=(-3, -2, -1))           # per stack element


def t3_alias_tied_tucker_factors(
        tucker_cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack+(n[i], N[i])')],   # tied by value
        groups:        Tuple[Tuple[int, ...], ...],                                                   # canonical partition
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='stack+(n[i], N[i])')]:   # one array object per group
    """Collapse each sharing group's Tucker factors to a **single array object**.

    The corewise additive retraction preserves tying by value (equal inputs plus equal updates give
    equal outputs), but leaves each group member holding its own equal-valued copy. Aliasing them to one
    object makes the tying structural rather than incidental -- so a downstream consumer that checks
    identity, or a `t3svd(sharing=...)`, sees one factor per group as the shared format intends."""
    match_types(t3_alias_tied_tucker_factors, locals())
    out = list(tucker_cores)
    for group in sharing_module.nontrivial_groups(groups):
        for member in group[1:]:
            out[member] = out[group[0]]
    return tuple(out)


# --------------------------------------------------------------------------------------------------
# The exact Hessian's per-frame curvature data (hessian='exact')
# --------------------------------------------------------------------------------------------------
@dc.dataclass(frozen=True, eq=False)   # eq=False -> identity hash/eq: array fields (the LiftFactors precedent)
class ManifoldCurvatureData:
    """The per-frame data of the exact Riemannian Hessian's curvature term on the manifold geometry, built
    by :py:meth:`ManifoldGeometryOps.curvature_precompute` once per local model (beside the sampling sweep) --
    or, with the same fields supercore-valued (``point`` and ``z`` as plain-UT3 ``.data``, masked), by
    :py:meth:`UniformManifoldGeometryOps.curvature_precompute`.

    As a jax pytree every array is a leaf (the treedef's aux is the value-hashed static skeleton), so a new
    frame, a new gradient or a new damping changes leaf values only -- never the compilation key."""
    # The fields hold either layer's data (the point and z a T3's .data, ragged or uniform): no one pattern per field.
    lift_factors:  fv_operations.LiftFactors   # the frame's damped lift factors (fv_lift_factors); eps a leaf
    point:         Tuple                       # the point's cores: fv_point_cores(frame, centers) (uniform: ufv_)
    z:             Tuple                       # grad f as a doubled-rank T3, tv_to_t3 of the Riemannian gradient, on the point's legs
    z_sweep:       Tuple                       # t3_precompute_inner_product_sweep(z, point)
    sigma_min:     NDArray                     # the smallest lift singular value (Tucker, bond; s_g if shared), per C

    @property
    def eps(self) -> Annotated[NDArray, Spec(shape='C')]:  # the absolute lift damping used (a diagnostic; newton_cg's lift_eps)
        return self.lift_factors.eps


def _lift_sigma_min(
        lift_factors: fv_operations.LiftFactors,  # the lift's factors, stack C (tied at a shared point)
) -> Annotated[NDArray, Spec(shape='C')]:          # the smallest singular value the lift inverts
    """The smallest singular value the lift inverts, per frame element: every bond spectrum ``sigma(T_i)``, the
    Tucker spectrum ``sigma(S_i)`` of every mode the lift does not tie, and -- at a shared point -- each
    nontrivial group's spectrum ``s_g`` in place of its modes' own (the tied lift inverts the stacked ``M_g``,
    not a group mode's ``S_i^T``, which can be rank-deficient on a regular shared point)."""
    spectra = list(lift_factors.bond_svals)
    tied = ()
    if lift_factors.shared_data is not None:
        tied = sharing_module.nontrivial_groups(lift_factors.shared_data.groups)
        spectra += list(lift_factors.shared_data.svd_s)
    tied_modes = set(ii for group in tied for ii in group)
    spectra += [s for ii, s in enumerate(lift_factors.tucker_svals) if ii not in tied_modes]
    xnp, _, _ = get_backend(False, tree_contains_jax(spectra))
    sigma_min = xnp.min(spectra[0], axis=-1)
    for s in spectra[1:]:
        sigma_min = xnp.minimum(sigma_min, xnp.min(s, axis=-1))
    return sigma_min


def _manifold_curvature_data(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame', limitations='squashed')
        ],  # tied if shared_data
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        misfit_riemannian_gradient: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # grad f
        curvature_damping:  Annotated[Union[NDArray, float], Spec(shape='() | C')],  # RELATIVE: eps = it * ||X||_HS, >= 0
        shared_data:        Optional[sharing_module.SharedFrameData] = None,   # shared: the frame's companion
) -> ManifoldCurvatureData:
    """:py:meth:`ManifoldGeometryOps.curvature_precompute`'s body, without its ``d = 1`` shortcut (at
    ``d = 1`` the normal space is trivial and the term this data feeds is exactly zero). With ``shared_data``
    the lift is the TIED one (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`) and
    ``misfit_riemannian_gradient`` is the shared (tied) gradient, so ``z`` is the shared ``grad f`` and the normal part
    ``A^T r - grad f`` is the shared manifold's. The frame's boundary legs must have size 1 (the optimizers work
    there; ``ValueError`` otherwise)."""
    match_types(_manifold_curvature_data, locals(), who='ManifoldGeometryOps.curvature_precompute')
    if shared_data is None:
        lift_factors = fv_operations.fv_lift_factors(frame, centers, curvature_damping,
                                                     who='ManifoldGeometryOps.curvature_precompute')
    else:
        lift_factors = sharing_module.fv_tied_lift_factors(frame, centers, curvature_damping, shared_data)
    point = fv_operations.fv_point_cores(frame, centers)
    z = t3_operations.t3_fixed_environment(tops.tv_to_t3(frame, misfit_riemannian_gradient), frame[2][0].shape[-3], frame[3][-1].shape[-1])
    z_sweep = t3_linalg.t3_precompute_inner_product_sweep(z, point)
    return ManifoldCurvatureData(lift_factors, point, z, z_sweep, _lift_sigma_min(lift_factors))


# --------------------------------------------------------------------------------------------------
# Ragged geometries
# --------------------------------------------------------------------------------------------------
_FRAME_NOTE = {'frame': 'The corewise frame is the point: pass geom.base_point(x)[0]; the point of a manifold frame '
                         'with its centers is point_cores(frame, centers).'}      # a frame of another form
_FRAME_DATA_NOTE = {'frame_data': _FRAME_NOTE['frame']}                                 # the same, uniform
_POINT_NOTE = {'x_cores': 'The point of a frame with its centers is point_cores(frame, centers).'}   # a frame given
_PAIR_NOTE = {'x_sc': 'A point here is the bare pair (tucker_supercore, tt_supercore), not a frame or a uniform '
                    'T3\'s whole .data.'}                                           # a frame given


_CLOSE_FIRST = ('The optimizers and the local model work at boundary size 1: close the T3 first with x.squash_tails() (with ones, or with '
                'the vectors that close them) and start from it or from its base point.')


def _require_boundary_legs_of_size_one(
        left:   int,   # the start's left boundary leg
        right:  int,   # its right boundary leg
        who:    str,   # the member, for the message
) -> None:
    """Structural, every mode: the optimizers and the local model take no boundary arguments, and a start that cannot
    be closed silently (a frame, or a uniform point held at its masks) needs boundary legs of size 1."""
    if left > 1 or right > 1:
        raise ValueError('%s has boundary legs of sizes %d and %d. %s' % (who, left, right, _CLOSE_FIRST))


def _require_aux(
        aux:  Optional[sharing_module.SharedFrameData],   # a shared geometry's precompute(frame, centers), or None
        who:  str,                                        # the member, for the message
) -> sharing_module.SharedFrameData:                     # aux
    """Structural: a shared geometry's Riesz map needs its companion, which depends on the point and not only on the
    frame, so the map cannot rebuild it from the frame alone."""
    if aux is None:
        raise ValueError('%s: a shared geometry needs its companion here: pass aux=geom.precompute(frame, centers)'
                         % who)
    return aux


class GeometryOps(ValueHashedFields):
    """A geometry: where a fit is optimized. The base class of the six geometries, and the type of ``geom`` in the
    fitting layer and the optimizers, which use a geometry only through these members. It is not meant for writing a
    geometry of your own.

    ``frame`` and ``centers`` are a base point; ``T`` is the tangent space at ``frame`` and ``T*`` its dual, both as
    coordinates; ``aux`` is ``precompute``'s companion, ``data`` is ``curvature_precompute``'s.

    ================================================================  ====================================================
    Member                                                            What it computes
    ================================================================  ====================================================
    ``base_point(x_cores)``                                           the point as ``(frame, centers)``
    ``point_cores(frame, centers)``                                   the cores of the point
    ``zero_base_point(frame)``                                        the zero tensor there; ``None`` on a corewise one
    ``point_data(x_cores)``                                           the point as ``fit_variables`` reads it
    ``stack_shape(x_cores)``                                          the stack ``C``
    ``inner(frame, a, b)``                                            the inner product of two vectors of ``T``
    ``pair(frame, covector, vector)``                                 a covector of ``T*`` applied to a vector of ``T``
    ``riesz(frame, covector, aux)``                                   the Riesz map ``T* -> T``
    ``retract(frame, centers, p, aux)``                               the point a step ``p`` in ``T`` reaches
    ``point_norm_sq(x_cores)``                                        the squared norm of the point
    ``point_tangent(frame, centers)``                                 the point as a vector of ``T``
    ``precompute(frame, centers)``                                    what ``riesz`` and ``retract`` share at a frame
    ``curvature_precompute(frame, centers, grad, aux, damping)``      what the three members below share at a frame
    ``lift(frame, p, data)``                                          ``T`` to directions of the point's cores
    ``lift_transpose(frame, y, data)``                                the transpose of ``lift``
    ``tangential_curvature(frame, y, data)``                          the curvature term of the gradient, or ``None``
    ``with_sharing(sharing, shape)``                                  this geometry with tied Tucker factors
    ================================================================  ====================================================

    ``x_cores`` is a point: its cores, or for the two geometries whose points carry their masks, ``(cores, masks)``. The module docstring says more of each member. A manifold geometry
    also has ``require_frame_structure(x_cores, frame)``."""

    def _who(self, member: str) -> str:  # for messages: shared members are called by the name of the user's class
        return '%s.%s' % (type(self).__name__, member)


@dc.dataclass(frozen=True, eq=False)   # eq=False + ValueHashedFields: value hash/eq, see the module docstring
class ManifoldGeometryOps(GeometryOps):
    """The fixed-rank T3 manifold geometry on raw ``(tucker_cores, tt_cores)`` data -- the check-free twin
    of :py:data:`t3toolbox.manifold.MANIFOLD`.

    ``base_point`` is the orthonormal frame (swept left-then-right) with the point's centers, ``riesz`` the Riesz map
    ``Pi`` (the orthogonal projection onto the gauged coordinates), ``retract`` the implicit truncated T3-SVD
    retraction, and ``inner`` the ragged coordinate dot
    (equal to Hilbert-Schmidt on an orthonormal, gauged frame). With a non-empty ``groups`` this is the SF-T3
    geometry: ``precompute`` derives the per-frame companion
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_shared_frame_data`, built once per local model),
    ``riesz`` composes the gauge projection with the tied post-pass, and ``retract`` builds the tied
    doubled-rank embedding and truncates with the grouped ``t3svd``. ``inner`` / ``point_norm_sq`` /
    ``point_tangent`` are unaffected by tying (the tied subspace is linear, so the restriction of the
    metric is itself, and the base-point tangent has zero Tucker coordinates, hence is trivially tied)."""

    groups: Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    def with_sharing(
            self,
            sharing:  Optional[Annotated[Sequence, Spec(len='d')]],   # a hashable group label per mode; None = unshared
            shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
    ) -> 'ManifoldGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        match_types(ManifoldGeometryOps.with_sharing, locals())
        return dc.replace(self, groups=canonical_groups(sharing, shape))

    def base_point(
            self,
            x_cores: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
                ],
                Spec(limitations='squashed')
            ],
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, squashed')
        ],  # tied if x_cores is
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
    ]:  # the frame's ranks: ranks.compute_orthogonal_representation_ranks
        """The point ``x_cores`` as a frame and its centers: the linearization frame, and the centers ``(Vc, Hc)``
        computed by the same sweep
        (:py:func:`~t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations`). At every site the center
        in the frame's hole is the point itself
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual`), so read as a tangent,
        ``(frame, centers)`` is ``2d`` times the point, not the point: the point as a tangent is
        :py:meth:`point_tangent`. The members that need the point take these centers beside the frame:
        :py:meth:`point_cores`, :py:meth:`precompute`, :py:meth:`retract`, :py:meth:`point_tangent` and
        :py:meth:`curvature_precompute`. A frame in place of ``x_cores`` raises (structural): the point of a frame is
        :py:meth:`point_cores`."""
        match_types(ManifoldGeometryOps.base_point, locals(),
                    notes=_POINT_NOTE if len(x_cores) != 2 else {'x_cores': _CLOSE_FIRST})
        frame, centers = t3_orthogonal_representations(x_cores)
        return frame, centers

    def stack_shape(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The point's frame stack ``C``. Which axes are the stack is a layout question, so it belongs
        to the geometry rather than to the caller (as :py:meth:`point_cores` does)."""
        s = match_types(ManifoldGeometryOps.stack_shape, locals())
        return s['C']

    def point_cores(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            centers: Tuple[
                Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],
    ) -> Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(rG[i], nD[i], rG[i+1])')],
        ],
        Spec(properties='orthogonal(tt[d-1]) if frame is orthonormal frame')
    ]:  # rG[i] = rL[i] for i < d, rG[d] = rR[d]
        """The point's cores ``(D, (L[0], ..., L[d-2], Hc[d-1]))``
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`). What a base point *is* belongs to the
        geometry, so consumers (the regularizer, diagnostics) ask for the point rather than indexing the tuples. A
        frame of another form (a corewise point) raises (structural)."""
        match_types(ManifoldGeometryOps.point_cores, locals(), notes=_FRAME_NOTE)
        return fv_operations.fv_point_cores(frame, centers)

    def precompute(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],  # if self.groups: orthonormal and tied
            centers: Tuple[
                Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],
    ) -> Optional[sharing_module.SharedFrameData]:   # the per-frame companion; None when there is none
        """The per-frame companion ``riesz`` / ``retract`` reuse -- the SF-T3 shared-frame data when
        tied (it depends on the point, not only on the frame), ``None`` otherwise. Computed ONCE per local model
        (the ``sweep`` pattern) rather than once per matvec; see ``docs/contributor/precompute_and_caching.md``."""
        match_types(ManifoldGeometryOps.precompute, locals())
        if not self.groups:
            return None
        return sharing_module.fv_shared_frame_data(frame, centers, self.groups)

    def riesz(
            self,
            frame: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
                ],
                Spec(properties='orthonormal frame', limitations='squashed')
            ],  # tied if self.groups
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a covector
            aux: Optional[sharing_module.SharedFrameData] = None,   # this frame's precompute companion
    ) -> Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        Spec(properties='gauged')
    ]:  # tied if self.groups
        """The Riesz map ``T* -> T``: the vector that represents the covector with these coordinates, its gauged
        coordinates ``Pi gamma`` (``Pi`` the orthogonal projection onto the gauged coordinates; onto the tied ones
        when shared). ``aux`` is this frame's :py:meth:`precompute` companion, which a shared geometry needs (a
        ``ValueError`` without it)."""
        match_types(ManifoldGeometryOps.riesz, locals())
        if not self.groups:
            return tops.tv_orthogonal_gauge_projection(frame, coordinates)
        return tops.tv_orthogonal_gauge_projection(
            frame, coordinates, shared_data=_require_aux(aux, 'ManifoldGeometryOps.riesz'))

    def retract(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],  # if self.groups: orthonormal and tied
            centers: Tuple[
                Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector
            aux: Optional[sharing_module.SharedFrameData] = None,   # this frame's precompute companion
    ) -> Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')],
        ],
        Spec(properties='orthogonal(tt[d-1])')
    ]:  # m[i] <= nD[i]; q[i] <= rL[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]; tied if self.groups
        """The manifold retraction of the point ``(frame, centers)`` along ``coordinates``: shift the doubled-rank
        embedding and truncate back to the frame ranks (the grouped ``t3svd`` when shared). ``aux`` is this frame's
        :py:meth:`precompute` companion; ``None`` recomputes it."""
        match_types(ManifoldGeometryOps.retract, locals())
        if not self.groups:
            return tops.tv_retract(frame, centers, coordinates)
        return tops.tv_retract(
            frame, centers, coordinates, shared_data=aux if aux is not None else self.precompute(frame, centers))

    def inner(
            self,
            frame: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
                ],
                Spec(properties='orthonormal frame')
            ],
            a: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # gauged
            b: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # gauged
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The metric of the tangent space at ``frame``, the Hilbert-Schmidt inner product of two tangent vectors: the dot
        product of their coordinates, on an orthonormal frame, both gauged, **per-element over the leading stacks** (``K+C``) -- shape = stack, a 0-d scalar unstacked,
        matching the uniform twin and the frontend ``MANIFOLD.inner``. The ragged coordinates carry their own
        structure, so the frame is not read here; the uniform twin reads its masks."""
        s = match_types(ManifoldGeometryOps.inner, locals())
        return cw.corewise_stack_dot(a, b, len(s['K']) + len(s['C']))

    def pair(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            covector: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],
            vector: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # gauged
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """A covector applied to a vector at ``frame``, per element of ``K + C``. A derivative with respect to coordinates is such a covector.
        It needs no metric: only that ``vector`` is gauged, or that ``covector`` vanishes on the gauge directions."""
        s = match_types(ManifoldGeometryOps.pair, locals())
        return cw.corewise_stack_dot(covector, vector, len(s['K']) + len(s['C']))

    def point_norm_sq(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """``‖X‖²_HS`` -- the regularizer's objective term; **per-element over the stack ``C``**
        (shape = ``C``, a 0-d scalar unstacked). Exact for ANY point: left-orthogonalizes first
        (Tucker down-orth + one left TT sweep, no ``W`` factor -- negligible beside the misfit evaluation it
        always sits next to), then reads ``‖last TT core‖²``. The uniform twin does the same. The check-free
        fast path for a point known to be left-orthogonal is :py:func:`t3_left_orthogonal_norm_sq`."""
        match_types(ManifoldGeometryOps.point_norm_sq, locals())
        tucker, tt = x_cores
        return t3_left_orthogonal_norm_sq(
            ragged_orth.t3_left_orthogonalize((tucker, tt)))       # the norm of the tensor, open legs included

    def point_tangent(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            centers: Tuple[
                Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],
    ) -> Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', space='X', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     space='X', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        Spec(properties='gauged')
    ]:  # zero, except Hc[d-1] in the last of the TT coordinates
        """The point as a gauged tangent ``v_X`` at its frame -- the regularizer's gradient direction
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`). A frame of another form raises
        (structural)."""
        match_types(ManifoldGeometryOps.point_tangent, locals(), notes=_FRAME_NOTE)
        return fv_operations.fv_point_coordinates(centers)

    def point_data(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ]:  # (B, G): the point as fit_variables reads it, a ragged corewise frame
        """The point as ``fit_variables`` reads it, a corewise frame: on the ragged layout the cores themselves. The
        optimizers sample a point with no local model through it (``backend.optimization.fitting.point_objective``)."""
        match_types(ManifoldGeometryOps.point_data, locals())
        return x_cores

    def zero_base_point(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='(rR[i], nD[i], rR[i+1])')],
            ],  # the STRUCTURE to copy; no stack: a limitation
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='(nD[i], N[i])')],
                Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='(rL[i], nU[i], rR[i+1])')],
                Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='(rL[i], nD[i], rL[i+1])')],
                Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],  # tied if self.groups
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='(rL[i], nD[i], rR[i+1])')],
        ],
    ]:  # the canonical orthonormal frame at the zero tensor, and its centers there: zeros
        """The zero tensor as a base point with ``frame``'s ranks: the canonical frame there and zero centers --
        where the default Newton reference ``‖g(0)‖`` is evaluated (``newton_cg(g0_reference='zero')``). One seeded
        Haar Tucker factor per sharing group: :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_zero_point_frame`."""
        match_types(ManifoldGeometryOps.zero_base_point, locals())
        frame0 = fv_operations.fv_zero_point_frame(frame, self.groups)
        return frame0, augmented_frames.fv_augmented_centers(None, frame0)

    def require_frame_structure(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point
            frame: Tuple,  # a candidate frame of x_cores: what this member checks, by hand, with its own words
    ) -> None:  # raises ValueError unless frame has the structure of this geometry's frame at x_cores
        """Check ``frame``'s core shapes against the stores of ``x_cores``'s ranks (integers only; never orthogonalizes)."""
        match_types(ManifoldGeometryOps.require_frame_structure, locals())
        if len(frame) == 4:                                                  # the given frame's own legs
            _require_boundary_legs_of_size_one(int(frame[2][0].shape[-3]), int(frame[3][-1].shape[-1]),
                                               'a given start frame')
        tucker = tuple(int(B.shape[-2]) for B in x_cores[0])
        tt = (int(x_cores[1][0].shape[-3]),) + tuple(int(G.shape[-1]) for G in x_cores[1])
        shape = tuple(int(B.shape[-1]) for B in x_cores[0])
        stores = ranks.compute_orthogonal_representation_ranks(shape, tucker, tt)
        expected = augmented_frames._frame_core_shapes(shape, *stores, self.stack_shape(x_cores))
        if len(frame) != 4:
            raise ValueError('start frame: expected (down, up, left, right), got %d parts' % len(frame))
        for store, cores, shapes in zip(('down', 'up', 'left', 'right'), frame, expected):
            got = tuple(tuple(c.shape) for c in cores)
            if got != tuple(shapes):
                raise ValueError('start frame: the %s cores have shapes %r; the frame of this point (shape %r, Tucker '
                                 'ranks %r, TT ranks %r) has %r. Pass a frame of this point, e.g. the geometry\'s '
                                 'base_point(x) or its aligned augmented frame' % (store, got, shape, tucker, tt,
                                                                                tuple(shapes)))

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------
    def curvature_precompute(
            self,
            frame: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
                ],
                Spec(properties='orthonormal frame')
            ],  # tied if self.groups; if d > 1, squashed: a limitation
            centers: Tuple[
                Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],
            misfit_riemannian_gradient: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
            ],  # T: riesz of the misfit's derivative J^T omega^2 r
            aux:                Optional[sharing_module.SharedFrameData],   # self.precompute(frame, centers)
            curvature_damping:  Optional[Annotated[Union[NDArray, float], Spec(shape='() | C')]],  # RELATIVE to ||X||_HS; None: default
    ) -> Optional[ManifoldCurvatureData]:  # None iff the curvature term vanishes here (d = 1)
        """The per-frame curvature data of the exact Riemannian Hessian
        ``H p = J^T omega^2 J p + L^T (K_{A^T omega^2 r} - K_{grad f}) L p`` (``T -> T*``) at the point
        ``(frame, centers)``: the lift ``L``'s damped factors at ``eps = curvature_damping * ||X||_HS``
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors`), the point's cores, the misfit gradient as
        a doubled-rank T3 ``z`` and its inner-product sweep against the point (the tangential term ``K_{grad f}``),
        and the smallest lift singular value (a diagnostic).

        ``None`` at ``d = 1``: there every slot is at maximal rank, the representable set is open in ``R^N``
        (flat), and the curvature term is exactly zero, so the work is skipped -- a cost shortcut; the formula
        needs no special case and gives zero there numerically.

        **Shared** (``groups``): the shared set is parametrized as ``Phi(T theta_sh)``, ``T`` copying each
        group's factor, so its Hessian is the same formula through the TIED lift -- one factor direction per
        group, ``Bdot_g = M_g^{+eps} [V_i1; ...]`` against ``aux``'s stacked-``S`` SVD
        (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`), its adjoint summing the group's copies --
        with ``misfit_riemannian_gradient`` the TIED gradient (what :py:meth:`riesz` with ``aux`` returns), so the
        normal part is the shared manifold's. The smallest lift
        singular value then reads each group's spectrum ``s_g`` in place of its modes' own. A zero-padded
        restart's new ``s_g`` levels filter to exactly 0, so the gated tied channel gets no curvature."""
        match_types(ManifoldGeometryOps.curvature_precompute, locals())
        cd = DEFAULT_CURVATURE_DAMPING if curvature_damping is None else curvature_damping
        if not np.all(np.asarray(cd) >= 0.0):
            raise ValueError('curvature_damping must be >= 0 (it is relative to ||X||_HS); got %r'
                             % (curvature_damping,))
        if len(frame[0]) == 1:
            return None
        if not self.groups:
            return _manifold_curvature_data(frame, centers, misfit_riemannian_gradient, cd)
        return _manifold_curvature_data(frame, centers, misfit_riemannian_gradient, cd,
                                        shared_data=aux if aux is not None else self.precompute(frame, centers))

    def lift(
            self,
            frame: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
                ],
                Spec(limitations='orthonormal frame')
            ],
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='Bdot', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='Gdot', space='X', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
    ]:  # rG[i] = rL[i] for i < d, rG[d] = rR[d]
        """Gauged (or not) coordinates -> raw core variations of the point's cores ``(D, G)``, ``theta_hat``, the lift
        of ``v`` (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`; tied -- one factor direction per
        sharing group -- on a shared geometry); stack ``K + C``."""
        match_types(ManifoldGeometryOps.lift, locals())
        return tops.tv_corewise_lift(frame, coordinates, curvature_data.lift_factors)

    def lift_transpose(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            core_directions: Tuple[
                Annotated[Sequence[NDArray], Spec(name='dB', space='X*', len='d', elm_shape='K+C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='dG', space='X*', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
            ],  # a covector of the core space, at the point's cores; rG[i] = rL[i] for i < d, rG[d] = rR[d]
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='ungauged V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='ungauged H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:
        """A covector of the core space -> UNGAUGED coordinates, ``L^T y`` (the exact adjoint of :py:meth:`lift`)."""
        match_types(ManifoldGeometryOps.lift_transpose, locals())
        return tops.tv_corewise_lift_transpose(frame, core_directions, curvature_data.lift_factors)

    def tangential_curvature(
            self,
            frame: Annotated[
                Tuple[
                    Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                    Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                    Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
                ],
                Spec(properties='orthonormal frame')
            ],
            core_directions: Tuple[
                Annotated[Sequence[NDArray], Spec(name='dB', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='dG', space='X', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
            ],  # raw core variations of the point's cores; rG[i] = rL[i] for i < d, rG[d] = rR[d]
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(space='X*', len='d', elm_shape='K+C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(space='X*', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
    ]:  # K_{grad f} theta_hat: a covector of the core space
        """``K_{grad f} theta_hat``: the core-coordinate Hessian of ``theta -> <grad f, Phi(theta)>`` along the
        directions, at the point the curvature data holds -- the term that turns the ambient curvature into its normal
        part (:py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian_from_sweep`).

        This is where the exact Hessian uses the metric: ``grad f``, in the curvature data, is the Riesz image of the
        gradient covector at an orthonormal frame, with its own centers. On another frame the values are wrong with no error."""
        match_types(ManifoldGeometryOps.tangential_curvature, locals())
        return t3_linalg.t3_inner_product_corewise_hessian_from_sweep(
            curvature_data.z, curvature_data.point, core_directions, curvature_data.z_sweep)


@dc.dataclass(frozen=True, eq=False)
class CorewiseGeometryOps(GeometryOps):
    """The core-parameter Euclidean geometry on raw ``(tucker_cores, tt_cores)`` data -- the check-free
    twin of :py:data:`t3toolbox.manifold.COREWISE`.

    **The frame is the point** ``(B, G)`` itself (graded messages, P16): the engine reads a pair of core tuples as a
    corewise call, with one basis on each edge and each sweep run once
    (:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_form`). There is no gauge, and the retraction is additive
    (``cores += coordinates``). With a non-empty ``groups`` the Riesz map is the per-group arithmetic mean (the
    corewise coordinates are raw factor copies, so that IS the orthogonal projection onto the tied subspace) and the
    additive retraction preserves tying exactly, so ``retract`` only mean-ties its input first -- a bitwise no-op on
    already-tied input.

    Secondary to the manifold geometry: its Gauss-Newton Hessian is gauge-singular, which first-order and
    quasi-Newton methods tolerate but Newton must truncate around."""

    groups: Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    def with_sharing(
            self,
            sharing:  Optional[Annotated[Sequence, Spec(len='d')]],   # a hashable group label per mode; None = unshared
            shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
    ) -> 'CorewiseGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        match_types(CorewiseGeometryOps.with_sharing, locals())
        return dc.replace(self, groups=canonical_groups(sharing, shape))

    def base_point(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Tuple[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # (B, G): the point itself, its cores as two tuples
        None,  # centers: a corewise frame has none
    ]:
        """The point as a corewise frame: the point ``(B, G)`` itself, as two tuples of cores; no centers."""
        match_types(CorewiseGeometryOps.base_point, locals())
        tucker_cores, tt_cores = x_cores
        return (tuple(tucker_cores), tuple(tt_cores)), None

    def stack_shape(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The point's frame stack ``C``. Which axes are the stack is a layout question, so it belongs
        to the geometry rather than to the caller (as :py:meth:`point_cores` does)."""
        s = match_types(CorewiseGeometryOps.stack_shape, locals())
        return s['C']

    def point_cores(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            centers: None,  # a corewise frame has none
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ]:  # the frame itself
        """The point ``X = (B, G)``: the frame itself (see :py:meth:`ManifoldGeometryOps.point_cores`); ``centers``
        is ``None`` here. Any other form raises (structural), the old four-store frame ``(B, G, G, G)`` above all,
        which would give ``G`` three times. ``point_tangent`` and ``retract`` read the frame through this member."""
        match_types(CorewiseGeometryOps.point_cores, locals(), notes=_FRAME_NOTE)
        return frame

    def precompute(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            centers: None,  # a corewise frame has none
    ) -> None:
        """No per-frame companion on this geometry -- the tied mean needs only the static partition."""
        match_types(CorewiseGeometryOps.precompute, locals(), notes=_FRAME_NOTE)
        return None

    def riesz(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X*', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X*', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],  # a covector of the core space
            aux: None = None,  # this geometry has no companion
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]:  # the same object unshared; the per-group mean when tied
        """The Riesz map: the identity (Euclidean core space), or the per-group mean when tied."""
        match_types(CorewiseGeometryOps.riesz, locals(), notes=_FRAME_NOTE)
        if not self.groups:
            return coordinates
        return sharing_module.fv_share_tucker_coordinates_corewise(coordinates, self.groups)

    def retract(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G); tied if self.groups
            centers: None,  # a corewise frame has none
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],  # a vector of the core space
            aux: None = None,  # this geometry has no companion
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]:  # (B, G) + coordinates
        """The additive retraction ``(B, G) += coordinates`` (mean-tied first when shared, which keeps
        tied-in giving tied-out; the group's factors come back as one aliased array)."""
        match_types(CorewiseGeometryOps.retract, locals(), notes=_FRAME_NOTE)
        new = cw.corewise_map(lambda a, b: a + b,       # C and K+C: the point repeated over K
                              self.point_cores(frame, centers), self.riesz(frame, coordinates))
        if not self.groups:
            return new
        return (t3_alias_tied_tucker_factors(new[0], self.groups), new[1])

    def inner(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            a: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
            b: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The Euclidean coordinate ``<.,.>`` on variations of the point ``frame``, per element over the leading
        stacks (shape = stack, a 0-d scalar unstacked), matching the uniform twin; the point is not read here."""
        s = match_types(CorewiseGeometryOps.inner, locals())
        return cw.corewise_stack_dot(a, b, len(s['K']) + len(s['C']))

    def pair(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            covector: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X*', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X*', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
            vector: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """A covector applied to a vector at ``frame``, per element of ``K + C``. It needs no metric; in the core space it is the same sum
        as :py:meth:`inner`."""
        s = match_types(CorewiseGeometryOps.pair, locals())
        return cw.corewise_stack_dot(covector, vector, len(s['K']) + len(s['C']))

    def point_norm_sq(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """``Σ‖core_i‖²`` -- weight decay on the raw cores, **per-element over the stack ``C``**
        (shape = ``C``, a 0-d scalar unstacked)."""
        s = match_types(CorewiseGeometryOps.point_norm_sq, locals())
        return cw.corewise_stack_dot(x_cores, x_cores, len(s['C']))

    def point_tangent(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            centers: None,  # a corewise frame has none
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='tucker_cores', space='X', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='tt_cores',     space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ]:  # the cores as a vector of the core space
        """The cores ``(B, G)`` as a tangent (``X_ref = 0``)."""
        match_types(CorewiseGeometryOps.point_tangent, locals(), notes=_FRAME_NOTE)
        return self.point_cores(frame, centers)

    def point_data(
            self,
            x_cores: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ]:  # (B, G): the point as fit_variables reads it, base_point(x_cores)[0]
        """The point as ``fit_variables`` reads it, a corewise frame: the cores themselves, which is :py:meth:`base_point`'s
        frame here (see :py:meth:`ManifoldGeometryOps.point_data`)."""
        match_types(CorewiseGeometryOps.point_data, locals())
        return x_cores

    def zero_base_point(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
    ) -> None:
        """``None``: this geometry has no zero-point reference. The objective is multilinear in the cores,
        so the zero cores are a critical point of every corewise objective and the gradient there is exactly
        zero -- the default Newton reference on a corewise geometry is therefore the warm start."""
        match_types(CorewiseGeometryOps.zero_base_point, locals(), notes=_FRAME_NOTE)
        return None

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------
    def curvature_precompute(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            centers: None,  # a corewise frame has none
            misfit_riemannian_gradient: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # unused here: the corewise exact Hessian has no tangential term
            aux:                None,              # this geometry has no companion
            curvature_damping:  Optional[float],   # must be None: there is no lift to damp
    ) -> Tuple[()]:
        """``()``: the corewise exact Hessian is ``J^T omega^2 J + K_{A^T omega^2 r}`` (the full Hessian of
        ``f o Phi``), with no lift and no tangential term, so there is no per-frame data -- and nothing for a
        ``curvature_damping`` to damp (a non-``None`` value raises, rather than being silently ignored)."""
        match_types(CorewiseGeometryOps.curvature_precompute, locals(), notes=_FRAME_NOTE)
        if curvature_damping is not None:
            raise ValueError("curvature_damping has no effect on a corewise geometry (there is no lift to damp)")
        return ()

    def lift(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            coordinates: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]:  # the same object
        """The identity: the corewise coordinates ARE raw core variations."""
        match_types(CorewiseGeometryOps.lift, locals(), notes=_FRAME_NOTE)
        return coordinates

    def lift_transpose(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            core_directions: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X*', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X*', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> Tuple[
        Annotated[Sequence[NDArray], Spec(name='B_dot', space='X*', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Sequence[NDArray], Spec(name='G_dot', space='X*', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]:  # the same object
        """The identity (see :py:meth:`lift`)."""
        match_types(CorewiseGeometryOps.lift_transpose, locals(), notes=_FRAME_NOTE)
        return core_directions

    def tangential_curvature(
            self,
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],  # the point (B, G)
            core_directions: Tuple[
                Annotated[Sequence[NDArray], Spec(name='B_dot', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> None:
        """``None``: no tangential term (the corewise Hessian is the plain Hessian of ``f o Phi``)."""
        match_types(CorewiseGeometryOps.tangential_curvature, locals(), notes=_FRAME_NOTE)
        return None


# --------------------------------------------------------------------------------------------------
# Uniform geometries -- the same two, at a FIXED rank whose masks are part of the geometry's data
# --------------------------------------------------------------------------------------------------
def _coordinate_masks_for(
        coordinate_masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],  # the held (gauge-shifted) coordinate masks
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # a coordinate (or core) pair
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+K+C+(nD,)', value='mnD')],
    Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+K+C+(nU,)', value='mnU')],
    Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+K+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
]:  # broadcast (constant) over K; themselves when K = ()
    """The held coordinate masks for a pair that may carry a tangent stack ``K`` ahead of the frame stack
    ``C`` (a stack of trial tangents in the exact Hessian's matvecs). Host numpy: static structure."""
    match_types(_coordinate_masks_for, locals())
    frame_stack = coordinate_masks[0].shape[1:-1]
    stack = coordinates[0].shape[1:-2]
    if tuple(stack) == tuple(frame_stack):
        return coordinate_masks
    return ufv_masking._masks_over_stack(coordinate_masks, frame_stack, stack)


def _uniform_lift_sigma_min(
        lift_factors: fv_operations.LiftFactors,  # supercore-valued (ufv_[tied_]lift_factors), stack C
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],  # the frame's
) -> Annotated[NDArray, Spec(shape='C')]:  # the smallest REAL singular value the lift inverts
    """The uniform twin of :py:func:`_lift_sigma_min`: the minimum over every REAL singular value of the
    Tucker factors ``S_i^T`` of the modes the lift does not tie, the bond factors ``T_i`` and -- at a shared point --
    each nontrivial group's spectrum ``s_g`` in place of its modes' own, per frame element. A padded slot's (or
    padded level's) singular value is 0 or roundoff by construction and must not count, or every point of a
    varying-rank stack would report 0: the real count of each spectrum is ``min`` of its matrix's real dimensions,
    read off the host masks (``min(sum_i nU_i, nD)`` for a group's stacked ``M_g``)."""
    match_types(_uniform_lift_sigma_min, locals())
    down, up, left, right = frame_masks
    mnp = mask_numpy(frame_masks)
    q_tucker = mnp.minimum(up.sum(axis=-1), down.sum(axis=-1))                     # (d,)+C
    q_bond = mnp.minimum(left[1:-1].sum(axis=-1), right[1:-1].sum(axis=-1))        # (d-1,)+C
    xnp, _, _ = get_backend(True, tree_contains_jax(lift_factors.tucker_svals))
    groups = () if lift_factors.shared_data is None else \
        sharing_module.nontrivial_groups(lift_factors.shared_data.groups)
    for group in groups:                                     # a tied mode's own S_i^T is never inverted
        for i in group:
            q_tucker = with_entry(q_tucker, i, 0)
    spectra = [(lift_factors.tucker_svals, q_tucker)]
    if q_bond.shape[0] > 0:
        spectra.append((lift_factors.bond_svals, q_bond))
    for gi, group in enumerate(groups):                      # s_g, one "slot": (1,)+C+(q,)
        s_g = lift_factors.shared_data.svd_s[gi]
        real, _ = ufv_operations._real_group_levels(frame_masks, group, s_g.shape[-1])
        spectra.append((s_g[None], real.sum(axis=-1)[None]))
    sigma_min = None
    for s, q in spectra:
        real = np.arange(s.shape[-1]) < q[..., None]                                       # (slots,)+C+(k,)
        s_min = xnp.min(xnp.min(xnp.where(real, s, xnp.inf), axis=-1), axis=0)             # over values, slots
        sigma_min = s_min if sigma_min is None else xnp.minimum(sigma_min, s_min)
    return sigma_min


def _uniform_manifold_curvature_data(
        frame_data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame', limitations='squashed')
        ],  # tied if shared_data
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        misfit_riemannian_gradient: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # grad f
        curvature_damping:  Annotated[Union[NDArray, float], Spec(shape='() | C')],  # RELATIVE: eps = it * ||X||_HS, >= 0
        shared_data:        Optional[sharing_module.SharedFrameData] = None,   # shared: the frame's uniform companion
) -> ManifoldCurvatureData:
    """:py:meth:`UniformManifoldGeometryOps.curvature_precompute`'s body (no ``d = 1`` shortcut): the uniform
    lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors`; with ``shared_data`` the TIED ones,
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`, and ``misfit_riemannian_gradient``
    the tied gradient),
    the point's cores (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`, the layout of the lift's
    output), ``grad f`` as a doubled-rank uniform T3 ``z`` and its inner-product sweep against the point (both masked here, once),
    and the real-slot ``sigma_min``. The fields are the ragged :py:class:`ManifoldCurvatureData`'s, supercore-valued;
    ``point`` and ``z`` are plain-UT3 ``.data`` (their masks ride as static structure under jax). The frame's
    boundary legs must have size 1, as for the ragged twin."""
    match_types(_uniform_manifold_curvature_data, locals(), who='UniformManifoldGeometryOps.curvature_precompute')
    if shared_data is None:
        lift_factors = ufv_operations.ufv_lift_factors(frame_data[:4], centers, frame_data[4], frame_data[5], curvature_damping,
                                                       who='UniformManifoldGeometryOps.curvature_precompute')
    else:
        lift_factors = ufv_operations.ufv_tied_lift_factors(frame_data[:4], centers, frame_data[4], frame_data[5], curvature_damping, shared_data)
    shape, frame_masks = frame_data[4:]
    gradient = ufv_masking.ufv_apply_coordinates_masks(tuple(misfit_riemannian_gradient), shape, ufv_masking.ufv_coordinate_masks(frame_masks))
    rL = frame_data[2].shape[-1]
    z_masks = ut3_masking.ut3_fixed_environment_masks(utv_ops.utv_to_ut3_masks(frame_masks), rL)      # on the point's legs, which ones close
    z = ut3_operations.ut3_fixed_environment(utv_ops.utv_to_ut3(frame_data[:4], gradient), rL)
    z = (*ut3_masking.ut3_apply_masks(z, shape, z_masks), shape, z_masks)
    point_masks = ufv_masking.ufv_point_cores_masks(frame_masks)
    point = ut3_masking.ut3_apply_masks(ufv_operations.ufv_point_cores(frame_data[:4], centers), shape, point_masks)
    point = (*point, shape, point_masks)
    z_sweep = ut3_linalg.ut3_precompute_inner_product_sweep(z[:2], point[:2], shape)
    return ManifoldCurvatureData(lift_factors, point, z, z_sweep,
                                 _uniform_lift_sigma_min(lift_factors, frame_data[5]))


class _UniformManifoldMembers(GeometryOps):
    """What a uniform manifold geometry does with a frame, whose masks come with it: the same for a geometry that holds the masks of its points
    (:py:class:`UniformManifoldGeometryOps`) and for one whose points carry them (:py:class:`UT3ManifoldGeometryOps`)."""
    shape:   Tuple[int, ...]
    groups:  Tuple[Tuple[int, ...], ...]

    def with_sharing(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]],  # a hashable group label per mode; None = unshared
    ) -> '_UniformManifoldMembers':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        match_types(_UniformManifoldMembers.with_sharing, locals(), who=self._who('with_sharing'))
        return dc.replace(self, groups=canonical_groups(sharing, self.shape))

    def point_cores(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
    ]:  # orthogonal(tt[d-1]) at an orthonormal frame; rG[i] = rL[i] for i < d, rG[d] = rR[d]
        """The point's cores as a bare supercore pair
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`). A frame of another form raises
        (structural)."""
        match_types(_UniformManifoldMembers.point_cores, locals(), who=self._who('point_cores'), notes=_FRAME_DATA_NOTE)
        return ufv_operations.ufv_point_cores(frame_data[:4], centers)

    def precompute(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],  # if self.groups: orthonormal and tied
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
    ) -> Optional[sharing_module.SharedFrameData]:   # the per-frame companion; None when there is none
        """The per-frame SF-T3 companion when tied, ``None`` otherwise (see
        :py:meth:`ManifoldGeometryOps.precompute`)."""
        match_types(_UniformManifoldMembers.precompute, locals(), who=self._who('precompute'))
        if not self.groups:
            return None
        return sharing_module.ufv_shared_frame_data(frame_data[:4], centers, frame_data[4], frame_data[5], self.groups)

    def riesz(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(properties='orthonormal frame', limitations='squashed')
            ],  # tied if self.groups
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # a covector
            aux: Optional[sharing_module.SharedFrameData] = None,   # this frame's precompute companion
    ) -> Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='gauged V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='gauged H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='gauged')
    ]:  # tied if self.groups
        """The Riesz map ``Pi`` (see :py:meth:`ManifoldGeometryOps.riesz`; the tied post-pass when shared, which
        needs ``aux``, this frame's :py:meth:`precompute` companion); bare pair in and out, read through the frame's
        masks."""
        match_types(_UniformManifoldMembers.riesz, locals(), who=self._who('riesz'))
        if not self.groups:
            return utv_ops.utv_orthogonal_gauge_projection(frame_data[:4], var_sc, frame_data[4], frame_data[5])
        return utv_ops.utv_orthogonal_gauge_projection(
            frame_data[:4], var_sc, frame_data[4], frame_data[5], shared_data=_require_aux(aux, self._who('riesz')))

    def inner(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(properties='orthonormal frame')
            ],
            a_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # gauged
            b_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # gauged
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The metric of the tangent space at ``frame_data``, as the ragged twin: the MASKED dot product, over bare coordinate pairs read
        through the frame's coordinate masks (padding is never summed); **per-element over the leading stacks**
        (``K + C``), as the ragged twin."""
        s = match_types(_UniformManifoldMembers.inner, locals(), who=self._who('inner'))
        masks = _coordinate_masks_for(ufv_masking.ufv_coordinate_masks(frame_data[5]), a_sc)
        return utv_ops.utv_corewise_inner(a_sc, b_sc, self.shape, masks, len(s['K']) + len(s['C']))

    def pair(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            covector: Tuple[
                Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            vector: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # gauged
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """A covector applied to a vector at ``frame_data``, per element of ``K + C``. A derivative with respect to coordinates is such a covector.
        It needs no metric: only that ``vector`` is gauged, or that ``covector`` vanishes on the gauge directions."""
        s = match_types(_UniformManifoldMembers.pair, locals(), who=self._who('pair'))
        masks = _coordinate_masks_for(ufv_masking.ufv_coordinate_masks(frame_data[5]), covector)
        return utv_ops.utv_corewise_inner(covector, vector, self.shape, masks, len(s['K']) + len(s['C']))

    def point_tangent(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
    ) -> Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_coordinates', space='X', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_coordinates',     space='X', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='gauged')
    ]:  # zero, except Hc[d-1] in the last of the TT coordinates
        """The point as a gauged tangent ``v_X`` at its frame
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_coordinates`). A frame of another form raises
        (structural)."""
        match_types(_UniformManifoldMembers.point_tangent, locals(), who=self._who('point_tangent'), notes=_FRAME_DATA_NOTE)
        return ufv_operations.ufv_point_coordinates(centers)

    def zero_base_point(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(limitations='prefix masks')
            ],  # the STRUCTURE to copy; no stack: a limitation
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame, prefix masks')
        ],  # tied if self.groups
        Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
    ]:  # the frame at the zero tensor, with the template's masks; zero centers
        """The zero tensor as a base point: the canonical frame there and zero centers (see
        :py:meth:`ManifoldGeometryOps.zero_base_point`). The frame's real blocks are the ragged construction's, so
        the reference is layer-independent: :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_zero_point_frame`.
        Host-side and eager."""
        match_types(_UniformManifoldMembers.zero_base_point, locals(), who=self._who('zero_base_point'))
        frame0 = (*ufv_operations.ufv_zero_point_frame(frame_data[:4], *frame_data[4:], self.groups), *frame_data[4:])
        return frame0, uniform_augmented_frames.ufv_augmented_centers(None, frame0[:4], frame0[4], None, frame0[5])

    def curvature_precompute(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(properties='orthonormal frame')
            ],  # tied if self.groups; if d > 1, squashed: a limitation
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            misfit_riemannian_gradient: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # T: riesz of the misfit's J^T omega^2 r
            aux:                Optional[sharing_module.SharedFrameData],   # self.precompute(frame_data, centers)
            curvature_damping:  Optional[Annotated[Union[NDArray, float], Spec(shape='() | C')]],  # RELATIVE to ||X||_HS; None: default
    ) -> Optional[ManifoldCurvatureData]:  # None iff the curvature term vanishes here (d = 1)
        """The uniform twin of :py:meth:`ManifoldGeometryOps.curvature_precompute`: the same per-frame data on
        the supercores -- the lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors`), the
        point's cores, ``grad f`` as a doubled-rank uniform T3 and its inner-product sweep against the point
        (:py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_precompute_inner_product_sweep`), and the smallest REAL lift
        singular value (padded slots excluded through the frame's host masks). ``None`` at ``d = 1`` (the flat
        case, a cost shortcut). The masks every piece uses are the frame's own (``frame_data[5]``).

        **Shared** (``groups``): the ragged geometry's tied lift on the supercores
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`, against ``aux``, the frame's uniform
        companion), with ``misfit_riemannian_gradient`` the tied gradient; each group's filter is zeroed on the
        companion's
        padded ``s_g`` levels by the frame's masks (an SVD does not guarantee exact zeros there), and
        ``sigma_min`` reads the group's REAL ``s_g`` levels in place of its modes' own spectra. A zero-padded
        restart's new levels are real and filter to exactly 0, as on the ragged layer."""
        match_types(_UniformManifoldMembers.curvature_precompute, locals(), who=self._who('curvature_precompute'))
        cd = DEFAULT_CURVATURE_DAMPING if curvature_damping is None else curvature_damping
        if not np.all(np.asarray(cd) >= 0.0):
            raise ValueError('curvature_damping must be >= 0 (it is relative to ||X||_HS); got %r'
                             % (curvature_damping,))
        if frame_data[0].shape[0] == 1:
            return None
        if not self.groups:
            return _uniform_manifold_curvature_data(frame_data, centers, misfit_riemannian_gradient, cd)
        return _uniform_manifold_curvature_data(
            frame_data, centers, misfit_riemannian_gradient, cd,
            shared_data=aux if aux is not None else self.precompute(frame_data, centers))

    def lift(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(limitations='orthonormal frame')
            ],
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[NDArray, Spec(name='Bdot', space='X', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='Gdot', space='X', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
    ]:  # rG[i] = rL[i] for i < d, rG[d] = rR[d]; padded to max(rL, rR)
        """Coordinates -> raw core variations of the point's cores ``(D, G)``, ``theta_hat``, the lift of ``v``, on bare
        supercore pairs (stack ``K + C``): :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift`, masked on
        entry with the frame's coordinate masks and re-masked on exit with the point's masks, in the layout of
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`."""
        match_types(_UniformManifoldMembers.lift, locals(), who=self._who('lift'))
        return utv_ops.utv_corewise_lift(var_sc, curvature_data.lift_factors, frame_data[4], frame_data[5])

    def lift_transpose(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            core_directions: Tuple[
                Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
            ],  # a covector of the core space, at the point's cores; rG[i] = rL[i] for i < d, rG[d] = rR[d]
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[NDArray, Spec(name='ungauged V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='ungauged H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]:
        """A covector of the core space -> UNGAUGED coordinates, ``L^T y`` (the exact adjoint of :py:meth:`lift`), on bare
        supercore pairs: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift_transpose`."""
        match_types(_UniformManifoldMembers.lift_transpose, locals(), who=self._who('lift_transpose'))
        return utv_ops.utv_corewise_lift_transpose(core_directions, curvature_data.lift_factors, frame_data[4], frame_data[5])

    def tangential_curvature(
            self,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(properties='orthonormal frame')
            ],
            core_directions: Tuple[
                Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
            ],  # raw core variations of the point's cores; rG[i] = rL[i] for i < d, rG[d] = rR[d]
            curvature_data: ManifoldCurvatureData,
    ) -> Tuple[
        Annotated[NDArray, Spec(space='X*', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(space='X*', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
    ]:  # K_{grad f} theta_hat: a covector of the core space
        """``K_{grad f} theta_hat`` at the point the curvature data holds, on bare supercore pairs: the uniform T3-T3
        two-hole (:py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep`),
        ``theta_hat`` and the result masked with the masks of that point. The frame is orthonormal, as for the ragged twin."""
        match_types(_UniformManifoldMembers.tangential_curvature, locals(), who=self._who('tangential_curvature'))
        z, point = curvature_data.z, curvature_data.point
        *_, shape, point_masks = point
        theta_hat = ut3_masking.ut3_apply_masks(core_directions, shape, point_masks)
        curvature = ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep(z[:2], point[:2], theta_hat, curvature_data.z_sweep, shape)
        return ut3_masking.ut3_apply_masks(curvature, shape, point_masks)


@dc.dataclass(frozen=True, eq=False)
class UniformManifoldGeometryOps(_UniformManifoldMembers):
    """The uniform **manifold** geometry at a fixed rank -- the raw-supercore twin of
    :py:data:`t3toolbox.manifold.MANIFOLD` on uniform data.

    The uniform layer's optimizer state is a bare ``(tucker_supercore, tt_supercore)`` pair, so the rank
    structure the operations with no frame need -- the mode ``shape``, the plain-UT3 ``masks``, and the
    ``coordinate_masks`` -- lives here instead, loop-invariant and value-hashed
    (``docs/uniform_backend_jit_recipe.md``: hold the masks as state, trace only the supercores). Build
    it from the point you are about to optimize with :py:meth:`from_point`, or -- with a frame of that point
    already in hand, as the frontend local model has -- with :py:meth:`from_frame` (the same geometry, no
    re-orthogonalization).

    The uniform layer requires a **minimal-rank** start (:py:func:`~t3toolbox.backend.optimization.fitting.uniform_minimal`):
    from a non-minimal frame the retraction truncates to the realizable rank, which no longer matches the
    fixed masks held here."""

    shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]
    masks: Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
    ]  # the point's (plain-UT3) rank masks
    coordinate_masks: Tuple[
        Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(nD,)', value='mnD')],
        Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(nU,)', value='mnU')],
        Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
    ]  # the frame's, gauge-shifted: (down, up, frame_left[:-1], frame_right[1:])
    groups: Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    @classmethod
    def from_point(
            cls,
            x0_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(limitations='squashed, minimal ranks, prefix masks')
            ],  # UniformTuckerTensorTrain.data
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
    ) -> 'UniformManifoldGeometryOps':
        """The geometry at ``x0``'s fixed rank. The coordinate masks come from ``x0``'s orthogonal
        representation (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations`),
        which is where the SVD-prefix mask contract is established -- do not build them by hand
        (``docs/contributor/uniform_svd_prefix_orthogonalization.md``).

        **``x0`` must have minimal ranks** (with ``sharing``, the shared notion), checked structurally from its host
        masks: from a non-minimal point the retraction truncates to the realizable rank, which no longer matches the
        masks held here, so an optimizer's next step would desync mid-run. Its masks must be prefixes for the same reason: the
        retraction puts the real slots of the edges it re-bases first. A boundary leg is not re-based, and its one real slot may
        be any slot. Reduce it first with
        :py:func:`~t3toolbox.backend.optimization.fitting.uniform_minimal` (the same tensor). A local model at a
        non-minimal point (which is never retracted) builds its geometry from the frame in hand with
        :py:meth:`from_frame`, which does not check."""
        match_types(UniformManifoldGeometryOps.from_point, locals(), notes={
            'x0_data': 'Close wide boundary legs with squash_tails, and then reduce to minimal ranks with '
                       'backend.optimization.fitting.uniform_minimal(x0_data, sharing), the same tensor. A local model at a '
                       'point of other ranks builds its geometry with from_frame.'})
        shape, base_masks = x0_data[2:]
        zeros = np.zeros(x0_data[0].shape), np.zeros(x0_data[1].shape)               # the masks do not depend on the numbers
        _, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(zeros, shape, base_masks)
        return cls(tuple(shape), readonly_mask_copies(base_masks),
                   readonly_mask_copies(ufv_masking.ufv_coordinate_masks(frame_masks)), canonical_groups(sharing, tuple(shape)))

    @classmethod
    def from_frame(
            cls,
            frame_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(limitations='squashed')
            ],
            plain_masks: Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],  # the point's plain-UT3 masks
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
    ) -> 'UniformManifoldGeometryOps':
        """The geometry at the fixed rank of a frame already in hand -- :py:meth:`from_point` without the
        orthogonalization. The coordinate masks are the frame's own, gauge-shifted
        (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`): the frame IS the orthogonal
        representation ``from_point`` would recompute, so the two agree whenever ``frame_data`` is the frame
        of a point with ``plain_masks`` (one sweep, a few SVDs and a TT orthogonalization saved per call).

        For a caller that already holds the frame -- a local model building its backend geometry once per
        frame -- rather than a point."""
        match_types(UniformManifoldGeometryOps.from_frame, locals(), notes={'frame_data': _CLOSE_FIRST})
        shape = tuple(frame_data[4])
        return cls(shape, readonly_mask_copies(plain_masks),
                   readonly_mask_copies(ufv_masking.ufv_coordinate_masks(frame_data[5])),
                   canonical_groups(sharing, shape))

    @property
    def n_stack(self) -> int:
        """``|C|``, the frame stack rank (0 for a single tensor). The tucker edge mask is
        ``(d,) + C + (n,)``, so the stack is everything between."""
        return self.masks[0].ndim - 2

    def base_point(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # at this geometry's rank
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame, prefix masks, squashed')
        ],  # tied if x_sc is
        Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
    ]:  # the centers are read through the frame's masks
        """The point ``x_sc`` as a frame and its centers (:py:meth:`ManifoldGeometryOps.base_point`): the orthonormal
        frame, using this geometry's held shape and rank masks, and the two supercores of the centers that
        ``ut3_orthogonal_representations`` returns (read through the frame's masks), the form
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual` takes. A frame (or a full
        uniform T3 ``.data``) in place of the bare pair raises (structural)."""
        match_types(UniformManifoldGeometryOps.base_point, locals(), notes=_PAIR_NOTE)
        frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(x_sc, self.shape, self.masks)
        return (*frame, self.shape, frame_masks), centers

    def stack_shape(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The point's frame stack ``C``. The uniform Tucker supercore is ``(d,) + C + (nD, N)``."""
        s = match_types(UniformManifoldGeometryOps.stack_shape, locals())
        return s['C']

    def retract(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],  # if self.groups: orthonormal and tied
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # a vector
            aux: Optional[sharing_module.SharedFrameData] = None,   # this frame's precompute companion
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
    ]:  # n, r: the widths of self.masks; no more real slots than the point; orthogonal(tt[d-1]); tied if self.groups
        """The manifold retraction of the point ``(frame_data, centers)`` (the tied embedding + grouped SVD when
        shared); bare pair out, at the padded widths of the point masks held here (a frame is narrower than a point
        padded past its mode size: ``nD = min(n, N)``)."""
        match_types(UniformManifoldGeometryOps.retract, locals())
        if not self.groups:
            cores, _ = utv_ops.utv_retract(frame_data[:4], centers, var_sc, *frame_data[4:])
        else:
            cores, _ = utv_ops.utv_retract(
                frame_data[:4], centers, var_sc, *frame_data[4:],
                shared_data=aux if aux is not None else self.precompute(frame_data, centers))
        point_tucker_mask, point_tt_mask = self.masks
        return ut3_operations.ut3_widened(cores, n=point_tucker_mask.shape[-1], r=point_tt_mask.shape[-1])

    def point_norm_sq(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """``‖X‖² = ‖v_X‖²`` in the masked coordinate metric."""
        match_types(UniformManifoldGeometryOps.point_norm_sq, locals())
        frame, centers = self.base_point(x_sc)
        v_x = self.point_tangent(frame, centers)
        return self.inner(frame, v_x, v_x)

    def point_data(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # at this geometry's rank
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:  # the point's UniformTuckerTensorTrain.data, this geometry's masks
        """The point as ``fit_variables`` reads it, a uniform corewise frame: the bare pair with this geometry's ``shape`` and
        point ``masks`` (the plain-UT3 masks, never the frame's), which the bare pair does not carry. The optimizers
        sample a point with no local model through it (``backend.optimization.fitting.point_objective``); a point retracted from
        this geometry's frame keeps its ranks, so these masks are its own."""
        match_types(UniformManifoldGeometryOps.point_data, locals())
        return (x_sc[0], x_sc[1], self.shape, self.masks)

    def require_frame_structure(
            self,
            x_cores: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # at this geometry's masks
            frame: Tuple,  # a candidate frame .data of x_cores: what this member checks, by hand, with its own words
    ) -> None:  # raises ValueError unless frame has the structure of this geometry's frame at x_cores
        """Check ``frame`` against the held structure: its coordinate masks, boundary bonds, shape and widths (no orthogonalization)."""
        match_types(UniformManifoldGeometryOps.require_frame_structure, locals())
        fix = ('Pass a frame of this point at this geometry\'s level: its base_point(x), or its aligned augmented frame '
               '(compacted to the level widths)')
        if len(frame) != 6:
            raise ValueError('start frame: expected uniform frame data (down, up, left, right, shape, masks), got %d '
                             'parts. %s' % (len(frame), fix))
        D, U, L, R, shape, masks = frame
        if tuple(shape) != tuple(self.shape):
            raise ValueError('start frame: shape %r, the geometry\'s %r. %s' % (tuple(shape), self.shape, fix))
        names = ('down', 'up', 'left', 'right')
        for name, got, want in zip(names, ufv_masking.ufv_coordinate_masks(masks), self.coordinate_masks):
            if np.shape(got) != np.shape(want) or not np.array_equal(got, want):
                raise ValueError('start frame: its %s masks differ from the geometry\'s coordinate masks. %s'
                                 % (name, fix))
        down_n, left_n, right_n = (np.asarray(m).sum(axis=-1) for m in (masks[0], masks[2], masks[3]))
        far = (('left', np.asarray(masks[2])[-1], np.minimum(left_n[-2] * down_n[-1], right_n[-1])),   # the end cores'
               ('right', np.asarray(masks[3])[0], np.minimum(left_n[0], down_n[0] * right_n[1])))      #   outer legs
        for name, bond, count in far:
            if not np.array_equal(bond, prefix_mask(count, bond.shape[-1])):
                raise ValueError('start frame: its %s mask at the far boundary bond is not the prefix of %s slots. %s'
                                 % (name, count.tolist(), fix))
        widths = ((D.shape[-2], masks[0].shape[-1]), (U.shape[-2], masks[1].shape[-1]),
                  (L.shape[-3], L.shape[-1], masks[2].shape[-1]), (R.shape[-3], R.shape[-1], masks[3].shape[-1]))
        for name, w in zip(names, widths):
            if len(set(w)) != 1:
                raise ValueError('start frame: the %s supercore widths %r disagree with its masks. %s' % (name, w, fix))
        if U.shape[-3] != masks[2].shape[-1] or U.shape[-1] != masks[3].shape[-1]:
            raise ValueError('start frame: the up supercore\'s bond widths disagree with the left/right masks. %s' % fix)
        if D.shape[-1] != x_cores[0].shape[-1]:
            raise ValueError('start frame: padded N = %d, the point\'s %d. %s' % (D.shape[-1], x_cores[0].shape[-1], fix))

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------


def _uniform_additive_retraction(
        point_sc: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # the point
        var_sc: Tuple[
            Annotated[NDArray, Spec(name='B_dot', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='G_dot', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # a direction stack K before C
        statics: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point's (shape, masks)
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:  # a new point, masked with the point's masks
    """The uniform corewise retraction ``cores += coordinates`` on bare supercore pairs. The supercores lead with the site
    axis ``d`` and the stack is inside, so a direction stack ``K`` cannot broadcast against the point by plain
    broadcasting (it would align ``d`` with ``K``): the point gets ``len(K)`` size-1 axes after ``d``, and the ``K``
    directions share the one point. The result is a new point, masked with the point's masks."""
    match_types(_uniform_additive_retraction, locals())
    n_K = var_sc[0].ndim - point_sc[0].ndim
    xnp, _, _ = get_backend(True, tree_contains_jax(tuple(point_sc) + tuple(var_sc)))
    lift = lambda P: P.reshape(P.shape[:1] + (1,) * n_K + P.shape[1:])   # (d,)+C+... -> (d,)+(1,)*n_K+C+...
    shape, masks = statics
    real = _supercore_real_slots(lambda cores: ut3_masking.ut3_apply_masks(cores, shape, masks), point_sc)
    return tuple(xnp.where(lift(m), lift(P) + dP, xnp.zeros((), dtype=dP.dtype))
                 for P, dP, m in zip(point_sc, var_sc, real))


class _UniformCorewiseMembers(GeometryOps):
    """What a uniform corewise geometry does with a point as a frame, whose masks come with it: the same for a geometry that holds the masks of its points
    (:py:class:`UniformCorewiseGeometryOps`) and for one whose points carry them (:py:class:`UT3CorewiseGeometryOps`)."""
    shape:   Tuple[int, ...]
    groups:  Tuple[Tuple[int, ...], ...]

    def with_sharing(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]],  # a hashable group label per mode; None = unshared
    ) -> '_UniformCorewiseMembers':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        match_types(_UniformCorewiseMembers.with_sharing, locals(), who=self._who('with_sharing'))
        return dc.replace(self, groups=canonical_groups(sharing, self.shape))

    def point_cores(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            centers: None,  # a corewise frame has none
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # the frame's two supercores
        """The bare supercore pair ``(B, G)``: the frame's two supercores; ``centers`` is ``None`` here. Any other form
        raises (structural): the old six-element frame ``(B, G, G, G, shape, masks)`` among them. ``point_tangent`` and
        ``retract`` read the frame through this member."""
        match_types(_UniformCorewiseMembers.point_cores, locals(), who=self._who('point_cores'), notes=_FRAME_DATA_NOTE)
        return (frame_data[0], frame_data[1])

    def precompute(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            centers: None,  # a corewise frame has none
    ) -> None:
        """No per-frame companion on this geometry."""
        match_types(_UniformCorewiseMembers.precompute, locals(), who=self._who('precompute'), notes=_FRAME_DATA_NOTE)
        return None

    def riesz(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # a covector of the core space
            aux: None = None,  # this geometry has no companion
    ) -> Tuple[
        Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # a new direction
        """The Riesz map: the identity (Euclidean core space), or the per-group mean when tied; a new direction."""
        match_types(_UniformCorewiseMembers.riesz, locals(), who=self._who('riesz'), notes=_FRAME_DATA_NOTE)
        masks = _coordinate_masks_for(ufv_masking.ufv_corewise_coordinate_masks(frame_data[3]), var_sc)
        if self.groups:
            var_sc = sharing_module.ufv_share_tucker_coordinates_corewise(var_sc, self.shape, masks, self.groups)
        return _select_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(c, self.shape, masks), var_sc[:2])

    def inner(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            a_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            b_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The MASKED coordinate ``<.,.>`` (the Euclidean metric here) on variations of the point ``frame_data``, read
        through the point's masks; per-element over ``K + C``."""
        s = match_types(_UniformCorewiseMembers.inner, locals(), who=self._who('inner'))
        masks = _coordinate_masks_for(ufv_masking.ufv_corewise_coordinate_masks(frame_data[3]), a_sc)
        return utv_ops.utv_corewise_inner(a_sc, b_sc, self.shape, masks, len(s['K']) + len(s['C']))

    def pair(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            covector: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            vector: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """A covector applied to a vector at ``frame_data``, per element of ``K + C``. It needs no metric; in the core space it is the same sum
        as :py:meth:`inner`."""
        s = match_types(_UniformCorewiseMembers.pair, locals(), who=self._who('pair'))
        masks = _coordinate_masks_for(ufv_masking.ufv_corewise_coordinate_masks(frame_data[3]), covector)
        return utv_ops.utv_corewise_inner(covector, vector, self.shape, masks, len(s['K']) + len(s['C']))

    def point_tangent(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            centers: None,  # a corewise frame has none
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', space='X', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     space='X', shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # the cores as a vector of the core space
        """The cores ``(B, G)`` as a tangent."""
        match_types(_UniformCorewiseMembers.point_tangent, locals(), who=self._who('point_tangent'), notes=_FRAME_DATA_NOTE)
        return self.point_cores(frame_data, centers)

    def zero_base_point(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
    ) -> None:
        """``None``: no zero-point reference on a corewise geometry (see
        :py:meth:`CorewiseGeometryOps.zero_base_point`)."""
        match_types(_UniformCorewiseMembers.zero_base_point, locals(), who=self._who('zero_base_point'), notes=_FRAME_DATA_NOTE)
        return None

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------

    def curvature_precompute(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            centers: None,  # a corewise frame has none
            misfit_riemannian_gradient: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # unused here: the corewise exact Hessian has no tangential term
            aux:                None,              # this geometry has no companion
            curvature_damping:  Optional[float],   # must be None: there is no lift to damp
    ) -> Tuple[()]:
        """``()``, as :py:meth:`CorewiseGeometryOps.curvature_precompute` (no lift, no tangential term; a
        non-``None`` ``curvature_damping`` raises). Shared (``groups``) as well: the exact Hessian is then the
        per-group mean of the plain one (the Riesz map applied to it), with nothing per frame."""
        match_types(_UniformCorewiseMembers.curvature_precompute, locals(), who=self._who('curvature_precompute'), notes=_FRAME_DATA_NOTE)
        if curvature_damping is not None:
            raise ValueError("curvature_damping has no effect on a corewise geometry (there is no lift to damp)")
        return ()

    def lift(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> Tuple[
        Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # the same object
        """The identity: the corewise coordinates ARE raw core variations (the kind's two-hole masks them)."""
        match_types(_UniformCorewiseMembers.lift, locals(), who=self._who('lift'), notes=_FRAME_DATA_NOTE)
        return var_sc

    def lift_transpose(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            core_directions: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> Tuple[
        Annotated[NDArray, Spec(name='B_dot', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='G_dot', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # the same object
        """The identity (see :py:meth:`lift`)."""
        match_types(_UniformCorewiseMembers.lift_transpose, locals(), who=self._who('lift_transpose'), notes=_FRAME_DATA_NOTE)
        return core_directions

    def tangential_curvature(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks)
            core_directions: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            curvature_data: Tuple[()],
    ) -> None:
        """``None``: no tangential term (the corewise Hessian is the plain Hessian of ``f o Phi``)."""
        match_types(_UniformCorewiseMembers.tangential_curvature, locals(), who=self._who('tangential_curvature'), notes=_FRAME_DATA_NOTE)
        return None


@dc.dataclass(frozen=True, eq=False)
class UniformCorewiseGeometryOps(_UniformCorewiseMembers):
    """The uniform **corewise** geometry at a fixed rank -- the raw-supercore twin of
    :py:data:`t3toolbox.manifold.COREWISE` on uniform data.

    As :py:class:`CorewiseGeometryOps`: the frame is the point, no gauge, additive retraction; and as
    :py:class:`UniformManifoldGeometryOps`, the rank structure is held here because the optimizer state
    is a bare supercore pair. The frame is the point's ``UniformTuckerTensorTrain.data``,
    ``(B_sc, G_sc, shape, masks)``, which the engine reads as a uniform corewise call. The coordinate masks are a pure
    derivation of the plain masks here, so ``from_point`` needs no orthogonalization."""

    shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]
    masks: Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
    ]  # the point's (plain-UT3) rank masks
    groups: Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    @classmethod
    def from_point(
            cls,
            x0_data: Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                    Annotated[
                        Tuple[
                            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                        ],
                        Spec(name='masks')
                    ],
                ],
                Spec(limitations='squashed')
            ],  # UniformTuckerTensorTrain.data
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
    ) -> 'UniformCorewiseGeometryOps':
        """The geometry at ``x0``'s fixed rank. A fit works at boundary legs of size 1, a limitation."""
        match_types(UniformCorewiseGeometryOps.from_point, locals())
        _tk_sc, _tt_sc, shape, base_masks = x0_data
        return cls(tuple(shape), readonly_mask_copies(base_masks), canonical_groups(sharing, tuple(shape)))

    @property
    def n_stack(self) -> int:
        """``|C|``, the frame stack rank (see :py:attr:`UniformManifoldGeometryOps.n_stack`)."""
        return self.masks[0].ndim - 2

    @property
    def coordinate_masks(
            self,
    ) -> Tuple[
        Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(n,)', value='mn')],
        Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(n,)', value='mn')],
        Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(r,)', value='mr')],
        Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(r,)', value='mr[i+1]')],
    ]:  # tucker, tucker, tt[:-1], tt[1:]
        """The masks of a core direction ``(B_dot, G_dot)`` at the point: those of the corewise frame
        (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_corewise_coordinate_masks`). A pure derivation of
        :py:attr:`masks`, so it is a property rather than a stored field."""
        return ufv_masking.ufv_corewise_coordinate_masks(self.masks)

    def base_point(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Tuple[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point's .data, this geometry's shape and masks
        None,  # centers: a corewise frame has none
    ]:
        """The point as a corewise frame: the point itself, ``(B_sc, G_sc, shape, masks)`` with this geometry's shape and plain
        masks (a ``UniformTuckerTensorTrain.data``); no centers."""
        match_types(UniformCorewiseGeometryOps.base_point, locals())
        return (x_sc[0], x_sc[1], self.shape, self.masks), None

    def stack_shape(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The point's frame stack ``C``. The uniform Tucker supercore is ``(d,) + C + (nD, N)``."""
        s = match_types(UniformCorewiseGeometryOps.stack_shape, locals())
        return s['C']

    def retract(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks); tied if self.groups
            centers: None,  # a corewise frame has none
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # a vector of the core space
            aux: None = None,  # this geometry has no companion
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]:  # the point + var_sc, masked with the point's masks
        """The additive retraction (mean-tied first when shared, which keeps tied-in giving tied-out)."""
        match_types(UniformCorewiseGeometryOps.retract, locals(), notes=_FRAME_DATA_NOTE)
        return _uniform_additive_retraction(self.point_cores(frame_data, centers), self.riesz(frame_data, var_sc),
                                            (self.shape, self.masks))

    def point_norm_sq(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """``Σ‖core_i‖²`` in the masked coordinate metric -- weight decay."""
        match_types(UniformCorewiseGeometryOps.point_norm_sq, locals())
        return self.inner(self.point_data(x_sc), x_sc, x_sc)

    def point_data(
            self,
            x_sc: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:  # base_point(x_sc)[0]
        """The point as ``fit_variables`` reads it: the bare pair with this geometry's shape and masks, which is
        :py:meth:`base_point`'s frame here (see :py:meth:`UniformManifoldGeometryOps.point_data`)."""
        match_types(UniformCorewiseGeometryOps.point_data, locals())
        return (x_sc[0], x_sc[1], self.shape, self.masks)


def _require_closed_legs(
        masks:  Tuple[NDArray, NDArray],  # of a T3
        who:    str,
) -> None:
    """A fit works at boundary legs of size 1, a limitation: one real slot on each. Traced masks pass."""
    if not is_traced(masks[1]):
        left, right = (int(np.max(np.asarray(masks[1][k]).sum(axis=-1), initial=0)) for k in (0, -1))
        _require_boundary_legs_of_size_one(left, right, who)


@dc.dataclass(frozen=True, eq=False)
class UT3ManifoldGeometryOps(_UniformManifoldMembers):
    """The uniform manifold geometry whose points carry their masks: a point is ``(cores, masks)``, as the uniform functions take a T3.

    It holds the ``shape`` and the sharing, and no ranks. So

    - under ``jax.jit`` one compiled program serves every set of ranks at one set of padded widths, where the masks are on jax. On the host they are constants
      of the program, as in :py:class:`UniformManifoldGeometryOps`, which holds the masks of one set of ranks;
    - a retraction may lower a rank: the new point comes with its own masks. The start need not have minimal ranks.

    Build it from the mode sizes, ``UT3ManifoldGeometryOps((10, 11, 12))``, and share factors with :py:meth:`with_sharing`. It serves every function of this package that
    takes a geometry; the point given to them is the pair.

    Examples
    --------
    A fit of a uniform T3 from raw arrays:

    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn, ut3_zeros
    >>> from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
    >>> from t3toolbox.backend.optimization.fitting import ApplyBatch
    >>> from t3toolbox.backend.optimization.geometry import UT3ManifoldGeometryOps
    >>> from t3toolbox.backend.optimization.optimizers import newton_cg
    >>> from t3toolbox.backend.sampling.ut3_sampling import ut3_apply
    >>> np.random.seed(0)
    >>> shape = (5, 6, 7)
    >>> cores, masks = ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))                                  # the tensor to find
    >>> ww = np.random.randn(3, 200, 7) * (np.arange(7) < np.array(shape)[:, None, None])                 # 200 samples, packed
    >>> batch = ApplyBatch((), ww, ut3_apply(ut3_apply_masks(cores, shape, masks), ww))
    >>> x0 = ut3_zeros(shape, (2, 3, 2), (1, 2, 2, 1))
    >>> (new_cores, new_masks), stats = newton_cg(UT3ManifoldGeometryOps(shape), batch, x0)
    >>> dense = lambda cores, masks: ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)
    >>> print(np.allclose(dense(new_cores, new_masks), dense(cores, masks)))
    True
    """

    shape:   Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]
    groups:  Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    def base_point(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame, prefix masks, squashed')
        ],  # tied if x is
        Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
    ]:  # the centers are read through the frame's masks
        """The point as an orthonormal frame, with the frame's masks, and its centers
        (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations`)."""
        match_types(UT3ManifoldGeometryOps.base_point, locals())
        cores, masks = x
        _require_closed_legs(masks, 'UT3ManifoldGeometryOps')
        frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(cores, self.shape, masks)
        return (*frame, self.shape, frame_masks), centers

    def stack_shape(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C`` of the point."""
        s = match_types(UT3ManifoldGeometryOps.stack_shape, locals())
        return s['C']

    def retract(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],  # if self.groups: orthonormal and tied
            centers: Tuple[
                Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],  # a vector
            aux: Optional[sharing_module.SharedFrameData] = None,   # this frame's precompute companion
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
            ],
            Spec(name='cores')
        ],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ]:  # m = nD, q = max(rL, rR); no more real slots than the point; orthogonal(tt[d-1]); tied if self.groups
        """The retraction of the point ``(frame_data, centers)`` along ``var_sc``: the new cores and their masks
        (:py:func:`~t3toolbox.backend.algebra.utv_operations.utv_retract`), at the widths of the frame."""
        match_types(UT3ManifoldGeometryOps.retract, locals())
        shared_data = None if not self.groups else aux if aux is not None else self.precompute(frame_data, centers)
        return utv_ops.utv_retract(frame_data[:4], centers, var_sc, *frame_data[4:], shared_data=shared_data)

    def point_norm_sq(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """``||X||^2``: that of the point as a tangent vector at its frame."""
        match_types(UT3ManifoldGeometryOps.point_norm_sq, locals())
        frame, centers = self.base_point(x)
        v_x = self.point_tangent(frame, centers)
        return self.inner(frame, v_x, v_x)

    def point_data(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:
        """The point as ``fit_variables`` reads it, a uniform corewise frame ``(B, G, shape, masks)``."""
        match_types(UT3ManifoldGeometryOps.point_data, locals())
        return (*x[0], self.shape, x[1])

    def require_frame_structure(
            self,
            x:      Any,    # the point: its cores and its masks
            frame:  Tuple,  # a candidate frame .data of x
    ) -> None:  # raises ValueError unless frame can be one of x
        """A frame that is given for the point ``x`` has its shape, its padded ``N``, its stack and the real slots of its boundary legs. That it represents ``x`` is not
        checked."""
        fix = "Pass a frame of this point: its base_point(x), or its aligned augmented frame"
        if len(frame) != 6:
            raise ValueError('start frame: expected uniform frame data (down, up, left, right, shape, masks), got %d parts. %s' % (len(frame), fix))
        self.stack_shape(x)                                   # the masks fit the cores
        _require_closed_legs(x[1], 'UT3ManifoldGeometryOps')
        (B, _), (_, bonds) = x
        if tuple(frame[4]) != tuple(self.shape):
            raise ValueError("start frame: shape %r, the geometry's %r. %s" % (tuple(frame[4]), self.shape, fix))
        if frame[0].shape[-1] != B.shape[-1] or frame[0].shape[1:-2] != B.shape[1:-2]:
            raise ValueError("start frame: padded N = %d and stack %s, the point's %d and %s. %s"
                             % (frame[0].shape[-1], frame[0].shape[1:-2], B.shape[-1], B.shape[1:-2], fix))
        ut3_masking.ut3_require_same_slots(frame[5][2][0], bonds[0], 'left[0] of the start frame', 'the left leg of the point', 'start frame')
        ut3_masking.ut3_require_same_slots(frame[5][3][-1], bonds[-1], 'right[d] of the start frame', 'the right leg of the point', 'start frame')


@dc.dataclass(frozen=True, eq=False)
class UT3CorewiseGeometryOps(_UniformCorewiseMembers):
    """The uniform corewise geometry whose points carry their masks: a point is ``(cores, masks)``, and stays at its masks, since the retraction adds to its cores. The
    core-space sibling of :py:class:`UT3ManifoldGeometryOps`, which says what follows for ``jax.jit``."""

    shape:   Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]
    groups:  Tuple[Tuple[int, ...], ...] = ()  # sharing partition; () = unshared

    def base_point(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Tuple[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point's .data, this geometry's shape and masks
        None,  # centers: a corewise frame has none
    ]:
        """The point as a corewise frame, the point itself, ``(B, G, shape, masks)``; no centers."""
        match_types(UT3CorewiseGeometryOps.base_point, locals())
        _require_closed_legs(x[1], 'UT3CorewiseGeometryOps')
        return (*x[0], self.shape, x[1]), None

    def stack_shape(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C`` of the point."""
        s = match_types(UT3CorewiseGeometryOps.stack_shape, locals())
        return s['C']

    def retract(
            self,
            frame_data: Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point (B_sc, G_sc, shape, masks); tied if self.groups
            centers: None,  # a corewise frame has none
            var_sc: Tuple[
                Annotated[NDArray, Spec(name='B_dot', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],  # a vector of the core space
            aux: None = None,  # this geometry has no companion
    ) -> Tuple[
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(name='cores')
        ],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:  # tied if self.groups
        """The point plus the vector, core by core, zero in the padding, and the point's masks, repeated over the ``K`` new points."""
        match_types(UT3CorewiseGeometryOps.retract, locals(), notes=_FRAME_DATA_NOTE)
        cores = _uniform_additive_retraction(self.point_cores(frame_data, centers), self.riesz(frame_data, var_sc), frame_data[2:])
        n_K = var_sc[0].ndim - frame_data[0].ndim
        return cores, ut3_masking.ut3_corewise_add_masks(frame_data[3], var_sc[0].shape[1:1 + n_K]) if n_K else frame_data[3]

    def point_norm_sq(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Annotated[NDArray, Spec(shape='C')]:
        """The sum of the squares of the real entries of the cores."""
        match_types(UT3CorewiseGeometryOps.point_norm_sq, locals())
        return self.inner(self.point_data(x), x[0], x[0])

    def point_data(
            self,
            x: Tuple[
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                    ],
                    Spec(name='cores')
                ],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],  # the point: its cores and its masks
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:
        """The point as ``fit_variables`` reads it, a uniform corewise frame ``(B, G, shape, masks)``."""
        match_types(UT3CorewiseGeometryOps.point_data, locals())
        return (*x[0], self.shape, x[1])


# --------------------------------------------------------------------------------------------------
# A member as one compiled program
# --------------------------------------------------------------------------------------------------
@dc.dataclass(frozen=True)
class _RawData:
    """Raw backend data as one jax pytree: the arrays are its leaves, the shape integers and the host masks static, as
    :py:func:`~t3toolbox.backend.base.common.partition_static` splits them (in a bare tuple jax would trace the masks). What
    a compiled member takes and returns: a uniform frame comes out of its program with its masks."""
    data: Any


def _member_program(
        geom:     GeometryOps,                  # static
        member:   str,                          # static: its name
        options:  Tuple[Tuple[str, Any], ...],  # static: keyword arguments that are not arrays
        data:     _RawData,                     # the positional arguments
) -> _RawData:
    return _RawData(getattr(geom, member)(*data.data, **dict(options)))


def _member(
        geom:       GeometryOps,
        compiled:   bool,   # as one program, or as it stands
        member:     str,    # its name: 'base_point', 'riesz', ...
        *data:      Any,    # its arguments that hold arrays
        **options:  Any,    # the others, hashable: a new value is a new program
) -> Any:                   # what the member returns
    """``geom.member(*data, **options)``, under ``compiled`` as one jax program. Its key is the geometry, the name, the
    options and the static structure of the data (the masks, the shape), all by value, and the shapes of the arrays: a
    step at another point of the same ranks runs the same program."""
    if not compiled:
        return getattr(geom, member)(*data, **options)
    program = augmented_frames._jitted(_member_program, (0, 1, 2))
    return program(geom, member, tuple(options.items()), _RawData(data)).data


if jax_available:
    import jax

    jax.tree_util.register_pytree_node(_RawData, lambda raw: partition_static(raw.data),
                                       lambda skeleton, children: _RawData(rebuild_static(children, skeleton)))

    # The curvature data is a jax pytree whose arrays are all LEAVES (the lift factors, the point's cores, grad f's
    # doubled-rank cores and its sweep, sigma_min); the aux is the value-hashed static skeleton of `partition_static`, which
    # keeps any static structure static (a uniform twin's shape ints and host masks) -- so a new frame, gradient
    # or damping changes leaf values only, never the jit cache key.
    def _flatten_curvature_data(c):
        return partition_static((c.lift_factors, c.point, c.z, c.z_sweep, c.sigma_min))

    def _unflatten_curvature_data(skeleton, children):
        return ManifoldCurvatureData(*rebuild_static(children, skeleton))

    jax.tree_util.register_pytree_node(ManifoldCurvatureData, _flatten_curvature_data, _unflatten_curvature_data)
