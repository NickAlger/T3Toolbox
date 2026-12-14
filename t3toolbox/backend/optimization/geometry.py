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

**Parameters are fields, not closures.** Each geometry is a frozen dataclass whose fields *are* its
defining data -- the mode ``shape``, the rank ``masks`` it is fixed at, and the sharing ``groups``. This
matters for more than tidiness: a geometry rides as jax ``aux_data``, so its ``__hash__``/``__eq__`` are
part of the jit compilation cache key. With the parameters sealed in closure cells (the previous
``GeometryOps`` record-of-lambdas) a rebuilt-but-identical geometry was always a *new* key, so every
rank-continuation level and every rebuilt model recompiled. Value-based hash/eq over the fields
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
import typing as typ

import numpy as np

from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import _supercore_real_slots, _select_real_slots
from t3toolbox.backend.algebra import tv_operations as tops
from t3toolbox.backend.algebra import utv_operations as utv_ops
from t3toolbox.backend.algebra import ufv_conversions
from t3toolbox.backend.algebra import fv_operations
from t3toolbox.backend.algebra import ufv_operations
from t3toolbox.backend.algebra import ufv_masking
from t3toolbox.backend.algebra import sharing as sharing_module
from t3toolbox.backend.algebra import t3_linalg
from t3toolbox.backend.algebra import ut3_linalg
from t3toolbox.backend.algebra import ut3_masking
from t3toolbox.backend.algebra import t3_orthogonalization as ragged_orth
from t3toolbox.backend.algebra import tt_operations
from t3toolbox.backend.algebra import ranks
from t3toolbox.backend.base import linalg
from t3toolbox.backend.algebra import padded_frames
from t3toolbox.backend.sampling.sampling_variables import frame_form
from t3toolbox.backend.algebra import uniform_padded_frames
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.padded_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                             ALIGN_TOL, ALIGN_ALTERNATE)
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
import t3toolbox.backend.base.corewise as cw

__all__ = [
    'ManifoldGeometryOps',
    'CorewiseGeometryOps',
    'UniformManifoldGeometryOps',
    'UniformCorewiseGeometryOps',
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
        x_cores:  typ.Tuple,   # (tucker_cores, tt_cores) -- a LEFT-orthogonal T3 (fv_point_cores, or a retracted point)
) -> NDArray:                  # ‖X‖²_HS, shape = stack C (a 0-d scalar for C=()); PER-ELEMENT over the stack
    """``‖X‖²_HS = ‖last TT core‖²`` -- exact for a left-orthogonal T3 (the point's cores at a frame or a
    ``t3svd`` retraction output), so no dense tensor and no re-orthogonalization. The left-orthogonal
    precondition is check-free here (backend) and is the caller's responsibility: on a raw point the value
    is simply wrong (measured 3 vs 1400 on a ``randn`` point -- the 2026-08-22 review). Use
    :py:meth:`ManifoldGeometryOps.point_norm_sq` for an arbitrary point; verify a point with
    :py:func:`t3toolbox.backend.algebra.t3_orthogonalization.t3_orthogonality_residual`.
    (``docs/contributor/fitting_internals.md`` §"The base point as a tangent".)"""
    last = x_cores[1][-1]                                    # stack + (rL, n, rR)
    xnp, _, _ = get_backend(False, tree_contains_jax(x_cores))
    return xnp.sum(last * last, axis=(-3, -2, -1))           # per stack element


def t3_alias_tied_tucker_factors(
        tucker_cores:  typ.Sequence[NDArray],            # len=d; tied within each group by VALUE
        groups:        typ.Tuple[typ.Tuple[int, ...], ...],  # canonical partition (canonical_groups)
) -> typ.Tuple[NDArray, ...]:                            # len=d; ONE array object shared per group
    """Collapse each sharing group's Tucker factors to a **single array object**.

    The corewise additive retraction preserves tying by value (equal inputs plus equal updates give
    equal outputs), but leaves each group member holding its own equal-valued copy. Aliasing them to one
    object makes the tying structural rather than incidental -- so a downstream consumer that checks
    identity, or a `t3svd(sharing=...)`, sees one factor per group as the shared format intends."""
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
    or, with the same fields supercore-valued (``point`` and ``z`` as plain-UT3 ``.data``), by
    :py:meth:`UniformManifoldGeometryOps.curvature_precompute`.

    As a jax pytree every array is a leaf (the treedef's aux is the value-hashed static skeleton), so a new
    frame, a new gradient or a new damping changes leaf values only -- never the compilation key."""
    lift_factors:  fv_operations.LiftFactors   # the frame's damped lift factors (fv_lift_factors); eps a leaf
    point:         typ.Tuple                   # the point's cores: fv_point_cores(frame, centers) (uniform: ufv_)
    z:             typ.Tuple                   # grad f as a doubled-rank T3, tv_to_t3 of the Riemannian gradient
    z_sweep:       typ.Tuple                   # t3_precompute_inner_product_sweep(z, point)
    sigma_min:     NDArray                     # the smallest lift singular value (Tucker, bond; s_g if shared), shape=C

    @property
    def eps(self) -> NDArray:                  # the absolute lift damping used, shape=C (a diagnostic; newton_cg's lift_eps)
        return self.lift_factors.eps


def _lift_sigma_min(
        lift_factors:  fv_operations.LiftFactors,   # the lift's factors, stack C (tied at a shared point)
) -> NDArray:                                       # shape=C: the smallest singular value the lift inverts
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
        frame:                       typ.Tuple,   # (D, U, L, R) -- an orthogonal frame
        centers:                     typ.Tuple,   # (Vc, Hc): the point's centers at the frame
        misfit_riemannian_gradient:  typ.Tuple,   # T: gauged coordinates of grad f, stack C
        curvature_damping:           float,       # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        shared_data:                 typ.Optional[sharing_module.SharedFrameData] = None,   # shared: the frame's companion
) -> ManifoldCurvatureData:
    """:py:meth:`ManifoldGeometryOps.curvature_precompute`'s body, without its ``d = 1`` shortcut (at
    ``d = 1`` the normal space is trivial and the term this data feeds is exactly zero). With ``shared_data``
    the lift is the TIED one (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`) and
    ``misfit_riemannian_gradient`` is the shared (tied) gradient, so ``z`` is the shared ``grad f`` and the normal part
    ``A^T r - grad f`` is the shared manifold's. The frame's boundary legs must have size 1 (the optimizers work
    there; ``ValueError`` otherwise)."""
    if shared_data is None:
        lift_factors = fv_operations.fv_lift_factors(frame, centers, curvature_damping,
                                                     who='ManifoldGeometryOps.curvature_precompute')
    else:
        lift_factors = sharing_module.fv_tied_lift_factors(frame, centers, curvature_damping, shared_data)
    point = fv_operations.fv_point_cores(frame, centers)
    z = tops.tv_to_t3(frame, misfit_riemannian_gradient)
    z_sweep = t3_linalg.t3_precompute_inner_product_sweep(z, point)
    return ManifoldCurvatureData(lift_factors, point, z, z_sweep, _lift_sigma_min(lift_factors))


# --------------------------------------------------------------------------------------------------
# Ragged geometries
# --------------------------------------------------------------------------------------------------
def _sharing_labels(
        groups:  typ.Tuple[typ.Tuple[int, ...], ...],   # a canonical sharing partition; () = unshared
        d:       int,
) -> typ.Optional[typ.Tuple[int, ...]]:                 # len=d group labels, or None when unshared
    """The partition as the per-mode labels the frame loops take."""
    if not groups:
        return None
    labels = list(range(d))
    for k, group in enumerate(groups):
        for i in group:
            labels[i] = d + k
    return tuple(labels)


def _structurally_zero(
        tucker_counts:  NDArray,   # HOST int, (d,)+C
        tt_counts:      NDArray,   # HOST int, (d+1,)+C
        who:            str,
) -> bool:                         # every element is zero (raises when the stack mixes zero and nonzero elements)
    """A point is structurally zero when any Tucker rank or any interior TT rank is 0 (per stack element)."""
    zero = np.any(np.asarray(tucker_counts) == 0, axis=0) | np.any(np.asarray(tt_counts)[1:-1] == 0, axis=0)
    if np.any(zero) and not np.all(zero):
        raise ValueError('%s: a stack mixes structurally zero and nonzero old points; align the elements '
                         'separately' % who)
    return bool(np.all(zero))


def _require_frame_form(
        frame:     typ.Tuple,               # a frame or a corewise point, any of the four forms
        expected:  typ.Tuple[str, str],     # (layout, call): what this geometry's frame is
        who:       str,                     # the geometry and member, for the message
) -> None:
    """Structural: ``frame`` has the form of this geometry's frame (:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_form`,
    the engine's one reader), else a ``ValueError``. Above all it refuses the corewise geometries' old four-store frame
    ``(B, G, G, G)`` (``t3_corewise_frame``): read as a point it would pass ``G`` three times, a silent wrong answer
    (the regularizer's value counted ``G`` three times). Raises in both safety modes and under ``jit`` (it reads only
    the structure)."""
    try:
        form = frame_form(frame)
    except ValueError:
        form = None
    if form != expected:
        raise ValueError('%s: expected a %s %s %s; got %s. The corewise frame is the point: pass geom.base_point(x)[0]'
                         % (who, expected[0], expected[1], 'point' if expected[1] == 'corewise' else 'frame',
                            'the form %r' % (form,) if form is not None else 'a structure of %d elements' % len(frame)))


def _require_point_cores(
        x:     typ.Tuple,   # what base_point was given
        n:     int,         # the number of elements of a point's cores: (tucker, tt), or the bare supercore pair
        who:   str,         # the member, for the message
) -> None:
    """Structural: ``base_point`` takes a point's cores, not a frame. Before this name meant the point, it meant a
    frame's point (now :py:meth:`ManifoldGeometryOps.point_cores`); a frame passed to it would be orthogonalized as
    if its first two stores were a T3, silently another tensor."""
    if not isinstance(x, (tuple, list)) or len(x) != n:
        raise ValueError('%s: expected the point\'s cores, a pair; got %s. The point of a frame with its centers is '
                         'point_cores(frame, centers)' % (who, 'a structure of %d elements' % len(x)
                                                            if isinstance(x, (tuple, list)) else type(x).__name__))


def _require_boundary_legs_of_size_one(
        left:   int,   # the start's left boundary leg (uniform: its most real slots over the stack)
        right:  int,   # its right boundary leg
        who:    str,   # the member, for the message
) -> None:
    """Structural, every mode: the optimizers and the local model take no boundary arguments, and a start that cannot
    be closed silently (a frame, or a uniform point held at its masks) needs boundary legs of size 1."""
    if left > 1 or right > 1:
        raise ValueError('%s: the optimizers and the local model work at boundary size 1; this start has boundary legs '
                         'of sizes %d and %d. Close the T3 first with x.squash_tails() (with ones, or with the vectors '
                         'that close them) and start from it or from its base point' % (who, left, right))


def _require_aux(
        aux:  typ.Any,      # a shared geometry's precompute(frame, centers) companion, or None
        who:  str,          # the member, for the message
) -> typ.Any:               # aux
    """Structural: a shared geometry's Riesz map needs its companion, which depends on the point and not only on the
    frame, so the map cannot rebuild it from the frame alone."""
    if aux is None:
        raise ValueError('%s: a shared geometry needs its companion here: pass aux=geom.precompute(frame, centers)'
                         % who)
    return aux


@dc.dataclass(frozen=True, eq=False)   # eq=False + ValueHashedFields: equal fields, one jit cache key
class _AtPaddedCenters(ValueHashedFields):
    """``project`` in the form the alignment loops call, ``loop_project(frame, (hint, old_centers))``. Every frame of
    a loop is a padded frame of the old point, whose centers there are the old centers padded; the old centers ride
    in the loop's hint, and each pass's ``project(frame, centers, hint)`` receives its frame's centers. A frozen
    object compared by its two fields, so that the uniform whole-loop jit, which takes it as a static, sees the same
    key for the same ``project``."""
    project:         typ.Callable   # project(frame, centers, hint) -> coordinates: the member's argument
    padded_centers:  typ.Callable   # padded_frames.fv_padded_centers or uniform_padded_frames.ufv_padded_centers

    def __call__(self, frame, hint_and_old_centers):
        hint, old_centers = hint_and_old_centers
        return self.project(frame, self.padded_centers(old_centers, frame), hint)


@dc.dataclass(frozen=True, eq=False)   # eq=False + ValueHashedFields: value hash/eq, see the module docstring
class ManifoldGeometryOps(ValueHashedFields):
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

    groups:  typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared

    def with_sharing(self, sharing, shape) -> 'ManifoldGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        return dc.replace(self, groups=canonical_groups(sharing, shape))

    def base_point(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple[
            typ.Tuple,             # (D, U, L, R) orthonormal frame
            typ.Tuple,             # centers (Vc, Hc): each, in the frame's hole at its site, gives the point
    ]:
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
        _require_point_cores(x_cores, 2, 'ManifoldGeometryOps.base_point')
        frame, centers = t3_orthogonal_representations(x_cores)
        return frame, centers

    def stack_shape(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple[int, ...]:      # C -- the frame/core stack (empty for a single tensor)
        """The point's frame stack ``C``. Which axes are the stack is a layout question, so it belongs
        to the geometry rather than to the caller (as :py:meth:`point_cores` does)."""
        return tuple(x_cores[0][0].shape[:-2])

    def point_cores(
            self,
            frame:    typ.Tuple,   # (D, U, L, R)
            centers:  typ.Tuple,   # (Vc, Hc): the point's centers at the frame
    ) -> typ.Tuple:                # (tucker_cores, tt_cores): the point, left-orthogonal
        """The point's cores ``(D, (L[0], ..., L[d-2], Hc[d-1]))``
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`). What a base point *is* belongs to the
        geometry, so consumers (the regularizer, diagnostics) ask for the point rather than indexing the tuples. A
        frame of another form (a corewise point) raises (structural)."""
        _require_frame_form(frame, ('ragged', 'manifold'), 'ManifoldGeometryOps.point_cores')
        return fv_operations.fv_point_cores(frame, centers)

    def precompute(
            self,
            frame:    typ.Tuple,   # (D, U, L, R)
            centers:  typ.Tuple,   # (Vc, Hc): the point's centers at the frame
    ) -> typ.Any:                  # the per-frame geometry companion, or None when there is none
        """The per-frame companion ``riesz`` / ``retract`` reuse -- the SF-T3 shared-frame data when
        tied (it depends on the point, not only on the frame), ``None`` otherwise. Computed ONCE per local model
        (the ``sweep`` pattern) rather than once per matvec; see ``docs/contributor/precompute_and_caching.md``."""
        if not self.groups:
            return None
        return sharing_module.fv_shared_frame_data(frame, centers, self.groups)

    def riesz(self, frame, coordinates, aux=None):
        """The Riesz map ``T* -> T``: the vector that represents the covector with these coordinates, its gauged
        coordinates ``Pi gamma`` (``Pi`` the orthogonal projection onto the gauged coordinates; onto the tied ones
        when shared). ``aux`` is this frame's :py:meth:`precompute` companion, which a shared geometry needs (a
        ``ValueError`` without it)."""
        if not self.groups:
            return tops.tv_orthogonal_gauge_projection(frame, coordinates)
        return tops.tv_orthogonal_gauge_projection(
            frame, coordinates, shared_data=_require_aux(aux, 'ManifoldGeometryOps.riesz'))

    def retract(self, frame, centers, coordinates, aux=None):
        """The manifold retraction of the point ``(frame, centers)`` along ``coordinates``: shift the doubled-rank
        embedding and truncate back to the frame ranks (the grouped ``t3svd`` when shared). ``aux`` is this frame's
        :py:meth:`precompute` companion; ``None`` recomputes it."""
        if not self.groups:
            return tops.tv_retract(frame, centers, coordinates)
        return tops.tv_retract(
            frame, centers, coordinates, shared_data=aux if aux is not None else self.precompute(frame, centers))

    def inner(self, a, b):
        """The coordinate ``<.,.>`` on tangents (Hilbert-Schmidt on an orthonormal, gauged frame),
        **per-element over the leading stacks** (``K+C``) -- shape = stack, a 0-d scalar unstacked,
        matching the uniform twin and the frontend ``MANIFOLD.inner``."""
        return cw.corewise_stack_dot(a, b, a[0][0].ndim - 2)     # Tucker coordinate core = stack+(nU, N)

    def point_norm_sq(self, x_cores):
        """``‖X‖²_HS`` -- the regularizer's objective term; **per-element over the stack ``C``**
        (shape = ``C``, a 0-d scalar unstacked). Exact for ANY point: left-orthogonalizes first
        (Tucker down-orth + one left TT sweep, no ``W`` factor -- negligible beside the misfit evaluation it
        always sits next to), then reads ``‖last TT core‖²``. The uniform twin does the same. The check-free
        fast path for a point known to be left-orthogonal is :py:func:`t3_left_orthogonal_norm_sq`."""
        tucker, tt = x_cores
        return t3_left_orthogonal_norm_sq(
            ragged_orth.t3_left_orthogonalize((tucker, tt_operations.tt_squash_tails(tt))))

    def point_tangent(self, frame, centers):
        """The point as a gauged tangent ``v_X`` at its frame -- the regularizer's gradient direction
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`). A frame of another form raises
        (structural)."""
        _require_frame_form(frame, ('ragged', 'manifold'), 'ManifoldGeometryOps.point_tangent')
        return fv_operations.fv_point_coordinates(centers)

    def point_data(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple:                # (B, G): the point as an oracle reads it, a ragged corewise frame
        """The point as an oracle reads it, a corewise frame: on the ragged layout the cores themselves. The
        optimizers sample a point with no local model through it (``backend.optimization.optimizers.point_objective``)."""
        return x_cores

    def zero_base_point(
            self,
            frame:  typ.Tuple,   # (D, U, L, R) -- a frame of this geometry: the STRUCTURE to copy
    ) -> typ.Tuple[
            typ.Tuple,           # (D, U, L, R) -- the canonical orthonormal frame at the zero tensor
            typ.Tuple,           # (Vc, Hc) -- the zero tensor's centers there: zeros
    ]:
        """The zero tensor as a base point with ``frame``'s ranks: the canonical frame there and zero centers --
        where the default Newton reference ``‖g(0)‖`` is evaluated (``newton_cg(g0_reference='zero')``). One seeded
        Haar Tucker factor per sharing group: :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_zero_point_frame`."""
        frame0 = fv_operations.fv_zero_point_frame(frame, self.groups)
        return frame0, padded_frames.fv_padded_centers(None, frame0)

    # ---- the padded start (the optimizers' start_base_point / padded_from / 'cone') ------------------------
    def with_frame(
            self,
            frame:  typ.Tuple,      # a frame of this layer at any structure
    ) -> 'ManifoldGeometryOps':     # this geometry: the ragged geometry holds no rank structure
        """The geometry at ``frame``'s structure."""
        return self

    def aligned_padded_frame(
            self,
            x0:                  typ.Tuple,                 # (tucker_cores, tt_cores): the point at the target ranks
            x_old:               typ.Optional[typ.Tuple],   # the old point's cores at minimal ranks (rank 0 allowed); None = the zero tensor
            project:             typ.Callable,              # project(frame, centers, hint) -> coordinates
            hint:                typ.Any,                   # opaque

            oversampling:        int   = ALIGN_OVERSAMPLING,
            oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
            max_passes:          int   = ALIGN_MAX_PASSES,
            tol:                 float = ALIGN_TOL,
            alternate:           bool  = ALIGN_ALTERNATE,
            seed:                int   = ZERO_FRAME_SEED,
            use_jit:             bool  = False,             # passed to the loop
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0
        typ.Tuple,                              # its centers (Vc, Hc): the old point's, zero-padded (zeros from the
                                                #   zero tensor)
        typ.Tuple[NDArray, ...],                # movements, one per pass, each shape=C
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing
    ]:
        """The aligned padded frame of ``x0`` from ``x_old``
        (:py:func:`~t3toolbox.backend.algebra.padded_frames.fv_aligned_padded_frame`), with its centers, as
        :py:meth:`base_point` returns them: the old point's centers zero-padded on every rank axis
        (:py:func:`~t3toolbox.backend.algebra.padded_frames.fv_padded_centers`). Every frame of the alignment keeps the
        old frame bitwise in its leading slots and ``x0`` has zero coordinates on the new slots, so these are centers
        of each pass's frame and of the aligned frame; from the zero tensor they are zeros. Each pass calls
        ``project(frame, centers, hint)`` with its frame's centers.

        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; the frame, centers and movements are
        those of ``timing=False``, bitwise."""
        tucker = tuple(int(B.shape[-2]) for B in x0[0])
        tt = (int(x0[1][0].shape[-3]),) + tuple(int(G.shape[-1]) for G in x0[1])
        point = x0 if x_old is None else x_old
        shape = tuple(int(B.shape[-1]) for B in point[0])
        old_tucker = np.array([B.shape[-2] for B in point[0]])
        old_tt = np.array([point[1][0].shape[-3]] + [G.shape[-1] for G in point[1]])
        if x_old is None or _structurally_zero(old_tucker, old_tt, 'aligned_padded_frame'):
            old = padded_frames.fv_empty_frame(shape, self.stack_shape(point), use_jax=tree_contains_jax(point))
            old_centers = None
        else:
            old, old_centers = self.base_point(x_old)
        options = dict(sharing=_sharing_labels(self.groups, len(tucker)), oversampling=oversampling,
                       oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol, alternate=alternate,
                       seed=seed, use_jit=use_jit)
        frame, movements, seconds = padded_frames._fv_aligned_padded_frame(
            old, tucker, tt, (hint, old_centers), _AtPaddedCenters(project, padded_frames.fv_padded_centers),
            **options, timing=timing)
        centers = padded_frames.fv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds

    def require_frame_structure(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores): the point
            frame:    typ.Tuple,   # a candidate frame of x_cores
    ) -> None:                     # raises ValueError unless `frame` has the structure of this geometry's frame at x_cores
        """Check ``frame``'s core shapes against the stores of ``x_cores``'s ranks (integers only; never orthogonalizes)."""
        if len(frame) == 4:                                                  # the given frame's own legs
            _require_boundary_legs_of_size_one(int(frame[2][0].shape[-3]), int(frame[3][-1].shape[-1]),
                                               'a given start frame')
        tucker = tuple(int(B.shape[-2]) for B in x_cores[0])
        tt = (int(x_cores[1][0].shape[-3]),) + tuple(int(G.shape[-1]) for G in x_cores[1])
        shape = tuple(int(B.shape[-1]) for B in x_cores[0])
        stores = ranks.compute_orthogonal_representation_ranks(shape, tucker, tt)
        expected = padded_frames._frame_core_shapes(shape, *stores, self.stack_shape(x_cores))
        if len(frame) != 4:
            raise ValueError('start frame: expected (down, up, left, right), got %d parts' % len(frame))
        for store, cores, shapes in zip(('down', 'up', 'left', 'right'), frame, expected):
            got = tuple(tuple(c.shape) for c in cores)
            if got != tuple(shapes):
                raise ValueError('start frame: the %s cores have shapes %r; the frame of this point (shape %r, Tucker '
                                 'ranks %r, TT ranks %r) has %r. Pass a frame of this point, e.g. the geometry\'s '
                                 'base_point(x) or its aligned padded frame' % (store, got, shape, tucker, tt,
                                                                                tuple(shapes)))

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------
    def curvature_precompute(
            self,
            frame:                       typ.Tuple,             # (D, U, L, R)
            centers:                     typ.Tuple,             # (Vc, Hc): the point's centers at the frame
            misfit_riemannian_gradient:  typ.Tuple,             # T: riesz of the misfit's derivative J^T omega^2 r
            aux:                         typ.Any,               # self.precompute(frame, centers)
            curvature_damping:           typ.Optional[float],   # RELATIVE to ||X||_HS; None -> DEFAULT_CURVATURE_DAMPING
    ) -> typ.Optional[ManifoldCurvatureData]:                # None iff the curvature term vanishes here (d = 1)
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
        cd = DEFAULT_CURVATURE_DAMPING if curvature_damping is None else float(curvature_damping)
        if not cd >= 0.0:
            raise ValueError('curvature_damping must be >= 0 (it is relative to ||X||_HS); got %r'
                             % (curvature_damping,))
        if len(frame[0]) == 1:
            return None
        if not self.groups:
            return _manifold_curvature_data(frame, centers, misfit_riemannian_gradient, cd)
        return _manifold_curvature_data(frame, centers, misfit_riemannian_gradient, cd,
                                        shared_data=aux if aux is not None else self.precompute(frame, centers))

    def lift(self, frame, coordinates, curvature_data):
        """Gauged (or not) coordinates -> raw core variations of the point's cores ``(D, G)``, ``theta_hat``, the lift
        of ``v`` (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`; tied -- one factor direction per
        sharing group -- on a shared geometry); stack ``K + C``."""
        return tops.tv_corewise_lift(frame, coordinates, curvature_data.lift_factors)

    def lift_transpose(self, frame, core_directions, curvature_data):
        """Raw core variations -> UNGAUGED coordinates, ``L^T y`` (the exact adjoint of :py:meth:`lift`)."""
        return tops.tv_corewise_lift_transpose(frame, core_directions, curvature_data.lift_factors)

    def tangential_curvature(self, frame, core_directions, curvature_data):
        """``K_{grad f} theta_hat``: the core-coordinate Hessian of ``theta -> <grad f, Phi(theta)>`` along the
        directions, at the point the curvature data holds -- the term that turns the ambient curvature into its normal
        part (:py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian_from_sweep`)."""
        return t3_linalg.t3_inner_product_corewise_hessian_from_sweep(
            curvature_data.z, curvature_data.point, core_directions, curvature_data.z_sweep)


@dc.dataclass(frozen=True, eq=False)
class CorewiseGeometryOps(ValueHashedFields):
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

    groups:  typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared

    def with_sharing(self, sharing, shape) -> 'CorewiseGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        return dc.replace(self, groups=canonical_groups(sharing, shape))

    def base_point(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple[
            typ.Tuple,             # (B, G): the point itself, its cores as two tuples
            None,                  # centers: a corewise frame has none
    ]:
        """The point as a corewise frame: the point ``(B, G)`` itself, as two tuples of cores; no centers."""
        tucker_cores, tt_cores = x_cores
        return (tuple(tucker_cores), tuple(tt_cores)), None

    def stack_shape(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple[int, ...]:      # C -- the frame/core stack (empty for a single tensor)
        """The point's frame stack ``C``. Which axes are the stack is a layout question, so it belongs
        to the geometry rather than to the caller (as :py:meth:`point_cores` does)."""
        return tuple(x_cores[0][0].shape[:-2])

    def point_cores(self, frame, centers):
        """The point ``X = (B, G)``: the frame itself (see :py:meth:`ManifoldGeometryOps.point_cores`); ``centers``
        is ``None`` here. Any other form raises (structural), the old four-store frame ``(B, G, G, G)`` above all,
        which would give ``G`` three times. ``point_tangent`` and ``retract`` read the frame through this member."""
        _require_frame_form(frame, ('ragged', 'corewise'), 'CorewiseGeometryOps.point_cores')
        return frame

    def precompute(self, frame, centers):
        """No per-frame companion on this geometry -- the tied mean needs only the static partition."""
        return None

    def riesz(self, frame, coordinates, aux=None):
        """The Riesz map: the identity (Euclidean core space), or the per-group mean when tied."""
        if not self.groups:
            return coordinates
        return sharing_module.fv_share_tucker_coordinates_corewise(coordinates, self.groups)

    def retract(self, frame, centers, coordinates, aux=None):
        """The additive retraction ``(B, G) += coordinates`` (mean-tied first when shared, which keeps
        tied-in giving tied-out; the group's factors come back as one aliased array)."""
        new = cw.corewise_add(self.point_cores(frame, centers), self.riesz(frame, coordinates))
        if not self.groups:
            return new
        return (t3_alias_tied_tucker_factors(new[0], self.groups), new[1])

    def inner(self, a, b):
        """The Euclidean coordinate ``<.,.>`` -- **per-element over the leading stacks** (shape =
        stack, a 0-d scalar unstacked), matching the uniform twin."""
        return cw.corewise_stack_dot(a, b, a[0][0].ndim - 2)     # Tucker core = stack+(n, N)

    def point_norm_sq(self, x_cores):
        """``Σ‖core_i‖²`` -- weight decay on the raw cores, **per-element over the stack ``C``**
        (shape = ``C``, a 0-d scalar unstacked)."""
        return cw.corewise_stack_dot(x_cores, x_cores, x_cores[0][0].ndim - 2)

    def point_tangent(self, frame, centers):
        """The cores ``(B, G)`` as a tangent (``X_ref = 0``)."""
        return self.point_cores(frame, centers)

    def point_data(
            self,
            x_cores:  typ.Tuple,   # (tucker_cores, tt_cores)
    ) -> typ.Tuple:                # (B, G): the point as an oracle reads it, base_point(x_cores)[0]
        """The point as an oracle reads it, a corewise frame: the cores themselves, which is :py:meth:`base_point`'s
        frame here (see :py:meth:`ManifoldGeometryOps.point_data`)."""
        return x_cores

    def zero_base_point(self, frame) -> None:
        """``None``: this geometry has no zero-point reference. The objective is multilinear in the cores,
        so the zero cores are a critical point of every corewise objective and the gradient there is exactly
        zero -- the default Newton reference on a corewise geometry is therefore the warm start."""
        return None

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------
    def curvature_precompute(self, frame, centers, misfit_riemannian_gradient, aux, curvature_damping):
        """``()``: the corewise exact Hessian is ``J^T omega^2 J + K_{A^T omega^2 r}`` (the full Hessian of
        ``f o Phi``), with no lift and no tangential term, so there is no per-frame data -- and nothing for a
        ``curvature_damping`` to damp (a non-``None`` value raises, rather than being silently ignored)."""
        if curvature_damping is not None:
            raise ValueError("curvature_damping has no effect on a corewise geometry (there is no lift to damp)")
        return ()

    def lift(self, frame, coordinates, curvature_data):
        """The identity: the corewise coordinates ARE raw core variations."""
        return coordinates

    def lift_transpose(self, frame, core_directions, curvature_data):
        """The identity (see :py:meth:`lift`)."""
        return core_directions

    def tangential_curvature(self, frame, core_directions, curvature_data) -> None:
        """``None``: no tangential term (the corewise Hessian is the plain Hessian of ``f o Phi``)."""
        return None


# --------------------------------------------------------------------------------------------------
# Uniform geometries -- the same two, at a FIXED rank whose masks are part of the geometry's data
# --------------------------------------------------------------------------------------------------
def _var_masks_for(
        var_masks:  typ.Tuple,   # the held (gauge-shifted) coordinate masks, each (d,)+C+(size,); HOST numpy
        var_sc:     typ.Tuple,   # a bare coordinate (or core) supercore pair, stack K + C
) -> typ.Tuple:                  # the masks, broadcast (constant) over K -- themselves when K = ()
    """The held coordinate masks for a pair that may carry a tangent stack ``K`` ahead of the frame stack
    ``C`` (a stack of trial tangents in the exact Hessian's matvecs). Host numpy: static structure."""
    frame_stack = var_masks[0].shape[1:-1]
    var_stack = var_sc[0].shape[1:-2]
    if tuple(var_stack) == tuple(frame_stack):
        return var_masks
    return ufv_masking._masks_over_stack(var_masks, frame_stack, var_stack)


def _uniform_lift_sigma_min(
        lift_factors:  fv_operations.LiftFactors,   # supercore-valued (ufv_[tied_]lift_factors), stack C
        frame_masks:   typ.Tuple,                   # the frame's (down, up, left, right) masks; HOST bool
) -> NDArray:                                       # shape=C: the smallest REAL singular value the lift inverts
    """The uniform twin of :py:func:`_lift_sigma_min`: the minimum over every REAL singular value of the
    Tucker factors ``S_i^T`` of the modes the lift does not tie, the bond factors ``T_i`` and -- at a shared point --
    each nontrivial group's spectrum ``s_g`` in place of its modes' own, per frame element. A padded slot's (or
    padded level's) singular value is 0 or roundoff by construction and must not count, or every point of a
    varying-rank stack would report 0: the real count of each spectrum is ``min`` of its matrix's real dimensions,
    read off the host masks (``min(sum_i nU_i, nD)`` for a group's stacked ``M_g``)."""
    down, up, left, right = frame_masks
    q_tucker = np.minimum(np.sum(up, axis=-1), np.sum(down, axis=-1))                     # (d,)+C
    q_bond = np.minimum(np.sum(left[1:-1], axis=-1), np.sum(right[1:-1], axis=-1))        # (d-1,)+C
    xnp, _, _ = get_backend(True, tree_contains_jax(lift_factors.tucker_svals))
    groups = () if lift_factors.shared_data is None else \
        sharing_module.nontrivial_groups(lift_factors.shared_data.groups)
    for group in groups:                                     # a tied mode's own S_i^T is never inverted
        q_tucker[list(group)] = 0
    spectra = [(lift_factors.tucker_svals, q_tucker)]
    if q_bond.shape[0] > 0:
        spectra.append((lift_factors.bond_svals, q_bond))
    for gi, group in enumerate(groups):                      # s_g, one "slot": (1,)+C+(q,)
        s_g = lift_factors.shared_data.svd_s[gi]
        real, _ = ufv_operations._real_group_levels(frame_masks, group, s_g.shape[-1])
        spectra.append((s_g[None], np.sum(real, axis=-1)[None]))
    sigma_min = None
    for s, q in spectra:
        real = np.arange(s.shape[-1]) < q[..., None]                                       # (slots,)+C+(k,)
        s_min = xnp.min(xnp.min(xnp.where(real, s, xnp.inf), axis=-1), axis=0)             # over values, slots
        sigma_min = s_min if sigma_min is None else xnp.minimum(sigma_min, s_min)
    return sigma_min


def _uniform_manifold_curvature_data(
        frame_data:                  typ.Tuple,   # uniform frame .data -- an orthogonal frame, stack C
        centers:                     typ.Tuple,   # (Vc_sc, Hc_sc): the point's centers at the frame
        misfit_riemannian_gradient:  typ.Tuple,   # bare gauged coordinate supercore pair of grad f, stack C
        curvature_damping:           float,       # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        shared_data:                 typ.Optional[sharing_module.SharedFrameData] = None,   # shared: the UNIFORM companion
) -> ManifoldCurvatureData:
    """:py:meth:`UniformManifoldGeometryOps.curvature_precompute`'s body (no ``d = 1`` shortcut): the uniform
    lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors`; with ``shared_data`` the TIED ones,
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`, and ``misfit_riemannian_gradient``
    the tied gradient),
    the point's cores (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`, the layout of the lift's
    output), ``grad f`` as a doubled-rank uniform T3 ``z`` (masked once) and its inner-product sweep against the point,
    and the real-slot ``sigma_min``. The fields are the ragged :py:class:`ManifoldCurvatureData`'s, supercore-valued;
    ``point`` and ``z`` are plain-UT3 ``.data`` (their masks ride as static structure under jax). The frame's
    boundary legs must have size 1, as for the ragged twin."""
    if shared_data is None:
        lift_factors = ufv_operations.ufv_lift_factors(frame_data, centers, curvature_damping,
                                                       who='UniformManifoldGeometryOps.curvature_precompute')
    else:
        lift_factors = ufv_operations.ufv_tied_lift_factors(frame_data, centers, curvature_damping, shared_data)
    coordinates = (misfit_riemannian_gradient[0], misfit_riemannian_gradient[1], tuple(frame_data[4]),
                  ufv_masking.ufv_coordinate_masks(frame_data[5]))
    z = utv_ops.utv_to_ut3(frame_data, coordinates)
    z = tuple(ut3_masking.ut3_apply_masks(z)) + (z[2], z[3])
    point = ufv_operations.ufv_point_cores(frame_data, centers)
    z_sweep = ut3_linalg.ut3_precompute_inner_product_sweep(z, point)
    return ManifoldCurvatureData(lift_factors, point, z, z_sweep,
                                 _uniform_lift_sigma_min(lift_factors, frame_data[5]))


@dc.dataclass(frozen=True, eq=False)
class UniformManifoldGeometryOps(ValueHashedFields):
    """The uniform **manifold** geometry at a fixed rank -- the raw-supercore twin of
    :py:data:`t3toolbox.manifold.MANIFOLD` on uniform data.

    The uniform layer's optimizer state is a bare ``(tucker_supercore, tt_supercore)`` pair, so the rank
    structure the operations need -- the mode ``shape``, the plain-UT3 ``masks``, and the coordinate
    ``var_masks`` -- lives here instead, loop-invariant and value-hashed
    (``docs/uniform_backend_jit_recipe.md``: hold the masks as state, trace only the supercores). Build
    it from the point you are about to optimize with :py:meth:`from_point`, or -- with a frame of that point
    already in hand, as the frontend local model has -- with :py:meth:`from_frame` (the same geometry, no
    re-orthogonalization).

    The uniform layer requires a **minimal-rank** start (:py:func:`~t3toolbox.backend.optimization.uniform_fitting.uniform_minimal`):
    from a non-minimal frame the retraction truncates to the realizable rank, which no longer matches the
    fixed masks held here."""

    shape:      typ.Tuple[int, ...]   # the mode sizes
    masks:      typ.Tuple             # plain-UT3 rank masks (tucker_edge_mask, tt_edge_mask); HOST numpy
    var_masks:  typ.Tuple             # coordinate masks (down, up, frame_left[:-1], frame_right[1:]); HOST numpy
    groups:     typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared

    @classmethod
    def from_point(
            cls,
            x0_data:  typ.Tuple,                              # UniformTuckerTensorTrain.data = (tk_sc, tt_sc, shape, masks)
            sharing:  typ.Optional[typ.Sequence] = None,      # len=d group labels; None = unshared
    ) -> 'UniformManifoldGeometryOps':
        """The geometry at ``x0``'s fixed rank. The coordinate masks come from ``x0``'s orthogonal
        representation (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations`),
        which is where the SVD-prefix mask contract is established -- do not build them by hand
        (``docs/contributor/uniform_svd_prefix_orthogonalization.md``).

        **``x0`` must have minimal ranks** (with ``sharing``, the shared notion), checked structurally from its host
        masks: from a non-minimal point the retraction truncates to the realizable rank, which no longer matches the
        masks held here, so an optimizer's next step would desync mid-run. Reduce it first with
        :py:func:`~t3toolbox.backend.optimization.uniform_fitting.uniform_minimal` (the same tensor). A local model at a
        non-minimal point (which is never retracted) builds its geometry from the frame in hand with
        :py:meth:`from_frame`, which does not check."""
        _tk_sc, _tt_sc, shape, base_masks = x0_data
        require_concrete_masks(*base_masks)
        tucker_ranks, tt_ranks = (np.asarray(m).sum(axis=-1) for m in base_masks)
        _require_boundary_legs_of_size_one(int(np.max(tt_ranks[0], initial=0)), int(np.max(tt_ranks[-1], initial=0)),
                                           'UniformManifoldGeometryOps.from_point')
        min_tucker, min_tt = ranks.compute_minimal_ranks(tuple(shape), tucker_ranks, tt_ranks, sharing=sharing)
        if not (np.array_equal(tucker_ranks, np.asarray(min_tucker)) and np.array_equal(tt_ranks, np.asarray(min_tt))):
            raise ValueError(
                'UniformManifoldGeometryOps.from_point requires a minimal-rank point (Tucker ranks %s, TT ranks %s; '
                'minimal: %s, %s%s): a non-minimal nominal rank is unrealizable and would desync the retraction from the '
                'held masks mid-optimization. Reduce it first: uniform_minimal(x0%s); or, for a local model at this '
                'point, build the geometry with from_frame'
                % (tucker_ranks.tolist(), tt_ranks.tolist(), np.asarray(min_tucker).tolist(), np.asarray(min_tt).tolist(),
                   '; with sharing, the shared notion' if sharing is not None else '',
                   ', sharing=...' if sharing is not None else ''))
        _frame, coordinate_data = ufv_conversions.ut3_orthogonal_representations(x0_data)
        return cls(tuple(shape), readonly_mask_copies(base_masks), readonly_mask_copies(coordinate_data[3]),
                   canonical_groups(sharing, tuple(shape)))

    @classmethod
    def from_frame(
            cls,
            frame_data:   typ.Tuple,                          # uniform frame .data = (D, U, L, R, shape, masks)
            plain_masks:  typ.Tuple,                          # the point's plain-UT3 (tucker, tt) masks; HOST bool
            sharing:      typ.Optional[typ.Sequence] = None,  # len=d group labels; None = unshared
    ) -> 'UniformManifoldGeometryOps':
        """The geometry at the fixed rank of a frame already in hand -- :py:meth:`from_point` without the
        orthogonalization. The coordinate masks are the frame's own, gauge-shifted
        (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`): the frame IS the orthogonal
        representation ``from_point`` would recompute, so the two agree whenever ``frame_data`` is the frame
        of a point with ``plain_masks`` (one sweep, a few SVDs and a TT orthogonalization saved per call).

        For a caller that already holds the frame -- a local model building its backend geometry once per
        frame -- rather than a point."""
        left, right = (np.asarray(m).sum(axis=-1) for m in (frame_data[5][2][0], frame_data[5][3][-1]))
        _require_boundary_legs_of_size_one(int(np.max(left, initial=0)), int(np.max(right, initial=0)),
                                           'a given start frame')                 # the frame's own legs: rL[0], rR[d]
        shape = tuple(frame_data[4])
        return cls(shape, readonly_mask_copies(plain_masks),
                   readonly_mask_copies(ufv_masking.ufv_coordinate_masks(frame_data[5])),
                   canonical_groups(sharing, shape))

    def with_sharing(self, sharing) -> 'UniformManifoldGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        return dc.replace(self, groups=canonical_groups(sharing, self.shape))

    @property
    def n_stack(self) -> int:
        """``|C|``, the frame stack rank (0 for a single tensor). The tucker edge mask is
        ``(d,) + C + (n,)``, so the stack is everything between."""
        return self.masks[0].ndim - 2

    def _variations(self, var_sc):
        """A bare coordinate supercore pair as full coordinate ``.data`` (the masks are ours to supply),
        broadcast over a tangent stack ``K`` when the pair carries one (``K + C`` at a ``C`` frame)."""
        return (var_sc[0], var_sc[1], self.shape, _var_masks_for(self.var_masks, var_sc))

    def base_point(
            self,
            x_sc:  typ.Tuple,   # bare (tucker_supercore, tt_supercore) at this geometry's rank
    ) -> typ.Tuple[
            typ.Tuple,          # uniform frame .data = (down, up, left, right, shape, masks)
            typ.Tuple,          # centers (Vc_sc, Hc_sc): the supercores of the centers (as the ragged)
    ]:
        """The point ``x_sc`` as a frame and its centers (:py:meth:`ManifoldGeometryOps.base_point`): the orthonormal
        frame, using this geometry's held shape and rank masks, and the two supercores of the second result of
        ``ut3_orthogonal_representations`` (its shape and masks are the frame's), the form
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual` takes. A frame (or a full
        uniform T3 ``.data``) in place of the bare pair raises (structural)."""
        _require_point_cores(x_sc, 2, 'UniformManifoldGeometryOps.base_point')
        frame, coordinates = ufv_conversions.ut3_orthogonal_representations(
            (x_sc[0], x_sc[1], self.shape, self.masks))
        return frame, (coordinates[0], coordinates[1])

    def stack_shape(
            self,
            x_sc:  typ.Tuple,      # bare (tucker_supercore, tt_supercore)
    ) -> typ.Tuple[int, ...]:      # C -- the frame/core stack (empty for a single tensor)
        """The point's frame stack ``C``. The uniform Tucker supercore is ``(d,) + C + (nD, N)``."""
        return tuple(x_sc[0].shape[1:-2])

    def point_cores(self, frame_data, centers):
        """The point's cores as a bare supercore pair (the first two of
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`). A frame of another form raises
        (structural)."""
        _require_frame_form(frame_data, ('uniform', 'manifold'), 'UniformManifoldGeometryOps.point_cores')
        return ufv_operations.ufv_point_cores(frame_data, centers)[:2]

    def precompute(self, frame_data, centers):
        """The per-frame SF-T3 companion when tied, ``None`` otherwise (see
        :py:meth:`ManifoldGeometryOps.precompute`)."""
        if not self.groups:
            return None
        return sharing_module.ufv_shared_frame_data(frame_data, centers, self.groups)

    def riesz(self, frame_data, var_sc, aux=None):
        """The Riesz map ``Pi`` (see :py:meth:`ManifoldGeometryOps.riesz`; the tied post-pass when shared, which
        needs ``aux``, this frame's :py:meth:`precompute` companion); bare pair in and out."""
        coordinates = self._variations(var_sc)
        if not self.groups:
            gauged = utv_ops.utv_orthogonal_gauge_projection(frame_data, coordinates)
        else:
            gauged = utv_ops.utv_orthogonal_gauge_projection(
                frame_data, coordinates, shared_data=_require_aux(aux, 'UniformManifoldGeometryOps.riesz'))
        return (gauged[0], gauged[1])

    def retract(self, frame_data, centers, var_sc, aux=None):
        """The manifold retraction of the point ``(frame_data, centers)`` (the tied embedding + grouped SVD when
        shared); bare pair out."""
        coordinates = self._variations(var_sc)
        if not self.groups:
            new_x = utv_ops.utv_retract(frame_data, centers, coordinates)
        else:
            new_x = utv_ops.utv_retract(
                frame_data, centers, coordinates,
                shared_data=aux if aux is not None else self.precompute(frame_data, centers))
        return (new_x[0], new_x[1])

    def inner(self, a_sc, b_sc):
        """The MASKED coordinate ``<.,.>`` over bare coordinate pairs, so padding is never summed;
        **per-element over the leading stacks** (``K + C``), as the ragged twin."""
        return utv_ops.utv_corewise_inner(self._variations(a_sc), self._variations(b_sc), a_sc[0].ndim - 3)

    def point_norm_sq(self, x_sc):
        """``‖X‖² = ‖v_X‖²`` in the masked coordinate metric."""
        v_x = self.point_tangent(*self.base_point(x_sc))
        return self.inner(v_x, v_x)

    def point_tangent(self, frame_data, centers):
        """The point as a gauged tangent ``v_X`` at its frame
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_coordinates`). A frame of another form raises
        (structural)."""
        _require_frame_form(frame_data, ('uniform', 'manifold'), 'UniformManifoldGeometryOps.point_tangent')
        return ufv_operations.ufv_point_coordinates(centers)

    def point_data(
            self,
            x_sc:  typ.Tuple,   # bare (tucker_supercore, tt_supercore) at this geometry's rank
    ) -> typ.Tuple:             # (B_sc, G_sc, shape, masks): the point's UniformTuckerTensorTrain.data
        """The point as an oracle reads it, a uniform corewise frame: the bare pair with this geometry's ``shape`` and
        point ``masks`` (the plain-UT3 masks, never the frame's), which the bare pair does not carry. The optimizers
        sample a point with no local model through it (``backend.optimization.optimizers.point_objective``); a point retracted from
        this geometry's frame keeps its ranks, so these masks are its own."""
        return (x_sc[0], x_sc[1], self.shape, self.masks)

    def zero_base_point(
            self,
            frame_data:  typ.Tuple,   # uniform frame .data of this geometry: the STRUCTURE to copy
    ) -> typ.Tuple[
            typ.Tuple,                # uniform frame .data at the zero tensor (the template's masks)
            typ.Tuple,                # (Vc_sc, Hc_sc): the zero tensor's centers there, zeros
    ]:
        """The zero tensor as a base point: the canonical frame there and zero centers (see
        :py:meth:`ManifoldGeometryOps.zero_base_point`). The frame's real blocks are the ragged construction's, so
        the reference is layer-independent: :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_zero_point_frame`.
        Host-side and eager."""
        frame0 = ufv_operations.ufv_zero_point_frame(frame_data, self.groups)
        return frame0, uniform_padded_frames.ufv_padded_centers(None, frame0)

    # ---- the padded start (the optimizers' start_base_point / padded_from / 'cone') ------------------------
    def with_frame(
            self,
            frame_data:  typ.Tuple,          # uniform frame .data at any widths and masks (a block-layout frame too)
    ) -> 'UniformManifoldGeometryOps':       # the geometry at that frame's structure, this geometry's groups
        """The geometry whose coordinate masks are ``frame_data``'s own (``from_frame`` with its down and left masks)."""
        return dc.replace(self.from_frame(frame_data, (frame_data[5][0], frame_data[5][2])), groups=self.groups)

    def aligned_padded_frame(
            self,
            x0:                  typ.Tuple,                 # bare (tucker_supercore, tt_supercore) at this geometry's masks
            x_old:               typ.Optional[typ.Tuple],   # the old point's full .data at minimal ranks (rank 0 allowed); None = the zero tensor

            project:             typ.Callable,              # project(frame_data, centers, hint) -> coordinates (stable under use_jit)
            hint:                typ.Any,                   # opaque

            oversampling:        int   = ALIGN_OVERSAMPLING,
            oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
            max_passes:          int   = ALIGN_MAX_PASSES,
            tol:                 float = ALIGN_TOL,
            alternate:           bool  = ALIGN_ALTERNATE,
            seed:                int   = ZERO_FRAME_SEED,
            use_jit:             bool  = False,             # passed to the loop (the whole-loop jit)
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0 at the widths of self.var_masks, prefix masks
        typ.Tuple,                              # its centers (Vc_sc, Hc_sc): the old point's, zero-padded (zeros from
                                                #   the zero tensor)
        NDArray,                                # movements, (max_passes,)+C, NaN after the last pass
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing, and
                                                #   under use_jit
    ]:
        """The aligned padded frame of ``x0`` from ``x_old``
        (:py:func:`~t3toolbox.backend.algebra.uniform_padded_frames.ufv_aligned_padded_frame`), with its centers as the two
        supercores :py:meth:`base_point` returns: the old point's centers in the leading real slots, zeros elsewhere
        (zeros from the zero tensor; :py:func:`~t3toolbox.backend.algebra.uniform_padded_frames.ufv_padded_centers`), as
        on the ragged layout (:py:meth:`ManifoldGeometryOps.aligned_padded_frame`), which also says what ``project``
        receives.

        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; under ``use_jit`` the whole loop is
        one program and the fourth element is ``None`` then too. The frame, centers and movements are those of
        ``timing=False``, bitwise."""
        tucker, tt = (np.asarray(m).sum(axis=-1) for m in self.masks)
        C = self.stack_shape(x0)
        N = int(x0[0].shape[-1])
        old_centers = None
        if x_old is None:
            old = uniform_padded_frames.ufv_empty_frame(self.shape, N, C, use_jax=tree_contains_jax(x0))
        else:
            old_tucker, old_tt = (np.asarray(m).sum(axis=-1) for m in x_old[3])
            if _structurally_zero(old_tucker, old_tt, 'aligned_padded_frame'):
                old = uniform_padded_frames.ufv_empty_frame(tuple(x_old[2]), int(x_old[0].shape[-1]),
                                                            tuple(x_old[0].shape[1:-2]),
                                                            use_jax=tree_contains_jax(x_old[:2]))
            else:
                old, old_centers = ufv_conversions.ut3_orthogonal_representations(x_old)
        widths = tuple(int(m.shape[-1]) for m in self.var_masks)
        options = dict(sharing=_sharing_labels(self.groups, len(self.shape)), oversampling=oversampling,
                       oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol, alternate=alternate,
                       seed=seed, use_jit=use_jit)
        frame, movements, seconds = uniform_padded_frames._ufv_aligned_padded_frame(
            old, tucker, tt, (hint, old_centers),
            _AtPaddedCenters(project, uniform_padded_frames.ufv_padded_centers), widths, **options, timing=timing)
        centers = uniform_padded_frames.ufv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds

    def require_frame_structure(
            self,
            x_cores:  typ.Tuple,   # bare (tucker_supercore, tt_supercore) at this geometry's masks
            frame:    typ.Tuple,   # a candidate frame .data of x_cores
    ) -> None:                     # raises ValueError unless `frame` has the structure of this geometry's frame at x_cores
        """Check ``frame`` against the held structure: its coordinate masks, boundary bonds, shape and widths (no orthogonalization)."""
        fix = ('Pass a frame of this point at this geometry\'s level: its base_point(x), or its aligned padded frame '
               '(compacted to the level widths)')
        if len(frame) != 6:
            raise ValueError('start frame: expected uniform frame data (down, up, left, right, shape, masks), got %d '
                             'parts. %s' % (len(frame), fix))
        D, U, L, R, shape, masks = frame
        require_concrete_masks(*masks)
        if tuple(shape) != tuple(self.shape):
            raise ValueError('start frame: shape %r, the geometry\'s %r. %s' % (tuple(shape), self.shape, fix))
        names = ('down', 'up', 'left', 'right')
        for name, got, want in zip(names, ufv_masking.ufv_coordinate_masks(masks), self.var_masks):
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
    def curvature_precompute(
            self,
            frame_data:                  typ.Tuple,             # uniform frame .data = (D, U, L, R, shape, masks)
            centers:                     typ.Tuple,             # (Vc_sc, Hc_sc): the point's centers at the frame
            misfit_riemannian_gradient:  typ.Tuple,             # T, bare pair: riesz of the misfit's J^T omega^2 r
            aux:                         typ.Any,               # self.precompute(frame_data, centers)
            curvature_damping:           typ.Optional[float],   # RELATIVE to ||X||_HS; None -> DEFAULT_CURVATURE_DAMPING
    ) -> typ.Optional[ManifoldCurvatureData]:                # None iff the curvature term vanishes here (d = 1)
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
        cd = DEFAULT_CURVATURE_DAMPING if curvature_damping is None else float(curvature_damping)
        if not cd >= 0.0:
            raise ValueError('curvature_damping must be >= 0 (it is relative to ||X||_HS); got %r'
                             % (curvature_damping,))
        if frame_data[0].shape[0] == 1:
            return None
        if not self.groups:
            return _uniform_manifold_curvature_data(frame_data, centers, misfit_riemannian_gradient, cd)
        return _uniform_manifold_curvature_data(
            frame_data, centers, misfit_riemannian_gradient, cd,
            shared_data=aux if aux is not None else self.precompute(frame_data, centers))

    def lift(self, frame_data, var_sc, curvature_data):
        """Coordinates -> raw core variations of the point's cores ``(D, G)``, ``theta_hat``, the lift of ``v``, on bare
        supercore pairs (stack ``K + C``): :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift`, masked on
        entry with the frame's coordinate masks and re-masked on exit with the point's masks, in the layout of
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`."""
        stack = var_sc[0].shape[1:-2]
        coordinates = (var_sc[0], var_sc[1], tuple(frame_data[4]),
                      ufv_masking.ufv_coordinate_masks_over_stack(frame_data[5], frame_data[0].shape[1:-2], stack))
        out = utv_ops.utv_corewise_lift(frame_data, coordinates, curvature_data.lift_factors)
        return (out[0], out[1])

    def lift_transpose(self, frame_data, core_var_sc, curvature_data):
        """Raw core variations -> UNGAUGED coordinates, ``L^T y`` (the exact adjoint of :py:meth:`lift`), on bare
        supercore pairs: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift_transpose`."""
        out = utv_ops.utv_corewise_lift_transpose(
            frame_data, (core_var_sc[0], core_var_sc[1]) + tuple(curvature_data.point[2:]),
            curvature_data.lift_factors)
        return (out[0], out[1])

    def tangential_curvature(self, frame_data, core_directions, curvature_data):
        """``K_{grad f} theta_hat`` at the point the curvature data holds, on bare supercore pairs: the uniform T3-T3
        two-hole (:py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep`), which
        masks ``z``, the point and ``theta_hat`` with their masks and re-masks its output."""
        return ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep(
            curvature_data.z, curvature_data.point, core_directions, curvature_data.z_sweep)


def _uniform_additive_retraction(
        point_sc:  typ.Tuple,   # bare (B_sc, G_sc): (d,)+C+(n, N), (d,)+C+(rL, n, rR)
        var_sc:    typ.Tuple,   # bare (B_dot, G_dot), the same with a direction stack K before C: (d,)+K+C+...
        statics:   typ.Tuple,   # the point's (shape, masks), masks stack C
) -> typ.Tuple:                 # bare (B_sc + B_dot, G_sc + G_dot), stack K + C
    """The uniform corewise retraction ``cores += coordinates`` on bare supercore pairs. The supercores lead with the site
    axis ``d`` and the stack is inside, so a direction stack ``K`` cannot broadcast against the point by plain
    broadcasting (it would align ``d`` with ``K``): the point gets ``len(K)`` size-1 axes after ``d``, and the ``K``
    directions share the one point. The result is a new point, masked with the point's masks."""
    n_K = var_sc[0].ndim - point_sc[0].ndim
    xnp, _, _ = get_backend(True, tree_contains_jax(tuple(point_sc) + tuple(var_sc)))
    lift = lambda P: P.reshape(P.shape[:1] + (1,) * n_K + P.shape[1:])   # (d,)+C+... -> (d,)+(1,)*n_K+C+...
    real = _supercore_real_slots(ut3_masking.ut3_apply_masks, point_sc, statics)
    return tuple(xnp.where(lift(m), lift(P) + dP, xnp.zeros((), dtype=dP.dtype))
                 for P, dP, m in zip(point_sc, var_sc, real))


@dc.dataclass(frozen=True, eq=False)
class UniformCorewiseGeometryOps(ValueHashedFields):
    """The uniform **corewise** geometry at a fixed rank -- the raw-supercore twin of
    :py:data:`t3toolbox.manifold.COREWISE` on uniform data.

    As :py:class:`CorewiseGeometryOps`: the frame is the point, no gauge, additive retraction; and as
    :py:class:`UniformManifoldGeometryOps`, the rank structure is held here because the optimizer state
    is a bare supercore pair. The frame is the point's ``UniformTuckerTensorTrain.data``,
    ``(B_sc, G_sc, shape, masks)``, which the engine reads as a uniform corewise call. The coordinate masks are a pure
    derivation of the plain masks here, so ``from_point`` needs no orthogonalization."""

    shape:   typ.Tuple[int, ...]   # the mode sizes
    masks:   typ.Tuple             # plain-UT3 rank masks (tucker_edge_mask, tt_edge_mask); HOST numpy
    groups:  typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared

    @classmethod
    def from_point(
            cls,
            x0_data:  typ.Tuple,                          # UniformTuckerTensorTrain.data
            sharing:  typ.Optional[typ.Sequence] = None,  # len=d group labels; None = unshared
    ) -> 'UniformCorewiseGeometryOps':
        """The geometry at ``x0``'s fixed rank."""
        _tk_sc, _tt_sc, shape, base_masks = x0_data
        return cls(tuple(shape), readonly_mask_copies(base_masks), canonical_groups(sharing, tuple(shape)))

    def with_sharing(self, sharing) -> 'UniformCorewiseGeometryOps':
        """This geometry restricted to tied Tucker factors (``sharing=None`` gives it back unshared)."""
        return dc.replace(self, groups=canonical_groups(sharing, self.shape))

    @property
    def n_stack(self) -> int:
        """``|C|``, the frame stack rank (see :py:attr:`UniformManifoldGeometryOps.n_stack`)."""
        return self.masks[0].ndim - 2

    @property
    def var_masks(self) -> typ.Tuple:
        """The masks of a core direction ``(B_dot, G_dot)`` at the point, in the coordinate-mask form
        ``(down, up, left[:-1], right[1:])`` with up = down and right = left: the point's Tucker mask on ``B_dot``'s
        rank axis, its TT masks on ``G_dot``'s bonds. A pure derivation of :py:attr:`masks`, so it is a property
        rather than a stored field."""
        tucker_mask, tt_mask = self.masks
        return ufv_masking.ufv_coordinate_masks((tucker_mask, tucker_mask, tt_mask, tt_mask))

    def _variations(self, var_sc):
        return (var_sc[0], var_sc[1], self.shape, _var_masks_for(self.var_masks, var_sc))

    def base_point(
            self,
            x_sc:  typ.Tuple,   # bare (tucker_supercore, tt_supercore)
    ) -> typ.Tuple[
            typ.Tuple,          # the point's .data = (B_sc, G_sc, shape, masks)
            None,               # centers: a corewise frame has none
    ]:
        """The point as a corewise frame: the point itself, ``(B_sc, G_sc, shape, masks)`` with this geometry's shape and plain
        masks (a ``UniformTuckerTensorTrain.data``); no centers."""
        return (x_sc[0], x_sc[1], self.shape, self.masks), None

    def stack_shape(
            self,
            x_sc:  typ.Tuple,      # bare (tucker_supercore, tt_supercore)
    ) -> typ.Tuple[int, ...]:      # C -- the frame/core stack (empty for a single tensor)
        """The point's frame stack ``C``. The uniform Tucker supercore is ``(d,) + C + (nD, N)``."""
        return tuple(x_sc[0].shape[1:-2])

    def point_cores(self, frame_data, centers):
        """The bare supercore pair ``(B, G)``: the frame's two supercores; ``centers`` is ``None`` here. Any other form
        raises (structural): the old six-element frame ``(B, G, G, G, shape, masks)`` among them. ``point_tangent`` and
        ``retract`` read the frame through this member."""
        _require_frame_form(frame_data, ('uniform', 'corewise'), 'UniformCorewiseGeometryOps.point_cores')
        return (frame_data[0], frame_data[1])

    def precompute(self, frame_data, centers):
        """No per-frame companion on this geometry."""
        return None

    def riesz(self, frame_data, var_sc, aux=None):
        """The Riesz map: the identity (Euclidean core space), or the per-group mean when tied; a new direction, so
        its padding is selected to zero."""
        if self.groups:
            var_sc = sharing_module.ufv_share_tucker_coordinates_corewise(self._variations(var_sc), self.groups)[:2]
        return _select_real_slots(ufv_masking.ufv_apply_coordinates_masks, var_sc[:2], self._variations(var_sc)[2:])

    def retract(self, frame_data, centers, var_sc, aux=None):
        """The additive retraction (mean-tied first when shared, which keeps tied-in giving tied-out)."""
        return _uniform_additive_retraction(self.point_cores(frame_data, centers), self.riesz(frame_data, var_sc),
                                            (self.shape, self.masks))

    def inner(self, a_sc, b_sc):
        """The MASKED coordinate ``<.,.>`` (the Euclidean metric here), per-element over ``K + C``."""
        return utv_ops.utv_corewise_inner(self._variations(a_sc), self._variations(b_sc), a_sc[0].ndim - 3)

    def point_norm_sq(self, x_sc):
        """``Σ‖core_i‖²`` in the masked coordinate metric -- weight decay."""
        return self.inner(x_sc, x_sc)

    def point_tangent(self, frame_data, centers):
        """The cores ``(B, G)`` as a tangent."""
        return self.point_cores(frame_data, centers)

    def point_data(
            self,
            x_sc:  typ.Tuple,   # bare (tucker_supercore, tt_supercore)
    ) -> typ.Tuple:             # (B_sc, G_sc, shape, masks): base_point(x_sc)[0]
        """The point as an oracle reads it: the bare pair with this geometry's shape and masks, which is
        :py:meth:`base_point`'s frame here (see :py:meth:`UniformManifoldGeometryOps.point_data`)."""
        return (x_sc[0], x_sc[1], self.shape, self.masks)

    def zero_base_point(self, frame_data) -> None:
        """``None``: no zero-point reference on a corewise geometry (see
        :py:meth:`CorewiseGeometryOps.zero_base_point`)."""
        return None

    # ---- the exact Hessian (hessian='exact' only) -------------------------------------------------
    def curvature_precompute(self, frame_data, centers, misfit_riemannian_gradient, aux, curvature_damping):
        """``()``, as :py:meth:`CorewiseGeometryOps.curvature_precompute` (no lift, no tangential term; a
        non-``None`` ``curvature_damping`` raises). Shared (``groups``) as well: the exact Hessian is then the
        per-group mean of the plain one (the Riesz map applied to it), with nothing per frame."""
        if curvature_damping is not None:
            raise ValueError("curvature_damping has no effect on a corewise geometry (there is no lift to damp)")
        return ()

    def lift(self, frame_data, var_sc, curvature_data):
        """The identity: the corewise coordinates ARE raw core variations (the kind's two-hole masks them)."""
        return var_sc

    def lift_transpose(self, frame_data, core_var_sc, curvature_data):
        """The identity (see :py:meth:`lift`)."""
        return core_var_sc

    def tangential_curvature(self, frame_data, core_directions, curvature_data) -> None:
        """``None``: no tangential term (the corewise Hessian is the plain Hessian of ``f o Phi``)."""
        return None


if jax_available:
    import jax

    # The curvature data is a jax pytree whose arrays are all LEAVES (the lift factors, the point's cores, grad f's
    # doubled-rank cores and its sweep, sigma_min); the aux is the value-hashed static skeleton of `partition_static`, which
    # keeps any static structure static (a uniform twin's shape ints and host masks) -- so a new frame, gradient
    # or damping changes leaf values only, never the jit cache key.
    def _flatten_curvature_data(c):
        return partition_static((c.lift_factors, c.point, c.z, c.z_sweep, c.sigma_min))

    def _unflatten_curvature_data(skeleton, children):
        return ManifoldCurvatureData(*rebuild_static(children, skeleton))

    jax.tree_util.register_pytree_node(ManifoldCurvatureData, _flatten_curvature_data, _unflatten_curvature_data)
