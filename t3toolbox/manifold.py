# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The geometries: ``MANIFOLD`` (the fixed-rank manifold), ``COREWISE`` (the flat core space), and
``shared(MANIFOLD, sharing)``, ``shared(COREWISE, sharing)`` (tied Tucker factors).

A geometry is three choices: how a frame is put at a point (``base_point``), the metric (``inner``, ``norm``, the Riesz
map ``riesz``) and the retraction. The objects the manifold geometries act on (``T3Frame``, ``T3BasePoint``,
``T3Tangent``, ``T3Cotangent``) are in :py:mod:`t3toolbox.tangent_vectors`, their uniform twins in
:py:mod:`t3toolbox.uniform_tangent_vectors`; the vectors and covectors of the core space in
:py:mod:`t3toolbox.corewise_vectors`. Every geometry serves both layers, one layer per call.
"""
import numpy as np
from dataclasses import dataclass
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union, overload

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.corewise_vectors as cv
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ManifoldGeometry',
    'SharedManifoldGeometry',
    'CorewiseGeometry',
    'MANIFOLD',
    'COREWISE',
    'shared',
    'manifold_dim',
]


def manifold_dim(
        s: Tuple[
            Annotated[Sequence[int], Spec(name='shape',        value='(N[0],...,N[d-1])')],
            Annotated[Sequence[int], Spec(name='tucker_ranks', value='(n[0],...,n[d-1])')],
            Annotated[Sequence[int], Spec(name='tt_ranks',     value='(r[0],...,r[d])')],
        ],  # or x.structure, which has the stack after them
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None: unshared
) -> int:  # dimension of the fixed-rank (shared-factor) T3 manifold
    """Get the dimension of the fixed rank T3 manifold with a given structure.
    The boundary legs are legs of the tensors, so ``r[0]`` and ``r[d]`` count (:doc:`/boundary_legs`).

    With ``sharing`` (one hashable
    group label per mode), the dimension of the shared-factor submanifold -- Tucker factors tied
    within each group (cf. Molozhavenko & Rakhuba (2026); arbitrary partitions are our extension):
    the minimal-rank reduction is the shared one, and each group contributes ONE Stiefel term
    ``n_g*(N_g - n_g)`` instead of one per mode. See
    :py:func:`~t3toolbox.backend.algebra.ranks.compute_manifold_dim`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tangent_vectors as bvf
    >>> s = ((15,16,13), (9,10,8), (1,7,6,1))
    >>> mdim = t3m.manifold_dim(s)
    >>> print(mdim)
    578

    In the following more detailed example, we verify that the manifold dim
    is correct by generating an excessive number of random dense tangent vectors
    and performing an SVD on them. The number of nonzero singular values is the
    dimension of the tangent space, which is the dimension of the manifold. The left leg has size 2, and is an axis of
    the dense tensors.

    >>> s = ((5, 6, 3), (5, 3, 2), (2, 2, 4, 1))
    >>> mdim = t3m.manifold_dim(s)
    >>> print(mdim)
    39
    >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn(*s)).frame
    >>> n_entries = bvf.T3Tangent.zeros(frame).to_vector().size
    >>> dense_vv = np.stack([t3m.MANIFOLD.randn(frame).to_dense('open', 'open').reshape(-1)
    ...                      for _ in range(n_entries)])
    >>> ss = np.linalg.svd(dense_vv, compute_uv=False)
    >>> print(int(np.sum(ss > 1e-9 * ss[0])))   # number of nonzero singular values == manifold_dim
    39

    With ``sharing=``, the dimension of the shared-factor manifold. Tying factors removes
    parameters -- here one Stiefel term for the 3-mode group instead of three:

    >>> s = ((5, 5, 5), (3, 3, 3), (1, 3, 3, 1))
    >>> print(t3m.manifold_dim(s))
    45
    >>> print(t3m.manifold_dim(s, sharing=(0, 0, 0)))
    33
    """
    return ranks.compute_manifold_dim(s[0], s[1], s[2], sharing=sharing)


############################################
##########    Checks    ####################
############################################

# One layer per call. The two layers' classes, and how each converts to the other layer: a mixed call names them.
_CONVERSIONS = (
    (t3.TuckerTensorTrain,           'ragged',  'UniformTuckerTensorTrain.from_t3(x)'),
    (bvf.T3Frame,                    'ragged',  'UT3Frame.from_t3frame(frame)'),
    (bvf.T3BasePoint,                'ragged',  'UT3BasePoint.from_t3basepoint(x)'),
    (bvf.T3Tangent,                  'ragged',  'UT3Tangent.from_t3tangent(v)'),
    (bvf.T3Cotangent,                'ragged',  'UT3Cotangent.from_t3cotangent(g)'),
    (cv.T3CorewiseTangent,           'ragged',  'UT3CorewiseTangent.from_t3corewisetangent(v, ux)'),
    (cv.T3CorewiseCotangent,         'ragged',  'UT3CorewiseCotangent.from_t3corewisecotangent(g, ux)'),
    (ut3.UniformTuckerTensorTrain,   'uniform', 'x.to_t3()'),
    (ubv.UT3Frame,                   'uniform', 'frame.to_t3frame()'),
    (ubv.UT3BasePoint,               'uniform', 'x.to_t3basepoint()'),
    (ubv.UT3Tangent,                 'uniform', 'v.to_t3tangent()'),
    (ubv.UT3Cotangent,               'uniform', 'g.to_t3cotangent()'),
    (cv.UT3CorewiseTangent,          'uniform', 'v.to_t3corewisetangent()'),
    (cv.UT3CorewiseCotangent,        'uniform', 'g.to_t3corewisecotangent()'),
)


def _layer_of(obj: object) -> Tuple[Optional[Literal['ragged', 'uniform']], str]:   # its layer, if any, and how to convert it to the other
    for cls, layer, conversion in _CONVERSIONS:
        if isinstance(obj, cls):
            return layer, conversion
    if is_ndarray(obj):    # a dense tensor: an input of the ragged layer only
        return 'ragged', 'none: the uniform layer takes no dense tensor'
    return None, ''


def _layer(who: str, *args: object) -> Literal['ragged', 'uniform']:
    """The layer of a call: every argument of one layer (structural, every mode), else a ``TypeError`` naming the
    conversions. An argument of neither layer is left to the member's own type checks."""
    found = [(type(a).__name__,) + _layer_of(a) for a in args]
    layers = {layer for _, layer, _ in found if layer is not None}
    if len(layers) > 1:
        raise TypeError('%s: every argument of one call is of one layer, ragged or uniform; got %s. Convert to one '
                        'layer first (%s).'
                        % (who, ', '.join('a %s (%s)' % (name, layer) for name, layer, _ in found if layer),
                           '; '.join('%s: %s' % (name, conversion) for name, layer, conversion in found if layer)))
    return layers.pop() if layers else 'ragged'


def _gauged_coordinates(
        v:               Union[bvf.T3Tangent, ubv.UT3Tangent],
        who:             str,
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[RaggedOrUniform, Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:
    """``v``'s coordinates gauged, ragged or uniform ``(V, H)`` (the frame's orthonormality is the caller's check)."""
    if isinstance(v, ubv.UT3Tangent):
        return utv_operations.utv_oblique_gauge_projection(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data,
                                                           who=who)
    return tv_operations.tv_oblique_gauge_projection(v.frame.data, v.coordinates,
                                                     who=who)


def _ragged_base_point(
        x: t3.TuckerTensorTrain,
) -> bvf.T3BasePoint:
    """``x`` at an orthonormal frame, as :py:func:`~t3toolbox.tangent_vectors.t3_orthogonal_representations`, for a
    caller that has parsed ``x``."""
    frame, centers = fv_conversions.t3_orthogonal_representations(x.data)
    return bvf.T3BasePoint(bvf.T3Frame(*frame), centers)


def _tied_ut3(
        x:        ut3.UniformTuckerTensorTrain,
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
) -> ut3.UniformTuckerTensorTrain:  # each group's Tucker factors set to their mean
    return ut3.UniformTuckerTensorTrain(*backend_sharing.ut3_tie_tucker_factors(x.supercores, x.shape, x.masks.data, sharing), x.shape, x.masks)


def _uniform_tangent(
        frame: ubv.UT3Frame,
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> ubv.UT3Tangent:  # the tangent at frame
    return ubv.UT3Tangent(frame, tuple(coordinates))


def _require_no_boundary_arguments(left_boundary, right_boundary, who: str) -> None:
    """The boundary arguments of ``project_ambient`` are for a dense ``z``; a T3 has boundary legs of its own."""
    for boundary in (left_boundary, right_boundary):
        if not (isinstance(boundary, str) and boundary == 'ones'):
            raise ValueError('%s: the boundary arguments are for a dense z. A T3 has boundary legs of its own, which are contracted with '
                             'the frame\'s; to close them first, squash it (z.squash_tails(a, b)).' % who)


def _project_ambient(
        frame: bvf.T3Frame,
        z: Union[
            Annotated[
                't3.TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='K+~C+(nZ[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='K+~C+(rZ[i], nZ[i], rZ[i+1])'),
            ],
            Annotated[NDArray, Spec(shape='K+~C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')],
        ],  # a T3 or a dense tensor; an axis of size 1 in ~C: one z for that axis of the frames

        method:          Literal['contraction', 't3svd'],
        shared_data:     Optional[backend_sharing.SharedFrameData],  # the companion, or None
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]],
        who:             str,
) -> bvf.T3Tangent:
    """The ambient projection onto the tangent space at ``frame`` (tied with a companion); no numerical checks."""
    if isinstance(z, t3.TuckerTensorTrain):
        _require_no_boundary_arguments(left_boundary, right_boundary, who)
        if method != 'contraction':
            raise ValueError('%s: method= is for a dense z; a TuckerTensorTrain is contracted' % who)
        return bvf.T3Tangent(frame, tv_operations.tv_project_t3_onto_tangent_space(
            frame.data, z.data, shared_data=shared_data, who=who))
    if not is_ndarray(z):
        raise TypeError('project_ambient: z must be a TuckerTensorTrain or a dense array, got %s' % type(z).__name__)
    if method == 'contraction':
        return bvf.T3Tangent(frame, tv_operations.tv_project_dense_onto_tangent_space(
            frame.data, z, shared_data=shared_data, left_boundary=left_boundary, right_boundary=right_boundary, who=who))
    if method == 't3svd':
        if tt_operations.tt_boundary_is_open(left_boundary) or tt_operations.tt_boundary_is_open(right_boundary):
            raise ValueError("%s: method='t3svd' takes a dense z without leg axes; with an open leg use method='contraction'" % who)
        stack_shape = tuple(z.shape[:z.ndim - frame.d])
        zt, _, _ = t3.TuckerTensorTrain.t3svd_dense(z, stack_shape=stack_shape)
        a, b = (np.ones((r,), dtype=zt.data[1][0].dtype) if isinstance(boundary, str) else boundary
                for boundary, r in ((left_boundary, frame.left_ranks[0]), (right_boundary, frame.right_ranks[-1])))
        first, *others = zt.data[1]                                 # z in the environment: a times z times b
        *others, last = [a[..., :, None, None] * first] + others
        zt = t3.TuckerTensorTrain(zt.data[0], tuple(others) + (last * b[..., None, None, :],))
        return _project_ambient(frame, zt, 'contraction', shared_data, 'ones', 'ones', who)
    raise ValueError("project_ambient: method must be 'contraction' or 't3svd', got %r" % (method,))


def _project_ambient_uniform(
        frame: ubv.UT3Frame,
        z: Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
            Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
        ],

        method:          Optional[str],                              # as given; only None is not refused
        shared_data:     Optional[backend_sharing.SharedFrameData],  # the uniform companion, or None
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]],  # as given to project_ambient
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]],
        who:             str,
) -> ubv.UT3Tangent:
    """The ambient projection on the uniform layer (tied with a companion); no numerical checks."""
    attached = []
    for boundary in (left_boundary, right_boundary):
        if isinstance(boundary, str) and boundary == 'ones':
            attached.append('open')                                  # z's own leg, slot k with slot k of the frame's
        elif isinstance(boundary, str) or np.ndim(boundary) < 2:
            _require_no_boundary_arguments(boundary, 'ones', who)    # refuses
        else:
            attached.append(boundary)
    if method is not None:
        raise TypeError("%s: method= is an argument of the ragged layer (a dense z); the uniform layer projects a "
                        "UniformTuckerTensorTrain only" % who)
    return _uniform_tangent(frame, utv_operations.utv_project_ut3_onto_tangent_space(
        frame.supercores, z.supercores, frame.shape, frame.masks.data, z.masks.data, shared_data=shared_data,
        left_boundary=attached[0], right_boundary=attached[1], who=who))


def _transport_uniform(
        v: Annotated[
            ubv.UT3Tangent,
            Spec(frame='G'),
            Spec(name='frame.down_tucker_supercore',  shape='(d,)+Cv+(nDv, Nv)',       real='(mnDv[i], N[i])'),
            Spec(name='frame.up_tt_supercore',        shape='(d,)+Cv+(rLv, nUv, rRv)', real='(mrLv[i], mnUv[i], mrRv[i+1])'),
            Spec(name='frame.left_tt_supercore',      shape='(d,)+Cv+(rLv, nDv, rLv)', real='(mrLv[i], mnDv[i], mrLv[i+1])'),
            Spec(name='frame.right_tt_supercore',     shape='(d,)+Cv+(rRv, nDv, rRv)', real='(mrRv[i], mnDv[i], mrRv[i+1])'),
            Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+Cv+(nDv,)',   value='mnDv'),
            Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+Cv+(nUv,)',   value='mnUv'),
            Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+Cv+(rLv,)', value='mrLv'),
            Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+Cv+(rRv,)', value='mrRv'),
            Spec(name='coordinates.V',                space='X', shape='(d,)+Kv+Cv+(nUv, Nv)',       real='(mnUv[i], N[i])'),
            Spec(name='coordinates.H',                space='X', shape='(d,)+Kv+Cv+(rLv, nDv, rRv)', real='(mrLv[i], mnDv[i], mrRv[i+1])')
        ],
        frame:        Annotated[ubv.UT3Frame, Spec(frame='F')],
        shared_data:  Optional[backend_sharing.SharedFrameData],  # the companion of the new frame, or None
        who:          str,
) -> Annotated[ubv.UT3Tangent, Spec(frame='F')]:
    """``v``'s chain projected at another frame in the same environment, to which it is attached by ``(I, 0)`` and ``(0, I)``. The two frames
    stand in one environment, so the same slots of their legs must be real."""
    old, new = v.frame.masks, frame.masks
    ut3_masking.ut3_require_same_slots(old.frame_left_mask[0], new.frame_left_mask[0], "left[0] of the tangent's frame", 'left[0] of the frame', who)
    ut3_masking.ut3_require_same_slots(old.frame_right_mask[-1], new.frame_right_mask[-1], "right[d] of the tangent's frame", 'right[d] of the frame',
                                       who)
    left, right = (linalg.pad_or_truncate(E, [(0, 0)] * (E.ndim - 2) + [(0, r - E.shape[-2]), (0, 0)])        # two widths of one leg
                   for E, r in zip(v.to_ut3_boundaries('open', 'open'), (frame.rL, frame.rR)))
    return _project_ambient_uniform(frame, v.to_ut3(), None, shared_data, left, right, who)


############################################
##########    The manifold    ##############
############################################

@dataclass(frozen=True)
class ManifoldGeometry:
    """The Riemannian geometry of the manifold of Tucker tensor trains of fixed ranks, on either layer.

    The tangent space at ``x`` is the image of the orthonormal frame at ``x`` (:py:meth:`base_point`); its metric is
    the inner product of the tensors, which the coordinate dot computes on gauged coordinates; the retraction is the
    T3-SVD of ``x + v`` truncated to ``x``'s ranks. A tangent's frame determines its tangent space, so the members
    that need no point take a frame. The instance is :py:data:`MANIFOLD`; with tied Tucker factors the geometry is
    ``shared(MANIFOLD, sharing)`` (:py:class:`SharedManifoldGeometry`).

    **One layer per call.** Each member takes ragged objects (``TuckerTensorTrain``, ``T3Frame``, ``T3BasePoint``,
    ``T3Tangent``, ``T3Cotangent``) or uniform ones (``UniformTuckerTensorTrain``, ``UT3Frame``, ``UT3BasePoint``,
    ``UT3Tangent``, ``UT3Cotangent``), and returns the same layer: it is the same operation on the represented
    tensors. A call that mixes the layers raises ``TypeError`` in every mode, naming the conversions
    (``to_t3…`` / ``from_t3…``); nothing is promoted. Two arguments exist on one layer only: ``method=`` of
    :py:meth:`project_ambient` (ragged: a dense ``z``) and ``zero_padding=`` of :py:meth:`randn` (uniform).

    The projections, by type:

    =========================  ==================  ==============================================
    operation                  domain -> range     member
    =========================  ==================  ==============================================
    Riesz map                  covector -> vector  :py:meth:`riesz`
    ambient projection         tensor -> vector    :py:meth:`project_ambient`
    the same vector, gauged    vector -> vector    :py:meth:`T3Tangent.gauged <t3toolbox.tangent_vectors.T3Tangent.gauged>`,
                                                   :py:meth:`UT3Tangent.gauged <t3toolbox.uniform_tangent_vectors.UT3Tangent.gauged>`
    =========================  ==================  ==============================================

    Every member that uses the metric needs an orthonormal frame, checked in safe mode. The metric is that of the tensors
    with their boundary legs: a leg is summed over like a mode, which is what an orthonormal frame means at its ends. For
    the metric of the tensors with a leg closed, close it first and take the frame of the closed point
    (:doc:`/boundary_legs`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = t3m.MANIFOLD.randn(x.frame)                   # a standard Gaussian on the tangent space
    >>> y = t3m.MANIFOLD.retract(x, 1e-3 * v)             # a point near x, of x's ranks
    >>> print(y.tucker_ranks, y.tt_ranks)
    (2, 3, 2) (1, 2, 2, 1)
    >>> print(bool(t3m.MANIFOLD.retract(x, 0 * v).allclose(x.to_t3())))
    True

    The same calls on the uniform layer:

    >>> ux = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(x.to_t3()))
    >>> uy = t3m.MANIFOLD.retract(ux, 0 * t3m.MANIFOLD.randn(ux.frame))
    >>> print(type(ux).__name__, type(uy).__name__, bool(np.allclose(uy.to_dense(), x.to_t3().to_dense())))
    UT3BasePoint UniformTuckerTensorTrain True
    >>> t3m.MANIFOLD.retract(ux, v)                       # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    TypeError: ManifoldGeometry.retract: every argument of one call is of one layer, ragged or uniform; ...
    """

    @overload
    def base_point(self, x: t3.TuckerTensorTrain) -> bvf.T3BasePoint: ...
    @overload
    def base_point(self, x: ut3.UniformTuckerTensorTrain) -> ubv.UT3BasePoint: ...

    def base_point(
            self,
            x: Annotated[Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain], Spec(point='X')],
    ) -> Annotated[
        Union[bvf.T3BasePoint, ubv.UT3BasePoint],
        Spec(point='X', properties='orthonormal frame, squashed if x, prefix masks')
    ]:  # of x's layer
        """``x`` with an orthonormal frame at it: :py:func:`~t3toolbox.tangent_vectors.t3_orthogonal_representations`,
        or on the uniform layer :py:func:`~t3toolbox.uniform_tangent_vectors.ut3_orthogonal_representations`.
        The boundary legs are kept (:doc:`/boundary_legs`)."""
        match_types(ManifoldGeometry.base_point, locals())
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            return ubv.ut3_orthogonal_representations(x)
        return _ragged_base_point(x)

    @overload
    def riesz(self, g: bvf.T3Cotangent) -> bvf.T3Tangent: ...
    @overload
    def riesz(self, g: ubv.UT3Cotangent) -> ubv.UT3Tangent: ...

    def riesz(
            self,
            g: Annotated[
                Union[bvf.T3Cotangent, ubv.UT3Cotangent],
                Spec(frame='F', properties='orthonormal frame')
            ],
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged')]:  # of g's layer
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = g.pair(v)`` for every ``v``.

        The orthogonal projection ``Π`` of ``g``'s coordinates onto the gauged subspace. The Riemannian gradient of
        a misfit is the Riesz image of its derivative, e.g. ``riesz(frame.apply_transpose(ww, r))``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> ww = [np.random.randn(4, N) for N in (5, 6, 7)]
        >>> g = frame.apply_transpose(ww, np.random.randn(4))
        >>> r = t3m.MANIFOLD.riesz(g)
        >>> print(type(r).__name__, bool(r.is_gauged()))
        T3Tangent True
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> bool(np.isclose(t3m.MANIFOLD.inner(r, v), g.pair(v)))
        True
        """
        match_types(ManifoldGeometry.riesz, locals())
        safety.check_numerical_properties(ManifoldGeometry.riesz, locals())
        if isinstance(g, ubv.UT3Cotangent):
            return _uniform_tangent(g.frame, utv_operations.utv_orthogonal_gauge_projection(
                g.frame.supercores, g.coordinates, g.frame.shape, g.frame.masks.data,
                who='ManifoldGeometry.riesz'))
        return bvf.T3Tangent(g.frame, tv_operations.tv_orthogonal_gauge_projection(
            g.frame.data, g.coordinates,
            who='ManifoldGeometry.riesz'))

    @overload
    def inner(self, u: bvf.T3Tangent, v: bvf.T3Tangent) -> NDArray: ...
    @overload
    def inner(self, u: ubv.UT3Tangent, v: ubv.UT3Tangent) -> NDArray: ...

    def inner(
            self,
            u: Annotated[
                Union[bvf.T3Tangent, ubv.UT3Tangent],
                Spec(frame='F', properties='orthonormal frame')
            ],
            v:               Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the two vectors' tensors: both gauged, then the coordinate dot. Same frame.

        The tensors are those with their boundary legs (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> u, v = (t3m.MANIFOLD.randn(frame, (3,), entrywise=True) for _ in range(2))   # K = (3,), not gauged
        >>> print(t3m.MANIFOLD.inner(u, v).shape)             # one value per vector: K + C
        (3,)
        >>> bool(np.allclose(t3m.MANIFOLD.inner(u, v), np.sum(u.to_dense() * v.to_dense(), axis=(1, 2, 3))))
        True
        """
        uniform = _layer('ManifoldGeometry.inner', u, v) == 'uniform'
        match_types(ManifoldGeometry.inner, locals())
        safety.check_numerical_properties(ManifoldGeometry.inner, locals())
        if uniform:
            gauged = lambda w: ubv.UT3Tangent(w.frame, _gauged_coordinates(
                w, 'ManifoldGeometry.inner'))
            gu = gauged(u)
            return gu.coordinate_dot(gu if v is u else gauged(v))
        gu = _gauged_coordinates(u, 'ManifoldGeometry.inner')
        gv = gu if v is u else _gauged_coordinates(v, 'ManifoldGeometry.inner')
        return cw.corewise_stack_dot(gu, gv, len(u.stack_shape))

    @overload
    def norm(self, v: bvf.T3Tangent) -> NDArray: ...
    @overload
    def norm(self, v: ubv.UT3Tangent) -> NDArray: ...

    def norm(
            self,
            v: Annotated[
                Union[bvf.T3Tangent, ubv.UT3Tangent],
                Spec(frame='F', properties='orthonormal frame')
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the vector's tensor: gauged, then the coordinate norm.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, (2,), entrywise=True)        # K = (2,), not gauged
        >>> print(t3m.MANIFOLD.norm(v).shape)
        (2,)
        >>> bool(np.allclose(t3m.MANIFOLD.norm(v), np.linalg.norm(v.to_dense().reshape(2, -1), axis=1)))
        True
        """
        match_types(ManifoldGeometry.norm, locals())
        safety.check_numerical_properties(ManifoldGeometry.norm, locals())
        if isinstance(v, ubv.UT3Tangent):
            return ubv.UT3Tangent(v.frame, _gauged_coordinates(
                v, 'ManifoldGeometry.norm')).coordinate_norm()
        return cw.corewise_stack_norm(_gauged_coordinates(v, 'ManifoldGeometry.norm'),
                                      len(v.stack_shape))

    @overload
    def retract(self, x: bvf.T3BasePoint, v: bvf.T3Tangent) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')
    ]: ...
    @overload
    def retract(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent) -> Annotated[
        ut3.UniformTuckerTensorTrain,
        Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ]: ...

    def retract(
            self,
            x: Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(frame='F')],
            v: Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F')],
    ) -> Union[
        Annotated[
            't3.TuckerTensorTrain',
            Spec(properties='orthogonal(tt[d-1]), squashed if x, minimal ranks if x'),
            Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(properties='orthogonal(tt[d-1]), squashed if x, minimal ranks if x, prefix masks'),
            Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # of x's layer, at x's ranks: m[i] <= nD[i]; q[i] <= rL[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]
        """The point ``x + v`` truncated back to ``x``'s ranks by the T3-SVD.

        A retraction of second order on a frame of minimal rank (it agrees with the exponential map to second order).
        On a frame of more than minimal rank it is a first-order retraction, and the result may still
        have redundant ranks (:doc:`/t3svd_minimal_ranks`); ``y.t3svd()`` removes them. ``v`` must
        be at ``x``'s frame: core shapes (and on the uniform layer the masks) are checked in every mode, values in safe
        mode. The result depends on the tensor ``x + v`` only, so the frame need not be orthonormal.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> p = t3m.MANIFOLD.base_point(x)
        >>> v = 1e-3 * t3m.MANIFOLD.randn(p.frame)
        >>> y = t3m.MANIFOLD.retract(p, v)
        >>> print(y.tucker_ranks, y.tt_ranks)                 # x's ranks
        (2, 3, 2) (1, 2, 2, 1)
        >>> X, V = x.to_dense(), v.to_dense()
        >>> bool(np.linalg.norm(y.to_dense() - (X + V)) < 1e-3 * np.linalg.norm(V))   # x + v, to second order
        True
        """
        uniform = _layer('ManifoldGeometry.retract', x, v) == 'uniform'
        match_types(ManifoldGeometry.retract, locals())
        safety.check_numerical_properties(ManifoldGeometry.retract, locals())
        if uniform:
            cores, masks = utv_operations.utv_retract(x.frame.supercores, x.centers, v.coordinates, x.shape, x.frame.masks.data)
            return ut3.UniformTuckerTensorTrain(*cores, x.shape, ut3.UT3Masks(*masks))
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, v.coordinates))

    @overload
    def project_ambient(self, frame: bvf.T3Frame, z: Union[t3.TuckerTensorTrain, NDArray],
                        method: Optional[str] = None,
                        left_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = ...,
                        right_boundary: Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = ...) -> bvf.T3Tangent: ...
    @overload
    def project_ambient(self, frame: ubv.UT3Frame, z: ut3.UniformTuckerTensorTrain, method: None = None,
                        left_boundary:  Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = ...,
                        right_boundary: Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = ...) -> ubv.UT3Tangent: ...

    def project_ambient(
            self,
            frame: Annotated[Union[bvf.T3Frame, ubv.UT3Frame], Spec(frame='F', properties='orthonormal frame')],
            z: Union[
                Annotated[
                    't3.TuckerTensorTrain',
                    Spec(name='tucker_cores', len='d', elm_shape='K+~C+(nZ[i], N[i])'),
                    Spec(name='tt_cores',     len='d', elm_shape='K+~C+(rZ[i], nZ[i], rZ[i+1])'),
                ],
                Annotated[NDArray, Spec(shape='K+~C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')],
                Annotated[
                    ut3.UniformTuckerTensorTrain,
                    Spec(name='tucker_supercore',       shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
                    Spec(name='tt_supercore',           shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
                    Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
            ],  # a T3 or a dense tensor (ragged), or a uniform T3; an axis of size 1 in ~C: one z for that axis of the frames

            method:          Optional[Literal['contraction', 't3svd']] = None,  # ragged, dense z; None: 'contraction'
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='E_left')]] = 'ones',  # by layer: the overloads
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='E_right')]] = 'ones',  # by layer: the overloads
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged')]:
        """The orthogonal projection of the tensor ``z`` onto the tangent space at ``frame``.

        ``z - project_ambient(frame, z)`` is orthogonal to the tangent space. Applied to the ambient gradient of a
        function it gives the Riemannian gradient. On the uniform layer ``z`` is a ``UniformTuckerTensorTrain``: there
        is no dense input, and ``method=`` raises.

        A T3 ``z`` has boundary legs, which are contracted with the frame's, so their sizes must agree. Uniform legs
        meet slot ``k`` with slot ``k``, so the same slots must be real in the left leg of ``z`` and in the frame's ``left[0]``, and in its right leg and
        in ``right[d]`` (``ValueError`` otherwise); the widths may differ. A uniform ``z`` that is attached to the environment in another way takes a
        matrix at each end, whose row ``k`` closes the leg of ``z`` where the environment is slot ``k`` of the frame's: for the chain of a tangent,
        ``v.to_ut3()``, ``v.to_ut3_boundaries('open', 'open')``. A dense ``z`` has no legs
        unless they are asked for, and the boundary arguments say how it meets the frame's (:doc:`/boundary_legs`): with ``'ones'``
        (the default) or a vector ``a``, the result is the vector that represents ``v -> <v closed with a, z>``, which on
        legs of size 1 is the projection of ``z``; with ``'open'`` the leg is an axis of ``z``, the left leg first and the right leg last,
        as ``to_dense`` returns them.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> z = np.random.randn(5, 6, 7)
        >>> pz = t3m.MANIFOLD.project_ambient(frame, z)
        >>> v = t3m.MANIFOLD.randn(frame)
        >>> bool(np.isclose(np.sum((z - pz.to_dense()) * v.to_dense()), 0.0))
        True

        On a frame whose boundary legs have sizes 2 and 3, with an axis of ``z`` for each:

        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = t3m.MANIFOLD.base_point(x).frame
        >>> open_legs = dict(left_boundary='open', right_boundary='open')
        >>> z = np.random.randn(2, 5, 6, 7, 3)                   # the left leg first, the right leg last
        >>> pz = t3m.MANIFOLD.project_ambient(frame, z, **open_legs)
        >>> print(pz.to_dense(**open_legs).shape)
        (2, 5, 6, 7, 3)
        >>> v = t3m.MANIFOLD.randn(frame)
        >>> bool(np.isclose(np.sum((z - pz.to_dense(**open_legs)) * v.to_dense(**open_legs)), 0.0))
        True
        """
        uniform = _layer('ManifoldGeometry.project_ambient', frame, z) == 'uniform'
        match_types(ManifoldGeometry.project_ambient, locals())
        safety.check_numerical_properties(ManifoldGeometry.project_ambient, locals())
        if uniform:
            return _project_ambient_uniform(frame, z, method, None, left_boundary, right_boundary, 'ManifoldGeometry.project_ambient')
        return _project_ambient(frame, z, 'contraction' if method is None else method, None,
                                left_boundary, right_boundary, 'ManifoldGeometry.project_ambient')

    @overload
    def transport(self, v: Annotated[bvf.T3Tangent, Spec(frame='G')], frame: Annotated[bvf.T3Frame, Spec(frame='F')],
                  ) -> Annotated[bvf.T3Tangent, Spec(frame='F')]: ...  # v's stacks may be split otherwise: below
    @overload
    def transport(self, v: Annotated[ubv.UT3Tangent, Spec(frame='G')], frame: Annotated[ubv.UT3Frame, Spec(frame='F')],
                  ) -> Annotated[ubv.UT3Tangent, Spec(frame='F')]: ...  # v's stacks may be split otherwise: below

    def transport(
            self,
            v: Union[
                Annotated[
                    'bvf.T3Tangent',
                    Spec(frame='G'),
                    Spec(name='frame.down_tucker_cores', len='d', elm_shape='Cv+(nDv[i], N[i])'),
                    Spec(name='frame.up_tt_cores',       len='d', elm_shape='Cv+(rLv[i], nUv[i], rRv[i+1])'),
                    Spec(name='frame.left_tt_cores',     len='d', elm_shape='Cv+(rLv[i], nDv[i], rLv[i+1])'),
                    Spec(name='frame.right_tt_cores',    len='d', elm_shape='Cv+(rRv[i], nDv[i], rRv[i+1])'),
                    Spec(name='coordinates.V',           space='X', len='d', elm_shape='Kv+Cv+(nUv[i], N[i])'),
                    Spec(name='coordinates.H',           space='X', len='d', elm_shape='Kv+Cv+(rLv[i], nDv[i], rRv[i+1])'),
                ],
                Annotated[
                    ubv.UT3Tangent,
                    Spec(frame='G'),
                    Spec(name='frame.down_tucker_supercore',  shape='(d,)+Cv+(nDv, Nv)',       real='(mnDv[i], N[i])'),
                    Spec(name='frame.up_tt_supercore',        shape='(d,)+Cv+(rLv, nUv, rRv)', real='(mrLv[i], mnUv[i], mrRv[i+1])'),
                    Spec(name='frame.left_tt_supercore',      shape='(d,)+Cv+(rLv, nDv, rLv)', real='(mrLv[i], mnDv[i], mrLv[i+1])'),
                    Spec(name='frame.right_tt_supercore',     shape='(d,)+Cv+(rRv, nDv, rRv)', real='(mrRv[i], mnDv[i], mrRv[i+1])'),
                    Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+Cv+(nDv,)',   value='mnDv'),
                    Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+Cv+(nUv,)',   value='mnUv'),
                    Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+Cv+(rLv,)', value='mrLv'),
                    Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+Cv+(rRv,)', value='mrRv'),
                    Spec(name='coordinates.V',                space='X', shape='(d,)+Kv+Cv+(nUv, Nv)',       real='(mnUv[i], N[i])'),
                    Spec(name='coordinates.H',                space='X', shape='(d,)+Kv+Cv+(rLv, nDv, rRv)', real='(mrLv[i], mnDv[i], mrRv[i+1])')
                ],
            ],

            frame: Annotated[
                Union[bvf.T3Frame, ubv.UT3Frame],
                Spec(frame='F', properties='orthonormal frame')
            ],  # the new frame
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged')]:
        """Projective transport: ``v``'s tensor projected onto the tangent space at ``frame``.

        ``v`` is read through its tensor (``to_t3``), which asks nothing of its frame. Its boundary legs
        must have the sizes of the new frame's (on the uniform layer the same real slots, at any two widths,
        ``ValueError`` otherwise); close them first with ``v.squash_tails(a, b)``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> y = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> old, new = t3m.MANIFOLD.base_point(x).frame, t3m.MANIFOLD.base_point(y).frame
        >>> v = t3m.MANIFOLD.randn(old)
        >>> w = t3m.MANIFOLD.transport(v, new)
        >>> print(type(w).__name__, bool(w.frame is new))
        T3Tangent True
        >>> u = t3m.MANIFOLD.randn(new)                                  # v - w is orthogonal to the new tangent space
        >>> bool(np.isclose(np.sum((v.to_dense() - w.to_dense()) * u.to_dense()), 0.0))
        True
        """
        uniform = _layer('ManifoldGeometry.transport', v, frame) == 'uniform'
        match_types(ManifoldGeometry.transport, locals())
        safety.check_numerical_properties(ManifoldGeometry.transport, locals())
        if uniform:
            return _transport_uniform(v, frame, None, 'ManifoldGeometry.transport')
        return _project_ambient(frame, v.to_t3(), 'contraction', None, 'ones', 'ones',
                                'ManifoldGeometry.transport')

    @overload
    def randn(self, frame: bvf.T3Frame, tangent_stack_shape: Tuple[int, ...] = (), entrywise: bool = False,
              zero_padding: None = None) -> bvf.T3Tangent: ...
    @overload
    def randn(self, frame: ubv.UT3Frame, tangent_stack_shape: Tuple[int, ...] = (), entrywise: bool = False,
              zero_padding: Optional[bool] = None) -> ubv.UT3Tangent: ...

    def randn(
            self,
            frame: Annotated[
                Union[bvf.T3Frame, ubv.UT3Frame],
                Spec(frame='F', properties='orthonormal frame if not entrywise')
            ],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
            entrywise:            bool = False,                           # True: the white-noise coordinates themselves
            zero_padding:         Optional[bool] = None,                  # uniform only; None: True. False: the raw draw
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged if not entrywise')]:
        """A standard Gaussian vector on the tangent space at ``frame``, with a stack ``K``.

        Entrywise N(0, 1) coordinates are the standard Gaussian covector; the default draw is its Riesz image, which
        is gauged. ``entrywise=True`` returns the same arrays read as a vector: not gauged, and not the standard
        Gaussian on the tangent space. On the uniform layer ``zero_padding=False`` keeps the
        raw draw in the padding (the real entries are the same either way).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> print(t3m.MANIFOLD.randn(frame, (3,)).is_gauged(), t3m.MANIFOLD.randn(frame, entrywise=True).is_gauged())
        [ True  True  True] False
        """
        match_types(ManifoldGeometry.randn, locals())
        safety.check_numerical_properties(ManifoldGeometry.randn, locals())
        if isinstance(frame, ubv.UT3Frame):
            noise = ubv._noise(frame, tangent_stack_shape)
            v = ubv.UT3Tangent(frame, noise)
            if not entrywise:
                v = _uniform_tangent(frame, utv_operations.utv_orthogonal_gauge_projection(
                    frame.supercores, v.coordinates, frame.shape, frame.masks.data,
                    who='ManifoldGeometry.randn'))
            return ubv._with_padding(v, None if zero_padding is None or zero_padding else noise)
        if zero_padding is not None:
            raise TypeError('ManifoldGeometry.randn: zero_padding= is an argument of the uniform layer (a ragged '
                            'frame has no padding)')
        full_stack = tuple(tangent_stack_shape) + frame.stack_shape
        noise = fv_operations.fv_coordinates_randn(frame.coordinate_shapes, full_stack, frame.contains_jax)
        if entrywise:
            return bvf.T3Tangent(frame, noise)
        return bvf.T3Tangent(frame, tv_operations.tv_orthogonal_gauge_projection(
            frame.data, noise, who='ManifoldGeometry.randn'))


@dataclass(frozen=True, eq=False)
class SharedManifoldGeometry:
    """The manifold of Tucker tensor trains of fixed ranks whose Tucker factors are tied within groups of modes.

    ``sharing`` gives one hashable group label per mode; modes with the same label share one factor. Make it with
    ``shared(MANIFOLD, sharing)``. The tangent space at ``x`` is the subspace of ``x``'s tangent space whose Tucker
    coordinates are ``V_i = S_iᵀ Ḋ_g``, one ``Ḋ_g`` per group, with ``S_iᵀ = ⟨U_i, Hc_i⟩`` read from ``x``'s centers.
    It depends on the point, not only the frame, so the members take a base point where :py:class:`ManifoldGeometry`
    takes a frame. A tied vector is an ordinary tangent in that subspace. Like :py:class:`ManifoldGeometry` it serves
    both layers, one layer per call.

    The companion of a base point (the centers' factors and their group SVD) is computed by
    :py:meth:`shared_frame_data`; pass it as ``shared_data=`` to reuse it at one point. Safe mode checks that the
    frame is orthonormal, that the vector is at the point's frame, and that the point's factors are tied. Equal
    partitions give equal geometries, whatever the labels' spelling.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> geom = t3m.shared(t3m.MANIFOLD, (0, 0, 1))
    >>> x = geom.base_point(t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))   # tied first
    >>> v = geom.randn(x)                           # a standard Gaussian on the tied tangent space
    >>> y = geom.retract(x, v)                      # stays tied
    >>> print(y.data[0][0] is y.data[0][1])
    True
    """
    sharing: Tuple   # len=d; one hashable group label per mode

    def __post_init__(self):
        labels = tuple(self.sharing)
        for ii, label in enumerate(labels):
            try:
                hash(label)
            except TypeError:
                raise ValueError('sharing labels must be hashable; got %r at mode %d' % (label, ii))
        object.__setattr__(self, 'sharing', labels)

    @property
    def _partition(self) -> Tuple[Tuple[int, ...], ...]:
        return backend_sharing._groups_from_labels(self.sharing, len(self.sharing))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other._partition == self._partition

    def __hash__(self) -> int:
        return hash((type(self), self._partition))

    def __repr__(self) -> str:
        return 'shared(MANIFOLD, %r)' % (self.sharing,)

    def groups(self, shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')]) -> Tuple[Tuple[int, ...], ...]:
        """The canonical partition of the modes, checked against the mode sizes ``shape`` (structural)."""
        return backend_sharing.validate_sharing(self.sharing, shape)

    def _require_partition(self, x: Union[bvf.T3BasePoint, ubv.UT3BasePoint], who: str) -> None:
        """Structural, every mode: the partition is one of ``x``'s modes, and a group's Tucker cores have one shape."""
        groups = self.groups(x.shape)
        if isinstance(x, ubv.UT3BasePoint):
            backend_sharing._validate_group_tucker_rank_masks(x.frame.masks.down_mask, groups)
            return
        for group in groups:
            shapes = tuple(tuple(np.shape(x.frame.down_tucker_cores[ii])) for ii in group)
            if len(set(shapes)) > 1:
                raise ValueError('%s: the Tucker cores of a sharing group must have one shape (tied factors have one '
                                 'shared rank); group %r has %r' % (who, group, shapes))

    def _companion(
            self,
            x:            Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(point='X')],
            shared_data:  Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]],
    ) -> Annotated[backend_sharing.SharedFrameData, Spec(point='X')]:
        """The companion of ``x``: ``shared_data`` if given, which must be of ``x``'s layer (structural, every mode)."""
        if shared_data is None:                  # x is parsed by the caller: the backend, not shared_frame_data
            if isinstance(x, ubv.UT3BasePoint):
                return backend_sharing.ufv_shared_frame_data(x.frame.supercores, x.centers, x.frame.shape, x.frame.masks.data, self.groups(x.shape))
            return backend_sharing.fv_shared_frame_data(x.frame.data, x.centers, self.groups(x.shape))
        layer = 'uniform' if isinstance(x, ubv.UT3BasePoint) else 'ragged'
        if shared_data.layout != layer:
            raise TypeError('SharedManifoldGeometry: every argument of one call is of one layer, ragged or uniform; '
                            'got a %s base point and a companion (shared_data=) of the %s layer. Make the companion '
                            'with shared_frame_data(x) of this base point.' % (layer, shared_data.layout))
        groups = self.groups(x.shape)
        if shared_data.groups != groups:
            raise ValueError('SharedManifoldGeometry: the companion (shared_data=) is of the sharing groups %s, and this geometry has %s. '
                             'Make it with shared_frame_data(x) of this geometry.' % (shared_data.groups, groups))
        if safety.checks_active(x.centers, shared_data.centers):       # numerical: of this point
            Hc = (ufv_masking.ufv_apply_coordinates_masks(x.centers, x.shape, ufv_masking.ufv_coordinate_masks(x.frame.data[5]))[1]
                  if layer == 'uniform' else x.centers[1])
            mine = tuple(tuple(Hc[i] for i in group) for group in groups if len(group) > 1)
            safety.require(safety.frames_equal(shared_data.centers, mine),
                           'SharedManifoldGeometry: the companion (shared_data=) was made at another base point. Make it with '
                           'shared_frame_data(x) of this one, or run in unsafe mode (safety.unsafe()).')
        return shared_data

    @overload
    def base_point(self, x: t3.TuckerTensorTrain) -> bvf.T3BasePoint: ...
    @overload
    def base_point(self, x: ut3.UniformTuckerTensorTrain) -> ubv.UT3BasePoint: ...

    def base_point(
            self,
            x: Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
    ) -> Annotated[
        Union[bvf.T3BasePoint, ubv.UT3BasePoint],
        Spec(properties='orthonormal frame, tied, squashed if x, prefix masks')
    ]:  # x, tied
        """``x`` with an orthonormal frame at it, after tying its factors by the mean over each group.

        A tied ``x`` is a fixed point of the tying, bit for bit."""
        match_types(SharedManifoldGeometry.base_point, locals())
        self.groups(x.shape)
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            return ubv.ut3_orthogonal_representations(
                _tied_ut3(x, self.sharing))
        tied = t3.TuckerTensorTrain(backend_sharing.tucker_tie_factors(x.tucker_cores, self.sharing), x.tt_cores)
        return _ragged_base_point(tied)

    @overload
    def shared_frame_data(self, x: bvf.T3BasePoint) -> backend_sharing.SharedFrameData: ...
    @overload
    def shared_frame_data(self, x: ubv.UT3BasePoint) -> backend_sharing.SharedFrameData: ...

    def shared_frame_data(
            self,
            x: Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(point='X', properties='orthonormal frame')],
    ) -> Annotated[backend_sharing.SharedFrameData, Spec(point='X')]:  # the companion: the centers' factors and their group SVD
        """The companion of the base point ``x``: the factors ``S_iᵀ`` and the SVD of their stack per group.

        Its ``svd_s`` is the group spectrum."""
        match_types(SharedManifoldGeometry.shared_frame_data, locals())
        safety.check_numerical_properties(SharedManifoldGeometry.shared_frame_data, locals())
        if isinstance(x, ubv.UT3BasePoint):
            return backend_sharing.ufv_shared_frame_data(x.frame.supercores, x.centers, x.frame.shape, x.frame.masks.data, self.groups(x.shape))
        return backend_sharing.fv_shared_frame_data(x.frame.data, x.centers, self.groups(x.shape))

    @overload
    def riesz(self, x: bvf.T3BasePoint, g: bvf.T3Cotangent,
              shared_data: Optional[backend_sharing.SharedFrameData] = None) -> bvf.T3Tangent: ...
    @overload
    def riesz(self, x: ubv.UT3BasePoint, g: ubv.UT3Cotangent,
              shared_data: Optional[backend_sharing.SharedFrameData] = None) -> ubv.UT3Tangent: ...

    def riesz(
            self,
            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],
            g:            Annotated[Union[bvf.T3Cotangent, ubv.UT3Cotangent], Spec(frame='F')],
            shared_data:  Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged, tied')]:
        """The tied vector that represents the covector ``g`` restricted to the tied tangent space at ``x``."""
        who = 'SharedManifoldGeometry.riesz'
        uniform = _layer(who, x, g) == 'uniform'
        match_types(SharedManifoldGeometry.riesz, locals())
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.riesz, locals(), sharing=self.sharing)
        if uniform:
            return _uniform_tangent(x.frame, utv_operations.utv_orthogonal_gauge_projection(
                x.frame.supercores, g.coordinates, x.frame.shape, x.frame.masks.data, shared_data=self._companion(x, shared_data),
                who=who))
        return bvf.T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, g.coordinates, shared_data=self._companion(x, shared_data),
            who=who))

    @overload
    def inner(self, u: bvf.T3Tangent, v: bvf.T3Tangent) -> NDArray: ...
    @overload
    def inner(self, u: ubv.UT3Tangent, v: ubv.UT3Tangent) -> NDArray: ...

    def inner(
            self,
            u: Annotated[
                Union[bvf.T3Tangent, ubv.UT3Tangent],
                Spec(frame='F', properties='orthonormal frame')
            ],
            v:               Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the tensors, as :py:meth:`ManifoldGeometry.inner`: the tied subspace's metric is
        the restriction."""
        return MANIFOLD.inner(u, v)

    @overload
    def norm(self, v: bvf.T3Tangent) -> NDArray: ...
    @overload
    def norm(self, v: ubv.UT3Tangent) -> NDArray: ...

    def norm(
            self,
            v: Annotated[
                Union[bvf.T3Tangent, ubv.UT3Tangent],
                Spec(frame='F', properties='orthonormal frame')
            ],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the tensor, as :py:meth:`ManifoldGeometry.norm`."""
        return MANIFOLD.norm(v)

    @overload
    def retract(self, x: bvf.T3BasePoint, v: bvf.T3Tangent,
                shared_data: Optional[backend_sharing.SharedFrameData] = None) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')
    ]: ...
    @overload
    def retract(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent,
                shared_data: Optional[backend_sharing.SharedFrameData] = None) -> Annotated[
        ut3.UniformTuckerTensorTrain,
        Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ]: ...

    @staticmethod
    def _require_tied_vector(
            frame: Union[bvf.T3Frame, ubv.UT3Frame],
            coordinates: Tuple[
                Annotated[RaggedOrUniform, Spec(name='gauged V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='gauged H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],

            companion:  backend_sharing.SharedFrameData,  # the base point's (shared_frame_data)
            who:        str,                              # the caller, for the message
            why:        str,                              # what an untied vector would give, for the message
    ) -> None:
        """Safe mode: the gauged ``coordinates`` are a tied vector, a tangent of the shared manifold (their tied
        residual within ``safety.effective_rtol``). Skipped in unsafe mode and under a jax trace."""
        uniform = isinstance(frame, ubv.UT3Frame)
        if uniform:
            residual = lambda: backend_sharing.ufv_tied_coordinates_residual(
                coordinates, frame.shape, ubv._coordinate_masks(frame, coordinates), companion)
        else:
            residual = lambda: backend_sharing.fv_tied_coordinates_residual(coordinates, companion)
        if safety.checks_active(coordinates):
            atol = safety.effective_rtol(coordinates)
            safety.require(
                bool((residual() <= atol).all()),
                '%s requires a tied vector (project_tied makes one); %s. Run in unsafe mode (safety.unsafe()) to '
                'skip.' % (who, why))

    def retract(
            self,
            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],
            v:            Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='tied')],
            shared_data:  Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion
    ) -> Union[
        Annotated[
            't3.TuckerTensorTrain',
            Spec(properties='orthogonal(tt[d-1]), tied, squashed if x, minimal ranks if x'),
            Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(properties='orthogonal(tt[d-1]), tied, squashed if x, minimal ranks if x, prefix masks'),
            Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # of x's layer, at x's ranks: m[i] <= nD[i]; q[i] <= rL[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]
        """The tied point ``x + v`` truncated to ``x``'s ranks by the grouped T3-SVD; it stays exactly tied.

        ``v`` is gauged first. Safe mode checks, besides the frame, that ``x``'s factors are tied and that ``v`` is a
        tied vector (an untied one would be silently projected); :py:meth:`project_tied` makes one."""
        who = 'SharedManifoldGeometry.retract'
        uniform = _layer(who, x, v) == 'uniform'
        match_types(SharedManifoldGeometry.retract, locals())
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.retract, locals(), sharing=self.sharing)
        companion = self._companion(x, shared_data)
        coordinates = _gauged_coordinates(v, who)
        self._require_tied_vector(x.frame, coordinates, companion, who, 'an untied one would be silently projected')
        if uniform:
            cores, masks = utv_operations.utv_retract(x.frame.supercores, x.centers, coordinates, x.shape, x.frame.masks.data,
                                                      shared_data=companion)
            return ut3.UniformTuckerTensorTrain(*cores, x.shape, ut3.UT3Masks(*masks))
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, coordinates,
                                                              shared_data=companion))

    @overload
    def project_ambient(self, x: bvf.T3BasePoint, z: Union[t3.TuckerTensorTrain, NDArray],
                        method: Optional[str] = None,
                        shared_data: Optional[backend_sharing.SharedFrameData] = None,
                        left_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = ...,
                        right_boundary: Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = ...) -> bvf.T3Tangent: ...
    @overload
    def project_ambient(self, x: ubv.UT3BasePoint, z: ut3.UniformTuckerTensorTrain, method: None = None,
                        shared_data: Optional[backend_sharing.SharedFrameData] = None,
                        left_boundary:  Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = ...,
                        right_boundary: Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = ...) -> ubv.UT3Tangent: ...

    def project_ambient(
            self,
            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],
            z: Union[
                Annotated[
                    't3.TuckerTensorTrain',
                    Spec(name='tucker_cores', len='d', elm_shape='K+~C+(nZ[i], N[i])'),
                    Spec(name='tt_cores',     len='d', elm_shape='K+~C+(rZ[i], nZ[i], rZ[i+1])'),
                ],
                Annotated[NDArray, Spec(shape='K+~C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')],
                Annotated[
                    ut3.UniformTuckerTensorTrain,
                    Spec(name='tucker_supercore',       shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
                    Spec(name='tt_supercore',           shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
                    Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
            ],  # a T3 or a dense tensor (ragged), or a uniform T3; an axis of size 1 in ~C: one z for that axis of the frames

            method:       Optional[Literal['contraction', 't3svd']] = None,                              # ragged, dense z; None: 'contraction'
            shared_data:  Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion

            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='E_left')]] = 'ones',  # by layer: the overloads
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='E_right')]] = 'ones',  # by layer: the overloads
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged, tied')]:
        """The orthogonal projection of the tensor ``z`` onto the tied tangent space at ``x``. The boundary
        arguments are those of :py:meth:`ManifoldGeometry.project_ambient`."""
        who = 'SharedManifoldGeometry.project_ambient'
        uniform = _layer(who, x, z) == 'uniform'
        match_types(SharedManifoldGeometry.project_ambient, locals())
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.project_ambient, locals(), sharing=self.sharing)
        if uniform:
            return _project_ambient_uniform(x.frame, z, method, self._companion(x, shared_data), left_boundary, right_boundary, who)
        return _project_ambient(x.frame, z, 'contraction' if method is None else method,
                                self._companion(x, shared_data), left_boundary, right_boundary, who)

    @overload
    def transport(self, v: Annotated[bvf.T3Tangent, Spec(frame='G')], x: Annotated[bvf.T3BasePoint, Spec(frame='F')],
                  shared_data: Optional[backend_sharing.SharedFrameData] = None,
                  ) -> Annotated[bvf.T3Tangent, Spec(frame='F')]: ...  # v's stacks may be split otherwise: below
    @overload
    def transport(self, v: Annotated[ubv.UT3Tangent, Spec(frame='G')], x: Annotated[ubv.UT3BasePoint, Spec(frame='F')],
                  shared_data: Optional[backend_sharing.SharedFrameData] = None,
                  ) -> Annotated[ubv.UT3Tangent, Spec(frame='F')]: ...  # v's stacks may be split otherwise: below

    def transport(
            self,
            v: Union[
                Annotated[
                    'bvf.T3Tangent',
                    Spec(frame='G'),
                    Spec(name='frame.down_tucker_cores', len='d', elm_shape='Cv+(nDv[i], N[i])'),
                    Spec(name='frame.up_tt_cores',       len='d', elm_shape='Cv+(rLv[i], nUv[i], rRv[i+1])'),
                    Spec(name='frame.left_tt_cores',     len='d', elm_shape='Cv+(rLv[i], nDv[i], rLv[i+1])'),
                    Spec(name='frame.right_tt_cores',    len='d', elm_shape='Cv+(rRv[i], nDv[i], rRv[i+1])'),
                    Spec(name='coordinates.V',           space='X', len='d', elm_shape='Kv+Cv+(nUv[i], N[i])'),
                    Spec(name='coordinates.H',           space='X', len='d', elm_shape='Kv+Cv+(rLv[i], nDv[i], rRv[i+1])'),
                ],
                Annotated[
                    ubv.UT3Tangent,
                    Spec(frame='G'),
                    Spec(name='frame.down_tucker_supercore',  shape='(d,)+Cv+(nDv, Nv)',       real='(mnDv[i], N[i])'),
                    Spec(name='frame.up_tt_supercore',        shape='(d,)+Cv+(rLv, nUv, rRv)', real='(mrLv[i], mnUv[i], mrRv[i+1])'),
                    Spec(name='frame.left_tt_supercore',      shape='(d,)+Cv+(rLv, nDv, rLv)', real='(mrLv[i], mnDv[i], mrLv[i+1])'),
                    Spec(name='frame.right_tt_supercore',     shape='(d,)+Cv+(rRv, nDv, rRv)', real='(mrRv[i], mnDv[i], mrRv[i+1])'),
                    Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+Cv+(nDv,)',   value='mnDv'),
                    Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+Cv+(nUv,)',   value='mnUv'),
                    Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+Cv+(rLv,)', value='mrLv'),
                    Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+Cv+(rRv,)', value='mrRv'),
                    Spec(name='coordinates.V',                space='X', shape='(d,)+Kv+Cv+(nUv, Nv)',       real='(mnUv[i], N[i])'),
                    Spec(name='coordinates.H',                space='X', shape='(d,)+Kv+Cv+(rLv, nDv, rRv)', real='(mrLv[i], mnDv[i], mrRv[i+1])')
                ],
            ],

            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],  # the new base point
            shared_data: Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged, tied')]:
        """Projective transport: ``v``'s tensor projected onto the tied tangent space at ``x``. Safe mode checks that
        ``x``'s factors are tied."""
        who = 'SharedManifoldGeometry.transport'
        uniform = _layer(who, v, x) == 'uniform'
        match_types(SharedManifoldGeometry.transport, locals())
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.transport, locals(), sharing=self.sharing)
        if uniform:
            return _transport_uniform(v, x.frame, self._companion(x, shared_data), who)
        return _project_ambient(x.frame, v.to_t3(), 'contraction', self._companion(x, shared_data),
                                'ones', 'ones', who)

    @overload
    def randn(self, x: bvf.T3BasePoint, tangent_stack_shape: Tuple[int, ...] = (),
              shared_data: Optional[backend_sharing.SharedFrameData] = None, zero_padding: None = None) -> bvf.T3Tangent: ...
    @overload
    def randn(self, x: ubv.UT3BasePoint, tangent_stack_shape: Tuple[int, ...] = (),
              shared_data: Optional[backend_sharing.SharedFrameData] = None,
              zero_padding: Optional[bool] = None) -> ubv.UT3Tangent: ...

    def randn(
            self,
            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
            shared_data:          Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion

            zero_padding:    Optional[bool] = None,                  # uniform only; None: True
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged, tied')]:
        """A standard Gaussian vector on the tied tangent space at ``x``: the Riesz image of white noise. On the
        uniform layer, ``zero_padding`` as in :py:meth:`ManifoldGeometry.randn`."""
        match_types(SharedManifoldGeometry.randn, locals())
        who = 'SharedManifoldGeometry.randn'
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.randn, locals(), sharing=self.sharing)
        if isinstance(x, ubv.UT3BasePoint):
            noise = ubv._noise(x.frame, tangent_stack_shape)
            v = _uniform_tangent(x.frame, utv_operations.utv_orthogonal_gauge_projection(
                x.frame.supercores, noise, x.frame.shape, x.frame.masks.data, shared_data=self._companion(x, shared_data),
                who=who))
            return ubv._with_padding(v, None if zero_padding is None or zero_padding else noise)
        if zero_padding is not None:
            raise TypeError('%s: zero_padding= is an argument of the uniform layer (a ragged frame has no padding)'
                            % who)
        full_stack = tuple(tangent_stack_shape) + x.stack_shape
        noise = fv_operations.fv_coordinates_randn(x.frame.coordinate_shapes, full_stack, x.contains_jax)
        return bvf.T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, noise, shared_data=self._companion(x, shared_data),
            who=who))

    @overload
    def project_tied(self, x: bvf.T3BasePoint, v: bvf.T3Tangent,
                     shared_data: Optional[backend_sharing.SharedFrameData] = None) -> bvf.T3Tangent: ...
    @overload
    def project_tied(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent,
                     shared_data: Optional[backend_sharing.SharedFrameData] = None) -> ubv.UT3Tangent: ...

    def project_tied(
            self,
            x: Annotated[
                Union[bvf.T3BasePoint, ubv.UT3BasePoint],
                Spec(point='X', frame='F', properties='orthonormal frame, tied')
            ],
            v:            Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F')],
            shared_data:  Optional[Annotated[backend_sharing.SharedFrameData, Spec(point='X')]] = None,  # x's companion
    ) -> Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F', properties='gauged, tied')]:
        """The tied vector nearest ``v``: the orthogonal projection of ``x``'s tangent space onto the tied one.

        ``v`` is gauged, then one clipped least-squares solve per group against the companion's SVD
        (:py:func:`~t3toolbox.backend.algebra.sharing.fv_share_tucker_coordinates`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> geom = t3m.shared(t3m.MANIFOLD, (0, 0, 1))
        >>> x = geom.base_point(t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))
        >>> v = t3m.MANIFOLD.randn(x.frame)                       # untied
        >>> w = geom.project_tied(x, v)
        >>> u = geom.randn(x)                                     # any tied vector
        >>> bool(np.isclose(t3m.MANIFOLD.inner(v - w, u), 0.0))   # v - w is orthogonal to the tied space
        True
        """
        who = 'SharedManifoldGeometry.project_tied'
        uniform = _layer(who, x, v) == 'uniform'
        match_types(SharedManifoldGeometry.project_tied, locals())
        self._require_partition(x, who)
        safety.check_numerical_properties(SharedManifoldGeometry.project_tied, locals(), sharing=self.sharing)
        if uniform:
            return _uniform_tangent(x.frame, backend_sharing.ufv_share_tucker_coordinates(
                _gauged_coordinates(v, who), x.frame.shape, v._coordinate_masks,
                self._companion(x, shared_data)))
        tied = backend_sharing.fv_share_tucker_coordinates(_gauged_coordinates(v, who),
                                                          self._companion(x, shared_data))
        return bvf.T3Tangent(x.frame, tied)


############################################
##########    The core space    ############
############################################

@dataclass(frozen=True, eq=False)
class CorewiseGeometry:
    """The flat geometry of the core space: a point is a T3's cores ``(B, G)``, a vector is arrays ``(dB, dG)`` of
    the cores' shapes, on either layer.

    The metric is the coordinate dot of the arrays, the Riesz map the identity, the retraction the addition of the
    cores. A vector has no frame and no base point; its tensor at ``x`` is ``x.pushforward(v)``, which is zero along
    the gauge directions of the cores, so a fit's Gauss-Newton Hessian here is singular (fine for first-order and
    quasi-Newton methods; Newton needs a regularizer). The instance is :py:data:`COREWISE`.

    With ``sharing`` (``shared(COREWISE, sharing)``: one hashable group label per mode), the Tucker factors are tied
    within each group: the vectors are those whose ``dB[i]`` are equal within each group, a subspace that does not
    depend on the point, the Riesz map is the mean over each group, and safe mode checks that a point and a
    vector given to :py:meth:`retract` are tied. Equal partitions give equal geometries.

    **One layer per call**, as for :py:class:`ManifoldGeometry`: ragged objects (``TuckerTensorTrain``,
    ``T3CorewiseTangent``, ``T3CorewiseCotangent``) or uniform ones (``UniformTuckerTensorTrain``,
    ``UT3CorewiseTangent``, ``UT3CorewiseCotangent``); a mixed call raises ``TypeError`` in every mode. ``zero_padding=``
    of :py:meth:`randn` is of the uniform layer only.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
    >>> v = t3m.COREWISE.randn(x)                       # Gaussian arrays of x's core shapes
    >>> y = t3m.COREWISE.retract(x, v)                  # the cores x + v
    >>> print(type(v).__name__, y.tucker_ranks, y.tt_ranks)
    T3CorewiseTangent (3, 4, 3) (1, 2, 2, 1)
    >>> bool(np.allclose(y.tt_cores[1], x.tt_cores[1] + v.tt_coordinates[1]))
    True

    Shared: the vectors and the points are tied, and the retraction stays tied.

    >>> geom = t3m.shared(t3m.COREWISE, (0, 0, 1))
    >>> x = geom.base_point(t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))   # tied by the mean
    >>> y = geom.retract(x, geom.randn(x))
    >>> print(geom, bool(np.array_equal(y.tucker_cores[0], y.tucker_cores[1])))
    shared(COREWISE, (0, 0, 1)) True
    """
    sharing: Optional[Tuple] = None   # len=d; one hashable group label per mode; None: unshared

    def __post_init__(self):
        if self.sharing is None:
            return
        labels = tuple(self.sharing)
        for ii, label in enumerate(labels):
            try:
                hash(label)
            except TypeError:
                raise ValueError('sharing labels must be hashable; got %r at mode %d' % (label, ii))
        object.__setattr__(self, 'sharing', labels)

    @property
    def _partition(self) -> Optional[Tuple[Tuple[int, ...], ...]]:   # the canonical partition, or None
        if self.sharing is None:
            return None
        return backend_sharing._groups_from_labels(self.sharing, len(self.sharing))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other._partition == self._partition

    def __hash__(self) -> int:
        return hash((type(self), self._partition))

    def __repr__(self) -> str:
        return 'COREWISE' if self.sharing is None else 'shared(COREWISE, %r)' % (self.sharing,)

    def _groups(
            self,
            obj: Union[
                t3.TuckerTensorTrain, cv.T3CorewiseTangent, cv.T3CorewiseCotangent,
                ut3.UniformTuckerTensorTrain, cv.UT3CorewiseTangent, cv.UT3CorewiseCotangent
            ],
    ) -> Tuple[Tuple[int, ...], ...]:
        """The canonical partition, checked against ``obj``'s mode sizes and Tucker ranks: the modes of a group have
        one tied factor, so equal Tucker ranks (structural)."""
        groups = backend_sharing.validate_sharing(self.sharing, obj.shape)
        if isinstance(obj, (ut3.UniformTuckerTensorTrain, cv.UT3CorewiseTangent, cv.UT3CorewiseCotangent)):
            backend_sharing._validate_group_tucker_rank_masks(obj.masks.tucker_edge_mask, groups)
        else:
            tucker = obj.data[0] if isinstance(obj, t3.TuckerTensorTrain) else obj.coordinates[0]
            backend_sharing._validate_group_tucker_ranks(tucker, groups)
        return groups

    @overload
    def base_point(self, x: t3.TuckerTensorTrain) -> t3.TuckerTensorTrain: ...
    @overload
    def base_point(self, x: ut3.UniformTuckerTensorTrain) -> ut3.UniformTuckerTensorTrain: ...

    def base_point(
            self,
            x: Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
    ) -> Annotated[
        Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
        Spec(properties='tied if sharing, squashed if x, minimal ranks if x, prefix masks if x')
    ]:  # of x's layer
        """The point ``x`` itself: the core space puts no frame at it. Shared, ``x`` with its Tucker factors tied by
        the mean over each group (a tied ``x`` is a fixed point, bit for bit)."""
        match_types(CorewiseGeometry.base_point, locals())
        if self.sharing is None:
            return x
        self._groups(x)
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            return _tied_ut3(x, self.sharing)
        return t3.TuckerTensorTrain(backend_sharing.tucker_tie_factors(x.tucker_cores, self.sharing), x.tt_cores)

    @overload
    def riesz(self, g: cv.T3CorewiseCotangent) -> cv.T3CorewiseTangent: ...
    @overload
    def riesz(self, g: cv.UT3CorewiseCotangent) -> cv.UT3CorewiseTangent: ...

    def riesz(
            self,
            g: Union[cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent],
    ) -> Annotated[Union[cv.T3CorewiseTangent, cv.UT3CorewiseTangent], Spec(properties='tied if sharing')]:  # of g's layer
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = g.pair(v)`` for every vector ``v``.

        The identity on the arrays. Shared, the mean of ``g``'s Tucker arrays over each group: the vector of the
        tied subspace that represents ``g`` restricted to it.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 5, 7), (2, 2, 3), (1, 2, 2, 1))
        >>> g = x.apply_corewise_transpose([np.random.randn(4, N) for N in x.shape], np.random.randn(4))
        >>> geom = t3m.shared(t3m.COREWISE, (0, 0, 1))
        >>> r = geom.riesz(g)
        >>> print(type(r).__name__, bool(np.allclose(r.tucker_coordinates[0], (g.tucker_coordinates[0] + g.tucker_coordinates[1]) / 2)))
        T3CorewiseTangent True
        >>> v = geom.randn(x)                               # a tied vector
        >>> bool(np.isclose(geom.inner(r, v), g.pair(v)))
        True
        """
        match_types(CorewiseGeometry.riesz, locals())
        if isinstance(g, cv.UT3CorewiseCotangent):
            if self.sharing is None:
                return cv.UT3CorewiseTangent(g.coordinates, g.shape, g.masks)
            tied = backend_sharing.ufv_share_tucker_coordinates_corewise(g.coordinates, g.shape, g._coordinate_masks,
                                                                         self._groups(g))
            return cv.UT3CorewiseTangent(tied, g.shape, g.masks)
        if self.sharing is None:
            return cv.T3CorewiseTangent(g.coordinates)
        return cv.T3CorewiseTangent(backend_sharing.fv_share_tucker_coordinates_corewise(
            g.coordinates, self._groups(g)))

    @overload
    def inner(self, u: cv.T3CorewiseTangent, v: cv.T3CorewiseTangent) -> NDArray: ...
    @overload
    def inner(self, u: cv.UT3CorewiseTangent, v: cv.UT3CorewiseTangent) -> NDArray: ...

    def inner(
            self,
            u: Union[cv.T3CorewiseTangent, cv.UT3CorewiseTangent],
            v: Union[
                cv.T3CorewiseTangent,
                Annotated[
                    cv.UT3CorewiseTangent,
                    Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                    Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                    Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+M+(n,)',   value='mn'),
                    Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+M+(r,)', value='mr')
                ],
            ],  # uniform: with u's masks over the stack, whether its own masks have the stack M = C or more of K+C
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The coordinate dot of two vectors, per stack element; the same on the tied subspace.

        It is the vectors' :py:meth:`~t3toolbox.corewise_vectors.T3CorewiseTangent.coordinate_dot`."""
        who = 'CorewiseGeometry.inner'
        uniform = _layer(who, u, v) == 'uniform'
        match_types(CorewiseGeometry.inner, locals())
        if self.sharing is not None:
            self._groups(u)
        return u.coordinate_dot(v) if uniform else u._coordinate_dot(v)

    @overload
    def norm(self, v: cv.T3CorewiseTangent) -> NDArray: ...
    @overload
    def norm(self, v: cv.UT3CorewiseTangent) -> NDArray: ...

    def norm(
            self,
            v: Union[cv.T3CorewiseTangent, cv.UT3CorewiseTangent],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The coordinate norm of a vector, per stack element."""
        match_types(CorewiseGeometry.norm, locals())
        if self.sharing is not None:
            self._groups(v)
        return v.coordinate_norm()

    @overload
    def retract(self, x: t3.TuckerTensorTrain, v: cv.T3CorewiseTangent) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')
    ]: ...
    @overload
    def retract(self, x: ut3.UniformTuckerTensorTrain, v: cv.UT3CorewiseTangent) -> Annotated[
        ut3.UniformTuckerTensorTrain,
        Spec(name='tucker_supercore',       shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn'),
        Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')
    ]: ...

    def retract(
            self,
            x: Annotated[Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain], Spec(properties='tied if sharing')],
            v: Union[
                Annotated[cv.T3CorewiseTangent, Spec(properties='tied if sharing')],
                Annotated[
                    cv.UT3CorewiseTangent,
                    Spec(properties='tied if sharing'),
                    Spec(name='coordinates.dB',         space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                    Spec(name='coordinates.dG',         space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                    Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                    Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+M+(n,)',   value='mn'),
                    Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+M+(r,)', value='mr')
                ],
            ],  # of x's core shapes; uniform: x's masks over the stack, its own with the stack M = C or more of K+C
    ) -> Union[
        Annotated[
            't3.TuckerTensorTrain',
            Spec(properties='tied if sharing, squashed if x, minimal ranks if x'),
            Spec(name='tucker_cores', len='d', elm_shape='K+C+(n[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(properties='tied if sharing, squashed if x, minimal ranks if x, prefix masks if x'),
            Spec(name='tucker_supercore',       shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn'),
            Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')
        ],
    ]:  # of x's layer, with v's stack K
        """The point with the cores ``x + v``.

        ``v`` has ``x``'s core shapes (uniform: padded shapes and masks), checked in every mode; a stack ``K`` in
        front of ``x``'s gives ``K`` points. Shared, the result is the tied point nearest ``x + v`` (the mean of
        each group's Tucker cores), which is ``x + v`` itself when both are tied: safe mode checks that they are.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> v = t3m.COREWISE.randn(x, (3,))                 # three vectors: three points
        >>> y = t3m.COREWISE.retract(x, v)
        >>> print(y.stack_shape, bool(np.allclose(y.tucker_cores[2][1], x.tucker_cores[2] + v.tucker_coordinates[2][1])))
        (3,) True
        """
        who = 'CorewiseGeometry.retract'
        uniform = _layer(who, x, v) == 'uniform'
        match_types(CorewiseGeometry.retract, locals())
        if uniform:
            cv._require_at_point(x, v, who, 'v', cv.UT3CorewiseTangent)
        if self.sharing is not None:
            self._groups(x)
        safety.check_numerical_properties(CorewiseGeometry.retract, locals(), sharing=self.sharing)
        if uniform:
            K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
            cores = ut3_operations.ut3_corewise_add(x.supercores, v.coordinates)
            y = ut3.UniformTuckerTensorTrain(*cores, x.shape, ut3.UT3Masks(*ut3_masking.ut3_corewise_add_masks(x.masks.data, K)))
            return y if self.sharing is None else _tied_ut3(y, self.sharing)
        tucker_cores, tt_cores = cw.corewise_map(lambda a, b: a + b, x.data, v.coordinates)     # C and K+C: x repeated over K
        if self.sharing is not None:
            tucker_cores = backend_sharing.tucker_tie_factors(tucker_cores, self.sharing)
        return t3.TuckerTensorTrain(tuple(tucker_cores), tuple(tt_cores))

    @overload
    def randn(self, x: t3.TuckerTensorTrain, tangent_stack_shape: Tuple[int, ...] = (),
              zero_padding: None = None) -> cv.T3CorewiseTangent: ...
    @overload
    def randn(self, x: ut3.UniformTuckerTensorTrain, tangent_stack_shape: Tuple[int, ...] = (),
              zero_padding: Optional[bool] = None) -> cv.UT3CorewiseTangent: ...

    def randn(
            self,
            x:                    Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
            zero_padding:         Optional[bool] = None,                                     # uniform only; None: True
    ) -> Annotated[Union[cv.T3CorewiseTangent, cv.UT3CorewiseTangent], Spec(properties='tied if sharing')]:  # of x's layer
        """A standard Gaussian vector at ``x``, with a stack ``K``: i.i.d. N(0, 1) arrays of ``x``'s core shapes.

        Shared, their mean over each group: the standard Gaussian on the tied subspace. On the uniform layer
        ``zero_padding=False`` keeps the raw draw in the padding (the real entries are the same either way).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        >>> v = t3m.shared(t3m.COREWISE, (0, 0, 1)).randn(x, (4,))
        >>> print(v.stack_shape, bool(np.array_equal(v.tucker_coordinates[0], v.tucker_coordinates[1])))
        (4, 2) True
        """
        match_types(CorewiseGeometry.randn, locals())
        who = 'CorewiseGeometry.randn'
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            full = tuple(tangent_stack_shape) + tuple(x.stack_shape)
            use_jax = common.tree_contains_jax(x.supercores)
            noise = (common.randn(*((x.d,) + full + (x.n, x.N)), use_jax=use_jax),
                     common.randn(*((x.d,) + full + (x.r, x.n, x.r)), use_jax=use_jax))
            v = cv.UT3CorewiseTangent(noise, x.shape, x.masks)
            if self.sharing is not None:
                v = cv.UT3CorewiseTangent(backend_sharing.ufv_share_tucker_coordinates_corewise(
                    v.coordinates, x.shape, v._coordinate_masks, self._groups(x)), x.shape, x.masks)
            masks = v._coordinate_masks
            real = common._supercore_real_slots(
                lambda c: ufv_masking.ufv_apply_coordinates_masks(c, x.shape, masks), v.coordinates)
            xnp, _, _ = common.get_backend(True, use_jax)
            padding = noise if zero_padding is False else tuple(xnp.zeros((), dtype=c.dtype) for c in noise)
            return cv.UT3CorewiseTangent(tuple(xnp.where(m, c, p) for m, c, p in zip(real, v.coordinates, padding)),
                                         x.shape, x.masks)
        if zero_padding is not None:
            raise TypeError('%s: zero_padding= is an argument of the uniform layer (a ragged T3 has no padding)' % who)
        full = tuple(tangent_stack_shape) + tuple(x.stack_shape)
        noise = fv_operations.fv_coordinates_randn(cv._core_shapes(x.data), full, common.tree_contains_jax(x.data))
        if self.sharing is not None:
            noise = backend_sharing.fv_share_tucker_coordinates_corewise(noise, self._groups(x))
        return cv.T3CorewiseTangent(noise)


MANIFOLD = ManifoldGeometry()    # the fixed-rank Riemannian geometry
COREWISE = CorewiseGeometry()    # the flat geometry of the core space


def shared(
        geometry:  Union[ManifoldGeometry, CorewiseGeometry],  # MANIFOLD or COREWISE
        sharing:   Annotated[Sequence, Spec(len='d')],         # a hashable group label per mode
) -> Union[SharedManifoldGeometry, CorewiseGeometry]:
    '''The geometry with the Tucker factors tied within each sharing group.

    ``shared(MANIFOLD, sharing)`` is a :py:class:`SharedManifoldGeometry`, ``shared(COREWISE, sharing)`` a
    :py:class:`CorewiseGeometry` with that ``sharing``; each serves both layers. Equal partitions give equal
    geometries; a geometry already shared raises ``ValueError``. ``sharing`` is an ordered sequence of ``d`` labels,
    a tuple or a list; a set or a generator, which has no order, raises ``TypeError``.

    Examples
    --------
    >>> import t3toolbox.manifold as t3m
    >>> print(t3m.shared(t3m.MANIFOLD, (0, 0, 1)), t3m.shared(t3m.COREWISE, (0, 0, 1)))
    shared(MANIFOLD, (0, 0, 1)) shared(COREWISE, (0, 0, 1))
    >>> t3m.shared(t3m.COREWISE, ('a', 'a', 'b')) == t3m.shared(t3m.COREWISE, (0, 0, 1))
    True
    '''
    match_types(shared, locals())
    if isinstance(geometry, ManifoldGeometry):
        return SharedManifoldGeometry(tuple(sharing))
    if isinstance(geometry, CorewiseGeometry) and geometry.sharing is None:
        return CorewiseGeometry(tuple(sharing))
    if isinstance(geometry, (SharedManifoldGeometry, CorewiseGeometry)):
        raise ValueError('shared: the geometry is already shared (%r); share the base geometry' % (geometry,))
    raise TypeError('shared: geometry must be MANIFOLD or COREWISE, got %r' % (geometry,))


# Note: exp / log / geodesic (the true Riemannian exponential, logarithm, and geodesics) are
# intentionally omitted -- fixed-rank manifolds have no closed-form geodesics. The library uses the
# retraction (:py:meth:`ManifoldGeometry.retract`) and projective transport
# (:py:meth:`ManifoldGeometry.transport`) as the practical substitutes.


if jax_available:
    import jax

    # The geometries as zero-leaf pytrees whose aux is the geometry itself (value equality and hash): they pass
    # through jit as ordinary arguments, and equal geometries share a compiled program.
    for _cls in (ManifoldGeometry, SharedManifoldGeometry, CorewiseGeometry):
        jax.tree_util.register_pytree_node(_cls, lambda g: ((), g), lambda aux, children: aux)
