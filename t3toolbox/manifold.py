# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The geometries: ``MANIFOLD`` (the fixed-rank manifold), ``shared(MANIFOLD, sharing)`` (tied Tucker factors) and
``COREWISE`` (the core parameter space).

A geometry is three choices: how a frame is put at a point (``base_point``), the metric (``inner``, ``norm``, the Riesz
map ``riesz``) and the retraction. The objects it acts on (``T3Frame``, ``T3BasePoint``, ``T3Tangent``,
``T3Cotangent``) are in :py:mod:`t3toolbox.frame_variations_format`, their uniform twins in
:py:mod:`t3toolbox.uniform_frame_variations_format`. ``MANIFOLD`` and ``shared(MANIFOLD, sharing)`` serve both layers,
one layer per call.
"""
from __future__ import annotations

import numpy as np
import typing as typ
from dataclasses import dataclass

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.uniform_frame_variations_format as ubv
from t3toolbox.frame_variations_format import T3Frame, T3BasePoint, T3Tangent, T3Cotangent
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.ranks as ranks
from t3toolbox.backend.base.common import *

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
        s,                                          # structure: (shape, tucker_ranks, tt_ranks) = ((N0,...), (n0,...), (1,r1,...,1))
        sharing: typ.Optional[typ.Sequence] = None, # len=d, static; one hashable group label per mode (None = unshared)
) -> int:  # dimension of the fixed-rank (shared-factor) T3 manifold
    """Get the dimension of the fixed rank T3 manifold with a given structure.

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
    >>> s = ((15,16,13), (9,10,8), (2,7,6,3))
    >>> mdim = t3m.manifold_dim(s)
    >>> print(mdim)
    578

    In the following more detailed example, we verify that the manifold dim
    is correct by generating an excessive number of random dense tangent vectors
    and performing an SVD on them. The number of nonzero singular values is the
    dimension of the tangent space, which is the dimension of the manifold.

    >>> s = ((5, 6, 3), (5, 3, 2), (2, 2, 4, 1))
    >>> mdim = t3m.manifold_dim(s)
    >>> print(mdim)
    29
    >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn(*s)).frame
    >>> n_entries = t3m.T3Tangent.zeros(frame).to_vector().size
    >>> dense_vv = np.stack([t3m.MANIFOLD.randn(frame).to_dense().reshape(-1)
    ...                      for _ in range(n_entries)])
    >>> ss = np.linalg.svd(dense_vv, compute_uv=False)
    >>> print(int(np.sum(ss > 1e-9 * ss[0])))   # number of nonzero singular values == manifold_dim
    29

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

def _require_type(obj, cls, who: str, what: str) -> None:
    """Structural, every mode: ``obj`` is a ``cls``."""
    if not isinstance(obj, cls):
        raise TypeError('%s: %s must be a %s, got %s' % (who, what, cls.__name__, type(obj).__name__))


# One layer per call. The two layers' classes, and how each converts to the other layer: a mixed call names them.
_CONVERSIONS = (
    (t3.TuckerTensorTrain,           'ragged',  'UniformTuckerTensorTrain.from_t3(x)'),
    (T3Frame,                        'ragged',  'UT3Frame.from_t3frame(frame)'),
    (T3BasePoint,                    'ragged',  'UT3BasePoint.from_t3basepoint(x)'),
    (T3Tangent,                      'ragged',  'UT3Tangent.from_t3tangent(v)'),
    (T3Cotangent,                    'ragged',  'UT3Cotangent.from_t3cotangent(g)'),
    (ut3.UniformTuckerTensorTrain,   'uniform', 'x.to_t3()'),
    (ubv.UT3Frame,                   'uniform', 'frame.to_t3frame()'),
    (ubv.UT3BasePoint,               'uniform', 'x.to_t3basepoint()'),
    (ubv.UT3Tangent,                 'uniform', 'v.to_t3tangent()'),
    (ubv.UT3Cotangent,               'uniform', 'g.to_t3cotangent()'),
)


def _layer_of(obj) -> typ.Tuple[typ.Optional[str], str]:   # (its layer or None, how to convert it to the other)
    for cls, layer, conversion in _CONVERSIONS:
        if isinstance(obj, cls):
            return layer, conversion
    if is_ndarray(obj):    # a dense tensor: an input of the ragged layer only
        return 'ragged', 'none: the uniform layer takes no dense tensor'
    return None, ''


def _layer(who: str, *args) -> str:   # 'ragged' or 'uniform'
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


def _require_orthogonal_frame(frame, who: str) -> None:
    """Safe mode: ``who`` needs an orthonormal frame, ragged or uniform (every stack element)."""
    (ubv._require_orthogonal_frame if isinstance(frame, ubv.UT3Frame) else bvf._require_orthogonal_frame)(frame, who)


def _require_at(x, v, who: str) -> None:
    """The vector or covector ``v`` is at the base point's frame (the same frame: structure in every mode, values in
    safe mode)."""
    if isinstance(v.frame, ubv.UT3Frame):
        _require_type(x, ubv.UT3BasePoint, who, 'the base point')
        ubv._require_same_frame(x.frame, v.frame, who)
    else:
        _require_type(x, T3BasePoint, who, 'the base point')
        bvf._require_same_frame(x.frame, v.frame, who)


def _gauged_coordinates(v, left_boundary, right_boundary, who: str):
    """``v``'s coordinates gauged, ragged ``(V, H)`` or the uniform variations ``.data`` (the frame's orthonormality
    is the caller's check; the backend checks the boundary legs, naming ``who``)."""
    if isinstance(v, ubv.UT3Tangent):
        return utv_operations.utv_oblique_gauge_projection(v.frame.data, v._variations, left_boundary, right_boundary,
                                                           who=who)
    return tv_operations.tv_oblique_gauge_projection(v.frame.data, v.coordinates, left_boundary, right_boundary,
                                                     who=who)


def _uniform_tangent(frame, variations_data) -> ubv.UT3Tangent:   # backend variations .data -> a tangent at frame
    return ubv.UT3Tangent(frame, tuple(variations_data[:2]))


def _project_ambient(
        frame:           T3Frame,
        z:               typ.Union[t3.TuckerTensorTrain, NDArray],
        method:          str,
        shared_data,                                  # the companion, or None
        left_boundary:   typ.Union[None, typ.Literal['ones']],
        right_boundary:  typ.Union[None, typ.Literal['ones']],
        who:             str,
) -> T3Tangent:
    """The ambient projection onto the tangent space at ``frame`` (tied with a companion); no numerical checks."""
    legs = dict(shared_data=shared_data, left_boundary=left_boundary, right_boundary=right_boundary, who=who)
    if isinstance(z, t3.TuckerTensorTrain):
        return T3Tangent(frame, tv_operations.tv_project_t3_onto_tangent_space(frame.data, z.data, **legs))
    if not is_ndarray(z):
        raise TypeError('project_ambient: z must be a TuckerTensorTrain or a dense array, got %s' % type(z).__name__)
    if method == 'contraction':
        return T3Tangent(frame, tv_operations.tv_project_dense_onto_tangent_space(frame.data, z, **legs))
    if method == 't3svd':
        if left_boundary is None or right_boundary is None:
            raise ValueError("project_ambient: method='t3svd' takes a dense z without leg axes; with an open leg use "
                             "method='contraction'")
        stack_shape = tuple(z.shape[:z.ndim - frame.d])
        zt, _, _ = t3.TuckerTensorTrain.t3svd_dense(z, stack_shape=stack_shape)
        return _project_ambient(frame, zt, 'contraction', shared_data, left_boundary, right_boundary, who)
    raise ValueError("project_ambient: method must be 'contraction' or 't3svd', got %r" % (method,))


def _project_ambient_uniform(
        frame:           ubv.UT3Frame,
        z:               ut3.UniformTuckerTensorTrain,
        method:          typ.Optional[str],
        shared_data,                                  # the uniform companion, or None
        who:             str,
        left_boundary:   typ.Union[None, typ.Literal['ones']],
        right_boundary:  typ.Union[None, typ.Literal['ones']],
) -> ubv.UT3Tangent:
    """The ambient projection on the uniform layer (tied with a companion); no numerical checks."""
    if method is not None:
        raise TypeError("%s: method= is an argument of the ragged layer (a dense z); the uniform layer projects a "
                        "UniformTuckerTensorTrain only" % who)
    _require_type(z, ut3.UniformTuckerTensorTrain, who, 'z (on the uniform layer)')
    return _uniform_tangent(frame, utv_operations.utv_project_ut3_onto_tangent_space(
        frame.data, z.data, shared_data=shared_data, left_boundary=left_boundary, right_boundary=right_boundary,
        who=who))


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
    the same vector, gauged    vector -> vector    :py:meth:`T3Tangent.gauged <t3toolbox.frame_variations_format.T3Tangent.gauged>`,
                                                   :py:meth:`UT3Tangent.gauged <t3toolbox.uniform_frame_variations_format.UT3Tangent.gauged>`
    =========================  ==================  ==============================================

    Every member that uses the metric needs an orthonormal frame, checked in safe mode. Those members take
    ``left_boundary=`` and ``right_boundary=``: each boundary leg of the tensors must be open (``None``, the metric of
    the tensors with that leg open) or of size 1 (``'ones'``, the default); a wider leg with ``'ones'``, or any array,
    raises ``ValueError`` in every mode (:doc:`/boundary_legs`).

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

    @typ.overload
    def base_point(self, x: t3.TuckerTensorTrain, left_boundary=..., right_boundary=...) -> T3BasePoint: ...
    @typ.overload
    def base_point(self, x: ut3.UniformTuckerTensorTrain, left_boundary=..., right_boundary=...) -> ubv.UT3BasePoint: ...

    def base_point(
            self,
            x,                                                                        # TuckerTensorTrain or UniformTuckerTensorTrain
            left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or C+(r0,)
            right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rd,) or C+(rd,)
    ):                                                                                # T3BasePoint or UT3BasePoint
        """``x`` with an orthonormal frame at it: :py:func:`~t3toolbox.frame_variations_format.t3_orthogonal_representations`,
        or on the uniform layer :py:func:`~t3toolbox.uniform_frame_variations_format.ut3_orthogonal_representations`,
        with their boundary arguments: a closed leg has size 1 in the frame, an open leg (``None``) is kept
        (:doc:`/boundary_legs`)."""
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            return ubv.ut3_orthogonal_representations(x, left_boundary=left_boundary, right_boundary=right_boundary)
        _require_type(x, t3.TuckerTensorTrain, 'ManifoldGeometry.base_point', 'x')
        return bvf.t3_orthogonal_representations(x, left_boundary=left_boundary, right_boundary=right_boundary)

    @typ.overload
    def riesz(self, g: T3Cotangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def riesz(self, g: ubv.UT3Cotangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def riesz(
            self,
            g,                                                              # T3Cotangent or UT3Cotangent
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):                                                                      # T3Tangent or UT3Tangent, gauged
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = g.pair(v)`` for every ``v``.

        The orthogonal projection ``Π`` of ``g``'s coordinates onto the gauged subspace. The Riemannian gradient of
        a misfit is the Riesz image of its derivative, e.g. ``riesz(frame.apply_transpose(ww, r))``. Each boundary leg
        must be open (``None``) or of size 1 (``'ones'``, the default) (:doc:`/boundary_legs`).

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
        if _layer('ManifoldGeometry.riesz', g) == 'uniform':
            _require_type(g, ubv.UT3Cotangent, 'ManifoldGeometry.riesz', 'g')
            _require_orthogonal_frame(g.frame, 'ManifoldGeometry.riesz')
            return _uniform_tangent(g.frame, utv_operations.utv_orthogonal_gauge_projection(
                g.frame.data, g._variations, left_boundary=left_boundary, right_boundary=right_boundary,
                who='ManifoldGeometry.riesz'))
        _require_type(g, T3Cotangent, 'ManifoldGeometry.riesz', 'g')
        _require_orthogonal_frame(g.frame, 'ManifoldGeometry.riesz')
        return T3Tangent(g.frame, tv_operations.tv_orthogonal_gauge_projection(
            g.frame.data, g.coordinates, left_boundary=left_boundary, right_boundary=right_boundary,
            who='ManifoldGeometry.riesz'))

    @typ.overload
    def inner(self, u: T3Tangent, v: T3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...
    @typ.overload
    def inner(self, u: ubv.UT3Tangent, v: ubv.UT3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...

    def inner(
            self,
            u,                                                              # T3Tangent or UT3Tangent
            v,                                                              # at u's frame
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ) -> NDArray:                                                           # shape=K+C
        """The inner product of the two vectors' tensors: both gauged, then the coordinate dot. Same frame.

        Each boundary leg must be open (``None``) or of size 1 (``'ones'``, the default); with ``None`` it is the
        inner product of the tensors with that leg open (:doc:`/boundary_legs`).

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
        if _layer('ManifoldGeometry.inner', u, v) == 'uniform':
            _require_type(u, ubv.UT3Tangent, 'ManifoldGeometry.inner', 'u')
            u._check_same_frame(v, 'ManifoldGeometry.inner')
            _require_orthogonal_frame(u.frame, 'ManifoldGeometry.inner')
            gauged = lambda w: ubv.UT3Tangent(w.frame, tuple(_gauged_coordinates(
                w, left_boundary, right_boundary, 'ManifoldGeometry.inner')[:2]))
            gu = gauged(u)
            return gu.coordinate_dot(gu if v is u else gauged(v))
        _require_type(u, T3Tangent, 'ManifoldGeometry.inner', 'u')
        _require_type(v, T3Tangent, 'ManifoldGeometry.inner', 'v')
        u._check_same_frame(v, 'ManifoldGeometry.inner')
        _require_orthogonal_frame(u.frame, 'ManifoldGeometry.inner')
        gu = _gauged_coordinates(u, left_boundary, right_boundary, 'ManifoldGeometry.inner')
        gv = gu if v is u else _gauged_coordinates(v, left_boundary, right_boundary, 'ManifoldGeometry.inner')
        return cw.corewise_stack_dot(gu, gv, len(u.stack_shape))

    @typ.overload
    def norm(self, v: T3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
             right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...
    @typ.overload
    def norm(self, v: ubv.UT3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
             right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...

    def norm(
            self,
            v,                                                              # T3Tangent or UT3Tangent
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ) -> NDArray:                                                           # shape=K+C
        """The norm of the vector's tensor: gauged, then the coordinate norm. The boundary arguments are those of
        :py:meth:`inner`.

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
        if _layer('ManifoldGeometry.norm', v) == 'uniform':
            _require_type(v, ubv.UT3Tangent, 'ManifoldGeometry.norm', 'v')
            _require_orthogonal_frame(v.frame, 'ManifoldGeometry.norm')
            return ubv.UT3Tangent(v.frame, tuple(_gauged_coordinates(
                v, left_boundary, right_boundary, 'ManifoldGeometry.norm')[:2])).coordinate_norm()
        _require_type(v, T3Tangent, 'ManifoldGeometry.norm', 'v')
        _require_orthogonal_frame(v.frame, 'ManifoldGeometry.norm')
        return cw.corewise_stack_norm(_gauged_coordinates(v, left_boundary, right_boundary, 'ManifoldGeometry.norm'),
                                      len(v.stack_shape))

    @typ.overload
    def retract(self, x: T3BasePoint, v: T3Tangent) -> t3.TuckerTensorTrain: ...
    @typ.overload
    def retract(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent) -> ut3.UniformTuckerTensorTrain: ...

    def retract(self, x, v):   # v at x's frame; the result at x's ranks
        """The point ``x + v`` truncated back to ``x``'s ranks by the T3-SVD.

        A retraction of second order on a frame of minimal rank (it agrees with the exponential map to second order).
        On a frame of more than minimal rank it is a first-order retraction that drops the redundant rank. ``v`` must
        be at ``x``'s frame: core shapes (and on the uniform layer the masks) are checked in every mode, values in safe
        mode. The result depends on the tensor ``x + v`` only, so the frame need not be orthonormal. The uniform
        retraction needs ``d >= 2``.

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
        if _layer('ManifoldGeometry.retract', x, v) == 'uniform':
            _require_type(v, ubv.UT3Tangent, 'ManifoldGeometry.retract', 'v')
            _require_at(x, v, 'ManifoldGeometry.retract')
            return ubv._ut3_from_data(utv_operations.utv_retract(x.frame.data, x.centers, v._variations))
        _require_type(v, T3Tangent, 'ManifoldGeometry.retract', 'v')
        _require_at(x, v, 'ManifoldGeometry.retract')
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, v.coordinates))

    @typ.overload
    def project_ambient(self, frame: T3Frame, z: typ.Union[t3.TuckerTensorTrain, NDArray],
                        method: typ.Optional[str] = None, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                        right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def project_ambient(self, frame: ubv.UT3Frame, z: ut3.UniformTuckerTensorTrain, method: None = None,
                        left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                        right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def project_ambient(
            self,
            frame,
            z,                                                              # a T3, or a dense array (ragged); a uniform T3 (uniform); stack K + C
            method:          typ.Optional[str] = None,                      # ragged, dense z: 'contraction' (None) or 't3svd' (T3-SVD first)
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):                                                                      # a gauged tangent at frame
        """The orthogonal projection of the tensor ``z`` onto the tangent space at ``frame``.

        ``z - project_ambient(frame, z)`` is orthogonal to the tangent space. Applied to the ambient gradient of a
        function it gives the Riemannian gradient. On the uniform layer ``z`` is a ``UniformTuckerTensorTrain``: there
        is no dense input, and ``method=`` raises.

        Each boundary leg of the frame must be open (``None``) or of size 1 (``'ones'``, the default). With
        ``'ones'`` a leg of ``z`` is closed with ones, whatever its size. With ``None`` the leg is open on ``z`` too
        and the sizes must agree: a T3 keeps it as its boundary leg, a dense ``z`` has it as an axis, the left leg
        first and the right leg last, as ``to_dense`` returns them (``method='t3svd'`` raises then). See
        :doc:`/boundary_legs`.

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

        With the legs open, on a frame of a tensor whose boundary legs have sizes 2 and 3:

        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = t3m.MANIFOLD.base_point(x, left_boundary=None, right_boundary=None).frame
        >>> open_legs = dict(left_boundary=None, right_boundary=None)
        >>> z = np.random.randn(2, 5, 6, 7, 3)                   # the left leg first, the right leg last
        >>> pz = t3m.MANIFOLD.project_ambient(frame, z, **open_legs)
        >>> print(pz.to_dense(**open_legs).shape)
        (2, 5, 6, 7, 3)
        >>> v = t3m.MANIFOLD.randn(frame, **open_legs)
        >>> bool(np.isclose(np.sum((z - pz.to_dense(**open_legs)) * v.to_dense(**open_legs)), 0.0))
        True
        """
        if _layer('ManifoldGeometry.project_ambient', frame, z) == 'uniform':
            _require_type(frame, ubv.UT3Frame, 'ManifoldGeometry.project_ambient', 'frame')
            _require_orthogonal_frame(frame, 'ManifoldGeometry.project_ambient')
            return _project_ambient_uniform(frame, z, method, None, 'ManifoldGeometry.project_ambient',
                                            left_boundary, right_boundary)
        _require_type(frame, T3Frame, 'ManifoldGeometry.project_ambient', 'frame')
        _require_orthogonal_frame(frame, 'ManifoldGeometry.project_ambient')
        return _project_ambient(frame, z, 'contraction' if method is None else method, None,
                                left_boundary, right_boundary, 'ManifoldGeometry.project_ambient')

    @typ.overload
    def transport(self, v: T3Tangent, frame: T3Frame, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                  right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def transport(self, v: ubv.UT3Tangent, frame: ubv.UT3Frame, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                  right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def transport(
            self,
            v,                                                              # T3Tangent or UT3Tangent
            frame,                                                          # the new frame, of v's layer
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):                                                                      # a gauged tangent at frame
        """Projective transport: ``v``'s tensor projected onto the tangent space at ``frame``.

        ``v`` is read through its tensor (``to_t3``), which asks nothing of its frame. The boundary arguments are
        those of :py:meth:`project_ambient`, with ``v``'s tensor as ``z``: with ``'ones'`` the new frame's leg has size
        1 and ``v``'s leg is closed with ones; with ``None`` the leg is open on both and the sizes must agree.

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
        if _layer('ManifoldGeometry.transport', v, frame) == 'uniform':
            _require_type(v, ubv.UT3Tangent, 'ManifoldGeometry.transport', 'v')
            _require_type(frame, ubv.UT3Frame, 'ManifoldGeometry.transport', 'frame')
            _require_orthogonal_frame(frame, 'ManifoldGeometry.transport')
            return _project_ambient_uniform(frame, v.to_ut3(), None, None, 'ManifoldGeometry.transport',
                                            left_boundary, right_boundary)
        _require_type(v, T3Tangent, 'ManifoldGeometry.transport', 'v')
        _require_type(frame, T3Frame, 'ManifoldGeometry.transport', 'frame')
        _require_orthogonal_frame(frame, 'ManifoldGeometry.transport')
        return _project_ambient(frame, v.to_t3(), 'contraction', None, left_boundary, right_boundary,
                                'ManifoldGeometry.transport')

    @typ.overload
    def randn(self, frame: T3Frame, stack_shape: typ.Tuple[int, ...] = (), entrywise: bool = False,
              zero_padding: None = None, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def randn(self, frame: ubv.UT3Frame, stack_shape: typ.Tuple[int, ...] = (), entrywise: bool = False,
              zero_padding: typ.Optional[bool] = None, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def randn(
            self,
            frame,
            stack_shape:     typ.Tuple[int, ...] = (),                      # K
            entrywise:       bool = False,                                  # True: the white-noise coordinates themselves
            zero_padding:    typ.Optional[bool] = None,                     # uniform only; None: True. False: the padding is the raw draw
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):
        """A standard Gaussian vector on the tangent space at ``frame``, with a stack ``K``.

        Entrywise N(0, 1) coordinates are the standard Gaussian covector; the default draw is its Riesz image, which
        is gauged. ``entrywise=True`` returns the same arrays read as a vector: not gauged, and not the standard
        Gaussian on the tangent space. On the uniform layer the padding is zero, or with ``zero_padding=False`` the
        raw draw (the real entries are the same either way). Each boundary leg must be open (``None``, the Gaussian
        of the tensors with that leg open) or of size 1 (``'ones'``, the default) (:doc:`/boundary_legs`). With
        ``entrywise=True`` the legs are not checked: white-noise arrays read as a tangent do not depend on them.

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
        if _layer('ManifoldGeometry.randn', frame) == 'uniform':
            _require_type(frame, ubv.UT3Frame, 'ManifoldGeometry.randn', 'frame')
            noise = ubv._noise(frame, stack_shape)
            v = ubv.UT3Tangent(frame, noise)
            if not entrywise:
                _require_orthogonal_frame(frame, 'ManifoldGeometry.randn')
                v = _uniform_tangent(frame, utv_operations.utv_orthogonal_gauge_projection(
                    frame.data, v._variations, left_boundary=left_boundary, right_boundary=right_boundary,
                    who='ManifoldGeometry.randn'))
            return ubv._with_padding(v, None if zero_padding is None or zero_padding else noise)
        if zero_padding is not None:
            raise TypeError('ManifoldGeometry.randn: zero_padding= is an argument of the uniform layer (a ragged '
                            'frame has no padding)')
        _require_type(frame, T3Frame, 'ManifoldGeometry.randn', 'frame')
        full_stack = tuple(stack_shape) + frame.stack_shape
        noise = fv_operations.fv_variations_randn(frame.coordinate_shapes, full_stack, frame.contains_jax)
        if entrywise:
            return T3Tangent(frame, noise)
        _require_orthogonal_frame(frame, 'ManifoldGeometry.randn')
        return T3Tangent(frame, tv_operations.tv_orthogonal_gauge_projection(
            frame.data, noise, left_boundary=left_boundary, right_boundary=right_boundary, who='ManifoldGeometry.randn'))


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
    partitions give equal geometries, whatever the labels' spelling. The members that use the metric take the
    boundary arguments of :py:class:`ManifoldGeometry`: each boundary leg open or of size 1 (:doc:`/boundary_legs`).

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
    sharing: typ.Tuple   # len=d; one hashable group label per mode

    def __post_init__(self):
        labels = tuple(self.sharing)
        for ii, label in enumerate(labels):
            try:
                hash(label)
            except TypeError:
                raise ValueError('sharing labels must be hashable; got %r at mode %d' % (label, ii))
        object.__setattr__(self, 'sharing', labels)

    @property
    def _partition(self) -> typ.Tuple[typ.Tuple[int, ...], ...]:
        return backend_sharing._groups_from_labels(self.sharing, len(self.sharing))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other._partition == self._partition

    def __hash__(self) -> int:
        return hash((type(self), self._partition))

    def __repr__(self) -> str:
        return 'shared(MANIFOLD, %r)' % (self.sharing,)

    def groups(self, shape: typ.Sequence[int]) -> typ.Tuple[typ.Tuple[int, ...], ...]:
        """The canonical partition of the modes, checked against the mode sizes ``shape`` (structural)."""
        return backend_sharing.validate_sharing(self.sharing, shape)

    def _require_point(self, x, who: str) -> str:   # x's layer
        """``x`` is a base point whose Tucker factors have one rank and one slot layout within each group
        (structural, every mode); in safe mode its frame is orthonormal and its factors are tied."""
        groups = self.groups(x.shape) if isinstance(x, (T3BasePoint, ubv.UT3BasePoint)) else None
        if isinstance(x, ubv.UT3BasePoint):
            layer, frame = 'uniform', x.frame
            tucker = frame.data[0]
            backend_sharing._validate_group_tucker_rank_masks(frame.masks.down_mask, groups)
            residual = lambda: backend_sharing.ut3_sharing_residual(
                (tucker, frame.data[2], frame.shape, (frame.data[5][0], frame.data[5][2])), self.sharing)
        else:
            if not isinstance(x, T3BasePoint):
                raise TypeError('%s: x must be a T3BasePoint or a UT3BasePoint, got %s' % (who, type(x).__name__))
            layer, frame = 'ragged', x.frame
            tucker = frame.down_tucker_cores
            for group in groups:
                if len({tuple(np.shape(tucker[ii])) for ii in group}) > 1:
                    raise ValueError('%s: the Tucker cores of a sharing group must have one shape (tied factors have '
                                     'one shared rank); group %r has %r'
                                     % (who, group, tuple(tuple(np.shape(tucker[ii])) for ii in group)))
            residual = lambda: backend_sharing.t3_sharing_residual((tucker, ()), self.sharing)
        _require_orthogonal_frame(frame, who)
        if safety.checks_active(tucker):
            atol = safety.effective_rtol(tucker)
            safety.require(
                bool((residual() <= atol).all()),
                '{} requires the Tucker factors to be tied within each sharing group. Make the base point with '
                'this geometry\'s base_point, or run in unsafe mode (safety.unsafe()).'.format(who))
        return layer

    def _companion(self, x, shared_data):
        """The companion of ``x``: ``shared_data`` if given, which must be of ``x``'s layer (structural, every mode)."""
        if shared_data is None:
            return self.shared_frame_data(x)
        layer = 'uniform' if isinstance(x, ubv.UT3BasePoint) else 'ragged'
        if shared_data.layout != layer:
            raise TypeError('SharedManifoldGeometry: every argument of one call is of one layer, ragged or uniform; '
                            'got a %s base point and a companion (shared_data=) of the %s layer. Make the companion '
                            'with shared_frame_data(x) of this base point.' % (layer, shared_data.layout))
        return shared_data

    @typ.overload
    def base_point(self, x: t3.TuckerTensorTrain, left_boundary=..., right_boundary=...) -> T3BasePoint: ...
    @typ.overload
    def base_point(self, x: ut3.UniformTuckerTensorTrain, left_boundary=..., right_boundary=...) -> ubv.UT3BasePoint: ...

    def base_point(
            self,
            x,                                                                        # TuckerTensorTrain or UniformTuckerTensorTrain
            left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or C+(r0,)
            right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rd,) or C+(rd,)
    ):                                                                                # x, tied, at an orthonormal frame
        """``x`` with an orthonormal frame at it, after tying its factors by the mean over each group.

        A tied ``x`` is a fixed point of the tying, bit for bit. The boundary arguments are those of
        :py:meth:`ManifoldGeometry.base_point`."""
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            self.groups(x.shape)
            return ubv.ut3_orthogonal_representations(
                ubv._ut3_from_data(backend_sharing.ut3_tie_tucker_factors(x.data, self.sharing)),
                left_boundary=left_boundary, right_boundary=right_boundary)
        _require_type(x, t3.TuckerTensorTrain, 'SharedManifoldGeometry.base_point', 'x')
        self.groups(x.shape)
        return bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain(*backend_sharing.t3_tie_tucker_factors(x.data, self.sharing)),
            left_boundary=left_boundary, right_boundary=right_boundary)

    @typ.overload
    def shared_frame_data(self, x: T3BasePoint) -> backend_sharing.SharedFrameData: ...
    @typ.overload
    def shared_frame_data(self, x: ubv.UT3BasePoint) -> backend_sharing.SharedFrameData: ...

    def shared_frame_data(self, x):   # the companion: the centers' factors and their group SVD
        """The companion of the base point ``x``: the factors ``S_iᵀ`` and the SVD of their stack per group.

        Its ``svd_s`` is the group spectrum."""
        if isinstance(x, ubv.UT3BasePoint):
            return backend_sharing.ufv_shared_frame_data(x.frame.data, x.centers, self.groups(x.shape))
        _require_type(x, T3BasePoint, 'SharedManifoldGeometry.shared_frame_data', 'x')
        return backend_sharing.fv_shared_frame_data(x.frame.data, x.centers, self.groups(x.shape))

    @typ.overload
    def riesz(self, x: T3BasePoint, g: T3Cotangent,
              shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
              left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def riesz(self, x: ubv.UT3BasePoint, g: ubv.UT3Cotangent,
              shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
              left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def riesz(self, x, g, shared_data=None, left_boundary='ones', right_boundary='ones'):   # g at x's frame; -> tied, gauged
        """The tied vector that represents the covector ``g`` restricted to the tied tangent space at ``x``. The
        boundary arguments are those of :py:meth:`ManifoldGeometry.riesz`."""
        who = 'SharedManifoldGeometry.riesz'
        if _layer(who, x, g) == 'uniform':
            _require_type(g, ubv.UT3Cotangent, who, 'g')
            _require_at(x, g, who)
            self._require_point(x, who)
            return _uniform_tangent(x.frame, utv_operations.utv_orthogonal_gauge_projection(
                x.frame.data, g._variations, shared_data=self._companion(x, shared_data),
                left_boundary=left_boundary, right_boundary=right_boundary, who=who))
        _require_type(g, T3Cotangent, who, 'g')
        _require_at(x, g, who)
        self._require_point(x, who)
        return T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, g.coordinates, shared_data=self._companion(x, shared_data),
            left_boundary=left_boundary, right_boundary=right_boundary, who=who))

    @typ.overload
    def inner(self, u: T3Tangent, v: T3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...
    @typ.overload
    def inner(self, u: ubv.UT3Tangent, v: ubv.UT3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...

    def inner(self, u, v, left_boundary='ones', right_boundary='ones'):   # -> shape=K+C
        """The inner product of the tensors, as :py:meth:`ManifoldGeometry.inner`: the tied subspace's metric is
        the restriction."""
        return MANIFOLD.inner(u, v, left_boundary, right_boundary)

    @typ.overload
    def norm(self, v: T3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
             right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...
    @typ.overload
    def norm(self, v: ubv.UT3Tangent, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
             right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> NDArray: ...

    def norm(self, v, left_boundary='ones', right_boundary='ones'):   # -> shape=K+C
        """The norm of the tensor, as :py:meth:`ManifoldGeometry.norm`."""
        return MANIFOLD.norm(v, left_boundary, right_boundary)

    @typ.overload
    def retract(self, x: T3BasePoint, v: T3Tangent,
                shared_data: typ.Optional[backend_sharing.SharedFrameData] = None) -> t3.TuckerTensorTrain: ...
    @typ.overload
    def retract(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent,
                shared_data: typ.Optional[backend_sharing.SharedFrameData] = None) -> ut3.UniformTuckerTensorTrain: ...

    @staticmethod
    def _require_tied_vector(
            coordinates,      # gauged coordinates: ragged (V, H), or the uniform variations .data
            companion,        # the base point's companion (shared_frame_data)
            who:       str,   # the caller, for the message
            why:       str,   # what an untied vector would give, for the message
    ) -> None:
        """Safe mode: the gauged ``coordinates`` are a tied vector, a tangent of the shared manifold (their tied
        residual within ``safety.effective_rtol``). Skipped in unsafe mode and under a jax trace."""
        uniform = not isinstance(coordinates[0], (tuple, list))
        arrays = coordinates[:2] if uniform else coordinates
        residual = (backend_sharing.ufv_tied_variations_residual if uniform
                    else backend_sharing.fv_tied_variations_residual)
        if safety.checks_active(arrays):
            atol = safety.effective_rtol(arrays)
            safety.require(
                bool((residual(coordinates, companion) <= atol).all()),
                '%s requires a tied vector (project_tied makes one); %s. Run in unsafe mode (safety.unsafe()) to '
                'skip.' % (who, why))

    def retract(self, x, v, shared_data=None):   # v tied, at x's frame; -> tied, at x's ranks
        """The tied point ``x + v`` truncated to ``x``'s ranks by the grouped T3-SVD; it stays exactly tied.

        ``v`` is gauged first. Safe mode checks, besides the frame, that ``x``'s factors are tied and that ``v`` is a
        tied vector (an untied one would be silently projected); :py:meth:`project_tied` makes one."""
        who = 'SharedManifoldGeometry.retract'
        uniform = _layer(who, x, v) == 'uniform'
        _require_type(v, ubv.UT3Tangent if uniform else T3Tangent, who, 'v')
        _require_at(x, v, who)
        self._require_point(x, who)
        companion = self._companion(x, shared_data)
        coordinates = _gauged_coordinates(v, None, None, who)       # the gauge of the open tensor: right at any leg
        self._require_tied_vector(coordinates, companion, who, 'an untied one would be silently projected')
        if uniform:
            return ubv._ut3_from_data(utv_operations.utv_retract(x.frame.data, x.centers, coordinates,
                                                             shared_data=companion))
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, coordinates,
                                                              shared_data=companion))

    @typ.overload
    def project_ambient(self, x: T3BasePoint, z: typ.Union[t3.TuckerTensorTrain, NDArray],
                        method: typ.Optional[str] = None,
                        shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                        left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                        right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def project_ambient(self, x: ubv.UT3BasePoint, z: ut3.UniformTuckerTensorTrain, method: None = None,
                        shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                        left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                        right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def project_ambient(
            self,
            x,
            z,                                                              # as ManifoldGeometry.project_ambient
            method:          typ.Optional[str] = None,                      # ragged, dense z: 'contraction' (None) or 't3svd'
            shared_data:     typ.Optional[backend_sharing.SharedFrameData] = None,
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):                                                                      # tied, gauged
        """The orthogonal projection of the tensor ``z`` onto the tied tangent space at ``x``. The boundary
        arguments are those of :py:meth:`ManifoldGeometry.project_ambient`."""
        who = 'SharedManifoldGeometry.project_ambient'
        if _layer(who, x, z) == 'uniform':
            self._require_point(x, who)
            return _project_ambient_uniform(x.frame, z, method, self._companion(x, shared_data), who,
                                            left_boundary, right_boundary)
        self._require_point(x, who)
        return _project_ambient(x.frame, z, 'contraction' if method is None else method,
                                self._companion(x, shared_data), left_boundary, right_boundary, who)

    @typ.overload
    def transport(self, v: T3Tangent, x: T3BasePoint,
                  shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                  left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                  right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def transport(self, v: ubv.UT3Tangent, x: ubv.UT3BasePoint,
                  shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                  left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                  right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def transport(self, v, x, shared_data=None, left_boundary='ones', right_boundary='ones'):   # x the new base point; -> tied, at x's frame
        """Projective transport: ``v``'s tensor projected onto the tied tangent space at ``x``. Safe mode checks that
        ``x``'s factors are tied. The boundary arguments are those of :py:meth:`ManifoldGeometry.transport`."""
        who = 'SharedManifoldGeometry.transport'
        if _layer(who, v, x) == 'uniform':
            _require_type(v, ubv.UT3Tangent, who, 'v')
            self._require_point(x, who)
            return _project_ambient_uniform(x.frame, v.to_ut3(), None, self._companion(x, shared_data), who,
                                            left_boundary, right_boundary)
        _require_type(v, T3Tangent, who, 'v')
        self._require_point(x, who)
        return _project_ambient(x.frame, v.to_t3(), 'contraction', self._companion(x, shared_data),
                                left_boundary, right_boundary, who)

    @typ.overload
    def randn(self, x: T3BasePoint, stack_shape: typ.Tuple[int, ...] = (),
              shared_data: typ.Optional[backend_sharing.SharedFrameData] = None, zero_padding: None = None,
              left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def randn(self, x: ubv.UT3BasePoint, stack_shape: typ.Tuple[int, ...] = (),
              shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
              zero_padding: typ.Optional[bool] = None, left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
              right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def randn(
            self,
            x,
            stack_shape:     typ.Tuple[int, ...] = (),                      # K
            shared_data:     typ.Optional[backend_sharing.SharedFrameData] = None,
            zero_padding:    typ.Optional[bool] = None,                     # uniform only; None: True. False: the padding is the raw draw
            left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
            right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
    ):                                                                      # tied, gauged
        """A standard Gaussian vector on the tied tangent space at ``x``: the Riesz image of white noise. On the
        uniform layer, ``zero_padding`` as in :py:meth:`ManifoldGeometry.randn`; the boundary arguments as there."""
        who = 'SharedManifoldGeometry.randn'
        if self._require_point(x, who) == 'uniform':
            noise = ubv._noise(x.frame, stack_shape)
            v = _uniform_tangent(x.frame, utv_operations.utv_orthogonal_gauge_projection(
                x.frame.data, ubv._variations_data(x.frame, noise), shared_data=self._companion(x, shared_data),
                left_boundary=left_boundary, right_boundary=right_boundary, who=who))
            return ubv._with_padding(v, None if zero_padding is None or zero_padding else noise)
        if zero_padding is not None:
            raise TypeError('%s: zero_padding= is an argument of the uniform layer (a ragged frame has no padding)'
                            % who)
        full_stack = tuple(stack_shape) + x.stack_shape
        noise = fv_operations.fv_variations_randn(x.frame.coordinate_shapes, full_stack, x.contains_jax)
        return T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, noise, shared_data=self._companion(x, shared_data),
            left_boundary=left_boundary, right_boundary=right_boundary, who=who))

    @typ.overload
    def project_tied(self, x: T3BasePoint, v: T3Tangent,
                     shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                     left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                     right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> T3Tangent: ...
    @typ.overload
    def project_tied(self, x: ubv.UT3BasePoint, v: ubv.UT3Tangent,
                     shared_data: typ.Optional[backend_sharing.SharedFrameData] = None,
                     left_boundary: typ.Union[None, typ.Literal['ones']] = 'ones',
                     right_boundary: typ.Union[None, typ.Literal['ones']] = 'ones') -> ubv.UT3Tangent: ...

    def project_tied(self, x, v, shared_data=None, left_boundary='ones', right_boundary='ones'):   # v at x's frame; -> tied, gauged
        """The tied vector nearest ``v``: the orthogonal projection of ``x``'s tangent space onto the tied one.

        ``v`` is gauged, then one clipped least-squares solve per group against the companion's SVD
        (:py:func:`~t3toolbox.backend.algebra.sharing.fv_share_tucker_variations`). The boundary arguments are those
        of :py:meth:`ManifoldGeometry.inner`: each leg open or of size 1.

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
        if _layer(who, x, v) == 'uniform':
            _require_type(v, ubv.UT3Tangent, who, 'v')
            _require_at(x, v, who)
            self._require_point(x, who)
            return _uniform_tangent(x.frame, backend_sharing.ufv_share_tucker_variations(
                _gauged_coordinates(v, left_boundary, right_boundary, who), self._companion(x, shared_data)))
        _require_type(v, T3Tangent, who, 'v')
        _require_at(x, v, who)
        self._require_point(x, who)
        tied = backend_sharing.fv_share_tucker_variations(_gauged_coordinates(v, left_boundary, right_boundary, who),
                                                          self._companion(x, shared_data))
        return T3Tangent(x.frame, tied)


############################################
##########    The core space    ############
############################################

class CorewiseGeometry:
    """The Euclidean geometry of the core parameter space ``P`` (the over-parametrized cover of ``M``).

    Optimization happens *on* the raw cores: tangents are perturbations of the cores ``(B, G, G, G)``
    (the non-orthonormal frame whose up/left/right cores are all the TT cores ``G``), the metric is
    the plain Euclidean (coordinate) inner product, the "projection" is the identity (no gauge), and the
    retraction is vector addition in the cores. The corewise gradient is a
    :py:class:`T3Tangent` at this frame. Gauge directions lie in the kernel of the
    pushforward, so the Gauss-Newton Hessian is gauge-singular (fine for Adam / L-BFGS, needs
    regularization for Newton). Use the module singleton :py:data:`COREWISE`. The manifold counterpart is
    :py:class:`ManifoldGeometry`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
    >>> frame = t3m.COREWISE.frame(x)            # the (B, G, G, G) frame
    >>> v = t3m.COREWISE.randn(frame)            # raw randn cores (no gauge)
    >>> y = t3m.COREWISE.retract(v)              # additive: cores += v (a multilinear curve on M)
    >>> B, G = x.data
    >>> dB, dG = v.coordinates
    >>> ref = t3.TuckerTensorTrain(tuple(b + db for b, db in zip(B, dB)),
    ...                            tuple(g + dg for g, dg in zip(G, dG)))
    >>> print(bool(np.allclose(y.to_dense(), ref.to_dense())))
    True
    """

    def frame(
            self,
            x:  t3.TuckerTensorTrain,
    ) -> T3Frame:  # the (B, G, G, G) non-orthonormal frame at x
        """The core-parameter frame at ``x``: ``(B, G, G, G)`` (up/left/right all the TT cores ``G``)."""
        return T3Frame(*fv_conversions.t3_corewise_frame(x.data))

    def randn(
            self,
            frame:          T3Frame,
            stack_shape:    typ.Tuple[int, ...] = (),  # K
    ) -> T3Tangent:  # raw random tangent at frame (ungauged)
        """Random tangent at ``frame``: i.i.d. N(0, 1) coordinates (the natural corewise Gaussian)."""
        full_stack = tuple(stack_shape) + frame.stack_shape  # K + C
        return T3Tangent(frame, fv_operations.fv_variations_randn(frame.coordinate_shapes, full_stack,
                                                                  frame.contains_jax))

    def project(
            self,
            v:  T3Tangent,
    ) -> T3Tangent:  # v unchanged (no gauge on the core parameter space)
        """The identity: the core parameter space is Euclidean, with no gauge projection."""
        return v

    def inner(
            self,
            t1: T3Tangent,
            t2: T3Tangent,
    ) -> NDArray:  # shape=K+C
        """The **Euclidean** (coordinate) inner product of two tangents on the core parameter space:
        :py:meth:`T3Tangent.coordinate_dot`, with the same-frame check."""
        return t1.coordinate_dot(t2)

    def norm(
            self,
            t:  T3Tangent,
    ) -> NDArray:  # shape=K+C
        """The **Euclidean** (coordinate) norm of a tangent (:py:meth:`T3Tangent.coordinate_norm`)."""
        return t.coordinate_norm()

    def retract(
            self,
            p:  T3Tangent,  # step (a corewise tangent at frame = (B, G, G, G))
    ) -> t3.TuckerTensorTrain:  # additive retraction: cores += p
        """Additive retraction: add the coordinates to the point's cores (``cores += p``).

        Recovers the point ``(B, G)`` from ``p.frame`` (which :py:meth:`frame` built as ``(B, G, G, G)``)
        and adds the coordinates. ``p`` must be a corewise tangent (a frame from :py:meth:`frame`).

        A MANIFOLD-frame tangent is rejected whenever that is structurally detectable (its up/left
        slots hold different cores, e.g. a slack frame with ``nU != nD``); when the
        manifold frame happens to have identically-shaped slots the two frame kinds are structurally
        indistinguishable, and pairing each geometry with its own frames is the caller's contract.
        """
        up_shapes = tuple(np.shape(c) for c in p.frame.up_tt_cores)
        left_shapes = tuple(np.shape(c) for c in p.frame.left_tt_cores)
        if up_shapes != left_shapes:
            raise ValueError(
                'COREWISE.retract needs a tangent at a COREWISE frame (COREWISE.frame(x) / .randn), '
                'whose up/left/right slots hold the SAME cores (B, G, G, G); this tangent lives at a '
                'MANIFOLD frame (up core shapes %s vs left core shapes %s) -- use MANIFOLD.retract.'
                % (up_shapes, left_shapes))
        x_data = (p.frame.down_tucker_cores, p.frame.left_tt_cores)  # (B, G) from the (B, G, G, G) frame
        return t3.TuckerTensorTrain(*cw.corewise_add(x_data, p.coordinates))


MANIFOLD = ManifoldGeometry()    # the fixed-rank Riemannian geometry
COREWISE = CorewiseGeometry()    # the core parameter-space Euclidean geometry (no gauge, additive retraction)


def shared(
        geometry,                   # MANIFOLD, COREWISE or UNIFORM_COREWISE
        sharing:    typ.Sequence,   # len=d; one hashable group label per mode
):
    '''The geometry with the Tucker factors tied within each sharing group.

    ``shared(MANIFOLD, sharing)`` is a :py:class:`SharedManifoldGeometry`, for both layers. On the corewise geometries
    it is the wrapper :py:class:`~t3toolbox.shared_geometry.SharedGeometry`. Equal partitions give equal
    geometries.'''
    if isinstance(geometry, ManifoldGeometry):
        return SharedManifoldGeometry(tuple(sharing))
    if isinstance(geometry, SharedManifoldGeometry):
        raise ValueError('shared: the geometry is already shared (%r); share the base geometry' % (geometry,))
    import t3toolbox.shared_geometry as sg
    return sg.SharedGeometry(geometry, sharing)


# Note: exp / log / geodesic (the true Riemannian exponential, logarithm, and geodesics) are
# intentionally omitted -- fixed-rank manifolds have no closed-form geodesics. The library uses the
# retraction (:py:meth:`ManifoldGeometry.retract`) and projective transport
# (:py:meth:`ManifoldGeometry.transport`) as the practical substitutes.


if jax_available:
    import jax

    # The geometries as zero-leaf pytrees whose aux is the geometry itself (value equality and hash): they pass
    # through jit as ordinary arguments, and equal geometries share a compiled program.
    for _cls in (ManifoldGeometry, SharedManifoldGeometry):
        jax.tree_util.register_pytree_node(_cls, lambda g: ((), g), lambda aux, children: aux)
    jax.tree_util.register_pytree_node(
        CorewiseGeometry, lambda g: ((), None), lambda aux, children: CorewiseGeometry())
