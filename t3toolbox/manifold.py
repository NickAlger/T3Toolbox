# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The geometries: ``MANIFOLD`` (the fixed-rank manifold), ``shared(MANIFOLD, sharing)`` (tied Tucker factors) and
``COREWISE`` (the core parameter space).

A geometry is three choices: how a frame is put at a point (``base_point``), the metric (``inner``, ``norm``, the Riesz
map ``riesz``) and the retraction. The objects it acts on (``T3Frame``, ``T3BasePoint``, ``T3Tangent``,
``T3Cotangent``) are in :py:mod:`t3toolbox.frame_variations_format`.
"""
from __future__ import annotations

import numpy as np
import typing as typ
from dataclasses import dataclass

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.frame_variations_format as bvf
from t3toolbox.frame_variations_format import T3Frame, T3BasePoint, T3Tangent, T3Cotangent
import t3toolbox.backend.base.corewise as cw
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

_require_orthogonal_frame = bvf._require_orthogonal_frame


def _require_type(obj, cls, who: str, what: str) -> None:
    """Structural, every mode: ``obj`` is a ``cls``."""
    if not isinstance(obj, cls):
        raise TypeError('%s: %s must be a %s, got %s' % (who, what, cls.__name__, type(obj).__name__))


def _require_at(x: T3BasePoint, v, who: str) -> None:
    """The vector or covector ``v`` is at the base point's frame (:py:func:`~t3toolbox.frame_variations_format.\
_require_same_frame`)."""
    _require_type(x, T3BasePoint, who, 'the base point')
    bvf._require_same_frame(x.frame, v.frame, who)


def _gauged_coordinates(v: T3Tangent) -> typ.Tuple:
    """``v``'s coordinates gauged (the frame's orthonormality is the caller's check)."""
    return tv_operations.tv_oblique_gauge_projection(v.frame.data, v.coordinates)


def _project_ambient(
        frame:        T3Frame,
        z:            typ.Union[t3.TuckerTensorTrain, NDArray],
        method:       str,
        shared_data,                                  # the companion, or None
) -> T3Tangent:
    """The ambient projection onto the tangent space at ``frame`` (tied with a companion); no checks."""
    if isinstance(z, t3.TuckerTensorTrain):
        return T3Tangent(frame, tv_operations.tv_project_t3_onto_tangent_space(frame.data, z.data,
                                                                               shared_data=shared_data))
    if not is_ndarray(z):
        raise TypeError('project_ambient: z must be a TuckerTensorTrain or a dense array, got %s' % type(z).__name__)
    if method == 'contraction':
        return T3Tangent(frame, tv_operations.tv_project_dense_onto_tangent_space(frame.data, z,
                                                                                  shared_data=shared_data))
    if method == 't3svd':
        stack_shape = tuple(z.shape[:z.ndim - frame.d])
        zt, _, _ = t3.TuckerTensorTrain.t3svd_dense(z, stack_shape=stack_shape)
        return _project_ambient(frame, zt, 'contraction', shared_data)
    raise ValueError("project_ambient: method must be 'contraction' or 't3svd', got %r" % (method,))


############################################
##########    The manifold    ##############
############################################

@dataclass(frozen=True)
class ManifoldGeometry:
    """The Riemannian geometry of the manifold of Tucker tensor trains of fixed ranks.

    The tangent space at ``x`` is the image of the orthonormal frame at ``x`` (:py:meth:`base_point`); its metric is
    the inner product of the tensors, which the coordinate dot computes on gauged coordinates; the retraction is the
    T3-SVD of ``x + v`` truncated to ``x``'s ranks. A tangent's frame determines its tangent space, so the members
    that need no point take a frame. The instance is :py:data:`MANIFOLD`; with tied Tucker factors the geometry is
    ``shared(MANIFOLD, sharing)`` (:py:class:`SharedManifoldGeometry`).

    The projections, by type:

    =========================  ==================  ==============================================
    operation                  domain -> range     member
    =========================  ==================  ==============================================
    Riesz map                  covector -> vector  :py:meth:`riesz`
    ambient projection         tensor -> vector    :py:meth:`project_ambient`
    the same vector, gauged    vector -> vector    :py:meth:`T3Tangent.gauged <t3toolbox.frame_variations_format.T3Tangent.gauged>`
    =========================  ==================  ==============================================

    Every member that uses the metric needs an orthonormal frame, checked in safe mode.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = t3m.MANIFOLD.randn(x.frame)                   # a standard Gaussian on the tangent space
    >>> y = t3m.MANIFOLD.retract(x, 1e-3 * v)             # a point near x, of x's ranks
    >>> print(y.tucker_ranks, y.tt_ranks)
    (2, 3, 2) (1, 2, 2, 1)
    >>> print(bool(t3m.MANIFOLD.retract(x, 0 * v).allclose(x.to_t3())))
    True
    """

    def base_point(
            self,
            x:  t3.TuckerTensorTrain,
    ) -> T3BasePoint:   # x at an orthonormal frame
        """``x`` with an orthonormal frame at it: :py:func:`~t3toolbox.frame_variations_format.t3_orthogonal_representations`."""
        _require_type(x, t3.TuckerTensorTrain, 'ManifoldGeometry.base_point', 'x')
        return bvf.t3_orthogonal_representations(x)

    def riesz(
            self,
            g:  T3Cotangent,
    ) -> T3Tangent:   # the vector that represents g, gauged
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
        _require_type(g, T3Cotangent, 'ManifoldGeometry.riesz', 'g')
        _require_orthogonal_frame(g.frame, 'ManifoldGeometry.riesz')
        return T3Tangent(g.frame, tv_operations.tv_orthogonal_gauge_projection(g.frame.data, g.coordinates))

    def inner(
            self,
            u:  T3Tangent,
            v:  T3Tangent,
    ) -> NDArray:   # shape=K+C
        """The inner product of the two vectors' tensors: both gauged, then the coordinate dot. Same frame.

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
        _require_type(u, T3Tangent, 'ManifoldGeometry.inner', 'u')
        _require_type(v, T3Tangent, 'ManifoldGeometry.inner', 'v')
        u._check_same_frame(v, 'ManifoldGeometry.inner')
        _require_orthogonal_frame(u.frame, 'ManifoldGeometry.inner')
        gu = _gauged_coordinates(u)
        gv = gu if v is u else _gauged_coordinates(v)
        return cw.corewise_stack_dot(gu, gv, len(u.stack_shape))

    def norm(
            self,
            v:  T3Tangent,
    ) -> NDArray:   # shape=K+C
        """The norm of the vector's tensor: gauged, then the coordinate norm."""
        _require_type(v, T3Tangent, 'ManifoldGeometry.norm', 'v')
        _require_orthogonal_frame(v.frame, 'ManifoldGeometry.norm')
        return cw.corewise_stack_norm(_gauged_coordinates(v), len(v.stack_shape))

    def retract(
            self,
            x:  T3BasePoint,
            v:  T3Tangent,   # at x's frame
    ) -> t3.TuckerTensorTrain:   # at x's ranks
        """The point ``x + v`` truncated back to ``x``'s ranks by the T3-SVD.

        A retraction of second order on a frame of minimal rank (it agrees with the exponential map to second order).
        On a frame of more than minimal rank it is a first-order retraction that drops the redundant rank. ``v`` must
        be at ``x``'s frame: core shapes are checked in every mode, values in safe mode. The result depends on the
        tensor ``x + v`` only, so the frame need not be orthonormal.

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
        _require_type(v, T3Tangent, 'ManifoldGeometry.retract', 'v')
        _require_at(x, v, 'ManifoldGeometry.retract')
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, v.coordinates))

    def project_ambient(
            self,
            frame:   T3Frame,
            z:       typ.Union[t3.TuckerTensorTrain, NDArray],   # a T3, or a dense array; leading axes a stack
            method:  str = 'contraction',                        # dense z: 'contraction', or 't3svd' (T3-SVD first)
    ) -> T3Tangent:   # gauged
        """The orthogonal projection of the tensor ``z`` onto the tangent space at ``frame``.

        ``z - project_ambient(frame, z)`` is orthogonal to the tangent space. Applied to the ambient gradient of a
        function it gives the Riemannian gradient.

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
        """
        _require_type(frame, T3Frame, 'ManifoldGeometry.project_ambient', 'frame')
        _require_orthogonal_frame(frame, 'ManifoldGeometry.project_ambient')
        return _project_ambient(frame, z, method, None)

    def transport(
            self,
            v:      T3Tangent,
            frame:  T3Frame,
    ) -> T3Tangent:   # at frame
        """Projective transport: ``v``'s tensor projected onto the tangent space at ``frame``."""
        _require_type(v, T3Tangent, 'ManifoldGeometry.transport', 'v')
        _require_type(frame, T3Frame, 'ManifoldGeometry.transport', 'frame')
        _require_orthogonal_frame(frame, 'ManifoldGeometry.transport')
        return _project_ambient(frame, v.to_t3(), 'contraction', None)

    def randn(
            self,
            frame:        T3Frame,
            stack_shape:  typ.Tuple[int, ...] = (),   # K
            entrywise:    bool = False,               # True: the white-noise coordinates themselves
    ) -> T3Tangent:
        """A standard Gaussian vector on the tangent space at ``frame``, with a stack ``K``.

        Entrywise N(0, 1) coordinates are the standard Gaussian covector; the default draw is its Riesz image, which
        is gauged. ``entrywise=True`` returns the same arrays read as a vector: not gauged, and not the standard
        Gaussian on the tangent space.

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
        _require_type(frame, T3Frame, 'ManifoldGeometry.randn', 'frame')
        full_stack = tuple(stack_shape) + frame.stack_shape
        noise = fv_operations.fv_variations_randn(frame.coordinate_shapes, full_stack, frame.contains_jax)
        if entrywise:
            return T3Tangent(frame, noise)
        _require_orthogonal_frame(frame, 'ManifoldGeometry.randn')
        return T3Tangent(frame, tv_operations.tv_orthogonal_gauge_projection(frame.data, noise))


@dataclass(frozen=True, eq=False)
class SharedManifoldGeometry:
    """The manifold of Tucker tensor trains of fixed ranks whose Tucker factors are tied within groups of modes.

    ``sharing`` gives one hashable group label per mode; modes with the same label share one factor. Make it with
    ``shared(MANIFOLD, sharing)``. The tangent space at ``x`` is the subspace of ``x``'s tangent space whose Tucker
    coordinates are ``V_i = S_iᵀ Ḋ_g``, one ``Ḋ_g`` per group, with ``S_iᵀ = ⟨U_i, Hc_i⟩`` read from ``x``'s centers.
    It depends on the point, not only the frame, so the members take a :py:class:`T3BasePoint` where
    :py:class:`ManifoldGeometry` takes a frame. A tied vector is an ordinary :py:class:`T3Tangent` in that subspace.

    The companion of a base point (the centers' factors and their group SVD) is computed by
    :py:meth:`shared_frame_data`; pass it as ``shared_data=`` to reuse it at one point. Safe mode checks that the
    frame is orthonormal, that the vector is at the point's frame, and that the point's factors are tied
    (:py:meth:`retract`, :py:meth:`transport`). Equal partitions give equal geometries, whatever the labels' spelling.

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

    def _require_tied(self, x: T3BasePoint, who: str) -> None:
        tucker_cores = x.frame.down_tucker_cores
        if safety.checks_active(tucker_cores):
            atol = safety.effective_rtol(tucker_cores)
            residual = backend_sharing.t3_sharing_residual((tucker_cores, ()), self.sharing)
            safety.require(
                bool((residual <= atol).all()),
                '{} requires the Tucker factors to be tied within each sharing group. Make the base point with '
                'this geometry\'s base_point, or run in unsafe mode (safety.unsafe()).'.format(who))

    def _companion(self, x: T3BasePoint, shared_data):
        return self.shared_frame_data(x) if shared_data is None else shared_data

    def base_point(
            self,
            x:  t3.TuckerTensorTrain,
    ) -> T3BasePoint:   # x, tied, at an orthonormal frame
        """``x`` with an orthonormal frame at it, after tying its factors by the mean over each group.

        A tied ``x`` is a fixed point of the tying, bit for bit."""
        _require_type(x, t3.TuckerTensorTrain, 'SharedManifoldGeometry.base_point', 'x')
        self.groups(x.shape)
        return bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain(*backend_sharing.t3_tie_tucker_factors(x.data, self.sharing)))

    def shared_frame_data(
            self,
            x:  T3BasePoint,
    ) -> backend_sharing.SharedFrameData:   # the companion: the centers' factors and their group SVD
        """The companion of the base point ``x``: the factors ``S_iᵀ`` and the SVD of their stack per group.

        Its ``svd_s`` is the group spectrum."""
        _require_type(x, T3BasePoint, 'SharedManifoldGeometry.shared_frame_data', 'x')
        return backend_sharing.fv_shared_frame_data(x.frame.data, x.centers, self.groups(x.shape))

    def riesz(
            self,
            x:            T3BasePoint,
            g:            T3Cotangent,   # at x's frame
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> T3Tangent:   # tied, gauged
        """The tied vector that represents the covector ``g`` restricted to the tied tangent space at ``x``."""
        _require_type(g, T3Cotangent, 'SharedManifoldGeometry.riesz', 'g')
        _require_at(x, g, 'SharedManifoldGeometry.riesz')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.riesz')
        self._require_tied(x, 'SharedManifoldGeometry.riesz')
        return T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, g.coordinates, shared_data=self._companion(x, shared_data)))

    def inner(
            self,
            u:  T3Tangent,
            v:  T3Tangent,
    ) -> NDArray:   # shape=K+C
        """The inner product of the tensors, as :py:meth:`ManifoldGeometry.inner`: the tied subspace's metric is
        the restriction."""
        return MANIFOLD.inner(u, v)

    def norm(
            self,
            v:  T3Tangent,
    ) -> NDArray:   # shape=K+C
        """The norm of the tensor, as :py:meth:`ManifoldGeometry.norm`."""
        return MANIFOLD.norm(v)

    def retract(
            self,
            x:            T3BasePoint,
            v:            T3Tangent,     # tied, at x's frame
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> t3.TuckerTensorTrain:           # tied, at x's ranks
        """The tied point ``x + v`` truncated to ``x``'s ranks by the grouped T3-SVD; it stays exactly tied.

        ``v`` is gauged first. Safe mode checks, besides the frame, that ``x``'s factors are tied and that ``v`` is a
        tied vector (an untied one would be silently projected); :py:meth:`project_tied` makes one."""
        _require_type(v, T3Tangent, 'SharedManifoldGeometry.retract', 'v')
        _require_at(x, v, 'SharedManifoldGeometry.retract')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.retract')
        self._require_tied(x, 'SharedManifoldGeometry.retract')
        companion = self._companion(x, shared_data)
        coordinates = _gauged_coordinates(v)
        if safety.checks_active(x.frame.data, coordinates):
            atol = safety.effective_rtol(x.frame.data, coordinates)
            residual = backend_sharing.fv_tied_variations_residual(coordinates, companion)
            safety.require(
                bool((residual <= atol).all()),
                'SharedManifoldGeometry.retract requires a tied vector (project_tied makes one); an untied one '
                'would be silently projected. Run in unsafe mode (safety.unsafe()) to skip.')
        return t3.TuckerTensorTrain(*tv_operations.tv_retract(x.frame.data, x.centers, coordinates,
                                                              shared_data=companion))

    def project_ambient(
            self,
            x:            T3BasePoint,
            z:            typ.Union[t3.TuckerTensorTrain, NDArray],   # a T3, or a dense array; leading axes a stack
            method:       str = 'contraction',                        # dense z: 'contraction' or 't3svd'
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> T3Tangent:   # tied, gauged
        """The orthogonal projection of the tensor ``z`` onto the tied tangent space at ``x``."""
        _require_type(x, T3BasePoint, 'SharedManifoldGeometry.project_ambient', 'x')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.project_ambient')
        self._require_tied(x, 'SharedManifoldGeometry.project_ambient')
        return _project_ambient(x.frame, z, method, self._companion(x, shared_data))

    def transport(
            self,
            v:            T3Tangent,
            x:            T3BasePoint,   # the new base point
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> T3Tangent:   # tied, at x's frame
        """Projective transport: ``v``'s tensor projected onto the tied tangent space at ``x``. Safe mode checks that
        ``x``'s factors are tied."""
        _require_type(v, T3Tangent, 'SharedManifoldGeometry.transport', 'v')
        _require_type(x, T3BasePoint, 'SharedManifoldGeometry.transport', 'x')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.transport')
        self._require_tied(x, 'SharedManifoldGeometry.transport')
        return _project_ambient(x.frame, v.to_t3(), 'contraction', self._companion(x, shared_data))

    def randn(
            self,
            x:            T3BasePoint,
            stack_shape:  typ.Tuple[int, ...] = (),   # K
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> T3Tangent:   # tied, gauged
        """A standard Gaussian vector on the tied tangent space at ``x``: the Riesz image of white noise."""
        _require_type(x, T3BasePoint, 'SharedManifoldGeometry.randn', 'x')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.randn')
        self._require_tied(x, 'SharedManifoldGeometry.randn')
        full_stack = tuple(stack_shape) + x.stack_shape
        noise = fv_operations.fv_variations_randn(x.frame.coordinate_shapes, full_stack, x.contains_jax)
        return T3Tangent(x.frame, tv_operations.tv_orthogonal_gauge_projection(
            x.frame.data, noise, shared_data=self._companion(x, shared_data)))

    def project_tied(
            self,
            x:            T3BasePoint,
            v:            T3Tangent,     # at x's frame
            shared_data:  typ.Optional[backend_sharing.SharedFrameData] = None,
    ) -> T3Tangent:   # tied, gauged
        """The tied vector nearest ``v``: the orthogonal projection of ``x``'s tangent space onto the tied one.

        ``v`` is gauged, then one clipped least-squares solve per group against the companion's SVD
        (:py:func:`~t3toolbox.backend.algebra.sharing.fv_share_tucker_variations`).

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
        _require_type(v, T3Tangent, 'SharedManifoldGeometry.project_tied', 'v')
        _require_at(x, v, 'SharedManifoldGeometry.project_tied')
        _require_orthogonal_frame(x.frame, 'SharedManifoldGeometry.project_tied')
        self._require_tied(x, 'SharedManifoldGeometry.project_tied')
        tied = backend_sharing.fv_share_tucker_variations(_gauged_coordinates(v), self._companion(x, shared_data))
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
        geometry,                   # MANIFOLD, COREWISE, UNIFORM_MANIFOLD or UNIFORM_COREWISE
        sharing:    typ.Sequence,   # len=d; one hashable group label per mode
):
    '''The geometry with the Tucker factors tied within each sharing group.

    ``shared(MANIFOLD, sharing)`` is a :py:class:`SharedManifoldGeometry`. On the other geometries it is the wrapper
    :py:class:`~t3toolbox.shared_geometry.SharedGeometry`. Equal partitions give equal geometries.'''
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
