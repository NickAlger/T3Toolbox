# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The shared-Tucker-factors (SF-T3) wrapper for the corewise geometries.

``shared(MANIFOLD, sharing)`` is :py:class:`~t3toolbox.manifold.SharedManifoldGeometry`, for both layers; this module's
:py:class:`SharedGeometry` wraps :py:data:`~t3toolbox.manifold.COREWISE` and
:py:data:`~t3toolbox.uniform_manifold.UNIFORM_COREWISE` so every projection lands on the TIED subspace (one Tucker
factor per sharing group) and the retraction stays on the shared set. The corewise coordinates are raw factor copies,
so the tying is the per-group arithmetic mean. Optimizers consume a shared geometry exactly like a base one
(``t3t.adam(shared_corewise(sharing), oracle, batch, x0)``).
"""
from __future__ import annotations

import typing as typ

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.corewise as cw
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.uniform_manifold as um
import t3toolbox.backend.algebra.sharing as backend_sharing
from t3toolbox.backend.base.common import *

__all__ = [
    'SharedGeometry',
    'shared',
    'shared_manifold',
    'shared_corewise',
]


class SharedGeometry:
    '''The shared (SF-T3) corewise geometry: a corewise geometry restricted to tied Tucker factors.

    Construct via :py:func:`shared` / :py:func:`shared_corewise`. The wrapper is stateless up to its static
    ``(base, sharing)`` identity (value-based ``__eq__``/``__hash__``, so it is a stable jit aux). Its surface matches
    the base's (``frame``, ``project``, ``inner``, ``norm``, ``randn``, ``retract``); ``project`` and ``randn`` tie by
    the per-group mean, and ``retract`` stays on the shared set.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.shared_geometry as sg
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)).share((0, 0, 1))
    >>> geom = sg.shared_corewise((0, 0, 1))
    >>> frame = geom.frame(x)                       # the (B, G, G, G) frame of the tied point
    >>> v = geom.randn(frame)                       # tied: the group mean of a raw draw
    >>> y = geom.retract(v)                         # stays exactly tied
    >>> print(y.data[0][0] is y.data[0][1])
    True
    '''

    def __init__(
            self,
            base,                       # t3m.COREWISE or um.UNIFORM_COREWISE
            sharing:    typ.Sequence,   # len=d; one hashable group label per mode
    ):
        if base is not t3m.COREWISE and base is not um.UNIFORM_COREWISE:
            raise ValueError(
                'SharedGeometry wraps a corewise geometry (manifold.COREWISE / uniform_manifold.UNIFORM_COREWISE; '
                'shared(MANIFOLD, sharing) is a manifold.SharedManifoldGeometry); got %r.' % (base,))
        self.base = base
        self.sharing = tuple(sharing)
        for ii, label in enumerate(self.sharing):
            try:
                hash(label)
            except TypeError:
                raise ValueError('sharing labels must be hashable; got %r at mode %d' % (label, ii))
        # The canonical partition IS the identity: two wrappers over the same partition with
        # different label spellings are the same geometry (and the same jit cache key), matching
        # the backend geometries' canonical_groups keys.
        self._partition = backend_sharing._groups_from_labels(self.sharing, len(self.sharing))

    # ---- static identity (a stable jit-aux key: rebuilt-equal wrappers are the same geometry) ----
    @property
    def base_name(self) -> str:
        return {id(t3m.COREWISE): 'corewise', id(um.UNIFORM_COREWISE): 'uniform_corewise'}[id(self.base)]

    @property
    def is_uniform(self) -> bool:
        """True when the base is the uniform corewise geometry (points and tangents are uniform objects)."""
        return self.base is um.UNIFORM_COREWISE

    def __eq__(self, other) -> bool:
        # type(self), NOT the hardcoded class: a SUBCLASS is a different geometry, and this pair is a jit
        # cache key (a SharedGeometry rides in fitting.LocalModel's aux). Hardcoding the name made a
        # subclass with different math compare and hash EQUAL to the plain wrapper, so whichever was
        # compiled first served both -- a silent wrong answer for the un-subclassed object.
        return (type(other) is type(self) and other.base is self.base
                and other._partition == self._partition)   # canonical: label spelling is irrelevant

    def __hash__(self) -> int:
        return hash((type(self), self.base_name, self._partition))

    def __repr__(self) -> str:
        return 'SharedGeometry(%s, sharing=%r)' % (self.base_name.upper(), self.sharing)

    def groups(self, shape) -> typ.Tuple[typ.Tuple[int, ...], ...]:
        """The canonical partition for a given mode-size tuple (validates the spec)."""
        return backend_sharing.validate_sharing(self.sharing, shape)

    # ------------------------------------------------------------------ frame
    def frame(self, x):
        """The base geometry's ``(B, G, G, G)`` frame at ``x`` (ragged ``TuckerTensorTrain`` -> ``T3Frame``; uniform
        ``UniformTuckerTensorTrain`` -> ``UT3Frame``).

        **An untied ``x`` is tied first, silently**, by the per-group mean
        (:py:func:`~t3toolbox.backend.algebra.sharing.t3_tie_tucker_factors` / its uniform twin). An already-tied point
        is a bitwise fixed point, so the ordinary path is unchanged."""
        self.groups(x.shape)                                     # structural validation
        if self.is_uniform and not isinstance(x, ut3.UniformTuckerTensorTrain):
            raise TypeError(
                'this SharedGeometry wraps UNIFORM_COREWISE: frame() takes a UniformTuckerTensorTrain, got %s -- use '
                'shared(COREWISE, ...) for ragged points' % type(x).__name__)
        if not self.is_uniform and not isinstance(x, t3.TuckerTensorTrain):
            raise TypeError(
                'this SharedGeometry wraps COREWISE: frame() takes a TuckerTensorTrain, got %s -- use '
                'shared(UNIFORM_COREWISE, ...) for uniform points' % type(x).__name__)
        if self.is_uniform:
            return self.base.frame(ubv._ut3_from_data(backend_sharing.ut3_tie_tucker_factors(x.data, self.sharing)))
        return self.base.frame(t3.TuckerTensorTrain(*backend_sharing.t3_tie_tucker_factors(x.data, self.sharing)))

    def precompute(self, frame):
        """The fitting models' once-per-frame hook: ``None`` (the mean needs only the static partition)."""
        return None

    # ------------------------------------------------------------------ tangent ops
    def project(self, v, shared_data=None):
        """The tied projection: the per-group mean of the Tucker coordinates, the orthogonal projection onto the
        TIED subspace in the corewise metric. Ragged bases take and return ``T3Tangent``; uniform ones
        ``UT3Tangent``."""
        if self.is_uniform:
            tied = backend_sharing.ufv_share_tucker_variations_corewise(v._variations, self.groups(v.shape))
            return um.UT3Tangent(v.frame, tuple(tied[:2]))
        return t3m.T3Tangent(v.frame, backend_sharing.fv_share_tucker_variations_corewise(
            v.coordinates, self.groups(v.shape)))

    def inner(self, t1, t2):
        """The base geometry's inner product -- the tied subspace is linear, so the restricted
        metric is the metric (never reweighted by sharing)."""
        return self.base.inner(t1, t2)

    def norm(self, t):
        """The base geometry's norm (see :py:meth:`inner`)."""
        return self.base.norm(t)

    def randn(self, frame, stack_shape: typ.Tuple[int, ...] = (), zero_padding: bool = True):
        """A tied random tangent: the base draw, tied by the group mean (uniform base only: ``zero_padding=False``
        keeps the base's raw draw in the padding)."""
        if not self.is_uniform:
            return self.project(self.base.randn(frame, stack_shape=stack_shape))
        raw = self.base.randn(frame, stack_shape=stack_shape, zero_padding=zero_padding)
        tied = self.project(raw)
        return tied if zero_padding else ubv._with_padding(tied, raw.coordinates)

    def randn_like(self, tangent, zero_padding: bool = True):
        """A tied random tangent at ``tangent``'s frame, with its tangent stack ``K`` (``zero_padding``
        as in :py:meth:`randn`)."""
        return self.randn(tangent.frame, stack_shape=tangent.tangent_stack_shape, zero_padding=zero_padding)

    # ------------------------------------------------------------------ retraction
    def retract(self, p, shared_data=None):
        """The shared retraction: mean-tie then the additive retraction. It stays on the shared set exactly (one
        factor array per group; on the uniform layer, one factor content at every group mode)."""
        groups = self.groups(p.shape)
        if self.is_uniform:
            tied = backend_sharing.ufv_share_tucker_variations_corewise(p._variations, groups)
            return self.base.retract(um.UT3Tangent(p.frame, tuple(tied[:2])))
        new_variations = backend_sharing.fv_share_tucker_variations_corewise(p.coordinates, groups)
        x_data = (p.frame.down_tucker_cores, p.frame.left_tt_cores)
        new = cw.corewise_add(x_data, new_variations)
        # Tie the SUM rather than aliasing one mode's copy of it. Because
        # ``mean_i(B_i + V_i) = mean_i(B_i) + mean_i(V_i)``, tying after the add IS the corewise
        # (Euclidean) projection of ``x + v`` onto the tied set -- so the retraction is TOTAL: an
        # untied tangent (already handled by the mean above) and an untied base point both land on
        # the shared set, with nothing silently discarded. On a tied base point every summed core is
        # already identical and ``t3_tie_tucker_factors`` is a bitwise fixed point, so the sanctioned
        # path is unchanged to the last ulp; it also gives ONE array per group, as before.
        return t3.TuckerTensorTrain(*backend_sharing.t3_tie_tucker_factors(new, self.sharing))


shared = t3m.shared


def shared_manifold(sharing: typ.Sequence) -> t3m.SharedManifoldGeometry:
    '''``shared(MANIFOLD, sharing)`` -- the shared fixed-rank Riemannian geometry.'''
    return t3m.shared(t3m.MANIFOLD, sharing)


def shared_corewise(sharing: typ.Sequence) -> SharedGeometry:
    '''``shared(COREWISE, sharing)`` -- the shared core-parameter Euclidean geometry.'''
    return SharedGeometry(t3m.COREWISE, sharing)


if jax_available:
    import jax

    # Zero-leaf pytree with a value-based static identity: a SharedGeometry passes through
    # jit/vmap as an ordinary argument and reconstructs to an equal wrapper (same aux key).
    _BASES_BY_NAME = {'corewise': t3m.COREWISE,
                      'uniform_corewise': um.UNIFORM_COREWISE}
    def _labels_from_partition(partition, d):
        # canonical labels: group index per mode; untied modes get fresh singleton labels
        labels = [None] * d
        for gi, group in enumerate(partition):
            for m in group:
                labels[m] = 'g%d' % gi
        nxt = len(partition)
        for m in range(d):
            if labels[m] is None:
                labels[m] = 'g%d' % nxt
                nxt += 1
        return tuple(labels)

    jax.tree_util.register_pytree_node(
        SharedGeometry,
        # aux carries the TYPE (a subclass survives the round-trip) and the CANONICAL
        # partition (label spelling never splits the jit cache). The reconstructed
        # wrapper carries canonicalized labels: same geometry by __eq__, possibly different repr.
        lambda g: ((), (type(g), g.base_name, g._partition, len(g.sharing))),
        lambda aux, children: aux[0](_BASES_BY_NAME[aux[1]], _labels_from_partition(aux[2], aux[3])),
    )
