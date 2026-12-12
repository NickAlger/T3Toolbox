# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The uniform core-parameter geometry :py:data:`UNIFORM_COREWISE`.

The manifold geometry serves both layers: ``MANIFOLD`` and ``shared(MANIFOLD, sharing)`` in
:py:mod:`t3toolbox.manifold` take uniform objects as they take ragged ones. The uniform objects at a frame
(``UT3Frame``, ``UT3BasePoint``, ``UT3Tangent``, ``UT3Cotangent``) are in
:py:mod:`t3toolbox.uniform_frame_variations_format`.
"""
from __future__ import annotations

import typing as typ

import t3toolbox.uniform_frame_variations_format as ubv
from t3toolbox.uniform_frame_variations_format import UT3Frame, UT3Tangent
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.utv_operations as utv_operations
from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.common as common

__all__ = [
    'UniformCorewiseGeometry',
    'UNIFORM_COREWISE',
]


class UniformCorewiseGeometry:
    """The Euclidean geometry of the uniform core parameter space (uniform mirror of
    :py:class:`~t3toolbox.manifold.CorewiseGeometry`).

    Optimization happens *on* the raw supercores: tangents are perturbations of the cores ``(B, G, G, G)``
    (the non-orthonormal frame whose up/left/right cores are all the TT supercore ``G``), the metric is the plain
    Euclidean (coordinate) inner product of the real entries, the "projection" is the identity on them (no gauge), and
    the retraction is addition in the supercores. Use the module singleton :py:data:`UNIFORM_COREWISE`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> frame = ut3m.UNIFORM_COREWISE.frame(x)            # the (B, G, G, G) frame
    >>> v = ut3m.UNIFORM_COREWISE.randn(frame)            # raw randn cores (no gauge)
    >>> y = ut3m.UNIFORM_COREWISE.retract(ut3m.UT3Tangent.zeros(frame))   # additive: cores += step (zero -> the point)
    >>> print(type(v).__name__, bool(np.allclose(y.to_dense(), x.to_dense())))
    UT3Tangent True
    """

    def frame(
            self,
            x:  ut3.UniformTuckerTensorTrain,
    ) -> UT3Frame:  # the (B, G, G, G) non-orthonormal frame at x
        """The core-parameter frame at ``x``: ``(B, G, G, G)`` (up/left/right all the TT supercore ``G``).

        The masks are the cores': ``down = up = tucker_edge_mask`` and ``left = right = tt_edge_mask`` (all
        ``d + 1`` bonds)."""
        return ubv._frame_of(ufv_conversions.ut3_corewise_frame(x.data))

    def randn(
            self,
            frame:         UT3Frame,
            stack_shape:   typ.Tuple[int, ...] = (),   # K
            zero_padding:  bool = True,                # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # raw random tangent at frame (ungauged)
        """Random tangent at ``frame``: raw i.i.d. ``N(0, 1)`` coordinates (the natural corewise Gaussian; no gauge
        projection), at ``frame`` (the same object), with the padding zero (``zero_padding=False`` keeps the raw draw
        there). ``stack_shape`` is the tangent stack ``K``."""
        raw = UT3Tangent(frame, ubv._noise(frame, stack_shape))
        return ubv._with_padding(raw, None) if zero_padding else raw

    def randn_like(
            self,
            tangent:       UT3Tangent,
            zero_padding:  bool = True,  # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # raw random tangent at tangent's frame
        """A raw random tangent at ``tangent``'s frame, with ``tangent``'s tangent stack ``K``
        (``zero_padding=False``: the padding keeps the raw draw)."""
        return self.randn(tangent.frame, stack_shape=tangent.tangent_stack_shape, zero_padding=zero_padding)

    def project(
            self,
            v:  UT3Tangent,
    ) -> UT3Tangent:  # at v's frame (the same object), v's coordinates, masked
        """The identity: the core parameter space is Euclidean, with no gauge projection. The returned tangent
        carries ``v``'s frame (the same object) and ``v``'s real entries, the padding zero."""
        return ubv._with_padding(v, None)

    def inner(
            self,
            t1: UT3Tangent,
            t2: UT3Tangent,
    ) -> NDArray:  # shape=K+C
        """The **Euclidean** (coordinate) inner product of two tangents on the core parameter space:
        :py:meth:`UT3Tangent.coordinate_dot <t3toolbox.uniform_frame_variations_format.UT3Tangent.coordinate_dot>`,
        with the same-frame check."""
        return t1.coordinate_dot(t2)

    def norm(
            self,
            t:  UT3Tangent,
    ) -> NDArray:  # shape=K+C
        """The **Euclidean** (coordinate) norm of a tangent
        (:py:meth:`UT3Tangent.coordinate_norm <t3toolbox.uniform_frame_variations_format.UT3Tangent.coordinate_norm>`)."""
        return t.coordinate_norm()

    def retract(
            self,
            p:  UT3Tangent,   # step (a corewise tangent at frame = (B, G, G, G))
    ) -> ut3.UniformTuckerTensorTrain:  # additive retraction: cores += p
        """Additive retraction: add the coordinates to the point's cores (``cores += p``).

        Recovers the point ``(B, G)`` from ``p.frame`` (which :py:meth:`frame` built as ``(B, G, G, G)``) and
        adds the coordinates. ``p`` must be a corewise tangent (a frame from :py:meth:`frame`). See
        :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_retract`."""
        return ubv._ut3_from_data(utv_operations.utv_corewise_retract(p.frame.data, p._variations))


UNIFORM_COREWISE = UniformCorewiseGeometry()   # the uniform core-parameter Euclidean geometry (no gauge, additive retraction)

