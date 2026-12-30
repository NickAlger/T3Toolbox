# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The geometries of the uniform layer, which an optimizer moves by:

- ``ut3.MANIFOLD``, the manifold of Tucker tensor trains of fixed ranks (:py:class:`UT3ManifoldGeometry`);
- ``ut3.COREWISE``, the flat space of the cores (:py:class:`UT3CorewiseGeometry`);
- ``ut3.shared(ut3.MANIFOLD, sharing)`` and ``ut3.shared(ut3.COREWISE, sharing)``, the same with Tucker factors that are equal within groups of
  modes (:py:func:`shared`).

A geometry is three choices: what stands at a point (``base_point``), the metric (``inner``, ``norm``, and ``riesz``, which turns a derivative into
a gradient), and the retraction (``retract``), which turns a step into the next point.

One loop can serve all four: the members that a step needs are called alike, except that ``riesz`` of the shared manifold takes the point first. The
rest differs by the kind of vector. Tangent vectors add with :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_add` and are sampled with
:py:func:`~t3toolbox.uniform.tangent_sampling.tangent_apply` and its siblings; vectors of the core space add with ``+`` and are sampled with
:py:func:`~t3toolbox.uniform.corewise_vectors.apply_corewise_tangent` and its siblings.
"""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform.corewise_vectors import (UT3CorewiseCotangentSupercores, UT3CorewiseTangentSupercores, _masks_over_the_stack, coordinate_dot,
                                            coordinate_norm)
from t3toolbox.uniform.tangent_vectors import (UT3BasePointSupercores, UT3CotangentSupercores, UT3FrameMasks, UT3FrameSupercores, UT3TangentSupercores, _given,
                                           _over_stack, gauged, orthogonal_representations, tangent_coordinate_dot, tangent_coordinate_norm)
from t3toolbox.uniform.tucker_tensor_train import UT3Masks, UT3Supercores, _given as _given_of_t3

if common.jax_available:
    import jax

__all__ = ['UT3ManifoldGeometry', 'UT3SharedManifoldGeometry', 'UT3CorewiseGeometry', 'MANIFOLD', 'COREWISE', 'shared']


def _projected(frame, coordinates, masks, shared_data, who) -> UT3TangentSupercores:
    """The coordinates projected orthogonally onto the gauged ones, and onto the tied ones if there is a companion."""
    return UT3TangentSupercores(frame, utv_operations.utv_orthogonal_gauge_projection(
        frame.supercores, coordinates, frame.shape, _given(frame, masks).data, shared_data=shared_data, who=who))


def _padded_with(v, masks, padding):
    """The entries of ``v`` at the real slots, and elsewhere those of the pair ``padding``, or zero."""
    real = common._supercore_real_slots(lambda arrays: ufv_masking.ufv_apply_coordinates_masks(arrays, v.shape, _over_stack(v, masks)), v.coordinates)
    return type(v)(v.frame, _filled(v.coordinates, real, padding))


def _filled(arrays, real, padding):
    xnp, _, _ = common.get_backend(True, common.tree_contains_jax((arrays, real)))
    return tuple(xnp.where(slots, A, xnp.zeros((), dtype=A.dtype) if padding is None else padding[k]) for k, (A, slots) in enumerate(zip(arrays, real)))


def _retracted(p, coordinates, masks, shared_data):
    """The point ``p + v`` truncated to the ranks of ``p``, and its masks."""
    cores, new_masks = utv_operations.utv_retract(p.frame.supercores, p.centers, coordinates, p.shape, _given(p.frame, masks).data, shared_data=shared_data)
    return UT3Supercores(*cores, p.shape), UT3Masks(*new_masks)


def _ambient(frame, z, masks, z_masks, left_boundary, right_boundary, shared_data, who) -> UT3TangentSupercores:
    """The projection of the tensor ``z`` onto the tangent space at ``frame``."""
    return UT3TangentSupercores(frame, utv_operations.utv_project_ut3_onto_tangent_space(
        frame.supercores, z.supercores, frame.shape, _given(frame, masks).data, _given_of_t3(z, z_masks).data, shared_data=shared_data,
        left_boundary=left_boundary, right_boundary=right_boundary, who=who))


def _transported(v, frame, v_masks, masks, shared_data, who) -> UT3TangentSupercores:
    """The projection of the tensor of ``v`` onto the tangent space at ``frame``."""
    return UT3TangentSupercores(frame, utv_operations.utv_transport(
        v.coordinates, v.frame.supercores, frame.supercores, frame.shape, _given(v.frame, v_masks).data, _given(frame, masks).data, shared_data=shared_data, who=who))


# --------------------------------------------------------------------------------------------------
# The manifold
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UT3ManifoldGeometry:
    """The Riemannian geometry of the manifold of Tucker tensor trains of fixed ranks. The instance is ``ut3.MANIFOLD``.

    The metric is the inner product of the tensors, and the retraction truncates ``p + v`` to the ranks of ``p``. One step of an optimizer, and whose
    masks it holds::

        x, x_masks                                          a T3 and its masks
            |  base_point
            v
        p, masks                                            the point with a frame at it, and the masks of the frame
            |  a transpose of the sampling, then riesz      the gradient
            |  inner, norm, tangent_add                     the search for a step v
            |  retract
            v
        x_new, x_new_masks                                  a T3 and its masks

    Between :py:meth:`base_point` and :py:meth:`retract` everything is read through the masks of the frame. Each of the two returns new masks, which
    replace the old ones: the real slots can move even if the ranks stay, and the ranks can drop. The masks of another step give a wrong number, with
    no error if the widths fit. Safe mode notices in most cases where a member needs an orthonormal frame, but not in :py:meth:`retract`. From the first
    retraction on the widths stay, so in a loop only the masks can change.

    What uses the metric needs an orthonormal frame. Safe mode checks it at every call, which an inner loop may want to skip (:doc:`/howdoi/safety`).

    The projections, by what they take and give:

    =========================  ==================  ==============================================================
    projection                 domain -> range     function
    =========================  ==================  ==============================================================
    Riesz map                  covector -> vector  :py:meth:`riesz`
    ambient projection         tensor -> vector    :py:meth:`project_ambient`
    the same vector, gauged    vector -> vector    :py:func:`~t3toolbox.uniform.tangent_vectors.gauged`
    =========================  ==================  ==============================================================

    The metric is that of the tensors with their boundary legs, each summed over like a mode. For the metric of the tensors with a leg closed, close it
    first, with :py:func:`~t3toolbox.uniform.tucker_tensor_train.squash_tails`, and take the frame of the closed point (:doc:`/boundary_legs`).

    Examples
    --------
    A step of gradient descent for ``1/2 ||apply(x, ww) - y||^2``:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> misfit = lambda x, x_masks: 0.5 * np.sum((ut3.apply(x, ww, x_masks) - y) ** 2)
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> r = ut3.apply(x, ww, x_masks) - y                                    # the residual
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, r, masks)               # the derivative of the misfit, a covector
    >>> v = ut3.MANIFOLD.riesz(g, masks)                                     # the gradient, a vector
    >>> x_new, x_new_masks = ut3.MANIFOLD.retract(p, -1e-4 * v, masks)
    >>> print(misfit(x_new, x_new_masks) < misfit(x, x_masks), x_new_masks.tt_ranks)
    True [1 2 2 1]

    A Gauss-Newton step, near the solution. Conjugate gradients solve ``H s = -gradient``, where ``H v`` is the gradient's formula with the residual
    replaced by the change of the data along ``v``. All vectors here are gauged, since :py:meth:`riesz` gives gauged ones and sums of them are gauged.
    So their inner product is the dot of their coordinates, which costs less than :py:meth:`inner`:

    >>> ww = ut3.PackedVectors.pack([np.random.randn(200, N) for N in x.shape])
    >>> y = ut3.apply(x, ww, x_masks)                                        # exact data, of the solution x
    >>> x, x_masks = ut3.MANIFOLD.retract(p, 0.1 * ut3.MANIFOLD.randn(p.frame, masks), masks)            # the start
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> gradient = lambda r: ut3.MANIFOLD.riesz(ut3.tangent_apply_transpose(p.frame, ww, r, masks), masks)
    >>> dot = lambda u, v: ut3.tangent_coordinate_dot(u, v, masks)
    >>> r = -gradient(ut3.apply(x, ww, x_masks) - y)
    >>> s, d = 0.0 * r, r
    >>> for _ in range(20):
    ...     Jd = ut3.tangent_apply(d, ww, masks)
    ...     a, old = dot(r, r) / np.sum(Jd ** 2), dot(r, r)
    ...     s, r = ut3.tangent_add(s, a * d, masks), ut3.tangent_add(r, -a * gradient(Jd), masks)
    ...     d = ut3.tangent_add(r, (dot(r, r) / old) * d, masks)
    >>> x_new, x_new_masks = ut3.MANIFOLD.retract(p, s, masks)
    >>> print(misfit(x_new, x_new_masks) < 1e-2 * misfit(x, x_masks))
    True
    """

    def __repr__(self) -> str:
        return 'ut3.MANIFOLD'

    def base_point(
            self,
            x:      Annotated[UT3Supercores, Spec(point='X')],
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is real
    ) -> Tuple[
        Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
        Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
    ]:
        """``x`` with an orthonormal frame at it, and the masks of the frame, through which all that is at the point is read. ``masks`` are those of ``x``.

        It is :py:func:`~t3toolbox.uniform.tangent_vectors.orthogonal_representations`. The tensor is the same, and the boundary legs are kept.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
        >>> print(ut3.frame_is_orthogonal(p.frame, masks))
        True
        >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(x, x_masks)))
        True
        """
        match_types(UT3ManifoldGeometry.base_point, locals())
        return orthogonal_representations(x, masks)

    def riesz(
            self,
            g:      Annotated[UT3CotangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = tangent_pair(g, v)`` for every ``v``. Of a derivative it is the gradient.

        It is gauged: the orthogonal projection of the coordinates of ``g`` onto the gauged ones.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in p.shape])
        >>> g = ut3.tangent_apply_transpose(p.frame, ww, np.random.randn(4), masks)
        >>> v = ut3.MANIFOLD.randn(p.frame, masks)
        >>> print(np.isclose(ut3.MANIFOLD.inner(ut3.MANIFOLD.riesz(g, masks), v, masks), ut3.tangent_pair(g, v, masks)))
        True
        """
        match_types(UT3ManifoldGeometry.riesz, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.riesz, locals())
        return _projected(g.frame, g.coordinates, masks, None, 'UT3ManifoldGeometry.riesz')

    def inner(
            self,
            u:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the tensors of two vectors at one frame, whatever their gauges. The tensors are those with their boundary legs
        (:doc:`/boundary_legs`).

        It gauges both, then takes the dot of the coordinates. For vectors that are gauged already, as :py:meth:`riesz`, :py:meth:`randn` and the
        projections give them and sums of them are, call :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot`: the same number for less
        work.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> u, v = (ut3.MANIFOLD.randn(p.frame, masks, entrywise=True) for _ in range(2))                 # not gauged
        >>> U, V = (ut3.tangent_to_dense(w, masks) for w in (u, v))
        >>> print(np.isclose(ut3.MANIFOLD.inner(u, v, masks), np.sum(U * V)), np.isclose(ut3.tangent_coordinate_dot(u, v, masks), np.sum(U * V)))
        True False
        >>> u, v = ut3.gauged(u, masks), ut3.gauged(v, masks)                                              # the same vectors
        >>> print(np.isclose(ut3.tangent_coordinate_dot(u, v, masks), np.sum(U * V)))
        True
        """
        match_types(UT3ManifoldGeometry.inner, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.inner, locals())
        a = gauged(u, masks)
        return tangent_coordinate_dot(a, a if v is u else gauged(UT3TangentSupercores(u.frame, v.coordinates), masks), masks)

    def norm(
            self,
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the tensor of a vector, whatever its gauge: the root of ``inner(v, v)``, right also where ``inner(v, v)`` itself overflows
        or underflows. Of a gauged vector it is the cheaper :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_coordinate_norm`."""
        match_types(UT3ManifoldGeometry.norm, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.norm, locals())
        return tangent_coordinate_norm(gauged(v, masks), masks)

    def retract(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(frame='F')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Tuple[
        Annotated[
            UT3Supercores,
            Spec(properties='orthogonal(tt[d-1])'),
            Spec(name='tucker_supercore', shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        Annotated[
            UT3Masks,
            Spec(properties='prefix masks, squashed if masks, minimal ranks(N[i]) if masks'),
            Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # m = nD, q = max(rL, rR); at most the point's real slots: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d; mq[0] = mrL[0], mq[d] = mrR[d]
        """The next point: the tensor ``p + v`` truncated to the ranks of ``p`` by the T3-SVD, as a T3 and its masks. Read the new T3 through these masks, not
        through those of the T3 that ``p`` came from. The ranks of ``p`` are the down ranks of its frame, the left
        ranks at the bonds ``0, ..., d-1`` and the right rank at bond ``d``: those of :py:func:`~t3toolbox.uniform.tangent_vectors.base_point_to_ut3`.

        It is a retraction of second order: ``p + v`` up to an error of size ``||v||^2``, whose part in the tangent space is of size ``||v||^3``
        (:doc:`/retraction_order`). The smaller the smallest singular value of ``p``, the shorter the steps for which this shows. Where a singular
        value is zero that the ranks leave room for, as at a zero T3 or one padded with zeros to larger ranks, the result need not be near ``p + v`` even to
        first order.

        Ranks of ``p`` that are more than minimal do no harm. The result may have lower ones, or still have redundant ones, which
        :py:func:`~t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep` removes.

        The result depends on the tensor ``p + v`` only, so ``v`` need not be gauged, nor the frame orthonormal. A stack ``K`` of vectors gives ``K``
        points, such as the trials of a line search.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = 1e-3 * ut3.MANIFOLD.randn(p.frame, masks)
        >>> y, y_masks = ut3.MANIFOLD.retract(p, v, masks)
        >>> print(y_masks.tucker_ranks, y_masks.tt_ranks)                        # the ranks of p
        [2 3 2] [1 2 2 1]
        >>> X, V = ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.tangent_to_dense(v, masks)
        >>> print(np.linalg.norm(ut3.to_dense(y, y_masks) - (X + V)) < 1e-3 * np.linalg.norm(V))
        True
        """
        match_types(UT3ManifoldGeometry.retract, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.retract, locals())
        return _retracted(p, v.coordinates, masks, None)

    def project_ambient(
            self,
            frame: Annotated[UT3FrameSupercores, Spec(frame='F', properties='orthonormal frame')],
            z: Annotated[
                UT3Supercores,
                Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],  # an axis of size 1 in ~C: one z for that axis of the frames
            masks: Union[UT3FrameMasks, None],  # of the frame; required; None: every slot is real
            z_masks: Union[
                Annotated[
                    UT3Masks,
                    Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
                None
            ],  # z's; required; None: every slot is real

            left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
            right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The orthogonal projection of the tensor ``z`` onto the tangent space at ``frame``. Of the ambient gradient of a function it is the Riemannian
        gradient.

        ``masks`` are those of the frame and ``z_masks`` those of ``z``, whose ranks and widths are its own. Where the stack of ``z`` has an axis of size 1,
        one ``z`` serves all frames along that axis.

        The boundary legs of ``z`` are joined to those of the frame, and ``left_boundary`` and ``right_boundary`` say how:

        - ``'open'``, the default: slot ``k`` to slot ``k``. The same slots must be real in both (``ValueError`` otherwise).
        - a matrix: its row ``k`` is the vector that closes the leg of ``z`` for slot ``k`` of the frame's leg. For the T3 of a tangent vector the two
          matrices are :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_to_ut3_boundaries` with ``'open'`` at both ends.

        Examples
        --------
        What is left of ``z`` is orthogonal to the tangent space:

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> z, z_masks = ut3.randn((5, 6, 7), (4, 4, 4), (1, 4, 4, 1))
        >>> w = ut3.MANIFOLD.project_ambient(p.frame, z, masks, z_masks)
        >>> v = ut3.MANIFOLD.randn(p.frame, masks)
        >>> Z, W, V = ut3.to_dense(z, z_masks), ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(v, masks)
        >>> print(np.isclose(np.sum((Z - W) * V), 0.0))
        True

        The T3 of a tangent vector has legs of another size, so it needs the matrices. Its projection is the vector itself:

        >>> z, z_masks = ut3.tangent_to_ut3(v, masks)
        >>> w = ut3.MANIFOLD.project_ambient(p.frame, z, masks, z_masks, *ut3.tangent_to_ut3_boundaries(v, 'open', 'open'))
        >>> print(ut3.tangent_allclose(w, v, masks))
        True
        """
        match_types(UT3ManifoldGeometry.project_ambient, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.project_ambient, locals())
        return _ambient(frame, z, masks, z_masks, left_boundary, right_boundary, None, 'UT3ManifoldGeometry.project_ambient')

    def transport(
            self,
            v: Annotated[
                UT3TangentSupercores,
                Spec(frame='G'),
                Spec(name='frame.down_tucker_supercore', shape='(d,)+E+C+(nD_G, N_G)',        real='(mnD_G[i], N[i])'),
                Spec(name='frame.up_tt_supercore',       shape='(d,)+E+C+(rL_G, nU_G, rR_G)', real='(mrL_G[i], mnU_G[i], mrR_G[i+1])'),
                Spec(name='frame.left_tt_supercore',     shape='(d,)+E+C+(rL_G, nD_G, rL_G)', real='(mrL_G[i], mnD_G[i], mrL_G[i+1])'),
                Spec(name='frame.right_tt_supercore',    shape='(d,)+E+C+(rR_G, nD_G, rR_G)', real='(mrR_G[i], mnD_G[i], mrR_G[i+1])'),
                Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
                Spec(name='coordinates.V',               space='X', shape='(d,)+K_G+E+C+(nU_G, N_G)',        real='(mnU_G[i], N[i])'),
                Spec(name='coordinates.H',               space='X', shape='(d,)+K_G+E+C+(rL_G, nD_G, rR_G)', real='(mrL_G[i], mnD_G[i], mrR_G[i+1])')
            ],
            frame: Annotated[UT3FrameSupercores, Spec(frame='F', properties='orthonormal frame')],  # the new frame
            v_masks: Union[
                Annotated[
                    UT3FrameMasks,
                    Spec(name='down_mask',        tags='bool', shape='(d,)+E+C+(nD_G,)',   value='mnD_G'),
                    Spec(name='up_mask',          tags='bool', shape='(d,)+E+C+(nU_G,)',   value='mnU_G'),
                    Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+E+C+(rL_G,)', value='mrL_G'),
                    Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+E+C+(rR_G,)', value='mrR_G')
                ],
                None
            ],  # of v's frame; required; None: every slot is real
            masks: Union[UT3FrameMasks, None],  # of the new frame; required; None: every slot is real
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The tensor of ``v`` projected orthogonally onto the tangent space at another frame, for a method that combines vectors of two steps, such as
        momentum or nonlinear conjugate gradients.

        ``v_masks`` are those of the frame of ``v`` and ``masks`` those of the new frame.

        The boundary legs of the two frames must have the same real slots (``ValueError`` otherwise). If they do not, close them first, with
        :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_squash_tails` on ``v``.

        The stack of the frame of ``v`` must end with the stack ``C`` of the new one (``ValueError`` otherwise), a limitation: vectors from a stack ``E`` of
        old frames can go to one new frame, and vectors at one old frame cannot each go to a new frame of their own.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks)
        >>> q, q_masks = ut3.MANIFOLD.base_point(*ut3.MANIFOLD.retract(p, v, masks))                       # the next point
        >>> w = ut3.MANIFOLD.transport(v, q.frame, masks, q_masks)
        >>> u = ut3.MANIFOLD.randn(q.frame, q_masks)
        >>> V, W, U = ut3.tangent_to_dense(v, masks), ut3.tangent_to_dense(w, q_masks), ut3.tangent_to_dense(u, q_masks)
        >>> print(np.isclose(np.sum((V - W) * U), 0.0))                          # what is lost is orthogonal to the new tangent space
        True
        """
        match_types(UT3ManifoldGeometry.transport, locals(), first=('frame',), notes={'v': utv_operations._TRANSPORT_STACKS})
        safety.check_numerical_properties(UT3ManifoldGeometry.transport, locals())
        return _transported(v, frame, v_masks, masks, None, 'UT3ManifoldGeometry.transport')

    def randn(
            self,
            frame:      Annotated[UT3FrameSupercores, Spec(frame='F', properties='orthonormal frame if not entrywise')],
            masks:      Union[UT3FrameMasks, None],                # the frame's; required; None: every slot is real
            stack:      Annotated[Sequence[int], Spec(value='K')] = (),
            entrywise:  bool = False,                              # True: the standard normal coordinates themselves

            zero_padding: bool = True,  # False: random numbers stay in the slots that are not real
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged if not entrywise')]:
        """A standard Gaussian vector of the tangent space, or a stack ``K`` of them, from numpy's global random state.

        Its tensor is the orthogonal projection of white noise, so it does not depend on the choice of the frame. The coordinates are gauged.

        With ``entrywise=True`` the coordinates are independent standard normal numbers instead, for a test that wants a vector in general coordinates: not
        gauged, and not the standard Gaussian of the tangent space.

        The slots that are not real hold zeros. ``zero_padding=False`` leaves the random draw there, for a test that junk does not matter; the entries at the real slots are the same.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks, (3,))
        >>> print(v.tangent_stack_shape, ut3.is_gauged(v, masks))
        (3,) [ True  True  True]
        >>> print(ut3.is_gauged(ut3.MANIFOLD.randn(p.frame, masks, entrywise=True), masks))
        False
        """
        match_types(UT3ManifoldGeometry.randn, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.randn, locals())
        noise = ufv_operations.ufv_coordinates_randn(frame.supercores, tuple(stack))
        v = UT3TangentSupercores(frame, noise) if entrywise else _projected(frame, noise, masks, None, 'UT3ManifoldGeometry.randn')
        return _padded_with(v, masks, None if zero_padding else noise)


class _Sharing:
    """Sharing labels, compared by the partition of the modes they give. Not public."""

    def __post_init__(self):
        if self.sharing is None:
            return
        object.__setattr__(self, 'sharing', tuple(self.sharing))
        for i, label in enumerate(self.sharing):
            try:
                hash(label)
            except TypeError:
                raise ValueError('sharing labels must be hashable; got %r at mode %d' % (label, i)) from None

    @cached_property
    def _partition(self) -> Optional[Tuple[Tuple[int, ...], ...]]:
        return None if self.sharing is None else sharing_module._groups_from_labels(self.sharing, len(self.sharing))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other._partition == self._partition

    def __hash__(self) -> int:
        return hash((type(self), self._partition))

    def _groups(self, shape, tucker_mask, who):
        """The partition, checked against the mode sizes, and against the masks: tied factors have the same real slots."""
        groups = sharing_module.validate_sharing(self.sharing, shape, who)
        sharing_module._validate_group_tucker_rank_masks(tucker_mask, groups, who)
        return groups


# --------------------------------------------------------------------------------------------------
# The manifold with tied factors
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class UT3SharedManifoldGeometry(_Sharing):
    """The manifold of Tucker tensor trains of fixed ranks whose Tucker factors are equal within groups of modes. Make it with
    ``ut3.shared(ut3.MANIFOLD, sharing)``.

    A step goes as with :py:class:`UT3ManifoldGeometry`, and the metric is the same. The vectors are fewer: the tied ones, along which the factors of a
    group stay equal. They are the tangent vectors whose Tucker coordinates in a group ``g`` come from one motion ``D_g`` of its factor,
    ``V[i] = S_i^T D_g``, where ``S_i^T`` contracts the up core of mode ``i`` with the center of the point there.

    So the tied vectors depend on the centers, not only on the frame, and every member that projects onto them takes the point ``p``: :py:meth:`riesz`,
    :py:meth:`retract`, :py:meth:`project_ambient`, :py:meth:`transport`, :py:meth:`randn`, :py:meth:`project_tied`. :py:meth:`inner` and
    :py:meth:`norm` need only the vectors.

    What these members read from the point is its companion: the matrices ``S_i^T`` and an SVD of them for each group. Each call computes it anew unless
    it is given. In a loop at one point, compute it once with :py:meth:`shared_frame_data` and pass it as ``shared_data=``. It is of that point only;
    safe mode checks this.

    :doc:`/sharing` has more on shared factors.

    Examples
    --------
    The product with the Gauss-Newton Hessian at a point, as conjugate gradients make many of, and a step:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))                           # modes 0 and 1 have one factor
    >>> p, masks = geom.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(20, N) for N in p.shape])
    >>> companion = geom.shared_frame_data(p, masks)
    >>> gradient = lambda r: geom.riesz(p, ut3.tangent_apply_transpose(p.frame, ww, r, masks), masks, shared_data=companion)       # of a residual r
    >>> v = geom.randn(p, masks, shared_data=companion)
    >>> Jv = ut3.tangent_apply(v, ww, masks)
    >>> Hv = gradient(Jv)
    >>> print(np.isclose(geom.inner(v, Hv, masks), np.sum(Jv ** 2)))
    True
    >>> x, x_masks = geom.retract(p, v, masks, shared_data=companion)
    >>> print(ut3.has_shared_tucker_factors(x, x_masks, (0, 0, 1)))
    True
    """
    sharing: Tuple  # a hashable group label per mode

    def __repr__(self) -> str:
        return 'ut3.shared(ut3.MANIFOLD, %r)' % (self.sharing,)

    def groups(
            self,
            shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
    ) -> Tuple[Tuple[int, ...], ...]:
        """The groups of modes that share a factor, checked against the mode sizes: a partition of ``0, ..., d-1``."""
        return sharing_module.validate_sharing(self.sharing, shape, 'UT3SharedManifoldGeometry.groups')

    def base_point(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is real
    ) -> Tuple[
        Annotated[UT3BasePointSupercores, Spec(properties='orthonormal frame, tied')],
        Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
    ]:
        """``x`` with an orthonormal frame at it, and the masks of the frame, as :py:meth:`UT3ManifoldGeometry.base_point`, after its factors are tied: each is
        replaced by the mean over its group. ``masks`` are those of ``x``.

        An ``x`` that is tied stays as it is. The mean is there to remove rounding errors and to make a start. If the factors of ``x`` are unrelated, it
        gives an altogether different tensor. To approximate such a tensor by one with shared factors, see
        :py:meth:`TuckerTensorTrain.share <t3toolbox.tucker_tensor_train.TuckerTensorTrain.share>`.

        The factors of a group must have the same real slots (``ValueError`` otherwise)."""
        match_types(UT3SharedManifoldGeometry.base_point, locals())
        return orthogonal_representations(*_tied_t3(self, x, masks, 'UT3SharedManifoldGeometry.base_point'))

    def _companion(self, p, masks, shared_data):
        """The companion of ``p``: ``shared_data`` if given, which must be of this geometry, and in safe mode of this point."""
        masks = _given(p.frame, masks).data
        groups = self._groups(p.shape, masks[0], 'UT3SharedManifoldGeometry.shared_frame_data')
        if shared_data is None:
            return sharing_module.ufv_shared_frame_data(p.frame.supercores, p.centers, p.shape, masks, groups)
        if shared_data.layout != 'uniform' or shared_data.groups != groups:
            raise ValueError('UT3SharedManifoldGeometry: the companion (shared_data=) is a %s one of the groups %s, and this geometry has %s. Make it with '
                             'shared_frame_data(p, masks) of this geometry.' % (shared_data.layout, shared_data.groups, groups))
        if safety.checks_active(p.centers, shared_data.centers):
            safety.require(safety.cores_equal(shared_data.centers, sharing_module.ufv_companion_centers(p.centers[1], masks, groups), 3),
                           'UT3SharedManifoldGeometry: the companion (shared_data=) was made at another point. Make it with shared_frame_data(p, masks) of this one, or run in '
                           'unsafe mode (safety.unsafe()).')
        return shared_data

    def _require_tied_vector(self, v, masks, companion, who):
        """Safe mode: the gauged vector ``v`` is tied."""
        if safety.checks_active(v.coordinates):
            residual = sharing_module.ufv_tied_coordinates_residual(v.coordinates, v.shape, _over_stack(v, masks), companion)
            safety.require(bool((residual <= safety.effective_rtol(v.coordinates)).all()),
                           '%s requires a tied vector (project_tied makes one); another would be projected without a word. Run in unsafe mode '
                           '(safety.unsafe()) to skip this check.' % who)

    def shared_frame_data(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[sharing_module.SharedFrameData, Spec(point='X')]:
        """The companion of the point, to pass as ``shared_data=`` to the other members at this point: the matrices ``S_i^T`` of each group and their SVD.

        It has an entry for each group of two modes or more. ``svd_s`` holds the spectrum of each group: the singular values of the unfoldings of the tensor
        along the modes of the group, side by side in one matrix. A small one says that the group's factor is badly determined.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))
        >>> p, masks = geom.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1)))
        >>> X = ut3.to_dense(*ut3.base_point_to_ut3(p, masks))
        >>> unfoldings = np.concatenate([X.reshape(6, -1), np.moveaxis(X, 1, 0).reshape(6, -1)], axis=1)
        >>> print(np.allclose(geom.shared_frame_data(p, masks).svd_s[0], np.linalg.svd(unfoldings, compute_uv=False)[:3]))
        True
        """
        match_types(UT3SharedManifoldGeometry.shared_frame_data, locals())
        safety.check_numerical_properties(UT3SharedManifoldGeometry.shared_frame_data, locals())
        return self._companion(p, masks, None)

    def riesz(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            g:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tied vector that represents the covector ``g`` on the tied vectors at ``p``: ``inner(riesz(p, g), v) = tangent_pair(g, v)`` for every tied
        ``v``. Of a derivative it is the gradient on the shared manifold.

        ``shared_data`` is the companion of ``p`` (:py:meth:`shared_frame_data`), computed if not given. The example of the class uses both."""
        match_types(UT3SharedManifoldGeometry.riesz, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.riesz')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.riesz, locals(), sharing=self.sharing)
        return _projected(p.frame, g.coordinates, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.riesz')

    def inner(
            self,
            u:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the tensors of two vectors, tied or not: :py:meth:`UT3ManifoldGeometry.inner`. For gauged vectors, and those of this geometry
        are, it is the cheaper :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot`."""
        return MANIFOLD.inner(u, v, masks)

    def norm(
            self,
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the tensor of a vector, tied or not: :py:meth:`UT3ManifoldGeometry.norm`."""
        return MANIFOLD.norm(v, masks)

    def retract(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='tied')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Tuple[
        Annotated[
            UT3Supercores,
            Spec(properties='orthogonal(tt[d-1]), tied'),
            Spec(name='tucker_supercore', shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        Annotated[
            UT3Masks,
            Spec(properties='prefix masks, squashed if masks, minimal ranks(N[i]) if masks'),
            Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # m = nD, q = max(rL, rR); at most the point's real slots: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d; mq[0] = mrL[0], mq[d] = mrR[d]
        """The next point: the tensor ``p + v`` truncated to the ranks of ``p`` by the grouped T3-SVD, which keeps the factors tied, as a T3 and its masks.

        ``v`` must be tied, which is checked in safe mode; in unsafe mode any other is projected to a tied one. The vectors that this geometry gives are
        tied, and so are their sums; :py:meth:`project_tied` makes a tied one of any other. ``shared_data`` is the companion of ``p``
        (:py:meth:`shared_frame_data`), computed if not given.

        The order of the retraction, and where it is less, are as for :py:meth:`UT3ManifoldGeometry.retract`."""
        match_types(UT3SharedManifoldGeometry.retract, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.retract')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.retract, locals(), sharing=self.sharing)
        companion = self._companion(p, masks, shared_data)
        v = gauged(v, masks)
        self._require_tied_vector(v, masks, companion, 'UT3SharedManifoldGeometry.retract')
        return _retracted(p, v.coordinates, masks, companion)

    def project_ambient(
            self,
            p: Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            z: Annotated[
                UT3Supercores,
                Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],  # an axis of size 1 in ~C: one z for that axis of the frames
            masks: Union[UT3FrameMasks, None],  # of the frame; required; None: every slot is real
            z_masks: Union[
                Annotated[
                    UT3Masks,
                    Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
                None
            ],  # z's; required; None: every slot is real

            left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
            right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The orthogonal projection of the tensor ``z`` onto the tied tangent space at ``p``. The masks and the boundary arguments are those of
        :py:meth:`UT3ManifoldGeometry.project_ambient`, which has examples.

        ``shared_data`` is the companion of ``p`` (:py:meth:`shared_frame_data`), computed if not given."""
        match_types(UT3SharedManifoldGeometry.project_ambient, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.project_ambient')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.project_ambient, locals(), sharing=self.sharing)
        return _ambient(p.frame, z, masks, z_masks, left_boundary, right_boundary, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.project_ambient')

    def transport(
            self,
            v: Annotated[
                UT3TangentSupercores,
                Spec(frame='G'),
                Spec(name='frame.down_tucker_supercore', shape='(d,)+E+C+(nD_G, N_G)',        real='(mnD_G[i], N[i])'),
                Spec(name='frame.up_tt_supercore',       shape='(d,)+E+C+(rL_G, nU_G, rR_G)', real='(mrL_G[i], mnU_G[i], mrR_G[i+1])'),
                Spec(name='frame.left_tt_supercore',     shape='(d,)+E+C+(rL_G, nD_G, rL_G)', real='(mrL_G[i], mnD_G[i], mrL_G[i+1])'),
                Spec(name='frame.right_tt_supercore',    shape='(d,)+E+C+(rR_G, nD_G, rR_G)', real='(mrR_G[i], mnD_G[i], mrR_G[i+1])'),
                Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
                Spec(name='coordinates.V',               space='X', shape='(d,)+K_G+E+C+(nU_G, N_G)',        real='(mnU_G[i], N[i])'),
                Spec(name='coordinates.H',               space='X', shape='(d,)+K_G+E+C+(rL_G, nD_G, rR_G)', real='(mrL_G[i], mnD_G[i], mrR_G[i+1])')
            ],
            p: Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],  # the new point
            v_masks: Union[
                Annotated[
                    UT3FrameMasks,
                    Spec(name='down_mask',        tags='bool', shape='(d,)+E+C+(nD_G,)',   value='mnD_G'),
                    Spec(name='up_mask',          tags='bool', shape='(d,)+E+C+(nU_G,)',   value='mnU_G'),
                    Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+E+C+(rL_G,)', value='mrL_G'),
                    Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+E+C+(rR_G,)', value='mrR_G')
                ],
                None
            ],  # of v's frame; required; None: every slot is real
            masks: Union[UT3FrameMasks, None],  # of the new frame; required; None: every slot is real

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tensor of ``v`` projected orthogonally onto the tied tangent space at another point ``p``, as :py:meth:`UT3ManifoldGeometry.transport`, which
        has an example.

        ``v`` need not be tied. ``v_masks`` are those of the frame of ``v``, and ``masks`` those of the frame of ``p``. ``shared_data`` is the companion of
        ``p``, the new point (:py:meth:`shared_frame_data`), computed if not given. The stack of the frame of ``v`` must end with the stack ``C`` of ``p``
        (``ValueError`` otherwise), a limitation."""
        match_types(UT3SharedManifoldGeometry.transport, locals(), first=('p',), notes={'v': utv_operations._TRANSPORT_STACKS})
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.transport')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.transport, locals(), sharing=self.sharing)
        return _transported(v, p.frame, v_masks, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.transport')

    def randn(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),

            shared_data:   Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
            zero_padding:  bool = True,                                                                  # as in UT3ManifoldGeometry.randn
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """A standard Gaussian vector of the tied tangent space, or a stack ``K`` of them, from numpy's global random state. It is gauged.

        ``shared_data`` is the companion of ``p`` (:py:meth:`shared_frame_data`), computed if not given."""
        match_types(UT3SharedManifoldGeometry.randn, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.randn')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.randn, locals(), sharing=self.sharing)
        noise = ufv_operations.ufv_coordinates_randn(p.frame.supercores, tuple(stack))
        v = _projected(p.frame, noise, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.randn')
        return _padded_with(v, masks, None if zero_padding else noise)

    def project_tied(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tied vector nearest to ``v``: the orthogonal projection of the tangent space at ``p`` onto its tied vectors.

        ``shared_data`` is the companion of ``p`` (:py:meth:`shared_frame_data`), computed if not given.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))
        >>> p, masks = geom.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks)                               # not tied
        >>> w = geom.project_tied(p, v, masks)
        >>> u = geom.randn(p, masks)                                             # any tied vector
        >>> print(np.isclose(geom.inner(ut3.tangent_add(v, -w, masks), u, masks), 0.0))
        True
        """
        match_types(UT3SharedManifoldGeometry.project_tied, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask, 'UT3SharedManifoldGeometry.project_tied')
        safety.check_numerical_properties(UT3SharedManifoldGeometry.project_tied, locals(), sharing=self.sharing)
        return UT3TangentSupercores(p.frame, sharing_module.ufv_share_tucker_coordinates(
            gauged(v, masks).coordinates, p.shape, _over_stack(v, masks), self._companion(p, masks, shared_data)))


def _tied_t3(geometry, x, masks, who):
    """``x`` with the Tucker factors of each group set to their mean, and its masks."""
    masks = _given_of_t3(x, masks)
    geometry._groups(x.shape, masks.tucker_edge_mask, who)
    return UT3Supercores(*sharing_module.ut3_tie_tucker_factors(x.supercores, x.shape, masks.data, geometry.sharing), x.shape), masks


# --------------------------------------------------------------------------------------------------
# The core space
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class UT3CorewiseGeometry(_Sharing):
    """The flat geometry of the core space: a point is the supercores of a T3, and a vector a change of them. The instance is ``ut3.COREWISE``.

    There is no frame. The metric is the dot of the real entries, and the retraction is the sum ``x + v``. The masks are those of the point
    throughout, and stay the same. Members whose numbers do not depend on the masks take them too, so that a loop can call them as those of
    :py:class:`UT3ManifoldGeometry`.

    Different vectors can be the same change of the tensor, :py:func:`~t3toolbox.uniform.corewise_vectors.pushforward`: it is zero along the gauge
    directions of the cores. So the Gauss-Newton Hessian of a fit is singular here, however much data there is. What that means for a method:

    - gradient descent and quasi-Newton methods need nothing;
    - conjugate gradients that start at zero work, stopped as usual by a tolerance or a trust region, since the gradient is in the range of the Hessian;
    - a method that factors or inverts the Hessian needs a regularizer.

    The manifold has no such directions. A fit cannot start here at cores that are all zero, where the derivative is zero.

    With ``ut3.shared(ut3.COREWISE, sharing)`` the Tucker factors are equal within groups of modes. The vectors are then those whose Tucker coordinates
    are equal within each group.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> y, y_masks = ut3.COREWISE.retract(x, v, masks)
    >>> print(np.allclose(y.tt_supercore, x.tt_supercore + v.coordinates[1]), y_masks == masks)
    True True

    A step of gradient descent for ``1/2 ||apply(x, ww) - b||^2``:

    >>> ww, b = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> misfit = lambda x, masks: 0.5 * np.sum((ut3.apply(x, ww, masks) - b) ** 2)
    >>> g = ut3.apply_corewise_transpose(x, ww, ut3.apply(x, ww, masks) - b, masks)                    # the derivative of the misfit, a covector
    >>> y, y_masks = ut3.COREWISE.retract(x, -1e-5 * ut3.COREWISE.riesz(g, masks), masks)
    >>> print(misfit(y, y_masks) < misfit(x, masks))
    True
    """
    sharing: Optional[Tuple] = None  # a hashable group label per mode; None: no tied factors

    def __repr__(self) -> str:
        return 'ut3.COREWISE' if self.sharing is None else 'ut3.shared(ut3.COREWISE, %r)' % (self.sharing,)

    def base_point(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is real
    ) -> Tuple[
        Annotated[
            UT3Supercores,
            Spec(properties='tied if sharing'),
            Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        Annotated[UT3Masks, Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks')],
    ]:
        """``x`` itself and its masks: the core space puts no frame at a point.

        Shared, the Tucker factors of ``x`` are replaced by their mean over each group. As for :py:meth:`UT3SharedManifoldGeometry.base_point`, a tied ``x``
        stays as it is, and if the factors of ``x`` are unrelated the tensor changes altogether."""
        match_types(UT3CorewiseGeometry.base_point, locals())
        return (x, _given_of_t3(x, masks)) if self.sharing is None else _tied_t3(self, x, masks, 'UT3CorewiseGeometry.base_point')

    def riesz(
            self,
            g: Annotated[
                UT3CorewiseCotangentSupercores,
                Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
    ) -> Annotated[
        UT3CorewiseTangentSupercores,
        Spec(properties='tied if sharing'),
        Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',          value='(N[0],...,N[d-1])')
    ]:
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = pair(g, v)`` for every ``v``. Of a derivative it is the gradient. It has the
        same arrays, with what they hold at the slots that are not real; :py:func:`~t3toolbox.uniform.corewise_vectors.corewise_apply_masks` clears those.

        Shared, the Tucker coordinates are replaced by their mean over each group. This represents ``g`` on the tied vectors.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> geom = ut3.shared(ut3.COREWISE, (0, 0, 1))
        >>> x, masks = geom.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))
        >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in x.shape])
        >>> g = ut3.apply_corewise_transpose(x, ww, np.random.randn(4), masks)
        >>> v = geom.randn(x, masks)
        >>> print(np.isclose(geom.inner(geom.riesz(g, masks), v, masks), ut3.pair(g, v, masks)))
        True
        """
        match_types(UT3CorewiseGeometry.riesz, locals())
        return UT3CorewiseTangentSupercores(self._tied_coordinates(g, masks, 'UT3CorewiseGeometry.riesz'), g.shape)

    def _tied_coordinates(self, v, masks, who):
        """The coordinates of ``v``, shared their mean over each group."""
        if self.sharing is None:
            return v.coordinates
        over = _masks_over_the_stack(v, masks)
        return sharing_module.ufv_share_tucker_coordinates_corewise(v.coordinates, v.shape, over, self._groups(v.shape, over[0], who))

    def inner(
            self,
            u: Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            v: Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The dot of two vectors over the real entries: :py:func:`~t3toolbox.uniform.corewise_vectors.coordinate_dot`. It is not the inner product of their
        tensors."""
        match_types(UT3CorewiseGeometry.inner, locals())
        if self.sharing is not None:
            self._groups(v.shape, _masks_over_the_stack(v, masks)[0], 'UT3CorewiseGeometry.inner')
        return coordinate_dot(u, v, masks)

    def norm(
            self,
            v: Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of a vector over the real entries: :py:func:`~t3toolbox.uniform.corewise_vectors.coordinate_norm`. It is not the norm of its tensor."""
        match_types(UT3CorewiseGeometry.norm, locals())
        if self.sharing is not None:
            self._groups(v.shape, _masks_over_the_stack(v, masks)[0], 'UT3CorewiseGeometry.norm')
        return coordinate_norm(v, masks)

    def retract(
            self,
            x: Annotated[UT3Supercores, Spec(properties='tied if sharing')],
            v: Annotated[
                UT3CorewiseTangentSupercores,
                Spec(properties='tied if sharing'),
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real
    ) -> Tuple[
        Annotated[
            UT3Supercores,
            Spec(properties='tied if sharing'),
            Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        Annotated[
            UT3Masks,
            Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
            Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n,)',   value='mn'),
            Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(r,)', value='mr')
        ],
    ]:
        """The point with the supercores ``x + v``, and its masks. ``masks`` are those of ``x``, and so are the new ones, repeated over the stack ``K`` if
        ``v`` has one: ``K`` vectors give ``K`` points.

        Shared, ``x`` and ``v`` must be tied, which is checked in safe mode; :py:meth:`base_point` and :py:meth:`randn` or :py:meth:`riesz` give tied ones.
        The result is tied. In unsafe mode, of operands that are not, the Tucker factors of a group become the mean of theirs in ``x + v``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> v = ut3.COREWISE.randn(x, masks, (3,))
        >>> y, y_masks = ut3.COREWISE.retract(x, v, masks)
        >>> print(y.stack_shape, y_masks.stack_shape, np.allclose(y.tucker_supercore[:, 1], x.tucker_supercore + v.coordinates[0][:, 1]))
        (3,) (3,) True
        """
        match_types(UT3CorewiseGeometry.retract, locals())
        if self.sharing is not None:
            self._groups(x.shape, _given_of_t3(x, masks).tucker_edge_mask, 'UT3CorewiseGeometry.retract')
        safety.check_numerical_properties(UT3CorewiseGeometry.retract, locals(), sharing=self.sharing)
        K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
        y = UT3Supercores(*ut3_operations.ut3_corewise_add(x.supercores, v.coordinates), x.shape)
        y_masks = UT3Masks(*ut3_masking.ut3_corewise_add_masks(_given_of_t3(x, masks).data, K))
        return (y, y_masks) if self.sharing is None else _tied_t3(self, y, y_masks, 'UT3CorewiseGeometry.retract')

    def randn(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],                          # x's; required; None: every slot is real
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),

            zero_padding: bool = True,  # as in UT3ManifoldGeometry.randn
    ) -> Annotated[UT3CorewiseTangentSupercores, Spec(properties='tied if sharing')]:
        """A standard Gaussian vector of the core space at ``x``, or a stack ``K`` of them, from numpy's global random state: independent standard normal
        entries. Shared, the standard Gaussian of the tied vectors."""
        match_types(UT3CorewiseGeometry.randn, locals())
        noise = tuple(common.randn(*(A.shape[:1] + tuple(stack) + A.shape[1:]), use_jax=x.contains_jax) for A in x.supercores)
        v = UT3CorewiseTangentSupercores(noise, x.shape)
        v = UT3CorewiseTangentSupercores(self._tied_coordinates(v, masks, 'UT3CorewiseGeometry.randn'), x.shape)
        real = common._supercore_real_slots(lambda arrays: ut3_masking.ut3_apply_masks(arrays, x.shape, ut3_masking.ut3_corewise_add_masks(_given_of_t3(x, masks).data, tuple(stack))), v.coordinates)
        return UT3CorewiseTangentSupercores(_filled(v.coordinates, real, None if zero_padding else noise), x.shape)


MANIFOLD = UT3ManifoldGeometry()    # the manifold of fixed ranks
COREWISE = UT3CorewiseGeometry()    # the core space


def shared(
        geometry:  Union[UT3ManifoldGeometry, UT3CorewiseGeometry],  # ut3.MANIFOLD or ut3.COREWISE
        sharing:   Annotated[Sequence, Spec(len='d')],               # a hashable group label per mode, in order
) -> Union[UT3SharedManifoldGeometry, UT3CorewiseGeometry]:
    """The geometry with the Tucker factors equal within each group of modes, of ``ut3.MANIFOLD`` or ``ut3.COREWISE``.

    ``sharing`` has a hashable label for each mode, and modes of one label are a group. They must have one size and one Tucker rank. Only the grouping
    counts, not the labels: equal groupings give equal geometries.

    With ``sharing=(0, 0, 1)`` the T3s are those of the form::

            r0        r1        r2        r3
         ------- G0 ------ G1 ------ G2 -------
                 |         |         |
                 | n0      | n0      | n2
                 |         |         |
                 B0        B0        B2
                 |         |         |
                 | N0      | N0      | N2
                 |         |         |

    They are stored as any other T3, with ``B0`` at both modes. ``ut3.has_shared_tucker_factors(x, masks, sharing)`` says whether a T3 is of this form.

    Examples
    --------
    >>> import t3toolbox.uniform as ut3
    >>> geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))
    >>> print(geom)
    ut3.shared(ut3.MANIFOLD, (0, 0, 1))
    >>> print(geom == ut3.shared(ut3.MANIFOLD, ('a', 'a', 'b')), geom == ut3.shared(ut3.MANIFOLD, (0, 1, 1)))
    True False
    """
    match_types(shared, locals())
    if type(geometry) is UT3ManifoldGeometry:
        return UT3SharedManifoldGeometry(sharing)
    if type(geometry) is UT3CorewiseGeometry and geometry.sharing is None:
        return UT3CorewiseGeometry(sharing)
    if isinstance(geometry, _Sharing):
        raise ValueError('ut3.shared: the geometry is already shared, %r; share ut3.MANIFOLD or ut3.COREWISE' % (geometry,))
    raise TypeError('ut3.shared takes ut3.MANIFOLD or ut3.COREWISE; got %r' % (geometry,))


if common.jax_available:                               # no leaves, the geometry itself is static: it passes through jit, and equal ones share a compiled program
    for _cls in (UT3ManifoldGeometry, UT3SharedManifoldGeometry, UT3CorewiseGeometry):
        jax.tree_util.register_pytree_node(_cls, lambda geometry: ((), geometry), lambda geometry, _: geometry)
