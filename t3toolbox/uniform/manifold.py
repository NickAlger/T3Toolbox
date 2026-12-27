# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The geometries of the uniform layer: ``MANIFOLD``, the manifold of Tucker tensor trains of fixed ranks; ``COREWISE``, the flat core space; and
``shared(MANIFOLD, sharing)``, ``shared(COREWISE, sharing)``, with tied Tucker factors. The twins of those in :py:mod:`t3toolbox.manifold`, on supercores with
their masks beside them. The public names are in :py:mod:`t3toolbox.uniform`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.sharing as sharing_module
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
    """The Riemannian geometry of the manifold of Tucker tensor trains of fixed ranks: how a frame is put at a point, the metric, which is that of the tensors, and the
    retraction, the T3-SVD of ``x + v`` truncated to the ranks of ``x``. The instance is ``ut3.MANIFOLD``.

    :py:meth:`base_point` takes a T3 with its two masks and gives the point with a frame at it and the frame's four, through which everything at the point is read;
    :py:meth:`retract` gives the two of the new T3. The padded widths are those of ``x`` after the first step, so in a loop only the masks can change.

    A step of gradient descent for ``1/2 ||apply(x, ww) - y||^2``:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> misfit = lambda x, x_masks: 0.5 * np.sum((ut3.apply(x, ww, x_masks) - y) ** 2)
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> c = np.array(ut3.apply(x, ww, x_masks) - y)                                        # the derivative of the misfit in the data
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, c, masks)                             # and in the point, a covector
    >>> v = ut3.MANIFOLD.riesz(g, masks)                                                   # the gradient, a vector
    >>> x_new, x_new_masks = ut3.MANIFOLD.retract(p, -1e-4 * v, masks)
    >>> print(misfit(x_new, x_new_masks) < misfit(x, x_masks), x_new_masks.tt_ranks)
    True [1 2 2 1]
    """

    def __repr__(self) -> str:
        return 'ut3.MANIFOLD'

    def base_point(
            self,
            x:      Annotated[UT3Supercores, Spec(point='X')],
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is in use
    ) -> Tuple[
        Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
        Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
    ]:
        """``x`` with an orthonormal frame at it, and the masks of the frame: :py:func:`~t3toolbox.uniform.orthogonal_representations`."""
        match_types(UT3ManifoldGeometry.base_point, locals())
        return orthogonal_representations(x, masks)

    def riesz(
            self,
            g:      Annotated[UT3CotangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = tangent_pair(g, v)`` for every ``v``. Of a derivative it is the gradient."""
        match_types(UT3ManifoldGeometry.riesz, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.riesz, locals())
        return _projected(g.frame, g.coordinates, masks, None, 'UT3ManifoldGeometry.riesz')

    def inner(
            self,
            u:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the tensors of two vectors at one frame, whatever their gauges. Of vectors that are gauged already, as :py:meth:`riesz` gives them and
        sums of them are, it is the cheaper :py:func:`~t3toolbox.uniform.tangent_coordinate_dot`."""
        match_types(UT3ManifoldGeometry.inner, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.inner, locals())
        a = gauged(u, masks)
        return tangent_coordinate_dot(a, a if v is u else gauged(UT3TangentSupercores(u.frame, v.coordinates), masks), masks)

    def norm(
            self,
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the tensor of a vector, whatever its gauge."""
        match_types(UT3ManifoldGeometry.norm, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.norm, locals())
        return tangent_coordinate_norm(gauged(v, masks), masks)

    def retract(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(frame='F')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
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
            Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # m = nD, q = max(rL, rR); at most the point's slots in use: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d; mq[0] = mrL[0], mq[d] = mrR[d]
        """The point ``p + v`` truncated to the ranks of ``p`` by the T3-SVD, as a uniform T3 and its masks. It depends on the tensor ``p + v`` only, so the frame need not be
        orthonormal. On a frame of minimal ranks it is a retraction of second order."""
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
            masks: Union[UT3FrameMasks, None],  # of the frame; required; None: every slot is in use
            z_masks: Union[
                Annotated[
                    UT3Masks,
                    Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
                None
            ],  # z's; required; None: every slot is in use

            left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
            right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The orthogonal projection of the tensor ``z`` onto the tangent space at ``frame``. Of the ambient gradient of a function it is the Riemannian gradient.

        ``z`` and the frame stand in one environment. With ``'open'`` slot ``k`` of a leg of ``z`` is slot ``k`` of the frame's, so the same slots must be in use in both,
        ``ValueError`` otherwise. A matrix says how ``z`` is attached otherwise: for the T3 of a tangent vector, those of ``tangent_to_ut3_boundaries(v, 'open', 'open')``."""
        match_types(UT3ManifoldGeometry.project_ambient, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.project_ambient, locals())
        return _ambient(frame, z, masks, z_masks, left_boundary, right_boundary, None, 'UT3ManifoldGeometry.project_ambient')

    def transport(
            self,
            v: Annotated[
                UT3TangentSupercores,
                Spec(frame='G'),
                Spec(name='frame.down_tucker_supercore', shape='(d,)+C_G+(nD_G, N_G)',        real='(mnD_G[i], N[i])'),
                Spec(name='frame.up_tt_supercore',       shape='(d,)+C_G+(rL_G, nU_G, rR_G)', real='(mrL_G[i], mnU_G[i], mrR_G[i+1])'),
                Spec(name='frame.left_tt_supercore',     shape='(d,)+C_G+(rL_G, nD_G, rL_G)', real='(mrL_G[i], mnD_G[i], mrL_G[i+1])'),
                Spec(name='frame.right_tt_supercore',    shape='(d,)+C_G+(rR_G, nD_G, rR_G)', real='(mrR_G[i], mnD_G[i], mrR_G[i+1])'),
                Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
                Spec(name='coordinates.V',               space='X', shape='(d,)+K_G+C_G+(nU_G, N_G)',        real='(mnU_G[i], N[i])'),
                Spec(name='coordinates.H',               space='X', shape='(d,)+K_G+C_G+(rL_G, nD_G, rR_G)', real='(mrL_G[i], mnD_G[i], mrR_G[i+1])')
            ],
            frame: Annotated[UT3FrameSupercores, Spec(frame='F', properties='orthonormal frame')],  # the new frame
            v_masks: Union[
                Annotated[
                    UT3FrameMasks,
                    Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C_G+(nD_G,)',   value='mnD_G'),
                    Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C_G+(nU_G,)',   value='mnU_G'),
                    Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C_G+(rL_G,)', value='mrL_G'),
                    Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C_G+(rR_G,)', value='mrR_G')
                ],
                None
            ],  # of v's frame; required; None: every slot is in use
            masks: Union[UT3FrameMasks, None],  # of the new frame; required; None: every slot is in use
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
        """The tensor of ``v`` projected orthogonally onto the tangent space at another frame. The boundary legs of the two frames must have the same slots in use."""
        match_types(UT3ManifoldGeometry.transport, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.transport, locals())
        return _transported(v, frame, v_masks, masks, None, 'UT3ManifoldGeometry.transport')

    def randn(
            self,
            frame:      Annotated[UT3FrameSupercores, Spec(frame='F', properties='orthonormal frame if not entrywise')],
            masks:      Union[UT3FrameMasks, None],                # the frame's; required; None: every slot is in use
            stack:      Annotated[Sequence[int], Spec(value='K')] = (),
            entrywise:  bool = False,                              # True: the standard normal coordinates themselves
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged if not entrywise')]:
        """A standard Gaussian vector of the tangent space, or a stack ``K`` of them, from numpy's global state. ``entrywise=True`` leaves the coordinates as drawn: not gauged,
        and not the standard Gaussian of the tangent space."""
        match_types(UT3ManifoldGeometry.randn, locals())
        safety.check_numerical_properties(UT3ManifoldGeometry.randn, locals())
        noise = ufv_operations.ufv_coordinates_randn(frame.supercores, tuple(stack))
        return UT3TangentSupercores(frame, noise) if entrywise else _projected(frame, noise, masks, None, 'UT3ManifoldGeometry.randn')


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

    def _groups(self, shape, tucker_mask):
        """The partition, checked against the mode sizes, and against the masks: tied factors have the same slots in use."""
        groups = sharing_module.validate_sharing(self.sharing, shape)
        sharing_module._validate_group_tucker_rank_masks(tucker_mask, groups)
        return groups


# --------------------------------------------------------------------------------------------------
# The manifold with tied factors
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class UT3SharedManifoldGeometry(_Sharing):
    """The manifold of Tucker tensor trains of fixed ranks whose Tucker factors are tied within groups of modes: ``ut3.shared(ut3.MANIFOLD, sharing)``. The twin of
    :py:class:`~t3toolbox.manifold.SharedManifoldGeometry`, which says what a tied vector is.

    Its tangent space depends on the point and not on the frame alone, so its members take a point where :py:class:`UT3ManifoldGeometry` takes a frame, and
    :py:meth:`riesz` takes one besides the covector. What they need of the point, its companion, is :py:meth:`shared_frame_data`: give it as ``shared_data=`` to reuse it.
    Equal partitions give equal geometries.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> geom = ut3.shared(ut3.MANIFOLD, (0, 0, 1))
    >>> p, masks = geom.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))         # tied first, by the mean
    >>> x, x_masks = geom.retract(p, geom.randn(p, masks), masks)
    >>> print(ut3.has_shared_tucker_factors(x, x_masks, (0, 0, 1)))
    True
    """
    sharing: Tuple  # a hashable group label per mode

    def __repr__(self) -> str:
        return 'ut3.shared(ut3.MANIFOLD, %r)' % (self.sharing,)

    def base_point(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is in use
    ) -> Tuple[
        Annotated[UT3BasePointSupercores, Spec(properties='orthonormal frame, tied')],
        Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
    ]:
        """``x``, its factors tied by the mean over each group, with an orthonormal frame at it, and the masks of the frame. An ``x`` that is tied stays as it is."""
        match_types(UT3SharedManifoldGeometry.base_point, locals())
        return orthogonal_representations(*_tied_t3(self, x, masks))

    def _companion(self, p, masks, shared_data):
        """The companion of ``p``: ``shared_data`` if given, which must be of this geometry, and in safe mode of this point."""
        masks = _given(p.frame, masks).data
        groups = self._groups(p.shape, masks[0])
        if shared_data is None:
            return sharing_module.ufv_shared_frame_data(p.frame.supercores, p.centers, p.shape, masks, groups)
        if shared_data.layout != 'uniform' or shared_data.groups != groups:
            raise ValueError('UT3SharedManifoldGeometry: the companion (shared_data=) is a %s one of the groups %s, and this geometry has %s. Make it with '
                             'shared_frame_data(p, masks) of this geometry.' % (shared_data.layout, shared_data.groups, groups))
        if safety.checks_active(p.centers, shared_data.centers):
            safety.require(safety.frames_equal(shared_data.centers, sharing_module.ufv_companion_centers(p.centers[1], masks, groups)),
                           'UT3SharedManifoldGeometry: the companion (shared_data=) was made at another point. Make it with shared_frame_data(p, masks) of this one, or run in '
                           'unsafe mode (safety.unsafe()).')
        return shared_data

    def shared_frame_data(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[sharing_module.SharedFrameData, Spec(point='X')]:
        """The companion of the point: the factors of its centers and their SVD for each group. Its ``svd_s`` is the spectrum of the group."""
        match_types(UT3SharedManifoldGeometry.shared_frame_data, locals())
        safety.check_numerical_properties(UT3SharedManifoldGeometry.shared_frame_data, locals())
        return self._companion(p, masks, None)

    def riesz(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            g:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tied vector that represents the covector ``g`` on the tied vectors at ``p``."""
        match_types(UT3SharedManifoldGeometry.riesz, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.riesz, locals(), sharing=self.sharing)
        return _projected(p.frame, g.coordinates, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.riesz')

    def inner(
            self,
            u:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The inner product of the tensors, as :py:meth:`UT3ManifoldGeometry.inner`."""
        return MANIFOLD.inner(u, v, masks)

    def norm(
            self,
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the tensor, as :py:meth:`UT3ManifoldGeometry.norm`."""
        return MANIFOLD.norm(v, masks)

    def retract(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='tied')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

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
            Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
    ]:  # m = nD, q = max(rL, rR); at most the point's slots in use: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d; mq[0] = mrL[0], mq[d] = mrR[d]
        """The point ``p + v`` truncated to the ranks of ``p`` by the grouped T3-SVD, which keeps the factors tied, and its masks. That ``v`` is tied is checked in safe mode;
        :py:meth:`project_tied` makes one."""
        match_types(UT3SharedManifoldGeometry.retract, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.retract, locals(), sharing=self.sharing)
        companion = self._companion(p, masks, shared_data)
        v = gauged(v, masks)
        if safety.checks_active(v.coordinates):
            residual = sharing_module.ufv_tied_coordinates_residual(v.coordinates, v.shape, _over_stack(v, masks), companion)
            safety.require(bool((residual <= safety.effective_rtol(v.coordinates)).all()),
                           'UT3SharedManifoldGeometry.retract requires a tied vector (project_tied makes one); another would be projected without a word. Run in unsafe mode '
                           '(safety.unsafe()) to skip this check.')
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
            masks: Union[UT3FrameMasks, None],  # of the frame; required; None: every slot is in use
            z_masks: Union[
                Annotated[
                    UT3Masks,
                    Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                    Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
                ],
                None
            ],  # z's; required; None: every slot is in use

            left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
            right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The orthogonal projection of the tensor ``z`` onto the tied tangent space at ``p``, as :py:meth:`UT3ManifoldGeometry.project_ambient`."""
        match_types(UT3SharedManifoldGeometry.project_ambient, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.project_ambient, locals(), sharing=self.sharing)
        return _ambient(p.frame, z, masks, z_masks, left_boundary, right_boundary, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.project_ambient')

    def transport(
            self,
            v: Annotated[
                UT3TangentSupercores,
                Spec(frame='G'),
                Spec(name='frame.down_tucker_supercore', shape='(d,)+C_G+(nD_G, N_G)',        real='(mnD_G[i], N[i])'),
                Spec(name='frame.up_tt_supercore',       shape='(d,)+C_G+(rL_G, nU_G, rR_G)', real='(mrL_G[i], mnU_G[i], mrR_G[i+1])'),
                Spec(name='frame.left_tt_supercore',     shape='(d,)+C_G+(rL_G, nD_G, rL_G)', real='(mrL_G[i], mnD_G[i], mrL_G[i+1])'),
                Spec(name='frame.right_tt_supercore',    shape='(d,)+C_G+(rR_G, nD_G, rR_G)', real='(mrR_G[i], mnD_G[i], mrR_G[i+1])'),
                Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
                Spec(name='coordinates.V',               space='X', shape='(d,)+K_G+C_G+(nU_G, N_G)',        real='(mnU_G[i], N[i])'),
                Spec(name='coordinates.H',               space='X', shape='(d,)+K_G+C_G+(rL_G, nD_G, rR_G)', real='(mrL_G[i], mnD_G[i], mrR_G[i+1])')
            ],
            p: Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],  # the new point
            v_masks: Union[
                Annotated[
                    UT3FrameMasks,
                    Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C_G+(nD_G,)',   value='mnD_G'),
                    Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C_G+(nU_G,)',   value='mnU_G'),
                    Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C_G+(rL_G,)', value='mrL_G'),
                    Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C_G+(rR_G,)', value='mrR_G')
                ],
                None
            ],  # of v's frame; required; None: every slot is in use
            masks: Union[UT3FrameMasks, None],  # of the new frame; required; None: every slot is in use

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tensor of ``v`` projected orthogonally onto the tied tangent space at another point, as :py:meth:`UT3ManifoldGeometry.transport`."""
        match_types(UT3SharedManifoldGeometry.transport, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.transport, locals(), sharing=self.sharing)
        return _transported(v, p.frame, v_masks, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.transport')

    def randn(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """A standard Gaussian vector of the tied tangent space, or a stack ``K`` of them, from numpy's global state."""
        match_types(UT3SharedManifoldGeometry.randn, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.randn, locals(), sharing=self.sharing)
        noise = ufv_operations.ufv_coordinates_randn(p.frame.supercores, tuple(stack))
        return _projected(p.frame, noise, masks, self._companion(p, masks, shared_data), 'UT3SharedManifoldGeometry.randn')

    def project_tied(
            self,
            p:      Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame, tied')],
            v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
            masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

            shared_data: Optional[Annotated[sharing_module.SharedFrameData, Spec(point='X')]] = None,  # the companion of the point (shared_frame_data)
    ) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged, tied')]:
        """The tied vector nearest to ``v``: the orthogonal projection of the tangent space onto its tied vectors."""
        match_types(UT3SharedManifoldGeometry.project_tied, locals())
        self._groups(p.shape, _given(p.frame, masks).down_mask)
        safety.check_numerical_properties(UT3SharedManifoldGeometry.project_tied, locals(), sharing=self.sharing)
        return UT3TangentSupercores(p.frame, sharing_module.ufv_share_tucker_coordinates(
            gauged(v, masks).coordinates, p.shape, _over_stack(v, masks), self._companion(p, masks, shared_data)))


def _tied_t3(geometry, x, masks):
    """``x`` with the Tucker factors of each group set to their mean, and its masks."""
    masks = _given_of_t3(x, masks)
    geometry._groups(x.shape, masks.tucker_edge_mask)
    return UT3Supercores(*sharing_module.ut3_tie_tucker_factors(x.supercores, x.shape, masks.data, geometry.sharing), x.shape), masks


# --------------------------------------------------------------------------------------------------
# The core space
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class UT3CorewiseGeometry(_Sharing):
    """The flat geometry of the core space: a point is the supercores of a T3, a vector a direction in which they move, the metric is the dot of the entries in use, and the
    retraction is the sum. The instance is ``ut3.COREWISE``; ``ut3.shared(ut3.COREWISE, sharing)`` has tied Tucker factors.

    The masks stay those of the point throughout. Its members are called as those of :py:class:`UT3ManifoldGeometry` are, with the masks also where the numbers do not depend on
    them, so that one loop serves both.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> y, y_masks = ut3.COREWISE.retract(x, v, masks)
    >>> print(np.allclose(y.tt_supercore, x.tt_supercore + v.coordinates[1]), y_masks == masks)
    True True
    """
    sharing: Optional[Tuple] = None  # a hashable group label per mode; None: no tied factors

    def __repr__(self) -> str:
        return 'ut3.COREWISE' if self.sharing is None else 'ut3.shared(ut3.COREWISE, %r)' % (self.sharing,)

    def base_point(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],  # x's; required; None: every slot is in use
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
        """``x`` itself, and its masks: the core space puts no frame at it. Shared, ``x`` with its factors tied by the mean over each group."""
        match_types(UT3CorewiseGeometry.base_point, locals())
        return (x, _given_of_t3(x, masks)) if self.sharing is None else _tied_t3(self, x, masks)

    def riesz(
            self,
            g: Annotated[
                UT3CorewiseCotangentSupercores,
                Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
    ) -> Annotated[
        UT3CorewiseTangentSupercores,
        Spec(properties='tied if sharing'),
        Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',          value='(N[0],...,N[d-1])')
    ]:
        """The vector that represents the covector ``g``: ``inner(riesz(g), v) = pair(g, v)`` for every ``v``. It has the same arrays. Shared, their mean over each group,
        which represents ``g`` on the tied vectors."""
        match_types(UT3CorewiseGeometry.riesz, locals())
        return UT3CorewiseTangentSupercores(self._tied_coordinates(g, masks), g.shape)

    def _tied_coordinates(self, v, masks):
        """The coordinates of ``v``, shared their mean over each group."""
        if self.sharing is None:
            return v.coordinates
        over = _masks_over_the_stack(v, masks)
        return sharing_module.ufv_share_tucker_coordinates_corewise(v.coordinates, v.shape, over, self._groups(v.shape, over[0]))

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
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The dot of two vectors, over the entries in use: :py:func:`~t3toolbox.uniform.coordinate_dot`."""
        match_types(UT3CorewiseGeometry.inner, locals())
        if self.sharing is not None:
            self._groups(v.shape, _masks_over_the_stack(v, masks)[0])
        return coordinate_dot(u, v, masks)

    def norm(
            self,
            v: Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of a vector, over the entries in use: :py:func:`~t3toolbox.uniform.coordinate_norm`."""
        match_types(UT3CorewiseGeometry.norm, locals())
        if self.sharing is not None:
            self._groups(v.shape, _masks_over_the_stack(v, masks)[0])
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
            masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use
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
            Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn'),
            Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')
        ],
    ]:
        """The point with the supercores ``x + v``, and its masks: those of ``x``, over the stack ``K``."""
        match_types(UT3CorewiseGeometry.retract, locals())
        safety.check_numerical_properties(UT3CorewiseGeometry.retract, locals(), sharing=self.sharing)
        K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
        y = UT3Supercores(*ut3_operations.ut3_corewise_add(x.supercores, v.coordinates), x.shape)
        y_masks = UT3Masks(*ut3_masking.ut3_corewise_add_masks(_given_of_t3(x, masks).data, K))
        return (y, y_masks) if self.sharing is None else _tied_t3(self, y, y_masks)

    def randn(
            self,
            x:      UT3Supercores,
            masks:  Union[UT3Masks, None],                          # x's; required; None: every slot is in use
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),
    ) -> Annotated[UT3CorewiseTangentSupercores, Spec(properties='tied if sharing')]:
        """A standard Gaussian vector of the core space at ``x``, or a stack ``K`` of them, from numpy's global state. Shared, of the tied vectors."""
        match_types(UT3CorewiseGeometry.randn, locals())
        noise = tuple(common.randn(*(A.shape[:1] + tuple(stack) + A.shape[1:]), use_jax=x.contains_jax) for A in x.supercores)
        v = UT3CorewiseTangentSupercores(noise, x.shape)
        return UT3CorewiseTangentSupercores(self._tied_coordinates(v, masks), x.shape)


MANIFOLD = UT3ManifoldGeometry()    # the manifold of fixed ranks
COREWISE = UT3CorewiseGeometry()    # the core space


def shared(
        geometry:  Union[UT3ManifoldGeometry, UT3CorewiseGeometry],  # ut3.MANIFOLD or ut3.COREWISE
        sharing:   Annotated[Sequence, Spec(len='d')],               # a hashable group label per mode, in order
) -> Union[UT3SharedManifoldGeometry, UT3CorewiseGeometry]:
    """The geometry with the Tucker factors tied within each group of modes."""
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
