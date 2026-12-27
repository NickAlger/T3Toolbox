# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Sampling the tensor of a uniform tangent vector, and the transposes, which give covectors. The public names are in :py:mod:`t3toolbox.uniform`."""
from typing import Annotated, Literal, Tuple, Union

import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform_tucker_tensor_train import PackedVectors, _NO_OPEN_RIGHT_LEG, _sample_notes
from t3toolbox.uniform.tangent_vectors import UT3CotangentSupercores, UT3FrameMasks, UT3FrameSupercores, UT3TangentSupercores, _given, _masked

__all__ = [
    'tangent_entries', 'tangent_apply', 'tangent_probe', 'tangent_entries_transpose', 'tangent_apply_transpose',
    'tangent_probe_transpose',
]


def tangent_entries(
        v: UT3TangentSupercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """Entries of the vector's tensor, at the multi-indices ``index[:, w]``, as :py:func:`~t3toolbox.uniform.entries` gives those of a T3. The dense tensor is not
    formed. The transpose: :py:func:`tangent_entries_transpose`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))
    >>> print(np.allclose(ut3.tangent_entries(v, np.stack(idx), masks), ut3.tangent_to_dense(v, masks)[idx]))
    True
    """
    match_types(tangent_entries, locals(), notes=_sample_notes(v.shape, v.frame.N, (), index=index))
    frame, coordinates = _masked(v, masks)
    z = utv_sampling.utv_entries(
        frame, coordinates, uniform_index(index, v.shape),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def tangent_apply(
        v: UT3TangentSupercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """The vector's tensor contracted with a vector in every mode, as :py:func:`~t3toolbox.uniform.apply` for a T3. The transpose:
    :py:func:`tangent_apply_transpose`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> ww = [np.random.randn(N) for N in v.shape]
    >>> print(np.allclose(ut3.tangent_apply(v, ut3.PackedVectors.pack(ww), masks), np.einsum('ijk,i,j,k->', ut3.tangent_to_dense(v, masks), *ww)))
    True
    """
    match_types(tangent_apply, locals(), given={'F': packing._box(order, 'ut3.tangent_apply')}, notes=_sample_notes(v.shape, v.frame.N, order, ww=ww))
    frame, coordinates = _masked(v, masks)
    z = utv_sampling.utv_apply(
        frame, coordinates, ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def tangent_probe(
        v: UT3TangentSupercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    PackedVectors,
    Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+K+C+[(rL,) if left_open]+(N,)', real='(N[i],)'),
    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
]:
    """The vector's tensor contracted with a vector in every mode but one, for each mode, as :py:func:`~t3toolbox.uniform.probe` for a T3. The right leg may not
    be open, since a ``PackedVectors`` has the mode last. The transpose: :py:func:`tangent_probe_transpose`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> ww = [np.random.randn(N) for N in v.shape]
    >>> z = ut3.tangent_probe(v, ut3.PackedVectors.pack(ww), masks).unpack()
    >>> print(np.allclose(z[0], np.einsum('ijk,j,k->i', ut3.tangent_to_dense(v, masks), ww[1], ww[2])))
    True
    """
    match_types(tangent_probe, locals(), given={'F': packing._box(order, 'ut3.tangent_probe')}, notes={**_sample_notes(v.shape, v.frame.N, order, ww=ww), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    frame, coordinates = _masked(v, masks)
    z = utv_sampling.utv_probe(
        frame, coordinates, ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, v.shape)


def tangent_entries_transpose(
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')],
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        sum_over_samples: bool = True,  # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CotangentSupercores,
    Spec(frame='F'),
    Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
    Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
    Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
    Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
    Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
    Spec(name='coordinates.V',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
    Spec(name='coordinates.H',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
]:
    """The transpose of :py:func:`tangent_entries`: the covector at ``frame`` whose value at a vector ``v`` is ``<c, tangent_entries(v, index, masks)>``, summed over the samples, or one for each sample. A leg
    that is open in ``c`` is contracted."""
    match_types(tangent_entries_transpose, locals(), notes=_sample_notes(frame.shape, frame.N, (), index=index, c_array=c))
    coordinates = utv_sampling.utv_entries_transpose(
        ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), uniform_index(index, frame.shape), c,
        sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CotangentSupercores(frame, coordinates)


def tangent_apply_transpose(
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')],
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CotangentSupercores,
    Spec(frame='F'),
    Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
    Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
    Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
    Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
    Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
    Spec(name='coordinates.V',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
    Spec(name='coordinates.H',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
]:
    """The transpose of :py:func:`tangent_apply`: the covector at ``frame`` whose value at a vector ``v`` is ``<c, tangent_apply(v, ww, masks)>``, summed over the samples, or one for each sample. A leg
    that is open in ``c`` is contracted.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in v.shape])
    >>> c = np.random.randn(4)
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, c, masks)
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), c @ ut3.tangent_apply(v, ww, masks)))
    True
    """
    match_types(tangent_apply_transpose, locals(), given={'F': packing._box(order, 'ut3.tangent_apply_transpose')}, notes=_sample_notes(frame.shape, frame.N, order, ww=ww, c_array=c))
    coordinates = utv_sampling.utv_apply_transpose(
        ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), ww.array, c,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CotangentSupercores(frame, coordinates)


def tangent_probe_transpose(
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[
            PackedVectors,
            Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+K+C+[(rL,) if left_open]+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CotangentSupercores,
    Spec(frame='F'),
    Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
    Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
    Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
    Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
    Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
    Spec(name='coordinates.V',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
    Spec(name='coordinates.H',               space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
]:
    """The transpose of :py:func:`tangent_probe`: the covector at ``frame`` whose value at a vector ``v`` is ``<c, tangent_probe(v, ww, masks)>``, summed over the samples, or one for each sample. A leg
    that is open in ``c`` is contracted."""
    match_types(tangent_probe_transpose, locals(), given={'F': packing._box(order, 'ut3.tangent_probe_transpose')}, notes={**_sample_notes(frame.shape, frame.N, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    coordinates = utv_sampling.utv_probe_transpose(
        ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), ww.array, c.array,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CotangentSupercores(frame, coordinates)
