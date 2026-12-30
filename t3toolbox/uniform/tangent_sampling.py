# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Sampling the tensor of a uniform tangent vector, and the transposes, which give covectors: the derivatives that a least-squares fit on the manifold is
made of. The public names are in :py:mod:`t3toolbox.uniform`.

``S`` below is one of the sampling functions ``entries``, ``apply``, ``probe``. It is linear in the tensor, so its derivative ``J`` along a tangent
vector ``v`` is ``S`` of the tensor of ``v``:

=========================  ==============================  ===============================================
function                   computes                        from
=========================  ==============================  ===============================================
``tangent_S``              ``J v``                         a vector ``v``, its frame in it
``tangent_S_transpose``    ``J^T c``, a covector           a frame, and ``c`` of the form of a value of ``S``
=========================  ==============================  ===============================================

For ``f(x) = 1/2 <M r, r>``, with ``r = S(x) - y`` and a weight ``M`` for each sample, the derivative is ``J^T M r`` and the Gauss-Newton product
``J^T M J v``. ``ut3.MANIFOLD.riesz`` makes vectors of these covectors: the Riemannian gradient, and the product that conjugate gradients iterate
with. The exact Riemannian Hessian has further terms (:doc:`/fitting_and_optimization`).

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
>>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)       # 20 samples
>>> M, r = np.random.rand(20), ut3.apply(x, ww, x_masks) - y
>>> gradient = ut3.MANIFOLD.riesz(ut3.tangent_apply_transpose(p.frame, ww, M * r, masks), masks)
>>> def gauss_newton(v):
...     Jv = ut3.tangent_apply(v, ww, masks)
...     return ut3.MANIFOLD.riesz(ut3.tangent_apply_transpose(p.frame, ww, M * Jv, masks), masks)

Against differences of ``f`` along the retraction, and the quadratic form ``<M J v, J v>``:

>>> v = ut3.MANIFOLD.randn(p.frame, masks)
>>> def f(s):
...     z, z_masks = ut3.MANIFOLD.retract(p, s * v, masks)
...     return 0.5 * np.sum(M * (ut3.apply(z, ww, z_masks) - y) ** 2)
>>> print(np.isclose(ut3.MANIFOLD.inner(gradient, v, masks), (f(1e-4) - f(-1e-4)) / 2e-4))
True
>>> print(np.isclose(ut3.MANIFOLD.inner(gauss_newton(v), v, masks), np.sum(M * ut3.tangent_apply(v, ww, masks) ** 2)))
True

The derivatives in the cores of a T3 are in :py:mod:`t3toolbox.uniform.corewise_vectors`.
"""
from typing import Annotated, Literal, Tuple, Union

import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform.packed_vectors import PackedVectors, _NO_OPEN_RIGHT_LEG
from t3toolbox.uniform.tangent_vectors import UT3CotangentSupercores, UT3FrameMasks, UT3FrameSupercores, UT3TangentSupercores, _given, _masked
from t3toolbox.uniform.tucker_tensor_train import _notes

__all__ = [
    'tangent_entries', 'tangent_apply', 'tangent_probe', 'tangent_entries_transpose', 'tangent_apply_transpose',
    'tangent_probe_transpose',
]


def tangent_entries(
        v: UT3TangentSupercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """Entries of the tensor of the tangent vector ``v``, which are the derivative of :py:func:`~t3toolbox.uniform.tucker_tensor_train.entries` along ``v``.
    The dense tensor is not formed.

    ``index`` as in ``entries``, the other arguments as in :py:func:`tangent_apply`. The transpose: :py:func:`tangent_entries_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))                # three entries
    >>> print(np.allclose(ut3.tangent_entries(v, np.stack(idx), masks), ut3.tangent_to_dense(v, masks)[idx]))
    True
    """
    match_types(tangent_entries, locals(), notes=_notes(v, (), index=index))
    frame, coordinates = _masked(v, masks)
    z = utv_sampling.utv_entries(
        frame, coordinates, uniform_index(index, v.shape, 'tangent_entries'),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def tangent_apply(
        v: UT3TangentSupercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | W+C+(rL,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | W+C+(rR,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')]:
    """The tensor of the tangent vector ``v`` contracted with a vector in every mode, which is the derivative of
    :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply` along ``v``. The dense tensor is not formed.

    - ``masks`` are the frame's.
    - ``ww``, ``order`` and ``compiled`` are as in ``apply``. A stack ``K`` of vectors ``v`` at a frame gives a value for each, after the samples.
    - The legs are those of the frame, and are closed with what closes the point. Where the rest of the network moves with ``v`` too, what it sends is a
      :py:class:`~t3toolbox.backend.sampling.sampling_variables.BoundaryMessage`, whose ``plain`` and ``dot`` parts are read (:doc:`/boundary_legs`).
      The two are in different bases: at the left leg ``plain`` is ``rL`` wide and ``dot`` is ``rR`` wide, at the right leg the other way round.

    The transpose: :py:func:`tangent_apply_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, (3,))                               # three vectors at one frame
    >>> ww = [np.random.randn(20, N) for N in p.frame.shape]                       # 20 samples
    >>> z = ut3.tangent_apply(v, ut3.PackedVectors.pack(ww), masks)
    >>> print(z.shape, np.allclose(z, np.einsum('kabc,wa,wb,wc->wk', ut3.tangent_to_dense(v, masks), *ww)))
    (20, 3) True
    """
    s = match_types(tangent_apply, locals(), given={'F': packing._box(order, 'tangent_apply')}, notes=_notes(v, order, ww=ww))
    packing._require_jet_slots(s['F_in'], 'ww', 'tangent_apply')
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
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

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
    """The tensor of the tangent vector ``v`` contracted with a vector in every mode but one, for each mode, which is the derivative of
    :py:func:`~t3toolbox.uniform.tucker_tensor_train.probe` along ``v``. The dense tensor is not formed.

    The result is a ``PackedVectors``, as from ``probe``. The arguments are as in :py:func:`tangent_apply`, but the right leg may not be open. The
    transpose: :py:func:`tangent_probe_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> ww = [np.random.randn(N) for N in v.shape]
    >>> z = ut3.tangent_probe(v, ut3.PackedVectors.pack(ww), masks).unpack()       # three vectors, of sizes 10, 11, 12
    >>> print(np.allclose(z[1], np.einsum('ijk,i,k->j', ut3.tangent_to_dense(v, masks), ww[0], ww[2])))
    True
    """
    s = match_types(tangent_probe, locals(), given={'F': packing._box(order, 'tangent_probe')}, notes={**_notes(v, order, ww=ww), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'tangent_probe')
    frame, coordinates = _masked(v, masks)
    z = utv_sampling.utv_probe(
        frame, coordinates, ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, v.shape)


def tangent_entries_transpose(
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(rL,) if left_open]+[(rR,) if right_open]')],
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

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
    """The transpose of :py:func:`tangent_entries`: the covector ``J^T c`` at ``frame`` with ``<J^T c, v> = <c, J v>`` for every tangent vector ``v``, where
    ``J v`` is ``tangent_entries(v, index, masks)``. At ``c = entries(x) - y`` it is the derivative of the misfit ``1/2 ||entries(x) - y||^2`` at ``x``.

    ``index`` as in :py:func:`~t3toolbox.uniform.tucker_tensor_train.entries`; ``c``, ``sum_over_samples`` and the other arguments as in
    :py:func:`tangent_apply_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> index = np.stack([np.random.randint(N, size=20) for N in p.frame.shape])   # 20 random entries
    >>> c, v = np.random.randn(20), ut3.MANIFOLD.randn(p.frame, masks)
    >>> g = ut3.tangent_entries_transpose(p.frame, index, c, masks)
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), np.sum(c * ut3.tangent_entries(v, index, masks))))
    True
    """
    match_types(tangent_entries_transpose, locals(), notes=_notes(frame, (), index=index, c_array=c))
    coordinates = utv_sampling.utv_entries_transpose(
        ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), uniform_index(index, frame.shape, 'tangent_entries_transpose'), c,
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
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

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
    """The transpose of :py:func:`tangent_apply`: the covector ``J^T c`` at ``frame`` with ``<J^T c, v> = <c, J v>`` for every tangent vector ``v``, where
    ``J v`` is ``tangent_apply(v, ww, masks)``. At ``c = apply(x) - y`` it is the derivative of the misfit ``1/2 ||apply(x) - y||^2`` at ``x``, and
    ``ut3.MANIFOLD.riesz`` of it the Riemannian gradient.

    - ``frame`` is a frame at the point, ``p.frame``, and ``masks`` are the frame's, not those of ``x``.
    - ``c`` has the form of a value of ``tangent_apply``. A stack ``K`` in it, after the samples, gives a covector for each element.
    - ``sum_over_samples``: the default is the sum above, over all samples. ``False`` gives the covector of each sample, the sample stack in front.
    - ``ww``, ``order``, ``compiled`` and the closing of the legs are as in ``tangent_apply``. A leg that is open is an axis of ``c``, and is contracted.
      Of a ``BoundaryMessage`` only the ``plain`` part is read.

    The coordinates of the result hold arbitrary numbers at the slots that are not real: a norm of the raw arrays counts them, the functions that take
    the masks do not. For raw arrays without them, take ``ut3.MANIFOLD.riesz``, then
    :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_apply_masks`. The derivative in the cores is
    :py:func:`~t3toolbox.uniform.corewise_vectors.apply_corewise_transpose`; :doc:`/transposes` compares the two.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> ww, c = ut3.PackedVectors.pack([np.random.randn(20, N) for N in p.frame.shape]), np.random.randn(20)
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, c, masks)
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), np.sum(c * ut3.tangent_apply(v, ww, masks))))
    True
    >>> print(ut3.tangent_apply_transpose(p.frame, ww, c, masks, sum_over_samples=False).stack_shape)          # one for each sample
    (20,)
    """
    s = match_types(tangent_apply_transpose, locals(), given={'F': packing._box(order, 'tangent_apply_transpose')}, notes=_notes(frame, order, ww=ww, c_array=c))
    packing._require_jet_slots(s['F_in'], 'ww', 'tangent_apply_transpose')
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
        masks: Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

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
    """The transpose of :py:func:`tangent_probe`: the covector ``J^T c`` at ``frame`` with ``<J^T c, v> = <c, J v>`` for every tangent vector ``v``, where
    ``J v`` is ``tangent_probe(v, ww, masks)`` and ``<., .>`` sums over the modes too. At ``c = probe(x) - y`` it is the derivative of the misfit
    ``1/2 ||probe(x) - y||^2`` at ``x``.

    ``c`` is a ``PackedVectors``, of the form of a value of ``tangent_probe``. It has the type of ``ww``, and often its shape, so the two are easily
    exchanged: the sample comes first. The other arguments are as in :py:func:`tangent_apply_transpose`, but the right leg may not be open, and of a
    ``BoundaryMessage`` the ``plain`` and ``tilde`` parts are read.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(20, N) for N in p.frame.shape])
    >>> c = [np.random.randn(20, N) for N in p.frame.shape]
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> g = ut3.tangent_probe_transpose(p.frame, ww, ut3.PackedVectors.pack(c), masks)
    >>> Jv = ut3.tangent_probe(v, ww, masks).unpack()
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), sum(np.sum(c_i * z_i) for c_i, z_i in zip(c, Jv))))
    True
    """
    s = match_types(tangent_probe_transpose, locals(), given={'F': packing._box(order, 'tangent_probe_transpose')}, notes={**_notes(frame, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'tangent_probe_transpose')
    coordinates = utv_sampling.utv_probe_transpose(
        ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), ww.array, c.array,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CotangentSupercores(frame, coordinates)
