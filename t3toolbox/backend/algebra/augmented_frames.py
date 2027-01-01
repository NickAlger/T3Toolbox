# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames of larger ranks that contain a given one, on ragged frame data.

- :py:func:`fv_empty_frame`: the frame with no vectors, at the zero tensor.
- :py:func:`fv_augment_frame`: a frame with random new vectors beside the old ones.
- :py:func:`fv_augmented_centers`: the centers of the old point at such a frame.
- :py:func:`fv_align_frame`: a frame with its new vectors turned towards a hint, such as the gradient of a misfit. :py:func:`fv_oversample_ranks` gives the ranks to start from.
- :py:func:`fv_aligned_augmented_frame`: all of it in one call.

The guide is :doc:`/aligned_augmented_frame`.

The hint is a covector, given by its values on the vectors of a frame. The alignment is a fixed-point iteration whose step is ``_align_step``. It has two passes over the chain:
``_far_sides`` finds what the hint says on the far side of every edge, and ``_align_core`` the new vectors of a core. Each has one body for an edge out of a core, which serves the
other edges with the legs of the cores exchanged.
"""
from typing import Annotated, Any, Callable, Collection, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED, fv_orthonormalized
from t3toolbox.backend.base.contractions import contract
from t3toolbox.backend.base.common import NDArray, get_backend, jax_or_warn, jitted, tree_contains_jax, tree_to_jax, tree_to_numpy
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ALIGN_OVERSAMPLING',
    'ALIGN_OVERSAMPLED_PASSES',
    'ALIGN_MAX_PASSES',
    'ALIGN_TOL',
    'fv_empty_frame',
    'fv_augment_frame',
    'fv_augmented_centers',
    'fv_oversample_ranks',
    'fv_align_frame',
    'fv_aligned_augmented_frame',
]

ALIGN_OVERSAMPLING = 5              # the defaults of the alignment, named once
ALIGN_OVERSAMPLED_PASSES = 8
ALIGN_MAX_PASSES = 9
ALIGN_TOL = 0.05


def fv_empty_frame(
        shape:            Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        left_leg_size:    int = 1,  # rL[0]
        right_leg_size:   int = 1,  # rR[d]
        stack_shape:      Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:          bool = False,
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(0, N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL[i], 0, rR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL[i], 0, rL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR[i], 0, rR[i+1])')],
    ],
    Spec(properties='orthonormal frame')
]:  # rL = (left_leg_size, 0, ..., 0) and rR = (0, ..., 0, right_leg_size)
    """The frame with no vectors, at the zero tensor."""
    s = match_types(fv_empty_frame, locals())
    xnp, _, _ = get_backend(False, use_jax)
    d, N, C = s['d'], s['N'], s['C']
    rL = (left_leg_size,) + (0,) * d
    rR = (0,) * d + (right_leg_size,)

    down  = tuple(xnp.zeros(C + (0, N[i]))           for i in range(d))
    up    = tuple(xnp.zeros(C + (rL[i], 0, rR[i+1])) for i in range(d))
    left  = tuple(xnp.zeros(C + (rL[i], 0, rL[i+1])) for i in range(d))
    right = tuple(xnp.zeros(C + (rR[i], 0, rR[i+1])) for i in range(d))
    return down, up, left, right


def fv_augmented_centers(
        old_centers: Optional[Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(old_nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(old_rL[i], old_nD[i], old_rR[i+1])')],
        ]],
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
]:
    """The centers of the old point at an augmented frame: the old centers in the leading slots, zeros elsewhere.

    ``frame`` is any frame with the old frame in the leading slots of every store and the old point's coordinates
    zero on the new slots: :py:func:`fv_augment_frame` and :py:func:`fv_aligned_augmented_frame` give one. The old point is then the point of ``(frame, fv_augmented_centers(old_centers, frame))``. With
    ``old_centers=None`` the point is the zero tensor and the centers are zeros. In the frame's array type and dtype.
    The old centers have the frame's stack and mode sizes, and no rank wider than the frame's (``ValueError``
    otherwise).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.augmented_frames as augmented_frames
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> import t3toolbox.backend.algebra.t3_conversions as t3c
    >>> np.random.seed(0)
    >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
    >>> old_frame, old_centers = fvc.t3_orthogonal_representations(x_old.data)
    >>> frame = augmented_frames.fv_augment_frame(old_frame, *ranks.compute_orthogonal_representation_ranks((5, 6, 7), (3, 4, 3), (1, 3, 3, 1)))[0]
    >>> centers = augmented_frames.fv_augmented_centers(old_centers, frame)
    >>> bool(np.allclose(t3c.t3_to_dense(fvo.fv_point_cores(frame, centers)), x_old.to_dense()))
    True
    """
    s = match_types(fv_augmented_centers, locals())
    d = s['d']
    if old_centers is not None:
        for family, sites in (('nU', range(d)), ('rL', range(d)), ('nD', range(d)), ('rR', range(1, d + 1))):
            for i in sites:
                if s['old_' + family][i] > s[family][i]:
                    raise ValueError("fv_augmented_centers: old_centers has old_%s[%d] = %d, wider than the frame's %s[%d] "
                                     "= %d. An augmented frame holds the old one, so each of its widths is at least the old "
                                     "centers'." % (family, i, s['old_' + family][i], family, i, s[family][i]))
    xnp, _, _ = get_backend(False, tree_contains_jax(frame))
    dtype = frame[0][0].dtype
    stack = s['C']
    tucker_shapes, tt_shapes = fv_operations.fv_coordinate_shapes(frame)
    if old_centers is None:
        return (tuple(xnp.zeros(stack + shape, dtype=dtype) for shape in tucker_shapes),
                tuple(xnp.zeros(stack + shape, dtype=dtype) for shape in tt_shapes))

    def padded(core, shape):  # the old core in the leading slots
        added = [new - old for new, old in zip(stack + shape, core.shape)]
        return xnp.asarray(linalg.pad_or_truncate(core, [(0, n) for n in added]), dtype=dtype)

    Vc, Hc = old_centers
    return tuple(map(padded, Vc, tucker_shapes)), tuple(map(padded, Hc, tt_shapes))


def _haar_pad(
        A:     Annotated[NDArray, Spec(shape='stack+(m, k0)')],  # limitation: its columns are orthonormal, which is not checked
        k:     int,                                              # the number of columns of the result, k0 <= k <= m
        seed:  Union[int, Sequence[int]],
) -> Annotated[NDArray, Spec(shape='stack+(m, k)')]:  # orthonormal columns, the first k0 of them A
    """``A`` with random columns added, uniformly distributed among those that keep the columns orthonormal (Haar).

    The new columns depend on ``A`` only through its span. With one seed, adding columns in two steps gives what adding them in one does. Each element of the
    stack has random columns of its own."""
    s = match_types(_haar_pad, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax(A))
    stack, m, k0 = s['stack'], s['m'], s['k0']

    gaussian = np.random.RandomState(seed).standard_normal((k,) + stack + (m,))    # column j has row j of the stream, whatever k and k0 are
    directions = xnp.asarray(np.moveaxis(gaussian[k0:], 0, -1), dtype=A.dtype)
    return xnp.concatenate([A, linalg.pinned_completion(A, directions, k - k0)], axis=-1)


# ---- Cores and their legs: left, middle, right. A Tucker core D is taken as a core with a left leg of size 1, D[..., None, :, :], its vectors on the middle leg.

_AXIS = {'left': -3, 'middle': -2, 'right': -1}


def _matricize(
        core:  Annotated[NDArray, Spec(shape='C+(a, n, b)')],
        leg:   str,
) -> Annotated[NDArray, Spec(shape='C+(m, k)')]:  # k the size of the leg, m the product of the other two
    """The matricization of a core at a leg, transposed: its slices along the leg are the columns (in Kolda and Bader 2009 they are the rows). For a factorization;
    a contraction does not need it."""
    xnp, _, _ = get_backend(False, tree_contains_jax(core))
    slices = xnp.moveaxis(core, _AXIS[leg], -1)
    return slices.reshape(slices.shape[:-3] + (slices.shape[-3] * slices.shape[-2], slices.shape[-1]))


def _unmatricize(
        Q:      Annotated[NDArray, Spec(shape='C+(m, k)')],
        shape:  Tuple[int, int, int],  # of the core; its entry at the leg is not read
        leg:    str,
) -> NDArray:  # C+(a, n, b), k at the leg
    """The core with this matricization: the inverse of :py:func:`_matricize`."""
    xnp, _, _ = get_backend(False, tree_contains_jax(Q))
    others = tuple(np.delete(shape, _AXIS[leg]).tolist())
    return xnp.moveaxis(Q.reshape(Q.shape[:-2] + others + Q.shape[-1:]), -1, _AXIS[leg])


def _padded(
        core:   Annotated[NDArray, Spec(shape='C+(a, n, b)')],
        shape:  Tuple[int, int, int],  # each size at least that of the core; the entry at the leg is not read
        leg:    str,
) -> NDArray:  # of the new shape, but at the leg, where it has the size of the core
    """The slices of a core along a leg, padded with zeros."""
    xnp, _, _ = get_backend(False, tree_contains_jax(core))
    added = [new - old for old, new in zip(core.shape[-3:], shape)]
    added[_AXIS[leg]] = 0
    return xnp.pad(core, [(0, 0)] * (core.ndim - 3) + [(0, n) for n in added])


def _grown(
        core:   Annotated[NDArray, Spec(shape='C+(a, n, b)')],  # its slices along the leg are orthonormal
        shape:  Tuple[int, int, int],                           # each size at least that of the core
        leg:    str,
        seed:   Union[int, Sequence[int]],
) -> NDArray:  # of the new shape; its slices along the leg are orthonormal
    """The core in the leading slots of a larger one: its slices along the leg padded with zeros, then random slices (:py:func:`_haar_pad`)."""
    longer = _matricize(_padded(core, shape, leg), leg)
    return _unmatricize(_haar_pad(longer, shape[_AXIS[leg]], seed), shape, leg)


_TOO_LOW = 'The new frame contains the old one. The frame of a point with more rank than its tensor needs can be made smaller first, by t3svd of the point.'


def fv_augment_frame(
        old_frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(old_nD[i], N[i])', tied_by='g')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(old_rL[i], old_nU[i], old_rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(old_rL[i], old_nD[i], old_rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(old_rR[i], old_nD[i], old_rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],
        down_ranks:   Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])', bounds='nD >= old_nD', tied_by='g')],
        up_ranks:     Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])', bounds='nU >= old_nU')],
        left_ranks:   Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])',   bounds='rL >= old_rL')],
        right_ranks:  Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])',   bounds='rR >= old_rR')],
        sharing:      Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,  # a group label per mode
        seed:         int = ZERO_FRAME_SEED,
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])', tied_by='g')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],  # (mD, mU, qL, qR) = compute_orthonormal_frame_ranks(N, nD, nU, rL, rR)
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(old_rL[0], qL[0])')],
        Annotated[NDArray, Spec(name='X_R', shape='C+(old_rR[0], qR[0])')],
    ],  # the left messages:  a tangent's old left environment (a, a') is (a X_L, a' X_R) for the new frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(qL[d], old_rL[d])')],
        Annotated[NDArray, Spec(name='Y_R', shape='C+(qR[d], old_rR[d])')],
    ],  # the right messages: its old right environment (b', b) is (Y_L b', Y_R b)
]:
    """An orthonormal frame of larger ranks that contains the old one, and the messages that connect it to the old environment.

    Each core keeps its old vectors, padded with zeros, and gains random ones. With its vectors as the columns, a core is the matrix::

                          old        new
                      +-----------+-------+
        old rows      | old core  |       |
                      +-----------+   P   |
        new rows      |     0     |       |
                      +-----------+-------+

    The vectors of ``D[i]`` are its rows, and those of ``U[i]``, ``L[i]``, ``R[i]`` the slices along the middle, right and left leg.
    ``P`` has orthonormal columns, orthogonal to the old ones, and is otherwise uniformly random (Haar).

    So every tangent at the old frame is a tangent at the new one, its coordinates padded with zeros. If boundary legs grow, its environment has to
    fit the new legs. That is what the messages are for: closed with ``(a, a')`` on the left and ``(b', b)`` on the right, its chain
    (:doc:`/boundary_legs`, "The T3 of a tangent") satisfies::

        (a, a') old_chain (b', b)  =  (a X_L, a' X_R) new_chain (Y_L b', Y_R b)

    Each message is the identity on the old slots and zero on the new ones. How to use them, leg by leg, with an example: :py:func:`fv_aligned_augmented_frame`.

    For the ranks of the frame of a T3 with ranks ``n, r``, use :py:func:`~t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks`. To start from the zero tensor, augment :py:func:`fv_empty_frame`.

    Examples
    --------
    A tangent at the old frame, in its old environment, is the same tensor at the new frame:

    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_augmented_centers
    >>> from t3toolbox.backend.algebra.fv_operations import fv_frame_orthogonality_residual
    >>> from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
    >>> from t3toolbox.backend.algebra.tv_operations import tv_to_t3
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_augment_frame
    >>> np.random.seed(0)
    >>> old_frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (2, 3, 3, 1))).frame
    >>> v = t3m.MANIFOLD.randn(old_frame).coordinates
    >>> frame, (X_L, X_R), (Y_L, Y_R) = fv_augment_frame(old_frame.data, (3, 4, 3), (3, 4, 3), (3, 4, 4, 2), (3, 4, 4, 2))
    >>> print(X_L.shape, X_R.shape, Y_L.shape, Y_R.shape)
    (2, 3) (2, 3) (2, 1) (2, 1)
    >>> print(fv_frame_orthogonality_residual(frame) < 1e-12)
    True
    >>> w = fv_augmented_centers(v, frame)                                        # the coordinates, padded with zeros
    >>> (a, a1), (b1, b) = np.random.randn(2, 2), np.random.randn(2, 1)           # the old environment
    >>> old = t3_to_dense(tv_to_t3(old_frame.data, v), np.concatenate([a, a1]), np.concatenate([b1, b]))
    >>> new = t3_to_dense(tv_to_t3(frame, w), np.concatenate([a @ X_L, a1 @ X_R]), np.concatenate([Y_L @ b1, Y_R @ b]))
    >>> print(np.allclose(old, new))
    True
    """
    s = match_types(fv_augment_frame, locals(), notes=dict.fromkeys(('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks'), _TOO_LOW))
    xnp, _, _ = get_backend(False, tree_contains_jax(old_frame))
    d, N, C = s['d'], s['N'], s['C']
    old_down, old_up, old_left, old_right = old_frame
    mD, mU, qL, qR = ranks.compute_orthonormal_frame_ranks(N, s['nD'], s['nU'], s['rL'], s['rR'])

    # Tied factors draw the same random vectors: those of the first mode of their group.
    first = range(d) if sharing is None else [list(sharing).index(label) for label in sharing]

    down  = tuple(_grown(old_down[first[i]][..., None, :, :], (1, mD[i], N[i]), 'middle', (seed, 0, first[i]))[..., 0, :, :] for i in range(d))
    up    = tuple(_grown(old_up[i],    (qL[i], mU[i], qR[i+1]), 'middle', (seed, 1, i)) for i in range(d))
    left  = tuple(_grown(old_left[i],  (qL[i], mD[i], qL[i+1]), 'right',  (seed, 2, i)) for i in range(d))
    right = tuple(_grown(old_right[i], (qR[i], mD[i], qR[i+1]), 'left',   (seed, 3, i)) for i in range(d))

    eye = lambda m, n: xnp.broadcast_to(xnp.eye(m, n, dtype=old_down[0].dtype), C + (m, n))
    left_messages  = eye(s['old_rL'][0], qL[0]), eye(s['old_rR'][0], qR[0])
    right_messages = eye(qL[d], s['old_rL'][d]), eye(qR[d], s['old_rR'][d])
    return (down, up, left, right), left_messages, right_messages


def _beyond_step(
        s_L: Annotated[NDArray, Spec(shape='C+(c, z_L)')],                 # at the bond right of the core
        H:   Annotated[NDArray, Spec(shape='C+(k, n, b)')],                # the values of h at the core
        R:   Annotated[NDArray, Spec(shape='C+(y, n, b)')],                # the far vectors, old and new
        U:   Annotated[NDArray, Spec(shape='C+(k, u, b)')],
        L:   Annotated[NDArray, Spec(shape='C+(k, n, c)')],
        s_U: Annotated[NDArray, Spec(shape='C+(u, z_U)')],                 # at the leaf
) -> Annotated[NDArray, Spec(name='s', shape='C+(k, z)')]:                 # at the bond left of the core
    """The size of a covector ``h`` beyond the frame, at the bond left of a core, from that at the bond right of it.

    Fix a left vector ``k``. What ``h(k, .)`` has beyond the far vectors is in one of three places. They are orthogonal to each other, so ``s`` is the root of the three side by side::

        k       b           k       b           k       c
        -- H_rest --        --- U ---           --- L --- s_L -- z
            |                   |                   |
            | n                s_U                  | n
                                | z

        at this core        beyond D, at the leaf   beyond the right vectors of the next bond
    """
    H_rest = H - contract('Cky,Cynb->Cknb', contract('Cknb,Cynb->Cky', H, R), R)
    return _root(H_rest,                                                   # at this core
                 contract('Ckub,Cuz->Ckzb', U, s_U),                       # beyond D, at the leaf
                 contract('Cknc,Ccz->Cknz', L, s_L))                       # beyond the right vectors of the next bond


def _root(
        *parts: NDArray,                                                   # C+(k, m, n) each: blocks of one matrix, whose rows are k
) -> Annotated[NDArray, Spec(name='s', shape='C+(k, k)')]:                 # s s^T = the inner products of the rows
    """A small matrix with the inner products of the rows of a large one."""
    xnp, _, _ = get_backend(False, tree_contains_jax(parts))
    k = parts[0].shape[-3]
    rows = [A.reshape(A.shape[:-2] + (A.shape[-2] * A.shape[-1],)) for A in parts]
    rows.append(xnp.zeros(rows[0].shape[:-1] + (max(0, k - sum(M.shape[-1] for M in rows)),), dtype=rows[0].dtype))      # at least k columns, so that s is square
    return xnp.linalg.qr(xnp.concatenate(rows, axis=-1).swapaxes(-2, -1))[1].swapaxes(-2, -1)


def _far_sides(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])',           bounds='nD >= old_nD')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])', bounds='nU >= old_nU')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])', bounds='rL >= old_rL')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])', bounds='rR >= old_rR')],
            ],
            Spec(properties='orthonormal frame')
        ],  # the old vectors first in every core, padded with zeros, as fv_augment_frame gives it
        values: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X*', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X*', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # of the covector h on the frame: V[i][u, o] = h(U_u, e_o) and H[i][a, n, b] = h(L_a, D_n, R_b)
        ends: Tuple[
            Optional[Annotated[NDArray, Spec(name='beyond_a', shape='C+(rR[0], e_a)')]],
            Optional[Annotated[NDArray, Spec(name='beyond_b', shape='C+(rL[d], e_b)')]],
        ],  # the values h(., R_k) on an orthonormal basis of what the environment has beyond its vectors a, and h(L_k, .) beyond b. None: h has nothing there
        old_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='old_down_ranks',  value='(old_nD[0],...,old_nD[d-1])')],
            Annotated[Sequence[int], Spec(name='old_up_ranks',    value='(old_nU[0],...,old_nU[d-1])')],
            Annotated[Sequence[int], Spec(name='old_left_ranks',  value='(old_rL[0],...,old_rL[d])')],
            Annotated[Sequence[int], Spec(name='old_right_ranks', value='(old_rR[0],...,old_rR[d])')],
        ],  # how many vectors of each edge are old
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='x_D', len='d', elm_shape='C+(pD[i], pU[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='x_U', len='d', elm_shape='C+(pU[i], pD[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='x_L', len='d', elm_shape='C+(pL[i+1], pR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='x_R', len='d', elm_shape='C+(pR[i], pL[i])')],
    ],  # x[k, y] = h(k, y), for the new vectors k on this side of the edge and the new vectors y on the far side
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='s_D', len='d', elm_shape='C+(pD[i], zD[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='s_U', len='d', elm_shape='C+(pU[i], zU[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='s_L', len='d', elm_shape='C+(pL[i+1], zL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='s_R', len='d', elm_shape='C+(pR[i], zR[i])')],
    ],  # s s^T = the inner products of the h(k, .) beyond the span of all far vectors, old and new
]:  # one of each for the edge out of every core. p = the number of new vectors: pD = nD - old_nD, and so on; z <= what the far side has room for
    """What a covector ``h`` on the tangent space says at every edge of a frame. It is the first pass of an alignment step.

    Cut the network at the edge out of a core. For ``L[i]`` that is the bond to its right::

              this side         :         far side
                                :
        ... --- L[i-1] --- L[i] --- k : y --- R[i+1] --- R[i+2] --- ...
                 |          |   :              |          |
                D[i-1]     D[i] :             D[i+1]     D[i+2]

    With a new vector ``k`` of the core put in on this side, ``h(k, .)`` is a linear function of the far side. It is given by two matrices:

    - ``x[k, y] = h(k, y)`` is its values on the new vectors ``y`` of the far side.
    - ``s`` is its size beyond all vectors of the far side, old and new. Only ``s s^T`` has a meaning: the inner products of these parts of the ``h(k, .)``.

    ``x`` is read off at the core::

        x_L:  a       y        x_R:  y       b        x_D:  a       b
              --- H ---              --- H ---              --- H ---
              |   | n                    | n |              |   | k |
              --- L ---              --- R ---              --- U ---
                      k              k                          | y

    An edge has one ``x``: ``x_U[i]`` is ``x_D[i]`` transposed, and ``x_R[i+1]`` is ``x_L[i]`` transposed.

    What must hold, and is not checked: ``V`` and ``H`` are the values of one covector, as the transposes of the sampling maps return them. Then ``h(k, y)`` at a bond is the same
    number from the core on its left and from the core on its right. The coordinates of a tangent vector are not such values."""
    s = match_types(_far_sides, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, values, ends)))
    d, C, rL, rR = s['d'], s['C'], s['rL'], s['rR']
    down, up, left, right = frame
    V, H = values
    beyond_a, beyond_b = ends
    old_nD, old_nU, old_rL, old_rR = old_ranks                             # core[..., old_rL:, :, :] is its new vectors
    transpose = lambda M: M.swapaxes(-2, -1)

    # ---- x, one for each edge. Bond i is between left[i-1] and right[i].
    x_D = [contract('Cakb,Cayb->Cky', H[i][..., old_nD[i]:, :],  up[i][..., old_nU[i]:, :])    for i in range(d)]
    x_L = [contract('Cany,Cank->Cky', H[i][..., old_rR[i+1]:],   left[i][..., old_rL[i+1]:])   for i in range(d)]
    first = contract('Cynb,Cknb->Cky', H[0][..., old_rL[0]:, :, :], right[0][..., old_rR[0]:, :, :])
    x_U = [transpose(x) for x in x_D]
    x_R = [first, *(transpose(x) for x in x_L[:-1])]

    # ---- s. What h has beyond the frame comes in at the leaves and at the two ends, and is carried along the chain.
    s_U = []
    for i in range(d):
        V_new = V[i][..., old_nU[i]:, :]
        V_rest = V_new - contract('Ckn,Cno->Cko', contract('Cko,Cno->Ckn', V_new, down[i]), down[i])
        s_U.append(_root(V_rest[..., None]))

    nothing = lambda k: xnp.zeros(C + (k, 1), dtype=V[0].dtype)
    at_left_end  = nothing(rR[0] - old_rR[0]) if beyond_a is None else beyond_a[..., old_rR[0]:, :]
    at_right_end = nothing(rL[d] - old_rL[d]) if beyond_b is None else beyond_b[..., old_rL[d]:, :]

    # From right to left.
    s_L = [None] * (d + 1)                                                 # at every bond
    s_L[d] = _root(at_right_end[..., None])
    for i in reversed(range(1, d)):
        s_L[i] = _beyond_step(
            s_L = s_L[i+1],
            H   = H[i][..., old_rL[i]:, :, :],
            R   = right[i],
            U   = up[i][..., old_rL[i]:, old_nU[i]:, :],
            L   = left[i][..., old_rL[i]:, :, old_rL[i+1]:],
            s_U = s_U[i])

    # From left to right: the same, with the left and right legs exchanged.
    reverse = lambda core: core.swapaxes(-3, -1)
    s_R = [None] * (d + 1)
    s_R[0] = _root(at_left_end[..., None])
    for i in range(d - 1):
        s_R[i+1] = _beyond_step(
            s_L = s_R[i],
            H   = reverse(H[i][..., old_rR[i+1]:]),
            R   = reverse(left[i]),
            U   = reverse(up[i][..., old_nU[i]:, old_rR[i+1]:]),
            L   = reverse(right[i][..., old_rR[i]:, :, old_rR[i+1]:]),
            s_U = s_U[i])

    # Towards the leaves: the same, with the left and middle legs exchanged. The left bond comes in, in place of the leaf.
    turn = lambda core: core.swapaxes(-3, -2)
    s_D = [None] * d
    for i in range(d):
        s_D[i] = _beyond_step(
            s_L = s_L[i+1],
            H   = turn(H[i][..., old_nD[i]:, :]),
            R   = turn(up[i]),
            U   = turn(right[i][..., old_rR[i]:, old_nD[i]:, :]),
            L   = turn(left[i][..., old_nD[i]:, old_rL[i+1]:]),
            s_U = s_R[i])

    return (tuple(x_D), tuple(x_U), tuple(x_L), tuple(x_R)), (tuple(s_D), tuple(s_U), tuple(s_L[1:]), tuple(s_R[:-1]))


def _align_core(
        f_L:    Annotated[NDArray, Spec(shape='C+(p, a)')],                # the present left vectors in the new basis
        z_L:    Annotated[NDArray, Spec(shape='C+(p, c)')],                # the values h(p, c), without what the present left vectors already give
        f_D:    Annotated[NDArray, Spec(shape='C+(q, n)')],                # the same two for the down vectors
        z_D:    Annotated[NDArray, Spec(shape='C+(q, u)')],
        L:      Annotated[NDArray, Spec(shape='C+(a, n, k)')],             # the present new vectors of this core, which are replaced
        H:      Annotated[NDArray, Spec(shape='C+(a, n, y)')],             # the values of h at the core, on the new far vectors y
        U:      Annotated[NDArray, Spec(shape='C+(a, u, y)')],             # the other cores of the site
        R:      Annotated[NDArray, Spec(shape='C+(c, n, y)')],
        x:      Annotated[NDArray, Spec(shape='C+(k, y)')],                # the far side of the edge out of this core
        s:      Annotated[NDArray, Spec(shape='C+(k, z)')],
        A:      Annotated[NDArray, Spec(shape='C+(p, q, j)')],             # the old vectors of this core, in the new basis of p and q
        l:      int,                                                       # the number of vectors of the new core, old ones included: l >= j
        align:  bool,                                                      # False: the new vectors stay as near as they can to the present ones
) -> Tuple[
    Annotated[NDArray, Spec(name='L_new',    shape='C+(p, q, l)')],        # A, then the new vectors
    Annotated[NDArray, Spec(name='f_next',   shape='C+(l, m)')],           # f_L and z_L for the next core. m = j + k: the old vectors, then the present new ones
    Annotated[NDArray, Spec(name='z_next',   shape='C+(l, y)')],
    Annotated[NDArray, Spec(name='movement', shape='C')],                  # how far the vectors turned
]:
    xnp, _, _ = get_backend(False, tree_contains_jax((f_L, z_L, f_D, z_D, L, H, U, R, x, s, A)))

    # The present new vectors P, and the values W = h(p q, y), in the new basis of p and q.
    P = contract('Cank,Cpa,Cqn->Cpqk', L, f_L, f_D)
    W = (contract('Cany,Cpa,Cqn->Cpqy', H, f_L, f_D)                       # at this core
         + contract('Cauy,Cpa,Cqu->Cpqy', U, f_L, z_D)                     # beyond the present down vectors, at the leaf
         + contract('Ccny,Cpc,Cqn->Cpqy', R, z_L, f_D))                    # beyond the present left vectors, further left
    A, P, W = (M.reshape(M.shape[:-3] + (M.shape[-3] * M.shape[-2], M.shape[-1])) for M in (A, P, W))                # m = (p, q) together

    # Without the old vectors: W = (1 - A A^T) W.
    W = W - contract('Cmj,Cjy->Cmy', A, contract('Cmj,Cmy->Cjy', A, W))

    # What h says of new vectors on both sides: t = [W | P s]. Where that is zero, or is not to be used, t = P, and the present vectors stay.
    if align:
        is_zero = ~(xnp.any(W != 0, axis=(-2, -1), keepdims=True) | xnp.any(s != 0, axis=(-2, -1), keepdims=True))
        t = xnp.concatenate([W, contract('Cmk,Ckz->Cmz', P, s + is_zero * xnp.eye(s.shape[-1], dtype=s.dtype))], axis=-1)
    else:
        t = P

    # The new basis: A, then the leading left singular vectors of (1 - A A^T) t.
    Q = xnp.concatenate([A, linalg.pinned_leading_columns(A, t, l - A.shape[-1])], axis=-1)

    # For the next core: the present vectors in the new basis, f = Q^T [A | P], and what h says of the new vectors beyond the present ones, z = Q^T (W - P x).
    f = contract('Cml,Cmk->Clk', Q, xnp.concatenate([A, P], axis=-1))
    z = contract('Cml,Cmy->Cly', Q, W - contract('Cmk,Cky->Cmy', P, x))

    # How far the vectors turned: |(1 - Q Q^T) P|.
    lost = P - contract('Cml,Clk->Cmk', Q, contract('Cml,Cmk->Clk', Q, P))
    movement = xnp.sqrt(xnp.sum(lost ** 2, axis=(-2, -1)))
    return Q.reshape(f_L.shape[:-1] + (f_D.shape[-2], l)), f, z, movement


def _align_factor(
        D:      Annotated[NDArray, Spec(shape='C+(k, o)')],                # the present new vectors of the factor, which are replaced
        V:      Annotated[Sequence[NDArray], Spec(name='V', len='g')],     # C+(y, o) each: the values of h at each leaf that has the factor, on the new far vectors y
        x:      Annotated[Sequence[NDArray], Spec(name='x', len='g')],     # C+(k, y) each: the far side of the edge out of each leaf
        s:      Annotated[Sequence[NDArray], Spec(name='s', len='g')],     # C+(k, k) each
        A:      Annotated[NDArray, Spec(shape='C+(j, o)')],                # the old vectors of the factor
        l:      int,                                                       # the number of vectors of the new factor, old ones included: l >= j
        align:  bool,                                                      # False: the new vectors stay as near as they can to the present ones
) -> Tuple[
    Annotated[NDArray, Spec(name='D_new',    shape='C+(l, o)')],           # A, then the new vectors
    Annotated[NDArray, Spec(name='f_next',   shape='C+(l, m)')],           # f_D for the cores of these leaves. m = j + k: the old vectors, then the present new ones
    Annotated[Tuple[NDArray, ...], Spec(name='z_next', len='g')],          # C+(l, y) each: z_D
    Annotated[NDArray, Spec(name='movement', shape='C')],
]:
    """:py:func:`_align_core` for a Tucker factor. Nothing comes into a leaf, so ``P = D^T`` and ``W = V^T``. Tied modes have one factor, and their matrices ``t`` stand side by side."""
    match_types(_align_factor, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((D, V, x, s, A)))
    A, P = A.swapaxes(-2, -1), D.swapaxes(-2, -1)

    # Without the old vectors: W = (1 - A A^T) V^T.
    W = [V_i.swapaxes(-2, -1) for V_i in V]
    W = [W_i - contract('Cmj,Cjy->Cmy', A, contract('Cmj,Cmy->Cjy', A, W_i)) for W_i in W]

    # t = [W | P s], for one leaf after the other. Where that is zero, or is not to be used, t = P.
    if align:
        is_zero = ~xnp.any(xnp.stack([xnp.any(M != 0, axis=(-2, -1), keepdims=True) for M in (*W, *s)]), axis=0)
        stay = is_zero * xnp.eye(P.shape[-1], dtype=P.dtype)
        t = xnp.concatenate([*W, *(contract('Cmk,Ckz->Cmz', P, s_i + stay) for s_i in s)], axis=-1)
    else:
        t = P

    # The new basis: A, then the leading left singular vectors of (1 - A A^T) t.
    Q = xnp.concatenate([A, linalg.pinned_leading_columns(A, t, l - A.shape[-1])], axis=-1)

    # f = Q^T [A | P], and z = Q^T (W - P x) for each leaf.
    f = contract('Cml,Cmk->Clk', Q, xnp.concatenate([A, P], axis=-1))
    z = tuple(contract('Cml,Cmy->Cly', Q, W_i - contract('Cmk,Cky->Cmy', P, x_i)) for W_i, x_i in zip(W, x))

    # How far the vectors turned: |(1 - Q Q^T) P|.
    lost = P - contract('Cml,Clk->Cmk', Q, contract('Cml,Cmk->Clk', Q, P))
    movement = xnp.sqrt(xnp.sum(lost ** 2, axis=(-2, -1)))
    return Q.swapaxes(-2, -1), f, z, movement


def _align_step(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])',           bounds='nD >= mD', tied_by='g')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])', bounds='nU >= mU')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])', bounds='rL >= qL')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])', bounds='rR >= qR')],
            ],
            Spec(properties='orthonormal frame')
        ],  # the old vectors first in every core, padded with zeros, as fv_augment_frame gives it
        values: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X*', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X*', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # of the covector h on the frame: V[i][u, o] = h(U_u, e_o) and H[i][a, n, b] = h(L_a, D_n, R_b)
        ends: Tuple[
            Optional[Annotated[NDArray, Spec(name='beyond_a', shape='C+(rR[0], e_a)')]],
            Optional[Annotated[NDArray, Spec(name='beyond_b', shape='C+(rL[d], e_b)')]],
        ],  # the values h(., R_k) on an orthonormal basis of what the environment has beyond its vectors a, and h(L_k, .) beyond b. None: h has nothing there
        old_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='old_down_ranks',  value='(old_nD[0],...,old_nD[d-1])', tied_by='g')],
            Annotated[Sequence[int], Spec(name='old_up_ranks',    value='(old_nU[0],...,old_nU[d-1])')],
            Annotated[Sequence[int], Spec(name='old_left_ranks',  value='(old_rL[0],...,old_rL[d])')],
            Annotated[Sequence[int], Spec(name='old_right_ranks', value='(old_rR[0],...,old_rR[d])')],
        ],  # how many vectors of each edge are old
        new_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='down_ranks',  value='(mD[0],...,mD[d-1])', bounds='mD >= old_nD', tied_by='g')],
            Annotated[Sequence[int], Spec(name='up_ranks',    value='(mU[0],...,mU[d-1])', bounds='mU >= old_nU')],
            Annotated[Sequence[int], Spec(name='left_ranks',  value='(qL[0],...,qL[d])',   bounds='qL >= old_rL')],
            Annotated[Sequence[int], Spec(name='right_ranks', value='(qR[0],...,qR[d])',   bounds='qR >= old_rR')],
        ],  # of the result: ranks that an orthonormal frame can have, and those of frame on the legs left[0] and right[d]
        update:   Collection[str] = ('D', 'U', 'L', 'R'),                       # the cores that are aligned, by their letters
        sharing:  Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,  # a group label per mode
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])', tied_by='g')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],  # the old vectors are where they were
    Annotated[NDArray, Spec(name='movement', shape='C')],  # how far the new vectors turned: 0 at a fixed point
]:
    """One alignment step: the new vectors of a frame turned towards those on which a covector ``h`` is large, the old ones kept.

    Cut the network at the edge out of a core::

              this side         :         far side
                                :
        ... --- L[i-1] --- L[i] --- k : y --- R[i+1] --- R[i+2] --- ...
                 |          |   :              |          |
                D[i-1]     D[i] :             D[i+1]     D[i+2]

    ``h`` is then a matrix, of this side times the far side. The new vectors become its leading left singular vectors, after both sides are restricted:

    - to what is orthogonal to the old vectors, here and there;
    - on this side, to the product of the new vectors of the legs that come into the core;
    - on the far side, to what the tangent space of the present frame has there.

    So a core needs the new vectors of the cores before it, and what ``h`` says of the far side. The first pass finds the second (:py:func:`_far_sides`), and the second pass
    goes through the cores: the factors first, then the left cores from left to right, the right cores from right to left, and the up cores (:py:func:`_align_core`).

    The new vectors of a core that is not in ``update``, and of one on which ``h`` is zero, stay as near to the present ones as the new legs allow.

    What must hold, and is not checked: ``V`` and ``H`` are the values of one covector (:py:func:`_far_sides`)."""
    s = match_types(_align_step, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, values, ends)))
    d, C, rL, rR = s['d'], s['C'], s['rL'], s['rR']
    down, up, left, right = frame
    V, H = values
    old_nD, old_nU, old_rL, old_rR = old_ranks                             # core[..., old_rL:, :, :] is its new vectors
    mD, mU, qL, qR = new_ranks
    eye   = lambda m, n: xnp.broadcast_to(xnp.eye(m, n, dtype=V[0].dtype), C + (m, n))
    zeros = lambda m, n: xnp.zeros(C + (m, n), dtype=V[0].dtype)

    # ---- First pass: the far sides.
    (x_D, x_U, x_L, x_R), (s_D, s_U, s_L, s_R) = _far_sides(frame, values, ends, old_ranks)

    # ---- Second pass: the new vectors. First the factors; tied modes have one.
    new_down, f_D, z_D, moved_D = [None] * d, [None] * d, [None] * d, [None] * d
    groups = [(i,) for i in range(d)] if sharing is None else sharing_module.validate_sharing(sharing, s['N'])
    for group in groups:
        g = group[0]
        factor, f, z, moved = _align_factor(
            D     = down[g][..., old_nD[g]:, :],
            V     = [V[i][..., old_nU[i]:, :] for i in group],
            x     = [x_D[i]                   for i in group],
            s     = [s_D[i]                   for i in group],
            A     = down[g][..., :old_nD[g], :],
            l     = mD[g],
            align = 'D' in update)
        for i, z_i in zip(group, z):
            new_down[i], f_D[i], z_D[i], moved_D[i] = factor, f, z_i, moved

    # The left cores, from left to right. At the left end the environment stands still: its vectors stay, f = 1, and h has nothing beyond them, z = 0.
    new_left, moved_L = [None] * d, [None] * d
    f_L, z_L = [None] * (d + 1), [None] * (d + 1)                          # at every bond
    f_L[0], z_L[0] = eye(qL[0], rL[0]), zeros(qL[0], rR[0] - old_rR[0])
    for i in range(d):
        new_left[i], f_L[i+1], z_L[i+1], moved_L[i] = _align_core(
            f_L   = f_L[i],
            z_L   = z_L[i],
            f_D   = f_D[i],
            z_D   = z_D[i],
            L     = left[i][..., old_rL[i+1]:],
            H     = H[i][..., old_rR[i+1]:],
            U     = up[i][..., old_nU[i]:, old_rR[i+1]:],
            R     = right[i][..., old_rR[i]:, :, old_rR[i+1]:],
            x     = x_L[i],
            s     = s_L[i],
            A     = left[i][..., :qL[i], :mD[i], :old_rL[i+1]],
            l     = qL[i+1],
            align = 'L' in update)

    # The right cores, from right to left: the same, with the left and right legs exchanged.
    reverse = lambda core: core.swapaxes(-3, -1)
    new_right, moved_R = [None] * d, [None] * d
    f_R, z_R = [None] * (d + 1), [None] * (d + 1)
    f_R[d], z_R[d] = eye(qR[d], rR[d]), zeros(qR[d], rL[d] - old_rL[d])
    for i in reversed(range(d)):
        core, f_R[i], z_R[i], moved_R[i] = _align_core(
            f_L   = f_R[i+1],
            z_L   = z_R[i+1],
            f_D   = f_D[i],
            z_D   = z_D[i],
            L     = reverse(right[i][..., old_rR[i]:, :, :]),
            H     = reverse(H[i][..., old_rL[i]:, :, :]),
            U     = reverse(up[i][..., old_rL[i]:, old_nU[i]:, :]),
            R     = reverse(left[i][..., old_rL[i]:, :, old_rL[i+1]:]),
            x     = x_R[i],
            s     = s_R[i],
            A     = reverse(right[i][..., :old_rR[i], :mD[i], :qR[i+1]]),
            l     = qR[i],
            align = 'R' in update)
        new_right[i] = reverse(core)

    # The up cores: the same, with the middle and right legs exchanged. The right bond comes in, in place of the leaf.
    turn = lambda core: core.swapaxes(-2, -1)
    new_up, moved_U = [None] * d, [None] * d
    for i in range(d):
        core, _, _, moved_U[i] = _align_core(
            f_L   = f_L[i],
            z_L   = z_L[i],
            f_D   = f_R[i+1],
            z_D   = z_R[i+1],
            L     = turn(up[i][..., old_nU[i]:, :]),
            H     = turn(H[i][..., old_nD[i]:, :]),
            U     = turn(left[i][..., old_nD[i]:, old_rL[i+1]:]),
            R     = turn(right[i][..., old_rR[i]:, old_nD[i]:, :]),
            x     = x_U[i],
            s     = s_U[i],
            A     = turn(up[i][..., :qL[i], :old_nU[i], :qR[i+1]]),
            l     = mU[i],
            align = 'U' in update)
        new_up[i] = turn(core)

    movement = xnp.max(xnp.stack([*moved_D, *moved_U, *moved_L, *moved_R]), axis=0)
    return (tuple(new_down), tuple(new_up), tuple(new_left), tuple(new_right)), movement


def fv_oversample_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        target_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='down_ranks',  value='(nD[0],...,nD[d-1])', tied_by='g')],
            Annotated[Sequence[int], Spec(name='up_ranks',    value='(nU[0],...,nU[d-1])')],
            Annotated[Sequence[int], Spec(name='left_ranks',  value='(rL[0],...,rL[d])')],
            Annotated[Sequence[int], Spec(name='right_ranks', value='(rR[0],...,rR[d])')],
        ],  # of the frame that is wanted in the end. Lowered where no orthonormal frame has them
        oversampling:  int = ALIGN_OVERSAMPLING,                                       # the most vectors that are added at an edge
        sharing:       Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,  # a group label per mode
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='down_ranks',  value='(mD[0],...,mD[d-1])', tied_by='g')],
    Annotated[Tuple[int, ...], Spec(name='up_ranks',    value='(mU[0],...,mU[d-1])')],
    Annotated[Tuple[int, ...], Spec(name='left_ranks',  value='(qL[0],...,qL[d])')],
    Annotated[Tuple[int, ...], Spec(name='right_ranks', value='(qR[0],...,qR[d])')],
]:
    """The ranks at which an alignment runs before it cuts to the target ranks (:py:func:`fv_align_frame`): up to ``oversampling`` more at every edge.

    There are fewer more where the far side of an edge has fewer dimensions, since vectors beyond that would be arbitrary. The legs ``left[0]`` and ``right[d]``, on which the
    environment stands, keep their sizes.

    Examples
    --------
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_oversample_ranks
    >>> target = (2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)
    >>> fv_oversample_ranks((3, 10, 9), target, oversampling=2)[0]                 # the first mode has size 3, so one more vector and not two
    (3, 4, 4)
    """
    match_types(fv_oversample_ranks, locals())
    down, up, left, right = target_ranks = ranks.compute_orthonormal_frame_ranks(shape, *target_ranks)

    # The ranks of a T3 with larger ranks, made minimal.
    n = tuple(map(max, down, up))
    r = (left[0], *map(max, left[1:-1], right[1:-1]), right[-1])
    larger = ranks.compute_orthogonal_representation_ranks(shape, *ranks.oversampled_ranks(shape, n, r, oversampling, sharing))

    more = (tuple(map(max, a, b)) for a, b in zip(larger, target_ranks))
    return ranks.compute_orthonormal_frame_ranks(shape, *more)


def fv_align_frame(
        oversampled_frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])',           tied_by='g')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],  # the vectors to keep first in every core, as fv_augment_frame gives it. Its ranks are the target's and some more, which help the iteration and are cut in the end
        old_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='old_down_ranks',  value='(old_nD[0],...,old_nD[d-1])', tied_by='g')],
            Annotated[Sequence[int], Spec(name='old_up_ranks',    value='(old_nU[0],...,old_nU[d-1])')],
            Annotated[Sequence[int], Spec(name='old_left_ranks',  value='(old_rL[0],...,old_rL[d])')],
            Annotated[Sequence[int], Spec(name='old_right_ranks', value='(old_rR[0],...,old_rR[d])')],
        ],  # how many vectors of each edge are kept
        target_ranks: Tuple[
            Annotated[Sequence[int], Spec(name='down_ranks',  value='(target_nD[0],...,target_nD[d-1])', bounds='target_nD >= old_nD', tied_by='g')],
            Annotated[Sequence[int], Spec(name='up_ranks',    value='(target_nU[0],...,target_nU[d-1])', bounds='target_nU >= old_nU')],
            Annotated[Sequence[int], Spec(name='left_ranks',  value='(target_rL[0],...,target_rL[d])',   bounds='target_rL >= old_rL')],
            Annotated[Sequence[int], Spec(name='right_ranks', value='(target_rR[0],...,target_rR[d])',   bounds='target_rR >= old_rR')],
        ],  # of the result, at most those of oversampled_frame, and equal to them on the legs left[0] and right[d]. Lowered where no orthonormal frame has them
        hint:         Any,       # passed on to hint_values
        hint_values:  Callable,  # hint_values(frame, hint) -> (V, H), (beyond_a, beyond_b): the values of one fixed covector h (below)

        sharing:  Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,  # a group label per mode

        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,  # at most, before the cut
        max_passes:          int   = ALIGN_MAX_PASSES,          # at most, in all: those before the cut, the cut, and those after it
        tol:                 float = ALIGN_TOL,                 # settled: two passes in a row both move less, in every element of the stack
        use_jit:             bool  = False,                     # compile the step; the result is then on jax
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])', tied_by='g')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],  # the kept vectors are where they were. (mD, mU, qL, qR) = compute_orthonormal_frame_ranks(N, *target_ranks)
    Tuple[NDArray, ...],  # the movement of each pass, C
]:
    """An orthonormal frame whose tangent space holds much of a hint: the new vectors of a frame turned towards it, the old ones kept.

    The hint is a covector ``h``: a linear function of tensors. When a fit goes on at larger ranks it is the gradient of the misfit, and the new vectors are then
    directions in which the fit can improve. Of the frames that contain the old vectors, one is looked for on whose tangent space ``h`` is large.

    This is the last of three steps. The frame is given with its new vectors already there, filled at random, and some more than are wanted::

        oversampled_ranks         = fv_oversample_ranks(shape, target_ranks)
        oversampled_frame, _, _   = fv_augment_frame(old_frame, *oversampled_ranks)
        frame, movements          = fv_align_frame(oversampled_frame, old_ranks, target_ranks, hint, hint_values)

    :py:func:`fv_aligned_augmented_frame` does all three.

    **The hint** enters through ``hint_values`` alone, which returns the values of ``h`` on the vectors of the frame it is given. ``hint`` itself is passed on unread, so it can
    be anything that ``hint_values`` understands, but it has to stand for the same ``h`` at every frame. The values are ``h`` with the frame put into it::

        V[i][k, o] = h(U_k, e_o)                      H[i][a, n, b] = h(L_a, D_n, R_b)

        +---------- h ----------+                     +---------- h ----------+
        |           | o         |                     |           |           |
      left                    right                 left         D[i]       right
      vectors               vectors                 vectors       |        vectors
        |                       |                     |           |           |
        +--------- U[i] --------+                     | a         | n         | b
                    | k

    They are what the transposes of the sampling maps return, such as :py:func:`~t3toolbox.backend.sampling.apply.tv_apply_transpose`. The gauged coordinates of a projection are
    not these values: they lack what ``V`` has along ``D[i]``, and ``H`` along ``L[i]``. That is not noticed. The frame is then a valid one, but not the one described here.

    **The method** is a fixed-point iteration. In a pass, the new vectors of each core become the leading directions of ``h`` beside the old vectors. There are three stages:

    1. ``oversampled_passes`` passes at the ranks of ``oversampled_frame``, where more of ``h`` is seen;
    2. one pass that cuts to ``target_ranks``;
    3. passes at ``target_ranks``, until there are ``max_passes`` in all. By default there are none.

    The first and the last stage end early if two passes in a row move less than ``tol``. The iteration is slow to settle, so it is often the number of passes that ends
    them. Each pass costs one call of ``hint_values``.

    What to know of the result:

    - The kept vectors are where they were, so coordinates at the old frame only need padding (:py:func:`fv_augmented_centers`).
    - So the messages that connect the frame to an old environment do not depend on the alignment. They are those of :py:func:`fv_augment_frame` at ``target_ranks``: the identity
      on the kept vectors, and zero on the others. Those at ``oversampled_ranks`` have more zeros, as many as vectors were cut.
    - The frame holds much of ``h``, but not the most that one of its ranks can, and it depends on the frame given.
    - In a stack every element gets as many passes as the slowest one needs.

    **The environment.** The boundary legs of a frame may be joined to something that stays as it is, such as the rest of a longer chain. Then ``h`` has a leg there too, in
    the space of the environment, and the environment has vectors in it: ``a`` on the left, ``b`` on the right. They are the outermost left and right vectors in the
    diagrams above. What ``h`` has beyond them tells which new vectors are useful on the legs ``rR[0]`` and ``rL[d]``::

        beyond_a[k, e] = h(e, R_k)                    beyond_b[k, e] = h(L_k, e)

        +------- h --------+                          +-------- h -------+
        |                  |                          |                  |
        | e              right                       left                | e
                         vectors                     vectors
                           | k                        | k

    Here ``e`` runs over an orthonormal basis of what the space has orthogonal to ``a``, or to ``b``. Return ``None`` if there is nothing, as for a whole chain, whose legs
    have size 1. Then new vectors on these two legs would be arbitrary, so there should be none.

    **On jax** pass ``use_jit=True``. Without it every small operation is compiled by itself, for each new set of ranks. With it a step is one program, at most five of them
    for a call, kept for later calls with the same ranks. ``hint_values`` is called outside of them.

    What raises ``ValueError``: target ranks below the old ones or above those of ``oversampled_frame``, or others on the legs ``left[0]`` and ``right[d]``; a ``max_passes`` that
    leaves no pass for the cut. That ``oversampled_frame`` is orthonormal is not checked; :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_orthonormalized` makes it so.

    Examples
    --------
    Here ``h`` is a sum of samples, ``h(x) = sum_s c[s] x(w0[s], w1[s], w2[s])``, as the gradient of a least squares misfit is. The aligned frame holds more of it than the
    frame completed at random:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> from t3toolbox.backend.algebra.ranks import compute_orthogonal_representation_ranks
    >>> from t3toolbox.backend.algebra.tv_operations import tv_orthogonal_gauge_projection
    >>> from t3toolbox.backend.sampling.apply import tv_apply_transpose
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_align_frame, fv_augment_frame, fv_oversample_ranks
    >>> np.random.seed(0)
    >>> shape = (9, 9, 9)
    >>> ww, c = np.random.randn(3, 20, 9), 0.7 ** np.arange(20)                    # 20 samples
    >>> def hint_values(frame, hint):
    ...     ww, c = hint
    ...     return tv_apply_transpose(frame, tuple(ww), c), (None, None)
    >>> x = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    >>> old_frame, _ = t3_orthogonal_representations(x.data)
    >>> old_ranks = compute_orthogonal_representation_ranks(shape, (2, 2, 2), (1, 2, 2, 1))
    >>> target_ranks = compute_orthogonal_representation_ranks(shape, (4, 4, 4), (1, 4, 4, 1))
    >>> start, _, _ = fv_augment_frame(old_frame, *fv_oversample_ranks(shape, target_ranks))
    >>> aligned, movements = fv_align_frame(start, old_ranks, target_ranks, (ww, c), hint_values)

    The size of ``h`` on the tangent space is the norm of its gauged values:

    >>> def size(frame):
    ...     V, H = tv_orthogonal_gauge_projection(frame, hint_values(frame, (ww, c))[0])
    ...     return np.sqrt(sum(np.sum(block ** 2) for block in (*V, *H)))
    >>> at_random, _, _ = fv_augment_frame(old_frame, *target_ranks)
    >>> print(bool(size(aligned) > 1.5 * size(at_random)))                         # here 0.92 and 0.42 of the norm of h
    True
    """
    s = match_types(fv_align_frame, locals())
    target_ranks = ranks.compute_orthonormal_frame_ranks(s['N'], *target_ranks)
    old_ranks, target_ranks, oversampled_ranks = (tuple(tuple(map(int, r)) for r in four) for four in (old_ranks, target_ranks, (s['nD'], s['nU'], s['rL'], s['rR'])))
    if any(m > n for target, own in zip(target_ranks, oversampled_ranks) for m, n in zip(target, own)):
        raise ValueError('fv_align_frame: the target ranks %s are above those of oversampled_frame, %s' % (target_ranks, oversampled_ranks))
    if (target_ranks[2][0], target_ranks[3][-1]) != (oversampled_ranks[2][0], oversampled_ranks[3][-1]):
        raise ValueError("fv_align_frame: the legs left[0] and right[d] are the environment's, and keep their sizes")
    if max_passes < oversampled_passes + 1:
        raise ValueError('fv_align_frame: max_passes = %d leaves no pass for the cut after oversampled_passes = %d' % (max_passes, oversampled_passes))

    sharing = None if sharing is None else tuple(sharing)
    align_step = _align_step
    if use_jit and jax_or_warn('use_jit=True'):
        align_step = jitted(_align_step, (3, 4, 5, 6))                     # the ranks, update and sharing are static
        oversampled_frame = tree_to_jax(tuple(oversampled_frame))

    def one_pass(frame, new_ranks, update):
        values, ends = hint_values(frame, hint)
        return align_step(frame, values, ends, old_ranks, new_ranks, update, sharing)

    by_turns = ('D', 'L'), ('U', 'R')                                      # all four at once can fall into a cycle of period two
    settled = lambda moved: len(moved) >= 2 and all(np.max(np.asarray(m)) < tol for m in moved[-2:])

    # 1. At the oversampled ranks, where more of h is seen.
    frame = oversampled_frame
    before = []
    while len(before) < oversampled_passes and not settled(before):
        frame, movement = one_pass(frame, oversampled_ranks, by_turns[len(before) % 2])
        before.append(movement)

    # 2. The cut to the target ranks.
    frame, cut = one_pass(frame, target_ranks, ('D', 'U', 'L', 'R'))

    # 3. At the target ranks.
    after = []
    while len(before) + 1 + len(after) < max_passes and not settled(after):
        frame, movement = one_pass(frame, target_ranks, by_turns[len(after) % 2])
        after.append(movement)

    return frame, (*before, cut, *after)


def fv_aligned_augmented_frame(
        old_frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(old_nD[i], N[i])', tied_by='g')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(old_rL[i], old_nU[i], old_rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(old_rL[i], old_nD[i], old_rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(old_rR[i], old_nD[i], old_rR[i+1])')],
        ],  # any frame, orthonormal or not
        target_down_ranks:   Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])', tied_by='g')],  # lowered where no orthonormal frame has them
        target_up_ranks:     Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
        target_left_ranks:   Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
        target_right_ranks:  Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
        hint:                Any,                                                                       # passed on to hint_values
        hint_values:         Callable,                                                                  # hint_values(frame, hint) -> (V, H), (beyond_a, beyond_b): the values of
                                                                                                        #   one fixed covector h, as of fv_align_frame
        sharing:             Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,             # a group label per mode

        oversampling:        int   = ALIGN_OVERSAMPLING,        # the most vectors that are added at an edge, and cut in the end
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,  # at most, before the cut
        max_passes:          int   = ALIGN_MAX_PASSES,          # at most, in all: those before the cut, the cut, and those after it. 0: no alignment
        tol:                 float = ALIGN_TOL,                 # settled: two passes in a row both move less
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                     # compile the step; the result is then on jax
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])', tied_by='g')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],  # (mD, mU, qL, qR) = compute_orthonormal_frame_ranks(N, nD, nU, rL, rR)
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(old_rL[0], qL[0])')],
        Annotated[NDArray, Spec(name='X_R', shape='C+(old_rR[0], qR[0])')],
    ],  # the left messages, as of fv_augment_frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(qL[d], old_rL[d])')],
        Annotated[NDArray, Spec(name='Y_R', shape='C+(qR[d], old_rR[d])')],
    ],  # the right messages, as of fv_augment_frame
    Tuple[NDArray, ...],  # the movement of each pass, C
]:
    """An orthonormal frame of larger ranks that contains the old one, its new vectors turned towards a hint, and the messages that connect it to the old environment.

    The hint is a covector ``h``, such as the gradient of a misfit when a fit goes on at larger ranks: the new vectors are then directions in which the fit can improve.
    :py:func:`fv_augment_frame` chooses them at random.

    The old frame is made orthonormal, grown by random vectors to the target ranks and some more, and aligned. The last step is :py:func:`fv_align_frame`, which says what
    ``hint_values`` has to return and how the alignment works. With ``max_passes=0`` the result is the random completion, that of :py:func:`fv_augment_frame`. If the target
    ranks add nothing to the old frame, that is returned, orthonormal. There are no passes then.

    What to know of the result:

    - Every tangent at the old frame is a tangent at the new one. If the old frame is orthonormal, its vectors are the first ones of each core, padded with zeros. If
      not, those of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_orthonormalized` are.
    - The frame holds much of ``h``, but not the most that one of its ranks can, and it depends on ``seed``.

    **The environment.** The boundary legs of a frame may be joined to something, such as the rest of a longer chain. The new frame has other vectors on these legs, so
    what was joined to the old one is multiplied by a message first::

        leg                what stands there                              old     for the new frame
        left,  rL[0]       the environment                                a       a  X_L
        left,  rR[0]       its variation, that of what is further left    a'      a' X_R
        right, rL[d]       its variation, that of what is further right   b'      Y_L b'
        right, rR[d]       the environment                                b       Y_R b

    If the environment does not vary, ``a'`` and ``b'`` are zero and only ``X_L`` and ``Y_R`` matter. These are identities if ``rL[0]`` and ``rR[d]`` do not grow, so for a
    whole chain with legs of size 1 the messages can be ignored. The legs of ``h`` are ``rL[0]`` and ``rR[d]`` of the *new* frame, whose first slots are the old ones.

    A target rank below the old frame's, after that is made orthonormal, raises ``ValueError``, and so does a ``max_passes`` that leaves no pass for the cut. For the ranks of the
    frame of a T3 with ranks ``n, r``, use :py:func:`~t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks`. To start from the zero tensor, give
    :py:func:`fv_empty_frame`. On jax arrays pass ``use_jit=True`` (:py:func:`fv_align_frame`).

    Examples
    --------
    :py:func:`fv_align_frame` has an example for a whole chain. Here the frame is a piece of a longer one. Cut a tangent ``v`` of four modes in the middle. To the left piece, the
    right one is the environment ``b`` and its variation ``b1``, as dense tensors with the leg first:

    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
    >>> from t3toolbox.backend.algebra.tv_operations import tv_to_t3
    >>> from t3toolbox.backend.sampling.apply import tv_apply_transpose
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_aligned_augmented_frame, fv_augmented_centers
    >>> np.random.seed(0)
    >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 5, 6), (2, 2, 2, 2), (1, 2, 2, 2, 1))).frame)
    >>> piece, rest = v.segment(0, 2), v.segment(2, 4)
    >>> a, a1 = np.ones(1), np.zeros(1)                                           # nothing is left of the chain: 1, and it does not vary
    >>> right_piece = t3_to_dense(tv_to_t3(rest.frame.data, rest.coordinates), 'open', np.array([0.0, 1.0]))
    >>> b1, b = np.split(right_piece, [piece.frame.left_ranks[-1]])               # its leg has two blocks: rL[d], then rR[d]
    >>> def joined(frame, coordinates, a, a1, b1, b):
    ...     left_piece = t3_to_dense(tv_to_t3(frame, coordinates), np.concatenate([a, a1]), 'open')
    ...     return np.tensordot(left_piece, np.concatenate([b1, b]), axes=1)
    >>> print(np.allclose(joined(piece.frame.data, piece.coordinates, a, a1, b1, b), v.to_dense()))
    True

    Align the left piece at larger ranks. ``h`` is a sum of 20 samples with a leg on the right, where ``rR[d] = 2``, and has nothing beyond ``b``:

    >>> ww, c = (np.random.randn(20, 5), np.random.randn(20, 6)), np.random.randn(20, 2)
    >>> def hint_values(frame, hint):
    ...     ww, c = hint
    ...     return tv_apply_transpose(frame, ww, c, incoming_right='open'), (None, None)
    >>> new, (X_L, X_R), (Y_L, Y_R), _ = fv_aligned_augmented_frame(piece.frame.data, (4, 4), (4, 4), (1, 4, 4), (1, 4, 2), (ww, c), hint_values)

    Its leg ``rL[d]`` grew from 2 to 4, and the messages connect it to the right piece as it was:

    >>> print(Y_L.shape, Y_R.shape)
    (4, 2) (2, 2)
    >>> w = fv_augmented_centers(piece.coordinates, new)                          # the same tangent at the new frame: its coordinates, padded with zeros
    >>> again = joined(new, w, a @ X_L, a1 @ X_R, np.tensordot(Y_L, b1, axes=1), np.tensordot(Y_R, b, axes=1))
    >>> print(np.allclose(again, v.to_dense()))
    True
    """
    s = match_types(fv_aligned_augmented_frame, locals())
    if 0 < max_passes < oversampled_passes + 1:
        raise ValueError('fv_aligned_augmented_frame: max_passes = %d leaves no pass for the cut after oversampled_passes = %d. Give at least %d, or 0 for no alignment.'
                         % (max_passes, oversampled_passes, oversampled_passes + 1))
    use_jit = use_jit and jax_or_warn('use_jit=True')
    if use_jit:                                                            # the start is made in numpy: its many small operations would each be compiled
        old_frame = tree_to_numpy(tuple(old_frame))

    # The old frame, orthonormal, and its ranks.
    old_frame, _, (X_L, X_R), (Y_L, Y_R) = fv_orthonormalized(old_frame)
    down, up, left, right = old_frame
    old_ranks = (tuple(D.shape[-2] for D in down),
                 tuple(U.shape[-2] for U in up),
                 (*(L.shape[-3] for L in left), left[-1].shape[-1]),
                 (*(R.shape[-3] for R in right), right[-1].shape[-1]))

    # Grown to the target ranks. The messages are those of this frame, also after an alignment, since the old vectors stay.
    target_ranks = ranks.compute_orthonormal_frame_ranks(s['N'], s['nD'], s['nU'], s['rL'], s['rR'])
    frame, (P_L, P_R), (Q_L, Q_R) = fv_augment_frame(old_frame, *target_ranks, sharing, seed)
    left_messages  = contract('Cij,Cjk->Cik', X_L, P_L), contract('Cij,Cjk->Cik', X_R, P_R)
    right_messages = contract('Cij,Cjk->Cik', Q_L, Y_L), contract('Cij,Cjk->Cik', Q_R, Y_R)

    # Grown to more, and aligned.
    movements = ()
    if max_passes > 0 and target_ranks != old_ranks:
        oversampled_ranks = fv_oversample_ranks(s['N'], target_ranks, oversampling, sharing)
        oversampled_frame, _, _ = fv_augment_frame(old_frame, *oversampled_ranks, sharing, seed)
        frame, movements = fv_align_frame(
            oversampled_frame, old_ranks, target_ranks, hint, hint_values, sharing,
            oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol, use_jit=use_jit)

    if use_jit:
        frame, left_messages, right_messages = tree_to_jax((frame, left_messages, right_messages))
    return frame, left_messages, right_messages, movements
