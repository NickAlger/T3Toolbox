# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames of larger ranks that contain a given one, on ragged frame data.

- :py:func:`fv_empty_frame`: the frame with no vectors, at the zero tensor.
- :py:func:`fv_augment_frame`: a frame with random new vectors beside the old ones.
- :py:func:`fv_aligned_augmented_frame`: the same with the new vectors turned towards a hint, such as the gradient of a misfit.
- :py:func:`fv_augmented_centers`: the centers of the old point at such a frame.

The guide is :doc:`/aligned_augmented_frame`.

The alignment is a fixed-point iteration whose step is ``_align_step``. It has two passes over the chain, and each has one body for an edge out of a core
(``_far_side_of_left``, ``_align_left_core``), which serves the other edges with the legs of the cores exchanged.
"""
import functools as ft
from typing import Annotated, Any, Callable, Collection, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED, fv_orthonormalized
from t3toolbox.backend.base.contractions import contract
from t3toolbox.backend.base.common import NDArray, get_backend, jax_or_warn, tree_contains_jax, tree_to_jax, tree_to_numpy
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ALIGN_OVERSAMPLING',
    'ALIGN_OVERSAMPLED_PASSES',
    'ALIGN_MAX_PASSES',
    'ALIGN_TOL',
    'ALIGN_ALTERNATE',
    'FV_ALIGN_OVERSAMPLED_PASSES',
    'FV_ALIGN_MAX_PASSES',
    'fv_empty_frame',
    'fv_augment_frame',
    'fv_augmented_centers',
    'fv_aligned_augmented_frame',
]

ALIGN_OVERSAMPLING = 5              # the defaults of the alignment, named once
ALIGN_TOL = 0.05
FV_ALIGN_OVERSAMPLED_PASSES = 8     # of fv_aligned_augmented_frame
FV_ALIGN_MAX_PASSES = 9
ALIGN_OVERSAMPLED_PASSES = 2        # of the uniform loop, and of augmented_start on both layers
ALIGN_MAX_PASSES = 10
ALIGN_ALTERNATE = True              # of the uniform loop: False updates every core in every pass


@ft.lru_cache(maxsize=None)
def _jitted(
        fn:              Callable,  # module-level, so a stable object (jax caches compiled programs on the wrapper)
        static_argnums:  Tuple[int, ...],
) -> Callable:
    """``jax.jit(fn, static_argnums=...)``, memoized: one wrapper per function, so its programs persist across calls."""
    import jax
    return jax.jit(fn, static_argnums=static_argnums)


def _frame_core_shapes(
        shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks:   Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
        up_ranks:     Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
        left_ranks:   Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
        right_ranks:  Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
        stack_shape:  Annotated[Sequence[int], Spec(value='C')],
) -> Tuple[
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='down',  len='d', elm_value='C+(nD[i], N[i])')],
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='up',    len='d', elm_value='C+(rL[i], nU[i], rR[i+1])')],
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='left',  len='d', elm_value='C+(rL[i], nD[i], rL[i+1])')],
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='right', len='d', elm_value='C+(rR[i], nD[i], rR[i+1])')],
]:
    """The core shapes of a frame with these stores (the frame's ``t3_operations.t3_core_shapes``)."""
    vs = tuple(stack_shape)
    d = len(shape)
    down = tuple(vs + (down_ranks[i], shape[i]) for i in range(d))
    up = tuple(vs + (left_ranks[i], up_ranks[i], right_ranks[i + 1]) for i in range(d))
    left = tuple(vs + (left_ranks[i], down_ranks[i], left_ranks[i + 1]) for i in range(d))
    right = tuple(vs + (right_ranks[i], down_ranks[i], right_ranks[i + 1]) for i in range(d))
    return down, up, left, right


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


def _embed(
        A:      Annotated[NDArray, Spec(shape='C+S')],
        shape:  Annotated[Sequence[int], Spec(value='T')],  # one width per axis of S, each at least S's
) -> Annotated[NDArray, Spec(shape='C+T')]:  # A in the leading slots, zeros elsewhere
    """An old core in the leading slots of a larger core."""
    nC = A.ndim - len(shape)
    return linalg.pad_or_truncate(A, [(0, 0)] * nC + [(0, t - a) for t, a in zip(shape, A.shape[nC:])])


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
    return tuple(tuple(xnp.asarray(_embed(c, shape), dtype=dtype) for c, shape in zip(cores, shapes))
                 for cores, shapes in zip(old_centers, (tucker_shapes, tt_shapes)))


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


def _far_side_of_up(
        inputs: Tuple[
            Annotated[NDArray, Spec(name='V', shape='C+(k, o)')],         # the coordinates at the leaf
            Annotated[NDArray, Spec(name='D', shape='C+(y, o)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
    Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
]:
    """The far side of a tangent at the edge between core ``i`` and its leaf, seen from the core (map body): what :py:func:`_far_side_of_left` is for a bond. It is the
    leaf alone, varied::

        k                   k    the present new up vectors             o    the index of the mode
        -- V --             y    the present down vectors
               o

    So ``x = V D^T``, and ``s s^T`` is the inner products of the rows of ``V - x D``."""
    V, D = inputs
    xnp, _, _ = get_backend(False, tree_contains_jax(inputs))

    x = contract('Cko,Cyo->Cky', V, D)
    rest = V - contract('Cky,Cyo->Cko', x, D)
    return x, xnp.linalg.qr(rest.swapaxes(-2, -1))[1].swapaxes(-2, -1)


def _far_side_of_left(
        carry: Tuple[
            Annotated[NDArray, Spec(name='x_L', shape='C+(c, b)')],
            Annotated[NDArray, Spec(name='s_L', shape='C+(c, z_L)')],
        ],
        inputs: Tuple[
            Annotated[NDArray, Spec(name='H',   shape='C+(k, n, b)')],    # the coordinates and the cores of site i
            Annotated[NDArray, Spec(name='U',   shape='C+(k, u, b)')],
            Annotated[NDArray, Spec(name='L',   shape='C+(k, n, c)')],
            Annotated[NDArray, Spec(name='R',   shape='C+(y, n, b)')],
            Annotated[NDArray, Spec(name='x_U', shape='C+(u, n)')],
            Annotated[NDArray, Spec(name='s_U', shape='C+(u, z_U)')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
        Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
    ],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
        Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
    ],  # the same, collected
]:
    """The far side of a tangent at the bond left of core ``i``, from that at the next bond (scan body, from right to left).

    Cut the chain at the bond. The left side stands still and the varied core is at ``i`` or further right, so the tangent has for each new left vector ``k`` a tensor on
    the right side, ``X[k]``. Two small matrices say of ``X`` what the alignment of ``left[i-1]`` needs: ``x``, its inner products with the present right vectors, and ``s``,
    with ``s s^T`` the inner products of what is left of ``X`` without them. The legs are::

        k    the present new left vectors at this bond              u    the present new up vectors at the leaf
        y    the present right vectors at this bond                 c    the present new left vectors at the next bond
        n    the present down vectors                               z    directions that are not in the bases n, b, y
        b    the present right vectors at the next bond

    The part of ``X`` in the bases ``n, b`` is the sum ``W`` of three terms. The leaf and the next bond have an ``x`` and an ``s`` of their own, and ``s`` gives two more
    terms, outside these bases::

        k       b        k       b        k       c       b                 k       b        k       c       z
        --- H ---        --- U ---        --- L --- x_L ---                 --- U ---        --- L --- s_L ---
            |                |                |                                 |                |
            | n              | u              | n                               | u              | n
                            x_U                                                s_U
                             | n                                                | z

        varied here      at the leaf      further right                     at the leaf      further right

    The right vectors here are the slices of ``R``, so ``x = W R^T``. The rest, ``[W - x R | U s_U | L s_L]``, has three parts that are orthogonal to each other, and a QR
    factorization makes it small."""
    x_L, s_L = carry
    H, U, L, R, x_U, s_U = inputs
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, inputs)))

    W = (H
         + contract('Ckub,Cun->Cknb', U, x_U)
         + contract('Cknc,Ccb->Cknb', L, x_L))
    x = contract('Cknb,Cynb->Cky', W, R)

    rest = (W - contract('Cky,Cynb->Cknb', x, R),
            contract('Ckub,Cuz->Ckzb', U, s_U),
            contract('Cknc,Ccz->Cknz', L, s_L))
    flat = [part.reshape(part.shape[:-2] + (part.shape[-2] * part.shape[-1],)) for part in rest]                     # one row for each k
    s = xnp.linalg.qr(xnp.concatenate(flat, axis=-1).swapaxes(-2, -1))[1].swapaxes(-2, -1)
    return (x, s), (x, s)


def _far_side_of_right(
        carry: Tuple[
            Annotated[NDArray, Spec(name='x_R', shape='C+(c, b)')],
            Annotated[NDArray, Spec(name='s_R', shape='C+(c, z_R)')],
        ],
        inputs: Tuple[
            Annotated[NDArray, Spec(name='H',   shape='C+(b, n, k)')],    # the coordinates and the cores of site i
            Annotated[NDArray, Spec(name='U',   shape='C+(b, u, k)')],
            Annotated[NDArray, Spec(name='R',   shape='C+(c, n, k)')],
            Annotated[NDArray, Spec(name='L',   shape='C+(b, n, y)')],
            Annotated[NDArray, Spec(name='x_U', shape='C+(u, n)')],
            Annotated[NDArray, Spec(name='s_U', shape='C+(u, z_U)')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
        Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
    ],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
        Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
    ],  # the same, collected
]:
    """The far side of a tangent at the bond right of core ``i``, from that at the bond left of it (scan body, from left to right).

    It is :py:func:`_far_side_of_left` with every core reversed, its left and right legs exchanged, so that ``R`` and ``L`` change places::

        b       k        b       k             b       c       k
        --- H ---        --- U ---             -- x_R --- R ---
            |                |                            |
            | n              | u                          | n
                            x_U
                             | n

        varied here      at the leaf           further left

    The letters have the same roles: ``k`` the present new right vectors at this bond, ``y`` the present left vectors there, ``b`` and ``c`` the present left and new right
    vectors at the bond before."""
    H, U, R, L, x_U, s_U = inputs
    reverse = lambda core: core.swapaxes(-3, -1)
    return _far_side_of_left(carry, (reverse(H), reverse(U), reverse(R), reverse(L), x_U, s_U))


def _far_side_of_down(
        inputs: Tuple[
            Annotated[NDArray, Spec(name='H',   shape='C+(a, k, b)')],    # the coordinates and the cores of site i
            Annotated[NDArray, Spec(name='L',   shape='C+(a, k, c)')],
            Annotated[NDArray, Spec(name='R',   shape='C+(e, k, b)')],
            Annotated[NDArray, Spec(name='U',   shape='C+(a, y, b)')],
            Annotated[NDArray, Spec(name='x_L', shape='C+(c, b)')],       # at the bond right of core i
            Annotated[NDArray, Spec(name='s_L', shape='C+(c, z_L)')],
            Annotated[NDArray, Spec(name='x_R', shape='C+(e, a)')],       # at the bond left of it
            Annotated[NDArray, Spec(name='s_R', shape='C+(e, z_R)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='x', shape='C+(k, y)')],
    Annotated[NDArray, Spec(name='s', shape='C+(k, z)')],
]:
    """The far side of a tangent at the edge between core ``i`` and its leaf, seen from the leaf (map body): the core and all that is left and right of it. The legs are::

        k       the present new down vectors                     c    the present new left vectors, at the right bond
        y       the present up vectors                           e    the present new right vectors, at the left bond
        a, b    the present left and right vectors

    Its part in the bases ``a, b`` is the sum of three terms::

        a       b           a       c       b             a       e       b
        --- H ---           --- L --- x_L ---             -- x_R --- R ---
            |                   |                                    |
            | k                 | k                                  | k

        varied here         further right                 further left

    These are the terms of :py:func:`_far_side_of_left` with the left and the middle legs exchanged: the left bond takes the place of the leaf there, and ``R, x_R, s_R``
    of ``U, x_U, s_U``."""
    H, L, R, U, x_L, s_L, x_R, s_R = inputs
    turn = lambda core: core.swapaxes(-3, -2)
    far_side, _ = _far_side_of_left((x_L, s_L), (turn(H), turn(R), turn(L), turn(U), x_R, s_R))
    return far_side


def _align_left_core(
        carry: Tuple[
            Annotated[NDArray, Spec(name='f_L', shape='C+(p, a)')],
            Annotated[NDArray, Spec(name='z_L', shape='C+(p, c)')],
        ],
        inputs: Tuple[
            Annotated[NDArray, Spec(name='L',     shape='C+(a, n, k)')],  # the present new vectors of left[i]
            Annotated[NDArray, Spec(name='H',     shape='C+(a, n, y)')],  # the coordinates and the other cores of site i
            Annotated[NDArray, Spec(name='U',     shape='C+(a, u, y)')],
            Annotated[NDArray, Spec(name='R',     shape='C+(c, n, y)')],
            Annotated[NDArray, Spec(name='f_D',   shape='C+(q, n)')],
            Annotated[NDArray, Spec(name='z_D',   shape='C+(q, u)')],
            Annotated[NDArray, Spec(name='x',     shape='C+(k, y)')],
            Annotated[NDArray, Spec(name='s',     shape='C+(k, z)')],
            Annotated[NDArray, Spec(name='A',     shape='C+(p, q, j)')],  # the old vectors of left[i]
            Annotated[int, Spec(name='l', shape='()')],                   # the number of vectors of the new core
            Annotated[bool, Spec(name='is_aligned', tags='bool', shape='()')],  # False: the new vectors stay as near as they can to the present ones
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='f_L', shape='C+(l, m)')],  # m = j + k: the old vectors, then the present new ones
        Annotated[NDArray, Spec(name='z_L', shape='C+(l, y)')],
    ],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='f_L',      shape='C+(l, m)')],  # the same, collected
        Annotated[NDArray, Spec(name='z_L',      shape='C+(l, y)')],
        Annotated[NDArray, Spec(name='L_new',    shape='C+(p, q, l)')],
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ],
]:
    """One core of the left sweep of an alignment step (scan body): the new ``left[i]``, given the new bases of what comes into it.

    Cut the chain to the right of core ``i``. The legs are bases:

        a, n        the present left and down vectors           k    the present new vectors of left[i], which are replaced
        c, u, y     the present new right, up and far vectors   z    the other directions on the far side that the tangent has
        p, q        the new left and down vectors, already found

    ``f_L``, ``f_D`` are the present vectors in the new bases, and ``z_L``, ``z_D`` the tangent there, with its varied core further left or at the leaf.

    The tangent with its varied core on this side of the cut is the sum ``Z`` of three terms, and with it on the far side this side is the present basis ``P``::

        p       a       y        p       a       y        p       c       y            p       a       k
        -- f_L --- H ----        -- f_L --- U ----        -- z_L --- R ----            -- f_L --- L ----
                   | n                      | u                      | n                          | n
                  f_D                      z_D                      f_D                          f_D
                   | q                      | q                      | q                          | q

        varied here              varied at the leaf       varied further left          P: this side stands still

    The far side is given by ``x`` and ``s``, its part along ``y`` and the rest. So what the tangent has that is new on both sides of the cut is the matrix,
    of rows ``(p, q)``, ::

        t = [ P x + Z | P s ]

    and ``L_new`` is ``A``, then the leading left singular vectors of ``(1 - A A^T) t``."""
    f_L, z_L = carry
    L, H, U, R, f_D, z_D, x, s, A, l, is_aligned = inputs
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, inputs[:9])))

    P = contract('Cank,Cpa,Cqn->Cpqk', L, f_L, f_D)
    Z = (contract('Cany,Cpa,Cqn->Cpqy', H, f_L, f_D)
         + contract('Cauy,Cpa,Cqu->Cpqy', U, f_L, z_D)
         + contract('Ccny,Cpc,Cqn->Cpqy', R, z_L, f_D))
    t = P
    if is_aligned and x.shape[-1] + s.shape[-1] > 0:            # without columns y and z the tangent says nothing here
        t = xnp.concatenate([contract('Cpqk,Cky->Cpqy', P, x) + Z, contract('Cpqk,Ckz->Cpqz', P, s)], axis=-1)

    matrix = lambda core: core.reshape(core.shape[:-3] + (core.shape[-3] * core.shape[-2], core.shape[-1]))          # (p, q) together
    new = linalg.pinned_leading_columns(matrix(A), matrix(t), l - A.shape[-1])
    L_new = xnp.concatenate([A, new.reshape(A.shape[:-1] + new.shape[-1:])], axis=-1)

    f_L_next = contract('Cpql,Cpqm->Clm', L_new, xnp.concatenate([A, P], axis=-1))
    z_L_next = contract('Cpql,Cpqy->Cly', L_new, Z)

    lost = P - contract('Cpql,Clk->Cpqk', L_new, contract('Cpql,Cpqk->Clk', L_new, P))                               # what the new basis does not have of P
    movement = xnp.sqrt(xnp.sum(lost ** 2, axis=(-3, -2, -1)))
    return (f_L_next, z_L_next), (f_L_next, z_L_next, L_new, movement)


def _align_right_core(
        carry: Tuple[
            Annotated[NDArray, Spec(name='f_R', shape='C+(p, b)')],
            Annotated[NDArray, Spec(name='z_R', shape='C+(p, c)')],
        ],
        inputs: Tuple[
            Annotated[NDArray, Spec(name='R',     shape='C+(k, n, b)')],  # the present new vectors of right[i]
            Annotated[NDArray, Spec(name='H',     shape='C+(y, n, b)')],  # the coordinates and the other cores of site i
            Annotated[NDArray, Spec(name='U',     shape='C+(y, u, b)')],
            Annotated[NDArray, Spec(name='L',     shape='C+(y, n, c)')],
            Annotated[NDArray, Spec(name='f_D',   shape='C+(q, n)')],
            Annotated[NDArray, Spec(name='z_D',   shape='C+(q, u)')],
            Annotated[NDArray, Spec(name='x',     shape='C+(k, y)')],
            Annotated[NDArray, Spec(name='s',     shape='C+(k, z)')],
            Annotated[NDArray, Spec(name='A',     shape='C+(j, q, p)')],  # the old vectors of right[i]
            Annotated[int, Spec(name='l', shape='()')],                   # the number of vectors of the new core
            Annotated[bool, Spec(name='is_aligned', tags='bool', shape='()')],  # False: the new vectors stay as near as they can to the present ones
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='f_R', shape='C+(l, m)')],  # m = j + k: the old vectors, then the present new ones
        Annotated[NDArray, Spec(name='z_R', shape='C+(l, y)')],
    ],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='f_R',      shape='C+(l, m)')],  # the same, collected
        Annotated[NDArray, Spec(name='z_R',      shape='C+(l, y)')],
        Annotated[NDArray, Spec(name='R_new',    shape='C+(l, q, p)')],
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ],
]:
    """One core of the right sweep of an alignment step (scan body): the new ``right[i]``, given the new bases of what comes into it.

    It is :py:func:`_align_left_core` with every core reversed, its left and right legs exchanged, so that ``R`` stands for ``L`` and ``L`` for ``R``::

         k       b       p             p       b       k
         ---- R --- f_R --             -- f_R --- R ----
              | n                =                | n
             f_D                                 f_D
              | q                                 | q

    The cut is to the left of core ``i``, and the letters have the same roles: ``p, q`` the new right and down vectors, ``k`` the present new vectors of ``right[i]``,
    ``c, u, y`` the present new left, up and far vectors, and ``z`` the other directions on the far side."""
    R, H, U, L, f_D, z_D, x, s, A, l, is_aligned = inputs
    reverse = lambda core: core.swapaxes(-3, -1)
    next_carry, (f_R, z_R, R_new, movement) = _align_left_core(
        carry, (reverse(R), reverse(H), reverse(U), reverse(L), f_D, z_D, x, s, reverse(A), l, is_aligned))
    return next_carry, (f_R, z_R, reverse(R_new), movement)


def _align_up_core(
        inputs: Tuple[
            Annotated[NDArray, Spec(name='U',   shape='C+(a, k, b)')],    # the present new vectors of up[i]
            Annotated[NDArray, Spec(name='H',   shape='C+(a, y, b)')],    # the coordinates and the other cores of site i
            Annotated[NDArray, Spec(name='L',   shape='C+(a, y, e)')],
            Annotated[NDArray, Spec(name='R',   shape='C+(c, y, b)')],
            Annotated[NDArray, Spec(name='f_L', shape='C+(p, a)')],
            Annotated[NDArray, Spec(name='z_L', shape='C+(p, c)')],
            Annotated[NDArray, Spec(name='f_R', shape='C+(q, b)')],
            Annotated[NDArray, Spec(name='z_R', shape='C+(q, e)')],
            Annotated[NDArray, Spec(name='x',   shape='C+(k, y)')],
            Annotated[NDArray, Spec(name='s',   shape='C+(k, z)')],
            Annotated[NDArray, Spec(name='A',   shape='C+(p, j, q)')],    # the old vectors of up[i]
            Annotated[int, Spec(name='l', shape='()')],                   # the number of vectors of the new core
            Annotated[bool, Spec(name='is_aligned', tags='bool', shape='()')],  # False: the new vectors stay as near as they can to the present ones
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='U_new',    shape='C+(p, l, q)')],
    Annotated[NDArray, Spec(name='movement', shape='C')],
]:
    """One up core of an alignment step (map body): the new ``up[i]``, given the new bases of the two bonds.

    Cut the edge between core ``i`` and its leaf. This side is the core with all that is left and right of it, and the far side is the leaf. The legs are bases:

        a, b    the present left and right vectors                      k    the present new vectors of up[i], which are replaced
        c       the present new right vectors, at the left bond         y    the present new down vectors, at the leaf
        e       the present new left vectors, at the right bond         z    the other directions at the leaf that the tangent has
        p, q    the new left and right vectors, already found

    ``f_L``, ``f_R`` are the present vectors in the new bases, and ``z_L``, ``z_R`` the tangent there, with its varied core further left or further right.

    The tangent with its varied core on this side of the cut is the sum of three terms, and with it at the leaf this side is the present basis::

        p       a       b       q      p       a       e       q      p       c       b       q          p       a       b       q
        -- f_L --- H --- f_R --        -- f_L --- L --- z_R --        -- z_L --- R --- f_R --            -- f_L --- U --- f_R --
                   |                              |                              |                                  |
                   | y                            | y                            | y                                | k

        varied here                    varied further right           varied further left                this side stands still

    These are the terms of :py:func:`_align_left_core` with the middle and the right legs exchanged: the right bond takes the place of the leaf there, ``f_R, z_R`` of
    ``f_D, z_D``, and ``U, L`` of ``L, U``. The rest is the same."""
    U, H, L, R, f_L, z_L, f_R, z_R, x, s, A, l, is_aligned = inputs
    turn = lambda core: core.swapaxes(-2, -1)
    _, (_, _, U_new, movement) = _align_left_core(
        (f_L, z_L), (turn(U), turn(H), turn(L), turn(R), f_R, z_R, x, s, turn(A), l, is_aligned))
    return turn(U_new), movement


def _align_down_core(
        inputs: Tuple[
            Annotated[NDArray, Spec(name='D', shape='C+(k, o)')],          # the present new vectors of the factor
            Annotated[Sequence[NDArray], Spec(name='V', len='g')],         # C+(y, o) each: the coordinates at each leaf that has the factor
            Annotated[Sequence[NDArray], Spec(name='x', len='g')],         # C+(k, y) each
            Annotated[Sequence[NDArray], Spec(name='s', len='g')],         # C+(k, z) each
            Annotated[NDArray, Spec(name='A', shape='C+(j, o)')],          # the old vectors of the factor
            Annotated[int, Spec(name='l', shape='()')],                    # the number of vectors of the new factor
            Annotated[bool, Spec(name='is_aligned', tags='bool', shape='()')],  # False: the new vectors stay as near as they can to the present ones
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='D_new',    shape='C+(l, o)')],
    Annotated[NDArray, Spec(name='f_D',      shape='C+(l, m)')],           # m = j + k: the old vectors, then the present new ones
    Tuple[NDArray, ...],                                                   # z_D, C+(l, y) for each leaf
    Annotated[NDArray, Spec(name='movement', shape='C')],
]:
    """One Tucker factor of an alignment step (map body): the new ``down`` core of the ``g`` leaves that share it, one leaf if it is not shared.

    Cut the edge between a leaf and its core. This side is the leaf alone, so nothing comes in. The legs are::

        o    the index of the mode, 1, ..., N                          k    the present new vectors of the factor, which are replaced
        y    the present new up vectors, at the core                   z    the other directions on the far side that the tangent has

    With its varied core at the leaf the tangent is ``V``, and with it on the far side the leaf stands still and is ``D``::

        y                   k
        -- V --             -- D --
               o                   o

        varied here         this side stands still

    So what the tangent has that is new on both sides of the cut is the matrix, of rows ``o``, ::

        t = [ D^T x + V^T | D^T s ]

    The leaves that share the factor have one ``D`` and a ``V``, ``x`` and ``s`` each. One subspace is to serve them all, so their matrices stand side by side as one ``t``,
    and ``D_new`` is ``A``, then the leading left singular vectors of ``(1 - A^T A) t``."""
    D, V, x, s, A, l, is_aligned = inputs
    xnp, _, _ = get_backend(False, tree_contains_jax((D, V, x, s, A)))

    t = D.swapaxes(-2, -1)
    if is_aligned and sum(M.shape[-1] for M in (*x, *s)) > 0:   # without columns y and z the tangent says nothing here
        t = xnp.concatenate([block for V_i, x_i, s_i in zip(V, x, s)
                             for block in (contract('Cko,Cky->Coy', D, x_i) + V_i.swapaxes(-2, -1), contract('Cko,Ckz->Coz', D, s_i))], axis=-1)

    new = linalg.pinned_leading_columns(A.swapaxes(-2, -1), t, l - A.shape[-2])
    D_new = xnp.concatenate([A, new.swapaxes(-2, -1)], axis=-2)

    f_D = contract('Clo,Cmo->Clm', D_new, xnp.concatenate([A, D], axis=-2))
    z_D = tuple(contract('Clo,Cyo->Cly', D_new, V_i) for V_i in V)

    lost = D - contract('Clo,Clk->Cko', D_new, contract('Clo,Cko->Clk', D_new, D))                                   # what the new factor does not have of D
    return D_new, f_D, z_D, xnp.sqrt(xnp.sum(lost ** 2, axis=(-2, -1)))


def _align_step(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])',           bounds='nD >= mD', tied_by='g')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])', bounds='nU >= mU')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])', bounds='rL >= qL')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])', bounds='rR >= qR')],
            ],
            Spec(properties='orthonormal frame')
        ],  # old_frame in the leading slots of every core, padded with zeros, as fv_augment_frame gives it
        old_frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(old_nD[i], N[i])', tied_by='g')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(old_rL[i], old_nU[i], old_rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(old_rL[i], old_nD[i], old_rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(old_rR[i], old_nD[i], old_rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],  # the vectors that are kept; the empty frame: none
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # a tangent at frame: the hint, projected
        down_ranks:   Annotated[Sequence[int], Spec(value='(mD[0],...,mD[d-1])', bounds='mD >= old_nD', tied_by='g')],  # of the result: ranks that an
        up_ranks:     Annotated[Sequence[int], Spec(value='(mU[0],...,mU[d-1])', bounds='mU >= old_nU')],               #   orthonormal frame can have
        left_ranks:   Annotated[Sequence[int], Spec(value='(qL[0],...,qL[d])',   bounds='qL >= old_rL')],
        right_ranks:  Annotated[Sequence[int], Spec(value='(qR[0],...,qR[d])',   bounds='qR >= old_rR')],
        update:       Collection[str] = ('D', 'U', 'L', 'R'),                       # the cores that are aligned, by their letters
        sharing:      Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,  # a group label per mode
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])', tied_by='g')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],  # old_frame in the leading slots, as in frame
    Annotated[NDArray, Spec(name='movement', shape='C')],  # how far the new vectors turned: 0 at a fixed point
]:
    """One alignment step: the new vectors of a frame turned towards what a tangent ``t`` has in new directions, the old ones kept.

    Cut the tree at an edge. The frame has a subspace on this side and one on the far side, each with the old vectors in it, ``A`` and ``A'``. The subspace becomes::

        E  =  A  +  the leading directions of  P_B (1 - P_A) t (1 - P_A')

    ``P`` are projections. ``B`` is the product of the new subspaces that come into the edge, where ``E`` has to lie, so the edges that come in are visited first. An
    edge that is not updated has its present new vectors in place of ``t``.

    There are two passes. The first finds the far side of ``t`` at every edge, as two small matrices ``x, s`` (:py:func:`_far_side_of_left`). The second finds the new
    vectors (:py:func:`_align_left_core`), and carries the present vectors and the tangent along in the new bases, ``f`` and ``z``."""
    s = match_types(_align_step, locals())
    xnp, xmap, xscan = get_backend(False, tree_contains_jax((frame, coordinates)))
    d, C, rL, rR = s['d'], s['C'], s['rL'], s['rR']
    mD, mU, qL, qR = s['mD'], s['mU'], s['qL'], s['qR']
    old_nD, old_nU, old_rL, old_rR = s['old_nD'], s['old_nU'], s['old_rL'], s['old_rR']                                # core[..., old_rL:, :, :] is its new slots
    down, up, left, right = frame
    old_down, old_up, old_left, old_right = old_frame
    V, H = coordinates
    eye   = lambda m, n: xnp.broadcast_to(xnp.eye(m, n, dtype=V[0].dtype), C + (m, n))
    zeros = lambda m, n: xnp.zeros(C + (m, n), dtype=V[0].dtype)

    # ---- First pass: the far sides. Beyond the two ends of the chain nothing varies.
    x_U, s_U = xmap(_far_side_of_up, (
        [V[i][..., old_nU[i]:, :]                       for i in range(d)],    # V
        [down[i]                                        for i in range(d)]))   # D

    bonds = range(d - 1, 0, -1)                                                # bond i is left of core i
    end = zeros(rL[d] - old_rL[d], rR[d]), zeros(rL[d] - old_rL[d], 0)
    _, found = xscan(_far_side_of_left, end, (
        [H[i][..., old_rL[i]:, :, :]                    for i in bonds],       # H
        [up[i][..., old_rL[i]:, old_nU[i]:, :]          for i in bonds],       # U
        [left[i][..., old_rL[i]:, :, old_rL[i+1]:]      for i in bonds],       # L
        [right[i]                                       for i in bonds],       # R
        [x_U[i]                                         for i in bonds],
        [s_U[i]                                         for i in bonds]))
    x_L, s_L = ([None, *reversed(m), m_end] for m, m_end in zip(found or ((), ()), end))

    sites = range(d - 1)
    end = zeros(rR[0] - old_rR[0], rL[0]), zeros(rR[0] - old_rR[0], 0)
    _, found = xscan(_far_side_of_right, end, (
        [H[i][..., old_rR[i+1]:]                        for i in sites],       # H
        [up[i][..., old_nU[i]:, old_rR[i+1]:]           for i in sites],       # U
        [right[i][..., old_rR[i]:, :, old_rR[i+1]:]     for i in sites],       # R
        [left[i]                                        for i in sites],       # L
        [x_U[i]                                         for i in sites],
        [s_U[i]                                         for i in sites]))
    x_R, s_R = ([m_end, *m, None] for m, m_end in zip(found or ((), ()), end))

    x_D, s_D = xmap(_far_side_of_down, (
        [H[i][..., old_nD[i]:, :]                       for i in range(d)],    # H
        [left[i][..., old_nD[i]:, old_rL[i+1]:]         for i in range(d)],    # L
        [right[i][..., old_rR[i]:, old_nD[i]:, :]       for i in range(d)],    # R
        [up[i]                                          for i in range(d)],    # U
        [x_L[i+1]                                       for i in range(d)],
        [s_L[i+1]                                       for i in range(d)],
        [x_R[i]                                         for i in range(d)],
        [s_R[i]                                         for i in range(d)]))

    # ---- Second pass: the new vectors. At the two ends the environment stands still: its vectors stay, and nothing varies.
    groups = [(i,) for i in range(d)] if sharing is None else sharing_module.validate_sharing(sharing, s['N'])
    D_new, f, z, moved_D = xmap(_align_down_core, (
        [down[g[0]][..., old_nD[g[0]]:, :]              for g in groups],      # D
        [[V[i][..., old_nU[i]:, :]      for i in g]     for g in groups],      # V
        [[x_D[i][..., old_nU[i]:]       for i in g]     for g in groups],      # x
        [[s_D[i]                        for i in g]     for g in groups],      # s
        [old_down[g[0]]                                 for g in groups],      # A
        [mD[g[0]]                                       for g in groups],
        ['D' in update                                  for g in groups]))
    new_down, f_D, z_D = [None] * d, [None] * d, [None] * d
    for g, D_g, f_g, z_g in zip(groups, D_new, f, z):
        for i, z_i in zip(g, z_g):
            new_down[i], f_D[i], z_D[i] = D_g, f_g, z_i

    sites = range(d)
    end = eye(qL[0], rL[0]), zeros(qL[0], rR[0] - old_rR[0])
    _, (f_L, z_L, new_left, moved_L) = xscan(_align_left_core, end, (
        [left[i][..., old_rL[i+1]:]                                 for i in sites],    # L
        [H[i][..., old_rR[i+1]:]                                    for i in sites],    # H
        [up[i][..., old_nU[i]:, old_rR[i+1]:]                       for i in sites],    # U
        [right[i][..., old_rR[i]:, :, old_rR[i+1]:]                 for i in sites],    # R
        f_D,
        z_D,
        [x_L[i+1][..., old_rR[i+1]:]                                for i in sites],    # x
        [s_L[i+1]                                                   for i in sites],    # s
        [_padded(old_left[i], (qL[i], mD[i], 0), 'right')           for i in sites],    # A
        [qL[i+1]                                                    for i in sites],
        ['L' in update                                              for i in sites]))
    f_L, z_L = [end[0], *f_L], [end[1], *z_L]                                           # at every bond

    sites = range(d - 1, -1, -1)
    end = eye(qR[d], rR[d]), zeros(qR[d], rL[d] - old_rL[d])
    _, (f_R, z_R, new_right, moved_R) = xscan(_align_right_core, end, (
        [right[i][..., old_rR[i]:, :, :]                            for i in sites],    # R
        [H[i][..., old_rL[i]:, :, :]                                for i in sites],    # H
        [up[i][..., old_rL[i]:, old_nU[i]:, :]                      for i in sites],    # U
        [left[i][..., old_rL[i]:, :, old_rL[i+1]:]                  for i in sites],    # L
        [f_D[i]                                                     for i in sites],
        [z_D[i]                                                     for i in sites],
        [x_R[i][..., old_rL[i]:]                                    for i in sites],    # x
        [s_R[i]                                                     for i in sites],    # s
        [_padded(old_right[i], (0, mD[i], qR[i+1]), 'left')         for i in sites],    # A
        [qR[i]                                                      for i in sites],
        ['R' in update                                              for i in sites]))
    f_R, z_R, new_right = [*reversed(f_R), end[0]], [*reversed(z_R), end[1]], tuple(reversed(new_right))

    new_up, moved_U = xmap(_align_up_core, (
        [up[i][..., old_nU[i]:, :]                                  for i in range(d)], # U
        [H[i][..., old_nD[i]:, :]                                   for i in range(d)], # H
        [left[i][..., old_nD[i]:, old_rL[i+1]:]                     for i in range(d)], # L
        [right[i][..., old_rR[i]:, old_nD[i]:, :]                   for i in range(d)], # R
        [f_L[i]                                                     for i in range(d)],
        [z_L[i]                                                     for i in range(d)],
        [f_R[i+1]                                                   for i in range(d)],
        [z_R[i+1]                                                   for i in range(d)],
        [x_U[i][..., old_nD[i]:]                                    for i in range(d)], # x
        [s_U[i]                                                     for i in range(d)], # s
        [_padded(old_up[i], (qL[i], 0, qR[i+1]), 'middle')          for i in range(d)], # A
        [mU[i]                                                      for i in range(d)],
        ['U' in update                                              for i in range(d)]))

    movement = xnp.max(xnp.stack([*moved_D, *moved_L, *moved_R, *moved_U]), axis=0)
    return (tuple(new_down), tuple(new_up), tuple(new_left), new_right), movement


def _oversampled_frame_ranks(
        shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        target:   Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],  # down, up, left, right, that an orthonormal frame can have
        p:        int,
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """The target ranks and up to ``p`` more, but no more vectors at an edge than the far side of it has dimensions: those of a T3 whose ranks are larger by ``p``, made
    minimal. More vectors than that would be arbitrary ones. The legs on which the environment comes in, ``left[0]`` and ``right[d]``, keep their sizes."""
    down, up, left, right = target
    n, r = tuple(map(max, down, up)), (left[0], *map(max, left[1:-1], right[1:-1]), right[-1])
    larger = ranks.compute_orthogonal_representation_ranks(shape, *ranks.oversampled_ranks(shape, n, r, p, sharing))
    return tuple(tuple(map(max, a, b)) for a, b in zip(larger, target))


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
        hint:                Any,                                                                       # passed on to project
        project:             Callable,                                                                  # project(frame, hint) -> (V, H): one fixed tensor, projected at frame
        sharing:             Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,             # a group label per mode

        oversampling:        int   = ALIGN_OVERSAMPLING,  # added to the target ranks before the cut
        oversampled_passes:  int   = FV_ALIGN_OVERSAMPLED_PASSES,                   # at most, before the cut
        max_passes:          int   = FV_ALIGN_MAX_PASSES,                   # at most, in all: those before the cut, the cut, and those after it. 0: no alignment
        tol:                 float = ALIGN_TOL,           # settled: two passes in a row both move less
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,               # compile the step; the result is then on jax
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

    The hint is a tensor that the tangent space of the new frame should hold as much of as possible. When a fit goes on at larger ranks it is the gradient of the misfit:
    the new directions are then those in which the fit can improve. :py:func:`fv_augment_frame` chooses them at random.

    The hint enters through ``project(frame, hint)`` alone, which gives the coordinates of its orthogonal projection onto the tangent space of ``frame``. ``hint`` itself is
    passed on unread, so it can be anything that ``project`` understands. It has to stand for the same tensor at every frame.

    The method is a fixed-point iteration. A pass projects the hint onto the present tangent space, and takes as new vectors of each core the leading directions of what
    the projection has there beside the old vectors. There are three stages:

    1. ``oversampled_passes`` passes at the target ranks plus ``oversampling``, or as many as the mode sizes allow, where more of the hint is seen;
    2. one pass that cuts to the target ranks;
    3. passes at the target ranks, until there are ``max_passes`` in all. By default there are none.

    The first and the last stage end early if two passes in a row move less than ``tol``. The iteration is slow to settle, so it is often the number of passes that ends
    them. Each pass costs one call of ``project``. With ``max_passes=0`` the result is the random completion, that of :py:func:`fv_augment_frame`.

    What to know of the result:

    - Every tangent at the old frame is a tangent at the new one. If the old frame is orthonormal, its vectors are the first ones of each core, padded with zeros. If
      not, those of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_orthonormalized` are.
    - The frame holds much of the hint, but not the most that one of its ranks can, and it depends on ``seed``.
    - In a stack every element gets as many passes as the slowest one needs.

    **The environment.** The boundary legs of a frame may be joined to something, such as the rest of a longer chain. The new frame has other vectors on these legs, so
    what was joined to the old one is multiplied by a message first::

        leg                what stands there                              old     for the new frame
        left,  rL[0]       the environment                                a       a  X_L
        left,  rR[0]       its variation, that of what is further left    a'      a' X_R
        right, rL[d]       its variation, that of what is further right   b'      Y_L b'
        right, rR[d]       the environment                                b       Y_R b

    If the environment does not vary, ``a'`` and ``b'`` are zero and only ``X_L`` and ``Y_R`` matter. These are identities if ``rL[0]`` and ``rR[d]`` do not grow, so for a
    whole chain with legs of size 1 the messages can be ignored. The legs of the hint are ``rL[0]`` and ``rR[d]`` of the *new* frame, whose first slots are the old ones.

    On jax arrays pass ``use_jit=True``. Without it every small operation is compiled by itself, for each new set of ranks. With it a step is one program, at most five of
    them for a call, and they are kept for later calls with the same ranks. ``project`` is called outside of them.

    If the target ranks add nothing to the old frame, that is returned, orthonormal, and there are no passes.

    A target rank below the old frame's, after that is made orthonormal, raises ``ValueError``, and so does a ``max_passes`` that leaves no pass for the cut. For the ranks of the frame of a T3 with ranks ``n, r``, use
    :py:func:`~t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks`. To start from the zero tensor, give :py:func:`fv_empty_frame`.

    Examples
    --------
    The aligned frame holds more of the hint than one completed at random:

    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.ranks import compute_orthogonal_representation_ranks
    >>> from t3toolbox.tangent_vectors import T3Frame
    >>> from t3toolbox.backend.algebra.augmented_frames import fv_aligned_augmented_frame, fv_augment_frame
    >>> np.random.seed(0)
    >>> old_frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((8, 9, 8), (2, 2, 2), (1, 2, 2, 1))).frame.data
    >>> hint = t3.TuckerTensorTrain.randn((8, 9, 8), (6, 6, 6), (1, 6, 6, 1))
    >>> def project(frame, hint):
    ...     return t3m.MANIFOLD.project_ambient(T3Frame(*frame), hint).coordinates
    >>> target = compute_orthogonal_representation_ranks((8, 9, 8), (4, 4, 4), (1, 4, 4, 1))
    >>> aligned, _, _, movements = fv_aligned_augmented_frame(old_frame, *target, hint, project)
    >>> at_random, _, _ = fv_augment_frame(old_frame, *target)
    >>> part_held = lambda frame: t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(T3Frame(*frame), hint)) / np.linalg.norm(hint.to_dense())
    >>> print(part_held(aligned) > 1.5 * part_held(at_random))                    # here 0.91 and 0.50
    True
    >>> print(T3Frame(*aligned).down_ranks, len(movements))                       # 8 passes, and the cut
    (4, 4, 4) 9

    A frame that is a piece of a longer chain. Cut a tangent ``v`` of four modes in the middle. To the left piece, the right one is the environment ``b`` and its variation
    ``b1``, here as dense tensors with the leg first:

    >>> from t3toolbox.backend.algebra.augmented_frames import fv_augmented_centers
    >>> from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
    >>> from t3toolbox.backend.algebra.tv_operations import tv_to_t3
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

    Align the left piece at larger ranks. Its leg ``rL[d]`` grows from 2 to 4, and the messages connect it to the right piece as it was:

    >>> hint = t3.TuckerTensorTrain.randn((5, 6), (5, 6), (1, 5, 2))               # its right leg is rR[d] = 2
    >>> new, (X_L, X_R), (Y_L, Y_R), _ = fv_aligned_augmented_frame(piece.frame.data, (4, 4), (4, 4), (1, 4, 4), (1, 4, 2), hint, project)
    >>> print(Y_L.shape, Y_R.shape)
    (4, 2) (2, 2)
    >>> w = fv_augmented_centers(piece.coordinates, new)                          # the same tangent at the new frame: its coordinates, padded with zeros
    >>> again = joined(new, w, a @ X_L, a1 @ X_R, np.tensordot(Y_L, b1, axes=1), np.tensordot(Y_R, b, axes=1))
    >>> print(np.allclose(again, v.to_dense()))
    True
    """
    s = match_types(fv_aligned_augmented_frame, locals())
    N = s['N']
    old_ranks = ranks.compute_orthonormal_frame_ranks(N, s['old_nD'], s['old_nU'], s['old_rL'], s['old_rR'])
    target = ranks.compute_orthonormal_frame_ranks(N, s['nD'], s['nU'], s['rL'], s['rR'])
    oversampled = _oversampled_frame_ranks(N, target, oversampling, sharing)

    if 0 < max_passes < oversampled_passes + 1:
        raise ValueError('fv_aligned_augmented_frame: max_passes = %d leaves no pass for the cut after oversampled_passes = %d. Give at least %d, or 0 for no alignment.'
                         % (max_passes, oversampled_passes, oversampled_passes + 1))
    use_jit = use_jit and jax_or_warn('use_jit=True')
    if use_jit:                                                                 # the start is made in numpy: its many small operations would each be compiled
        old_frame, sharing = tree_to_numpy(tuple(old_frame)), None if sharing is None else tuple(sharing)
    align_step = _jitted(_align_step, (3, 4, 5, 6, 7, 8)) if use_jit else _align_step                       # the ranks, update and sharing are static

    old_frame, _, (X_L, X_R), (Y_L, Y_R) = fv_orthonormalized(old_frame)
    at_target, (P_L, P_R), (Q_L, Q_R) = fv_augment_frame(old_frame, *target, sharing, seed)
    frame, _, _ = fv_augment_frame(old_frame, *oversampled, sharing, seed)
    times = lambda A, B: contract('Cij,Cjk->Cik', A, B)
    messages = (times(X_L, P_L), times(X_R, P_R)), (times(Q_L, Y_L), times(Q_R, Y_R))
    if use_jit:
        old_frame, at_target, frame, messages = tree_to_jax((old_frame, at_target, frame, messages))

    if max_passes == 0 or target == old_ranks:                                  # no alignment is wanted, or there are no new vectors
        return at_target, *messages, ()

    movements = []
    settled = lambda passes: passes >= 2 and all(np.max(np.asarray(m)) < tol for m in movements[-2:])        # passes: how many this stage has had
    by_turns = lambda passes: ('D', 'L') if passes % 2 == 0 else ('U', 'R')     # all at once they can fall into a cycle of period two

    cut = oversampled_passes                                                    # the number of the pass that cuts
    for j in range(max_passes):
        if j < cut:
            new_ranks, update = oversampled, by_turns(j)
        elif j == cut:
            new_ranks, update = target, ('D', 'U', 'L', 'R')
        else:
            new_ranks, update = target, by_turns(j - cut - 1)
        frame, movement = align_step(frame, old_frame, project(frame, hint), *new_ranks, update, sharing)
        movements.append(movement)

        if j < cut and settled(j + 1):
            cut = j + 1
        elif j > cut and settled(j - cut):
            break
    return frame, *messages, tuple(movements)
