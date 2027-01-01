# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Operations on raw (frame, coordinates) data: coordinate constructors, frame ops, residuals.

``fv_coordinates_{zeros,randn,unit,from_vector}`` build coordinate tuples for a given frame;
``fv_frame_reverse`` and the ``fv_frame_*_residual`` checkers operate on the frame alone
(``fv_centers_consistency_residual`` checks the center cores a frame can come with against it),
``fv_zero_point_frame`` builds the canonical frame at the zero tensor from a frame's structure, and
``fv_center_factors`` / ``fv_lift_factors`` derive the small per-mode factors that relate the frame
coordinates to raw core variations (the lift of the exact Riemannian Hessian).
"""
import dataclasses as dc
import math
from typing import Annotated, Callable, Literal, Optional, Sequence, Tuple, Union
import numpy as np

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types
from t3toolbox.backend.algebra.algebra_types import FRAME

__all__ = [
    'fv_coordinate_shapes',
    'fv_coordinates_from_vector',
    'fv_coordinates_zeros',
    'fv_coordinates_randn',
    'fv_coordinates_unit',
    'fv_frame_reverse',
    'fv_squash_tails',
    'fv_segment',
    'fv_concatenate',
    'fv_frame_orthogonality_residual',
    'fv_orthonormalized',
    'fv_point_cores',
    'fv_point_coordinates',
    'fv_centers_consistency_residual',
    'fv_zero_point_frame',
    'fv_center_factors',
    'LiftFactors',
    'fv_lift_factors',
]


# Constructors and the vector round-trip for T3 *coordinates* (the frame-coordinate tangent format).
#
# These cannot reuse the TuckerTensorTrain backends (t3_from_vector / t3_zeros / t3_corewise_randn):
# those derive their core shapes from (shape, tucker_ranks, tt_ranks) and build the Tucker+TT core
# layout, whereas coordinates are given their shapes directly as two families
# (tucker_coordinate_shapes, tt_coordinate_shapes).


def _coordinates_size(
        s: TypeMatch,  # a parse of coordinate_shapes and the stack
) -> int:  # the number of coordinate entries
    """``prod(stack) (sum_i nU[i] N[i] + sum_i rL[i] nD[i] rR[i+1])``."""
    d, nU, N, rL, nD, rR = s['d'], s['nU'], s['N'], s['rL'], s['nD'], s['rR']
    return math.prod(s['stack']) * (sum(nU[i] * N[i] for i in range(d))
                                  + sum(rL[i] * nD[i] * rR[i + 1] for i in range(d)))


def fv_coordinates_from_vector(
        flat: Annotated[NDArray, Spec(shape='(m,)')],  # the coordinate entries, as t3_to_vector lays them out
        coordinate_shapes: Tuple[
            Annotated[Sequence[Sequence[int]], Spec(name='tucker_coordinate_shapes', len='d', elm_value='(nU[i], N[i])')],
            Annotated[Sequence[Sequence[int]], Spec(name='tt_coordinate_shapes', len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
        ],
        stack_shape: Annotated[Sequence[int], Spec(value='stack')] = (),
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', len='d', elm_shape='stack+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
]:
    '''Rebuild coordinate cores from a 1D vector (inverse of flattening the coordinate cores).

    Each core is reshaped to ``stack_shape + core_shape``, consuming the flat vector in order
    (tucker-coordinate cores first, then tt-coordinate cores). The cores are copies: writing into one does not
    change ``flat``. The vector has exactly as many entries as the cores; another length raises ``ValueError``.
    '''
    s = match_types(fv_coordinates_from_vector, locals())
    if s['m'] != _coordinates_size(s):
        raise ValueError('fv_coordinates_from_vector: flat has length %d; it needs length %d, one entry per coordinate '
                         'entry of these shapes and this stack.' % (s['m'], _coordinates_size(s)))
    xnp, _, _ = get_backend(False, tree_contains_jax(flat))
    flat = xnp.array(flat)          # a copy
    d, stack = s['d'], s['stack']
    full = ([stack + (s['nU'][i], s['N'][i]) for i in range(d)]
            + [stack + (s['rL'][i], s['nD'][i], s['rR'][i + 1]) for i in range(d)])
    cores, o = [], 0
    for shp in full:
        n = math.prod(shp)
        cores.append(flat[o:o + n].reshape(shp))
        o += n
    return tuple(cores[:d]), tuple(cores[d:])


def fv_coordinate_shapes(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[Tuple[int, int], ...], Spec(name='tucker_coordinate_shapes', len='d', elm_value='(nU[i], N[i])')],
    Annotated[Tuple[Tuple[int, int, int], ...], Spec(name='tt_coordinate_shapes', len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
]:
    '''The coordinate shapes of a frame, without the stack: ``(nU[i], N[i])`` per Tucker coordinate and
    ``(rL[i], nD[i], rR[i+1])`` per TT coordinate.

    The backend twin of the frontend ``T3Frame.coordinate_shapes`` -- and the ONE place the
    frame-to-coordinate axis convention is written down for the ragged layer. Frame bookkeeping is
    non-obvious (the TT coordinate takes its left bond from the core itself but its right bond from the
    core's own trailing axis, which is the NEXT bond -- the gauge shift ``left[:-1]`` / ``right[1:]``
    in mask form), so open-coding these indices is how they drift. Feed the result to
    :py:func:`fv_coordinates_zeros` / :py:func:`fv_coordinates_randn`.'''
    s = match_types(fv_coordinate_shapes, locals())
    d, N, nD, nU, rL, rR = s['d'], s['N'], s['nD'], s['nU'], s['rL'], s['rR']
    tucker_coordinate_shapes = tuple((nU[i], N[i]) for i in range(d))
    tt_coordinate_shapes = tuple((rL[i], nD[i], rR[i + 1]) for i in range(d))
    return tucker_coordinate_shapes, tt_coordinate_shapes


def fv_coordinates_zeros(
        coordinate_shapes: Tuple[
            Annotated[Sequence[Sequence[int]], Spec(name='tucker_coordinate_shapes', len='d', elm_value='(nU[i], N[i])')],
            Annotated[Sequence[Sequence[int]], Spec(name='tt_coordinate_shapes', len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
        ],
        stack_shape:  Annotated[Sequence[int], Spec(value='stack')] = (),
        use_jax:      bool = False,
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', len='d', elm_shape='stack+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
]:
    '''All-zero coordinate cores of the given coordinate shapes (and stack).'''
    s = match_types(fv_coordinates_zeros, locals())
    xnp, _, _ = get_backend(False, use_jax)
    d, stack = s['d'], s['stack']
    tucker = tuple(xnp.zeros(stack + (s['nU'][i], s['N'][i])) for i in range(d))
    tt = tuple(xnp.zeros(stack + (s['rL'][i], s['nD'][i], s['rR'][i + 1])) for i in range(d))
    return tucker, tt


def fv_coordinates_randn(
        coordinate_shapes: Tuple[
            Annotated[Sequence[Sequence[int]], Spec(name='tucker_coordinate_shapes', len='d', elm_value='(nU[i], N[i])')],
            Annotated[Sequence[Sequence[int]], Spec(name='tt_coordinate_shapes', len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
        ],
        stack_shape:  Annotated[Sequence[int], Spec(value='stack')] = (),
        use_jax:      bool = False,
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', len='d', elm_shape='stack+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
]:
    '''I.i.d. standard-normal coordinate cores of the given coordinate shapes (and stack).'''
    s = match_types(fv_coordinates_randn, locals())
    d, stack = s['d'], s['stack']
    tucker = tuple(randn(*(stack + (s['nU'][i], s['N'][i])), use_jax=use_jax) for i in range(d))
    tt = tuple(randn(*(stack + (s['rL'][i], s['nD'][i], s['rR'][i + 1])), use_jax=use_jax) for i in range(d))
    return tucker, tt


def fv_coordinates_unit(
        coordinate_shapes: Tuple[
            Annotated[Sequence[Sequence[int]], Spec(name='tucker_coordinate_shapes', len='d', elm_value='(nU[i], N[i])')],
            Annotated[Sequence[Sequence[int]], Spec(name='tt_coordinate_shapes', len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
        ],
        index:        Tuple[bool, int, Sequence[int]],  # use_tt_coordinate, the site i, the index within its slot
        stack_shape:  Annotated[Sequence[int], Spec(value='stack')] = (),
        use_jax:      bool = False,
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', len='d', elm_shape='stack+(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
]:
    '''Canonical unit coordinate: all-zero cores except a single entry set to 1.

    ``index = (use_tt_coordinate, i, within_index)`` selects the family (tt if ``use_tt_coordinate``
    else tucker), the core position ``i``, and the within-core entry (broadcast over the stack). Both are counted from 0;
    one that is out of range raises ``ValueError``, a negative one too.
    '''
    s = match_types(fv_coordinates_unit, locals())
    use_tt_coordinate, i, within_index = index
    d, stack = s['d'], s['stack']
    tucker = [np.zeros(stack + (s['nU'][j], s['N'][j])) for j in range(d)]
    tt = [np.zeros(stack + (s['rL'][j], s['nD'][j], s['rR'][j + 1])) for j in range(d)]
    if len(within_index) != (3 if use_tt_coordinate else 2):
        raise ValueError('fv_coordinates_unit: the index within a %s slot has %d entries, one for each axis; got %r'
                         % (('TT', 3, within_index) if use_tt_coordinate else ('Tucker', 2, within_index)))
    cores = tt if use_tt_coordinate else tucker
    if not (0 <= i < d and all(0 <= k < size for k, size in zip(within_index, coordinate_shapes[bool(use_tt_coordinate)][i]))):
        raise ValueError('fv_coordinates_unit: the index %r is out of range; the core and the entry are counted from 0, and the shapes are %s'
                         % (index, tuple(core.shape[len(stack):] for core in cores)))
    cores[i][(Ellipsis,) + tuple(within_index)] = 1.0
    if use_jax:
        tucker = [to_jax(c) for c in tucker]
        tt = [to_jax(c) for c in tt]
    return tuple(tucker), tuple(tt)



def fv_frame_reverse(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], M[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])')],  # the old right cores
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])')],  # the old left cores
    ],
    Spec(properties='orthonormal frame if frame')
]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]; each store reversed
    '''Reverse the mode order of a T3 frame 4-tuple ``(down, up, left, right)``.

    The left and right TT families **swap roles**: reversing a left-orthogonal chain yields a
    right-orthogonal one, so the new left family is the reversed old *right* family and vice versa
    (the down-tucker family is reversed; the up family is reversed per :py:func:`tt_reverse`). The
    redundant left/right store makes this exact with no re-orthogonalization. Inverse of itself.
    '''
    match_types(fv_frame_reverse, locals())
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    rev = tt_operations.tt_reverse
    return (tuple(D.copy() for D in down_tucker_cores[::-1]),
            rev(up_tt_cores),
            rev(right_tt_cores),   # old right -> new left
            rev(left_tt_cores))    # old left  -> new right


def fv_squash_tails(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],  # unchanged
    Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(sL[i], nU[i], sR[i+1])')],
    Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(sL[i], nD[i], sL[i+1])')],
    Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(sR[i], nD[i], sR[i+1])')],
]:  # U[0] and L[0] closed on the left, U[d-1] and R[d-1] on the right
    """The frame with the closing vectors contracted into every core that carries the tensor's boundary legs:
    ``L[0]`` and ``U[0]`` on the left leg ``rL[0]``, ``R[d-1]`` and ``U[d-1]`` on the right leg ``rR[d]``.

    Each closed leg is left with size 1, as by :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_squash_tails`;
    ``'open'`` leaves a leg as it is, and the far legs ``rR[0]``, ``rL[d]`` are untouched: the result's left and right
    ranks ``sL``, ``sR`` are ``rL``, ``rR`` except ``sL[0] = 1`` at a closed left end and ``sR[d] = 1`` at a closed
    right end. Every tensor at the frame, closed with ones afterwards, is the tensor closed with the vectors before.
    On a leg wider than 1 the squashed end cores are not orthonormal. The coordinates' twin is
    :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_squash_tails`.
    """
    match_types(fv_squash_tails, locals())
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    squash = tt_operations.tt_squash_tails
    return (tuple(down_tucker_cores),
            squash(up_tt_cores, left_boundary, right_boundary),
            squash(left_tt_cores, left_boundary, 'open'),
            squash(right_tt_cores, 'open', right_boundary))


def fv_segment(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='e', elm_shape='C+(mD[i], M[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='e', elm_shape='C+(sL[i], mU[i], sR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='e', elm_shape='C+(sL[i], mD[i], sL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='e', elm_shape='C+(sR[i], mD[i], sR[i+1])')],
    ],
    Spec(properties='orthonormal frame if frame')
]:  # e = stop - start; M[i] = N[start+i], and so mD, mU, sL, sR of nD, nU, rL, rR
    """The piece of a frame at the sites ``start, ..., stop - 1``: every store sliced. A piece with no site raises
    ``ValueError``. Inverse of :py:func:`fv_concatenate`."""
    s = match_types(fv_segment, locals())
    d = s['d']
    sites = range(d)[slice(start, stop)]
    if len(sites) < 1:
        raise ValueError('fv_segment: start=%r and stop=%r select no site of the %d; a segment has at least one site.'
                         % (start, stop, d))
    return tuple(tuple(store[sites.start:sites.stop]) for store in frame)


def fv_concatenate(
        frames: Sequence[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]]
        ],  # pieces (down, up, left, right), in order, each a frame
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
    Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
    Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
]:  # the frame of the pieces: its stores joined; d is the number of sites of all the pieces
    """Join frame pieces end to end: every store concatenated (inverse of :py:func:`fv_segment`).

    At each seam both bases must agree in size: the last left core's right leg ``rL`` and the next piece's first left
    core's left leg, and the same for the right cores; the pieces must have one stack ``C``. Otherwise ``ValueError``.
    Orthonormality survives a join; a gauge or a set of centers made on the pieces separately does not.
    """
    if len(frames) < 1:
        raise ValueError('fv_concatenate: frames has no piece; give at least one frame.')
    parses = [match_types('fv_concatenate', **{'frames[%d]' % k: (f, FRAME)}) for k, f in enumerate(frames)]
    for k in range(1, len(frames)):
        before, after = parses[k - 1], parses[k]
        if after['C'] != before['C']:
            raise ValueError('fv_concatenate: frames[%d] and frames[%d] have different stacks C, %s and %s; the pieces '
                             'of one frame have one stack.' % (k - 1, k, before['C'], after['C']))
        for name, family in (('left', 'rL'), ('right', 'rR')):
            if before[family][before['d']] != after[family][0]:
                raise ValueError('fv_concatenate: at seam %d the %s basis has size %d on frames[%d] and %d on '
                                 'frames[%d]; they must agree.'
                                 % (k - 1, name, before[family][before['d']], k - 1, after[family][0], k))
    return tuple(sum((tuple(f[k]) for f in frames), ()) for k in range(4))


def fv_frame_orthogonality_residual(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:
    '''The largest deviation of a frame's cores from orthonormal, **per stack element**.

    Every core of every store, each Gram matrix against the identity: ``D[i]`` over its mode leg, ``U[i]`` over its
    two bond legs, ``L[i]`` over its left and mode legs, ``R[i]`` over its mode and right legs. Returns the max
    absolute deviation reduced over the **non-stack** axes (shape ``C``); a caller thresholds it
    (``<= atol``) for a per-element boolean orthogonality test.
    '''
    s = match_types(fv_frame_orthogonality_residual, locals())
    DD, UU, LL, RR = frame
    xnp, _, _ = get_backend(False, tree_contains_jax(frame))

    def _dev(gram, n):  # max over the two gram axes only -> keep stack (the leading '...'); an empty core is 0
        return xnp.max(xnp.abs(gram - xnp.eye(n)), axis=(-2, -1), initial=0.0)

    devs = []
    for ii in range(s['d']):
        D = DD[ii]
        U = UU[ii]
        devs.append(_dev(xnp.einsum('...io,...jo->...ij', D, D), s['nD'][ii]))
        devs.append(_dev(xnp.einsum('...iaj,...ibj->...ab', U, U), s['nU'][ii]))
        L = LL[ii]
        devs.append(_dev(xnp.einsum('...iaj,...iak->...jk', L, L), s['rL'][ii + 1]))
        R = RR[ii]
        devs.append(_dev(xnp.einsum('...iaj,...kaj->...ik', R, R), s['rR'][ii]))
    return xnp.max(xnp.stack(devs), axis=0)   # max over the checks, keep the stack C


# ---- an orthonormal frame of the same space ------------------------------------------------------------------
def _orthonormal_columns(
        M:      Annotated[NDArray, Spec(shape='C+(m, n)')],
        order:  Optional[Annotated[NDArray, Spec(tags='HOST int', shape='(m,)')]] = None,  # the rows in another order, for the QR
) -> Tuple[
    Annotated[NDArray, Spec(name='Q', shape='C+(m, q)')],
    Annotated[NDArray, Spec(name='F', shape='C+(q, n)')],
]:  # M = Q F, q = min(m, n)
    """The QR factorization whose triangular factor ``F`` has no negative number on its diagonal: orthonormal columns come back as they are, up to rounding,
    and the first columns of ``Q`` span the first columns of ``M``. Where a column depends on those before it, ``Q`` has another orthonormal vector. If the first
    columns of ``M`` are zero outside the first rows of ``order``, and are no more than these, so are those of ``Q``."""
    xnp, _, _ = get_backend(False, tree_contains_jax(M))
    order = np.arange(M.shape[-2]) if order is None else order
    Q = linalg.pinned_completion(M[..., :0], M[..., order, :], min(M.shape[-2:]))[..., np.argsort(order), :]
    return Q, xnp.triu(contractions.contract('Cmq,Cmn->Cqn', Q, M))       # its zeros exact, so that those of the next core are


def _orthonormal_core(
        G: Annotated[NDArray, Spec(shape='C+(a, j, b)')],  # a left core
        factors: Tuple[
            Annotated[NDArray, Spec(name='left',   shape='C+(a1, a)')],
            Annotated[NDArray, Spec(name='middle', shape='C+(j1, j)')],
        ],  # on its first two legs
        old: Optional[Tuple[int, int]] = None,  # of how many slots of these legs, after the factors, the old vectors are made; None: no old vectors
) -> Tuple[
    Annotated[NDArray, Spec(name='Q', shape='C+(a1, j1, q)')],
    Annotated[NDArray, Spec(name='F', shape='C+(q, b)')],
]:  # Q F = G with the factors on its legs, q = min(a1 j1, b)
    """A left core that takes the factors of the cores before it, and is made orthonormal; its own factor goes on to what follows."""
    M = contractions.contract('Cxa,Cyj,Cajb->Cxyb', *factors, G)
    new_rows = None if old is None else ~np.logical_and.outer(*(np.arange(m) < k for m, k in zip(M.shape[-3:-1], old))).reshape(-1)
    order = None if old is None else np.argsort(new_rows, kind='stable')                                 # the rows of the old slots first
    Q, F = _orthonormal_columns(M.reshape(M.shape[:-3] + (M.shape[-3] * M.shape[-2], M.shape[-1])), order)
    return Q.reshape(M.shape[:-1] + Q.shape[-1:]), F


def _end_core_in_old_slots(
        G:    Annotated[NDArray, Spec(shape='C+(a, j, b)')],                         # an end core, its outer leg last
        old:  Annotated[Tuple[int, int, int], Spec(value='(old_a, old_j, old_b)')],  # how many first slots of each leg are old
) -> Annotated[NDArray, Spec(shape='C+(a, j, b)')]:
    """The end core of an augmented frame, with zeros where an old vector has a part in the new slots."""
    a, j, b = (np.arange(size) < k for size, k in zip(G.shape[-3:], old))
    return G * (a[:, None, None] & j[:, None] | ~b)


def fv_orthonormalized(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],  # any cores
        coordinates: Optional[Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ]] = None,  # of tangents at the frame, or the centers of a base point
        old_ranks: Optional[Tuple[
            Annotated[Sequence[int], Spec(name='old_down',  value='(old_nD[0],...,old_nD[d-1])')],
            Annotated[Sequence[int], Spec(name='old_up',    value='(old_nU[0],...,old_nU[d-1])')],
            Annotated[Sequence[int], Spec(name='old_left',  value='(old_rL[0],...,old_rL[d])')],
            Annotated[Sequence[int], Spec(name='old_right', value='(old_rR[0],...,old_rR[d])')],
        ]] = None,  # of an augmented frame: the first vectors of each store, a frame of their own; None: no such frame inside
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(mD[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],
    Optional[Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(mU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(qL[i], mD[i], qR[i+1])')],
    ]],  # the coordinates of the same tensors at the new frame; None for None
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(rL[0], qL[0])')],
        Annotated[NDArray, Spec(name='X_R', shape='C+(rR[0], qR[0])')],
    ],  # the left messages:  a tangent's left environment (a, a') is (a X_L, a' X_R) for the new frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(qL[d], rL[d])')],
        Annotated[NDArray, Spec(name='Y_R', shape='C+(qR[d], rR[d])')],
    ],  # the right messages: its right environment (b', b) is (Y_L b', Y_R b)
]:  # (mD, mU, qL, qR) = compute_orthonormal_frame_ranks(N, nD, nU, rL, rR)
    '''An orthonormal frame whose space of tangents (:doc:`/tangent_space_dimension`) contains that of the frame given, coordinates carried along, and the messages
    that connect it to the environment.

    Each core is made orthonormal by a QR factorization, and its triangular factor goes to the cores that it is joined with::

        D[i] = A[i]^T D'[i]                                       A[i] to the middle legs of L[i], R[i], H[i]
        L[i] with B[i], A[i] on its first two legs  = L'[i] B[i+1]    from left to right, B[i+1] also to U[i+1], H[i+1]
        R[i] with A[i], E[i+1] on its last two legs = E[i]^T R'[i]    from right to left, E[i] also to U[i-1], H[i-1]
        U[i] with B[i], E[i+1] on its bonds         = F[i]^T U'[i]    F[i] to V[i]

    The spaces are equal where the cores have full rank within their ranks, as generic cores do; otherwise the new one is larger. The first ``k`` vectors of a
    store span what its first ``k`` spanned, also as tensors, if these are independent. An orthonormal frame comes back as it is, up to rounding.

    At the two ends there is no next core, and the factors ``B[d]`` and ``E[0]`` leave the chain as messages. Closed with ``(a, a')`` on the left and ``(b', b)`` on the
    right, the chain of a tangent (:doc:`/boundary_legs`, "The T3 of a tangent") satisfies ::

        (a, a') chain (b', b)  =  (a X_L, a' X_R) new_chain (Y_L b', Y_R b),        X_R = E[0]^T,   Y_L = B[d],   X_L and Y_R identities

    With ``a' = 0`` and ``b' = 0``, an environment that stands still, nothing changes.

    An augmented frame has an old frame in the first slots of every store, whose vectors have no part in the new slots beside them. Given its ranks as ``old_ranks``, that is
    so of the result as well, also where old vectors depend on each other: the vectors in their place are made of old slots. Of the two end cores ``L[d-1]`` and ``R[0]``,
    which enter no tangent, it need not be so of the frame given: what their old vectors have in the new slots is dropped.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> from t3toolbox.backend.algebra.tv_operations import tv_to_dense
    >>> np.random.seed(0)
    >>> randn = lambda *shapes: tuple(np.random.randn(*shape) for shape in shapes)
    >>> frame = randn((2, 4), (3, 5)), randn((1, 2, 2), (2, 2, 1)), randn((1, 2, 2), (2, 3, 1)), randn((1, 2, 2), (2, 3, 1))
    >>> coordinates = randn((2, 4), (2, 5)), randn((1, 2, 2), (2, 3, 1))
    >>> new_frame, new_coordinates, _, _ = fvo.fv_orthonormalized(frame, coordinates)
    >>> print(fvo.fv_frame_orthogonality_residual(new_frame) < 1e-12)
    True
    >>> print(np.allclose(tv_to_dense(new_frame, new_coordinates), tv_to_dense(frame, coordinates)))
    True
    '''
    s = match_types(fv_orthonormalized, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, coordinates)))
    d, C = s['d'], s['C']
    eye = lambda n: xnp.broadcast_to(xnp.eye(n, dtype=frame[0][0].dtype), C + (n, n))
    turned = lambda G: G.swapaxes(-3, -1)                                 # a right core read from its right end is a left core
    D, A = zip(*(_orthonormal_columns(D_i.swapaxes(-2, -1)) for D_i in frame[0]))
    old = lambda *legs: None if old_ranks is None else tuple(old_ranks[store][k] for store, k in legs)       # stores 0 and 2, 3: down, left and right
    left, right = frame[2:]
    if old_ranks is not None:
        left = (*left[:-1], _end_core_in_old_slots(left[-1], old((2, d - 1), (0, d - 1), (2, d))))
        right = (turned(_end_core_in_old_slots(turned(right[0]), old((3, 1), (0, 0), (3, 0)))), *right[1:])
    L, R, B, E = [None] * d, [None] * d, [eye(s['rL'][0])] + [None] * d, [None] * d + [eye(s['rR'][d])]
    for i in range(d):
        L[i], B[i + 1] = _orthonormal_core(left[i], (B[i], A[i]), old((2, i), (0, i)))
    for i in reversed(range(d)):
        R[i], E[i] = _orthonormal_core(turned(right[i]), (E[i + 1], A[i]), old((3, i + 1), (0, i)))
    U, F = zip(*(_orthonormal_core(frame[1][i].swapaxes(-2, -1), (B[i], E[i + 1]), old((2, i), (3, i + 1))) for i in range(d)))
    new_frame = tuple(D_i.swapaxes(-2, -1) for D_i in D), tuple(U_i.swapaxes(-2, -1) for U_i in U), tuple(L), tuple(turned(R_i) for R_i in R)
    new_coordinates = None
    if coordinates is not None:
        V, H = coordinates
        new_coordinates = (tuple(contractions.contract('Cxc,KCco->KCxo', F[i], V[i]) for i in range(d)),
                           tuple(contractions.contract('Cxa,Cyj,Czb,KCajb->KCxyz', B[i], A[i], E[i + 1], H[i]) for i in range(d)))
    return new_frame, new_coordinates, (B[0], E[0].swapaxes(-2, -1)), (B[d], E[d])


# ---- the point, from the frame and its centers ---------------------------------------------------------------
def fv_point_cores(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],  # D
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(rG[i], nD[i], rG[i+1])')],
]:  # tt_cores: L[0], ..., L[d-2], Hc[d-1]; rG[i] = rL[i] for i < d, rG[d] = rR[d]
    '''The point's cores in left-canonical form: Tucker cores ``D``, TT cores ``L[0], ..., L[d-2], Hc[d-1]``.

    The last TT center in its slot, with the left cores before it, is the point itself::

            rL0        rL1              rL(d-1)          rRd
         ------ L0 ------ L1 -- ... -- ------- Hc(d-1) ------
                |         |                    |
                D0        D1                   D(d-1)

    The boundary legs ``rL0`` and ``rRd`` are kept. What must hold: the centers belong to the frame
    (:py:func:`fv_centers_consistency_residual`); this function checks nothing.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.t3_conversions as t3c
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> bool(np.allclose(t3c.t3_to_dense(fvo.fv_point_cores(frame, centers)), x.to_dense()))
    True
    '''
    match_types(fv_point_cores, locals())
    down_tucker_cores, _up_tt_cores, left_tt_cores, _right_tt_cores = frame
    _Vc, Hc = centers
    return tuple(down_tucker_cores), tuple(left_tt_cores[:-1]) + (Hc[-1],)


def fv_point_coordinates(
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', space='X', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_coordinates',     space='X', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='gauged')
]:  # zero, except Hc[d-1] in the last of the TT coordinates
    '''The point as coordinates at its own frame: zero in every slot except the last TT slot, which holds
    ``Hc[d-1]``.

    These coordinates are gauged (the last TT slot has no gauge condition), and their tangent's tensor is the
    point. So ``v + x`` is the tangent whose coordinates are those of ``v`` plus these, and the coordinate norm
    is ``||x||`` at an orthogonal frame.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> bool(np.allclose(tvo.tv_to_dense(frame, fvo.fv_point_coordinates(centers)), x.to_dense()))
    True
    '''
    match_types(fv_point_coordinates, locals())
    Vc, Hc = centers
    xnp, _, _ = get_backend(False, tree_contains_jax(centers))
    return (tuple(xnp.zeros_like(V) for V in Vc),
            tuple(xnp.zeros_like(H) for H in Hc[:-1]) + (Hc[-1],))


# ---- the consistency residuals: norms of differences of T3s, through the cores ---------------------------------
# Four of the helpers below repeat a few lines that live in modules this one cannot import without an import
# cycle (t3_linalg and geometry reach fv_operations through ranks and sharing; tests/test_import_graph.py). Each
# names its twin: a change to one is to be made to the other.

def _tucker_down_factors(
        tucker_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(n[i], N[i])')],
) -> Annotated[Tuple[NDArray, ...], Spec(name='R', len='d', elm_shape='C+(x[i], n[i])')]:  # x[i] = min(n[i], N[i])
    """The factor ``R[i]`` of each Tucker core, ``B[i] = R[i]^T Q[i]`` with ``Q[i]`` of orthonormal rows. A T3
    whose TT cores have absorbed ``R`` (:py:func:`_tt_absorb_down_factors`) is ``Q`` under a TT, so its norm is
    the TT's, and two T3s on the same Tucker cores differ by the difference of their two TTs. One SVD of a
    ``Ni x ni`` matrix per site: the only cost here that grows with the mode sizes, and it grows linearly.

    Twin: ``t3_orthogonalization._down_orthogonalize_tucker_cores_step`` (which also returns ``Q`` and absorbs)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(tucker_cores))
    factors = []
    for B_io in tucker_cores:
        _U_ox, R_xi = linalg._orthonormal_and_remainder(B_io.swapaxes(-1, -2))
        factors.append(R_xi)
    return tuple(factors)


def _tt_absorb_down_factors(
        tt_cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        factors:   Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(x[i], n[i])')],  # R; from _tucker_down_factors
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(r[i], x[i], r[i+1])')]:
    """Each TT core with its Tucker core's factor on the Tucker edge."""
    xnp, _, _ = get_backend(False, tree_contains_jax((tt_cores, factors)))
    return tuple(xnp.einsum('...aib,...xi->...axb', G_aib, R_xi) for G_aib, R_xi in zip(tt_cores, factors))


def _tt_left_orthogonal_form(
        tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], x[i], r[i+1])')],  # any end bonds (tails)
) -> Annotated[
    Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(q[i], x[i], q[i+1])')
]:  # left-orthogonal, q[0] = q[d] = 1; the last core carries the norm
    """The same TT in left-orthogonal form, with the tails summed (a tail stands for a sum over its index):
    every core but the last then has unit scale, and the last one's norm is the norm of the tensor. A stack element in
    which the products overflow has nan in its last core: numpy's SVD can run forever on a matrix with an inf, so the
    element is swept on as zeros.

    Twin: ``tt_orthogonalization.tt_left_orthogonalize``, which has no such guard."""
    xnp, _, _ = get_backend(False, tree_contains_jax(tt_cores))
    tt_cores = list(tt_cores)
    tt_cores[0] = xnp.sum(tt_cores[0], axis=-3, keepdims=True)     # the left tail, summed
    tt_cores[-1] = xnp.sum(tt_cores[-1], axis=-1, keepdims=True)   # the right tail, summed
    n_stack = tt_cores[0].ndim - 3
    finite_C = xnp.ones(tt_cores[0].shape[:n_stack], dtype=bool)
    for ii in range(len(tt_cores) - 1):
        finite_here_C, ((G_axb,),) = _zero_stack_elements_that_are_not_finite(((tt_cores[ii],),), n_stack)
        finite_C = finite_C & finite_here_C
        a, x, b = G_axb.shape[-3:]
        U, R = linalg._orthonormal_and_remainder(G_axb.reshape(G_axb.shape[:-3] + (a * x, b)))
        tt_cores[ii] = U.reshape(G_axb.shape[:-1] + U.shape[-1:])
        tt_cores[ii + 1] = xnp.einsum('...xj,...jbk->...xbk', R, tt_cores[ii + 1])
    tt_cores[-1] = xnp.where(finite_C[..., None, None, None], tt_cores[-1], xnp.full_like(tt_cores[-1], xnp.nan))
    return tuple(tt_cores)


def _with_legs_in_the_modes(
        tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], x[i], r[i+1])')],
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(q[i], y[i], q[i+1])')]:  # q[0] = q[d] = 1
    """The same TT with its boundary legs open: each is moved into the mode axis of its end core, so that the tensor keeps them."""
    cores = list(tt_cores)
    C, (a, x, b) = cores[0].shape[:-3], cores[0].shape[-3:]
    cores[0] = cores[0].reshape(C + (1, a * x, b))
    a, x, b = cores[-1].shape[-3:]
    cores[-1] = cores[-1].reshape(C + (a, x * b, 1))
    return tuple(cores)


def _tt_left_orthogonal_norm(
        tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],  # left-orthogonal, end bonds 1
) -> Annotated[NDArray, Spec(shape='C')]:
    """The norm of a TT in left-orthogonal form: the Frobenius norm of its last core, per stack element. The
    core is divided by its largest magnitude before it is squared, so the norm overflows only where it is not
    representable (a plain sum of squares overflows from ``1.8e19`` in float32; a denominator that overflowed
    to ``inf`` would make a residual read 0).

    Twin: ``geometry.t3_left_orthogonal_norm_sq`` (the square, by a plain sum of squares)."""
    last_aib = tt_cores[-1]
    xnp, _, _ = get_backend(False, tree_contains_jax(last_aib))
    largest = linalg._largest_magnitude(last_aib, 3)             # 1 for a zero core, whose norm is then 0
    scaled_aib = last_aib / largest
    return largest[..., 0, 0, 0] * xnp.sqrt(xnp.sum(scaled_aib * scaled_aib, axis=(-3, -2, -1)))


def _tt_core_direct_sum(
        A_aib:  Annotated[NDArray, Spec(shape='C+(a0, n, a1)')],
        B_aib:  Annotated[NDArray, Spec(shape='C+(b0, n, b1)')],
) -> Annotated[NDArray, Spec(shape='C+(a0+b0, n, a1+b1)')]:  # A in the leading block of both bonds, B in the trailing one
    """The block-diagonal TT core ``[[A, 0], [0, B]]`` over the two bonds: the core of the sum of two TTs.

    Twin: the TT cores of ``t3_linalg.t3_add`` (which also stacks the Tucker cores)."""
    xnp, _, _ = get_backend(False, tree_contains_jax((A_aib, B_aib)))
    C, n = A_aib.shape[:-3], A_aib.shape[-2]
    dtype = xnp.result_type(A_aib, B_aib)
    Z_upper = xnp.zeros(C + (A_aib.shape[-3], n, B_aib.shape[-1]), dtype=dtype)
    Z_lower = xnp.zeros(C + (B_aib.shape[-3], n, A_aib.shape[-1]), dtype=dtype)
    return xnp.concatenate([xnp.concatenate([A_aib, Z_upper], axis=-1),
                            xnp.concatenate([Z_lower, B_aib], axis=-1)], axis=-3)


def _tt_difference_norm(
        x_tt:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(a[i], x[i], a[i+1])')],  # left-orthogonal, end bonds 1
        y_tt:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(b[i], x[i], b[i+1])')],  # left-orthogonal, end bonds 1
) -> Annotated[NDArray, Spec(shape='C')]:  # ||TT(x) - TT(y)||
    """``||TT(x) - TT(y)||`` of two TTs in left-orthogonal form (:py:func:`_tt_left_orthogonal_form`), per
    stack element, without a dense tensor: the difference is the TT of the block-diagonal cores, and its norm is
    read off its last core after one more left orthogonalization.

    Accurate to rounding level of ``||x|| + ||y||``, where ``<x,x> - 2<x,y> + <y,y>`` would keep half the
    digits. This holds whatever the gauges of the two terms: an orthogonalization step is accurate relative to each
    column of the matrix it factors, and each column holds one of the terms."""
    difference = tuple(_tt_core_direct_sum(x_tt[ii], -y_tt[ii] if ii == 0 else y_tt[ii]) for ii in range(len(x_tt)))
    return _tt_left_orthogonal_norm(_tt_left_orthogonal_form(difference))


def _zero_stack_elements_that_are_not_finite(
        families:  Sequence[Sequence[NDArray]],  # tuples of cores, elm_shape=C+(core axes)
        n_stack:   int,                          # len(C)
) -> Tuple[
    Annotated[NDArray, Spec(name='finite_C', tags='bool', shape='C')],  # True where every core of the element is finite
    Tuple[Tuple[NDArray, ...], ...],                                    # the families, the cores of the other stack
                                                                        #   elements set to zero
]:
    """The guard that lets a checker return instead of raising (or hanging): numpy's SVD raises on a matrix
    with a ``nan`` and can run forever on one with an ``inf``. A stack element with a core that is not finite
    is checked as zeros, and its residual is then set to ``nan`` by the caller."""
    xnp, _, _ = get_backend(False, tree_contains_jax(families))
    finite_C = xnp.all(xnp.stack([xnp.all(xnp.isfinite(core), axis=tuple(range(n_stack, core.ndim)))
                                  for family in families for core in family]), axis=0)

    def clean(core):
        keep = finite_C.reshape(finite_C.shape + (1,) * (core.ndim - n_stack))
        return xnp.where(keep, core, xnp.zeros_like(core))

    return finite_C, tuple(tuple(clean(core) for core in family) for family in families)


def _nan_unless_both_are_finite(
        error:  Annotated[NDArray, Spec(shape='C')],  # the norm of a difference (or the largest of several)
        norm:   Annotated[NDArray, Spec(shape='C')],  # the norm of the reference tensor
) -> Annotated[NDArray, Spec(shape='C+(2,)')]:  # (error, norm) along the last axis
    """The two side by side, and ``nan`` for both where either is not finite: a tensor whose norm is not representable in the dtype, or a sweep that
    overflowed. So ``error <= rtol * norm`` is not passed there, as it would be under a norm of ``inf``."""
    xnp, _, _ = get_backend(False, tree_contains_jax((error, norm)))
    both = xnp.stack([error, norm], axis=-1)
    return xnp.where(xnp.all(xnp.isfinite(both), axis=-1, keepdims=True), both, xnp.full_like(both, xnp.nan))


def _per_stack_element_if_the_svd_fails(
        residual_of: Callable[[Sequence[Sequence[NDArray]]], Annotated[NDArray, Spec(shape='C+E')]],  # of the families

        families:  Sequence[Sequence[NDArray]],  # tuples of cores, elm_shape=C+(core axes), all finite
        n_stack:   int,                          # len(C)

        value_shape: Annotated[Tuple[int, ...], Spec(value='E')] = (),  # of what residual_of gives for one stack element
) -> Annotated[NDArray, Spec(shape='C+E')]:
    """``residual_of(families)``; and, where numpy's SVD raises on it (one that does not converge), the same one stack
    element at a time, with ``nan`` for the elements it raises on and the residual for the others. jax raises nothing and
    gives ``nan`` for such an element by itself, so the two backends agree. Host numpy on the failure path: only numpy
    raises."""
    try:
        return residual_of(families)
    except np.linalg.LinAlgError:
        C = families[0][0].shape[:n_stack]
        out = np.full(C + value_shape, np.nan, dtype=families[0][0].dtype)
        if C == ():
            return out
        for c in np.ndindex(*C):
            try:
                out[c] = residual_of(tuple(tuple(core[c] for core in family) for family in families))
            except np.linalg.LinAlgError:
                pass
        return out


def _centers_residual_of(
        families: Tuple[
            Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]
        ],  # (D, L[:d-1], R[1:], U or (), Vc or (), Hc), every core finite; () = not given
) -> Annotated[NDArray, Spec(shape='C+(2,)')]:  # (error, norm) along the last axis
    """The centers' error and the point's norm on finite cores (:py:func:`fv_centers_consistency_residual`)."""
    DD, LL, RR, UU, Vc, Hc = families
    d = len(DD)
    xnp, _, _ = get_backend(False, tree_contains_jax(families))
    factors = _tucker_down_factors(DD)
    point_tt = tuple(LL) + (Hc[-1],)                                    # the point's TT cores (fv_point_cores)
    P_absorbed = _tt_absorb_down_factors(point_tt, factors)
    R_absorbed = (None,) + _tt_absorb_down_factors(RR, factors[1:])    # R_absorbed[j] stands over site j >= 1
    form = lambda chain: _tt_left_orthogonal_form(_with_legs_in_the_modes(chain))       # the tensors with their legs open
    size = lambda B: xnp.max(xnp.abs(B), axis=(-2, -1), keepdims=True, initial=0.0)     # C+(1, 1); 0 for a zero core
    base_point = form(P_absorbed)
    nums = []
    for ii in range(d):
        if len(Vc) > 0:   # Vc[i] under U[i]; L over D to the left, R over D to the right
            # one factor for the two Tucker cores of site i, so that both terms stand on one Tucker basis there
            # (each brought to unit scale first and the scale given back after: a factorization is backward stable
            # in the norm of the whole matrix, and Vc[i] has the scale of the tensor where D[i] has scale one)
            nU = Vc[ii].shape[-2]
            scale_V, scale_D = linalg._largest_magnitude(Vc[ii], 2), linalg._largest_magnitude(DD[ii], 2)   # C+(1, 1); 1 for a zero core
            R_xk = _tucker_down_factors((xnp.concatenate([Vc[ii] / scale_V, DD[ii] / scale_D], axis=-2),))[0]
            U_axb = xnp.einsum('...aub,...xu->...axb', UU[ii], R_xk[..., :nU]) * size(Vc[ii])[..., None]     # a zero core gives exact zeros
            P_axb = xnp.einsum('...aib,...xi->...axb', point_tt[ii], R_xk[..., nU:]) * size(DD[ii])[..., None]
            with_Vc = form(P_absorbed[:ii] + (U_axb,) + R_absorbed[ii + 1:])
            base_at_site = form(P_absorbed[:ii] + (P_axb,) + P_absorbed[ii + 1:])
            nums.append(_tt_difference_norm(with_Vc, base_at_site))
        if ii < d - 1:    # Hc[i] over D[i]; L over D to the left, R over D to the right (the last is the point)
            Hc_axb = _tt_absorb_down_factors((Hc[ii],), (factors[ii],))[0]
            with_Hc = form(P_absorbed[:ii] + (Hc_axb,) + R_absorbed[ii + 1:])
            nums.append(_tt_difference_norm(with_Hc, base_point))
    norm = _tt_left_orthogonal_norm(base_point)
    if not nums:          # d = 1 and no Vc: the one center is the point, and there is nothing to compare
        return _nan_unless_both_are_finite(xnp.zeros_like(norm), norm)
    return _nan_unless_both_are_finite(xnp.max(xnp.stack(nums), axis=0), norm)


def fv_centers_consistency_residual(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        centers: Tuple[
            Optional[Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')]],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='error', shape='C')],
    Annotated[NDArray, Spec(name='norm',  shape='C')],
]:
    '''How far the centers ``(Vc, Hc)`` are from being coordinate vectors of one point at the frame: the largest
    mismatch of their tensors, and the norm of the point to compare it with, per stack element.

    The point is ``P``, the T3 of the point's cores (:py:func:`fv_point_cores`: ``L[0], ..., L[d-2]`` over
    ``D``, then ``Hc[d-1]`` over ``D[d-1]``). Each center alone in its slot must give ``P``: for every site ``i``,

    - ``T_V[i]``: ``Vc[i]`` under ``U[i]`` at site ``i``, ``L[j]`` over ``D[j]`` at the sites ``j < i`` and
      ``R[j]`` over ``D[j]`` at the sites ``j > i``;
    - ``T_H[i]``: ``Hc[i]`` over ``D[i]`` at site ``i``, the same cores at the other sites.

    The two results are::

        error = max over i of  ||T_V[i] - P||  and, for i < d-1,  ||T_H[i] - P||
        norm  = ||P||

    ``T_H[d-1]`` is ``P`` itself. ``Hc`` is required and ``Vc`` may be ``None``, and is then not checked. The
    sampling engine reads the point's probe values through ``Vc`` (``z[i] = eta[i] Vc[i]``); consistent Tucker
    centers make that the value of the point itself. The centers
    :py:func:`~t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations` returns beside its frame are
    consistent by construction. A checker: it returns the numbers and never raises on their value; a caller
    compares, ``error <= atol + rtol * norm``.

    **No dense tensor is formed.** Each ``T_V[i]`` and ``T_H[i]`` is a T3 sharing its Tucker cores with ``P`` away
    from site ``i``, so each Tucker core is factored once (``D[i] = R[i]^T Q[i]``, ``Q[i]`` of orthonormal rows) and
    its factor absorbed into the TT core above it (at site ``i`` the two Tucker cores ``Vc[i]`` and ``D[i]`` are
    factored together, so both terms stand on one basis there). Each TT is brought to left-orthogonal form; the
    difference of two is the TT of the block-diagonal cores, whose norm is read off its last core after one more
    left orthogonalization. On centers the library built ``error / norm`` is at rounding level, about ``1e-14`` in
    float64 and ``1e-6`` in float32, whatever the norm; of the zero tensor both are 0.

    **Cost.** Up to ``2 d - 1`` differences, each two or three left orthogonalizations of a TT of ``d`` cores
    (one of them at doubled ranks), so the work grows like ``d**2``. In the mode sizes it is linear (SVDs of the
    Tucker cores).

    Any cores are accepted: nothing here assumes the frame is orthogonal. The tensors are
    compared with their boundary legs open: a point is what it is whatever closes it later. Where the numbers cannot be had both are ``nan``, which fails every comparison, and never
    0: for a stack element with a ``nan`` or an ``inf`` in a core that is read; where a norm is not representable in
    the dtype; and where the orthogonalization overflows or fails. The other stack elements keep their residual.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_constructors as t3c
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> np.random.seed(0)
    >>> x = t3c.t3_corewise_randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1))
    >>> frame, (Vc, Hc) = fvc.t3_orthogonal_representations(x)
    >>> error, norm = fvo.fv_centers_consistency_residual(frame, (Vc, Hc))
    >>> bool(error < 1e-12 * norm)
    True

    A center that belongs to another point is caught, in whichever family it sits:

    >>> error, norm = fvo.fv_centers_consistency_residual(frame, ((Vc[0], 1.5 * Vc[1], Vc[2]), Hc))
    >>> bool(np.isclose(error / norm, 0.5))
    True
    >>> error, norm = fvo.fv_centers_consistency_residual(frame, (None, (1.5 * Hc[0], Hc[1], Hc[2])))
    >>> bool(np.isclose(error / norm, 0.5))
    True
    '''
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    Vc, Hc = centers
    if Hc is None:
        raise ValueError('centers = (Vc, None): the TT centers Hc are required (the point is read through Hc[d-1])')
    s = match_types(fv_centers_consistency_residual, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, centers)))
    n_stack = len(s['C'])
    # the families that are read; with no Vc, Vc and the up store are ()
    read = (down_tucker_cores, tuple(left_tt_cores[:-1]), tuple(right_tt_cores[1:]),
            () if Vc is None else up_tt_cores, () if Vc is None else Vc, Hc)
    finite_C, families = _zero_stack_elements_that_are_not_finite(read, n_stack)
    both = _per_stack_element_if_the_svd_fails(_centers_residual_of, families, n_stack, (2,))
    both = xnp.where(finite_C[..., None], both, xnp.full_like(both, xnp.nan))
    return both[..., 0], both[..., 1]


# --------------------------------------------------------------------------------------------------
# The canonical zero-point frame (the default Newton reference; docs/fitting_and_optimization.md §5)
# --------------------------------------------------------------------------------------------------
ZERO_FRAME_SEED = 0   # the Haar draws' seed: a fixed CONVENTION, not a tunable


def _identity_prefix(
        rows:  int,
        cols:  int,
) -> Annotated[NDArray, Spec(tags='HOST float', shape='(rows, cols)')]:  # float64; ones on the leading diagonal
    """The ``rows x cols`` matrix with ones on its leading diagonal -- orthonormal rows when
    ``rows <= cols``, orthonormal columns when ``rows >= cols``."""
    out = np.zeros((rows, cols))
    k = min(rows, cols)
    out[np.arange(k), np.arange(k)] = 1.0
    return out


def _haar_rows(
        n:     int,  # the number of rows (the group's Tucker rank), n <= N
        N:     int,  # the mode size
        key:   int,  # the stream key: the group's first mode index
        seed:  int,
) -> Annotated[NDArray, Spec(tags='HOST float', shape='(n, N)')]:  # float64; orthonormal rows, Haar, sign-fixed
    """``n`` Haar-distributed orthonormal rows in ``R^N``, from the keyed legacy stream
    ``RandomState([seed, key])`` -- rank-independent and nested by construction (see
    :py:func:`fv_zero_point_frame`)."""
    G = np.random.RandomState([seed, key]).standard_normal((n, N))   # row-major: row j is the same for every n > j
    Q, R = np.linalg.qr(G.T)                                         # reduced QR, Q: (N, n)
    return (Q * np.where(np.diag(R) >= 0, 1.0, -1.0)).T              # sign-fixed: unique given G


def _zero_point_stream_keys(
        N:       Annotated[Sequence[int], Spec(len='d')],
        nD:      Annotated[Sequence[int], Spec(len='d')],
        nU:      Annotated[Sequence[int], Spec(len='d')],
        rL:      Annotated[Sequence[int], Spec(len='d+1')],
        rR:      Annotated[Sequence[int], Spec(len='d+1')],
        groups:  Tuple[Tuple[int, ...], ...],
        who:     str,
) -> Annotated[Tuple[int, ...], Spec(len='d')]:  # of each mode, the first mode of its group
    """The keys of the Haar streams. Ranks that no orthonormal frame has, or that differ in a group, raise ``ValueError``."""
    key = list(range(len(N)))
    for group in groups:
        if len({(nD[i], N[i]) for i in group}) != 1:
            raise ValueError("%s: sharing group %r has unequal Tucker-factor shapes %r; a "
                             "shared factor needs one (rank, size) per group"
                             % (who, tuple(group), [(nD[i], N[i]) for i in group]))
        for i in group:
            key[i] = min(group)

    for i in range(len(N)):                                # structural: the shapes must admit an orthonormal frame
        admissible = (nD[i] <= N[i] and nU[i] <= rL[i] * rR[i + 1]
                      and rL[i + 1] <= rL[i] * nD[i]
                      and rR[i] <= nD[i] * rR[i + 1])
        if not admissible:
            raise ValueError("%s: the template's core shapes at mode %d admit no orthonormal "
                             "frame (down %r, up %r, left %r, right %r)"
                             % (who, i, (nD[i], N[i]), (rL[i], nU[i], rR[i + 1]), (rL[i], nD[i], rL[i + 1]),
                                (rR[i], nD[i], rR[i + 1])))
    return tuple(key)


def fv_zero_point_frame(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='(rR[i], nD[i], rR[i+1])')],
        ],  # no stack: a limitation
        groups:  Tuple[Tuple[int, ...], ...] = (),  # sharing partition (canonical_groups); () = unshared
        seed:    int = ZERO_FRAME_SEED,             # the Haar stream seed: a fixed convention
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='(nD[i], N[i])')],            # seeded Haar rows
        Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='(rL[i], nU[i], rR[i+1])')],  # orthonormal
        Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='(rL[i], nD[i], rL[i+1])')],  # left-orthogonal
        Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='(rR[i], nD[i], rR[i+1])')],  # right-orthogonal
    ],
    Spec(properties='orthonormal frame')
]:  # down: one Haar draw per group; up, left, right: identity-prefix
    '''The canonical orthonormal frame **at the zero tensor**, with ``frame``'s structure (its core shapes).

    At ``X = 0`` every orthonormal completion is a valid frame, and the Riemannian gradient's norm there
    depends on which one is chosen. This function fixes the choice by a convention, so that the zero-tensor
    gradient norm -- the default Newton reference of ``backend.optimization.optimizers.newton_cg``
    (``g0_reference='zero'``) -- is a deterministic number. Only the frame's **shapes** are read; its values
    are not, so any frame with the right ranks gives the same result.

    The construction:

    - **Tucker factors** (``down``): per sharing group ``g`` (an unshared mode is its own group), with key
      ``k_g = min(g)``, draw ``G = RandomState([seed, k_g]).standard_normal((n_g, N_g))``, take the
      sign-fixed reduced QR of ``G.T``, and set ``D_g = Q.T``: Haar-distributed orthonormal rows, the same
      array for every mode of the group.
    - **TT cores** (``up`` / ``left`` / ``right``): identity prefixes -- exactly orthonormal, no draw. The ``k``-th vector of
      ``up`` is the ``k``-th unit vector of its ``(rL, rR)`` legs, that of ``left`` of its ``(rL, nD)`` legs and that of ``right`` of
      its ``(nD, rR)`` legs, the last leg running fastest. The end
      cores ``left[d-1]`` and ``right[0]`` are the unit cores that the orthogonal representation gives the zero
      tensor. The point is the zero tensor through its centers, which are zero.

    Three properties follow, and are what the reference relies on:

    - **Rank independence.** Each group draws from its own keyed stream, so changing one mode's rank or
      size leaves every other mode's factor bit-identical.
    - **Nesting.** QR column ``j`` depends only on draw rows ``<= j``, so the factor at rank ``r`` is the
      leading ``r``-row block of the factor at rank ``r + 1``: across rank-continuation levels the
      reference frames are nested subspaces.
    - **Layer independence.** The uniform twin
      (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_zero_point_frame`) builds the same real blocks, so
      the reference is identical on the ragged and uniform layers.

    **Why Haar, and only for the Tucker factors.** The Tucker factor is the only part of the frame that
    meets the data. A coordinate-aligned factor (an identity prefix, or LAPACK's completion of a zero core)
    gives a reference of **exactly zero** whenever the data have no energy on its leading coordinates; a
    Haar factor is generic. The TT cores act on rank indices, which carry no data orientation. The seed is a
    convention, not a parameter worth tuning: another seed moves the reference by an O(1) factor, which is
    harmless for a relative stopping test. ``RandomState``'s legacy stream is frozen across numpy versions;
    the QR is reproducible to ~1e-15 across BLAS builds.

    The result has the template's dtype and backend (numpy or jax, inferred). The draws themselves are
    host numpy by design -- a convention, not data. A template has no stack, a limitation: the
    zero-point frame exists for the optimizers' reference, and the optimizers take a point with no stack.

    Examples
    --------
    The zero-point frame of a rank-``(2, 3, 2)`` structure is orthonormal, sits at the zero tensor, and
    copies the template's core shapes:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.t3_conversions as t3c
    >>> def structure(tucker_ranks, tt_ranks):       # any frame with these ranks; only its shapes are read
    ...     x = t3.TuckerTensorTrain.zeros((5, 6, 7), tucker_ranks, tt_ranks)
    ...     return fvc.t3_orthogonal_representations(x.data)[0]
    >>> template = structure((2, 3, 2), (1, 2, 2, 1))
    >>> down, up, left, right = fvo.fv_zero_point_frame(template)
    >>> print([u.shape for u in down], [g.shape for g in left])
    [(2, 5), (3, 6), (2, 7)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    >>> bool(fvo.fv_frame_orthogonality_residual((down, up, left, right)) < 1e-14)
    True

    Nested across ranks, and independent of the other modes' ranks:

    >>> down_more = fvo.fv_zero_point_frame(structure((3, 3, 2), (1, 3, 2, 1)))[0]
    >>> bool(np.allclose(down_more[0][:2], down[0]))       # mode 0 at rank 3 extends mode 0 at rank 2
    True
    >>> bool(np.array_equal(down_more[2], down[2]))        # mode 2 is untouched by mode 0's rank
    True

    With sharing, one factor per group:

    >>> template = fvc.t3_orthogonal_representations(
    ...     t3.TuckerTensorTrain.zeros((6, 6, 7), (3, 3, 2), (1, 3, 2, 1)).data)[0]
    >>> down_shared = fvo.fv_zero_point_frame(template, groups=((0, 1), (2,)))[0]
    >>> bool(np.array_equal(down_shared[0], down_shared[1]))
    True
    '''
    s = match_types(fv_zero_point_frame, locals())
    down = frame[0]
    d, N, nD, nU, rL, rR = s['d'], s['N'], s['nD'], s['nU'], s['rL'], s['rR']
    key = _zero_point_stream_keys(N, nD, nU, rL, rR, groups, 'fv_zero_point_frame')

    xnp, _, _ = get_backend(False, tree_contains_jax(frame))
    dtype = down[0].dtype

    drawn = {}                                             # one cast Haar factor per group, replicated
    for i in range(d):
        if key[i] not in drawn:
            drawn[key[i]] = xnp.asarray(_haar_rows(nD[i], N[i], key[i], seed), dtype=dtype)
    down_out = tuple(drawn[key[i]] for i in range(d))

    up_out, left_out, right_out = [], [], []
    for i in range(d):
        U = np.moveaxis(_identity_prefix(nU[i], rL[i] * rR[i + 1]).reshape(nU[i], rL[i], rR[i + 1]), 0, 1)   # orthonormal over nU
        L = _identity_prefix(rL[i] * nD[i], rL[i + 1]).reshape(rL[i], nD[i], rL[i + 1])
        R = _identity_prefix(rR[i], nD[i] * rR[i + 1]).reshape(rR[i], nD[i], rR[i + 1])
        up_out.append(xnp.asarray(U, dtype=dtype))
        left_out.append(xnp.asarray(L, dtype=dtype))
        right_out.append(xnp.asarray(R, dtype=dtype))
    return down_out, tuple(up_out), tuple(left_out), tuple(right_out)


# --------------------------------------------------------------------------------------------------
# The frame's center factors, and the lift factors of the exact Riemannian Hessian
# --------------------------------------------------------------------------------------------------
def fv_center_factors(
        frame: Annotated[
            Tuple[
                Annotated[RaggedOrUniform, Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[RaggedOrUniform, Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[RaggedOrUniform, Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='S^T', len='d',   elm_shape='C+(nU[i], nD[i])')],      # the Tucker factors
    Annotated[Tuple[NDArray, ...], Spec(name='T',   len='d-1', elm_shape='C+(rL[i+1], rR[i+1])')],  # the bond factors
]:
    '''The Tucker factors ``S_i^T = <U_i, Hc_i>`` and the bond factors ``T_i = <L_i, Hc_i>`` of a point at its
    frame: each one contraction of a frame core with the TT center at its own site.

    - ``S_i^T`` contracts the two bond legs, a ``nUi x nDi`` matrix. The point's Tucker center is
      ``Vc_i = S_i^T D_i``, and the singular values of ``S_i`` are the mode-``i`` Tucker singular values of the
      point ``X``; so ``||X|| = ||S_0^T||_F``.
    - ``T_i`` (``i <= d-2``) contracts the left and mode legs, a ``rL(i+1) x rR(i+1)`` matrix at bond ``i+1``:
      ``Hc_i = L_i T_i``, and its singular values are the TT singular values of ``X`` at that bond.

    What must hold: the identities need an orthogonal frame and its own centers (as
    :py:func:`~t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations` returns them); the function
    checks neither. Of the centers only ``Hc`` is read. The boundary legs may be of any size. Polymorphic: the frame
    and centers may also be uniform supercores (``(d,)+C+(...)``), indexed per mode, as the uniform shared companion
    passes them. The consumers are the shared companion
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_shared_frame_data`) and the exact Hessian's lift
    (:py:func:`fv_lift_factors`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> tucker_factors_T, bond_factors = fvo.fv_center_factors(frame, centers)
    >>> print([S.shape for S in tucker_factors_T], [T.shape for T in bond_factors])
    [(2, 2), (3, 3), (2, 2)] [(2, 2), (2, 2)]
    >>> X = x.to_dense()
    >>> X1 = np.moveaxis(X, 1, 0).reshape(6, -1)                        # the mode-1 matricization
    >>> s_tucker = np.linalg.svd(tucker_factors_T[1], compute_uv=False)
    >>> print(np.allclose(s_tucker, np.linalg.svd(X1, compute_uv=False)[:3]))
    True
    >>> s_bond = np.linalg.svd(bond_factors[1], compute_uv=False)       # bond 2: modes (0,1) | (2,)
    >>> print(np.allclose(s_bond, np.linalg.svd(X.reshape(30, 7), compute_uv=False)[:2]))
    True
    '''
    s = match_types(fv_center_factors, locals())
    d = s['d']
    _down_tucker_cores, up_tt_cores, left_tt_cores, _right_tt_cores = frame
    _Vc, Hc = centers
    tucker_factors_T = tuple(contractions.contract('Caxb,Caub->Cxu', up_tt_cores[ii], Hc[ii]) for ii in range(d))
    bond_factors = tuple(contractions.contract('Caib,Caic->Cbc', left_tt_cores[ii], Hc[ii]) for ii in range(d - 1))
    return tucker_factors_T, bond_factors


@dc.dataclass(frozen=True, eq=False)   # eq=False -> identity hash/eq: array fields (the SharedFrameData precedent)
class LiftFactors:
    '''The per-frame factors of the lift ``L`` from frame coordinates to raw core variations, built by
    :py:func:`fv_lift_factors` (never stored on a frame).

    Every array field carries the frame stack ``C`` leading; as a jax pytree all of them are LEAVES, so a
    new frame -- or a new damping -- changes leaf values only, never a compilation key. ``eps`` is the
    ABSOLUTE damping actually used (``C``-shaped), kept beside the factors so the lift and its transpose
    cannot disagree about it.

    **Shared (tied) points.** :py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors` adds the frame's
    SF-T3 companion (``shared_data``, whose sharing partition stays static structure under jax) and one
    damped filter of the group spectrum per nontrivial group (``tied_filters``); the lift then lifts each
    group's Tucker slots to ONE factor direction, solved against the companion's stacked-``S`` SVD, and the
    group modes' entries of ``tucker_pinvs`` / ``tucker_svals`` go unused. Unshared, they are ``None`` /
    ``()``.

    **Uniform frames.** :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors` fills the same fields with
    SUPERCORES (mode index ``d`` leading, then ``C``) where this one holds per-mode tuples, at the frame's padded
    sizes with exactly-zero padding. At a shared uniform point
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors` adds the frame's UNIFORM companion and its
    group filters, zeroed on the companion's padded ``s_g`` levels.
    '''
    tucker_pinvs:  RaggedOrUniform          # (S_i^T)^{+eps}. len=d,   elm_shape=C+(nDi, nUi)
    bond_pinvs:    RaggedOrUniform          # T_i^{+eps}, i < d-1, then the identity at bond d: the last TT slot is not
                                            #   damped. len=d, elm_shape=C+(rR[i+1], rG[i+1]); rG = rL, but rG[d] = rR[d]
    tucker_svals:  RaggedOrUniform          # sigma(S_i).     len=d,   elm_shape=C+(k,), k = min(nUi, nDi)
    bond_svals:    RaggedOrUniform          # sigma(T_i).     len=d-1, elm_shape=C+(k,), k = min(rL(i+1), rR(i+1))
    eps:           NDArray                  # absolute damping used, shape=C

    shared_data:   'Optional[SharedFrameData]' = None  # shared points: the frame's SF-T3 companion (sharing.SharedFrameData)
    tied_filters:  Tuple[NDArray, ...] = ()            # per nontrivial group: f(s_g) at eps, elm_shape=C+(q_g,)


def _require_damping(
        curvature_damping:  Union[float, NDArray],  # a traced one has no values, and passes
        who:                str,                    # the function named in an error
) -> None:
    """``ValueError`` if a damping is negative."""
    if not is_traced(curvature_damping) and np.any(np.asarray(curvature_damping) < 0):
        raise ValueError('%s: curvature_damping must be >= 0 (it is relative to ||X||_HS); got %s' % (who, curvature_damping))


def fv_lift_factors(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(limitations='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        curvature_damping:  Annotated[Union[float, NDArray], Spec(shape='() | C')],  # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        rcond:              Optional[float] = None,                                  # relative clip (linalg.damped_pseudo_inverse)
        who:                Optional[str] = None,                                    # the caller named in an error; None: this function
) -> LiftFactors:
    '''The damped pseudo-inverses that lift frame coordinates to raw core variations.

    At an orthogonal frame of ``X = Phi(theta)``, with ``theta`` the point's cores in left-canonical form
    (:py:func:`fv_point_cores`, ``(D, (L[0], ..., L[d-2], Hc[d-1]))``), a gauged-or-not coordinate
    ``v = (V_i, H_i)`` and a raw coordinate ``theta_hat = (Bdot_i, Gdot_i)`` represent the same tangent vector,
    ``dPhi(theta)[theta_hat] = E v``, when

    ``Bdot_i = (S_i^T)^+ V_i``,   ``Gdot_i = H_i x_3 T_i^+`` (``i <= d-2``),   ``Gdot_{d-1} = H_{d-1}``,

    with ``S_i^T`` and ``T_i`` the center factors (:py:func:`fv_center_factors`). This function returns
    those pseudo-inverses, damped by the Tikhonov filter ``sigma / (sigma^2 + eps^2)``
    (:py:func:`~t3toolbox.backend.base.linalg.damped_pseudo_inverse`), with the absolute damping

    ``eps = curvature_damping * ||X||_HS``,   ``||X||_HS^2 = sum(sigma(S_0)^2)``,

    so ``curvature_damping`` is scale-free. The lift itself is
    :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`; at a shared point (tied Tucker factors) build
    the factors with :py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors` instead, which lifts each
    sharing group to one factor direction.

    - **Exactness.** At ``eps = 0`` the lift is exact on every *numerically full-rank* frame from
      ``t3_orthogonal_representations``, minimal or not: a Tucker-slack ``S_i^T`` is wide (``nUi < nDi``) and a
      TT-slack ``T_i`` is tall (``rR < rL``), and on both the pseudo-inverse is an exact one-sided inverse. At a
      rank-deficient point (a zero-padded warm start) the clipped directions drop out: the lift then satisfies
      ``dPhi[theta_hat] = E(Q v)`` with ``Q`` the projection off the clipped directions, not ``dPhi[theta_hat] = E v``.
    - **Rank-deficient points.** The filter clips (to exactly 0) every singular value below
      ``rcond * sigma_max``, so a zero-padded warm start -- whose padded singular values are
      roundoff -- gives finite factors at any ``eps``, ``eps = 0`` included. At the zero tensor everything is
      clipped: the lift is zero except the undamped last TT slot.
    - **Why it exists.** The lift is the only place an inverse singular value enters the exact Hessian
      (the Weingarten term of Absil, Mahony & Trumpf (2013), "An extrinsic look at the Riemannian
      Hessian"; the TT analogue of Psenka & Boumal (2020), arXiv:2011.13395, ``R_k^{-1}``). The damping
      bounds it by ``1/(2 eps)`` near a rank drop.

    Requires an orthogonal frame and its own centers (these formulas presume them, a limitation: a lift needs no
    metric; check-free, like all backend functions). Stack-aware: the factors and ``eps`` carry the frame stack ``C``; they broadcast over a
    tangent stack ``K`` in the lift. Dispatch is inferred. The boundary legs are legs of the
    tensor, as for the metric (:doc:`/boundary_legs`).

    Examples
    --------
    The absolute damping is relative to the tensor's norm, and at ``curvature_damping = 0`` the factors
    are the exact pseudo-inverses:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> lf = fvo.fv_lift_factors(frame, centers, 1e-6)
    >>> print(bool(np.isclose(lf.eps, 1e-6 * np.linalg.norm(x.to_dense()))))
    True
    >>> lf0 = fvo.fv_lift_factors(frame, centers, 0.0)
    >>> tucker_factors_T, bond_factors = fvo.fv_center_factors(frame, centers)
    >>> print(np.allclose(lf0.tucker_pinvs[1], np.linalg.pinv(tucker_factors_T[1])),
    ...       np.allclose(lf0.bond_pinvs[0], np.linalg.pinv(bond_factors[0])))
    True True
    '''
    s = match_types(fv_lift_factors, locals(), who=who)
    _require_damping(curvature_damping, who or 'fv_lift_factors')
    tucker_factors_T, bond_factors = fv_center_factors(frame, centers)

    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_factors_T, curvature_damping)))
    S0T = tucker_factors_T[0]
    norm_X = xnp.sqrt(xnp.sum(S0T * S0T, axis=(-2, -1)))       # ||X||_HS = ||S_0^T||_F, shape=C
    eps = curvature_damping * norm_X

    tucker = tuple(linalg.damped_pseudo_inverse(S_T, eps, rcond) for S_T in tucker_factors_T)
    bond = tuple(linalg.damped_pseudo_inverse(T, eps, rcond) for T in bond_factors)
    rR_d = s['rR'][s['d']]
    last = xnp.broadcast_to(xnp.eye(rR_d, dtype=tucker[0][0].dtype), s['C'] + (rR_d, rR_d))   # Gdot_{d-1} = H_{d-1}
    return LiftFactors(tucker_pinvs=tuple(p for p, _ in tucker), bond_pinvs=tuple(p for p, _ in bond) + (last,),
                       tucker_svals=tuple(s for _, s in tucker), bond_svals=tuple(s for _, s in bond),
                       eps=eps)


if jax_available:
    import jax

    # The lift factors are a jax pytree whose every array is a LEAF (the per-frame pseudo-inverses, their
    # spectra, the absolute damping eps and, at a shared point, the companion's arrays and the tied filters
    # flow as traced data beside the frame) with no aux of their own: the companion carries its sharing
    # partition as ITS aux, so the structure stays static. A new frame, or a new curvature_damping, changes
    # leaf values only -- never the jit cache key.
    jax.tree_util.register_pytree_node(
        LiftFactors,
        lambda f: ((f.tucker_pinvs, f.bond_pinvs, f.tucker_svals, f.bond_svals, f.eps, f.shared_data,
                    f.tied_filters), None),
        lambda _, ch: LiftFactors(tucker_pinvs=ch[0], bond_pinvs=ch[1], tucker_svals=ch[2],
                                  bond_svals=ch[3], eps=ch[4], shared_data=ch[5], tied_filters=ch[6]),
    )
