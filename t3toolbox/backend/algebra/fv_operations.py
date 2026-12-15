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
coordinates to raw core variations (the lift of the exact Riemannian Hessian). The
``fv_*_weights`` functions are the weighted-layer tangent metric (absorb into the coordinate cores).
"""
from __future__ import annotations

import dataclasses as dc
import math
import typing as typ
import numpy as np

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.tt_orthogonalization as tt_orthogonalization
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base.type_patterns import match_types, tuple_pattern
from t3toolbox.backend.algebra.algebra_types import (FRAME, CENTERS, COORDINATES, FRAME_WEIGHTS, T3_WEIGHTS,
                                                     METRIC_BOUNDARY, FRAME_RAGGED_OR_UNIFORM,
                                                     CENTERS_RAGGED_OR_UNIFORM)

__all__ = [
    'fv_coordinate_shapes',
    'fv_coordinates_from_vector',
    'fv_coordinates_zeros',
    'fv_coordinates_randn',
    'fv_coordinates_unit',
    'fv_require_legs_open_or_size_one',
    'fv_frame_reverse',
    'fv_squash_tails',
    'fv_segment',
    'fv_concatenate',
    'fv_frame_orthogonality_residual',
    'fv_point_cores',
    'fv_point_coordinates',
    'fv_centers_consistency_residual',
    'fv_zero_point_frame',
    'fv_center_factors',
    'LiftFactors',
    'fv_lift_factors',
    'fv_absorb_weights',
    'fv_weights_consistent',
    'fv_concatenate_weights',
    'fv_kronecker_weights',
    't3weights_to_t3frameweights',
    'fv_weighted_norm',
    'fv_weighted_inner',
]


# Constructors and the vector round-trip for T3 *coordinates* (the frame-coordinate tangent format).
#
# These cannot reuse the TuckerTensorTrain backends (t3_from_vector / t3_zeros / t3_corewise_randn):
# those derive their core shapes from (shape, tucker_ranks, tt_ranks) and build the Tucker+TT core
# layout, whereas coordinates are given their shapes directly as two families
# (tucker_coordinate_shapes, tt_coordinate_shapes).

CoordinateShapes = typ.Tuple[
    typ.Sequence[typ.Sequence[int]],  # tucker_coordinate_shapes
    typ.Sequence[typ.Sequence[int]],  # tt_coordinate_shapes
]

# The shapes of the coordinates at a frame, without their stack (fv_coordinate_shapes).
_COORDINATE_SHAPES = tuple_pattern(tucker_coordinate_shapes='len=d, elm_value=(nU[i], N[i])',
                                   tt_coordinate_shapes='len=d, elm_value=(rL[i], nD[i], rR[i+1])')


def _coordinates_size(
        s:  'TypeMatch',   # a parse of coordinate_shapes and the stack
) -> int:                  # the number of coordinate entries
    """``prod(stack) (sum_i nU[i] N[i] + sum_i rL[i] nD[i] rR[i+1])``."""
    d, nU, N, rL, nD, rR = s['d'], s['nU'], s['N'], s['rL'], s['nD'], s['rR']
    return math.prod(s['stack']) * (sum(nU[i] * N[i] for i in range(d))
                                  + sum(rL[i] * nD[i] * rR[i + 1] for i in range(d)))


def fv_coordinates_from_vector(
        flat:               NDArray,                 # shape=(m,); the coordinate entries, as t3_to_vector lays them out
        coordinate_shapes:  CoordinateShapes,        # (tucker_coordinate_shapes, tt_coordinate_shapes) with
                                                     #   tucker_coordinate_shapes {len=d, elm_value=(nU[i], N[i])},
                                                     #   tt_coordinate_shapes {len=d, elm_value=(rL[i], nD[i], rR[i+1])}
        stack_shape:        typ.Sequence[int] = (),  # value=stack
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_coordinates: len=d, elm_shape=stack+(nU[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_coordinates:     len=d, elm_shape=stack+(rL[i], nD[i], rR[i+1])
]:
    '''Rebuild coordinate cores from a 1D vector (inverse of flattening the coordinate cores).

    Each core is reshaped to ``stack_shape + core_shape``, consuming the flat vector in order
    (tucker-coordinate cores first, then tt-coordinate cores). The cores are views of ``flat``, not copies. The
    vector has exactly as many entries as the cores; another length raises ``ValueError``.
    '''
    s = match_types('fv_coordinates_from_vector', flat=(flat, 'shape=(m,)'),
                    coordinate_shapes=(coordinate_shapes, _COORDINATE_SHAPES), stack_shape=(stack_shape, 'value=stack'))
    if s['m'] != _coordinates_size(s):
        raise ValueError('fv_coordinates_from_vector: flat has length %d; it needs length %d, one entry per coordinate '
                         'entry of these shapes and this stack.' % (s['m'], _coordinates_size(s)))
    xnp, _, _ = get_backend(False, tree_contains_jax(flat))
    flat = xnp.asarray(flat)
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
        frame:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                          typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]),
                                                                          #   C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[int, int], ...],       # tucker_coordinate_shapes: len=d, elm_value=(nU[i], N[i])
    typ.Tuple[typ.Tuple[int, int, int], ...],  # tt_coordinate_shapes:     len=d, elm_value=(rL[i], nD[i], rR[i+1])
]:
    '''The coordinate shapes of a frame, without the stack: ``(nU[i], N[i])`` per Tucker coordinate and
    ``(rL[i], nD[i], rR[i+1])`` per TT coordinate.

    The backend twin of the frontend ``T3Frame.coordinate_shapes`` -- and the ONE place the
    frame-to-coordinate axis convention is written down for the ragged layer. Frame bookkeeping is
    non-obvious (the TT coordinate takes its left bond from the core itself but its right bond from the
    core's own trailing axis, which is the NEXT bond -- the gauge shift ``left[:-1]`` / ``right[1:]``
    in mask form), so open-coding these indices is how they drift. Feed the result to
    :py:func:`fv_coordinates_zeros` / :py:func:`fv_coordinates_randn`.'''
    s = match_types('fv_coordinate_shapes', frame=(frame, FRAME))
    d, N, nD, nU, rL, rR = s['d'], s['N'], s['nD'], s['nU'], s['rL'], s['rR']
    tucker_coordinate_shapes = tuple((nU[i], N[i]) for i in range(d))
    tt_coordinate_shapes = tuple((rL[i], nD[i], rR[i + 1]) for i in range(d))
    return tucker_coordinate_shapes, tt_coordinate_shapes


def fv_coordinates_zeros(
        coordinate_shapes:  CoordinateShapes,        # (tucker_coordinate_shapes, tt_coordinate_shapes) with
                                                     #   tucker_coordinate_shapes {len=d, elm_value=(nU[i], N[i])},
                                                     #   tt_coordinate_shapes {len=d, elm_value=(rL[i], nD[i], rR[i+1])}
        stack_shape:        typ.Sequence[int] = (),  # value=stack
        use_jax:            bool = False,
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_coordinates: len=d, elm_shape=stack+(nU[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_coordinates:     len=d, elm_shape=stack+(rL[i], nD[i], rR[i+1])
]:
    '''All-zero coordinate cores of the given coordinate shapes (and stack).'''
    s = match_types('fv_coordinates_zeros', coordinate_shapes=(coordinate_shapes, _COORDINATE_SHAPES),
                    stack_shape=(stack_shape, 'value=stack'))
    xnp, _, _ = get_backend(False, use_jax)
    d, stack = s['d'], s['stack']
    tucker = tuple(xnp.zeros(stack + (s['nU'][i], s['N'][i])) for i in range(d))
    tt = tuple(xnp.zeros(stack + (s['rL'][i], s['nD'][i], s['rR'][i + 1])) for i in range(d))
    return tucker, tt


def fv_coordinates_randn(
        coordinate_shapes:  CoordinateShapes,        # (tucker_coordinate_shapes, tt_coordinate_shapes) with
                                                     #   tucker_coordinate_shapes {len=d, elm_value=(nU[i], N[i])},
                                                     #   tt_coordinate_shapes {len=d, elm_value=(rL[i], nD[i], rR[i+1])}
        stack_shape:        typ.Sequence[int] = (),  # value=stack
        use_jax:            bool = False,
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_coordinates: len=d, elm_shape=stack+(nU[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_coordinates:     len=d, elm_shape=stack+(rL[i], nD[i], rR[i+1])
]:
    '''I.i.d. standard-normal coordinate cores of the given coordinate shapes (and stack).'''
    s = match_types('fv_coordinates_randn', coordinate_shapes=(coordinate_shapes, _COORDINATE_SHAPES),
                    stack_shape=(stack_shape, 'value=stack'))
    d, stack = s['d'], s['stack']
    tucker = tuple(randn(*(stack + (s['nU'][i], s['N'][i])), use_jax=use_jax) for i in range(d))
    tt = tuple(randn(*(stack + (s['rL'][i], s['nD'][i], s['rR'][i + 1])), use_jax=use_jax) for i in range(d))
    return tucker, tt


def fv_coordinates_unit(
        coordinate_shapes:  CoordinateShapes,                         # (tucker_coordinate_shapes, tt_coordinate_shapes) with
                                                                      #   tucker_coordinate_shapes {len=d, elm_value=(nU[i], N[i])},
                                                                      #   tt_coordinate_shapes {len=d, elm_value=(rL[i], nD[i], rR[i+1])}
        index:              typ.Tuple[bool, int, typ.Sequence[int]],  # use_tt_coordinate, the site i, the index within its slot
        stack_shape:        typ.Sequence[int] = (),                   # value=stack
        use_jax:            bool = False,
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_coordinates: len=d, elm_shape=stack+(nU[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_coordinates:     len=d, elm_shape=stack+(rL[i], nD[i], rR[i+1])
]:
    '''Canonical unit coordinate: all-zero cores except a single entry set to 1.

    ``index = (use_tt_coordinate, i, within_index)`` selects the family (tt if ``use_tt_coordinate``
    else tucker), the core position ``i``, and the within-core entry (broadcast over the stack).
    '''
    s = match_types('fv_coordinates_unit', coordinate_shapes=(coordinate_shapes, _COORDINATE_SHAPES),
                    stack_shape=(stack_shape, 'value=stack'))
    use_tt_coordinate, i, within_index = index
    d, stack = s['d'], s['stack']
    tucker = [np.zeros(stack + (s['nU'][j], s['N'][j])) for j in range(d)]
    tt = [np.zeros(stack + (s['rL'][j], s['nD'][j], s['rR'][j + 1])) for j in range(d)]
    (tt if use_tt_coordinate else tucker)[i][(Ellipsis,) + tuple(within_index)] = 1.0
    if use_jax:
        tucker = [to_jax(c) for c in tucker]
        tt = [to_jax(c) for c in tt]
    return tuple(tucker), tuple(tt)


_CLOSE_THE_POINT_FIRST = ('xc = MANIFOLD.base_point(x.to_t3(), left_boundary=a, right_boundary=b); '
                         'vc = MANIFOLD.transport(v.squash_tails(left_boundary=a, right_boundary=b), xc.frame)')

# What the metric and the gauge need of a boundary argument, as notes on its refusal and as the reason a closed leg
# wider than 1 is refused (require_open_or_size_one).
_METRIC_BOUNDARY_NOTE = ('The coordinate metric and the gauge need each boundary leg open or of size 1; closing a leg '
                         'with a vector is a change of frame. Close the point first: ' + _CLOSE_THE_POINT_FIRST)
_METRIC_NEEDS_OPEN_LEG = ("{side}_boundary='ones' closes it with ones, a change of frame, which the coordinate metric and "
                          "the gauge cannot see through. Pass {side}_boundary=None for the metric of the tensor with that "
                          "leg open, or close the point first: " + _CLOSE_THE_POINT_FIRST)


def fv_require_legs_open_or_size_one(
        frame:           typ.Tuple,                                        # ragged (D, U, L, R), or uniform frame .data
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']],
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],
        who:             str,                                              # the caller, for the message
) -> None:
    """Raise ``ValueError`` unless each boundary leg of the frame's tensors is open (``None``), or has size 1 and is
    closed with ``'ones'``.

    The coordinate metric and the gauge are those of the tensors with their boundary legs open; closing a leg wider
    than 1 with a vector is a change of frame, which they cannot see through. An array closes the leg with a vector,
    so it raises at any size. The legs are ``rL[0]`` and ``rR[d]``; on a uniform frame (``.data`` of six members) a
    leg's size is its largest number of real slots over the stack. Structural: it runs in every mode and under
    ``jit``. See :doc:`/boundary_legs`.
    """
    if len(frame) == 6:                                               # uniform: (D, U, L, R, shape, masks), HOST masks
        left_size = int(np.max(np.asarray(frame[5][2])[0].sum(axis=-1), initial=0))
        right_size = int(np.max(np.asarray(frame[5][3])[-1].sum(axis=-1), initial=0))
    else:
        left_size, right_size = int(frame[2][0].shape[-3]), int(frame[3][-1].shape[-1])
    for side, boundary, size in (('left', left_boundary, left_size), ('right', right_boundary, right_size)):
        if tt_operations.tt_boundary_is_open(boundary):
            continue
        if not isinstance(boundary, str):
            raise ValueError(
                '%s takes no closing vector (%s_boundary is an array): the coordinate metric and the gauge need each '
                'boundary leg open or of size 1, and closing a leg is a change of frame. Close the point first: %s'
                % (who, side, _CLOSE_THE_POINT_FIRST))
        if size > 1:
            raise ValueError(
                "%s: the %s boundary leg has size %d, and %s_boundary='ones' would close it with ones, which the "
                'coordinate metric and the gauge cannot see through. Pass %s_boundary=None for the metric of the '
                'tensor with that leg open, or close the point first: %s'
                % (who, side, size, side, side, _CLOSE_THE_POINT_FIRST))


def fv_frame_reverse(
        frame:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                          typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]),
                                                                          #   C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down:  len=d, elm_shape=C+(mD[i], M[i]); M[i] = N[d-1-i], mD[i] = nD[d-1-i]
    typ.Tuple[NDArray, ...],  # up:    len=d, elm_shape=C+(sL[i], mU[i], sR[i+1]); mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
    typ.Tuple[NDArray, ...],  # left:  len=d, elm_shape=C+(sL[i], mD[i], sL[i+1]); the old right cores, reversed
    typ.Tuple[NDArray, ...],  # right: len=d, elm_shape=C+(sR[i], mD[i], sR[i+1]); the old left cores, reversed
]:
    '''Reverse the mode order of a T3 frame 4-tuple ``(down, up, left, right)``.

    The left and right TT families **swap roles**: reversing a left-orthogonal chain yields a
    right-orthogonal one, so the new left family is the reversed old *right* family and vice versa
    (the down-tucker family is reversed; the up family is reversed per :py:func:`tt_reverse`). The
    redundant left/right store makes this exact with no re-orthogonalization. Inverse of itself.
    '''
    match_types('fv_frame_reverse', frame=(frame, FRAME))
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    rev = tt_operations.tt_reverse
    return (tuple(D.copy() for D in down_tucker_cores[::-1]),
            rev(up_tt_cores),
            rev(right_tt_cores),   # old right -> new left
            rev(left_tt_cores))    # old left  -> new right


def fv_squash_tails(
        frame:           typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                   typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                   #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                   #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (rL[0],) | C+(rL[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (rR[d],) | C+(rR[d],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # down:  len=d, elm_shape=C+(nD[i], N[i]); unchanged
    typ.Tuple[NDArray, ...],        # up:    len=d, elm_shape=C+(sL[i], nU[i], sR[i+1]); U[0] closed on the left, U[d-1] on the right
    typ.Tuple[NDArray, ...],        # left:  len=d, elm_shape=C+(sL[i], nD[i], sL[i+1]); L[0] closed on the left
    typ.Tuple[NDArray, ...],        # right: len=d, elm_shape=C+(sR[i], nD[i], sR[i+1]); R[d-1] closed on the right
]:
    """The frame with the closing vectors contracted into every core that carries the tensor's boundary legs:
    ``L[0]`` and ``U[0]`` on the left leg ``rL[0]``, ``R[d-1]`` and ``U[d-1]`` on the right leg ``rR[d]``.

    Each closed leg is left with size 1, as by :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_squash_tails`;
    ``None`` leaves a leg as it is, and the far legs ``rR[0]``, ``rL[d]`` are untouched: the result's left and right
    ranks ``sL``, ``sR`` are ``rL``, ``rR`` except ``sL[0] = 1`` at a closed left end and ``sR[d] = 1`` at a closed
    right end. Every tensor at the frame, closed with ones afterwards, is the tensor closed with the vectors before.
    On a leg wider than 1 the squashed end cores are not orthonormal. The coordinates' twin is
    :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_squash_tails`.
    """
    match_types('fv_squash_tails', frame=(frame, FRAME),
                left_boundary=(left_boundary, "'ones' | None | (rL[0],) | C+(rL[0],)"),
                right_boundary=(right_boundary, "'ones' | None | (rR[d],) | C+(rR[d],)"))
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    squash = tt_operations.tt_squash_tails
    return (tuple(down_tucker_cores),
            squash(up_tt_cores, left_boundary, right_boundary),
            squash(left_tt_cores, left_boundary, None),
            squash(right_tt_cores, None, right_boundary))


def fv_segment(
        frame:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                          typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]),
                                                                          #   C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        start:  typ.Optional[int] = None,                                 # Python slice start (None -> 0; negatives wrap)
        stop:   typ.Optional[int] = None,                                 # Python slice stop  (None -> d; negatives wrap)
) -> typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
               typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]]:         # (down, up, left, right) at the sites start .. stop-1
    """The piece of a frame at the sites ``start, ..., stop - 1``: every store sliced. A piece with no site raises
    ``ValueError``. Inverse of :py:func:`fv_concatenate`."""
    d = match_types('fv_segment', frame=(frame, FRAME))['d']
    sites = range(d)[slice(start, stop)]
    if len(sites) < 1:
        raise ValueError('fv_segment: start=%r and stop=%r select no site of the %d; a segment has at least one site.'
                         % (start, stop, d))
    return tuple(tuple(store[sites.start:sites.stop]) for store in frame)


def fv_concatenate(
        frames:  typ.Sequence[typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                        typ.Sequence[NDArray], typ.Sequence[NDArray]]],  # pieces (down, up, left, right), in order, each a frame
) -> typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
               typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]]:                        # the frame of the pieces: its stores joined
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
        frame:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                          typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]),
                                                                          #   C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
) -> NDArray:                                                             # shape=C
    '''The largest deviation of a frame's cores from orthonormal, **per stack element**.

    Every core of every store, each Gram matrix against the identity: ``D[i]`` over its mode leg, ``U[i]`` over its
    two bond legs, ``L[i]`` over its left and mode legs, ``R[i]`` over its mode and right legs. Returns the max
    absolute deviation reduced over the **non-stack** axes (shape ``C``); a caller thresholds it
    (``<= atol``) for a per-element boolean orthogonality test.
    '''
    s = match_types('fv_frame_orthogonality_residual', frame=(frame, FRAME))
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


# ---- the point, from the frame and its centers ---------------------------------------------------------------
def fv_point_cores(
        frame:    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                            typ.Sequence[NDArray], typ.Sequence[NDArray]],      # (down, up, left, right), each len=d,
                                                                                #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        centers:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],      # (Vc, Hc), each len=d,
                                                                                #   elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # tucker_cores: len=d, elm_shape=C+(nD[i], N[i]); D
    typ.Tuple[NDArray, ...],        # tt_cores:     len=d, elm_shape=C+(rG[i], nD[i], rG[i+1]); L[0], ..., L[d-2], Hc[d-1]:
                                    #   rG[i] = rL[i] for i < d, rG[d] = rR[d]
]:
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
    match_types('fv_point_cores', frame=(frame, FRAME), centers=(centers, CENTERS))
    down_tucker_cores, _up_tt_cores, left_tt_cores, _right_tt_cores = frame
    _Vc, Hc = centers
    return tuple(down_tucker_cores), tuple(left_tt_cores[:-1]) + (Hc[-1],)


def fv_point_coordinates(
        centers:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (Vc, Hc), each len=d,
                                                                            #   elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # tucker_coordinates: X, len=d, elm_shape=C+(nU[i], N[i]); zero
    typ.Tuple[NDArray, ...],        # tt_coordinates:     X, len=d, elm_shape=C+(rL[i], nD[i], rR[i+1]); zero except Hc[d-1]
]:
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
    match_types('fv_point_coordinates', centers=(centers, CENTERS))
    Vc, Hc = centers
    xnp, _, _ = get_backend(False, tree_contains_jax(centers))
    return (tuple(xnp.zeros_like(V) for V in Vc),
            tuple(xnp.zeros_like(H) for H in Hc[:-1]) + (Hc[-1],))


# ---- the consistency residuals: norms of differences of T3s, through the cores ---------------------------------
# Four of the helpers below repeat a few lines that live in modules this one cannot import without an import
# cycle (t3_linalg and geometry reach fv_operations through ranks and sharing; tests/test_import_graph.py). Each
# names its twin: a change to one is to be made to the other.

def _tucker_down_factors(
        tucker_cores:  typ.Sequence[NDArray],   # len=d, elm_shape=C+(n[i], N[i])
) -> typ.Tuple[NDArray, ...]:                   # R: len=d, elm_shape=C+(x[i], n[i]); x[i] = min(n[i], N[i])
    """The factor ``R[i]`` of each Tucker core, ``B[i] = R[i]^T Q[i]`` with ``Q[i]`` of orthonormal rows. A T3
    whose TT cores have absorbed ``R`` (:py:func:`_tt_absorb_down_factors`) is ``Q`` under a TT, so its norm is
    the TT's, and two T3s on the same Tucker cores differ by the difference of their two TTs. One SVD of a
    ``Ni x ni`` matrix per site: the only cost here that grows with the mode sizes, and it grows linearly.

    Twin: ``t3_orthogonalization._down_orthogonalize_tucker_cores_step`` (which also returns ``Q`` and absorbs)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(tucker_cores))
    factors = []
    for B_io in tucker_cores:
        _U_ox, ss_x, WT_xi = xnp.linalg.svd(B_io.swapaxes(-1, -2), full_matrices=False)
        factors.append(ss_x[..., :, None] * WT_xi)
    return tuple(factors)


def _tt_absorb_down_factors(
        tt_cores:  typ.Sequence[NDArray],   # len=d, elm_shape=C+(r[i], n[i], r[i+1])
        factors:   typ.Sequence[NDArray],   # R: len=d, elm_shape=C+(x[i], n[i]); from _tucker_down_factors
) -> typ.Tuple[NDArray, ...]:               # len=d, elm_shape=C+(r[i], x[i], r[i+1])
    """Each TT core with its Tucker core's factor on the Tucker edge."""
    xnp, _, _ = get_backend(False, tree_contains_jax((tt_cores, factors)))
    return tuple(xnp.einsum('...aib,...xi->...axb', G_aib, R_xi) for G_aib, R_xi in zip(tt_cores, factors))


def _tt_left_orthogonal_form(
        tt_cores:  typ.Sequence[NDArray],   # len=d, elm_shape=C+(r[i], x[i], r[i+1]); any end bonds (tails)
) -> typ.Tuple[NDArray, ...]:               # left-orthogonal, end bonds 1; the last core carries the norm
    """The same TT in left-orthogonal form, with the tails summed (a tail stands for a sum over its index):
    every core but the last then has unit scale, and the last one's norm is the norm of the tensor."""
    xnp, _, _ = get_backend(False, tree_contains_jax(tt_cores))
    tt_cores = list(tt_cores)
    tt_cores[0] = xnp.sum(tt_cores[0], axis=-3, keepdims=True)     # the left tail, summed
    tt_cores[-1] = xnp.sum(tt_cores[-1], axis=-1, keepdims=True)   # the right tail, summed
    return tt_orthogonalization.tt_left_orthogonalize(tuple(tt_cores))


def _largest_magnitude(
        A:            NDArray,   # shape=C+(core axes)
        n_core_axes:  int,       # the number of trailing core axes
) -> NDArray:                    # shape=C+(1,)*n_core_axes: max |A| over the core axes, 1 where A is zero there
    """The largest magnitude of each stack element's core, kept broadcastable against it; 1 for a zero core, so
    that it can be divided by."""
    xnp, _, _ = get_backend(False, tree_contains_jax(A))
    largest = xnp.max(xnp.abs(A), axis=tuple(range(-n_core_axes, 0)), keepdims=True)
    return xnp.where(largest > 0, largest, xnp.ones_like(largest))


def _tt_left_orthogonal_norm(
        tt_cores:  typ.Sequence[NDArray],   # left-orthogonal, end bonds 1
) -> NDArray:                               # shape=C
    """The norm of a TT in left-orthogonal form: the Frobenius norm of its last core, per stack element. The
    core is divided by its largest magnitude before it is squared, so the norm overflows only where it is not
    representable (a plain sum of squares overflows from ``1.8e19`` in float32; a denominator that overflowed
    to ``inf`` would make a residual read 0).

    Twin: ``geometry.t3_left_orthogonal_norm_sq`` (the square, by a plain sum of squares)."""
    last_aib = tt_cores[-1]
    xnp, _, _ = get_backend(False, tree_contains_jax(last_aib))
    largest = _largest_magnitude(last_aib, 3)                    # 1 for a zero core, whose norm is then 0
    scaled_aib = last_aib / largest
    return largest[..., 0, 0, 0] * xnp.sqrt(xnp.sum(scaled_aib * scaled_aib, axis=(-3, -2, -1)))


def _tt_core_direct_sum(
        A_aib:  NDArray,   # shape=C+(a0, n, a1)
        B_aib:  NDArray,   # shape=C+(b0, n, b1)
) -> NDArray:              # shape=C+(a0+b0, n, a1+b1): A in the leading block of both bonds, B in the trailing one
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
        x_tt:  typ.Sequence[NDArray],   # left-orthogonal, end bonds 1. len=d, elm_shape=C+(., xi, .)
        y_tt:  typ.Sequence[NDArray],   # left-orthogonal, end bonds 1. len=d, the same Tucker edges xi
) -> NDArray:                           # shape=C: ||TT(x) - TT(y)||
    """``||TT(x) - TT(y)||`` of two TTs in left-orthogonal form (:py:func:`_tt_left_orthogonal_form`), per
    stack element, without a dense tensor: the difference is the TT of the block-diagonal cores, and its norm is
    read off its last core after one more left orthogonalization.

    Accurate to rounding level of ``||x|| + ||y||``, where ``<x,x> - 2<x,y> + <y,y>`` would keep half the
    digits. The two terms must come in the SAME gauge for that: an orthogonalization step is backward stable in
    the norm of the matrix it factors, and that matrix holds a block of each term. With one term left-orthogonal
    and the other right-orthogonal (the ``L`` and ``R`` stores of a frame as they stand) one block has unit
    scale and the other the scale of the tensor, and the error of the difference grows like ``eps ||T||^2``
    (measured: a relative residual of ``2e-9`` on a consistent frame of norm ``4e6``)."""
    difference = tuple(_tt_core_direct_sum(x_tt[ii], -y_tt[ii] if ii == 0 else y_tt[ii]) for ii in range(len(x_tt)))
    return _tt_left_orthogonal_norm(_tt_left_orthogonal_form(difference))


def _zero_stack_elements_that_are_not_finite(
        families:  typ.Sequence[typ.Sequence[NDArray]],   # tuples of cores, elm_shape=C+(core axes)
        n_stack:   int,                                   # len(C)
) -> typ.Tuple[
    NDArray,                                  # finite_C: bool, shape=C. True where every core of the element is finite
    typ.Tuple[typ.Tuple[NDArray, ...], ...],  # the families, the cores of the other stack elements set to zero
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


def _relative_residual(
        num:  NDArray,   # shape=C: the norm of a difference (or the largest of several)
        den:  NDArray,   # shape=C: the norm of the reference tensor
) -> NDArray:            # shape=C, in the dtype of num: num / max(1, den); nan where a norm is not finite
    """``num / max(1, den)``, and ``nan`` (never 0, never a pass) where a norm is not finite: a tensor whose
    norm is not representable in the dtype, or a sweep that overflowed."""
    xnp, _, _ = get_backend(False, tree_contains_jax((num, den)))
    residual = num / xnp.maximum(den, xnp.ones_like(den))
    return xnp.where(xnp.isfinite(num) & xnp.isfinite(den), residual, xnp.full_like(residual, xnp.nan))


def _per_stack_element_if_the_svd_fails(
        residual_of:  typ.Callable,                              # families -> residual, shape=C
        families:     typ.Sequence[typ.Sequence[NDArray]],       # tuples of cores, elm_shape=C+(core axes), all finite
        n_stack:      int,                                       # len(C)
) -> NDArray:                                                    # shape=C
    """``residual_of(families)``; and, where numpy's SVD raises on it (finite cores whose products overflow
    inside the sweep, or an SVD that does not converge), the same one stack element at a time, with ``nan`` for
    the elements it raises on and the residual for the others. jax raises nothing and gives ``nan`` for such an
    element by itself, so the two backends agree. Host numpy on the failure path: only numpy raises."""
    try:
        return residual_of(families)
    except np.linalg.LinAlgError:
        C = families[0][0].shape[:n_stack]
        out = np.full(C, np.nan, dtype=families[0][0].dtype)
        if C == ():
            return out
        for c in np.ndindex(*C):
            try:
                out[c] = residual_of(tuple(tuple(core[c] for core in family) for family in families))
            except np.linalg.LinAlgError:
                pass
        return out


# A base point's centers, whose Tucker centers may be absent.
_CENTERS_VC_OR_NONE = tuple_pattern(Vc='None | len=d, elm_shape=C+(nU[i], N[i])',
                                    Hc='len=d, elm_shape=C+(rL[i], nD[i], rR[i+1])')


def _centers_residual_of(
        families:  typ.Tuple,   # (D, L[:d-1], R[1:], U or (), Vc or (), Hc), every core finite; () = not given
) -> NDArray:                   # shape=C
    """The centers' residual on finite cores (:py:func:`fv_centers_consistency_residual`)."""
    DD, LL, RR, UU, Vc, Hc = families
    d = len(DD)
    xnp, _, _ = get_backend(False, tree_contains_jax(families))
    factors = _tucker_down_factors(DD)
    point_tt = tuple(LL) + (Hc[-1],)                                    # the point's TT cores (fv_point_cores)
    P_absorbed = _tt_absorb_down_factors(point_tt, factors)
    R_absorbed = (None,) + _tt_absorb_down_factors(RR, factors[1:])    # R_absorbed[j] stands over site j >= 1
    base_point = _tt_left_orthogonal_form(P_absorbed)
    nums = []
    for ii in range(d):
        if len(Vc) > 0:   # Vc[i] under U[i]; L over D to the left, R over D to the right
            # one factor for the two Tucker cores of site i, so that both terms stand on one Tucker basis there
            # (each brought to unit scale first and the scale given back after: a factorization is backward stable
            # in the norm of the whole matrix, and Vc[i] has the scale of the tensor where D[i] has scale one)
            nU = Vc[ii].shape[-2]
            scale_V, scale_D = _largest_magnitude(Vc[ii], 2), _largest_magnitude(DD[ii], 2)   # C+(1, 1)
            R_xk = _tucker_down_factors((xnp.concatenate([Vc[ii] / scale_V, DD[ii] / scale_D], axis=-2),))[0]
            U_axb = xnp.einsum('...aub,...xu->...axb', UU[ii], R_xk[..., :nU]) * scale_V[..., None]
            P_axb = xnp.einsum('...aib,...xi->...axb', point_tt[ii], R_xk[..., nU:]) * scale_D[..., None]
            with_Vc = _tt_left_orthogonal_form(P_absorbed[:ii] + (U_axb,) + R_absorbed[ii + 1:])
            base_at_site = _tt_left_orthogonal_form(P_absorbed[:ii] + (P_axb,) + P_absorbed[ii + 1:])
            nums.append(_tt_difference_norm(with_Vc, base_at_site))
        if ii < d - 1:    # Hc[i] over D[i]; L over D to the left, R over D to the right (the last is the point)
            Hc_axb = _tt_absorb_down_factors((Hc[ii],), (factors[ii],))[0]
            with_Hc = _tt_left_orthogonal_form(P_absorbed[:ii] + (Hc_axb,) + R_absorbed[ii + 1:])
            nums.append(_tt_difference_norm(with_Hc, base_point))
    norm = _tt_left_orthogonal_norm(base_point)
    if not nums:          # d = 1 and no Vc: the one center is the point, and there is nothing to compare
        return _relative_residual(xnp.zeros_like(norm), norm)
    return _relative_residual(xnp.max(xnp.stack(nums), axis=0), norm)


def fv_centers_consistency_residual(
        frame:    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                            typ.Sequence[NDArray], typ.Sequence[NDArray]],                 # (down, up, left, right), each len=d,
                                                                                           #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                           #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        centers:  typ.Tuple[typ.Optional[typ.Sequence[NDArray]], typ.Sequence[NDArray]],   # (Vc, Hc) with Vc {None | len=d, elm_shape=C+(nU[i], N[i])},
                                                                                           #   Hc {len=d, elm_shape=C+(rL[i], nD[i], rR[i+1])}
) -> NDArray:                                                                              # shape=C
    '''How far the centers ``(Vc, Hc)`` are from being coordinate vectors of one point at the frame: the largest
    relative mismatch, per stack element.

    The point is ``P``, the T3 of the point's cores (:py:func:`fv_point_cores`: ``L[0], ..., L[d-2]`` over
    ``D``, then ``Hc[d-1]`` over ``D[d-1]``). Each center alone in its slot must give ``P``: for every site ``i``,

    - ``T_V[i]``: ``Vc[i]`` under ``U[i]`` at site ``i``, ``L[j]`` over ``D[j]`` at the sites ``j < i`` and
      ``R[j]`` over ``D[j]`` at the sites ``j > i``;
    - ``T_H[i]``: ``Hc[i]`` over ``D[i]`` at site ``i``, the same cores at the other sites.

    The residual is::

        max over i of  ||T_V[i] - P|| / max(1, ||P||)  and, for i < d-1,  ||T_H[i] - P|| / max(1, ||P||)

    ``T_H[d-1]`` is ``P`` itself. ``Hc`` is required and ``Vc`` may be ``None``, and is then not checked. The
    sampling engine reads the point's probe values through ``Vc`` (``z[i] = eta[i] Vc[i]``); consistent Tucker
    centers make that the value of the point itself. The centers
    :py:func:`~t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations` returns beside its frame are
    consistent by construction. A checker: it returns the residual and never raises on its value; a caller
    thresholds it (``<= rtol``).

    **No dense tensor is formed.** Each ``T_V[i]`` and ``T_H[i]`` is a T3 sharing its Tucker cores with ``P`` away
    from site ``i``, so each Tucker core is factored once (``D[i] = R[i]^T Q[i]``, ``Q[i]`` of orthonormal rows) and
    its factor absorbed into the TT core above it (at site ``i`` the two Tucker cores ``Vc[i]`` and ``D[i]`` are
    factored together, so both terms stand on one basis there). Each TT is brought to left-orthogonal form; the
    difference of two is the TT of the block-diagonal cores, whose norm is read off its last core after one more
    left orthogonalization. On centers the library built the residual is at rounding level, about ``1e-14`` in
    float64 and ``1e-6`` in float32, whatever the norm of the tensor; an inconsistency of relative size ``delta``
    shows as ``delta`` (as ``delta ||P||`` where ``||P|| < 1``: the formula's ``max(1, .)``).

    **Cost.** Up to ``2 d - 1`` differences, each two or three left orthogonalizations of a TT of ``d`` cores
    (one of them at doubled ranks), so the work grows like ``d**2``. In the mode sizes it is linear (SVDs of the
    Tucker cores).

    Any cores are accepted: nothing here assumes the frame is orthogonal. A boundary leg wider than one is closed
    with ones on every term. Where the residual cannot be had it is ``nan``, which fails every threshold, and never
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
    >>> bool(fvo.fv_centers_consistency_residual(frame, (Vc, Hc)) < 1e-12)
    True

    A center that belongs to another point is caught, in whichever family it sits:

    >>> wrong_Vc = (Vc[0], 1.5 * Vc[1], Vc[2])
    >>> bool(np.isclose(fvo.fv_centers_consistency_residual(frame, (wrong_Vc, Hc)), 0.5))
    True
    >>> wrong_Hc = (1.5 * Hc[0], Hc[1], Hc[2])
    >>> bool(np.isclose(fvo.fv_centers_consistency_residual(frame, (None, wrong_Hc)), 0.5))
    True
    '''
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    Vc, Hc = centers
    if Hc is None:
        raise ValueError('centers = (Vc, None): the TT centers Hc are required (the point is read through Hc[d-1])')
    s = match_types('fv_centers_consistency_residual', frame=(frame, FRAME), centers=(centers, _CENTERS_VC_OR_NONE))
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, centers)))
    n_stack = len(s['C'])
    # the families that are read; with no Vc, Vc and the up store are ()
    read = (down_tucker_cores, tuple(left_tt_cores[:-1]), tuple(right_tt_cores[1:]),
            () if Vc is None else up_tt_cores, () if Vc is None else Vc, Hc)
    finite_C, families = _zero_stack_elements_that_are_not_finite(read, n_stack)
    residual = _per_stack_element_if_the_svd_fails(_centers_residual_of, families, n_stack)
    return xnp.where(finite_C, residual, xnp.full_like(residual, xnp.nan))


# --------------------------------------------------------------------------------------------------
# The canonical zero-point frame (the default Newton reference; docs/fitting_and_optimization.md §5)
# --------------------------------------------------------------------------------------------------
ZERO_FRAME_SEED = 0   # the Haar draws' seed: a fixed CONVENTION, not a tunable


def _identity_prefix(
        rows:  int,
        cols:  int,
) -> NDArray:          # HOST float64, shape=(rows, cols): ones on the leading diagonal, zeros elsewhere
    """The ``rows x cols`` matrix with ones on its leading diagonal -- orthonormal rows when
    ``rows <= cols``, orthonormal columns when ``rows >= cols``."""
    out = np.zeros((rows, cols))
    k = min(rows, cols)
    out[np.arange(k), np.arange(k)] = 1.0
    return out


def _haar_rows(
        n:     int,    # the number of rows (the group's Tucker rank), n <= N
        N:     int,    # the mode size
        key:   int,    # the stream key: the group's first mode index
        seed:  int,
) -> NDArray:          # HOST float64, shape=(n, N): orthonormal rows, Haar-distributed, sign-fixed
    """``n`` Haar-distributed orthonormal rows in ``R^N``, from the keyed legacy stream
    ``RandomState([seed, key])`` -- rank-independent and nested by construction (see
    :py:func:`fv_zero_point_frame`)."""
    G = np.random.RandomState([seed, key]).standard_normal((n, N))   # row-major: row j is the same for every n > j
    Q, R = np.linalg.qr(G.T)                                         # reduced QR, Q: (N, n)
    return (Q * np.where(np.diag(R) >= 0, 1.0, -1.0)).T              # sign-fixed: unique given G


def fv_zero_point_frame(
        frame:   typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                           typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]),
                                                                           #   C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]),
                                                                           #   C+(rR[i], nD[i], rR[i+1]); C = () (a limitation)
        groups:  typ.Tuple[typ.Tuple[int, ...], ...] = (),                 # sharing partition (canonical_groups); () = unshared
        seed:    int = ZERO_FRAME_SEED,                                    # the Haar stream seed: a fixed convention
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down:  len=d, elm_shape=(nD[i], N[i]); seeded Haar rows, one draw per group
    typ.Tuple[NDArray, ...],  # up:    len=d, elm_shape=(rL[i], nU[i], rR[i+1]); identity-prefix, orthonormal
    typ.Tuple[NDArray, ...],  # left:  len=d, elm_shape=(rL[i], nD[i], rL[i+1]); identity-prefix, left-orthogonal
    typ.Tuple[NDArray, ...],  # right: len=d, elm_shape=(rR[i], nD[i], rR[i+1]); identity-prefix, right-orthogonal
]:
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
    - **TT cores** (``up`` / ``left`` / ``right``): identity prefixes -- exactly orthonormal, no draw. The end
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
    host numpy by design -- a convention, not data. A **stacked** template (stack ``C != ()``) raises
    ``NotImplementedError``: the zero-point frame exists for the optimizers' reference, and the optimizers
    take an unstacked point (``backend.optimization.optimizers._require_unstacked``).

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
    s = match_types('fv_zero_point_frame', frame=(frame, FRAME))
    if s['C']:
        raise NotImplementedError(
            "fv_zero_point_frame: a STACKED template (stack C = %r) is not supported. The zero-point frame "
            "exists for the optimizers' Newton reference, and the optimizers take an unstacked point "
            "(backend.optimization.optimizers._require_unstacked); build it per stack element." % (s['C'],))
    down = frame[0]
    d, N, nD, nU, rL, rR = s['d'], s['N'], s['nD'], s['nU'], s['rL'], s['rR']

    key = list(range(d))                                   # the stream key of each mode: its group's first mode
    for group in groups:
        if len({(nD[i], N[i]) for i in group}) != 1:
            raise ValueError("fv_zero_point_frame: sharing group %r has unequal Tucker-factor shapes %r; a "
                             "shared factor needs one (rank, size) per group"
                             % (tuple(group), [(nD[i], N[i]) for i in group]))
        for i in group:
            key[i] = min(group)

    for i in range(d):                                     # structural: the shapes must admit an orthonormal frame
        admissible = (nD[i] <= N[i] and nU[i] <= rL[i] * rR[i + 1]
                      and rL[i + 1] <= rL[i] * nD[i]
                      and rR[i] <= nD[i] * rR[i + 1])
        if not admissible:
            raise ValueError("fv_zero_point_frame: the template's core shapes at mode %d admit no orthonormal "
                             "frame (down %r, up %r, left %r, right %r)"
                             % (i, (nD[i], N[i]), (rL[i], nU[i], rR[i + 1]), (rL[i], nD[i], rL[i + 1]),
                                (rR[i], nD[i], rR[i + 1])))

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
        frame:    typ.Union[typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray], typ.Sequence[NDArray], typ.Sequence[NDArray]],
                            typ.Tuple[NDArray, NDArray, NDArray, NDArray]],     # ragged or uniform, (down, up, left, right), each len=d,
                                                                                #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        centers:  typ.Union[typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],
                            typ.Tuple[NDArray, NDArray]],                       # ragged or uniform, (Vc, Hc), each len=d,
                                                                                #   elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # tucker factors S_i^T: len=d, elm_shape=C+(nU[i], nD[i])
    typ.Tuple[NDArray, ...],        # bond factors T_i:     len=e, elm_shape=C+(rL[i+1], rR[i+1]); e = d-1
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
    d = match_types('fv_center_factors', frame=(frame, FRAME_RAGGED_OR_UNIFORM),
                    centers=(centers, CENTERS_RAGGED_OR_UNIFORM))['d']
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
    sizes with exactly-zero padding; its ``bond_pinvs`` carries one more slot, the last TT slot's boundary
    pass-through, so it has ``d`` slots (``bond_svals`` keeps ``d - 1``). At a shared uniform point
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors` adds the frame's UNIFORM companion and its
    group filters, zeroed on the companion's padded ``s_g`` levels.
    '''
    tucker_pinvs:  typ.Tuple[NDArray, ...]  # (S_i^T)^{+eps}. len=d,   elm_shape=C+(nDi, nUi)
    bond_pinvs:    typ.Tuple[NDArray, ...]  # T_i^{+eps}.     len=d-1, elm_shape=C+(rR(i+1), rL(i+1))
    tucker_svals:  typ.Tuple[NDArray, ...]  # sigma(S_i).     len=d,   elm_shape=C+(nUi,)
    bond_svals:    typ.Tuple[NDArray, ...]  # sigma(T_i).     len=d-1, elm_shape=C+(rR(i+1),)
    eps:           NDArray                  # absolute damping used, shape=C

    shared_data:   typ.Any = None                 # shared points: the frame's SF-T3 companion (sharing.SharedFrameData)
    tied_filters:  typ.Tuple[NDArray, ...] = ()   # per nontrivial group: f(s_g) at eps, elm_shape=C+(q_g,)


def fv_lift_factors(
        frame:              typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                      typ.Sequence[NDArray], typ.Sequence[NDArray]],    # (down, up, left, right), each len=d,
                                                                                        #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                        #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        centers:            typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],    # (Vc, Hc), each len=d,
                                                                                        #   elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])
        curvature_damping:  typ.Union[float, NDArray],                                  # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        rcond:              typ.Optional[float] = None,                                 # relative clip (linalg.damped_pseudo_inverse)
        left_boundary:      typ.Union[None, typ.Literal['ones']] = 'ones',              # 'ones' | None
        right_boundary:     typ.Union[None, typ.Literal['ones']] = 'ones',              # 'ones' | None
        who:                typ.Optional[str] = None,                                   # the caller named in an error; None: this function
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

    Requires an orthogonal frame and its own centers (the identities presume them; check-free, like all
    backend functions). Stack-aware: the factors and ``eps`` carry the frame stack ``C``; they broadcast over a
    tangent stack ``K`` in the lift. Dispatch is inferred. Each boundary leg must be open (``None``) or of size 1
    (``'ones'``), as for the metric (``ValueError`` otherwise; a closing vector is refused at any size); with ``None``
    the lift is that of the tensor with the leg open.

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
    s = match_types('fv_lift_factors', frame=(frame, FRAME), centers=(centers, CENTERS),
                    left_boundary=(left_boundary, METRIC_BOUNDARY), right_boundary=(right_boundary, METRIC_BOUNDARY),
                    notes={'left_boundary': _METRIC_BOUNDARY_NOTE, 'right_boundary': _METRIC_BOUNDARY_NOTE})
    if isinstance(curvature_damping, (int, float)) and curvature_damping < 0:
        raise ValueError('fv_lift_factors: curvature_damping must be >= 0 (it is relative to ||X||_HS); '
                         'got %r' % (curvature_damping,))
    tt_operations.require_open_or_size_one(who or 'fv_lift_factors', 'left', s['left_open'], s['rL'][0],
                                           _METRIC_NEEDS_OPEN_LEG.format(side='left'))
    tt_operations.require_open_or_size_one(who or 'fv_lift_factors', 'right', s['right_open'], s['rR'][s['d']],
                                           _METRIC_NEEDS_OPEN_LEG.format(side='right'))
    tucker_factors_T, bond_factors = fv_center_factors(frame, centers)

    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_factors_T, curvature_damping)))
    S0T = tucker_factors_T[0]
    norm_X = xnp.sqrt(xnp.sum(S0T * S0T, axis=(-2, -1)))       # ||X||_HS = ||S_0^T||_F, shape=C
    eps = curvature_damping * norm_X

    tucker = tuple(linalg.damped_pseudo_inverse(S_T, eps, rcond) for S_T in tucker_factors_T)
    bond = tuple(linalg.damped_pseudo_inverse(T, eps, rcond) for T in bond_factors)
    return LiftFactors(tucker_pinvs=tuple(p for p, _ in tucker), bond_pinvs=tuple(p for p, _ in bond),
                       tucker_svals=tuple(s for _, s in tucker), bond_svals=tuple(s for _, s in bond),
                       eps=eps)


def fv_absorb_weights(
        coordinates:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # X, (V, H), each len=d,
                                                                                #   elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])
        weights:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                                #   elm_shapes C+(nD[i],), C+(nU[i],), C+(rL[i],), C+(rR[i+1],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # weighted tucker_coordinates: X, len=d, elm_shape=K+C+(nU[i], N[i])
    typ.Tuple[NDArray, ...],  # weighted tt_coordinates:     X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])
]:
    """Absorb the four-family metric weights into the COORDINATE cores (the tangent metric on coordinates,
    i.e. on the coordinates): ``up`` -> V's ``nU`` leg; ``down``/``left``/``right`` -> H's
    ``nD``/``rL``/``rR`` legs. The frame is left orthonormal and untouched. ``corewise_stack_norm`` of the
    result is the weighted (Grasedyck-Kramer) tangent norm. All families are len=d (one per coordinate core).

    **The weight is frame-like (stack ``C``) while the coordinates carry ``K + C``, and the broadcast is
    free**: the single leading ``'...'`` right-aligns, so one metric per base point lifts over the ``K``
    tangent vectors at that point. That works *only because* ``C`` is innermost -- the library-wide
    frame-inner convention (``docs/batching_and_stacking.md``). Do not read the weight as carrying
    ``K+C``: it does not, and conflating the two was a real bug once
    (``docs/contributor/weighted_internals.md``). So the weights' stack is the trailing part of the coordinates'
    stack (``()`` included: one metric for every tangent); any other is refused (``ValueError``)."""
    match_types('fv_absorb_weights', coordinates=(coordinates, COORDINATES), weights=(weights, FRAME_WEIGHTS))
    xnp, _, _ = get_backend(False, tree_contains_jax((coordinates, weights)))
    V_cores, H_cores = coordinates
    down, up, left, right = weights
    wV = tuple(xnp.einsum('...i,...io->...io', w, V) for w, V in zip(up, V_cores))
    wH = tuple(xnp.einsum('...aib,...a,...i,...b->...aib', H, lf, w, rt)
               for H, lf, w, rt in zip(H_cores, left, down, right))
    return wV, wH


def fv_weights_consistent(
        coordinates:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # X, (V, H), each len=d,
                                                                                #   elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])
        weights:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                                #   elm_shapes C+(nD[i],), C+(nU[i],), C+(rL[i],), C+(rR[i+1],)
) -> bool:                                                                      # whether the weights fit the coordinates
    """True iff the four weight families (each len=d) can be absorbed into ``coordinates``, as
    :py:func:`fv_absorb_weights` takes them. A predicate: it does not raise on any such misfit.

    Ranks: down<->H.nD (axis -2), up<->V.nU (axis -2), left<->H.rL (axis -3), right<->H.rR (axis -1).

    Stacks -- the **trailing rule**: a weight is **frame-like**, carrying the frame stack ``C``, while the
    coordinates carry ``K + C`` (a ``K``-batch of tangents at one frame shares the one metric). So the
    weight's stack must be the **trailing (inner) part** of the coordinate stack -- exactly the rule
    a tangent applies to its (frame, coordinates) pair, with the weight playing the frame's role.
    Absorption then broadcasts ``C`` over ``K + C`` for free through the leading ``'...'`` (which works
    because ``C`` is innermost). ``K`` may be empty, the common case.

    Like the coordinates themselves, this predicate is **blind to the frame**: a weight whose stack is the
    whole coordinate stack also passes, reading as ``C_w = K + C`` (that many base points, one tangent each)
    -- a legitimate absorption. Whether the weight is the metric of *this* tangent's frame needs the frame,
    and is checked by the weighted members of ``T3Tangent`` at the tangent level.
    """
    try:
        match_types('fv_weights_consistent', coordinates=(coordinates, COORDINATES), weights=(weights, FRAME_WEIGHTS))
    except (TypeError, ValueError):
        return False
    return True


_FRAME_WEIGHTS_A = FRAME_WEIGHTS.renamed(nD='nDA', nU='nUA', rL='rLA', rR='rRA')
_FRAME_WEIGHTS_B = FRAME_WEIGHTS.renamed(nD='nDB', nU='nUB', rL='rLB', rR='rRB')


def fv_concatenate_weights(
        weights_A:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                              typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                              #   elm_shapes C+(nDA[i],), C+(nUA[i],), C+(rLA[i],), C+(rRA[i+1],)
        weights_B:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                              typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                              #   elm_shapes C+(nDB[i],), C+(nUB[i],), C+(rLB[i],), C+(rRB[i+1],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_weights:  len=d, elm_shape=C+(mD[i],); mD[i] = nDA[i] + nDB[i]
    typ.Tuple[NDArray, ...],  # up_weights:    len=d, elm_shape=C+(mU[i],); mU[i] = nUA[i] + nUB[i]
    typ.Tuple[NDArray, ...],  # left_weights:  len=d, elm_shape=C+(sL[i],); sL[i] = rLA[i] + rLB[i]
    typ.Tuple[NDArray, ...],  # right_weights: len=d, elm_shape=C+(sR[i+1],); sR[i] = rRA[i] + rRB[i]
]:
    """Per-edge concatenation of two frame-weight 4-tuples (the '+' combine; ranks add). Last-axis ``concatenate``;
    the shared ``C`` stack rides along."""
    match_types('fv_concatenate_weights', weights_A=(weights_A, _FRAME_WEIGHTS_A),
                weights_B=(weights_B, _FRAME_WEIGHTS_B))
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))
    return tuple(tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(fA, fB))
                 for fA, fB in zip(weights_A, weights_B))


def fv_kronecker_weights(
        weights_A:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                              typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                              #   elm_shapes SA+(nDA[i],), SA+(nUA[i],), SA+(rLA[i],), SA+(rRA[i+1],);
                                                                              #   SA is C or ()
        weights_B:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                              typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                              #   elm_shapes SB+(nDB[i],), SB+(nUB[i],), SB+(rLB[i],), SB+(rRB[i+1],);
                                                                              #   SB is C or ()
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_weights:  len=d, elm_shape=C+(mD[i],); mD[i] = nDA[i] nDB[i]
    typ.Tuple[NDArray, ...],  # up_weights:    len=d, elm_shape=C+(mU[i],); mU[i] = nUA[i] nUB[i]
    typ.Tuple[NDArray, ...],  # left_weights:  len=d, elm_shape=C+(sL[i],); sL[i] = rLA[i] rLB[i]
    typ.Tuple[NDArray, ...],  # right_weights: len=d, elm_shape=C+(sR[i+1],); sR[i] = rRA[i] rRB[i]
]:
    """Per-edge Kronecker product of two frame-weight 4-tuples (the Hadamard combine; ranks multiply).
    Last-axis outer product over the stack (A-major); NOT np.kron.

    Each operand's weights have the stack ``C``, or none: weights with no stack are the same for every element of
    the stack, so a product with stacked weights has the stack ``C``."""
    s = match_types('fv_kronecker_weights', weights_A=(weights_A, _FRAME_WEIGHTS_A.renamed(C='SA')),
                    weights_B=(weights_B, _FRAME_WEIGHTS_B.renamed(C='SB')))
    if () not in (s['SA'], s['SB']) and s['SA'] != s['SB']:
        raise ValueError('fv_kronecker_weights: weights_A have the stack %s and weights_B the stack %s; each operand\'s '
                         'weights have one stack C, or none.' % (s['SA'], s['SB']))
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))

    def kv(a, b):
        ss = xnp.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(ss + (a.shape[-1] * b.shape[-1],))

    return tuple(tuple(kv(a, b) for a, b in zip(fA, fB)) for fA, fB in zip(weights_A, weights_B))


def t3weights_to_t3frameweights(
        t3_weights:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                               #   elm_shapes C+(n[i],), C+(r[i],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_weights:  len=d, elm_shape=C+(n[i],); tucker_weights
    typ.Tuple[NDArray, ...],  # up_weights:    len=d, elm_shape=C+(n[i],); tucker_weights
    typ.Tuple[NDArray, ...],  # left_weights:  len=d, elm_shape=C+(r[i],); tt_weights[:-1]
    typ.Tuple[NDArray, ...],  # right_weights: len=d, elm_shape=C+(r[i+1],); tt_weights[1:]
]:
    """Build frame weights (a tangent metric) from base-point edge weights ``(tucker_weights, tt_weights)``.

    ``down = up = tucker_weights``; ``left = tt_weights[:-1]``, ``right = tt_weights[1:]``. The TT slicing
    encodes the convention that ``H_i``'s left bond is TT bond ``i`` and its right bond is bond ``i+1`` --
    non-obvious, hence a named function. The result is a valid ``T3FrameWeights``; it pairs with a
    **minimal-rank** tangent (where the up/complement rank ``nU`` equals the Tucker rank ``nD``, e.g. from
    ``t3svd``). A non-minimal tangent has ``nU < nD`` and would mismatch the up family at use."""
    match_types('t3weights_to_t3frameweights', t3_weights=(t3_weights, T3_WEIGHTS))
    tucker_weights, tt_weights = t3_weights
    down = tuple(tucker_weights)
    up = tuple(tucker_weights)
    left = tuple(tt_weights[:-1])
    right = tuple(tt_weights[1:])
    return down, up, left, right


def fv_weighted_norm(
        coordinates:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],   # X, (V, H), each len=d,
                                                                                 #   elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])
        weights:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                typ.Sequence[NDArray], typ.Sequence[NDArray]],   # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                                 #   elm_shapes C+(nD[i],), C+(nU[i],), C+(rL[i],), C+(rR[i+1],)
        n_stack:      int,                                                       # how many leading stack axes are kept
) -> NDArray:                                                                    # shape=stack; the leading n_stack axes of K+C
    """Weighted (Grasedyck-Kramer) coordinate norm of a tangent's coordinates: the corewise stack-norm of
    the weight-absorbed coordinates. The frame (orthonormal) is not needed. Backend twin of
    ``T3Tangent.weighted_norm``."""
    match_types('fv_weighted_norm', coordinates=(coordinates, COORDINATES), weights=(weights, FRAME_WEIGHTS))
    return corewise.corewise_stack_norm(fv_absorb_weights(coordinates, weights), n_stack)


def fv_weighted_inner(
        coordinates_A:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # X, (V, H), each len=d,
                                                                                  #   elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])
        coordinates_B:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # X, (V, H), each len=d,
                                                                                  #   elm_shapes KB+C+(nU[i], N[i]), KB+C+(rL[i], nD[i], rR[i+1]);
                                                                                  #   KB is a trailing part of K
        weights:        typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                  typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down_weights, up_weights, left_weights, right_weights), each len=d,
                                                                                  #   elm_shapes C+(nD[i],), C+(nU[i],), C+(rL[i],), C+(rR[i+1],)
        n_stack:        int,                                                      # how many leading stack axes are kept
) -> NDArray:                                                                     # shape=stack; the leading n_stack axes of K+C
    """Weighted coordinate inner product ``<absorb(W,A), absorb(W,B)>`` w.r.t. one metric ``weights`` --
    the corewise stack-dot of the two weight-absorbed coordinates. The caller checks same-frame. Backend
    twin of ``T3Tangent.weighted_inner``. ``B``'s stack is ``A``'s or a trailing part of it (the frame's ``C`` alone,
    say): each tangent of ``A`` is paired with the ``B`` its trailing axes name."""
    s = match_types('fv_weighted_inner', coordinates_A=(coordinates_A, COORDINATES),
                    coordinates_B=(coordinates_B, COORDINATES.renamed(K='KB')), weights=(weights, FRAME_WEIGHTS))
    K, KB = s['K'], s['KB']
    if KB != K[len(K) - len(KB):]:
        raise ValueError('fv_weighted_inner: coordinates_A have the stack %s and coordinates_B the stack %s; the stack of '
                         'coordinates_B is that of coordinates_A or a trailing part of it.' % (K + s['C'], KB + s['C']))
    return corewise.corewise_stack_dot(fv_absorb_weights(coordinates_A, weights),
                                       fv_absorb_weights(coordinates_B, weights), n_stack)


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
