# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The padded frame at a zero-padded rank increase, on ragged frame data.

``fv_empty_frame`` is the frame of the zero tensor. ``fv_padded_frame`` is the hint-free start: an old frame in the
leading slots of every store (the four families of frame cores, down / up / left / right, each named for the side of
its edges that its cores occupy; :doc:`/frame_variations`, "Four rank stores"), and the new slots completed by a
data-independent convention.
``tv_align_padded_frame`` is one alignment step: every completion replaced by the leading new directions of a tangent
vector at the frame, the old blocks held fixed (unrooted message passing over the T3 tree's directed edges).
``fv_aligned_padded_frame`` is the loop: from the start at oversampled working ranks, steps against the projection of
one fixed tensor, a truncating pass to the target ranks, then two-colour passes in ``(('D', 'L'), ('U', 'R'))`` pairs.
The ``ALIGN_*`` constants are the loop's defaults, named once here. Everything runs eagerly unless the loop is asked for
jit (``use_jit``): then the old frame goes to jax and the loop calls a memoized jitted step.

A limitation of this implementation, not of the mathematics: ``fv_padded_frame``, ``tv_align_padded_frame`` and
``fv_aligned_padded_frame`` take frames with boundary legs of size 1 (``rL[0] = rR[d] = 1``) and ranks with boundary TT
ranks 1, and refuse others.
"""
import functools as ft
import time
import typing as typ
import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
from t3toolbox.backend.base.common import *
import t3toolbox.backend.algebra.fv_operations as fv_operations
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.base.type_patterns import match_types, type_pattern
from t3toolbox.backend.algebra.algebra_types import FRAME, MODE_SIZES, TUCKER_RANKS, TT_RANKS

__all__ = [
    'ALIGN_OVERSAMPLING',
    'ALIGN_OVERSAMPLED_PASSES',
    'ALIGN_MAX_PASSES',
    'ALIGN_TOL',
    'ALIGN_ALTERNATE',
    'fv_empty_frame',
    'fv_padded_frame',
    'fv_padded_centers',
    'tv_align_padded_frame',
    'fv_aligned_padded_frame',
]

# The old frame and the old point's centers: their stores are the old blocks of a padded frame, old_nD and so on.
_OLD_FRAME = FRAME.renamed(nD='old_nD', nU='old_nU', rL='old_rL', rR='old_rR')
_OLD_CENTERS = type_pattern('None | (Vc, Hc), each len=d, elm_shapes C+(old_nU[i], N[i]), '
                            'C+(old_rL[i], old_nD[i], old_rR[i+1])')
# A tangent at a frame, with no stack of its own: the alignment reads one tensor per frame.
_COORDINATES_AT_FRAME = type_pattern('X, (V, H), each len=d, elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])')

ALIGN_OVERSAMPLING = 5          # the alignment loops' defaults, named once; the members and the frontend twins use them
ALIGN_OVERSAMPLED_PASSES = 2
ALIGN_MAX_PASSES = 10
ALIGN_TOL = 0.05
ALIGN_ALTERNATE = True

_STORE_NAMES = ('down', 'up', 'left', 'right')
_STORE_LETTERS = ('D', 'U', 'L', 'R')                       # a frame's stores in physical order (T3Frame.data)
_COLOURS = (('D', 'L'), ('U', 'R'))                         # the two-colour passes (alternate=True), in pass order


def _update_stores(
        update:  typ.Collection[str],   # single store letters, any order, e.g. ('D', 'L'): D down, U up, L left, R right
) -> typ.Tuple[str, ...]:               # the same letters in _STORE_LETTERS order: one jit static per set
    """``update`` validated and canonicalized; ``ValueError`` otherwise, naming the letters."""
    if (isinstance(update, str) or not update or len(set(update)) != len(update)
            or not set(update) <= set(_STORE_LETTERS)):
        message = ("update must be a non-empty tuple of the store letters 'D', 'U', 'L', 'R' without repeats "
                   "(D down, U up, L left, R right), e.g. ('D', 'L'); got %r" % (update,))
        if isinstance(update, str) or 'O' in update:      # every str is a 2026.4.0 call
            message += ("; that is the 2026.4.0 form, whose 'U' was the Tucker store (now 'D') and 'O' the "
                        "TT-shaped store (now 'U'): swap each letter and pass a tuple, e.g. 'UL' -> ('D', 'L'), "
                        "not ('U', 'L'), which now means up and left")
        raise ValueError(message)
    return tuple(c for c in _STORE_LETTERS if c in update)


def _frame_core_shapes(
        shape:        typ.Sequence[int],   # value=(N[0],...,N[d-1])
        down_ranks:   typ.Sequence[int],   # value=(nD[0],...,nD[d-1])
        up_ranks:     typ.Sequence[int],   # value=(nU[0],...,nU[d-1])
        left_ranks:   typ.Sequence[int],   # value=(rL[0],...,rL[d])
        right_ranks:  typ.Sequence[int],   # value=(rR[0],...,rR[d])
        stack_shape:  typ.Sequence[int],   # value=C
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[int, ...], ...],   # down:  len=d, elm_value=C+(nD[i], N[i])
    typ.Tuple[typ.Tuple[int, ...], ...],   # up:    len=d, elm_value=C+(rL[i], nU[i], rR[i+1])
    typ.Tuple[typ.Tuple[int, ...], ...],   # left:  len=d, elm_value=C+(rL[i], nD[i], rL[i+1])
    typ.Tuple[typ.Tuple[int, ...], ...],   # right: len=d, elm_value=C+(rR[i], nD[i], rR[i+1])
]:
    """The core shapes of a frame with these stores (the frame's ``t3_operations.t3_core_shapes``)."""
    vs = tuple(stack_shape)
    d = len(shape)
    down = tuple(vs + (down_ranks[i], shape[i]) for i in range(d))
    up = tuple(vs + (left_ranks[i], up_ranks[i], right_ranks[i + 1]) for i in range(d))
    left = tuple(vs + (left_ranks[i], down_ranks[i], left_ranks[i + 1]) for i in range(d))
    right = tuple(vs + (right_ranks[i], down_ranks[i], right_ranks[i + 1]) for i in range(d))
    return down, up, left, right


def _require_padded_layout(
        who:     str,                                         # the function, for the message
        name:    str,                                         # the frame's argument, for the message
        shape:   typ.Tuple[int, ...],                         # value=(N[0],...,N[d-1])
        stack:   typ.Tuple[int, ...],                         # value=C
        stores:  typ.Tuple[typ.Tuple[int, ...], typ.Tuple[int, ...],
                           typ.Tuple[int, ...], typ.Tuple[int, ...]],  # the frame's stores nD, nU, rL, rR, from its caller's parse
) -> None:
    """``ValueError`` unless a frame has the layout this file works with: boundary legs of size 1, a limitation of the
    implementation; and the stores an orthogonal representation has at the frame's own down and left widths."""
    nD, nU, rL, rR = stores
    if rL[0] != 1 or rR[-1] != 1:
        raise ValueError('%s: %s has the boundary legs rL[0] = %d and rR[d] = %d. The padded frames are built for '
                         'boundary legs of size 1 only, a limitation of this implementation.'
                         % (who, name, rL[0], rR[-1]))
    expected = ranks.compute_orthogonal_representation_ranks(shape, nD, rL)
    if expected == tuple(stores):
        return
    for store, cores, core_shapes in zip(_STORE_NAMES, _frame_core_shapes(shape, *stores, stack),
                                         _frame_core_shapes(shape, *expected, stack)):
        for i, (core, core_shape) in enumerate(zip(cores, core_shapes)):
            if core != core_shape:
                raise ValueError('%s: %s %s[%d] has shape %r; an orthogonal representation with down widths %r and '
                                 'left widths %r (stack %r) has %r there.'
                                 % (who, name, store, i, core, nD, rL, stack, core_shape))


def _rank_stores(
        shape:         typ.Sequence[int],   # value=(N[0],...,N[d-1])
        tucker_ranks:  typ.Sequence[int],   # value=(n[0],...,n[d-1])
        tt_ranks:      typ.Sequence[int],   # value=(r[0],...,r[d]); r[0] = r[d] = 1, else refused
        which:         str,                 # 'target' | 'old' | 'output', for the message
) -> typ.Tuple[
    typ.Tuple[int, ...],   # nD: value=(nD[0],...,nD[d-1])
    typ.Tuple[int, ...],   # nU: value=(nU[0],...,nU[d-1])
    typ.Tuple[int, ...],   # rL: value=(rL[0],...,rL[d])
    typ.Tuple[int, ...],   # rR: value=(rR[0],...,rR[d])
]:
    """The stores of an orthogonal representation at these ranks; ``ValueError`` on boundary TT ranks other than 1, a
    limitation of this implementation."""
    stores = ranks.compute_orthogonal_representation_ranks(shape, tuple(tucker_ranks), tuple(tt_ranks))
    if tt_ranks[0] != 1 or tt_ranks[-1] != 1:
        raise ValueError('the %s boundary TT ranks are (%d, %d). The padded frames are built for boundary TT ranks of 1 '
                         'only, a limitation of this implementation.' % (which, tt_ranks[0], tt_ranks[-1]))
    return stores


def _require_contains(
        old_stores:     typ.Tuple[typ.Tuple[int, ...], ...],   # (nD, nU, rL, rR) of the old frame
        target_stores:  typ.Tuple[typ.Tuple[int, ...], ...],   # (nD, nU, rL, rR) of the target
) -> None:
    """``ValueError`` unless every target store is at least the old frame's."""
    for name, old, new in zip(_STORE_NAMES, old_stores, target_stores):
        for i, (a, b) in enumerate(zip(old, new)):
            if b < a:
                raise ValueError('the target %s store %d is %d, below the old frame\'s %d: the target ranks must '
                                 'contain the old structure' % (name, i, b, a))


_SEED_TAGS = {'down': 0, 'up': 1, 'left': 2, 'right': 3}   # the store-kind part of a seed stream's key


def _seed_rows(
        store:  str,   # 'down' | 'up' | 'left' | 'right'
        key:    int,   # the core's mode; for a Tucker factor, its sharing group's first mode
        seed:   int,
        w:      int,   # the old width: the slots already filled
        k:      int,   # the number of new slots
        p:      int,   # the seed length: the mode size (down) or the real rows of the core's matricization or unfolding
) -> NDArray:          # HOST float64, shape=(k, p): rows w .. w+k-1 of the keyed stream (slot s seeded by row s)
    """The hint-free convention's seeds: slot-indexed rows of the keyed stream ``RandomState([seed, store tag, key])``."""
    return np.random.RandomState([seed, _SEED_TAGS[store], key]).standard_normal((w + k, p))[w:]


def _embed(
        A:      NDArray,             # shape=C+S
        shape:  typ.Sequence[int],   # value=T; one width per axis of S, each at least S's
) -> NDArray:                        # shape=C+T; A in the leading slots, zeros elsewhere
    """An old core in the leading slots of a larger core."""
    nC = A.ndim - len(shape)
    return linalg.pad_or_truncate(A, [(0, 0)] * nC + [(0, t - a) for t, a in zip(shape, A.shape[nC:])])


def _padded_core(
        old:     NDArray,                     # C+(q1, q2, q3): an old TT or up core
        widths:  typ.Tuple[int, int, int],    # value=(w1, w2, w3); the padded core's widths, each at least old's
        axis:    int,                         # -3 | -2 | -1: the output axis; the other two, in order, index the rows
        store:   str,                         # 'up' | 'left' | 'right'
        key:     int,                         # the core's mode
        seed:    int,
) -> NDArray:                                 # shape=C+(w1, w2, w3); old in the leading slots, then the completed new
                                              #   output slots
    """A TT or up core of the padded frame: the old core embedded, its new output slots the seeds completed against it."""
    xnp, _, _ = get_backend(False, tree_contains_jax(old))
    row_widths = list(widths)
    out_width = row_widths.pop(axis)
    old_C_xyc = xnp.moveaxis(old, axis, -1)
    C = tuple(old_C_xyc.shape[:-3])
    c = int(old_C_xyc.shape[-1])
    p1, p2 = row_widths
    emb_C_xyc = _embed(old_C_xyc, (p1, p2, c))
    seeds_xk = _seed_rows(store, key, seed, c, out_width - c, p1 * p2).T
    seeds_Cxk = xnp.broadcast_to(xnp.asarray(seeds_xk, dtype=old.dtype), C + seeds_xk.shape)
    new_Cxk = linalg.pinned_completion(emb_C_xyc.reshape(C + (p1 * p2, c)), seeds_Cxk, out_width - c)
    new_C_xyk = new_Cxk.reshape(C + (p1, p2, out_width - c))
    return xnp.moveaxis(xnp.concatenate([emb_C_xyc, new_C_xyk], axis=-1), -1, axis)


def _padded_tucker_factor(
        D0:    NDArray,   # C+(s, N): an old Tucker factor
        n:     int,       # the padded Tucker width, n >= s
        key:   int,       # the stream key: the sharing group's first mode
        seed:  int,
) -> NDArray:             # C+(n, N): D0's rows, then n - s seed rows completed against them
    """A Tucker factor of the padded frame: the old rows, then the keyed seeds completed against them."""
    xnp, _, _ = get_backend(False, tree_contains_jax(D0))
    C = tuple(D0.shape[:-2])
    s, N = (int(m) for m in D0.shape[-2:])
    seeds_Nk = _seed_rows('down', key, seed, s, n - s, N).T
    seeds_CNk = xnp.broadcast_to(xnp.asarray(seeds_Nk, dtype=D0.dtype), C + seeds_Nk.shape)
    new_CNk = linalg.pinned_completion(D0.swapaxes(-2, -1), seeds_CNk, n - s)
    return xnp.concatenate([D0, new_CNk.swapaxes(-2, -1)], axis=-2)


def fv_empty_frame(
        shape:        typ.Sequence[int],        # value=(N[0],...,N[d-1])
        stack_shape:  typ.Sequence[int] = (),   # value=C
        use_jax:      bool = False,             # array-free constructor: the flag chooses the output type
) -> typ.Tuple[                 # the frame of the zero tensor (default float): rL = (1, 0, ..., 0), rR = (0, ..., 0, 1)
    typ.Tuple[NDArray, ...],    # down:  len=d, elm_shape=C+(0, N[i])
    typ.Tuple[NDArray, ...],    # up:    len=d, elm_shape=C+(rL[i], 0, rR[i+1])
    typ.Tuple[NDArray, ...],    # left:  len=d, elm_shape=C+(rL[i], 0, rL[i+1])
    typ.Tuple[NDArray, ...],    # right: len=d, elm_shape=C+(rR[i], 0, rR[i+1])
]:
    """The frame of the zero tensor: the orthogonal representation's layout at Tucker ranks 0 and TT ranks
    ``(1, 0, ..., 0, 1)``.

    Examples
    --------
    Every rank axis has width 0 except the tensor's two boundary legs, ``rL[0]`` and ``rR[d]``:

    >>> import t3toolbox.backend.algebra.padded_frames as padded_frames
    >>> down, up, left, right = padded_frames.fv_empty_frame((5, 6, 7))
    >>> print([D.shape for D in down], [G.shape for G in left], [G.shape for G in right])
    [(0, 5), (0, 6), (0, 7)] [(1, 0, 0), (0, 0, 0), (0, 0, 0)] [(0, 0, 0), (0, 0, 0), (0, 0, 1)]

    It is the orthogonal representation of the rank-0 Tucker tensor train, here with a stack ``C = (2,)``:

    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> x = t3.TuckerTensorTrain.zeros((5, 6, 7), (0, 0, 0), (1, 0, 0, 1), stack_shape=(2,))
    >>> frame = fvc.t3_orthogonal_representations(x.data)[0]
    >>> empty = padded_frames.fv_empty_frame((5, 6, 7), stack_shape=(2,))
    >>> print(all(a.shape == b.shape for f, g in zip(frame, empty) for a, b in zip(f, g)))
    True
    """
    s = match_types('fv_empty_frame', shape=(shape, MODE_SIZES), stack_shape=(stack_shape, 'value=C'))
    xnp, _, _ = get_backend(False, use_jax)
    d, N = s['d'], s['N']
    stores = ranks.compute_orthogonal_representation_ranks(N, (0,) * d, (1,) + (0,) * (d - 1) + (1,))
    return tuple(tuple(xnp.zeros(core_shape) for core_shape in core_shapes)
                 for core_shapes in _frame_core_shapes(N, *stores, s['C']))


def fv_padded_centers(
        old_centers:  typ.Optional[typ.Tuple[typ.Sequence[NDArray],
                                             typ.Sequence[NDArray]]],     # None | (Vc, Hc), each len=d,
                                                                          #   elm_shapes C+(old_nU[i], N[i]), C+(old_rL[i], old_nD[i], old_rR[i+1])
        frame:        typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                 #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                 #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                          # Vc: len=d, elm_shape=C+(nU[i], N[i])
    typ.Tuple[NDArray, ...],                          # Hc: len=d, elm_shape=C+(rL[i], nD[i], rR[i+1])
]:
    """The centers of the old point at a padded frame: the old centers in the leading slots, zeros elsewhere.

    ``frame`` is any frame with the old frame in the leading slots of every store and the old point's coordinates
    zero on the new slots: :py:func:`fv_padded_frame`, each pass of :py:func:`fv_aligned_padded_frame`, and its
    result. The old point is then the point of ``(frame, fv_padded_centers(old_centers, frame))``. With
    ``old_centers=None`` the point is the zero tensor and the centers are zeros. In the frame's array type and dtype.
    The old centers have the frame's stack and mode sizes, and no rank wider than the frame's (``ValueError``
    otherwise).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.padded_frames as padded_frames
    >>> import t3toolbox.backend.algebra.t3_conversions as t3c
    >>> np.random.seed(0)
    >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
    >>> old_frame, old_centers = fvc.t3_orthogonal_representations(x_old.data)
    >>> frame = padded_frames.fv_padded_frame(old_frame, (3, 4, 3), (1, 3, 3, 1))
    >>> centers = padded_frames.fv_padded_centers(old_centers, frame)
    >>> bool(np.allclose(t3c.t3_to_dense(fvo.fv_point_cores(frame, centers)), x_old.to_dense()))
    True
    """
    s = match_types('fv_padded_centers', old_centers=(old_centers, _OLD_CENTERS), frame=(frame, FRAME))
    d = s['d']
    if old_centers is not None:
        for family, sites in (('nU', range(d)), ('rL', range(d)), ('nD', range(d)), ('rR', range(1, d + 1))):
            for i in sites:
                if s['old_' + family][i] > s[family][i]:
                    raise ValueError("fv_padded_centers: old_centers has old_%s[%d] = %d, wider than the frame's %s[%d] "
                                     "= %d. A padded frame holds the old one, so each of its widths is at least the old "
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


def fv_padded_frame(
        old_frame:     typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                 typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                  #   elm_shapes C+(old_nD[i], N[i]), C+(old_rL[i], old_nU[i], old_rR[i+1]),
                                                                                  #   C+(old_rL[i], old_nD[i], old_rL[i+1]), C+(old_rR[i], old_nD[i], old_rR[i+1])
        tucker_ranks:  typ.Sequence[int],                                        # value=(n[0],...,n[d-1]); the target's
        tt_ranks:      typ.Sequence[int],                                        # value=(r[0],...,r[d]); the target's, r[0] = r[d] = 1

        sharing:       typ.Optional[typ.Sequence] = None,                        # None | len=d; a group label per mode
        seed:          int = ZERO_FRAME_SEED,                                    # the keyed seed streams of the completions
) -> typ.Tuple[                 # (nD, nU, rL, rR) = compute_orthogonal_representation_ranks(N, n, r)
    typ.Tuple[NDArray, ...],    # down:  len=d, elm_shape=C+(nD[i], N[i]); the old rows bitwise, then the seeded completion
    typ.Tuple[NDArray, ...],    # up:    len=d, elm_shape=C+(rL[i], nU[i], rR[i+1]); the old block bitwise, then seeded
    typ.Tuple[NDArray, ...],    # left:  len=d, elm_shape=C+(rL[i], nD[i], rL[i+1]); the old block bitwise, then seeded;
                                #   left[d-1] see below
    typ.Tuple[NDArray, ...],    # right: len=d, elm_shape=C+(rR[i], nD[i], rR[i+1]); the old block bitwise, then seeded;
                                #   right[0] see below
]:
    """The hint-free padded frame: the old frame in the leading slots, the new slots by the hint-free convention.

    The end cores ``left[d-1]`` and ``right[0]`` keep the old content, zero-padded: from a nonzero old point their
    outer legs gain no slot. From the zero tensor, whose end cores are empty, they are the unit core with a one in
    the first entry, as after an alignment step.

    The old frame has the layout of an orthogonal representation (``fv_empty_frame`` for the zero tensor), and each
    target store is at least the old frame's. The old frame's boundary legs and the target's boundary TT ranks are 1:
    a limitation of this implementation."""
    s = match_types('fv_padded_frame', old_frame=(old_frame, _OLD_FRAME), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                    tt_ranks=(tt_ranks, TT_RANKS), sharing=(None if sharing is None else tuple(sharing), 'None | len=d'))
    d, shape = s['d'], s['N']
    old_stores = (s['old_nD'], s['old_nU'], s['old_rL'], s['old_rR'])
    _require_padded_layout('fv_padded_frame', 'old_frame', shape, s['C'], old_stores)
    xnp, _, _ = get_backend(False, tree_contains_jax(old_frame))
    down0, up0, left0, right0 = (tuple(xnp.asarray(c) for c in cores) for cores in old_frame)

    new_stores = _rank_stores(shape, tucker_ranks, tt_ranks, 'target')
    _require_contains(old_stores, new_stores)

    groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
    for group in groups:
        for which, stores in (('old frame', old_stores), ('target', new_stores)):
            widths = tuple(stores[0][i] for i in group)
            if len(set(widths)) != 1:
                raise ValueError('sharing group %r has unequal Tucker stores %r in the %s; a shared factor needs one '
                                 'width per group' % (group, widths, which))

    nD, nU, rL, rR = new_stores
    first = tuple(next(group[0] for group in groups if i in group) for i in range(d))   # each mode's stream key
    factors = tuple(_padded_tucker_factor(down0[i], nD[i], i, seed) if first[i] == i else None for i in range(d))
    down = tuple(factors[first[i]] for i in range(d))                                   # one array per group
    old_nD, _, old_rL, old_rR = old_stores
    up = tuple(_padded_core(up0[i], (rL[i], nU[i], rR[i + 1]), -2, 'up', i, seed) for i in range(d))
    left = (tuple(_padded_core(left0[i], (rL[i], nD[i], rL[i + 1]), -1, 'left', i, seed) for i in range(d - 1))
            + (_end_core(left0[d - 1], (old_rL[d - 1], old_nD[d - 1], old_rL[d]), (rL[d - 1], nD[d - 1], rL[d]), -1),))
    right = ((_end_core(right0[0], (old_rR[0], old_nD[0], old_rR[1]), (rR[0], nD[0], rR[1]), -3),)
             + tuple(_padded_core(right0[i], (rR[i], nD[i], rR[i + 1]), -3, 'right', i, seed) for i in range(1, d)))
    return down, up, left, right


# --------------------------------------------------------------------------------------------------
# One alignment step. Every directed edge of the T3 tree (leaf -> core, core -> core both ways, core -> leaf) gets a
# new completion: the leading directions of the tangent vector's content at that edge, off the pinned old block.
# The content is assembled from messages passed inward from the far side of the edge (step 1, at the old
# completions) and from the new completions of the edges feeding it (step 2), with no root.
#
# The scan and map bodies below take positional tuples of arrays of different shapes, which a signature comment
# cannot state; each body's docstring lists them, at site i, in these letters (tv_align_padded_frame's):
#   nD[i], nU[i], rL[i], rR[i]                          the frame's stores
#   old_nD[i], old_nU[i], old_rL[i], old_rR[i]          their old blocks (nD0, nU0, rL0, rR0 in the code)
#   kD[i] = nD[i] - old_nD[i], and kU, kL, kR so        their completions
#   new_nD[i], new_nU[i], new_rL[i], new_rR[i]          the output frame's stores (nD1, nU1, rL1, rR1 in the code)
#   k1D[i] = new_nD[i] - old_nD[i], and k1U, k1L, k1R   its completions
#   zU[i], zL[i], zR[i], zD[i]                          the widths of the messages' Gram roots (_root)
# An "old completion" below is the frame's completion before this step, which the step replaces; it is not the old
# point's block. The bodies are made of contract strings, which check their operands; the step's caller parses its
# arguments once. The uniform step reuses _left_message_step, _right_message_step, _new_coordinates, _edge_content,
# _unfold, _fold and _root on the same operands at padded widths.
# --------------------------------------------------------------------------------------------------
def _unfold(
        X:     NDArray,   # C+(a, n, b)
        axis:  int,       # -3 | -2 | -1: the slot that becomes the columns
) -> NDArray:             # C+(rows, cols): the other two slots, row-major, as the rows
    """A core reshaped with one slot as the columns: an unfolding for an end slot, a matricization for the middle
    slot (core axes only)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(X))
    Y = xnp.moveaxis(X, axis, -1)
    return Y.reshape(Y.shape[:-3] + (Y.shape[-3] * Y.shape[-2], Y.shape[-1]))


def _fold(
        F:            NDArray,             # C+(rows, cols): a matricization or unfolding
        core_widths:  typ.Sequence[int],   # len=3; a core's widths: the two off `axis` multiply to rows, the one at
                                           #   `axis` is not read
        axis:         int,                 # -3 | -2 | -1: the slot the columns become
) -> NDArray:                              # shape=C+(a, n, b); core_widths with cols at `axis`
    """The inverse of :py:func:`_unfold`."""
    xnp, _, _ = get_backend(False, tree_contains_jax(F))
    rows = tuple(int(n) for j, n in enumerate(core_widths) if j != 3 + axis)
    return xnp.moveaxis(F.reshape(F.shape[:-2] + rows + (F.shape[-1],)), -1, axis)


def _root(
        M:  NDArray,   # C+(p, q)
) -> NDArray:          # Xi: shape=C+(q, z); Xi Xi^T = M^T M, z = min(p, q)
    """A square root of a Gram matrix, from the thin SVD (any factor will do; only Xi Xi^T is used)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(M))
    _, ss, Vh = xnp.linalg.svd(M, full_matrices=False)
    return Vh.swapaxes(-2, -1) * ss[..., None, :]


def _new_coordinates(
        X:     NDArray,   # C+(a, n, b): a core in its old slot coordinates
        o:     NDArray,   # C+(k1, k): P+^T P of the frame indexing slot `axis`
        axis:  int,       # -3 | -2 | -1
) -> NDArray:             # shape=C+(p, q, s); X with slot `axis` in the new coordinates, of width X's - k + k1
    """Slot ``axis`` re-expressed in the new coordinates: its old block kept, its completion mapped by ``o``."""
    xnp, _, _ = get_backend(False, tree_contains_jax((X, o)))
    r = X.shape[axis] - o.shape[-1]
    if axis == -3:
        head, tail = X[..., :r, :, :], contractions.contract('Cxa,Canb->Cxnb', o, X[..., r:, :, :])
    elif axis == -2:
        head, tail = X[..., :r, :], contractions.contract('Cxn,Canb->Caxb', o, X[..., r:, :])
    else:
        head, tail = X[..., :r], contractions.contract('Cxb,Canb->Canx', o, X[..., r:])
    return xnp.concatenate([head, tail], axis=axis)


def _edge_content(
        g_old:   NDArray,                   # C+(m, k): the old completion in the new coordinates
        g_news:  typ.Sequence[NDArray],     # len=members, elm_shape=C+(m, kf[i]): near terms on the far completion
        PhiPs:   typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, kf[i]): the far messages, completion part
        Xis:     typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, z[i]): the far messages' Gram roots
) -> NDArray:                               # Y: shape=C+(m, q); the members side by side, q the sum of kf[i] + z[i]
    """An edge's normal content ``Y = [g_old Phi_P + g_new | g_old Xi]``, one block pair per sharing-group member."""
    xnp, _, _ = get_backend(False, tree_contains_jax((g_old, g_news, PhiPs, Xis)))
    parts = []
    for g_new, PhiP, Xi in zip(g_news, PhiPs, Xis):
        parts.append(contractions.contract('Cik,Ckb->Cib', g_old, PhiP) + g_new)
        parts.append(contractions.contract('Cik,Ckb->Cib', g_old, Xi))
    return xnp.concatenate(parts, axis=-1)


def _edge(
        Abar:   NDArray,   # C+(m, r): the pinned old block, orthonormal columns
        g_old:  NDArray,   # C+(m, k): the old completion in the new coordinates
        Y:      NDArray,   # C+(m, q): the content (g_old itself when the store is transported)
        k1:     int,       # the new completion's width, r + k1 <= m
) -> typ.Tuple[
    NDArray,   # P+. C+(m, k1): the leading directions of (I - Abar Abar^T) Y, completed against Abar
    NDArray,   # o.  C+(k1, k): P+^T g_old
    NDArray,   # movement. shape=C; the Frobenius norm of g_old - P+ o
]:
    """One directed edge's new completion, its coordinate map, and its movement."""
    xnp, _, _ = get_backend(False, tree_contains_jax((Abar, g_old, Y)))
    P = linalg.pinned_leading_columns(Abar, Y, k1)
    o = contractions.contract('Cia,Cib->Cab', P, g_old)
    out = g_old - contractions.contract('Cia,Cab->Cib', P, o)
    return P, o, xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))


def _up_message(
        x: typ.Tuple[NDArray, NDArray],   # (VP, D) at mode i; their shapes in the docstring
) -> typ.Tuple[
    NDArray,   # PhiU. C+(kU, nD)
    NDArray,   # XiU.  C+(kU, zU)
]:
    """The message of the edge core -> leaf (map body). ``x`` at mode i, and what it returns:

        VP    C+(kU[i], N[i])     the coordinate's completion rows
        D     C+(nD[i], N[i])     the down core
        PhiU  C+(kU[i], nD[i])
        XiU   C+(kU[i], zU[i])
    """
    VP, D = x
    PhiU = contractions.contract('Ckn,Cun->Cku', VP, D)
    return PhiU, _root(VP.swapaxes(-2, -1) - contractions.contract('Cun,Cku->Cnk', D, PhiU))


def _left_message_step(
        carry:  typ.Tuple[NDArray, NDArray],                                      # (PhiL, XiL) of the edge c_j -> c_(j+1); shapes in
                                                                                  #   the docstring
        x:      typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray],  # (H_P, bU, bL, R, PhiU, XiU) at core j; shapes in
                                                                                  #   the docstring
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (PhiL, XiL) of the edge c_(j-1) -> c_j
    typ.Tuple[NDArray, NDArray],               # the same, collected
]:
    """One core of the leftward message sweep (scan body; run on reversed inputs). At core j:

        carry  PhiL  C+(kL[j+1], rR[j+1])        the message of the edge c_j -> c_(j+1)
               XiL   C+(kL[j+1], zL[j+1])        (zeros past the right end, j = d-1, where zL[d] = 0)
        x      H_P   C+(kL[j], nD[j], rR[j+1])   the TT coordinate's completion rows
               bU    C+(kL[j], kU[j], rR[j+1])   the up core's completion block
               bL    C+(kL[j], nD[j], kL[j+1])   the left core's completion block
               R     C+(rR[j], nD[j], rR[j+1])   the right core
               PhiU  C+(kU[j], nD[j])
               XiU   C+(kU[j], zU[j])
        out    PhiL  C+(kL[j], rR[j])            the message of the edge c_(j-1) -> c_j
               XiL   C+(kL[j], zL[j])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
    PhiL, XiL = carry
    H_P, bU, bL, R, PhiU, XiU = x
    Vb = (H_P + contractions.contract('Cxkb,Ckn->Cxnb', bU, PhiU)
          + contractions.contract('Cxnk,Ckb->Cxnb', bL, PhiL))
    rows = [_unfold(contractions.contract('Cxkb,Ckz->Cxzb', bU, XiU), -3),
            _unfold(contractions.contract('Cxnk,Ckz->Cxnz', bL, XiL), -3)]
    PhiL_next = contractions.contract('Cxnb,Canb->Cxa', Vb, R)
    W = _unfold(Vb - contractions.contract('Cxa,Canb->Cxnb', PhiL_next, R), -3)
    out = (PhiL_next, _root(xnp.concatenate([W] + rows, axis=-2)))
    return out, out


def _right_message_step(
        carry:  typ.Tuple[NDArray, NDArray],                                      # (PhiR, XiR) of the edge c_j -> c_(j-1); shapes in
                                                                                  #   the docstring
        x:      typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray],  # (H_P, bU, bR, L, PhiU, XiU) at core j; shapes in
                                                                                  #   the docstring
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (PhiR, XiR) of the edge c_(j+1) -> c_j
    typ.Tuple[NDArray, NDArray],               # the same, collected
]:
    """One core of the rightward message sweep (scan body). At core j:

        carry  PhiR  C+(kR[j], rL[j])            the message of the edge c_j -> c_(j-1)
               XiR   C+(kR[j], zR[j])            (zeros past the left end, j = 0, where zR[0] = 0)
        x      H_P   C+(rL[j], nD[j], kR[j+1])   the TT coordinate's completion columns
               bU    C+(rL[j], kU[j], kR[j+1])   the up core's completion block
               bR    C+(kR[j], nD[j], kR[j+1])   the right core's completion block
               L     C+(rL[j], nD[j], rL[j+1])   the left core
               PhiU  C+(kU[j], nD[j])
               XiU   C+(kU[j], zU[j])
        out    PhiR  C+(kR[j+1], rL[j+1])        the message of the edge c_(j+1) -> c_j
               XiR   C+(kR[j+1], zR[j+1])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
    PhiR, XiR = carry
    H_P, bU, bR, L, PhiU, XiU = x
    Vb = (H_P + contractions.contract('Cakx,Ckn->Canx', bU, PhiU)
          + contractions.contract('Cknx,Cka->Canx', bR, PhiR))
    rows = [_unfold(contractions.contract('Cakx,Ckz->Cazx', bU, XiU), -1),
            _unfold(contractions.contract('Cknx,Ckz->Cznx', bR, XiR), -1)]
    PhiR_next = contractions.contract('Canx,Canb->Cxb', Vb, L)
    W = _unfold(Vb - contractions.contract('Cxb,Canb->Canx', PhiR_next, L), -1)
    out = (PhiR_next, _root(xnp.concatenate([W] + rows, axis=-2)))
    return out, out


def _down_message(
        x: typ.Tuple[NDArray, NDArray, NDArray, NDArray,
                     NDArray, NDArray, NDArray, NDArray],   # (H_P, bL, bR, U, PhiL, XiL, PhiR, XiR) at core i; shapes in the docstring
) -> typ.Tuple[
    NDArray,   # PhiD. C+(kD, nU)
    NDArray,   # XiD.  C+(kD, zD)
]:
    """The message of the edge leaf -> core (map body). ``x`` at core i, and what it returns:

        H_P   C+(rL[i], kD[i], rR[i+1])   the TT coordinate's completion slices
        bL    C+(rL[i], kD[i], kL[i+1])   the left core's completion block
        bR    C+(kR[i], kD[i], rR[i+1])   the right core's completion block
        U     C+(rL[i], nU[i], rR[i+1])   the up core
        PhiL  C+(kL[i+1], rR[i+1])        the message of the edge c_i -> c_(i+1)
        XiL   C+(kL[i+1], zL[i+1])
        PhiR  C+(kR[i], rL[i])            the message of the edge c_i -> c_(i-1)
        XiR   C+(kR[i], zR[i])
        PhiD  C+(kD[i], nU[i])
        XiD   C+(kD[i], zD[i])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax(x))
    H_P, bL, bR, U, PhiL, XiL, PhiR, XiR = x
    Vb = (H_P + contractions.contract('Caxk,Ckb->Caxb', bL, PhiL)
          + contractions.contract('Ckxb,Cka->Caxb', bR, PhiR))
    rows = [_unfold(contractions.contract('Caxk,Ckz->Caxz', bL, XiL), -2),
            _unfold(contractions.contract('Ckxb,Ckz->Czxb', bR, XiR), -2)]
    PhiD = contractions.contract('Caxb,Caub->Cxu', Vb, U)
    W = _unfold(Vb - contractions.contract('Cxu,Caub->Caxb', PhiD, U), -2)
    return PhiD, _root(xnp.concatenate([W] + rows, axis=-2))


def _down_edge(
        x: typ.Tuple[NDArray, NDArray, typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
                     typ.Tuple[NDArray, ...], int, bool],   # (A, P_old, g_news, PhiPs, XiDs, k1, on) of one sharing group; shapes in
                                                            #   the docstring
) -> typ.Tuple[
    NDArray,                  # D+:   shape=C+(new_nD, N); the old rows, then the new completion
    NDArray,                  # o_D.  C+(k1D, kD)
    typ.Tuple[NDArray, ...],  # PsiD: one array per member of the group, its shape in the docstring
    NDArray,                  # movement, shape=C
]:
    """The edges leaf -> core of one sharing group (map body): one completion from the members' contents. The modes
    of a group have one factor, so one N, nD, old_nD, kD, k1D; ``x``, with member i of the group at mode m(i), and
    what it returns:

        A       C+(old_nD, N)            the old rows
        P_old   C+(kD, N)                the old completion
        g_news  C+(N, kU[m(i)])          per member: the Tucker coordinate's completion rows, transposed
        PhiPs   C+(kD, kU[m(i)])         per member: the message PhiD, completion part
        XiDs    C+(kD, zD[m(i)])         per member
        k1      k1D, an int
        on      a bool; False transports the store
        D+      C+(new_nD, N)            new_nD = old_nD + k1D
        o_D     C+(k1D, kD)
        PsiD    C+(new_nD, kU[m(i)])     per member
    """
    xnp, _, _ = get_backend(False, tree_contains_jax(x[:5]))
    A, P_old, g_news, PhiPs, XiDs, k1, on = x
    g_old = P_old.swapaxes(-2, -1)
    Y = _edge_content(g_old, g_news, PhiPs, XiDs) if on else g_old
    P, o, movement = _edge(A.swapaxes(-2, -1), g_old, Y, k1)
    D_new = xnp.concatenate([A, P.swapaxes(-2, -1)], axis=-2)
    return D_new, o, tuple(contractions.contract('Cun,Cnk->Cuk', D_new, g_new) for g_new in g_news), movement


def _left_edge_step(
        carry:  typ.Tuple[NDArray, NDArray],                                         # (o_L, Psi_L) of the edge c_(i-1) -> c_i; shapes in the
                                                                                     #   docstring
        x:      typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray,
                          NDArray, NDArray, NDArray, int, bool],                     # (H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on)
                                                                                     #   at core i; shapes in the docstring
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],                     # (o_L, Psi_L) of the edge c_i -> c_(i+1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # the new left core, o_L, Psi_L and the movement
]:
    """One edge c_i -> c_(i+1) of the left sweep (scan body). At core i:

        carry  o_L    C+(k1L[i], kL[i])                    the edge c_(i-1) -> c_i (zeros at i = 0)
               Psi_L  C+(new_rL[i], kR[i])
        x      H_P    C+(rL[i], nD[i], kR[i+1])            the TT coordinate's completion columns
               U_P    C+(rL[i], kU[i], kR[i+1])            the up core's completion block
               R_P    C+(kR[i], nD[i], kR[i+1])            the right core's completion block
               L_P    C+(rL[i], nD[i], kL[i+1])            the left core's old completion
               A      C+(new_rL[i], new_nD[i], old_rL[i+1])   the left core's old block, embedded
               o_D    C+(k1D[i], kD[i])
               PsiD   C+(new_nD[i], kU[i])
               PhiP   C+(kL[i+1], kR[i+1])                 the message PhiL of this edge, completion part
               Xi     C+(kL[i+1], zL[i+1])
               k1     k1L[i+1], an int
               on     a bool; False transports the store
        out    the new left core  C+(new_rL[i], new_nD[i], new_rL[i+1])
               o_L    C+(k1L[i+1], kL[i+1])                the edge c_i -> c_(i+1), also the next carry
               Psi_L  C+(new_rL[i+1], kR[i+1])
               movement  C
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x[:9])))
    o_L, Psi_L = carry
    H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on = x
    M = (_new_coordinates(_new_coordinates(H_P, o_L, -3), o_D, -2)
         + _new_coordinates(contractions.contract('Cakx,Cnk->Canx', U_P, PsiD), o_L, -3)
         + _new_coordinates(contractions.contract('Cknx,Cak->Canx', R_P, Psi_L), o_D, -2))
    g_new = _unfold(M, -1)
    g_old = _unfold(_new_coordinates(_new_coordinates(L_P, o_L, -3), o_D, -2), -1)
    Abar = _unfold(A, -1)
    Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
    P, o, movement = _edge(Abar, g_old, Y, k1)
    F = xnp.concatenate([Abar, P], axis=-1)
    Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
    return (o, Psi), (_fold(F, A.shape[-3:], -1), o, Psi, movement)


def _right_edge_step(
        carry:  typ.Tuple[NDArray, NDArray],                                         # (o_R, Psi_R) of the edge c_(i+1) -> c_i; shapes in the
                                                                                     #   docstring
        x:      typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray,
                          NDArray, NDArray, NDArray, int, bool],                     # (H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on)
                                                                                     #   at core i; shapes in the docstring
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],                     # (o_R, Psi_R) of the edge c_i -> c_(i-1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # the new right core, o_R, Psi_R and the movement
]:
    """One edge c_i -> c_(i-1) of the right sweep (scan body; run on reversed inputs). At core i:

        carry  o_R    C+(k1R[i+1], kR[i+1])                the edge c_(i+1) -> c_i (zeros at i = d-1)
               Psi_R  C+(new_rR[i+1], kL[i+1])
        x      H_P    C+(kL[i], nD[i], rR[i+1])            the TT coordinate's completion rows
               U_P    C+(kL[i], kU[i], rR[i+1])            the up core's completion block
               L_P    C+(kL[i], nD[i], kL[i+1])            the left core's completion block
               R_P    C+(kR[i], nD[i], rR[i+1])            the right core's old completion
               A      C+(old_rR[i], new_nD[i], new_rR[i+1])   the right core's old block, embedded
               o_D    C+(k1D[i], kD[i])
               PsiD   C+(new_nD[i], kU[i])
               PhiP   C+(kR[i], kL[i])                     the message PhiR of this edge, completion part
               Xi     C+(kR[i], zR[i])
               k1     k1R[i], an int
               on     a bool; False transports the store
        out    the new right core  C+(new_rR[i], new_nD[i], new_rR[i+1])
               o_R    C+(k1R[i], kR[i])                    the edge c_i -> c_(i-1), also the next carry
               Psi_R  C+(new_rR[i], kL[i])
               movement  C
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x[:9])))
    o_R, Psi_R = carry
    H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on = x
    M = (_new_coordinates(_new_coordinates(H_P, o_D, -2), o_R, -1)
         + _new_coordinates(contractions.contract('Cxkb,Cnk->Cxnb', U_P, PsiD), o_R, -1)
         + _new_coordinates(contractions.contract('Cxnk,Cbk->Cxnb', L_P, Psi_R), o_D, -2))
    g_new = _unfold(M, -3)
    g_old = _unfold(_new_coordinates(_new_coordinates(R_P, o_D, -2), o_R, -1), -3)
    Abar = _unfold(A, -3)
    Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
    P, o, movement = _edge(Abar, g_old, Y, k1)
    F = xnp.concatenate([Abar, P], axis=-1)
    Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
    return (o, Psi), (_fold(F, A.shape[-3:], -3), o, Psi, movement)


def _up_edge(
        x: typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray,
                     NDArray, NDArray, NDArray, NDArray, int, bool],   # (H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on)
                                                                       #   at core i; shapes in the docstring
) -> typ.Tuple[
    NDArray,   # U+: the new up core, its shape in the docstring
    NDArray,   # movement, shape=C
]:
    """The edge core -> leaf (map body); its incoming coordinate maps come from the two edge sweeps. ``x`` at core i,
    and what it returns:

        H_P    C+(rL[i], kD[i], rR[i+1])            the TT coordinate's completion slices
        L_P    C+(rL[i], kD[i], kL[i+1])            the left core's completion block
        R_P    C+(kR[i], kD[i], rR[i+1])            the right core's completion block
        U_P    C+(rL[i], kU[i], rR[i+1])            the up core's old completion
        A      C+(new_rL[i], old_nU[i], new_rR[i+1])   the up core's old block, embedded
        o_L    C+(k1L[i], kL[i])                    the edge c_(i-1) -> c_i
        Psi_L  C+(new_rL[i], kR[i])
        o_R    C+(k1R[i+1], kR[i+1])                the edge c_(i+1) -> c_i
        Psi_R  C+(new_rR[i+1], kL[i+1])
        PhiP   C+(kU[i], kD[i])                     the message PhiU, completion part
        Xi     C+(kU[i], zU[i])
        k1     k1U[i], an int
        on     a bool; False transports the store
        U+     C+(new_rL[i], new_nU[i], new_rR[i+1])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax(x[:11]))
    H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on = x
    M = (_new_coordinates(_new_coordinates(H_P, o_L, -3), o_R, -1)
         + _new_coordinates(contractions.contract('Caxk,Cbk->Caxb', L_P, Psi_R), o_L, -3)
         + _new_coordinates(contractions.contract('Ckxb,Cak->Caxb', R_P, Psi_L), o_R, -1))
    g_new = _unfold(M, -2)
    g_old = _unfold(_new_coordinates(_new_coordinates(U_P, o_L, -3), o_R, -1), -2)
    Abar = _unfold(A, -2)
    Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
    P, _, movement = _edge(Abar, g_old, Y, k1)
    return _fold(xnp.concatenate([Abar, P], axis=-1), A.shape[-3:], -2), movement


def _end_core(
        A:        NDArray,                   # C+(a, n, b): an end core of the frame, its old block leading
        old:      typ.Tuple[int, int, int],  # the old block's widths
        out:      typ.Tuple[int, int, int],  # value=(p, q, s); the output core's widths, each at least old's
        axis:     int,                       # -1 (left[d-1]) | -3 (right[0]): the outer leg
) -> NDArray:                                # shape=C+(p, q, s); the old block, zero-padded; the unit core if it is empty
    """An end core of a padded frame (the start, and after each alignment step): its old block, which spans the outer
    leg, zero-padded; where the old block is empty (the zero tensor's frame) the unit core with a one in its first
    entry. Its outer leg gains no slot from a nonzero old point."""
    xnp, _, _ = get_backend(False, tree_contains_jax(A))
    if old[axis] > 0:
        return _embed(A[..., :old[0], :old[1], :old[2]], out)
    row_widths = [w for j, w in enumerate(out) if j != 3 + axis]
    unit = xnp.moveaxis(xnp.asarray(fv_operations._identity_prefix(row_widths[0] * row_widths[1], out[axis]),
                                    dtype=A.dtype).reshape(tuple(row_widths) + (out[axis],)), -1, axis)
    return xnp.broadcast_to(unit, A.shape[:-3] + tuple(out))


def tv_align_padded_frame(
        frame:             typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                     typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                      #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                      #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1]);
                                                                                      #   a padded frame, its old blocks in the leading slots
        coordinates:       typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # X, (V, H), each len=d,
                                                                                      #   elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1]);
                                                                                      #   a tangent at `frame`, gauged or not
        old_tucker_ranks:  typ.Sequence[int],                                        # value=(old_n[0],...,old_n[d-1]); the old point's;
                                                                                      #   the zero tensor: (0,)*d
        old_tt_ranks:      typ.Sequence[int],                                        # value=(old_r[0],...,old_r[d]); the old point's;
                                                                                      #   the zero tensor: (1, 0, ..., 0, 1)

        tucker_ranks:      typ.Optional[typ.Sequence[int]] = None,                   # None | value=(n[0],...,n[d-1]); the output's;
                                                                                      #   None: the frame's own
        tt_ranks:          typ.Optional[typ.Sequence[int]] = None,                   # None | value=(r[0],...,r[d]); the output's;
                                                                                      #   None: the frame's own

        sharing:           typ.Optional[typ.Sequence] = None,                        # None | len=d; a group label per mode
        update:            typ.Collection[str] = ('D', 'U', 'L', 'R'),               # store letters, any order: 'D' down, 'U' up,
                                                                                      #   'L' left, 'R' right; the rest transported
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
              typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (down, up, left, right), each len=d,
                                                                  #   elm_shapes C+(new_nD[i], N[i]), C+(new_rL[i], new_nU[i], new_rR[i+1]),
                                                                  #   C+(new_rL[i], new_nD[i], new_rL[i+1]), C+(new_rR[i], new_nD[i], new_rR[i+1]);
                                                                  #   the frame at the output ranks: old blocks bitwise, completions aligned
    NDArray,                                                      # movement, shape=C: max over directed edges of ‖g_old − P⁺P⁺ᵀ g_old‖_F
]:
    """One alignment step: each completion replaced by the tangent's leading new directions, old blocks pinned.

    The frame has the layout of an orthogonal representation; each store of the old blocks fits the output's, and each
    of the output's the frame's. The frame's boundary legs and the old and output boundary TT ranks are 1: a limitation
    of this implementation."""
    update = _update_stores(update)
    s = match_types('tv_align_padded_frame', frame=(frame, FRAME), coordinates=(coordinates, _COORDINATES_AT_FRAME),
                    old_tucker_ranks=(old_tucker_ranks, 'value=(old_n[0],...,old_n[d-1])'),
                    old_tt_ranks=(old_tt_ranks, 'value=(old_r[0],...,old_r[d])'),
                    tucker_ranks=(tucker_ranks, 'None | value=(n[0],...,n[d-1])'),
                    tt_ranks=(tt_ranks, 'None | value=(r[0],...,r[d])'),
                    sharing=(None if sharing is None else tuple(sharing), 'None | len=d'))
    d, shape, C = s['d'], s['N'], s['C']
    nD, nU, rL, rR = s['nD'], s['nU'], s['rL'], s['rR']
    _require_padded_layout('tv_align_padded_frame', 'frame', shape, C, (nD, nU, rL, rR))
    xnp, xmap, xscan = get_backend(False, tree_contains_jax((frame, coordinates)))
    D, U, L, R = (tuple(xnp.asarray(c) for c in cores) for cores in frame)
    V, H = (tuple(xnp.asarray(c) for c in cores) for cores in coordinates)

    nD0, nU0, rL0, rR0 = _rank_stores(shape, old_tucker_ranks, old_tt_ranks, 'old')     # old_nD, old_nU, old_rL, old_rR
    if (tucker_ranks is None) != (tt_ranks is None):
        raise ValueError('give both output rank sequences (tucker_ranks, tt_ranks) or neither')
    out = (nD, nU, rL, rR) if tucker_ranks is None else _rank_stores(shape, tucker_ranks, tt_ranks, 'output')
    nD1, nU1, rL1, rR1 = out                                                            # new_nD, new_nU, new_rL, new_rR
    for store, letter, old, new, own in zip(_STORE_NAMES, _STORE_LETTERS, (nD0, nU0, rL0, rR0), out, (nD, nU, rL, rR)):
        for i, (a, b, c) in enumerate(zip(old, new, own)):
            if not a <= b <= c:
                raise ValueError('%s store %d: old %d, output %d, frame %d; the old block must fit the output and the '
                                 'output the frame' % (store, i, a, b, c))
            if b < c and letter not in update:
                raise ValueError('%s store %d is truncated (%d -> %d) but not updated: a pass may not both transport '
                                 'and truncate' % (store, i, c, b))

    groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
    for group in groups:
        for which, stores in (('old', nD0), ('output', nD1), ('frame', nD)):
            if len({stores[i] for i in group}) != 1:
                raise ValueError('sharing group %r has unequal Tucker stores %r (%s); a shared factor needs one width '
                                 'per group' % (group, tuple(stores[i] for i in group), which))

    dtype = xnp.result_type(D[0], V[0])
    # Past each end the messages are zero, of the width of the end core's completion on that side: kL(d) past the
    # right end, kR(0) past the left (1 from the zero tensor's frame, whose old end blocks are empty; 0 otherwise).
    kL_end, kR_end = rL[d] - rL0[d], rR[0] - rR0[0]
    edge_end_L = (xnp.zeros(C + (kL_end, rR[d]), dtype=dtype), xnp.zeros(C + (kL_end, 0), dtype=dtype))  # PhiL, XiL
    edge_end_R = (xnp.zeros(C + (kR_end, rL[0]), dtype=dtype), xnp.zeros(C + (kR_end, 0), dtype=dtype))  # PhiR, XiR
    coordinates_end_L = (xnp.zeros(C + (0, 0), dtype=dtype), xnp.zeros(C + (rL1[0], kR_end), dtype=dtype))
    coordinates_end_R = (xnp.zeros(C + (0, 0), dtype=dtype), xnp.zeros(C + (rR1[d], kL_end), dtype=dtype))

    # -- step 1: far-side messages at the old frames, from the far leaves inward
    PhiU, XiU = xmap(_up_message, (tuple(V[i][..., nU0[i]:, :] for i in range(d)), D))
    js = tuple(range(d - 1, 0, -1))
    _, ys = xscan(_left_message_step, edge_end_L, (
        tuple(H[j][..., rL0[j]:, :, :] for j in js), tuple(U[j][..., rL0[j]:, nU0[j]:, :] for j in js),
        tuple(L[j][..., rL0[j]:, :, rL0[j + 1]:] for j in js), tuple(R[j] for j in js),
        tuple(PhiU[j] for j in js), tuple(XiU[j] for j in js)))
    PhiL, XiL = (tuple(m[::-1]) + (end,) for m, end in zip(ys or ((), ()), edge_end_L))  # index i: c_i -> c_(i+1)
    js = tuple(range(d - 1))
    _, ys = xscan(_right_message_step, edge_end_R, (
        tuple(H[j][..., rR0[j + 1]:] for j in js), tuple(U[j][..., nU0[j]:, rR0[j + 1]:] for j in js),
        tuple(R[j][..., rR0[j]:, :, rR0[j + 1]:] for j in js), tuple(L[j] for j in js),
        tuple(PhiU[j] for j in js), tuple(XiU[j] for j in js)))
    PhiR, XiR = ((end,) + tuple(m) for m, end in zip(ys or ((), ()), edge_end_R))        # index i: c_i -> c_(i-1)
    PhiD, XiD = xmap(_down_message, (
        tuple(H[i][..., nD0[i]:, :] for i in range(d)), tuple(L[i][..., nD0[i]:, rL0[i + 1]:] for i in range(d)),
        tuple(R[i][..., rR0[i]:, nD0[i]:, :] for i in range(d)), U, PhiL, XiL, PhiR, XiR))

    # -- step 2: new completions, new frames: down, the left sweep, the right sweep, up
    D1, oD, PsiDs, moves_D = xmap(_down_edge, (
        tuple(D[g[0]][..., :nD0[g[0]], :] for g in groups), tuple(D[g[0]][..., nD0[g[0]]:, :] for g in groups),
        tuple(tuple(V[i][..., nU0[i]:, :].swapaxes(-2, -1) for i in g) for g in groups),
        tuple(tuple(PhiD[i][..., nU0[i]:] for i in g) for g in groups), tuple(tuple(XiD[i] for i in g) for g in groups),
        tuple(nD1[g[0]] - nD0[g[0]] for g in groups), ('D' in update,) * len(groups)))
    group_of = tuple(next((j, g.index(i)) for j, g in enumerate(groups) if i in g) for i in range(d))
    oD = tuple(oD[j] for j, _ in group_of)
    PsiD = tuple(PsiDs[j][m] for j, m in group_of)
    down = tuple(D1[j] for j, _ in group_of)                                          # one array per group

    js = tuple(range(d - 1))
    _, ys = xscan(_left_edge_step, coordinates_end_L, (
        tuple(H[i][..., rR0[i + 1]:] for i in js), tuple(U[i][..., nU0[i]:, rR0[i + 1]:] for i in js),
        tuple(R[i][..., rR0[i]:, :, rR0[i + 1]:] for i in js), tuple(L[i][..., rL0[i + 1]:] for i in js),
        tuple(_embed(L[i][..., :rL0[i], :nD0[i], :rL0[i + 1]], (rL1[i], nD1[i], rL0[i + 1])) for i in js),
        tuple(oD[i] for i in js), tuple(PsiD[i] for i in js), tuple(PhiL[i][..., rR0[i + 1]:] for i in js),
        tuple(XiL[i] for i in js), tuple(rL1[i + 1] - rL0[i + 1] for i in js), ('L' in update,) * len(js)))
    left, oL, PsiL, moves_L = ys or ((), (), (), ())
    oL, PsiL = ((end,) + tuple(m) for m, end in zip((oL, PsiL), coordinates_end_L))      # index i: c_(i-1) -> c_i

    js = tuple(range(d - 1, 0, -1))
    _, ys = xscan(_right_edge_step, coordinates_end_R, (
        tuple(H[i][..., rL0[i]:, :, :] for i in js), tuple(U[i][..., rL0[i]:, nU0[i]:, :] for i in js),
        tuple(L[i][..., rL0[i]:, :, rL0[i + 1]:] for i in js), tuple(R[i][..., rR0[i]:, :, :] for i in js),
        tuple(_embed(R[i][..., :rR0[i], :nD0[i], :rR0[i + 1]], (rR0[i], nD1[i], rR1[i + 1])) for i in js),
        tuple(oD[i] for i in js), tuple(PsiD[i] for i in js), tuple(PhiR[i][..., rL0[i]:] for i in js),
        tuple(XiR[i] for i in js), tuple(rR1[i] - rR0[i] for i in js), ('R' in update,) * len(js)))
    right, oR, PsiR, moves_R = (tuple(m[::-1]) for m in (ys or ((), (), (), ())))
    oR, PsiR = (tuple(m) + (end,) for m, end in zip((oR, PsiR), coordinates_end_R))      # index i: c_(i+1) -> c_i

    up, moves_U = xmap(_up_edge, (
        tuple(H[i][..., nD0[i]:, :] for i in range(d)), tuple(L[i][..., nD0[i]:, rL0[i + 1]:] for i in range(d)),
        tuple(R[i][..., rR0[i]:, nD0[i]:, :] for i in range(d)), tuple(U[i][..., nU0[i]:, :] for i in range(d)),
        tuple(_embed(U[i][..., :rL0[i], :nU0[i], :rR0[i + 1]], (rL1[i], nU0[i], rR1[i + 1])) for i in range(d)),
        oL, PsiL, oR, PsiR, tuple(PhiU[i][..., nD0[i]:] for i in range(d)), XiU,
        tuple(nU1[i] - nU0[i] for i in range(d)), ('U' in update,) * d))

    last = _end_core(L[d - 1], (rL0[d - 1], nD0[d - 1], rL0[d]), (rL1[d - 1], nD1[d - 1], rL1[d]), -1)
    first = _end_core(R[0], (rR0[0], nD0[0], rR0[1]), (rR1[0], nD1[0], rR1[1]), -3)
    left, right = left + (last,), (first,) + right
    movement = xnp.max(xnp.stack(tuple(moves_D) + tuple(moves_L) + tuple(moves_R) + tuple(moves_U)), axis=0)
    return (down, tuple(up), left, right), movement


# --------------------------------------------------------------------------------------------------
# The loop: F <- align(F, project(F, hint)), on a fixed schedule
# --------------------------------------------------------------------------------------------------
@ft.lru_cache(maxsize=None)
def _jitted(
        fn:              typ.Callable,          # module-level, so a stable object (jax caches compiled programs on the wrapper)
        static_argnums:  typ.Tuple[int, ...],
) -> typ.Callable:
    """``jax.jit(fn, static_argnums=...)``, memoized: one wrapper per function, so its programs persist across calls."""
    import jax
    return jax.jit(fn, static_argnums=static_argnums)


_STEP_STATICS = (2, 3, 4, 5, 6, 7)   # tv_align_padded_frame's old ranks, output ranks, sharing and update


def _aligning_pass(
        step:       typ.Callable,                                                  # tv_align_padded_frame, or its jitted wrapper
        frame:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                              typ.Sequence[NDArray], typ.Sequence[NDArray]],       # (down, up, left, right), each len=d,
                                                                                   #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                                   #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])
        hint:       typ.Any,                                                       # handed to `project` unread
        project:    typ.Callable,                                                  # project(frame, hint) -> the coordinates of a tangent at frame
        old_ranks:  typ.Tuple[typ.Tuple[int, ...], typ.Tuple[int, ...]],           # the old point's Tucker ranks and TT ranks
        out_ranks:  typ.Tuple[typ.Optional[typ.Tuple[int, ...]],
                              typ.Optional[typ.Tuple[int, ...]]],                  # the output's Tucker and TT ranks; (None, None): the frame's own
        sharing:    typ.Optional[typ.Tuple],                                       # None | len=d; a group label per mode, a tuple (static under jit)
        update:     typ.Tuple[str, ...],                                           # the store letters: all four, ('D', 'L') or ('U', 'R')

        clock:      typ.Optional[list] = None,                                     # timing only: the pass's seconds appended (host loop)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
              typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # the frame after the pass, at the output ranks
    NDArray,                                                      # its movement, shape=C
]:
    """One pass: project at the frame, then one step; the arguments positional, as the jitted step's statics are.
    With a ``clock`` the pass ends synchronized (``tree_block_until_ready``) before its seconds are appended; the loop
    synchronizes the start frame, so each interval is [synchronized start, synchronized end]. Without one, no
    synchronization and no clock reading."""
    start = None if clock is None else time.perf_counter()
    frame, movement = step(frame, project(frame, hint), *old_ranks, *out_ranks, sharing, update)
    if clock is not None:
        tree_block_until_ready((frame, movement))
        clock.append(time.perf_counter() - start)
    return frame, movement


def _peak(
        movements:  typ.Sequence[NDArray],    # len=passes, elm_shape=C
) -> float:                                   # the largest movement, over the passes and the stack
    """The stop test's quantity; a NaN propagates, so it never stops the loop."""
    return float(np.max([np.max(np.asarray(m)) for m in movements]))


def fv_aligned_padded_frame(
        old_frame:           typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                       typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                        #   elm_shapes C+(old_nD[i], N[i]), C+(old_rL[i], old_nU[i], old_rR[i+1]),
                                                                                        #   C+(old_rL[i], old_nD[i], old_rL[i+1]), C+(old_rR[i], old_nD[i], old_rR[i+1]);
                                                                                        #   fv_empty_frame for the zero tensor
        tucker_ranks:        typ.Sequence[int],                                        # value=(n[0],...,n[d-1]); the target's
        tt_ranks:            typ.Sequence[int],                                        # value=(r[0],...,r[d]); the target's, r[0] = r[d] = 1
        hint:                typ.Any,                                                  # opaque: handed to `project` unread
        project:             typ.Callable,                                             # project(frame, hint) -> the coordinates of a tangent at frame:
                                                                                        #   ONE fixed tensor projected at `frame`

        sharing:             typ.Optional[typ.Sequence] = None,                        # None | len=d; a group label per mode
        oversampling:        int   = ALIGN_OVERSAMPLING,                               # p: working ranks = ranks.oversampled_ranks(shape, target, p, sharing)
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,                         # passes at the working ranks before the truncating pass
        max_passes:          int   = ALIGN_MAX_PASSES,                                 # passes in all, the truncating pass included; 0 = the hint-free start at the target
        tol:                 float = ALIGN_TOL,                                        # early exit on the movement
        alternate:           bool  = ALIGN_ALTERNATE,                                  # two-colour passes after the truncating pass
        seed:                int   = ZERO_FRAME_SEED,                                  # the start's seed streams
        use_jit:             bool  = False,                                            # the old frame to jax, the host loop calling a memoized jitted step; else eager
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
              typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (down, up, left, right), each len=d,
                                                                  #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                  #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1]);
                                                                  #   the aligned padded frame at the target ranks,
                                                                  #   (nD, nU, rL, rR) = compute_orthogonal_representation_ranks(N, n, r)
    typ.Tuple[NDArray, ...],                                      # movements: len=passes, elm_shape=C; one per pass
]:
    """The aligned padded frame: the hint-free start, then alignment passes against ``project(frame, hint)``.

    The old frame has the layout of an orthogonal representation, and each target store is at least the old frame's.
    The old frame's boundary legs and the target's boundary TT ranks are 1: a limitation of this implementation."""
    return _fv_aligned_padded_frame(old_frame, tucker_ranks, tt_ranks, hint, project, sharing=sharing,
                                    oversampling=oversampling, oversampled_passes=oversampled_passes,
                                    max_passes=max_passes, tol=tol, alternate=alternate, seed=seed, use_jit=use_jit,
                                    timing=False)[:2]


def _fv_aligned_padded_frame(
        old_frame:           typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray],
                                       typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (down, up, left, right), each len=d,
                                                                                        #   elm_shapes C+(old_nD[i], N[i]), C+(old_rL[i], old_nU[i], old_rR[i+1]),
                                                                                        #   C+(old_rL[i], old_nD[i], old_rL[i+1]), C+(old_rR[i], old_nD[i], old_rR[i+1])
        tucker_ranks:        typ.Sequence[int],                                        # value=(n[0],...,n[d-1])
        tt_ranks:            typ.Sequence[int],                                        # value=(r[0],...,r[d])
        hint:                typ.Any,
        project:             typ.Callable,

        sharing:             typ.Optional[typ.Sequence] = None,                        # None | len=d
        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,
        timing:              bool  = False,                                            # True: every pass clocked (a host loop in both modes)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...],
              typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (down, up, left, right), each len=d,
                                                                  #   elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]),
                                                                  #   C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1]);
                                                                  #   the aligned padded frame at the target ranks
    typ.Tuple[NDArray, ...],                                      # movements: len=passes, elm_shape=C; one per pass
    typ.Optional[typ.Tuple[float, ...]],                          # timing=True: the seconds per pass (() when no pass runs); else None
]:
    """:py:func:`fv_aligned_padded_frame`, its arguments, with the seconds per pass (the geometry member's ``timing``).
    Each pass is clocked from a synchronized start to a synchronized end (the start frame is synchronized before pass
    1), so its seconds are its own work on jax too; ``timing=False`` adds no synchronization and no clock reading."""
    for name, value in (('max_passes', max_passes), ('oversampled_passes', oversampled_passes),
                        ('oversampling', oversampling)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('%s must be a non-negative int, got %r' % (name, value))
    s = match_types('fv_aligned_padded_frame', old_frame=(old_frame, _OLD_FRAME),         # the public name: this is
                    tucker_ranks=(tucker_ranks, TUCKER_RANKS), tt_ranks=(tt_ranks, TT_RANKS),  # its body
                    sharing=(None if sharing is None else tuple(sharing), 'None | len=d'))
    shape = s['N']
    old_stores = (s['old_nD'], s['old_nU'], s['old_rL'], s['old_rR'])
    _require_padded_layout('fv_aligned_padded_frame', 'old_frame', shape, s['C'], old_stores)
    tucker_ranks, tt_ranks = tuple(int(n) for n in tucker_ranks), tuple(int(r) for r in tt_ranks)
    jitted = bool(use_jit) and jax_or_warn('use_jit=True')      # no jax: a warning, then eager on numpy
    if jitted:                                                  # asking for jit opts into jax: the old frame is
        old_frame = tree_to_jax(old_frame)                      #   converted (the optimizers' auto-convert); the
                                                                #   hint is opaque and handed on as is
    old_tucker_ranks = old_stores[0]                                    # the ranks of the old point: the left basis's
    old_tt_ranks = old_stores[2][:-1] + old_stores[3][-1:]              #   bonds, then its right leg
    target_stores = _rank_stores(shape, tucker_ranks, tt_ranks, 'target')
    _require_contains(old_stores, target_stores)
    no_pass = () if timing else None
    if max_passes == 0 or target_stores == old_stores:          # zero passes: the hint-free start at the target;
        return fv_padded_frame(old_frame, tucker_ranks, tt_ranks, sharing, seed), (), no_pass   # or nothing to complete

    working = ranks.oversampled_ranks(shape, tucker_ranks, tt_ranks, oversampling, sharing)
    n_over = 0 if _rank_stores(shape, *working, 'working') == target_stores else oversampled_passes
    n_over = min(n_over, max_passes - 1)                        # the cap counts the truncating pass (pass n_over)
    step = _jitted(tv_align_padded_frame, _STEP_STATICS) if jitted else tv_align_padded_frame
    old = (old_tucker_ranks, old_tt_ranks)
    target = (tucker_ranks, tt_ranks)
    sharing = None if sharing is None else tuple(sharing)       # hashable: a static argument of the jitted step
    frame = fv_padded_frame(old_frame, *working, sharing, seed)
    clock = [] if timing else None
    if timing:
        tree_block_until_ready(frame)                           # pass 1 starts synchronized
    movements = []
    for it in range(n_over + 1):                                # the oversampled passes, then the truncating pass
        out = (None, None) if it < n_over else target
        frame, movement = _aligning_pass(step, frame, hint, project, old, out, sharing, _STORE_LETTERS, clock)
        movements.append(movement)
    if alternate:                                               # (('D', 'L'), ('U', 'R')) pairs while a whole pair
        stop = False                                            #   fits; the stop is tested after each pair (both
        while not stop and len(movements) + 2 <= max_passes:    #   below tol)
            for update in _COLOURS:
                frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, update, clock)
                movements.append(movement)
            stop = _peak(movements[-2:]) < tol
        if not stop and len(movements) < max_passes:            # an odd remainder: one final ('D', 'L') pass
            frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, _COLOURS[0], clock)
            movements.append(movement)
    else:                                                       # all-store passes, the stop tested after each (the
        stop = _peak(movements[-1:]) < tol                      #   truncating pass included)
        while not stop and len(movements) < max_passes:
            frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, _STORE_LETTERS, clock)
            movements.append(movement)
            stop = _peak([movement]) < tol
    return frame, tuple(movements), None if clock is None else tuple(clock)
