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

FrameData = typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray], typ.Sequence[NDArray], typ.Sequence[NDArray]]
#   (down, up, left, right), each len=d, elm_shapes C+(nDi, Ni), C+(rLi, nUi, rR(i+1)), C+(rLi, nDi, rL(i+1)), C+(rRi, nDi, rR(i+1))
CoordinatesData = typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]]
#   (tucker_coordinates, tt_coordinates), each len=d, elm_shapes C+(nUi, Ni), C+(rLi, nDi, rR(i+1))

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
        shape:        typ.Sequence[int],   # len=d, the mode sizes (N0, ..., N(d-1))
        down_ranks:   typ.Sequence[int],   # len=d, nD
        up_ranks:     typ.Sequence[int],   # len=d, nU
        left_ranks:   typ.Sequence[int],   # len=d+1, rL
        right_ranks:  typ.Sequence[int],   # len=d+1, rR
        stack_shape:  typ.Sequence[int],   # C
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[int, ...], ...],   # down.  len=d, each C+(nDi, Ni)
    typ.Tuple[typ.Tuple[int, ...], ...],   # up.    len=d, each C+(rLi, nUi, rR(i+1))
    typ.Tuple[typ.Tuple[int, ...], ...],   # left.  len=d, each C+(rLi, nDi, rL(i+1))
    typ.Tuple[typ.Tuple[int, ...], ...],   # right. len=d, each C+(rRi, nDi, rR(i+1))
]:
    """The core shapes of a frame with these stores (the frame's ``t3_operations.t3_core_shapes``)."""
    vs = tuple(stack_shape)
    d = len(shape)
    down = tuple(vs + (down_ranks[i], shape[i]) for i in range(d))
    up = tuple(vs + (left_ranks[i], up_ranks[i], right_ranks[i + 1]) for i in range(d))
    left = tuple(vs + (left_ranks[i], down_ranks[i], left_ranks[i + 1]) for i in range(d))
    right = tuple(vs + (right_ranks[i], down_ranks[i], right_ranks[i + 1]) for i in range(d))
    return down, up, left, right


def _frame_stores(
        frame:  FrameData,   # stack C
        name:   str,         # the argument's name, for the messages
) -> typ.Tuple[
    typ.Tuple[int, ...],   # nD. len=d
    typ.Tuple[int, ...],   # nU. len=d
    typ.Tuple[int, ...],   # rL. len=d+1
    typ.Tuple[int, ...],   # rR. len=d+1
]:
    """A frame's stores, from its down and left widths; ``ValueError`` unless every core has their layout."""
    down, up, left, right = frame
    d = len(down)
    if not len(up) == len(left) == len(right) == d:
        raise ValueError('%s: the four stores need one core per mode; got lengths %r'
                         % (name, tuple(len(cores) for cores in frame)))
    shape = tuple(int(D.shape[-1]) for D in down)
    stack_shape = tuple(down[0].shape[:-2])
    down_widths = tuple(int(D.shape[-2]) for D in down)
    left_widths = tuple(int(G.shape[-3]) for G in left) + (int(left[-1].shape[-1]),)
    stores = ranks.compute_orthogonal_representation_ranks(shape, down_widths, left_widths)
    expected = _frame_core_shapes(shape, *stores, stack_shape)
    for store, cores, core_shapes in zip(_STORE_NAMES, frame, expected):
        for i, (core, core_shape) in enumerate(zip(cores, core_shapes)):
            if tuple(core.shape) != core_shape:
                raise ValueError(
                    '%s %s[%d] has shape %r; an orthogonal representation with down widths %r and left widths %r '
                    '(stack %r) has %r there' % (name, store, i, tuple(core.shape), down_widths, left_widths,
                                                 stack_shape, core_shape))
    return stores


def _rank_stores(
        shape:         typ.Sequence[int],   # len=d
        tucker_ranks:  typ.Sequence[int],   # len=d
        tt_ranks:      typ.Sequence[int],   # len=d+1, boundary 1
        which:         str,                 # 'target' | 'old' | 'output', for the message
) -> typ.Tuple[
    typ.Tuple[int, ...],   # nD. len=d
    typ.Tuple[int, ...],   # nU. len=d
    typ.Tuple[int, ...],   # rL. len=d+1
    typ.Tuple[int, ...],   # rR. len=d+1
]:
    """The stores of an orthogonal representation at these ranks; ``ValueError`` on boundary TT ranks other than 1."""
    stores = ranks.compute_orthogonal_representation_ranks(shape, tuple(tucker_ranks), tuple(tt_ranks))
    if tt_ranks[0] != 1 or tt_ranks[-1] != 1:
        raise ValueError('the %s boundary TT ranks are (%d, %d); a frame\'s boundary bonds are 1'
                         % (which, tt_ranks[0], tt_ranks[-1]))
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
        A:      NDArray,             # C+(a1, ..., ak)
        shape:  typ.Sequence[int],   # len=k, (t1, ..., tk), each t >= a
) -> NDArray:                        # C+(t1, ..., tk): A in the leading slots, zeros elsewhere
    """An old core in the leading slots of a larger core."""
    nC = A.ndim - len(shape)
    return linalg.pad_or_truncate(A, [(0, 0)] * nC + [(0, t - a) for t, a in zip(shape, A.shape[nC:])])


def _padded_core(
        old:     NDArray,                     # C+(q1, q2, q3): an old TT or up core
        widths:  typ.Tuple[int, int, int],    # the padded core's widths, each >= old's
        axis:    int,                         # -3 | -2 | -1: the output axis; the other two, in order, index the rows
        store:   str,                         # 'up' | 'left' | 'right'
        key:     int,                         # the core's mode
        seed:    int,
) -> NDArray:                                 # C+widths: old in the leading slots, then the completed new output slots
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
        shape:        typ.Sequence[int],        # len=d, the mode sizes (N0, ..., N(d-1))
        stack_shape:  typ.Sequence[int] = (),   # C
        use_jax:      bool = False,             # array-free constructor: the flag chooses the output type
) -> typ.Tuple[                                 # the frame of the zero tensor (default float), b = (1, 0, ..., 0, 1):
    typ.Tuple[NDArray, ...],    # down.  len=d, elm_shape=C+(0, Ni)
    typ.Tuple[NDArray, ...],    # up.    len=d, elm_shape=C+(bi, 0, b(i+1))
    typ.Tuple[NDArray, ...],    # left.  len=d, elm_shape=C+(bi, 0, 0)
    typ.Tuple[NDArray, ...],    # right. len=d, elm_shape=C+(0, 0, b(i+1))
]:
    """The frame of the zero tensor: the orthogonal representation's layout at Tucker ranks 0 and TT ranks ``b``.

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
    xnp, _, _ = get_backend(False, use_jax)
    d = len(shape)
    stores = ranks.compute_orthogonal_representation_ranks(shape, (0,) * d, (1,) + (0,) * (d - 1) + (1,))
    return tuple(tuple(xnp.zeros(s) for s in core_shapes)
                 for core_shapes in _frame_core_shapes(shape, *stores, stack_shape))


def fv_padded_centers(
        old_centers:  typ.Optional[CoordinatesData],  # (Vc, Hc) of the old point at the old frame, stack C; None: zero
        frame:        FrameData,                      # a padded frame of the old one: the old frame in its leading slots
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                          # Vc. len=d, elm_shape=C+(nUi, Ni) at frame's widths
    typ.Tuple[NDArray, ...],                          # Hc. len=d, elm_shape=C+(rLi, nDi, rR(i+1)) at frame's widths
]:
    """The centers of the old point at a padded frame: the old centers in the leading slots, zeros elsewhere.

    ``frame`` is any frame with the old frame in the leading slots of every store and the old point's coordinates
    zero on the new slots: :py:func:`fv_padded_frame`, each pass of :py:func:`fv_aligned_padded_frame`, and its
    result. The old point is then the point of ``(frame, fv_padded_centers(old_centers, frame))``. With
    ``old_centers=None`` the point is the zero tensor and the centers are zeros. In the frame's array type and dtype.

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
    xnp, _, _ = get_backend(False, tree_contains_jax(frame))
    dtype = frame[0][0].dtype
    stack = tuple(frame[0][0].shape[:-2])
    tucker_shapes, tt_shapes = fv_operations.fv_coordinate_shapes(frame)
    if old_centers is None:
        return (tuple(xnp.zeros(stack + tuple(s), dtype=dtype) for s in tucker_shapes),
                tuple(xnp.zeros(stack + tuple(s), dtype=dtype) for s in tt_shapes))
    return tuple(tuple(xnp.asarray(_embed(c, tuple(s)), dtype=dtype) for c, s in zip(cores, shapes))
                 for cores, shapes in zip(old_centers, (tucker_shapes, tt_shapes)))


def fv_padded_frame(
        old_frame:     FrameData,                          # the old frame, stack C (fv_empty_frame for the zero tensor)
        tucker_ranks:  typ.Sequence[int],                  # len=d, target Tucker ranks (stores >= the old frame's)
        tt_ranks:      typ.Sequence[int],                  # len=d+1, target TT ranks (boundary 1)

        sharing:       typ.Optional[typ.Sequence] = None,  # len=d group labels; None = unshared
        seed:          int = ZERO_FRAME_SEED,              # the keyed seed streams of the completions
) -> typ.Tuple[                 # (nD, nU, rL, rR) = compute_orthogonal_representation_ranks(shape, tucker_ranks, tt_ranks)
    typ.Tuple[NDArray, ...],    # down.  len=d, elm_shape=C+(nDi, Ni): the old rows bitwise, then the seeded completion
    typ.Tuple[NDArray, ...],    # up.    len=d, elm_shape=C+(rLi, nUi, rR(i+1)): the old block bitwise, then seeded
    typ.Tuple[NDArray, ...],    # left.  len=d, elm_shape=C+(rLi, nDi, rL(i+1)): the old block bitwise, then seeded; left[d-1] see below
    typ.Tuple[NDArray, ...],    # right. len=d, elm_shape=C+(rRi, nDi, rR(i+1)): the old block bitwise, then seeded; right[0] see below
]:
    """The hint-free padded frame: the old frame in the leading slots, the new slots by the hint-free convention.

    The end cores ``left[d-1]`` and ``right[0]`` keep the old content, zero-padded: from a nonzero old point their
    outer legs gain no slot. From the zero tensor, whose end cores are empty, they are the unit core with a one in
    the first entry, as after an alignment step."""
    xnp, _, _ = get_backend(False, tree_contains_jax(old_frame))
    down0, up0, left0, right0 = (tuple(xnp.asarray(c) for c in cores) for cores in old_frame)
    old_stores = _frame_stores((down0, up0, left0, right0), 'old_frame')
    d = len(down0)
    shape = tuple(int(D.shape[-1]) for D in down0)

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
    up = tuple(_padded_core(up0[i], (rL[i], nU[i], rR[i + 1]), -2, 'up', i, seed) for i in range(d))
    left = (tuple(_padded_core(left0[i], (rL[i], nD[i], rL[i + 1]), -1, 'left', i, seed) for i in range(d - 1))
            + (_end_core(left0[d - 1], left0[d - 1].shape[-3:], (rL[d - 1], nD[d - 1], rL[d]), -1),))
    right = ((_end_core(right0[0], right0[0].shape[-3:], (rR[0], nD[0], rR[1]), -3),)
             + tuple(_padded_core(right0[i], (rR[i], nD[i], rR[i + 1]), -3, 'right', i, seed) for i in range(1, d)))
    return down, up, left, right


# --------------------------------------------------------------------------------------------------
# One alignment step. Every directed edge of the T3 tree (leaf -> core, core -> core both ways, core -> leaf) gets a
# new completion: the leading directions of the tangent vector's content at that edge, off the pinned old block.
# The content is assembled from messages passed inward from the far side of the edge (step 1, at the old
# completions) and from the new completions of the edges feeding it (step 2), with no root.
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
        core_widths:  typ.Sequence[int],   # len=3, the core's (a, n, b); the entry at `axis` becomes cols
        axis:         int,                 # -3 | -2 | -1: the slot the columns become
) -> NDArray:                              # C+(a, n, b) with cols at `axis`
    """The inverse of :py:func:`_unfold`."""
    xnp, _, _ = get_backend(False, tree_contains_jax(F))
    rows = tuple(int(n) for j, n in enumerate(core_widths) if j != 3 + axis)
    return xnp.moveaxis(F.reshape(F.shape[:-2] + rows + (F.shape[-1],)), -1, axis)


def _root(
        M:  NDArray,   # C+(p, q)
) -> NDArray:          # C+(q, min(p, q)): Xi with Xi Xi^T = M^T M
    """A square root of a Gram matrix, from the thin SVD (any factor will do; only Xi Xi^T is used)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(M))
    _, ss, Vh = xnp.linalg.svd(M, full_matrices=False)
    return Vh.swapaxes(-2, -1) * ss[..., None, :]


def _new_coordinates(
        X:     NDArray,   # C+(a, n, b): a core in its old slot coordinates
        o:     NDArray,   # C+(k1, k): P+^T P of the frame indexing slot `axis`
        axis:  int,       # -3 | -2 | -1
) -> NDArray:             # C+(a', n', b'): slot `axis` in the new coordinates, width X's - k + k1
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
        g_news:  typ.Sequence[NDArray],     # len=members, elm_shape=C+(m, kf): near terms on the far completion
        PhiPs:   typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, kf): the far messages, completion part
        Xis:     typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, z): the far messages' Gram roots
) -> NDArray:                               # C+(m, sum of (kf + z)): Y, the members side by side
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
    NDArray,   # movement. shape=C: ||g_old - P+ o||_F
]:
    """One directed edge's new completion, its coordinate map, and its movement."""
    xnp, _, _ = get_backend(False, tree_contains_jax((Abar, g_old, Y)))
    P = linalg.pinned_leading_columns(Abar, Y, k1)
    o = contractions.contract('Cia,Cib->Cab', P, g_old)
    out = g_old - contractions.contract('Cia,Cab->Cib', P, o)
    return P, o, xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))


def _up_message(
        x: typ.Tuple[NDArray, NDArray],   # (VP, D): C+(kUi, Ni), the coordinate's completion rows ; C+(nDi, Ni)
) -> typ.Tuple[
    NDArray,   # PhiU. C+(kU, nD)
    NDArray,   # XiU.  C+(kU, z)
]:
    """The message of the edge core -> leaf (map body)."""
    VP, D = x
    PhiU = contractions.contract('Ckn,Cun->Cku', VP, D)
    return PhiU, _root(VP.swapaxes(-2, -1) - contractions.contract('Cun,Cku->Cnk', D, PhiU))


def _left_message_step(
        carry:  typ.Tuple[NDArray, NDArray],   # (PhiL, XiL), edge c_j -> c_(j+1): C+(kL(j+1), rR(j+1)) ; C+(kL(j+1), z)
        x:      typ.Tuple[NDArray, ...],       # (H_P, bU, bL, R, PhiU, XiU) at core j: C+(kLj, nDj, rR(j+1)) ;
                                               #   C+(kLj, kUj, rR(j+1)); C+(kLj, nDj, kL(j+1)); C+(rRj, nDj, rR(j+1)) ;
                                               #   C+(kUj, nDj) ; C+(kUj, z)
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (PhiL, XiL) of the edge c_(j-1) -> c_j
    typ.Tuple[NDArray, NDArray],               # the same, collected
]:
    """One core of the leftward message sweep (scan body; run on reversed inputs)."""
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
        carry:  typ.Tuple[NDArray, NDArray],   # (PhiR, XiR) of the edge c_j -> c_(j-1): C+(kRj, rLj) ; C+(kRj, z)
        x:      typ.Tuple[NDArray, ...],       # (H_P, bU, bR, L, PhiU, XiU) at core j: C+(rLj, nDj, kR(j+1)) ;
                                               #   C+(rLj, kUj, kR(j+1)); C+(kRj, nDj, kR(j+1)); C+(rLj, nDj, rL(j+1)) ;
                                               #   C+(kUj, nDj) ; C+(kUj, z)
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (PhiR, XiR) of the edge c_(j+1) -> c_j
    typ.Tuple[NDArray, NDArray],               # the same, collected
]:
    """One core of the rightward message sweep (scan body)."""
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
        x: typ.Tuple[NDArray, ...],   # (H_P, bL, bR, U, PhiL, XiL, PhiR, XiR) at core i: C+(rLi, kDi, rR(i+1)) ;
                                      #   C+(rLi, kDi, kL(i+1)) ; C+(kRi, kDi, rR(i+1)) ; C+(rLi, nUi, rR(i+1)) ;
                                      #   C+(kL(i+1), rR(i+1)) ; C+(kL(i+1), z) ; C+(kRi, rLi) ; C+(kRi, z)
) -> typ.Tuple[
    NDArray,   # PhiD. C+(kD, nU)
    NDArray,   # XiD.  C+(kD, z)
]:
    """The message of the edge leaf -> core (map body)."""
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
        x: typ.Tuple,   # (A, P_old, g_news, PhiPs, XiDs, k1, on), one sharing group: C+(s, N) ; C+(k, N) ;
                        #   per member C+(N, kUi) ; C+(k, kUi) ; C+(k, z) ; int ; bool (False = transport)
) -> typ.Tuple[
    NDArray,                  # D+.  C+(s + k1, N): the old rows, then the new completion
    NDArray,                  # o_D. C+(k1, k)
    typ.Tuple[NDArray, ...],  # PsiD per member, elm_shape=C+(s + k1, kU)
    NDArray,                  # movement, shape=C
]:
    """The edges leaf -> core of one sharing group (map body): one completion from the members' contents."""
    xnp, _, _ = get_backend(False, tree_contains_jax(x[:5]))
    A, P_old, g_news, PhiPs, XiDs, k1, on = x
    g_old = P_old.swapaxes(-2, -1)
    Y = _edge_content(g_old, g_news, PhiPs, XiDs) if on else g_old
    P, o, movement = _edge(A.swapaxes(-2, -1), g_old, Y, k1)
    D_new = xnp.concatenate([A, P.swapaxes(-2, -1)], axis=-2)
    return D_new, o, tuple(contractions.contract('Cun,Cnk->Cuk', D_new, g_new) for g_new in g_news), movement


def _left_edge_step(
        carry:  typ.Tuple[NDArray, NDArray],   # (o_L, Psi_L) of the edge c_(i-1) -> c_i: C+(k1Li, kLi) ; C+(rL1i, kRi)
        x:      typ.Tuple,                     # (H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i:
                                               #   C+(rLi, nDi, kR(i+1)); C+(rLi, kUi, kR(i+1)); C+(kRi, nDi, kR(i+1)) ;
                                               #   C+(rLi, nDi, kL(i+1)) ; C+(rL1i, nD1i, rL0(i+1)) ; C+(k1Di, kDi) ;
                                               #   C+(nD1i, kUi) ; C+(kL(i+1), kR(i+1)) ; C+(kL(i+1), z) ; int ; bool
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (o_L, Psi_L) of the edge c_i -> c_(i+1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (L+_i, o_L, Psi_L, movement)
]:
    """One edge c_i -> c_(i+1) of the left sweep (scan body)."""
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
        carry:  typ.Tuple[NDArray, NDArray],   # (o_R, Psi_R), edge c_(i+1) -> c_i: C+(k1R(i+1), kR(i+1)) ;
                                               #   C+(rR1(i+1), .)
        x:      typ.Tuple,                     # (H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i:
                                               #   C+(kLi, nDi, rR(i+1)); C+(kLi, kUi, rR(i+1)); C+(kLi, nDi, kL(i+1)) ;
                                               #   C+(kRi, nDi, rR(i+1)) ; C+(rR0i, nD1i, rR1(i+1)) ; C+(k1Di, kDi) ;
                                               #   C+(nD1i, kUi) ; C+(kRi, kLi) ; C+(kRi, z) ; int ; bool
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (o_R, Psi_R) of the edge c_i -> c_(i-1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (R+_i, o_R, Psi_R, movement)
]:
    """One edge c_i -> c_(i-1) of the right sweep (scan body; run on reversed inputs)."""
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
        x: typ.Tuple,   # (H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on) at core i:
                        #   C+(rLi, kDi, rR(i+1)); C+(rLi, kDi, kL(i+1)); C+(kRi, kDi, rR(i+1)); C+(rLi, kUi, rR(i+1)) ;
                        #   C+(rL1i, nU0i, rR1(i+1)) ; C+(k1Li, kLi) ; C+(rL1i, kRi) ; C+(k1R(i+1), kR(i+1)) ;
                        #   C+(rR1(i+1), kL(i+1)) ; C+(kUi, kDi) ; C+(kUi, z) ; int ; bool
) -> typ.Tuple[
    NDArray,   # U+_i. C+(rL1i, nU1i, rR1(i+1))
    NDArray,   # movement, shape=C
]:
    """The edge core -> leaf (map body); its incoming coordinate maps come from the two edge sweeps."""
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
        out:      typ.Tuple[int, int, int],  # the output core's widths, each >= old's
        axis:     int,                       # -1 (left[d-1]) | -3 (right[0]): the outer leg
) -> NDArray:                                # C+out: the old block, zero-padded; the unit core if it is empty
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
        frame:             FrameData,                                # a padded frame: old blocks in the leading slots, stack C
        coordinates:       CoordinatesData,                          # a tangent vector at `frame` (gauged or not), stack C
        old_tucker_ranks:  typ.Sequence[int],                        # len=d, the old blocks' extents; the zero tensor: (0,)*d
        old_tt_ranks:      typ.Sequence[int],                        # len=d+1; the zero tensor: (1, 0, ..., 0, 1)

        tucker_ranks:      typ.Optional[typ.Sequence[int]] = None,   # len=d, output ranks; None = the frame's own
        tt_ranks:          typ.Optional[typ.Sequence[int]] = None,   # len=d+1, output ranks; None = the frame's own

        sharing:           typ.Optional[typ.Sequence] = None,           # len=d group labels; None = unshared
        update:            typ.Collection[str] = ('D', 'U', 'L', 'R'),  # store letters, any order: 'D' down, 'U' up, 'L' left, 'R' right; the rest transported
) -> typ.Tuple[
    FrameData,   # the frame at the output ranks: old blocks bitwise, completions aligned
    NDArray,     # movement, shape=C: max over directed edges of ‖g_old − P⁺P⁺ᵀ g_old‖_F
]:
    """One alignment step: each completion replaced by the tangent's leading new directions, old blocks pinned."""
    update = _update_stores(update)
    xnp, xmap, xscan = get_backend(False, tree_contains_jax((frame, coordinates)))
    D, U, L, R = (tuple(xnp.asarray(c) for c in cores) for cores in frame)
    V, H = (tuple(xnp.asarray(c) for c in cores) for cores in coordinates)
    nD, nU, rL, rR = _frame_stores((D, U, L, R), 'frame')
    d = len(D)
    shape = tuple(int(Di.shape[-1]) for Di in D)
    C = tuple(D[0].shape[:-2])
    want = (tuple(C + (nU[i], shape[i]) for i in range(d)), tuple(C + (rL[i], nD[i], rR[i + 1]) for i in range(d)))
    for name, cores, core_shapes in zip(('tucker', 'tt'), (V, H), want):
        if tuple(tuple(c.shape) for c in cores) != core_shapes:
            raise ValueError('the %s coordinates have shapes %r; the frame gives %r'
                             % (name, tuple(tuple(c.shape) for c in cores), core_shapes))

    nD0, nU0, rL0, rR0 = _rank_stores(shape, old_tucker_ranks, old_tt_ranks, 'old')
    if (tucker_ranks is None) != (tt_ranks is None):
        raise ValueError('give both output rank sequences (tucker_ranks, tt_ranks) or neither')
    out = (nD, nU, rL, rR) if tucker_ranks is None else _rank_stores(shape, tucker_ranks, tt_ranks, 'output')
    nD1, nU1, rL1, rR1 = out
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
        step:       typ.Callable,                             # tv_align_padded_frame, or its jitted wrapper
        frame:      FrameData,                                # stack C
        hint:       typ.Any,                                  # handed to `project` unread
        project:    typ.Callable,                             # project(frame, hint) -> CoordinatesData
        old_ranks:  typ.Tuple[typ.Tuple[int, ...], ...],      # (old Tucker ranks len=d, old TT ranks len=d+1)
        out_ranks:  typ.Tuple[typ.Optional[typ.Tuple[int, ...]], ...],   # (Tucker, TT) output ranks; (None, None) = the frame's own
        sharing:    typ.Optional[typ.Tuple],                  # len=d group labels (hashable: static under jit)
        update:     typ.Tuple[str, ...],                      # all four stores | ('D', 'L') | ('U', 'R')

        clock:      typ.Optional[list] = None,                # timing only: the pass's seconds appended (host loop)
) -> typ.Tuple[
    FrameData,   # the frame after the pass
    NDArray,     # its movement, shape=C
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
        movements:  typ.Sequence[NDArray],    # each shape=C
) -> float:                                   # the largest movement, over the passes and the stack
    """The stop test's quantity; a NaN propagates, so it never stops the loop."""
    return float(np.max([np.max(np.asarray(m)) for m in movements]))


def fv_aligned_padded_frame(
        old_frame:           FrameData,                          # the old frame, stack C (fv_empty_frame for the zero tensor)
        tucker_ranks:        typ.Sequence[int],                  # len=d, target
        tt_ranks:            typ.Sequence[int],                  # len=d+1, target (boundary 1)
        hint:                typ.Any,                            # opaque: handed to `project` unread
        project:             typ.Callable,                       # project(frame, hint) -> CoordinatesData: ONE fixed tensor projected at `frame`

        sharing:             typ.Optional[typ.Sequence] = None,  # len=d group labels; None = unshared
        oversampling:        int   = ALIGN_OVERSAMPLING,         # p: working ranks = ranks.oversampled_ranks(shape, target, p, sharing)
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,   # passes at the working ranks before the truncating pass
        max_passes:          int   = ALIGN_MAX_PASSES,           # passes in all, the truncating pass included; 0 = the hint-free start at the target
        tol:                 float = ALIGN_TOL,                  # early exit on the movement
        alternate:           bool  = ALIGN_ALTERNATE,            # two-colour passes after the truncating pass
        seed:                int   = ZERO_FRAME_SEED,            # the start's seed streams
        use_jit:             bool  = False,                      # the old frame to jax, the host loop calling a memoized jitted step; else eager
) -> typ.Tuple[
    FrameData,                 # the aligned padded frame at the target ranks
    typ.Tuple[NDArray, ...],   # movements, one per pass, each shape=C
]:
    """The aligned padded frame: the hint-free start, then alignment passes against ``project(frame, hint)``."""
    return _fv_aligned_padded_frame(old_frame, tucker_ranks, tt_ranks, hint, project, sharing=sharing,
                                    oversampling=oversampling, oversampled_passes=oversampled_passes,
                                    max_passes=max_passes, tol=tol, alternate=alternate, seed=seed, use_jit=use_jit,
                                    timing=False)[:2]


def _fv_aligned_padded_frame(
        old_frame:           FrameData,                          # the arguments of fv_aligned_padded_frame, then timing
        tucker_ranks:        typ.Sequence[int],
        tt_ranks:            typ.Sequence[int],
        hint:                typ.Any,
        project:             typ.Callable,

        sharing:             typ.Optional[typ.Sequence] = None,
        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,
        timing:              bool  = False,                      # True: every pass clocked (a host loop in both modes)
) -> typ.Tuple[
    FrameData,                             # the aligned padded frame at the target ranks
    typ.Tuple[NDArray, ...],               # movements, one per pass, each shape=C
    typ.Optional[typ.Tuple[float, ...]],   # timing=True: the seconds per pass (() when no pass runs); else None
]:
    """:py:func:`fv_aligned_padded_frame` with the seconds per pass (the geometry member's ``timing``). Each pass is
    clocked from a synchronized start to a synchronized end (the start frame is synchronized before pass 1), so its
    seconds are its own work on jax too; ``timing=False`` adds no synchronization and no clock reading."""
    for name, value in (('max_passes', max_passes), ('oversampled_passes', oversampled_passes),
                        ('oversampling', oversampling)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('%s must be a non-negative int, got %r' % (name, value))
    tucker_ranks, tt_ranks = tuple(int(n) for n in tucker_ranks), tuple(int(r) for r in tt_ranks)
    jitted = bool(use_jit) and jax_or_warn('use_jit=True')      # no jax: a warning, then eager on numpy
    if jitted:                                                  # asking for jit opts into jax: the old frame is
        old_frame = tree_to_jax(old_frame)                      #   converted (the optimizers' auto-convert); the
    old_stores = _frame_stores(old_frame, 'old_frame')          #   hint is opaque and handed on as is
    old_tucker_ranks = old_stores[0]                                    # the ranks of the old point: the left basis's
    old_tt_ranks = old_stores[2][:-1] + old_stores[3][-1:]              #   bonds, then its right leg
    shape = tuple(int(D.shape[-1]) for D in old_frame[0])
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
