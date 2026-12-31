# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Uniform Tucker tensor trains, frames and tangent vectors for tests, and what they mean.

**The definition.** A uniform T3 is, for each element of its stack, the Tucker tensor train of its *real blocks*: the entries of its supercores at the
real slots of every edge, and within the mode sizes. Nothing else that is stored means anything. The same holds of a frame and of the coordinates of
a tangent vector at it.

This module says that in plain numpy and shares no code with the library. It uses the library's classes only to hold what it builds.

What is here::

                                     a T3                           a frame and a tangent vector
    the cores without their padding  real_blocks                    frame_blocks, coordinate_blocks
    the dense tensor                 dense_element, dense           dense_tangent_element, dense_tangent
    inputs that can fail             random_t3, random_vectors,     random_frame, random_tangent
                                     random_corewise_vector
    inputs with a property           orthogonal_t3, tied,           orthonormal_frame
                                     with_legs_of, chain_of_vectors

``matricization`` and ``unfolding`` are the matrices of a dense tensor at its edges, and ``assert_close`` is the one comparison of numbers. With them
the test of a function is its definition: ``assert_close(ut3.norm(x, masks), np.linalg.norm(dense(x, masks)))``.
"""
import numpy as np

import t3toolbox.uniform as ut3

RTOL = {'float64': 1e-9, 'float32': 1e-4}     # far above rounding, far below any mistake


# --------------------------------------------------------------------------------------------------
# What a uniform T3 means
# --------------------------------------------------------------------------------------------------
def element_masks(x, masks, c=()):
    """The masks of stack element ``c``: ``(d, n)`` and ``(d+1, r)``. ``masks=None``: every slot is real."""
    if masks is None:
        return np.ones((x.d, x.n), dtype=bool), np.ones((x.d + 1, x.r), dtype=bool)
    return masks.tucker_edge_mask[(slice(None),) + c], masks.tt_edge_mask[(slice(None),) + c]


def real_blocks(x, masks, c=()):
    """The cores of stack element ``c`` without their padding, as a ragged T3 has them: Tucker cores of shapes ``(n_i, N_i)`` and TT cores of shapes
    ``(r_i, n_i, r_{i+1})``, where ``n_i`` and ``r_i`` count the real slots of an edge and ``N_i = x.shape[i]``."""
    mn, mr = element_masks(x, masks, c)
    tucker_cores = [x.tucker_supercore[(i,) + c][mn[i], :N_i] for i, N_i in enumerate(x.shape)]
    tt_cores = [x.tt_supercore[(i,) + c][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(x.d)]
    return tucker_cores, tt_cores


def chain(tucker_cores, tt_cores):
    """The tensor of a chain of plain cores with both boundary legs open, ``(r_0, N_0, ..., N_{d-1}, r_d)``: Tucker cores ``(n_i, N_i)`` under TT
    cores ``(r_i, n_i, r_{i+1})``."""
    T = np.eye(tt_cores[0].shape[0], dtype=tt_cores[0].dtype)           # (left leg, bond so far): nothing contracted yet
    for B, G in zip(tucker_cores, tt_cores):
        T = np.tensordot(T, np.einsum('anb,nN->aNb', G, B), axes=1)     # (left leg, modes so far, next bond)
    return T


def _closed(T, left, right, left_real, right_real):
    """``T`` of :py:func:`chain` with each leg closed with ones or with a vector that has an entry for each slot, or left open."""
    if not isinstance(left, str) or left != 'open':
        T = np.tensordot(np.ones(T.shape[0], dtype=T.dtype) if isinstance(left, str) else np.asarray(left)[left_real], T, axes=1)
    if not isinstance(right, str) or right != 'open':
        T = np.tensordot(T, np.ones(T.shape[-1], dtype=T.dtype) if isinstance(right, str) else np.asarray(right)[right_real], axes=1)
    return T


def dense_element(x, masks, c=(), left='ones', right='ones'):
    """The tensor of stack element ``c``: its real cores, contracted.

    Each boundary leg is closed with ones, or with a vector of length ``x.r`` whose entry ``k`` stands at slot ``k`` of the leg. ``'open'`` leaves the leg
    as an axis over its real slots, in the order of the slots: the left leg before the modes, the right one after them."""
    _, mr = element_masks(x, masks, c)
    return _closed(chain(*real_blocks(x, masks, c)), left, right, mr[0], mr[-1])


def dense(x, masks, left='ones', right='ones'):
    """The tensors of the whole stack, ``stack + shape``. Each boundary leg is closed with ones, with one vector of shape ``(r,)`` for all elements, or
    with one for each element, ``stack + (r,)``. For an open leg, whose size can differ over the stack, :py:func:`dense_element`."""
    out = np.zeros(x.stack_shape + x.shape, dtype=x.tt_supercore.dtype)
    for c in np.ndindex(*x.stack_shape):
        a, b = (v if isinstance(v, str) or np.ndim(v) == 1 else np.asarray(v)[c] for v in (left, right))
        out[c] = dense_element(x, masks, c, a, b)
    return out


def real_slots(shape, N, masks):
    """Which entries of the two supercores are real: boolean arrays of their shapes, ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``."""
    mn, mr = masks.tucker_edge_mask, masks.tt_edge_mask
    real_B = mn[..., :, None] & _in_mode(shape, N, mn.ndim - 2)[..., None, :]
    real_G = mr[:-1][..., :, None, None] & mn[..., None, :, None] & mr[1:][..., None, None, :]
    return real_B, real_G


def _in_mode(shape, N, stack_axes):
    """``(d,) + ones + (N,)``: which of the ``N`` stored mode slots lie within each mode's size."""
    return np.arange(N) < np.reshape(shape, (-1,) + (1,) * (stack_axes + 1))


# --------------------------------------------------------------------------------------------------
# The matrices of a dense tensor at its edges. T has its boundary legs as its first and last axes: (r_0, N_0, ..., N_{d-1}, r_d)
# --------------------------------------------------------------------------------------------------
def matricization(T, i):
    """The matrix of ``T`` at the Tucker edge of mode ``i``: mode ``i`` against everything else, the legs included. Its rank is the Tucker rank that
    the tensor needs there, and its singular values are those of that edge."""
    return np.moveaxis(T, i + 1, 0).reshape(T.shape[i + 1], -1)


def unfolding(T, k):
    """The matrix of ``T`` at bond ``k``: the left leg and modes ``0`` to ``k - 1`` against the rest. ``k = 0`` and ``k = d`` are the two legs."""
    return T.reshape(int(np.prod(T.shape[:k + 1])), -1)


def edge_singular_values(T, groups=()):
    """The singular values of ``T`` at its edges: ``d`` arrays for the Tucker edges and ``d + 1`` for the bonds, the two legs among them.

    ``groups``: tuples of modes that share one Tucker factor. Such modes share one edge, and its matrix is their matricizations side by side."""
    d = T.ndim - 2
    of_group = {i: group for group in groups for i in group}
    at_modes = [np.concatenate([matricization(T, j) for j in of_group.get(i, (i,))], axis=1) for i in range(d)]
    return ([np.linalg.svd(M, compute_uv=False) for M in at_modes], [np.linalg.svd(unfolding(T, k), compute_uv=False) for k in range(d + 1)])


def edge_ranks(T, groups=(), rtol=1e-10):
    """The ranks that ``T`` needs at its edges, Tucker edges and bonds: at each, how many singular values are above ``rtol`` times the largest."""
    return tuple([int(np.sum(s > rtol * s[0])) if s.size else 0 for s in ss] for ss in edge_singular_values(T, groups))


# --------------------------------------------------------------------------------------------------
# Inputs that can fail
# --------------------------------------------------------------------------------------------------
def random_masks(rng, edges, stack, width, ranks=None):
    """Masks for ``edges`` edges of ``width`` slots: ``(edges,) + stack + (width,)``. Each edge of each stack element gets its own random set of real
    slots, so there are gaps between them and the ranks vary over the stack.

    ``ranks``: how many real slots: one number for all, one for each edge, or an array ``(edges,) + stack``. By default 1 to ``width - 1`` at
    random, which leaves every edge at least one slot of padding."""
    if ranks is not None and np.ndim(ranks) == 1:
        ranks = np.reshape(ranks, (edges,) + (1,) * len(stack))                 # one for each edge, the same over the stack
    ranks = rng.integers(1, width, (edges,) + stack) if ranks is None else np.broadcast_to(ranks, (edges,) + stack)
    if ranks.max(initial=0) > width:
        raise ValueError('a rank of %d does not fit in %d slots. In random_t3 the boundary legs have ranks 2 and 3 unless legs= or tt_ranks= '
                         'says otherwise, so a width r below 3 needs one of them' % (ranks.max(), width))
    masks = np.zeros((edges,) + stack + (width,), dtype=bool)
    for index in np.ndindex(*masks.shape[:-1]):
        masks[index][rng.choice(width, ranks[index], replace=False)] = True
    return masks


def _with_legs(bond_masks, legs):
    """Bond masks ``(d+1,) + stack + (r,)`` with the two boundary legs as given: ``None`` leaves a leg as it is, a rank (one number, or one for each
    stack element) is drawn anew by the caller, and a boolean mask ``stack + (width,)`` or ``(width,)``, no wider than ``r``, is taken as the leg's
    real slots."""
    out = bond_masks.copy()
    for end, leg in zip((0, -1), legs):
        if leg is not None and np.asarray(leg).dtype == bool:
            out[end] = False
            out[end][..., :np.shape(leg)[-1]] = leg
    return out


def _leg_rank(leg, drawn):
    """The rank to draw a leg with: the one given, or ``drawn`` where the leg is given as a mask or not at all."""
    return drawn if leg is None or np.asarray(leg).dtype == bool else leg


def random_t3(rng, shape=(4, 5, 6), stack=(), n=4, r=5, N=None, legs=(2, 3), tucker_ranks=None, tt_ranks=None, junk=1e3, dtype=np.float64):
    """A uniform T3 ``(x, masks)`` made to be hard: mode sizes that differ, real slots with gaps, ranks that vary over the stack, boundary legs wider
    than one and different from each other, and junk of size ``junk`` wherever a slot is not real.

    - ``n``, ``r``, ``N``: the padded widths. By default ``N`` is drawn: ``max(shape)``, where the largest mode fills the stored width, as
      ``from_t3`` makes it, or one more.
    - ``legs``: the left and the right boundary leg. Each is a rank, one number or one for each stack element, or a boolean mask of its real slots,
      as another object has them (``masks.tt_edge_mask[0]``, ``frame_masks.frame_left_mask[0]``): then an open leg of the two fits slot for slot.
    - ``tucker_ranks``, ``tt_ranks``: the ranks, as :py:func:`random_masks` takes them, in place of random ones; ``tt_ranks`` then includes the legs.
      Rank 0 and a rank equal to the width are given this way.
    - ``junk=0.0`` gives zero padding, for a test whose subject it is.

    The cores are standard normal and have no other property: they are not orthogonal, and the ranks are not minimal."""
    d = len(shape)
    N = max(shape) + int(rng.integers(2)) if N is None else N
    if tt_ranks is None:
        tt_ranks = rng.integers(1, r, (d + 1,) + stack)
        tt_ranks[0], tt_ranks[-1] = _leg_rank(legs[0], 1), _leg_rank(legs[1], 1)
    masks = ut3.UT3Masks(random_masks(rng, d, stack, n, tucker_ranks), _with_legs(random_masks(rng, d + 1, stack, r, tt_ranks), legs))
    B, G = (_drawn(rng, real, junk, dtype) for real in real_slots(shape, N, masks))
    return ut3.UT3Supercores(B, G, tuple(shape)), masks


def _drawn(rng, real, junk, dtype):
    """Standard normal numbers where ``real``, and ``junk`` times as large elsewhere."""
    return (np.where(real, 1.0, junk) * rng.standard_normal(real.shape)).astype(dtype)


def _over_K(real, K):
    """``real``, of shape ``(d,) + rest``, repeated over a stack ``K`` that stands after the mode axis: ``(d,) + K + rest``."""
    return np.broadcast_to(real.reshape(real.shape[:1] + (1,) * len(K) + real.shape[1:]), real.shape[:1] + K + real.shape[1:])


def random_vectors(rng, shape, N, lead=(), junk=1e3):
    """Packed vectors to sample with, one for each mode: an array ``(d,) + lead + (N,)``. Vector ``i`` is standard normal in its first ``shape[i]``
    entries and holds junk past them. ``lead`` are the axes each vector is stacked in: jet axes first, then sample axes."""
    real = np.broadcast_to(_in_mode(shape, N, len(lead)), (len(shape),) + lead + (N,))
    return ut3.PackedVectors(_drawn(rng, real, junk, np.float64), tuple(shape))


def random_corewise_vector(rng, x, masks, K=(), cls=ut3.UT3CorewiseTangentSupercores, junk=1e3):
    """A vector of the core space at ``x``, or a stack ``K`` of them: standard normal at the real slots of ``x``, and junk elsewhere. ``cls`` is the
    class it comes in: ``ut3.UT3CorewiseCotangentSupercores`` gives a covector."""
    return cls(tuple(_drawn(rng, _over_K(real, K), junk, np.float64) for real in real_slots(x.shape, x.N, masks)), x.shape)


def _orthonormal(block, axis):
    """A core of the shape of ``block`` that is orthonormal over its other axes: as a matrix with ``axis`` as its columns, the columns are
    orthonormal. ``ValueError`` if the other axes are too small for that."""
    A = np.moveaxis(block, axis, -1)
    if block.size == 0 and A.shape[-1] == 0:                                    # an edge of rank zero: nothing to make orthonormal
        return block
    if np.prod(A.shape[:-1]) < A.shape[-1]:
        raise ValueError('a core of shape %s cannot be orthonormal over its axis %d: the ranks do not allow it' % (block.shape, axis))
    Q = np.linalg.qr(A.reshape(-1, A.shape[-1]))[0]
    return np.moveaxis(Q.reshape(A.shape), -1, axis)


def orthogonal_t3(x, masks, toward):
    """``x`` with its real blocks replaced by orthonormal ones, so that it is orthogonal toward TT core ``toward``; the padding stays as it is.

    Every Tucker core has orthonormal rows. The TT cores before ``toward`` are left-orthogonal, orthonormal over their first two axes, and those
    after it are right-orthogonal, orthonormal over their last two. Core ``toward`` is left alone. ``toward = x.d - 1`` gives a left-orthogonal T3
    and ``toward = 0`` a right-orthogonal one. The ranks must allow it (``n_i <= N_i``, ``r_{i+1} <= r_i n_i`` before, ``r_i <= n_i r_{i+1}``
    after): ``ValueError`` otherwise."""
    B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
    for c in np.ndindex(*x.stack_shape):
        mn, mr = element_masks(x, masks, c)
        for i, (B_i, G_i) in enumerate(zip(*real_blocks(x, masks, c))):
            B[(i,) + c][mn[i], :x.shape[i]] = _orthonormal(B_i, 0)
            if i != toward:
                G[(i,) + c][np.ix_(mr[i], mn[i], mr[i + 1])] = _orthonormal(G_i, 2 if i < toward else 0)
    return ut3.UT3Supercores(B, G, x.shape)


def assert_orthogonal(x, masks, toward):
    """``x`` is orthogonal toward TT core ``toward`` in every element of its stack, as :py:func:`orthogonal_t3` makes it: on the real slots, every
    Tucker core has orthonormal rows, the TT cores before ``toward`` are left-orthogonal and those after it right-orthogonal. Core ``toward`` is
    not looked at."""
    for c in np.ndindex(*x.stack_shape):
        for i, (B, G) in enumerate(zip(*real_blocks(x, masks, c))):
            assert_close(B @ B.T, np.eye(B.shape[0]), scale=1.0)
            if i < toward:
                assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]), scale=1.0)
            if i > toward:
                assert_close(np.einsum('anb,cnb->ac', G, G), np.eye(G.shape[0]), scale=1.0)


def tied(x, masks, sharing):
    """``(x, masks)`` with the Tucker factors of the modes of one label made equal: each takes the factor and the mask of the first mode that has its
    label. ``sharing`` is a label for each mode; modes of one label need one mode size.

    Slots of a TT core become real with the new mask and hold what was junk there, so draw ``x`` with ``junk=1.0``."""
    first = [list(sharing).index(label) for label in sharing]
    masks = ut3.UT3Masks(masks.tucker_edge_mask[first], masks.tt_edge_mask)
    real_B, _ = real_slots(x.shape, x.N, masks)
    return ut3.UT3Supercores(np.where(real_B, x.tucker_supercore[first], x.tucker_supercore), x.tt_supercore, x.shape), masks


def with_legs_of(masks, other, ends=(0, -1)):
    """``masks`` with the real slots of ``other`` at its boundary legs ``ends`` (0 the left one, -1 the right one), so that an open leg of the two T3s
    fits slot for slot. ``other`` is no wider. Slots that become real hold what was junk, so draw that T3 with ``junk=1.0``."""
    mr = masks.tt_edge_mask.copy()
    for end in ends:
        mr[end] = False
        mr[end][..., :other.tt_edge_mask.shape[-1]] = other.tt_edge_mask[end]
    return ut3.UT3Masks(masks.tucker_edge_mask, mr)


# --------------------------------------------------------------------------------------------------
# What a frame and a tangent vector mean
#
# A frame has four cores for each mode: D (down, a Tucker core) and U (up), L (left), R (right), three TT cores. Its edges are the Tucker edges of D
# and of U, and the bonds of the left and of the right chain, whose outer ends are the frame's boundary legs. A tangent vector at the frame has a
# Tucker coordinate V and a TT coordinate H for each mode. Its tensor is the sum of 2d chains, in each of which one core is a coordinate:
#
#     L - ... - L - U - R - ... - R          L - ... - L - H - R - ... - R
#     |         |   |   |         |          |         |   |   |         |
#     D         D   V   D         D          D         D   D   D         D
# --------------------------------------------------------------------------------------------------
def frame_real_slots(shape, N, masks):
    """Which entries of the four supercores of a frame are real, ``D, U, L, R``: boolean arrays of their shapes."""
    mD, mU, mL, mR = masks.data
    return (mD[..., :, None] & _in_mode(shape, N, mD.ndim - 2)[..., None, :],
            mL[:-1][..., :, None, None] & mU[..., None, :, None] & mR[1:][..., None, None, :],
            mL[:-1][..., :, None, None] & mD[..., None, :, None] & mL[1:][..., None, None, :],
            mR[:-1][..., :, None, None] & mD[..., None, :, None] & mR[1:][..., None, None, :])


def coordinate_real_slots(shape, N, masks, K=()):
    """Which entries of the two arrays that stand at a frame are real, ``V, H``: the coordinates of a vector or a covector, or the centers of a point.
    Boolean arrays of shapes ``(d,) + K + C + (nU, N)`` and ``(d,) + K + C + (rL, nD, rR)``: ``up[i] x mode i``, and ``left[i] x down[i] x right[i+1]``."""
    mD, mU, mL, mR = masks.data
    real_V = mU[..., :, None] & _in_mode(shape, N, mU.ndim - 2)[..., None, :]
    real_H = mL[:-1][..., :, None, None] & mD[..., None, :, None] & mR[1:][..., None, None, :]
    return _over_K(real_V, K), _over_K(real_H, K)


def frame_blocks(frame, masks, c=()):
    """The cores of the frame of stack element ``c`` without their padding: four lists, ``D_i`` of shape ``(nD_i, N_i)``, ``U_i`` of shape
    ``(rL_i, nU_i, rR_{i+1})``, ``L_i`` of shape ``(rL_i, nD_i, rL_{i+1})`` and ``R_i`` of shape ``(rR_i, nD_i, rR_{i+1})``."""
    mD, mU, mL, mR = (m[(slice(None),) + c] for m in masks.data)
    D, U, L, R = (S[(slice(None),) + c] for S in frame.supercores)
    modes = range(frame.d)
    return ([D[i][mD[i], :frame.shape[i]] for i in modes], [U[i][np.ix_(mL[i], mU[i], mR[i + 1])] for i in modes],
            [L[i][np.ix_(mL[i], mD[i], mL[i + 1])] for i in modes], [R[i][np.ix_(mR[i], mD[i], mR[i + 1])] for i in modes])


def coordinate_blocks(v, masks, s=()):
    """The coordinates of the vector or covector at place ``s`` of its stack ``K + C``, or the centers of a point, without their padding: ``V_i`` of
    shape ``(nU_i, N_i)`` and ``H_i`` of shape ``(rL_i, nD_i, rR_{i+1})``."""
    c = s[len(s) - len(v.frame.stack_shape):]
    mD, mU, mL, mR = (m[(slice(None),) + c] for m in masks.data)
    V, H = (A[(slice(None),) + s] for A in (v.centers if isinstance(v, ut3.UT3BasePointSupercores) else v.coordinates))
    return [V[i][mU[i], :v.shape[i]] for i in range(v.d)], [H[i][np.ix_(mL[i], mD[i], mR[i + 1])] for i in range(v.d)]


def dense_tangent_element(v, masks, s=(), left='ones', right='ones'):
    """The tensor of the tangent vector at place ``s`` of its stack ``K + C``: the sum of the ``2d`` chains above, from the real slots.

    The boundary legs are the frame's: the left leg of the left chain and the right leg of the right one. Each is closed with ones, or with a vector
    that has an entry for each of its slots (``v.frame.rL`` or ``v.frame.rR`` of them). ``'open'`` leaves it as an axis over its real slots."""
    c = s[len(s) - len(v.frame.stack_shape):]
    D, U, L, R = frame_blocks(v.frame, masks, c)
    V, H = coordinate_blocks(v, masks, s)
    T = 0.0
    for j in range(v.d):
        T = T + chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:])       # the Tucker core of mode j is the coordinate
        T = T + chain(D, L[:j] + [H[j]] + R[j + 1:])                                # the TT core of mode j is the coordinate
    return _closed(T, left, right, masks.frame_left_mask[(0,) + c], masks.frame_right_mask[(-1,) + c])


def dense_tangent(v, masks, left='ones', right='ones'):
    """The tensors of the whole stack of tangent vectors, ``K + C + shape``. Each leg is closed with ones, with one vector for all, or with one for
    each frame, ``C + (rL,)`` or ``C + (rR,)``. For an open leg, :py:func:`dense_tangent_element`."""
    out = np.zeros(v.stack_shape + v.shape, dtype=v.coordinates[1].dtype)
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(v.frame.stack_shape):]
        a, b = (w if isinstance(w, str) or np.ndim(w) == 1 else np.asarray(w)[c] for w in (left, right))
        out[s] = dense_tangent_element(v, masks, s, a, b)
    return out


def random_frame(rng, shape=(4, 5, 6), stack=(), nD=4, nU=3, rL=5, rR=6, N=None, legs=(None, None), junk=1e3, dtype=np.float64, orthonormal=False,
                 masks=None):
    """A frame ``(frame, masks)`` made to be hard: real slots with gaps, ranks that vary over the stack and differ between the left and the right
    chain, boundary legs of any rank, four different padded widths, and junk wherever a slot is not real.

    ``legs``: the frame's left and right boundary leg, as in :py:func:`random_t3`: a rank, or the mask of another object's leg, so that the two fit
    slot for slot; ``None`` draws one at random, which may be 1: give ranks where a test needs legs wider than one.

    ``masks``: the frame's masks, a ``UT3FrameMasks``, in place of random ones: for what the other arguments cannot say, such as an edge of rank 0
    inside the frame, or pieces whose ends fit each other. :py:func:`random_masks` draws the four arrays, with the ranks given. The stack, the
    widths and the legs are then those of the masks.

    The cores are standard normal: the frame is **not** orthonormal, which is the ordinary input of a function that does not ask for one.
    ``orthonormal=True`` gives an orthonormal frame, for a function whose signature asks for it; the masks are then drawn until the ranks allow it."""
    d = len(shape)
    N = max(shape) + int(rng.integers(2)) if N is None else N
    drawn, again = None, True                                           # the masks so far, and the stack elements that are drawn again
    while masks is None:
        left_ranks, right_ranks = rng.integers(1, rL, (d + 1,) + stack), rng.integers(1, rR, (d + 1,) + stack)
        left_ranks[0], right_ranks[-1] = _leg_rank(legs[0], left_ranks[0]), _leg_rank(legs[1], right_ranks[-1])
        fresh = (random_masks(rng, d, stack, nD), random_masks(rng, d, stack, nU),
                 _with_legs(random_masks(rng, d + 1, stack, rL, left_ranks), (legs[0], None)),
                 _with_legs(random_masks(rng, d + 1, stack, rR, right_ranks), (None, legs[1])))
        drawn = fresh if drawn is None else tuple(np.where(np.asarray(again)[..., None], new, old) for new, old in zip(fresh, drawn))
        D, U, L, R = (m.sum(axis=-1) for m in drawn)
        again = ~(np.all(U <= L[:-1] * R[1:], axis=0) & np.all(L[1:] <= L[:-1] * D, axis=0) & np.all(R[:-1] <= D * R[1:], axis=0))
        if not orthonormal or not again.any():                          # for an orthonormal frame, every element has ranks that allow one
            masks = ut3.UT3FrameMasks(*drawn)
    frame = ut3.UT3FrameSupercores(*(_drawn(rng, real, junk, dtype) for real in frame_real_slots(shape, N, masks)), tuple(shape))
    return (orthonormal_frame(frame, masks) if orthonormal else frame), masks


def orthonormal_frame(frame, masks):
    """``frame`` with its real blocks replaced by orthonormal ones; the padding stays as it is. ``D_i`` has orthonormal rows, ``U_i`` is orthonormal
    over its two bonds, ``L_i`` is left-orthogonal and ``R_i`` right-orthogonal. ``ValueError`` if the ranks do not allow it."""
    cores = [S.copy() for S in frame.supercores]
    for c in np.ndindex(*frame.stack_shape):
        mD, mU, mL, mR = (m[(slice(None),) + c] for m in masks.data)
        for i, (D_i, U_i, L_i, R_i) in enumerate(zip(*frame_blocks(frame, masks, c))):
            cores[0][(i,) + c][mD[i], :frame.shape[i]] = _orthonormal(D_i, 0)
            cores[1][(i,) + c][np.ix_(mL[i], mU[i], mR[i + 1])] = _orthonormal(U_i, 1)
            cores[2][(i,) + c][np.ix_(mL[i], mD[i], mL[i + 1])] = _orthonormal(L_i, 2)
            cores[3][(i,) + c][np.ix_(mR[i], mD[i], mR[i + 1])] = _orthonormal(R_i, 0)
    return ut3.UT3FrameSupercores(*cores, frame.shape)


def random_tangent(rng, frame, masks, K=(), junk=1e3, cls=ut3.UT3TangentSupercores):
    """A tangent vector at ``frame``, or a stack ``K`` of them, with standard normal coordinates and junk wherever a slot is not real. The coordinates
    have no other property: they are not gauged.

    ``cls``: ``ut3.UT3CotangentSupercores`` gives covectors. ``ut3.UT3BasePointSupercores``, with ``K = ()``, gives a point whose centers are any
    numbers: they do not describe one tensor, which is the ordinary input of a function that does not ask for a consistent point."""
    dtype = frame.supercores[0].dtype
    return cls(frame, tuple(_drawn(rng, real, junk, dtype) for real in coordinate_real_slots(frame.shape, frame.N, masks, K)))


def chain_of_vectors(rng, sizes, kind='tangent', junk=1e3):
    """``(x, masks, v, v_masks)``: a vector ``v``, or two of them, a stack ``C = (2,)``, and the T3s of ``sizes[k] * v``, a stack ``K + C`` with
    ``K = (len(sizes),)``. The dense tensor of ``v`` is that of :py:func:`dense_tangent`; that of ``x`` at place ``(k, c)`` is ``sizes[k]`` times it.

    With the Tucker cores ``[D; V]`` the TT cores of ``x`` are ``[[L, H], [0, R]]`` on the slots of ``D`` and ``[[0, U], [0, 0]]`` on those of ``V``, so
    blocks of size 1 stand beside blocks ``V`` and ``H`` of size ``sizes[k]``. ``kind`` is ``'tangent'``, a vector at an orthonormal frame, or
    ``'pushforward'``, the derivative of a T3 of cores ``B, G`` as they move along ``V, H``: its ``D`` is ``B``, and its ``U``, ``L`` and ``R`` are ``G``.
    In the second element of ``C`` the vector moves neither the first nor the last pair of cores, so there whole blocks of the chain are zero."""
    if kind == 'tangent':
        frame, v_masks = random_frame(rng, stack=(2,), legs=(2, 3), junk=junk, orthonormal=True)
    else:
        p, m = random_t3(rng, stack=(2,), junk=junk)
        frame = ut3.UT3FrameSupercores(p.tucker_supercore, p.tt_supercore, p.tt_supercore, p.tt_supercore, p.shape)
        v_masks = ut3.UT3FrameMasks(m.tucker_edge_mask, m.tucker_edge_mask, m.tt_edge_mask, m.tt_edge_mask)
    v = random_tangent(rng, frame, v_masks, junk=junk)
    for A in v.coordinates:
        A[[0, -1], 1] = 0.0
    K = (len(sizes),)
    D, U, L, R = (_over_K(A, K) for A in frame.supercores)
    V, H = (_over_K(A, K) * np.reshape(sizes, K + (1,) * (A.ndim - 1)) for A in v.coordinates)
    mD, mU, mL, mR = (_over_K(m, K) for m in v_masks.data)
    nD, nU, rL, rR = (m.shape[-1] for m in (mD, mU, mL, mR))
    G = np.zeros(D.shape[:-2] + (rL + rR, nD + nU, rL + rR))
    G[..., :rL, :nD, :rL], G[..., :rL, :nD, rL:], G[..., rL:, :nD, rL:], G[..., :rL, nD:, rL:] = L, H, R, U
    mr = np.concatenate([mL, mR], axis=-1)
    mr[0, ..., rL:], mr[-1, ..., :rL] = False, False                            # the legs of the vector: L's on the left, R's on the right
    masks, B = ut3.UT3Masks(np.concatenate([mD, mU], axis=-1), mr), np.concatenate([D, V], axis=-2)
    B, G = (np.where(real, A, junk * rng.standard_normal(A.shape)) for A, real in zip((B, G), real_slots(frame.shape, frame.N, masks)))
    return ut3.UT3Supercores(B, G, frame.shape), masks, v, v_masks


# --------------------------------------------------------------------------------------------------
# The comparison of numbers
# --------------------------------------------------------------------------------------------------
def assert_close(actual, expected, rtol=None, scale=None):
    """``actual`` and ``expected`` have one shape, and differ entry by entry by at most ``rtol * scale``.

    - ``scale``: the size of the numbers compared, by default the largest ``|expected|``. Give it when the expected value is zero: a number is small
      only compared with something (a residual with the tensor it is the residual of).
    - ``rtol``: by default 1e-9, or 1e-4 if either side is in single precision. Another value needs its reason beside it: a difference quotient, a
      step that loses digits.

    Shapes are compared exactly, so that an expected number is never broadcast against an array by accident."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError('shapes differ: actual %s, expected %s' % (actual.shape, expected.shape))
    if actual.size == 0:
        return
    if rtol is None:
        rtol = max(RTOL.get(a.dtype.name, RTOL['float64']) for a in (actual, expected))
    if scale is None:
        scale = np.abs(expected).max()
        if scale == 0.0:
            raise AssertionError('the expected value is zero: give scale=, the size of what it is small compared with')
    error = np.abs(actual - expected)
    if not error.max() <= rtol * scale:                                # also fails on nan
        worst = np.unravel_index(np.argmax(np.where(np.isnan(error), np.inf, error)), error.shape)
        raise AssertionError('not close: the largest difference is %.3g at %s (actual %.6g, expected %.6g); allowed %.3g = rtol %.1g * scale %.3g'
                             % (error[worst], worst, actual[worst], expected[worst], rtol * scale, rtol, scale))
