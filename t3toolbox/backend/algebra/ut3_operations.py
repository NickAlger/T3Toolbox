# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Structural operations on uniform supercore data.

``ut3_squash_tails``/``ut3_reverse``/``ut3_segment``/``ut3_concatenate``, stack/unstack. A function that takes
``cores = (tucker_supercore, tt_supercore)`` knows no masks: every slot of the Tucker and TT edges is real. It returns such a pair. None of them
reads the mode sizes ``shape``, so none takes them: the ``shape`` of a piece is ``shape[start:stop]``, that of a reversal ``shape[::-1]``. Where the masks change too, the other half is the
function of that name with ``_masks`` in :py:mod:`~t3toolbox.backend.algebra.ut3_masking`. The per-mode objects of the uniform layer
(packing, unpacking, the form reader) are :py:mod:`~t3toolbox.backend.sampling.packing`'s.

``tree_depth_of_tree_over_leaf`` is internal to the library.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.tt_operations import tt_reverse, tt_squash_tails
from t3toolbox.backend.algebra.t3_operations import _jet_cores
from t3toolbox.backend.algebra.algebra_types import UNIFORM_T3_CORES
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ut3_squash_tails',
    'ut3_corewise_add',
    'ut3_pushforward',
    'ut3_pushforward_boundaries',
    'ut3_fixed_environment',
    'ut3_reverse',
    'ut3_segment',
    'ut3_concatenate',
    'ut3_widened',
    'ut3_resized',
    'ut3_narrowed',
    'ut3_unstack',
    'ut3_stack',
]


def ut3_squash_tails(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
]:  # a closed end is zero but in slot 0 of its leg
    """Contract the boundary vectors into the end TT cores: what was a leg is then slot 0 of it, and the other slots are zero.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_squash_tails`. A closing vector
    is as wide as the leg, its entry ``k`` closing slot ``k``; an end given ``'open'`` is left as it is. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_squash_tails_masks`.

    **Every slot of a closed leg is summed**, ``'ones'`` being ones on all of them. For a uniform T3 with masks, mask its supercores
    first (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks`): what the padding of the leg held is part of the
    result otherwise, in a slot that is real, where no mask removes it. See :doc:`/boundary_legs`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
    >>> import t3toolbox.backend.algebra.ut3_masking as ut3_masking
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> cores, masks = ut3_constructors.ut3_corewise_randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
    >>> cores = ut3_operations.ut3_squash_tails(ut3_masking.ut3_apply_masks(cores, (4, 5, 6), masks))
    >>> masks = ut3_masking.ut3_squash_tails_masks(masks)
    >>> print(masks[1][[0, -1]].astype(int).tolist())                                 # the end masks: slot 0 of each leg
    [[1, 0, 0], [1, 0, 0]]
    """
    s = match_types(ut3_squash_tails, locals())
    tk, tt = cores
    ut3_masking._require_leg_widths('ut3_squash_tails', s['C'], left=(left_boundary, tt.shape[-1]), right=(right_boundary, tt.shape[-1]))
    return tk, tt_squash_tails(tt, left_boundary, right_boundary)


def ut3_corewise_add(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
]:  # cores + directions
    """The uniform T3 whose supercores are the given ones plus the directions: the corewise sum, the retraction of the
    core space. A stack ``K`` in front of the T3's own gives ``K`` sums: the
    supercores lead with the site axis, so they get ``len(K)`` size-1 axes after it rather than numpy's leading broadcast. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_corewise_add_masks`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> B, G = np.random.randn(3, 4, 6), np.random.randn(3, 5, 4, 5)
    >>> dB, dG = np.random.randn(3, 2, 4, 6), np.random.randn(3, 2, 5, 4, 5)       # K = (2,)
    >>> tk, tt = ut3_operations.ut3_corewise_add((B, G), (dB, dG))
    >>> print(tt.shape, np.allclose(tt[:, 1], G + dG[:, 1]))
    (3, 2, 5, 4, 5) True
    """
    s = match_types(ut3_corewise_add, locals())
    B, G = (a.reshape(a.shape[:1] + (1,) * len(s['K']) + a.shape[1:]) for a in cores)     # (d,)+C+... -> (d,)+(1,)*|K|+C+...
    return B + directions[0], G + directions[1]


def ut3_pushforward(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)')],
]:  # q = r+r
    """The derivative of the uniform T3 ``cores`` along core directions, as a uniform T3 of doubled ranks. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_pushforward_masks`.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_pushforward`. Every site is the full block core
    ``[[G, dG], [0, G]]``, the end sites included, as in :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_to_ut3`: every bond has two
    blocks, the legs too. With ``X`` the tensor of the T3 and ``dX`` its derivative, the chain closed with ``(a, a')`` and ``(b', b)`` is
    ``a dX b + a' X b + a X b'``. Closing vectors ``a``, ``b`` of the T3 are thus ``(a, 0)`` and ``(0, b)`` (:py:func:`ut3_pushforward_boundaries`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.ut3_masking as ut3_masking
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> x, y = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)) for _ in range(2))
    >>> (ux, masks), (uy, _) = ut3.from_t3(x), ut3.from_t3(y)
    >>> J = ut3.UT3Supercores(*ut3_operations.ut3_pushforward(ux.supercores, uy.supercores), ux.shape)
    >>> J_masks = ut3.UT3Masks(*ut3_masking.ut3_pushforward_masks(masks.data))
    >>> print(J_masks.tt_ranks.tolist())
    [2, 4, 6, 2]
    >>> moved = lambda s: t3.TuckerTensorTrain(*([a + s * da for a, da in zip(*pair)] for pair in zip(x.data, y.data))).to_dense()
    >>> closed = ut3.to_dense(J, J_masks, *ut3_operations.ut3_pushforward_boundaries(ux.supercores, uy.supercores))
    >>> bool(np.allclose(closed, (moved(1e-4) - moved(-1e-4)) / 2e-4, atol=1e-5))
    True
    """
    s = match_types(ut3_pushforward, locals())
    (B, G), (dB, dG) = cores, directions
    xnp, _, _ = get_backend(True, tree_contains_jax((B, G, dB, dG)))
    over_K = lambda a: a.reshape(a.shape[:1] + (1,) * len(s['K']) + a.shape[1:])     # (d,)+C+... -> (d,)+(1,)*|K|+C+...
    return tuple(_jet_cores(over_K(B), over_K(G), dB, dG, xnp))


def ut3_pushforward_boundaries(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)')],
        ],  # of x's padded shapes

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(r,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(r,) if right_open]+(q,)')],  # (0, b); open: (0, I)
]:  # q = r+r
    """The closing vectors of :py:func:`ut3_pushforward`'s chain, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of ``x``: closed
    with them, the chain is the derivative of the tensor of ``x`` closed with ``a``, ``b``.

    ``'open'`` gives the identity in place of a vector, ``(I, 0)`` or ``(0, I)``: row ``k`` closes the chain where the environment is slot ``k``
    of the leg. It is how the chain is joined to another object on the point's legs, as the matrix between two legs.

    ``'ones'`` is ones on every slot of the leg (:doc:`/boundary_legs`). Of ``x`` and the directions only the TT width and the stacks are
    read: the vectors have the chain's stack, ``K + C``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 2))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> left, right = ut3_operations.ut3_pushforward_boundaries(x.supercores, v.coordinates, right_boundary=np.array([5.0, 6.0, 0.0]))
    >>> print(left.tolist(), right.tolist())
    [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] [0.0, 0.0, 0.0, 5.0, 6.0, 0.0]
    """
    s = match_types(ut3_pushforward_boundaries, locals())
    r = x[1].shape[-1]
    return _two_block_boundaries(left_boundary, right_boundary, r, r, s['K'], s['C'], x[1], 'ut3_pushforward_boundaries')


def ut3_fixed_environment(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(r, n, r)')],
        ],  # two blocks on every bond
        width: int,  # of the first block
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(r, n, r)')],
]:
    """The uniform T3 of a tangent, or of a pushforward, with the environment held fixed: ``[I, 0]`` is contracted into its left leg and
    ``[0; I]`` into its right leg, which leaves the boundary legs of the point. The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_fixed_environment_masks`.

    The result is the derivative ``dX`` with open legs. Slot ``k`` of each leg is the point's slot ``k``, so it can be added to the point, and
    what closes the point closes it, with anything appended to a vector: the widths stay. The ragged twin is :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_fixed_environment`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra import ut3_masking, ut3_operations
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 1))
    >>> chain, chain_masks = ut3.pushforward(x, ut3.COREWISE.randn(x, masks), masks)
    >>> chain_masks.tt_edge_mask[[0, -1]].astype(int).tolist()
    [[1, 1, 0, 1, 1, 0], [1, 0, 0, 1, 0, 0]]
    >>> cores = ut3_operations.ut3_fixed_environment(chain.supercores, x.r)
    >>> ut3_masking.ut3_fixed_environment_masks(chain_masks.data, x.r)[1][[0, -1]].astype(int).tolist()
    [[1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]
    """
    match_types(ut3_fixed_environment, locals())
    tk, tt = cores
    xnp, _, _ = get_backend(True, tree_contains_jax(tt))
    r, none = tt.shape[-1], ((0, 0),)
    first = xnp.pad(tt[:1, ..., :width, :, :], none * (tt.ndim - 3) + ((0, r - width), (0, 0), (0, 0)))
    tt = xnp.concatenate([first, tt[1:]], axis=0)
    last = xnp.pad(tt[-1:, ..., width:], none * (tt.ndim - 1) + ((0, width),))                     # d = 1: the core just changed
    return tk, xnp.concatenate([tt[:-1], last], axis=0)


def _two_block_boundaries(
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(a,) | C+(a,)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(b,) | C+(b,)')]],
        width_left:      int,                                          # a, the width of the point's left leg
        width_right:     int,                                          # b, and of its right one
        K:               Annotated[Tuple[int, ...], Spec(value='K')],  # the stack of vectors at one point
        C:               Annotated[Tuple[int, ...], Spec(value='C')],  # and of points
        like:            NDArray,                                      # its dtype; numpy or jax
        who:             str,                                          # the caller named in an error
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(a,) if left_open]+(q,)')],
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(b,) if right_open]+(q,)')],
]:  # q = a+b
    """The closing vectors ``(left, 0)`` and ``(0, right)`` of a two-block chain; for an open leg the identity stands for the vector."""
    ut3_masking._require_leg_widths(who, C, left=(left_boundary, width_left), right=(right_boundary, width_right))
    xnp, _, _ = get_backend(False, tree_contains_jax((like, left_boundary, right_boundary)))

    def two_blocks(boundary, width, other, first):
        if isinstance(boundary, str):
            own = xnp.eye(width, dtype=like.dtype) if boundary == 'open' else xnp.ones(width, dtype=like.dtype)
        else:
            own = boundary
        lead = K + C + (own.shape[:1] if isinstance(boundary, str) and boundary == 'open' else ())
        blocks = [xnp.broadcast_to(own, lead + (width,)), xnp.zeros(lead + (other,), dtype=like.dtype)]
        return xnp.concatenate(blocks if first else blocks[::-1], axis=-1)
    return two_blocks(left_boundary, width_left, width_right, True), two_blocks(right_boundary, width_right, width_left, False)


def ut3_widened(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        n:  Optional[int] = None,  # the Tucker width of the result, at least the present one (None: the present one)
        r:  Optional[int] = None,  # the TT width of the result,     at least the present one (None: the present one)
        N:  Optional[int] = None,  # the mode width of the result,   at least the present one (None: the present one)
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, M)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)')],
]:  # m = n, q = r, M = N, the widths that are asked for
    """The same tensor with zero slots appended to every Tucker and TT edge, up to the widths ``(n, r)``, and to every mode, up to ``N``; the mode sizes,
    the T3's ``shape``, do not change. A boundary leg is as wide as the bonds, so it widens with them, and the entries that a closing vector has at its new
    slots do not matter. The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks`."""
    match_types(ut3_widened, locals())
    tk, tt = cores
    n0, r0 = tk.shape[-2], tt.shape[-1]
    n, r, N = ut3_masking._wider('ut3_widened', n=(n, n0), r=(r, r0), N=(N, tk.shape[-1]))
    tk = _widen_modes(tk, N)
    if (n, r) == (n0, r0):
        return tk, tt
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    zero = ((0, 0),)
    return (xnp.pad(tk, zero * (tk.ndim - 2) + ((0, n - n0), (0, 0))),
            xnp.pad(tt, zero * (tt.ndim - 3) + ((0, r - r0), (0, n - n0), (0, r - r0))))


def ut3_resized(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(len='d')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+S')]
        ],  # new; one per mode, S = (), or one per mode and stack element, S = C; at most n
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(len='d+1')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+T')]
        ],  # new; one per bond, T = (), or one per bond and stack element, T = C; at most r
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
        ],
        Spec(properties='prefix masks if masks')
    ],
]:  # mm[i] has tucker_ranks[i] real slots, mq[i] tt_ranks[i]
    """The T3 at other ranks in arrays of the same widths. An edge that grows gets zero slots, the first of its padding, and the tensor stays; one that shrinks
    keeps the first of its real slots, a truncation of the cores as they are. The masks are data, and the ranks may be traced too; those above a width raise
    ``ValueError`` where they are known (:py:func:`ut3_widened` makes room).

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn
    >>> from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
    >>> from t3toolbox.backend.algebra.ut3_operations import ut3_resized, ut3_widened
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_widened_masks
    >>> np.random.seed(0)
    >>> shape = (5, 6, 7)
    >>> x, masks = ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
    >>> y, y_masks = ut3_resized(ut3_widened(x, n=4, r=3), shape, ut3_widened_masks(masks, n=4, r=3), (3, 4, 3), (1, 3, 3, 1))
    >>> print(y_masks[0].sum(axis=-1), y_masks[1].sum(axis=-1))
    [3 4 3] [1 3 3 1]
    >>> print(np.allclose(ut3_to_dense(ut3_apply_masks(y, shape, y_masks), shape), ut3_to_dense(ut3_apply_masks(x, shape, masks), shape)))
    True
    """
    s = match_types(ut3_resized, locals())
    C = s['C']

    def resized(mask, ranks_, name):
        length, width = mask.shape[0], mask.shape[-1]
        mnp = mask_numpy(mask, ranks_)
        k = mnp.asarray(ranks_)
        if k.shape not in ((length,), (length,) + C):
            raise ValueError('ut3_resized: %s has the shape %s; it is one number for each edge, or one for each edge and element of the stack %s' % (name, k.shape, C))
        if not is_traced(k) and (np.any(np.asarray(k) < 0) or np.any(np.asarray(k) > width)):
            raise ValueError('ut3_resized: %s = %s do not fit the padded width %d. Widen first (ut3_widened, or x.widened(n=, r=) and masks.widened(n=, r=)).'
                             % (name, np.asarray(k).tolist(), width))
        position = mnp.argsort(real_slots_first_order(mask), axis=-1)               # of each slot, the real ones first
        return position < k.reshape(k.shape + (1,) * (mask.ndim - k.ndim))

    new_masks = resized(masks[0], tucker_ranks, 'tucker_ranks'), resized(masks[1], tt_ranks, 'tt_ranks')
    return ut3_masking.ut3_apply_masks(ut3_masking.ut3_apply_masks(cores, shape, masks), shape, new_masks), new_masks


def ut3_narrowed(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        n:  Optional[int] = None,  # the padded Tucker width of the result, at most the present one (None: the present one)
        r:  Optional[int] = None,  # the padded TT width of the result,     at most the present one (None: the present one)
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='orthogonal(tt[0]) if cores, orthogonal(tt[d-1]) if cores')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')],
        ],
        Spec(properties='squashed if masks, prefix masks if masks')
    ],
]:  # the same tensor and the same real slots, stored at the padded widths m = n, q = r that are asked for
    """The same uniform T3 at smaller padded widths ``(n, r)``: the trailing slots of every edge are dropped, the boundary legs'
    with the bonds'. The dropped slots must be padding: a real slot past the new width raises ``ValueError``, since
    dropping it would change the tensor. The T3-SVD puts the real slots of every edge first, except the boundary legs', so its
    result can be narrowed to its largest ranks where the legs' slots fit too. The reverse of :py:func:`ut3_widened` and
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
    >>> import t3toolbox.backend.algebra.ut3_masking as ut3_masking
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> import t3toolbox.backend.algebra.ut3_svd as ut3_svd
    >>> np.random.seed(0)
    >>> x, shape, masks = ut3_conversions.t3_to_ut3(t3_constructors.t3_corewise_randn((6, 7, 5), (4, 5, 3), (1, 4, 3, 1)))
    >>> y, y_masks, _, _ = ut3_svd.ut3svd(x, shape, masks, max_tucker_ranks=2, max_tt_ranks=2)
    >>> print(y[0].shape, y[1].shape)                           # the widths of x
    (3, 5, 7) (3, 4, 5, 4)
    >>> z, z_masks = ut3_operations.ut3_narrowed(y, y_masks, n=2, r=2)
    >>> print(z[0].shape, z[1].shape)
    (3, 2, 7) (3, 2, 2, 2)
    >>> dense_y, dense_z = (ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(t, shape, m), shape) for t, m in ((y, y_masks), (z, z_masks)))
    >>> bool(np.allclose(dense_z, dense_y))
    True
    >>> ut3_operations.ut3_narrowed(y, y_masks, r=1)
    Traceback (most recent call last):
        ...
    ValueError: ut3_narrowed: TT edge 1 has 1 real slot(s) past the width 1; dropping them would change the tensor (t3svd lowers ranks, and moves the real slots to the front, but for a boundary leg's)
    """
    match_types(ut3_narrowed, locals())
    (tk, tt), (tkm, ttm) = cores, masks
    n0, r0 = tk.shape[-2], tt.shape[-1]
    n, r = n0 if n is None else n, r0 if r is None else r
    if not (0 <= n <= n0 and 0 <= r <= r0):
        raise ValueError('ut3_narrowed: the widths (n=%d, r=%d) must be between 0 and the present ones (n=%d, r=%d)'
                         % (n, r, n0, r0))
    for name, mask, width in (('Tucker', tkm, n), ('TT', ttm, r)):
        lost = mask[..., width:].sum(axis=tuple(range(1, mask.ndim)))    # per edge, over the stack
        if not is_traced(lost) and np.any(lost):
            ii = int(np.argmax(lost > 0))
            raise ValueError('ut3_narrowed: %s edge %d has %d real slot(s) past the width %d; dropping them would change the '
                             'tensor (t3svd lowers ranks, and moves the real slots to the front, but for a boundary leg\'s)'
                             % (name, ii, lost[ii], width))
    return (tk[..., :n, :], tt[..., :r, :n, :r]), (tkm[..., :n], ttm[..., :r])


def ut3_segment(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
        who:    Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(e,)+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(e,)+C+(r, n, r)')],
    ],
    Spec(properties='orthogonal(tt[0]) if cores, orthogonal(tt[e-1]) if cores is orthogonal(tt[d-1])')
]:  # e = stop - start
    """The piece of a uniform T3 at the sites ``start, ..., stop - 1``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_segment`. A piece with no site raises ``ValueError``.

    The supercores are sliced over the sites; the cut bonds become the piece's boundary legs. Its mode sizes are ``shape[start:stop]``.
    Inverse of :py:func:`ut3_concatenate`. The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks`.
    """
    s = match_types(ut3_segment, locals(), who=who)
    sites = ut3_masking._segment_sites(s['d'], start, stop, who or 'ut3_segment')
    return tuple(a[sites.start:sites.stop] for a in cores)


def _widen_modes(
        tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)')],
        N_new:             int,  # at least N
) -> Annotated[NDArray, Spec(shape='(d,)+C+(n, N_new)')]:
    """A Tucker supercore stored at a larger mode width ``N``. The mode sizes are the T3's ``shape``, which does not change."""
    match_types(_widen_modes, locals())
    more = N_new - tucker_supercore.shape[-1]
    if more == 0:
        return tucker_supercore
    xnp, _, _ = get_backend(True, tree_contains_jax(tucker_supercore))
    return xnp.pad(tucker_supercore, ((0, 0),) * (tucker_supercore.ndim - 1) + ((0, more),))


def ut3_concatenate(
        xx: Sequence[Tuple[NDArray, NDArray]],  # the pieces' (tucker_supercore, tt_supercore), in order, with one stack and one N, n, r
        who: Optional[str] = None,              # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
]:  # the joined chain
    """Join uniform T3 pieces end to end: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_concatenate` (inverse of :py:func:`ut3_segment`).

    The pieces have one stack and are stored at one set of widths ``N``, ``n``, ``r``, or the join is refused, ``ValueError``; :py:func:`ut3_widened` widens
    them first. That the real slots of pieces with masks fit at the seams is checked where the masks are joined,
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks`.
    """
    who = who or 'ut3_concatenate'
    if len(xx) < 1:
        raise ValueError('%s needs at least one piece; got none' % who)
    stacks = {match_types(who, **{'xx[%d]' % k: (x, UNIFORM_T3_CORES)})['C'] for k, x in enumerate(xx)}
    if len(stacks) > 1:
        raise ValueError('%s: the pieces have different stack shapes %s' % (who, sorted(stacks)))
    ut3_masking._require_one_width(who, 'ut3_widened, or x.widened(n=, r=, N=)', n=[tk.shape[-2] for tk, _ in xx], r=[tt.shape[-1] for _, tt in xx],
                                   N=[tk.shape[-1] for tk, _ in xx])
    xnp, _, _ = get_backend(True, tree_contains_jax(xx))
    tks, tts = zip(*xx)
    return xnp.concatenate(tks, axis=0), xnp.concatenate(tts, axis=0)


def ut3_reverse(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    ],
    Spec(properties='orthogonal(tt[d-1]) if cores is orthogonal(tt[0]), orthogonal(tt[0]) if cores is orthogonal(tt[d-1])')
]:
    """Reverse the mode order: the sites in the other order, each TT core with its two bonds exchanged. The mode sizes are then ``shape[::-1]``.
    The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks`."""
    match_types(ut3_reverse, locals())
    tk, tt = cores
    return tk[::-1], tt_reverse(tt)


def ut3_unstack(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
):  # -> nested tuple (shaped like C) of unstacked (tucker_supercore, tt_supercore) pairs
    """Unstack a uniform Tucker tensor train into an array-like tree of unstacked ones.

    The stack lives at axes ``1 .. len(stack_shape)`` (axis 0 is the mode index ``d``). The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_unstack_masks`.
    """
    s = match_types(ut3_unstack, locals())
    return stacking.unstack(tuple(cores), axes=tuple(range(1, 1 + len(s['C']))))


def ut3_stack(
        xx,  # nested tuples or lists of (tucker_supercore, tt_supercore) pairs, with or without a stack, of one N, n, r
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
]:
    """Stack an array-like tree of uniform Tucker tensor trains into one, on the axes after the mode index.

    A stack has one ``shape``, so the elements are to have the same mode sizes, which the caller checks. Inverse of :py:func:`ut3_unstack`. The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_stack_masks`.
    """
    stacking.require_no_empty_branch(xx, 'ut3_stack')
    cores = stacking.stack(xx, tuple(range(1, 1 + tree_depth_of_tree_over_leaf(xx))))
    match_types('ut3_stack', cores=(cores, UNIFORM_T3_CORES))
    return cores


def tree_depth_of_tree_over_leaf(
        flat_tree,  # tree whose leaves are flat tuples of arrays, such as (tucker_supercore, tt_supercore)
) -> int:           # number of stacking levels (tree nesting depth above the leaf tuple)
    """Number of stack levels in a tree of such leaves = total nesting depth minus the 1 leaf level."""
    return stacking.tree_depth(flat_tree) - 1
