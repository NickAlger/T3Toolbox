# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Structural operations on uniform supercore data.

``ut3_squash_tails``/``ut3_reverse``/``ut3_segment``/``ut3_concatenate``, stack/unstack + leaf structure. A function that takes
``cores = (tucker_supercore, tt_supercore, shape)`` knows no masks: every slot of the Tucker and TT edges is real, and mode ``i`` has the
size ``shape[i]``, at most the width ``N``. What is shaped like the cores, a direction or a gradient, is such a triple too. Where the masks change too, the other half is the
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
    'ut3_pushforward_on_point_legs',
    'ut3_pushforward_boundaries',
    'ut3_reverse',
    'ut3_segment',
    'ut3_concatenate',
    'ut3_widened',
    'ut3_narrowed',
    'ut3_unstack',
    'ut3_stack',
    'ut3_leaf_structure',
]


def ut3_leaf_structure(
        d: int,  # the number of modes
) -> Tuple[Union[None, Tuple[None, ...]], ...]:  # the leaf-structure template for stacking.apply_func_to_leaf_subtrees
    """Template marking one uniform-T3 ``.data`` leaf for the tree machinery in ``stacking.py``.

    The leaf is ``(tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask))``. The ``shape``
    int tuple has ``d`` int leaves, so the template must encode its length: a bare ``None`` there
    fails to match (an int tuple is a ``Sequence``, unlike the ndarray leaves, so the walker would
    recurse into it)."""
    return (None, None, (None,) * d, (None, None))


def ut3_squash_tails(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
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
    >>> tk, tt, shape, masks = ut3_constructors.ut3_corewise_randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
    >>> cores = ut3_operations.ut3_squash_tails(ut3_masking.ut3_apply_masks((tk, tt, shape), masks))
    >>> masks = ut3_masking.ut3_squash_tails_masks(masks)
    >>> print(masks[1][[0, -1]].astype(int).tolist())                                 # the end masks: slot 0 of each leg
    [[1, 0, 0], [1, 0, 0]]
    """
    s = match_types(ut3_squash_tails, locals())
    tk, tt, shape = cores
    every_slot = np.ones(s['C'] + tt.shape[-1:], dtype=bool)
    b_L_Cr = ut3_masking.ut3_boundary_vector(left_boundary, every_slot, 'left', tt)      # these check the lengths
    b_R_Cr = ut3_masking.ut3_boundary_vector(right_boundary, every_slot, 'right', tt)
    return tk, tt_squash_tails(tt, b_L_Cr, b_R_Cr), shape


def ut3_corewise_add(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
]:  # cores + directions
    """The uniform T3 whose supercores are the given ones plus the directions: the corewise sum, the retraction of the
    core space. A stack ``K`` in front of the T3's own gives ``K`` sums: the supercores lead with the site axis, so
    they get ``len(K)`` size-1 axes after it rather than numpy's leading broadcast. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_corewise_add_masks`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> B, G = np.random.randn(3, 4, 6), np.random.randn(3, 5, 4, 5)
    >>> dB, dG = np.random.randn(3, 2, 4, 6), np.random.randn(3, 2, 5, 4, 5)       # K = (2,)
    >>> shape = (4, 5, 6)
    >>> tk, tt, _ = ut3_operations.ut3_corewise_add((B, G, shape), (dB, dG, shape))
    >>> print(tt.shape, np.allclose(tt[:, 1], G + dG[:, 1]))
    (3, 2, 5, 4, 5) True
    """
    s = match_types(ut3_corewise_add, locals())
    B, G = (a.reshape(a.shape[:1] + (1,) * len(s['K']) + a.shape[1:]) for a in cores[:2])     # (d,)+C+... -> (d,)+(1,)*|K|+C+...
    return B + directions[0], G + directions[1], cores[2]


def ut3_pushforward(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # of x's padded shapes
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if x')
]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mq[0] = mr[0]⊕False and mq[d] = False⊕mr[d]
    """The derivative of the uniform T3 ``x`` along core directions, as a uniform T3 of doubled ranks.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_pushforward`. Every site is the full block core
    ``[[G, dG], [0, G]]``, the end sites included, as in :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_to_ut3`: the left leg
    is in the first block and the right leg in the second. Closing vectors ``a``, ``b`` of ``x`` become ``(a, 0)`` and
    ``(0, b)`` (:py:func:`ut3_pushforward_boundaries`); :py:func:`ut3_pushforward_on_point_legs` has ``x``'s own legs, slot for slot. The
    padding of ``x`` and of the directions is don't-care, as everywhere on this layer.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.t3_operations as t3_operations
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> x, y = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)) for _ in range(2))
    >>> ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x), ut3.UniformTuckerTensorTrain.from_t3(y)
    >>> tk, tt, shape, masks = ut3_operations.ut3_pushforward(ux.data, uy.data[:2])
    >>> J = ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(*masks))
    >>> print(J.tt_ranks.tolist())
    [1, 4, 6, 1]
    >>> ragged = t3.TuckerTensorTrain(*t3_operations.t3_pushforward(x.data, y.data))
    >>> bool(np.allclose(J.to_dense(), ragged.to_dense()))
    True
    """
    s = match_types(ut3_pushforward, locals())
    B, G, shape, (tkm, ttm) = x
    dB, dG = directions
    xnp, _, _ = get_backend(True, tree_contains_jax((B, G, dB, dG)))
    S, n_K = s['K'] + s['C'], len(s['K'])
    over_K = lambda a: a.reshape(a.shape[:1] + (1,) * n_K + a.shape[1:])     # (L,)+C+... -> (L,)+(1,)*|K|+C+...
    tucker, tt = _jet_cores(over_K(B), over_K(G), dB, dG, xnp)
    m_tk = np.broadcast_to(over_K(tkm), tkm.shape[:1] + S + tkm.shape[-1:])
    m_tt = np.broadcast_to(over_K(ttm), ttm.shape[:1] + S + ttm.shape[-1:])
    first, second = m_tt.copy(), m_tt.copy()
    second[0], first[-1] = False, False                      # the left leg is in the first block, the right leg in the second
    return tucker, tt, shape, (np.concatenate([m_tk, m_tk], axis=-1), np.concatenate([first, second], axis=-1))


def ut3_pushforward_on_point_legs(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # of x's padded shapes
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if x')
]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mr[i]⊕False at the two ends: x's legs, then slots that are not real
    """:py:func:`ut3_pushforward` on the boundary legs of ``x``: slot ``k`` of a leg is slot ``k`` of ``x``'s leg. For whatever meets the legs
    slot by slot, a projection or a comparison with ``x`` with open legs. The slots past ``x``'s width are not real.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> x, y = (ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 2))) for _ in range(2))
    >>> for f in (ut3_operations.ut3_pushforward, ut3_operations.ut3_pushforward_on_point_legs):
    ...     print(f(x.data, y.data[:2])[3][1][[0, -1]].astype(int).tolist())             # the end masks
    [[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]]
    [[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
    """
    match_types(ut3_pushforward_on_point_legs, locals())
    return _on_point_legs(ut3_pushforward(x, directions), x[1].shape[-1])


def ut3_pushforward_boundaries(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # of x's padded shapes

        left_boundary:   Union[Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+(q,)')],  # (a, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+(q,)')],  # (0, b)
]:  # q = r+r
    """The closing vectors of :py:func:`ut3_pushforward`'s chain, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of ``x``: closed
    with them, the chain is the derivative of the tensor of ``x`` closed with ``a``, ``b``.

    ``'ones'`` is ones on the leg's real slots, as everywhere (:doc:`/boundary_legs`). Of the directions only the stack ``K`` is read: the
    vectors have the chain's stack, ``K + C``. They are zero at slots that are not real.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> x, y = (ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 2))) for _ in range(2))
    >>> left, right = ut3_operations.ut3_pushforward_boundaries(x.data, y.data[:2], right_boundary=np.array([5.0, 6.0, 0.0]))
    >>> print(left.tolist(), right.tolist())
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0] [0.0, 0.0, 0.0, 5.0, 6.0, 0.0]
    """
    s = match_types(ut3_pushforward_boundaries, locals())
    end_masks = x[3][1]
    return _two_block_boundaries(left_boundary, right_boundary, end_masks[0], end_masks[-1], s['K'], x[1])


def _on_point_legs(
        chain: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+S+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+S+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the left leg in the first block, the right leg in the second
        width: int,  # of the first block
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(r, n, r)', real='(mq[i], mn[i], mq[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+S+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+S+(r,)', value='mq')],
        ],
        Spec(name='masks')
    ],
]:  # mq = mr, but mq[0] and mq[d] are the leg's block of mr[0] and mr[d], followed by False
    """A two-block chain with each leg restricted to its block, and that block at slots ``0, 1, ...``: a fixed linear map on each
    leg, which reads no mask. The real slots of a block keep their places in it."""
    match_types(_on_point_legs, locals())
    tk, tt, shape, (tkm, ttm) = chain
    xnp, _, _ = get_backend(True, tree_contains_jax(tt))
    r, none = tt.shape[-1], ((0, 0),)
    first = xnp.pad(tt[:1, ..., :width, :, :], none * (tt.ndim - 3) + ((0, r - width), (0, 0), (0, 0)))
    tt = xnp.concatenate([first, tt[1:]], axis=0)
    last = xnp.pad(tt[-1:, ..., width:], none * (tt.ndim - 1) + ((0, width),))                     # d = 1: the core just changed
    tt = xnp.concatenate([tt[:-1], last], axis=0)
    left  = np.pad(ttm[:1, ..., :width],  none * (ttm.ndim - 1) + ((0, r - width),))
    right = np.pad(ttm[-1:, ..., width:], none * (ttm.ndim - 1) + ((0, width),))
    ttm = np.concatenate([left, ttm[1:-1], right], axis=0)
    return tk, tt, shape, (tkm, ttm)


def _two_block_boundaries(
        left_boundary:   Union[Literal['ones'], Annotated[NDArray, Spec(shape='(a,) | C+(a,)')]],
        right_boundary:  Union[Literal['ones'], Annotated[NDArray, Spec(shape='(b,) | C+(b,)')]],
        left_mask:       Annotated[NDArray, Spec(tags='HOST bool', shape='C+(a,)')],  # the point's end masks
        right_mask:      Annotated[NDArray, Spec(tags='HOST bool', shape='C+(b,)')],
        K:               Annotated[Sequence[int], Spec(value='K')],                    # the stack of vectors at one point
        like:            NDArray,                                                     # its dtype; numpy or jax
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+(q,)')],
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+(q,)')],
]:  # q = a+b
    """The closing vectors ``(left, 0)`` and ``(0, right)`` of a chain whose left leg is in the first block and right leg in the second."""
    left = ut3_masking.ut3_boundary_vector(left_boundary, left_mask, 'left', like)                 # these check the lengths
    right = ut3_masking.ut3_boundary_vector(right_boundary, right_mask, 'right', like)
    xnp, _, _ = get_backend(False, tree_contains_jax((like, left, right)))
    left, right = (xnp.broadcast_to(xnp.asarray(v), tuple(K) + v.shape) for v in (left, right))
    return (xnp.concatenate([left, xnp.zeros_like(right)], axis=-1),
            xnp.concatenate([xnp.zeros_like(left), right], axis=-1))


def ut3_widened(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
        n:  Optional[int] = None,  # the Tucker width of the result, at least the present one (None: the present one)
        r:  Optional[int] = None,  # the TT width of the result,     at least the present one (None: the present one)
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
]:  # m = n, q = r, the widths that are asked for
    """The same tensor with zero slots appended to every Tucker and TT edge, up to the widths ``(n, r)``; the mode sizes do not change. A boundary leg is as wide
    as the bonds, so it widens with them, and the entries that a closing vector has at its new slots do not matter.
    The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks`."""
    match_types(ut3_widened, locals())
    tk, tt, shape = cores
    n0, r0 = tk.shape[-2], tt.shape[-1]
    n, r = ut3_masking._wider('ut3_widened', n, r, n0, r0)
    if (n, r) == (n0, r0):
        return cores
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    zero = ((0, 0),)
    return (xnp.pad(tk, zero * (tk.ndim - 2) + ((0, n - n0), (0, 0))),
            xnp.pad(tt, zero * (tt.ndim - 3) + ((0, r - r0), (0, n - n0), (0, r - r0))),
            shape)


def ut3_narrowed(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        n:  Optional[int] = None,  # the padded Tucker width of the result, at most the present one (None: the present one)
        r:  Optional[int] = None,  # the padded TT width of the result,     at most the present one (None: the present one)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if data, minimal ranks if data, prefix masks if data, orthogonal(tt[0]) if data, orthogonal(tt[d-1]) if data')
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
    >>> x = ut3_conversions.t3_to_ut3(t3_constructors.t3_corewise_randn((6, 7, 5), (4, 5, 3), (1, 4, 3, 1)))
    >>> y, _, _ = ut3_svd.ut3svd(x, max_tucker_ranks=2, max_tt_ranks=2)
    >>> print(y[0].shape, y[1].shape)                           # the widths of x
    (3, 5, 7) (3, 4, 5, 4)
    >>> z = ut3_operations.ut3_narrowed(y, n=2, r=2)
    >>> print(z[0].shape, z[1].shape)
    (3, 2, 7) (3, 2, 2, 2)
    >>> dense_y, dense_z = (ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(t[:3], t[3])) for t in (y, z))
    >>> bool(np.allclose(dense_z, dense_y))
    True
    >>> ut3_operations.ut3_narrowed(y, r=1)
    Traceback (most recent call last):
        ...
    ValueError: ut3_narrowed: TT edge 1 has 1 real slot(s) past the width 1; dropping them would change the tensor (t3svd lowers ranks, and moves the real slots to the front, but for a boundary leg's)
    """
    match_types(ut3_narrowed, locals())
    tk, tt, shape, (tkm, ttm) = data
    n0, r0 = tk.shape[-2], tt.shape[-1]
    n, r = n0 if n is None else n, r0 if r is None else r
    if not (0 <= n <= n0 and 0 <= r <= r0):
        raise ValueError('ut3_narrowed: the widths (n=%d, r=%d) must be between 0 and the present ones (n=%d, r=%d)'
                         % (n, r, n0, r0))
    for name, mask, width in (('Tucker', tkm, n), ('TT', ttm, r)):
        lost = mask[..., width:].sum(axis=tuple(range(1, mask.ndim)))    # per edge, over the stack
        if np.any(lost):
            ii = int(np.argmax(lost > 0))
            raise ValueError('ut3_narrowed: %s edge %d has %d real slot(s) past the width %d; dropping them would change the '
                             'tensor (t3svd lowers ranks, and moves the real slots to the front, but for a boundary leg\'s)'
                             % (name, ii, lost[ii], width))
    return tk[..., :n, :], tt[..., :r, :n, :r], shape, (tkm[..., :n], ttm[..., :r])


def ut3_segment(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(e,)+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(e,)+C+(r, n, r)')],
        Annotated[Tuple[int, ...], Spec(name='shape',            len='e')],
    ],
    Spec(properties='orthogonal(tt[0]) if cores')
]:  # e = stop - start; shape[i] = N[start+i]; left-orthogonal if cores is
    """The piece of a uniform T3 at the sites ``start, ..., stop - 1``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_segment`. A piece with no site raises ``ValueError``.

    The supercores and ``shape`` are sliced over the sites; the cut bonds become the piece's boundary legs. Inverse of :py:func:`ut3_concatenate`.
    The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_segment_masks`.
    """
    s = match_types(ut3_segment, locals())
    tk, tt, shape = cores
    sites = ut3_masking._segment_sites(s['d'], start, stop)
    return tuple(a[sites.start:sites.stop] for a in (tk, tt, tuple(shape)))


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
        xx: Sequence[Tuple[NDArray, NDArray, Tuple[int, ...]]],  # the pieces' (tucker_supercore, tt_supercore, shape), in order, with one
                                                                 #   stack and one N, n, r
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
]:  # the joined chain; shape: the pieces' shapes joined
    """Join uniform T3 pieces end to end: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_concatenate` (inverse of :py:func:`ut3_segment`).

    Every slot is real here, so the legs that meet at a seam have one width; pieces of different widths or stacks raise
    ``ValueError``. Pieces with masks are brought to one width first (:py:func:`ut3_widened`,
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_widened_masks`); that their real slots fit at the seams is checked where the
    masks are joined, :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_concatenate_masks`.
    """
    if len(xx) < 1:
        raise ValueError('ut3_concatenate needs at least one piece; got none')
    stacks = {match_types('ut3_concatenate', **{'xx[%d]' % k: (x, UNIFORM_T3_CORES)})['C'] for k, x in enumerate(xx)}
    if len(stacks) > 1:
        raise ValueError('ut3_concatenate: the pieces have different stack shapes %s' % sorted(stacks))
    widths = {(tk.shape[-1], tk.shape[-2], tt.shape[-1]) for tk, tt, _ in xx}
    if len(widths) > 1:
        raise ValueError('ut3_concatenate: the pieces have different widths (N, n, r): %s. ut3_widened brings n and r to one width'
                         % sorted(widths))
    xnp, _, _ = get_backend(True, tree_contains_jax(xx))
    tks, tts, shapes = zip(*xx)
    return xnp.concatenate(tks, axis=0), xnp.concatenate(tts, axis=0), sum(map(tuple, shapes), ())


def ut3_reverse(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(M[0],...,M[d-1])')],
]:  # M[i] = N[d-1-i]; left-orthogonal if cores is right-orthogonal, and conversely
    """Reverse the mode order: the sites in the other order, each TT core with its two bonds exchanged.
    The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_reverse_masks`."""
    match_types(ut3_reverse, locals())
    tk, tt, shape = cores
    return tk[::-1], tt_reverse(tt), tuple(shape)[::-1]


def ut3_unstack(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        ],
):  # -> nested tuple (shaped like C) of unstacked (tucker_supercore, tt_supercore, shape) triples
    """Unstack a uniform Tucker tensor train into an array-like tree of unstacked ones.

    The stack lives at axes ``1 .. len(stack_shape)`` (axis 0 is the mode index ``d``). Every element has the whole ``shape``.
    The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_unstack_masks`.
    """
    s = match_types(ut3_unstack, locals())
    tk, tt, shape = cores
    tree = stacking.unstack((tk, tt), axes=tuple(range(1, 1 + len(s['C']))))
    return stacking.apply_func_to_leaf_subtrees(tree, lambda arrays: (*arrays, shape), (None, None))


def ut3_stack(
        xx,  # nested tuple (shaped like C) of unstacked (tucker_supercore, tt_supercore, shape) triples, of one shape and one N, n, r
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
]:
    """Stack an array-like tree of uniform Tucker tensor trains into one, on the axes after the mode index.

    A stack has one ``shape``: ``ValueError`` where the elements' differ. Inverse of :py:func:`ut3_unstack`. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_stack_masks`.
    """
    shapes = set()

    def arrays(node):                                        # the tree without the shapes, which are collected
        if is_ndarray(node[0]):
            shapes.add(tuple(node[2]))
            return tuple(node[:2])
        return tuple(arrays(child) for child in node)
    tree = arrays(xx)
    if len(shapes) > 1:
        raise ValueError('ut3_stack: a stack has one shape: the mode sizes N of its elements must be the same; got %s' % sorted(shapes))
    return (*stacking.stack(tree, tuple(range(1, 1 + tree_depth_of_tree_over_leaf(tree)))), *shapes)


def tree_depth_of_tree_over_leaf(
        flat_tree,  # tree whose leaves are flat tuples of arrays, such as (tucker_supercore, tt_supercore)
) -> int:           # number of stacking levels (tree nesting depth above the leaf tuple)
    """Number of stack levels in a tree of such leaves = total nesting depth minus the 1 leaf level."""
    return stacking.tree_depth(flat_tree) - 1
