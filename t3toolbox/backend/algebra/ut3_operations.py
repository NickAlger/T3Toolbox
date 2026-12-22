# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Structural operations on uniform supercore data, and the uniform weighted-layer core ops.

``ut3_squash_tails``/``ut3_reverse``/``ut3_segment``/``ut3_concatenate``, stack/unstack + leaf structure. The per-mode objects of the uniform layer
(packing, unpacking, the form reader) are :py:mod:`~t3toolbox.backend.sampling.packing`'s.

The weighted layer (uniform twins of the ragged ``t3_*_weights`` ops, same module split):
``ut3_absorb_weights`` / ``ut3_reciprocal_weights`` /
``ut3_sqrt_weights`` / ``ut3_concatenate_weights`` / ``ut3_kronecker_weights``. Note the weighted layer
does **not** use the masking layer: weighting and masking are kept apart, and the shared mechanics they
both need (``prefix_mask``, ``require_concrete_masks``) live in ``common``
(``docs/contributor/weighted_internals.md``). The one masking call in this module is
``ut3_squash_tails``'s mask-on-entry, which is a structural op, not a weighted one.

``tree_depth_of_tree_over_leaf`` is internal to the library.
"""
import numpy as np
from typing import Annotated, Any, Callable, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.tt_operations import tt_reverse, tt_squash_tails
from t3toolbox.backend.algebra.t3_operations import _jet_cores
from t3toolbox.backend.algebra.algebra_types import UNIFORM_T3
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ut3_squash_tails',
    'ut3_corewise_add',
    'ut3_pushforward',
    'ut3_reverse',
    'ut3_segment',
    'ut3_concatenate',
    'ut3_pad_ranks',
    'ut3_unstack',
    'ut3_stack',
    'ut3_leaf_structure',
    'ut3_absorb_weights',
    'ut3_reciprocal_weights',
    'ut3_sqrt_weights',
    'ut3_concatenate_weights',
    'ut3_kronecker_weights',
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


def _first_data_leaf(
        xx,  # a uniform T3's .data, or a nested tree of them
) -> Tuple[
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
]:  # the first leaf, reached without recursing into its int-tuple shape
    # A .data leaf has an ndarray (tucker_supercore) at [0]; a nesting node has a subtree (tuple) there.
    # (get_first_leaf can't be used here: it would drill into `shape`, which is itself a Sequence.)
    while not is_ndarray(xx[0]):
        xx = xx[0]
    return xx


def _real_slots_first(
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
        ends: bool = True,  # the boundary legs too; False: they keep their masks
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthogonal(tt[0]) if data, orthogonal(tt[d-1]) if data, squashed if data, minimal ranks if data')
]:  # mm, mq: as many real slots as mn, mr, the first ones
    """The same T3 with the real slots of every edge moved to the front, in their order: a permutation of each edge's index, so
    the tensor, the ranks and the orthogonality are the input's. For the sweeps that read masks as prefixes."""
    tk, tt, shape, (tkm, ttm) = data
    ttm_moved = ttm if ends else ttm[1:-1]
    if not any(np.any(m[..., 1:] & ~m[..., :-1]) for m in (tkm, ttm_moved)):
        return data
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    first = lambda m: np.argsort(~m, axis=-1, kind='stable')
    order_n, order_r = first(tkm), first(ttm)
    if not ends:
        order_r[[0, -1]] = np.arange(ttm.shape[-1])
    tk = xnp.take_along_axis(tk, order_n[..., :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[:-1][..., :, None, None], axis=-3)
    tt = xnp.take_along_axis(tt, order_n[..., None, :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[1:][..., None, None, :], axis=-1)
    return tk, tt, shape, (np.take_along_axis(tkm, order_n, axis=-1), np.take_along_axis(ttm, order_r, axis=-1))


def ut3_squash_tails(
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
        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='prefix masks if data')
]:  # q[0] = 1 at a closed end, its one real slot slot 0, else r[0]; q[d] likewise
    """Contract the boundary vectors into the end TT cores, so that each closed end has one real slot.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_squash_tails`. A closing vector
    has the leg's real length (the number of real slots of its end mask, which may have gaps) and closes the
    real slots in order. A closed end is left with slot 0 real; an end given ``None`` is left as it is. The
    supercores are masked first, so junk in the padding never reaches the sum. See :doc:`/boundary_legs`.
    """
    match_types(ut3_squash_tails, locals())
    tk, tt, shape, (tkm, ttm) = data
    tk, tt = ut3_masking.ut3_apply_masks(data)
    b_L_Cr = ut3_masking.ut3_boundary_vector(left_boundary, ttm[0], 'left', tt)
    b_R_Cr = ut3_masking.ut3_boundary_vector(right_boundary, ttm[-1], 'right', tt)
    new_tt = tt_squash_tails(tt, b_L_Cr, b_R_Cr)
    # np (host): the one-slot boundary masks are static structure, not supercore data.
    one_slot = np.broadcast_to(prefix_mask(1, tt.shape[-1]), ttm.shape[1:])     # [True, False, ...]
    new_ttm = np.concatenate([(ttm[0] if b_L_Cr is None else one_slot)[None], ttm[1:-1],
                              (ttm[-1] if b_R_Cr is None else one_slot)[None]], axis=0)
    return tk, new_tt, shape, (tkm, new_ttm)


def ut3_corewise_add(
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
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if x, minimal ranks if x, prefix masks if x')
]:  # x + directions, x's masks over K
    """The uniform T3 whose supercores are ``x``'s plus the directions: the corewise sum, the retraction of the
    core space. A stack ``K`` in front of ``x``'s stack gives ``K`` sums: the supercores lead with the site axis, so
    ``x`` gets ``len(K)`` size-1 axes after it rather than numpy's leading broadcast. The padding is don't-care.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_operations as ut3_operations
    >>> np.random.seed(0)
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
    >>> dB, dG = (np.random.randn(*((3, 2) + sc.shape[1:])) for sc in ux.supercores)   # K = (2,)
    >>> tk, tt, shape, (tkm, ttm) = ut3_operations.ut3_corewise_add(ux.data, (dB, dG))
    >>> print(tt.shape, ttm.shape, bool(np.allclose(tt[:, 1], ux.tt_supercore + dG[:, 1])))
    (3, 2, 2, 3, 2) (4, 2, 2) True
    """
    s = match_types(ut3_corewise_add, locals())
    B, G, shape, (tkm, ttm) = x
    dB, dG = directions
    S, n_K = s['K'] + s['C'], len(s['K'])
    over_K = lambda a: a.reshape(a.shape[:1] + (1,) * n_K + a.shape[1:])     # (L,)+C+... -> (L,)+(1,)*|K|+C+...
    masks = tuple(np.broadcast_to(over_K(m), m.shape[:1] + S + m.shape[-1:]) for m in (tkm, ttm))
    return over_K(B) + dB, over_K(G) + dG, shape, masks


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
]:  # q[i] = 2r[i] for 0 < i < d, q[0] = r[0], q[d] = r[d]
    """The derivative of the uniform T3 ``x`` along core directions, as a uniform T3 of doubled ranks.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_pushforward`. Every slice is the full block core; the ends are closed by the masks instead of by slicing: bond 0 keeps the
    top block's real slots and bond ``d`` the right block's, so the result has ``x``'s boundary legs. The padding of
    ``x`` and of the directions is don't-care, as everywhere on this layer.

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
    none = np.zeros_like(m_tt[0])
    new_ttm = np.concatenate([np.concatenate([m_tt[0], none], axis=-1)[None],         # bond 0: the top block row
                              np.concatenate([m_tt[1:-1], m_tt[1:-1]], axis=-1),
                              np.concatenate([none, m_tt[-1]], axis=-1)[None]], axis=0)  # bond d: the right column
    return tucker, tt, shape, (np.concatenate([m_tk, m_tk], axis=-1), new_ttm)


def ut3_pad_ranks(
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
        n:  int,  # target padded Tucker rank (>= the current padded width)
        r:  int,  # target padded TT rank     (>= the current padded width)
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
    """Zero-pad the rank dims of a uniform T3 to ``(n, r)`` -- the storage changes, the represented tensor,
    the ranks and the mask CONTENT do not (the new slots are padding: mask False, value 0). The inverse of
    the pad-shrinking ``ut3svd`` does (which slices to the max rank it kept); ``utv_retract`` uses it to
    return a point at the frame's padded dims, so the optimizers' loop-invariant masks stay valid."""
    match_types(ut3_pad_ranks, locals())
    tk, tt, shape, (tkm, ttm) = data
    n0, r0 = tk.shape[-2], tt.shape[-1]
    if n < n0 or r < r0:
        raise ValueError('ut3_pad_ranks: target dims (n=%d, r=%d) must be >= the current (n=%d, r=%d)' % (n, r, n0, r0))
    if (n, r) == (n0, r0):
        return data
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    zero = ((0, 0),)
    tk = xnp.pad(tk, zero * (tk.ndim - 2) + ((0, n - n0), (0, 0)))
    tt = xnp.pad(tt, zero * (tt.ndim - 3) + ((0, r - r0), (0, n - n0), (0, r - r0)))
    tkm = np.pad(tkm, ((0, 0),) * (tkm.ndim - 1) + ((0, n - n0),))      # host np: masks are static structure
    ttm = np.pad(ttm, ((0, 0),) * (ttm.ndim - 1) + ((0, r - r0),))
    return tk, tt, shape, (tkm, ttm)


def ut3_segment(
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
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(e,)+C+(n, N)',    real='(mm[i], M[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(e,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape', len='e')],  # (M[0], ..., M[e-1])
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(e,)+C+(n,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(e+1,)+C+(r,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='minimal ranks if data, prefix masks if data, orthogonal(tt[0]) if data')
]:  # e = stop - start; M[i] = N[start+i], mm[i] = mn[start+i], mq[i] = mr[start+i]; left-orthogonal if data is
    """The piece of a uniform T3 at the sites ``start, ..., stop - 1``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_segment`. A piece with no site raises ``ValueError``.

    The supercores and the Tucker mask are sliced over the sites, the TT mask over the bonds
    ``start..stop``; the padded widths stay. Inverse of :py:func:`ut3_concatenate`.
    """
    s = match_types(ut3_segment, locals())
    tk, tt, shape, (tkm, ttm) = data
    d = s['d']
    sites = range(d)[slice(start, stop)]
    if len(sites) < 1:
        raise ValueError('a segment has at least one site; got start=%r, stop=%r for d=%d' % (start, stop, d))
    i0, i1 = sites.start, sites.stop
    return tk[i0:i1], tt[i0:i1], tuple(shape[i0:i1]), (tkm[i0:i1], ttm[i0:i1 + 1])


def ut3_concatenate(
        xx: Sequence[
            Tuple[NDArray, NDArray, Sequence[int], Tuple[NDArray, NDArray]]
        ],  # the pieces' .data, in order, with one stack; seam masks equal slot by slot
) -> Tuple[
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
]:  # the joined chain, at the largest padded widths of the pieces
    """Join uniform T3 pieces end to end: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_operations.t3_concatenate` (inverse of :py:func:`ut3_segment`).

    The pieces are zero-padded to common widths ``N``, ``n``, ``r`` (the represented tensors do not change).
    At each seam the right end mask of one piece must equal the left end mask of the next slot by slot,
    since the join contracts slot with slot; equal real counts are not enough when a mask has gaps. A seam
    that does not match, or pieces with different stacks, raise ``ValueError``.
    """
    if len(xx) < 1:
        raise ValueError('ut3_concatenate needs at least one piece; got none')
    stacks = {match_types('ut3_concatenate', **{'xx[%d]' % k: (x, UNIFORM_T3)})['C'] for k, x in enumerate(xx)}
    if len(stacks) > 1:
        raise ValueError('ut3_concatenate: the pieces have different stack shapes %s' % sorted(stacks))
    N = max(x[0].shape[-1] for x in xx)
    n = max(x[0].shape[-2] for x in xx)
    r = max(x[1].shape[-1] for x in xx)
    xnp, _, _ = get_backend(True, tree_contains_jax([x[:2] for x in xx]))
    padded = []
    for x in xx:
        tk, tt, shape, masks = ut3_pad_ranks(x, n, r)
        tk = xnp.pad(tk, ((0, 0),) * (tk.ndim - 1) + ((0, N - tk.shape[-1]),))
        padded.append((tk, tt, shape, masks))
    for i, (x, y) in enumerate(zip(padded[:-1], padded[1:])):
        if not np.array_equal(x[3][1][-1], y[3][1][0]):
            raise ValueError('ut3_concatenate: at seam %d the right end mask of one piece and the left end mask '
                             'of the next differ (%s and %s); they must agree slot by slot'
                             % (i, x[3][1][-1].astype(int).tolist(), y[3][1][0].astype(int).tolist()))
    tk = xnp.concatenate([x[0] for x in padded], axis=0)
    tt = xnp.concatenate([x[1] for x in padded], axis=0)
    shape = sum((tuple(x[2]) for x in padded), ())
    tkm = np.concatenate([x[3][0] for x in padded], axis=0)                 # host np: masks are structure
    ttm = np.concatenate([padded[0][3][1][:1]] + [x[3][1][1:] for x in padded], axis=0)
    return tk, tt, shape, (tkm, ttm)


def ut3_reverse(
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
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, M)',    real='(mm[i], M[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(M[0],...,M[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if data, minimal ranks if data, prefix masks if data')
]:  # m[i] = n[d-1-i], M[i] = N[d-1-i], q[i] = r[d-i]; left-orthogonal if data is right-orthogonal, and conversely
    """Reverse the mode order (supercores, shape, and masks). Operates on the full .data tuple."""
    match_types(ut3_reverse, locals())
    tk, tt, shape, (tkm, ttm) = data
    return tk[::-1], tt_reverse(tt), shape[::-1], (tkm[::-1], ttm[::-1])


def ut3_unstack(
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
):  # -> nested tuple (shaped like C) of unstacked uniform-T3 .data leaves
    """Unstack a uniform Tucker tensor train into an array-like tree of unstacked ones.

    The stack lives at axes ``1 .. len(stack_shape)`` (axis 0 is the mode index ``d``). The supercores
    and the rank masks unstack along it; ``shape`` is shared and replicated onto every leaf (the
    ndarray-only ``(tk, tt, tkm, ttm)`` go through the tree machinery; ``shape`` is woven in after).
    """
    s = match_types(ut3_unstack, locals())
    tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask) = x
    axes = tuple(range(1, 1 + len(s['C'])))

    tree = stacking.unstack((tucker_supercore, tt_supercore, tucker_edge_mask, tt_edge_mask), axes=axes)

    return stacking.apply_func_to_leaf_subtrees(
        tree,
        lambda leaf: (leaf[0], leaf[1], shape, (leaf[2], leaf[3])),
        (None, None, None, None),
    )


def ut3_stack(
        xx,  # nested tuple (shaped like C) of unstacked uniform-T3 .data leaves
) -> Tuple[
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
]:
    """Stack an array-like tree of uniform Tucker tensor trains into one.

    Inverse of :py:func:`ut3_unstack`: stacks the supercores and rank masks onto axes
    ``1 .. num_levels`` (after the mode index), keeping the shared ``shape`` unstacked. Only the four
    ndarray components go through ``stacking.stack``; ``shape`` (a ``Sequence`` the walker would recurse
    into) is read once from the first leaf and re-attached.
    """
    first = _first_data_leaf(xx)        # shape is shared across the stack -> read once (manual drill)
    shape = first[2]
    d = first[0].shape[0]
    shapes = []
    stacking.apply_func_to_leaf_subtrees(xx, lambda leaf: shapes.append(tuple(leaf[2])), ut3_leaf_structure(d))
    if len(set(shapes)) > 1:
        raise ValueError('ut3_stack: a stack has one shape: the mode sizes N of its elements must be the same; got %s'
                         % sorted(set(shapes)))

    # Stack the supercores and the masks via SEPARATE stacking.stack calls. stacking.stack infers ONE
    # backend per call (tree_contains_jax over the whole tree), so a mixed (jax supercore + host mask) call
    # would promote the masks to jax -- breaking the masks-are-host-numpy invariant. The mask-only call has
    # no jax inputs, so the masks stay host numpy; the supercores follow xnp as usual.
    sc_tree   = stacking.apply_func_to_leaf_subtrees(
        xx, lambda leaf: (leaf[0], leaf[1]), ut3_leaf_structure(d))
    mask_tree = stacking.apply_func_to_leaf_subtrees(
        xx, lambda leaf: (leaf[3][0], leaf[3][1]), ut3_leaf_structure(d))

    num_levels = tree_depth_of_tree_over_leaf(sc_tree)
    axes = tuple(range(1, 1 + num_levels))

    tucker_supercore, tt_supercore = stacking.stack(sc_tree, axes)
    tucker_edge_mask, tt_edge_mask = stacking.stack(mask_tree, axes)
    return tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask)


def tree_depth_of_tree_over_leaf(
        flat_tree,  # tree whose leaves are flat tuples (tk, tt, tucker_mask, tt_mask) of arrays
) -> int:           # number of stacking levels (tree nesting depth above the leaf tuple)
    """Number of stack levels in a tree of 4-array leaves = total nesting depth minus the 1 leaf level."""
    return stacking.tree_depth(flat_tree) - 1


def ut3_absorb_weights(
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
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x's
) -> Annotated[
    Tuple[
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
    Spec(properties='squashed if x, minimal ranks if x, prefix masks if x')
]:  # the weighted train: x's shape and masks
    """Contract diagonal edge weights into a uniform Tucker tensor train's supercores (shape-preserving).

    The uniform twin of ``t3_absorb_weights``, with the same side-convention, but vectorized over the
    leading ``(d,)`` instead of looping the cores:

    - **Tucker weights -> the Tucker supercore** (its rank leg ``n``).
    - **TT bond weights leftward**: bond ``r(k+1)`` into core ``k``'s right leg; the leftmost boundary
      bond ``r0`` (which has no left neighbour) goes **rightward** into core ``0``'s left leg instead. So
      each of the ``d+1`` bonds is absorbed exactly once.

    **No entry masking, deliberately -- absorb is garbage-transparent.** It is a *pointwise scale along
    each edge axis*, not a reduction: real slot ``i`` of the output depends only on slot ``i`` of the core
    and slot ``i`` of the weight, so garbage can never mix into a real slot. Garbage padding in gives
    garbage padding out, which the equivalence contract declares don't-care
    (``docs/uniform_equivalence_contract.md``). Do not add a defensive entry-mask: it would be dead work,
    and masking is a separate concern from weighting (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    **The weights' masks equal ``x``'s** (with ``S = ()``, those of every stack element), and a misfit raises
    ``ValueError``. A weight's edges are the tensor's edges. Ragged sees a rank mismatch in the shapes, but uniform
    pads both to the common ``(n, r)``, so only the masks show it: a weight whose mask calls slot ``i`` padding
    carries a canonical zero there, and absorbing it would zero a *real* slot of ``x``.
    """
    match_types(ut3_absorb_weights, locals(),
                    notes={'weights': "The weights' edges are the edges of x, so their padding and masks are the same."})
    xnp, _, _ = get_backend(True, tree_contains_jax((x[:2], weights[:2])))
    tucker_supercore, tt_supercore, shape, masks = x
    tucker_weight_supercore, tt_weight_supercore, _ = weights

    weighted_tucker = xnp.einsum('d...n,d...nN->d...nN', tucker_weight_supercore, tucker_supercore)

    # Bond r(k+1) leftward into core k's right leg -- every core at once (tt weights 1..d).
    weighted_tt = xnp.einsum('d...lnr,d...r->d...lnr', tt_supercore, tt_weight_supercore[1:])
    # The boundary bond r0 has no left neighbour -> rightward into core 0's left leg. Slice-and-rejoin on
    # the d axis (the ut3_scale idiom) keeps the rest untouched; the [:1] slices keep d in the einsum.
    G0 = xnp.einsum('d...lnr,d...l->d...lnr', weighted_tt[:1], tt_weight_supercore[:1])
    weighted_tt = xnp.concatenate([G0, weighted_tt[1:]], axis=0)

    return weighted_tucker, weighted_tt, shape, masks


def _ut3_map_real_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        fn: Callable[[Any, NDArray], NDArray],  # (xnp, w) -> w, applied elementwise to the REAL slots only
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # fn on the real slots; padding forced to a canonical, finite 0
    """Apply ``fn`` to the real slots of both weight supercores, forcing the padding to a finite ``0``.

    The padding is **neutralized to 1 before ``fn`` runs**, then overwritten with ``0`` -- the standard
    double-``where``. Both halves earn their keep: ``fn`` may be undefined (``1/0``) or
    non-differentiable (``sqrt`` at ``0``) at the padding's canonical zero, and a single outer ``where``
    would not save you -- ``nan`` from the dead branch still propagates through the **gradient**. It also
    neutralizes large-finite *garbage* padding, so no separate entry-masking is needed.

    Why the padding must end finite at all: masking downstream works by multiplication, and
    ``0 * inf = nan`` would poison every masked reduction (``docs/uniform_equivalence_contract.md``).
    """
    xnp, _, _ = get_backend(True, tree_contains_jax(weights[:2]))
    tucker_weight_supercore, tt_weight_supercore, (tucker_edge_mask, tt_edge_mask) = weights

    def go(w, m):
        neutral = xnp.where(m, w, 1.0)         # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite
        return xnp.where(m, fn(xnp, neutral), 0.0)   # real slots: fn(w). padding: the canonical finite 0

    return (go(tucker_weight_supercore, tucker_edge_mask),
            go(tt_weight_supercore, tt_edge_mask),
            (tucker_edge_mask, tt_edge_mask))


def ut3_reciprocal_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # 1/w on the real slots; padding a canonical, finite 0; masks unchanged
    """Elementwise ``1/w`` on the real slots (masks unchanged) -- e.g. to form inverse-singular-value
    weights.

    **Not just ``1/w``**, because a canonical weight's padding is zero and ``1/0 = inf``, which then
    poisons every masked reduction downstream (``0 * inf = nan``). That is the headline path, not a corner
    case: the Grasedyck-Kramer metric *is* ``from_ut3svd(x).reciprocal()``. The real slots are left alone
    (see :py:func:`_ut3_map_real_weights` for how the padding is handled).

    **The real slots are deliberately unprotected**: a genuinely zero singular value gives ``inf`` here,
    exactly as in the ragged layer. It is a real weight, not a padding artifact, so it is the caller's to
    avoid -- silently clamping it would hide a rank-deficient point.
    """
    match_types(ut3_reciprocal_weights, locals())
    return _ut3_map_real_weights(weights, lambda xnp, w: 1.0 / w)


def ut3_sqrt_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(name='masks')
    ],
]:  # sqrt(w) on the real slots; padding a canonical, finite 0; masks unchanged
    """Elementwise ``sqrt`` on the real slots (masks unchanged). The padding is neutralized rather than
    square-rooted: ``sqrt`` is fine at the canonical ``0`` but not differentiable there (an ``inf``
    gradient), and garbage padding can be negative (``nan``). See :py:func:`_ut3_map_real_weights`."""
    match_types(ut3_sqrt_weights, locals())
    return _ut3_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))


def ut3_concatenate_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA+nB,)',   real='(mnA[i]⊕mnB[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA+rB,)', real='(mrA[i]⊕mrB[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA+nB,)',   value='mnA⊕mnB')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA+rB,)', value='mrA⊕mrB')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge concatenation of two uniform weights -- the ``+`` / direct-sum combine, where ranks add.
    Uniform twin of ``t3_concatenate_weights``, and the weight-side partner of ``ut3_add`` (which
    concatenates the *object's* rank masks in exactly the same way).

    Both the padded supercores and the masks concatenate on the last axis, so the output's padded width
    is ``nA + nB`` and its real rank is ``rank_A + rank_B``.

    **The output mask can go gappy, and that is correct** (``docs/uniform_masks_vs_ranks.md``): if ``A``'s
    mask has slack (real rank below its padded width), the concatenation leaves a hole between ``A``'s
    real slots and ``B``'s block. The data stays put -- no compaction -- and ``ut3weights_to_t3weights``
    gathers through the holes. Re-canonicalize with the SVD if a prefix form is wanted.

    Neither operand's real slots move, so no masking is needed: the supercores are copied, not reduced,
    and each output slot comes from exactly one input slot (garbage padding stays in the padding).
    """
    match_types(ut3_concatenate_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:2], weights_B[:2])))
    (tkA, ttA, (tkmA, ttmA)), (tkB, ttB, (tkmB, ttmB)) = weights_A, weights_B
    tucker = xnp.concatenate([tkA, tkB], axis=-1)
    tt     = xnp.concatenate([ttA, ttB], axis=-1)
    # np (host): masks are static structure -- concatenation IS the closure of the mask algebra under +.
    masks = (np.concatenate([tkmA, tkmB], axis=-1), np.concatenate([ttmA, ttmB], axis=-1))
    return tucker, tt, masks


def ut3_kronecker_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(nA*nB,)',   real='(mnA[i]⊗mnB[i],)')],
    Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(rA*rB,)', real='(mrA[i]⊗mrB[i],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA*nB,)',   value='mnA⊗mnB')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA*rB,)', value='mrA⊗mrB')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge Kronecker product of two uniform weights -- the Hadamard (``⊙``) combine, where ranks
    multiply. Uniform twin of ``t3_kronecker_weights``.

    **Kronecker the weights, Kronecker the masks -- that is the whole operation.** Treat the mask as just
    another weight that happens to hold 0s and 1s: what we need is
    ``weight_AB * mask_AB == kron(weight_A * mask_A, weight_B * mask_B)``, and it is satisfied by
    ``weight_AB = kron(weight_A, weight_B)`` and ``mask_AB = kron(mask_A, mask_B)``, because elementwise
    multiply **commutes** with the Kronecker product: ``kron(a∘p, b∘q) = kron(a,b) ∘ kron(p,q)`` (the
    mixed-product property, for any vectors -- nothing here is special to booleans). So there is no mask
    cleverness: the same ``kron_last`` runs on both operands.

    Each edge is a **last-axis outer product, then reshape**: ``(wA ⊗ wB)[..., a*nB + b] = wA[..., a] ·
    wB[..., b]`` -- **A-major**, over the PADDED widths, with the shared ``(d,)+stack`` prefix broadcast.
    **This is the one real trap**: not ``np.kron``, which would Kronecker the mode/stack axes too (the
    ragged build hit exactly that). A-major must also agree with whatever core-combine pairs with it.

    The resulting mask is **not an interval** -- the real set is ``{a*nB + b : mask_A[a] and mask_B[b]}``,
    strided over the *padded* width ``nB``, so even two prefix inputs give holes (``{0,1}`` of 3 times
    ``{0}`` of 2 gives ``{0, 2}``; ``docs/uniform_masks_vs_ranks.md``). That is a description of the
    output, not a difficulty: it costs nothing here, and only obliges *consumers* to read the mask rather
    than slice a prefix. It cannot be flattened to a prefix of rank ``rA*rB``: slot ``a*nB + b`` with
    ``b >= rank_B`` holds ``wA[a] * <padding>``, so a prefix mask would claim padding as real data
    (phantom rank).

    Note there is currently **no uniform Hadamard** (``ut3_add`` exists; ``ut3_mult`` does not), so this
    op ships verified against the ragged oracle but without a uniform core-combine partner -- see
    ``docs/contributor/weighted_internals.md``, "concatenate and kronecker".
    """
    match_types(ut3_kronecker_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:2], weights_B[:2])))
    (tkA, ttA, (tkmA, ttmA)), (tkB, ttB, (tkmB, ttmB)) = weights_A, weights_B

    def kron_last(a, b, np_module):  # (...,pA),(...,pB) -> (...,pA*pB), A-major, shared prefix broadcast
        prefix = np_module.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(prefix + (a.shape[-1] * b.shape[-1],))

    tucker = kron_last(tkA, tkB, xnp)
    tt     = kron_last(ttA, ttB, xnp)
    # np (host): masks are static structure. The SAME outer-product-then-reshape, on booleans -- the
    # closure of the mask algebra under x. `*` on bools is `and`.
    masks = (kron_last(tkmA, tkmB, np), kron_last(ttmA, ttmB, np))
    return tucker, tt, masks
