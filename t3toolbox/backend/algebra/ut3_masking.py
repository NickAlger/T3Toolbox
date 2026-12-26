# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The plain-ut3 mask layer: build, validate, apply.

``ut3_make_masks`` and ``ut3_apply_masks``; ``ut3_boundary_vector``, which masks a boundary argument
(``docs/boundary_legs.md``) with an end mask; ``ut3_require_same_slots``, which refuses two legs that do not fit where they meet. (The jit tracer guard ``require_concrete_masks`` is
infrastructure and lives in ``common``, beside the ``ValueHashedMasks`` mixin -- the two halves of the
uniform mask-representation contract, shared by every uniform object's masks.)
Masks are boolean vectors (prefix in canonical form, possibly gappy after arithmetic),
static structure, and ALWAYS host numpy (``np``, never ``xnp``) -- do not "fix" that
(``docs/uniform_masks_vs_ranks.md``, ``docs/contributor/uniform_rank_masks_rationale.md``).

``ut3_boundary_vector`` and ``ut3_require_same_slots`` are internal to the library.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_pads_cover
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ut3_make_masks',
    'ut3_apply_masks',
]


def ut3_make_masks(
        tucker_ranks: Union[
            Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')], Annotated[Sequence[int], Spec(len='d')]
        ],  # a sequence is read as an array
        tt_ranks: Union[
            Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')], Annotated[Sequence[int], Spec(len='d+1')]
        ],  # a sequence is read as an array
        n:  int,  # padded Tucker rank, n >= max(tucker_ranks)
        r:  int,  # padded TT rank,     r >= max(tt_ranks)
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
]:
    """Build the prefix RANK edge masks for a uniform Tucker tensor train.

    Slot ``j`` of an edge is marked real iff ``j < rank`` -- the canonical prefix form
    (``docs/uniform_masks_vs_ranks.md``). The rank masks carry the stack, so each stack element may
    declare its own ranks (the variety -- see ``docs/uniform_ranks_and_varieties.md``). The physical
    ``shape`` is a separate static int tuple (not a mask), held alongside these in ``.data`` slot 2.

    Masks are STRUCTURE, so this builder emits **numpy (host)** arrays via ``np`` regardless of whether
    the supercores are jax -- the ``np.*`` here is intentional and jit-required (a jax mask becomes a
    tracer under jit and breaks the layer). See ``docs/contributor/uniform_pytree_composition.md``.
    """
    match_types(ut3_make_masks, locals())
    require_pads_cover([('n', n, int(np.max(tucker_ranks, initial=0))), ('r', r, int(np.max(tt_ranks, initial=0)))])
    # prefix_mask is np (host), not xnp: masks are static structure -- a jax mask is a tracer under jit.
    tucker_edge_mask = prefix_mask(tucker_ranks, n)   # (d,)   + stack_shape + (n,)
    tt_edge_mask     = prefix_mask(tt_ranks, r)       # (d+1,) + stack_shape + (r,)

    return tucker_edge_mask, tt_edge_mask


def ut3_apply_masks(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # supercores with a stack K in front of the masks' C are masked alike over K
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:
    """Zero the padded ("garbage") regions of the supercores by multiplying through the edge masks.

    The mask chokepoint: every mask-using op masks on entry, so the refusal of a traced mask here covers the whole layer.
    ``xnp.einsum`` on the supercore with the numpy mask as a constant operand is fine (jax promotes it).
    The physical ``shape_mask`` is reconstructed on the host from the static ``shape`` ints (``np``, never
    ``jnp`` -- a traced mask breaks the layer; see ``docs/contributor/uniform_pytree_composition.md``).
    """
    match_types(ut3_apply_masks, locals())
    tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask) = x
    use_jax = tree_contains_jax((tucker_supercore, tt_supercore))
    xnp, _, _ = get_backend(True, use_jax)

    N = tucker_supercore.shape[-1]
    shape_mask = prefix_mask(shape, N)  # (d, N) HOST bool, reconstructed from the static shape ints

    masked_tucker_supercore = xnp.einsum(
        'd...nN,d...n,dN->d...nN',
        tucker_supercore, tucker_edge_mask, shape_mask,
    )
    masked_tt_supercore = xnp.einsum(
        'd...lnr,d...l,d...n,d...r->d...lnr',
        tt_supercore, tt_edge_mask[:-1], tucker_edge_mask, tt_edge_mask[1:],
    )
    return masked_tucker_supercore, masked_tt_supercore


def ut3_boundary_vector(
        boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(k,) | C+(k,)')]],  # k = r
        end_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='C+(r,)')],  # the leg's end mask
        side:      Literal['left', 'right'],                                    # which end
        like:      NDArray,                                                     # its dtype; numpy or jax
) -> Union[Literal['open'], Annotated[NDArray, Spec(shape='C+(r,)')]]:  # zero off the real slots
    """A uniform leg's closing vector, zero off the leg's real slots: the boundary argument of the padded chain. An open leg
    stays ``'open'``.

    ``'ones'`` gives the mask itself (ones on the real slots). An array is as wide as the leg (``ValueError`` otherwise), its entry
    ``j`` closing slot ``j``. Numpy or jax is inferred from ``like`` and the array. See :doc:`/boundary_legs`.
    """
    s = match_types(ut3_boundary_vector, locals())
    if tt_operations.tt_boundary_is_open(boundary):
        return boundary
    real = np.asarray(end_mask).astype(like.dtype)
    if isinstance(boundary, str):
        return real
    if s['k'] != s['r']:
        raise ValueError('the %s boundary vector has shape %s; the leg is %d slots wide, real or not, so it needs shape (%d,) or '
                         'stack_shape + (%d,) = %s' % (side, boundary.shape, s['r'], s['r'], s['r'], s['C'] + (s['r'],)))
    xnp, _, _ = get_backend(False, tree_contains_jax((like, boundary)))
    return xnp.asarray(boundary) * real


def ut3_require_same_slots(
        mask_x:  Annotated[NDArray, Spec(tags='HOST bool', shape='K+~C+(rx,)')],  # the end mask of one leg
        mask_y:  Annotated[NDArray, Spec(tags='HOST bool', shape='C+(ry,)')],     # and of the leg that it meets
        leg_x:   str,                                                             # what an error calls them
        leg_y:   str,
        who:     str,                                                             # the caller named in an error
        hint:    str = '',                                                        # a last sentence for the error
) -> None:  # raises ValueError unless the same slots are real in both
    """Where two legs meet, slot ``k`` of one is joined to slot ``k`` of the other, so the same slots must be real in both: equal
    numbers of real slots are not enough. The widths may differ: a width is how many slots an object stores, and a slot that is not stored is
    not real. So a real slot past the other's width is a mismatch. See :doc:`/boundary_legs`.

    It reads the values of the masks, and nothing computed depends on it."""
    match_types(ut3_require_same_slots, locals(), who=who)
    r = max(mask_x.shape[-1], mask_y.shape[-1])
    x, y = (np.concatenate([m, np.zeros(m.shape[:-1] + (r - m.shape[-1],), dtype=bool)], axis=-1) for m in (mask_x, mask_y))
    differ = (x != y).reshape(-1, r).any(axis=0)                   # in any stack element
    if differ.any():
        raise ValueError('%s: %s and %s do not fit: their real slots differ at slots %s (%s and %s). Slot k of one leg is joined to slot k '
                         'of the other, so the same slots must be real in both.%s'
                         % (who, leg_x, leg_y, np.flatnonzero(differ).tolist(), mask_x.astype(int).tolist(), mask_y.astype(int).tolist(),
                            hint and ' ' + hint))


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
]:  # mm, mq: as many real slots as mn, mr, the first ones; but mq[0] = mr[0], mq[d] = mr[d]
    """The same T3 with the real slots of every Tucker edge and interior bond moved to the front, in their order: a permutation
    of each such edge's index, so the tensor, the ranks and the orthogonality are the input's. The boundary legs are not
    touched: slot ``k`` of a leg is component ``k`` of what the caller joins to it. For the sweeps that read the masks of the edges
    they re-base as prefixes."""
    tk, tt, shape, (tkm, ttm) = data
    if not any(np.any(m[..., 1:] & ~m[..., :-1]) for m in (tkm, ttm[1:-1])):
        return data
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    first = lambda m: np.argsort(~m, axis=-1, kind='stable')
    order_n, order_r = first(tkm), first(ttm)
    order_r[[0, -1]] = np.arange(ttm.shape[-1])                # the legs stay
    tk = xnp.take_along_axis(tk, order_n[..., :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[:-1][..., :, None, None], axis=-3)
    tt = xnp.take_along_axis(tt, order_n[..., None, :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[1:][..., None, None, :], axis=-1)
    return tk, tt, shape, (np.take_along_axis(tkm, order_n, axis=-1), np.take_along_axis(ttm, order_r, axis=-1))
