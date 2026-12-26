# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The plain-ut3 mask layer: build, validate, apply.

``ut3_make_masks`` and ``ut3_apply_masks``; the ``ut3_<verb>_masks``, each what an operation of
:py:mod:`~t3toolbox.backend.algebra.ut3_operations` or :py:mod:`~t3toolbox.backend.algebra.ut3_linalg` does to ``masks = (shape, tucker_edge_mask, tt_edge_mask)``; ``ut3_boundary_vector``, which masks a boundary argument
(``docs/boundary_legs.md``) with an end mask; ``ut3_require_same_slots``, which refuses two legs that do not fit, for a caller about to join them. (The jit tracer guard ``require_concrete_masks`` is
infrastructure and lives in ``common``, beside the ``ValueHashedMasks`` mixin -- the two halves of the
uniform mask-representation contract, shared by every uniform object's masks.)
Masks are boolean vectors (prefix in canonical form, possibly gappy after arithmetic),
static structure, and ALWAYS host numpy (``np``, never ``xnp``) -- do not "fix" that
(``docs/uniform_masks_vs_ranks.md``, ``docs/contributor/uniform_rank_masks_rationale.md``).

``ut3_boundary_vector`` is internal to the library.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.tt_operations as tt_operations
from t3toolbox.backend.algebra.algebra_types import UNIFORM_T3_MASKS
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_pads_cover
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ut3_make_masks',
    'ut3_apply_masks',
    'ut3_require_same_slots',
    'ut3_squash_tails_masks',
    'ut3_reverse_masks',
    'ut3_segment_masks',
    'ut3_concatenate_masks',
    'ut3_direct_sum_masks',
    'ut3_direct_sum_stack_masks',
    'ut3_corewise_add_masks',
    'ut3_widened_masks',
    'ut3_unstack_masks',
    'ut3_stack_masks',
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

    The functions that join two legs take supercores and no masks (:py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner` with an
    ``'open'`` leg), so there it is for the caller to compare: legs that do not fit are otherwise summed over the slots real in
    both, with no error. It reads the values of the masks, and nothing computed depends on it.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_require_same_slots
    >>> mask = np.array([True, False, True])
    >>> ut3_require_same_slots(mask, np.append(mask, False), 'the left leg of x', 'the left leg of y', 'my_function')    # at two widths
    >>> ut3_require_same_slots(mask, np.array([False, True, True]), 'the left leg of x', 'the left leg of y', 'my_function')
    Traceback (most recent call last):
    ...
    ValueError: my_function: the left leg of x and the left leg of y do not fit: their real slots differ at slots [0, 1] ([1, 0, 1] and [0, 1, 1]). Slot k of one leg is joined to slot k of the other, so the same slots must be real in both.
    """
    match_types(ut3_require_same_slots, locals(), who=who)
    r = max(mask_x.shape[-1], mask_y.shape[-1])
    x, y = (np.concatenate([m, np.zeros(m.shape[:-1] + (r - m.shape[-1],), dtype=bool)], axis=-1) for m in (mask_x, mask_y))
    differ = (x != y).reshape(-1, r).any(axis=0)                   # in any stack element
    if differ.any():
        raise ValueError('%s: %s and %s do not fit: their real slots differ at slots %s (%s and %s). Slot k of one leg is joined to slot k '
                         'of the other, so the same slots must be real in both.%s'
                         % (who, leg_x, leg_y, np.flatnonzero(differ).tolist(), mask_x.astype(int).tolist(), mask_y.astype(int).tolist(),
                            hint and ' ' + hint))


def _wider(
        who:  str,            # the caller named in an error
        n:    Optional[int],  # the widths asked for (None: the present one)
        r:    Optional[int],
        n0:   int,            # the present ones
        r0:   int,
) -> Tuple[int, int]:  # the widths of the result; ValueError if one is less than the present one
    n, r = n0 if n is None else n, r0 if r is None else r
    if n < n0 or r < r0:
        raise ValueError('%s: the widths (n=%d, r=%d) must be >= the present ones (n=%d, r=%d)' % (who, n, r, n0, r0))
    return n, r


def _segment_sites(
        d:      int,            # the number of sites of the chain
        start:  Optional[int],  # Python slice rules
        stop:   Optional[int],
) -> range:  # the sites of the piece; ValueError if there is none
    sites = range(d)[slice(start, stop)]
    if len(sites) < 1:
        raise ValueError('a segment has at least one site; got start=%r, stop=%r for d=%d' % (start, stop, d))
    return sites


def ut3_widened_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        n:  Optional[int] = None,  # the Tucker width of the result, at least the present one (None: the present one)
        r:  Optional[int] = None,  # the TT width of the result,     at least the present one (None: the present one)
) -> Annotated[
    Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
    ],
    Spec(properties='squashed if masks, minimal ranks if masks, prefix masks if masks')
]:  # m = n, q = r, the widths that are asked for; the same real slots
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_widened`: the new slots of every edge are not real."""
    match_types(ut3_widened_masks, locals())
    shape, tkm, ttm = masks
    n0, r0 = tkm.shape[-1], ttm.shape[-1]
    n, r = _wider('ut3_widened_masks', n, r, n0, r0)
    return (shape, np.pad(tkm, ((0, 0),) * (tkm.ndim - 1) + ((0, n - n0),)),
            np.pad(ttm, ((0, 0),) * (ttm.ndim - 1) + ((0, r - r0),)))


def ut3_segment_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Annotated[
    Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',            len='e')],
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(e,)+C+(n,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(e+1,)+C+(r,)', value='mq')],
    ],
    Spec(properties='minimal ranks if masks, prefix masks if masks')
]:  # e = stop - start; shape[i] = N[start+i], mm[i] = mn[start+i], mq[i] = mr[start+i]
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_segment`: the Tucker mask and ``shape`` at the sites
    ``start, ..., stop - 1``, the TT mask at the bonds ``start, ..., stop``."""
    s = match_types(ut3_segment_masks, locals())
    shape, tkm, ttm = masks
    sites = _segment_sites(s['d'], start, stop)
    return tuple(shape[sites.start:sites.stop]), tkm[sites.start:sites.stop], ttm[sites.start:sites.stop + 1]


def ut3_concatenate_masks(
        pieces: Sequence[Tuple[Sequence[int], NDArray, NDArray]],  # each (shape, tucker_edge_mask, tt_edge_mask), in order, with one stack
                                                                   #   and one n, r; seam masks equal slot by slot
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
]:  # the masks of the joined chain
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_concatenate`.

    The join contracts slot with slot, so at each seam the right end mask of one piece must equal the left end mask of the next
    slot by slot: slot ``k`` is component ``k``, and equal numbers of real slots are not enough. A seam whose masks differ raises
    ``ValueError``, and so do pieces with different stacks, or stored at different widths, which :py:func:`ut3_widened_masks` makes one.
    """
    if len(pieces) < 1:
        raise ValueError('ut3_concatenate_masks needs at least one piece; got none')
    stacks = {match_types('ut3_concatenate_masks', **{'pieces[%d]' % k: (m, UNIFORM_T3_MASKS)})['C'] for k, m in enumerate(pieces)}
    if len(stacks) > 1:
        raise ValueError('ut3_concatenate_masks: the pieces have different stack shapes %s' % sorted(stacks))
    widths = {(tkm.shape[-1], ttm.shape[-1]) for _, tkm, ttm in pieces}
    if len(widths) > 1:
        raise ValueError('ut3_concatenate_masks: the pieces are stored at different widths (n, r): %s. ut3_widened_masks brings them to one'
                         % sorted(widths))
    return (sum((tuple(shape) for shape, _, _ in pieces), ()), np.concatenate([tkm for _, tkm, _ in pieces], axis=0),
            _join_bond_masks([ttm for _, _, ttm in pieces], ('right leg', 'left leg'), 'ut3_concatenate_masks'))


def _join_bond_masks(
        masks:  Sequence[NDArray],  # the bond masks of the pieces, in order, at one padded width
        which:  Tuple[str, str],    # what an error calls the leg where a piece ends, and where the next begins
        who:    str,                # the caller named in an error
) -> Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(r,)')]:
    """The bond masks of the pieces joined. At a seam two masks lie on one bond, slot ``k`` on slot ``k``; where they differ the two
    legs do not fit, ``ValueError``."""
    bond = 0
    for i, (a, b) in enumerate(zip(masks[:-1], masks[1:])):
        bond += len(a) - 1
        ut3_require_same_slots(a[-1], b[0], 'the %s of piece %d' % (which[0], i), 'the %s of piece %d' % (which[1], i + 1),
                               '%s, at bond %d' % (who, bond))
    return np.concatenate([masks[0][:1]] + [m[1:] for m in masks], axis=0)


def ut3_direct_sum_masks(
        masks_x: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
        ],
        masks_y: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
        ],
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx+ny,)',   value='mnx⊕mny')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx+ry,)', value='mrx⊕mry')],
]:  # not squashed
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum`: those of ``x`` and ``y`` joined end to end on every
    edge, the boundary legs included."""
    match_types(ut3_direct_sum_masks, locals())
    (shape, tkm_x, ttm_x), (_, tkm_y, ttm_y) = masks_x, masks_y
    return shape, np.concatenate([tkm_x, tkm_y], axis=-1), np.concatenate([ttm_x, ttm_y], axis=-1)


def ut3_direct_sum_stack_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        axis: Union[int, Sequence[int], None] = None,  # the axes of C summed over; None sums them all
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+S+(m,)',   value='mm')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+S+(q,)', value='mq')],
]:  # S what is kept of C; m = k n, q = k r, k the elements summed; mm[i], mq[i]: their masks joined end to end
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum_stack`: those of the elements summed, joined end to
    end, the last axis summed varying fastest."""
    s = match_types(ut3_direct_sum_stack_masks, locals())
    C = s['C']
    summed = stacking._stack_axes(axis, len(C), 'ut3_direct_sum_stack_masks')
    joined = (stacking._summed_axes_last(m, summed, len(C)) for m in masks[1:])                       # (e,)+S+(k,)+(n,)
    return (masks[0],) + tuple(m.reshape(m.shape[:-2] + (m.shape[-2] * m.shape[-1],)) for m in joined)


def ut3_corewise_add_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        K: Annotated[Sequence[int], Spec(value='K')],  # the stack of directions at one T3
) -> Annotated[
    Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')],
    ],
    Spec(properties='squashed if masks, minimal ranks if masks, prefix masks if masks')
]:  # read-only broadcast views
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_corewise_add`: the T3's own, the same for each of the ``K``
    directions."""
    match_types(ut3_corewise_add_masks, locals())
    shape, *edges = masks
    K = tuple(K)
    over_K = lambda m: np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]), m.shape[:1] + K + m.shape[1:])
    return (shape,) + tuple(over_K(m) for m in edges)


def ut3_squash_tails_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
    ],
    Spec(properties='prefix masks if masks')
]:  # q[0] = 1 at a closed end, its one real slot slot 0, else r[0]; q[d] likewise
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails` with the same boundary arguments: at a closed
    end slot 0 alone is real. Of a boundary argument only whether it is ``'open'`` is read."""
    match_types(ut3_squash_tails_masks, locals())
    shape, tkm, ttm = masks
    ttm = np.array(ttm)
    for end, boundary in ((0, left_boundary), (-1, right_boundary)):
        if not tt_operations.tt_boundary_is_open(boundary):
            ttm[end] = prefix_mask(1, ttm.shape[-1])
    return shape, tkm, ttm


def ut3_reverse_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Annotated[
    Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(M[0],...,M[d-1])')],
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mq')],
    ],
    Spec(properties='squashed if masks, minimal ranks if masks, prefix masks if masks')
]:  # M[i] = N[d-1-i], mm[i] = mn[d-1-i], mq[i] = mr[d-i]
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_reverse`: ``shape``, the sites and the bonds in the other
    order."""
    match_types(ut3_reverse_masks, locals())
    shape, tkm, ttm = masks
    return shape[::-1], tkm[::-1], ttm[::-1]


def ut3_unstack_masks(
        masks: Tuple[
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
):  # -> nested tuple (shaped like C) of unstacked (shape, tucker_edge_mask, tt_edge_mask) triples
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_unstack`, a tree of the same nesting; every leaf has the
    whole ``shape``."""
    s = match_types(ut3_unstack_masks, locals())
    shape, tkm, ttm = masks
    tree = stacking.unstack((tkm, ttm), axes=tuple(range(1, 1 + len(s['C']))))
    return stacking.apply_func_to_leaf_subtrees(tree, lambda leaf: (shape,) + leaf, (None, None))


def ut3_stack_masks(
        masks_tree,  # nested tuple (shaped like C) of unstacked (shape, tucker_edge_mask, tt_edge_mask) triples, of one shape, n and r
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
]:
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_stack`; inverse of :py:func:`ut3_unstack_masks`. The
    elements may have different masks, so different ranks, but a stack has one ``shape``: ``ValueError`` otherwise."""
    first = masks_tree
    while not is_ndarray(first[-1]):                      # a leaf ends in an array, a level of the tree in a subtree
        first = first[0]
    leaf = ((None,) * len(first[0]), None, None)          # shape is a sequence, which the walker would take for a level
    shapes = []
    stacking.apply_func_to_leaf_subtrees(masks_tree, lambda m: shapes.append(tuple(m[0])), leaf)
    if len(set(shapes)) > 1:
        raise ValueError('ut3_stack_masks: a stack has one shape: the mode sizes N of its elements must be the same; got %s'
                         % sorted(set(shapes)))
    tree = stacking.apply_func_to_leaf_subtrees(masks_tree, lambda m: (m[1], m[2]), leaf)
    return (shapes[0],) + stacking.stack(tree, tuple(range(1, stacking.tree_depth(tree))))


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
