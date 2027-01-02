# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The plain-ut3 mask layer: build, validate, apply.

``ut3_make_masks`` and ``ut3_apply_masks``; the ``ut3_<verb>_masks``, each what an operation of
:py:mod:`~t3toolbox.backend.algebra.ut3_operations` or :py:mod:`~t3toolbox.backend.algebra.ut3_linalg` does to ``masks = (tucker_edge_mask, tt_edge_mask)``, the real slots of the internal edges (the mode sizes are the T3's ``shape``, not a mask); ``ut3_boundary_vector``, which masks a boundary argument
(``docs/boundary_legs.md``) with an end mask; ``ut3_require_same_slots``, which refuses two legs that do not fit, for a caller about to join them. (The jit tracer guard ``require_concrete_masks`` is
infrastructure and lives in ``common``, beside the ``ValueHashedMasks`` mixin -- the two halves of the
uniform mask-representation contract, shared by every uniform object's masks.)
Masks are boolean vectors, prefix in canonical form, possibly gappy after arithmetic. On the host, as numpy arrays,
they are constants of a compiled program; on jax they are data, and one program serves every set of ranks at those widths
(``docs/uniform_masks_vs_ranks.md``, ``docs/contributor/uniform_rank_masks_rationale.md``).

``ut3_boundary_vector`` is internal to the library.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.tt_operations as tt_operations
from t3toolbox.backend.algebra.algebra_types import UNIFORM_T3_MASKS
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_nonnegative, require_pads_cover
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
    'ut3_kronecker_masks',
    'ut3_corewise_add_masks',
    'ut3_pushforward_masks',
    'ut3_fixed_environment_masks',
    'ut3_widened_masks',
    'ut3_augment_masks',
    'ut3_unstack_masks',
    'ut3_stack_masks',
    'ut3_compact',
]


def ut3_make_masks(
        tucker_ranks: Union[
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')], Annotated[Sequence[int], Spec(len='d')]
        ],  # a sequence is read as an array
        tt_ranks: Union[
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')], Annotated[Sequence[int], Spec(len='d+1')]
        ],  # a sequence is read as an array
        n:  int,  # padded Tucker rank, n >= max(tucker_ranks)
        r:  int,  # padded TT rank,     r >= max(tt_ranks)
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
]:
    """Build the prefix RANK edge masks for a uniform Tucker tensor train.

    Slot ``j`` of an edge is marked real iff ``j < rank`` -- the canonical prefix form
    (``docs/uniform_masks_vs_ranks.md``). The rank masks carry the stack, so each stack element may
    declare its own ranks (the variety -- see ``docs/uniform_ranks_and_varieties.md``). The mode sizes are
    no mask: they are the tuple ``shape``, which goes beside the masks.

    The masks are where the ranks are: numpy arrays for ranks on the host, whatever the supercores are, and jax arrays for ranks on jax. A negative rank,
    or one above ``n`` or ``r``, raises ``ValueError``; traced ranks are not checked.
    """
    match_types(ut3_make_masks, locals())
    require_nonnegative('ut3_make_masks', [('tucker_ranks', tucker_ranks), ('tt_ranks', tt_ranks)])
    require_pads_cover([('n', n, tucker_ranks), ('r', r, tt_ranks)], who='ut3_make_masks')
    tucker_edge_mask = prefix_mask(tucker_ranks, n)   # (d,)   + stack_shape + (n,)
    tt_edge_mask     = prefix_mask(tt_ranks, r)       # (d+1,) + stack_shape + (r,)

    return tucker_edge_mask, tt_edge_mask


def _require_shape_fits(
        who:    str,                                                         # the function named in an error
        shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        N:      int,                                                         # the mode width of the Tucker supercore
) -> None:
    """``ValueError`` where a mode size is above the stored width."""
    if max(shape) > N:
        raise ValueError('%s: shape=%s does not fit in the padded mode width N=%d' % (who, tuple(shape), N))


def _read_through_shape(
        array:  Annotated[NDArray, Spec(shape='(d,)+S+(N,)', real='(N[i],)')],  # its last axis the mode axis: a Tucker supercore, S = C+(n,)
        shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
) -> Annotated[NDArray, Spec(shape='(d,)+S+(N,)', real='(N[i],)')]:  # zero past each mode's size; the array itself if there is no such slot
    """How a function reads an array along its mode axis, where what is stored past the mode sizes could reach a result: a contraction
    over the modes, an orthogonalization, a norm. The mask is static, made from the integers ``shape``."""
    match_types(_read_through_shape, locals())
    N = array.shape[-1]
    if min(shape) == N:
        return array
    xnp, _, _ = get_backend(True, is_jax_ndarray(array))
    return xnp.einsum('d...N,dN->d...N', array, prefix_mask(shape, N))


def ut3_apply_masks(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],  # supercores with a stack K in front of the masks' C are masked alike over K
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:
    """The supercores, zero at the slots of the Tucker and TT edges that are not real: what a function of the chain, which knows no masks, is to
    be given. The Tucker supercore is read through ``shape`` on the way. A direction or a gradient ``(dB, dG)`` is masked in the same way, with
    its point's ``shape`` and masks.

    The masks may be numpy arrays beside supercores on jax, then constants of a compiled program, or on jax, traced or not.
    """
    match_types(ut3_apply_masks, locals())
    (tucker_supercore, tt_supercore), (tucker_edge_mask, tt_edge_mask) = cores, masks
    xnp, _, _ = get_backend(True, tree_contains_jax((cores, masks)))
    masked_tucker_supercore = xnp.einsum('d...nN,d...n->d...nN', _read_through_shape(tucker_supercore, shape), tucker_edge_mask)
    masked_tt_supercore = xnp.einsum(
        'd...lnr,d...l,d...n,d...r->d...lnr',
        tt_supercore, tt_edge_mask[:-1], tucker_edge_mask, tt_edge_mask[1:],
    )
    return masked_tucker_supercore, masked_tt_supercore


def _require_leg_widths(
        who:     str,                                                  # the function named in an error
        C:       Annotated[Tuple[int, ...], Spec(value='C')],          # the stack
        **ends:  Tuple[Union[Literal['open', 'ones'], NDArray], int],  # left= and right=: a boundary argument, and the width of its leg
) -> None:
    """``ValueError`` where a closing vector is not as wide as its leg."""
    for side, (boundary, r) in ends.items():
        if not isinstance(boundary, str) and boundary.shape[-1] != r:
            raise ValueError('%s: the %s boundary vector has shape %s; the leg is %d slots wide, real or not, so it needs shape (%d,) or '
                             'stack_shape + (%d,) = %s' % (who, side, boundary.shape, r, r, r, C + (r,)))


def ut3_boundary_vector(
        boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(k,) | C+(k,)')]],  # k = r
        end_mask:  Annotated[NDArray, Spec(tags='bool', shape='C+(r,)')],  # the leg's end mask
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
    real = end_mask.astype(like.dtype)
    if isinstance(boundary, str):
        return real
    _require_leg_widths('ut3_boundary_vector', s['C'], **{side: (boundary, s['r'])})
    xnp, _, _ = get_backend(False, tree_contains_jax((like, boundary)))
    return xnp.asarray(boundary) * real


def ut3_require_same_slots(
        mask_x:  Annotated[NDArray, Spec(tags='bool', shape='K+~C+(rx,)')],  # the end mask of one leg
        mask_y:  Annotated[NDArray, Spec(tags='bool', shape='C+(ry,)')],     # and of the leg that it meets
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
    Traced masks have no values to read, and pass.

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
    if is_traced((mask_x, mask_y)):
        return
    mask_x, mask_y = np.asarray(mask_x), np.asarray(mask_y)
    r = max(mask_x.shape[-1], mask_y.shape[-1])
    x, y = (np.concatenate([m, np.zeros(m.shape[:-1] + (r - m.shape[-1],), dtype=bool)], axis=-1) for m in (mask_x, mask_y))
    differ = x != y
    differ = differ.any(axis=tuple(range(differ.ndim - 1)))         # in any stack element
    if differ.any():
        raise ValueError('%s: %s and %s do not fit: their real slots differ at slots %s (%s and %s). Slot k of one leg is joined to slot k '
                         'of the other, so the same slots must be real in both.%s'
                         % (who, leg_x, leg_y, np.flatnonzero(differ).tolist(), mask_x.astype(int).tolist(), mask_y.astype(int).tolist(),
                            hint and ' ' + hint))


def _wider(
        who:       str,                        # the caller named in an error
        **widths:  Tuple[Optional[int], int],  # by name, the width asked for (None: the present one) and the present one
) -> Tuple[int, ...]:  # the widths of the result; ValueError if one is less than the present one
    new = {name: old if asked is None else asked for name, (asked, old) in widths.items()}
    if any(new[name] < old for name, (_, old) in widths.items()):
        text = lambda sizes: ', '.join('%s=%d' % size for size in sizes)
        raise ValueError('%s: the widths (%s) must be >= the present ones (%s)'
                         % (who, text(new.items()), text((name, old) for name, (_, old) in widths.items())))
    return tuple(new.values())


def _require_one_width(
        who:       str,            # the caller named in an error
        widening:  str,            # what brings the pieces to one width, for the error
        **widths:  Sequence[int],  # by name, the width of each piece
) -> None:
    """``ValueError`` where the pieces of a join are stored at different widths. Which slots are real does not matter here."""
    differ = ['%s = %s' % (name, list(sizes)) for name, sizes in widths.items() if len(set(sizes)) > 1]
    if differ:
        raise ValueError('%s: the pieces are stored at different widths: %s, one for each piece. Widen them to one first: %s'
                         % (who, '; '.join(differ), widening))


def _segment_sites(
        d:      int,            # the number of sites of the chain
        start:  Optional[int],  # Python slice rules
        stop:   Optional[int],
        who:    str,            # the caller named in an error
) -> range:  # the sites of the piece; ValueError if there is none
    sites = range(d)[slice(start, stop)]
    if len(sites) < 1:
        raise ValueError('%s: a segment has at least one site, since an object of the uniform layer has at least one mode (a limitation); '
                         'got start=%r, stop=%r for d=%d' % (who, start, stop, d))
    return sites


def ut3_widened_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        n:  Optional[int] = None,  # the Tucker width of the result, at least the present one (None: the present one)
        r:  Optional[int] = None,  # the TT width of the result,     at least the present one (None: the present one)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')],
    ],
    Spec(properties='squashed if masks, prefix masks if masks')
]:  # m = n, q = r, the widths that are asked for; the same real slots
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_widened`: the new slots of every edge are not real."""
    match_types(ut3_widened_masks, locals())
    tkm, ttm = masks
    n0, r0 = tkm.shape[-1], ttm.shape[-1]
    n, r = _wider('ut3_widened_masks', n=(n, n0), r=(r, r0))
    xnp = mask_numpy(masks)
    return (xnp.pad(tkm, ((0, 0),) * (tkm.ndim - 1) + ((0, n - n0),)),
            xnp.pad(ttm, ((0, 0),) * (ttm.ndim - 1) + ((0, r - r0),)))


def ut3_augment_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n_old,)')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r_old,)')],
        ],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(len='d')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+S')]
        ],  # of the result, at least those of masks; one per mode, S = (), or one per mode and stack element, S = C
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(len='d+1')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+T')]
        ],  # of the result, at least those of masks; one per bond, T = (), or one per bond and stack element, T = C
        n:  Optional[int] = None,  # the Tucker width of the result, at least n_old (None: n_old)
        r:  Optional[int] = None,  # the TT width of the result,     at least r_old (None: r_old)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)')],
    ],
    Spec(properties='prefix masks if masks')
]:  # m = n, q = r, the widths asked for; masks, and on every edge the new slots right after the last real one
    """Masks of larger ranks that contain the old ones: where new basis vectors of a T3 go.

    The old slots stay where they are, and on every edge, a boundary leg too, the new ones follow the last real one::

        old mask    1 1 . 1 . .              1 real slot,  . unused
        new mask    1 1 . 1 * * .            * new slot; here rank 5, at width 7

    So old slots come before new ones, a mask without gaps stays without gaps, and gaps are not filled. If there is no room after the last real slot, ``ValueError`` says
    what width is needed; the old width and the growth of the rank together are always enough. A rank below the old one raises it too. These errors read the
    masks, so this is called outside ``jit``, between compiled programs, and refuses traced masks. The masks it returns can be data of a compiled function like any others.

    To pad a T3 with zeros to the new ranks, set its old padding to zero (:py:func:`ut3_apply_masks` with the old masks), and read it through the new masks. Without that,
    what the padding held becomes part of the tensor.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_augment_masks
    >>> show = lambda mask: [''.join('1' if real else '.' for real in row) for row in mask]
    >>> masks = np.array([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=bool), np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
    >>> new_tucker, new_tt = ut3_augment_masks(masks, (3, 3), (1, 3, 1), r=3)
    >>> print(show(masks[0]), show(new_tucker))
    ['1.1.', '11..'] ['1.11', '111.']
    >>> print(show(masks[1]), show(new_tt))
    ['1.', '11', '.1'] ['1..', '111', '.1.']
    """
    s = match_types(ut3_augment_masks, locals())
    C = s['C']
    masks = host_masks(tuple(masks), 'ut3_augment_masks', 'masks')
    widths = _wider('ut3_augment_masks', n=(n, masks[0].shape[-1]), r=(r, masks[1].shape[-1]))

    new_masks = []
    for name, old, k, width in zip(('tucker_ranks', 'tt_ranks'), masks, (tucker_ranks, tt_ranks), widths):
        k = np.asarray(k)
        if k.shape not in (old.shape[:1], old.shape[:-1]):
            raise ValueError('ut3_augment_masks: %s has the shape %s; it is one number for each edge, or one for each edge and element of the stack %s' % (name, k.shape, C))
        k = np.broadcast_to(k.reshape(k.shape + (1,) * (old.ndim - 1 - k.ndim)), old.shape[:-1])       # a rank for each stack element
        k_old = old.sum(axis=-1)
        if np.any(k < k_old):
            raise ValueError('ut3_augment_masks: %s = %s are below the ranks of masks, %s. To lower ranks, round with ut3svd' % (name, k.tolist(), k_old.tolist()))
        start = np.max((np.arange(old.shape[-1]) + 1) * old, axis=-1, initial=0)[..., None]             # after the last real slot
        end = start + (k - k_old)[..., None]
        if np.any(end > width):
            raise ValueError('ut3_augment_masks: %s need a width of %d, and it is %d. New slots go after the last real one: give a larger width'
                             % (name, end.max(), width))
        slots = np.arange(width)
        new_masks.append(np.pad(old, ((0, 0),) * (old.ndim - 1) + ((0, width - old.shape[-1]),)) | ((slots >= start) & (slots < end)))
    return tuple(new_masks)


def ut3_segment_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
        who:    Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(e,)+C+(n,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(e+1,)+C+(r,)', value='mq')],
    ],
    Spec(properties='prefix masks if masks')
]:  # e = stop - start; mm[i] = mn[start+i], mq[i] = mr[start+i]
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_segment`: the Tucker mask at the sites
    ``start, ..., stop - 1``, the TT mask at the bonds ``start, ..., stop``."""
    s = match_types(ut3_segment_masks, locals(), who=who)
    tkm, ttm = masks
    sites = _segment_sites(s['d'], start, stop, who or 'ut3_segment_masks')
    return tkm[sites.start:sites.stop], ttm[sites.start:sites.stop + 1]


def ut3_concatenate_masks(
        pieces: Sequence[Tuple[NDArray, NDArray]],  # each (tucker_edge_mask, tt_edge_mask), in order, with one stack and one n, r; seam
                                                    #   masks equal slot by slot
        who:     Optional[str] = None,              # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
]:  # the masks of the joined chain
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_concatenate`.

    The join contracts slot with slot, so at each seam the right end mask of one piece must equal the left end mask of the next
    slot by slot: slot ``k`` is component ``k``, and equal numbers of real slots are not enough. A seam whose masks differ raises
    ``ValueError``, and so do pieces with different stacks. The pieces are stored at one set of widths, or the join is refused;
    :py:func:`ut3_widened_masks` widens them first.
    """
    who = who or 'ut3_concatenate_masks'
    if len(pieces) < 1:
        raise ValueError('%s needs at least one piece; got none' % who)
    stacks = {match_types(who, **{'pieces[%d]' % k: (m, UNIFORM_T3_MASKS)})['C'] for k, m in enumerate(pieces)}
    if len(stacks) > 1:
        raise ValueError('%s: the pieces have different stack shapes %s' % (who, sorted(stacks)))
    _require_one_width(who, 'ut3_widened_masks, or masks.widened(n=, r=)', n=[tkm.shape[-1] for tkm, _ in pieces], r=[ttm.shape[-1] for _, ttm in pieces])
    return (mask_numpy(pieces).concatenate([tkm for tkm, _ in pieces], axis=0),
            _join_bond_masks([ttm for _, ttm in pieces], ('right leg', 'left leg'), who))


def _join_bond_masks(
        masks:  Sequence[NDArray],  # the bond masks of the pieces, in order, at one padded width
        which:  Tuple[str, str],    # what an error calls the leg where a piece ends, and where the next begins
        who:    str,                # the caller named in an error
) -> Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)')]:
    """The bond masks of the pieces joined. At a seam two masks lie on one bond, slot ``k`` on slot ``k``; where they differ the two
    legs do not fit, ``ValueError``."""
    bond = 0
    for i, (a, b) in enumerate(zip(masks[:-1], masks[1:])):
        bond += len(a) - 1
        ut3_require_same_slots(a[-1], b[0], 'the %s of piece %d' % (which[0], i), 'the %s of piece %d' % (which[1], i + 1),
                               '%s, at bond %d' % (who, bond))
    return mask_numpy(masks).concatenate([masks[0][:1]] + [m[1:] for m in masks], axis=0)


def ut3_direct_sum_masks(
        masks_x: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nx,)',   value='mnx')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rx,)', value='mrx')],
        ],
        masks_y: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nx+ny,)',   value='mnx⊕mny')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rx+ry,)', value='mrx⊕mry')],
]:  # not squashed
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum`: those of ``x`` and ``y`` joined end to end on every
    edge, the boundary legs included."""
    match_types(ut3_direct_sum_masks, locals())
    (tkm_x, ttm_x), (tkm_y, ttm_y) = masks_x, masks_y
    xnp = mask_numpy(masks_x, masks_y)
    return xnp.concatenate([tkm_x, tkm_y], axis=-1), xnp.concatenate([ttm_x, ttm_y], axis=-1)


def ut3_direct_sum_stack_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        axis: Union[int, Sequence[int], None] = None,  # the axes of C summed over; None sums them all
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+S+(m,)',   value='mm')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+S+(q,)', value='mq')],
]:  # S what is kept of C; m = k n, q = k r, k the elements summed; mm[i], mq[i]: their masks joined end to end
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_direct_sum_stack`: those of the elements summed, joined end to
    end, the last axis summed varying fastest."""
    s = match_types(ut3_direct_sum_stack_masks, locals())
    C = s['C']
    summed = stacking._stack_axes(axis, len(C), 'ut3_direct_sum_stack_masks')
    joined = (stacking._summed_axes_last(m, summed, len(C)) for m in masks)                       # (e,)+S+(k,)+(n,)
    return tuple(m.reshape(m.shape[:-2] + (m.shape[-2] * m.shape[-1],)) for m in joined)


def ut3_kronecker_masks(
        masks_x: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nx,)',   value='mnx')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rx,)', value='mrx')],
        ],
        masks_y: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nx*ny,)',   value='mnx⊗mny')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rx*ry,)', value='mrx⊗mry')],
]:  # not squashed
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_kronecker`: on every edge, the boundary legs included, slot ``j ny + k`` is real
    where slot ``j`` of ``x`` and slot ``k`` of ``y`` both are."""
    match_types(ut3_kronecker_masks, locals())
    pairs = (mx[..., :, None] & my[..., None, :] for mx, my in zip(masks_x, masks_y))
    return tuple(m.reshape(m.shape[:-2] + (m.shape[-2] * m.shape[-1],)) for m in pairs)


def ut3_corewise_add_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        K: Annotated[Sequence[int], Spec(value='K')],  # the stack of directions at one T3
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(r,)', value='mr')],
    ],
    Spec(properties='squashed if masks, prefix masks if masks')
]:  # read-only broadcast views
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_corewise_add`: the T3's own, the same for each of the ``K``
    directions."""
    match_types(ut3_corewise_add_masks, locals())
    K = tuple(K)
    over_K = lambda m: mask_numpy(m).broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]), m.shape[:1] + K + m.shape[1:])
    return tuple(over_K(m) for m in masks)


def ut3_pushforward_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        K: Annotated[Tuple[int, ...], Spec(value='K')] = (),  # the stack of the directions
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mr⊕mr')],
]:  # q = r+r
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_pushforward`: every edge twice, the two legs included."""
    match_types(ut3_pushforward_masks, locals())
    xnp = mask_numpy(masks)
    return tuple(xnp.concatenate([m, m], axis=-1) for m in ut3_corewise_add_masks(masks, K))


def ut3_fixed_environment_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+S+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+S+(r,)', value='mr')],
        ],  # two blocks on every bond
        width: int,  # of the first block
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+S+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+S+(r,)', value='mq')],
]:  # mq = mr, but mq[0] is the first block of mr[0] and mq[d] the second of mr[d], followed by False
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_fixed_environment`."""
    match_types(ut3_fixed_environment_masks, locals())
    tkm, ttm = masks
    r, none = ttm.shape[-1], ((0, 0),)
    xnp = mask_numpy(masks)
    left  = xnp.pad(ttm[:1, ..., :width],  none * (ttm.ndim - 1) + ((0, r - width),))
    right = xnp.pad(ttm[-1:, ..., width:], none * (ttm.ndim - 1) + ((0, width),))
    return tkm, xnp.concatenate([left, ttm[1:-1], right], axis=0)


def ut3_squash_tails_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')],
    ],
    Spec(properties='prefix masks if masks')
]:  # q[0] = 1 at a closed end, its one real slot slot 0, else r[0]; q[d] likewise
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails` with the same boundary arguments: at a closed
    end slot 0 alone is real. Of a closing vector only the shape is read."""
    s = match_types(ut3_squash_tails_masks, locals())
    tkm, ttm = masks
    _require_leg_widths('ut3_squash_tails_masks', s['C'], left=(left_boundary, ttm.shape[-1]), right=(right_boundary, ttm.shape[-1]))
    for end, boundary in ((0, left_boundary), (-1, right_boundary)):
        if not tt_operations.tt_boundary_is_open(boundary):
            ttm = with_entry(ttm, end, prefix_mask(1, ttm.shape[-1]))
    return tkm, ttm


def ut3_reverse_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
    ],
    Spec(properties='squashed if masks, prefix masks if masks')
]:  # mm[i] = mn[d-1-i], mq[i] = mr[d-i]
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_reverse`: the sites and the bonds in the other
    order."""
    match_types(ut3_reverse_masks, locals())
    tkm, ttm = masks
    return tkm[::-1], ttm[::-1]


def ut3_unstack_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
):  # -> nested tuple (shaped like C) of unstacked (tucker_edge_mask, tt_edge_mask) pairs
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_unstack`, a tree of the same nesting."""
    s = match_types(ut3_unstack_masks, locals())
    return stacking.unstack(tuple(masks), axes=tuple(range(1, 1 + len(s['C']))))


def ut3_stack_masks(
        masks_tree,  # nested tuples or lists of (tucker_edge_mask, tt_edge_mask) pairs, with or without a stack, of one n and r
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
]:
    """The masks of :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_stack`; inverse of :py:func:`ut3_unstack_masks`. The
    elements may have different masks, so different ranks."""
    stacking.require_no_empty_branch(masks_tree, 'ut3_stack_masks')
    masks = stacking.stack(masks_tree, tuple(range(1, stacking.tree_depth(masks_tree))))
    match_types('ut3_stack_masks', masks=(masks, UNIFORM_T3_MASKS))
    return masks


def ut3_compact(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='orthogonal(tt[0]) if cores, orthogonal(tt[d-1]) if cores')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
        ],
        Spec(properties='prefix masks, squashed if masks')
    ],
]:  # mm, mq: as many real slots as mn, mr, the first ones; but mq[0] = mr[0], mq[d] = mr[d]
    """The same T3 with the real slots of every Tucker edge and interior bond moved to the front, in their order.

    The padding comes behind them::

        edge before    1 1 . 1 1 .              1 real slot,  . padding
        edge after     1 1 1 1 . .

    It permutes the slots of each such edge, so the tensor, the ranks, the widths and the orthogonality are the input's, and nothing is recomputed. The boundary legs are
    not touched: slot ``k`` of a leg is component ``k`` of what the caller joins to it. Direct sums and Kronecker products leave gaps, which most functions read through the
    masks as they are. Afterwards :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_narrowed` can drop padding, if the legs allow it.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn
    >>> from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks, ut3_compact
    >>> np.random.seed(0)
    >>> x, _ = ut3_corewise_randn((5, 6), (4, 4), (1, 3, 1))
    >>> masks = np.array([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=bool), np.array([[1, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=bool)
    >>> y, y_masks = ut3_compact(x, masks)
    >>> print(y_masks[0].astype(int).tolist(), y_masks[1].astype(int).tolist())                       # the legs keep their slots
    [[1, 1, 0, 0], [1, 1, 1, 0]] [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    >>> print(np.allclose(ut3_to_dense(ut3_apply_masks(y, (5, 6), y_masks), (5, 6)), ut3_to_dense(ut3_apply_masks(x, (5, 6), masks), (5, 6))))
    True
    """
    match_types(ut3_compact, locals())
    (tk, tt), (tkm, ttm) = cores, masks
    if not is_traced(masks) and not any(np.any(m[..., 1:] & ~m[..., :-1]) for m in (tkm, ttm[1:-1])):      # nothing to move
        return cores, masks
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    order_n, order_r = real_slots_first_order(tkm), real_slots_first_order(ttm)
    for end in (0, -1):                                         # the legs stay
        order_r = with_entry(order_r, end, np.arange(ttm.shape[-1]))
    tk = xnp.take_along_axis(tk, order_n[..., :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[:-1][..., :, None, None], axis=-3)
    tt = xnp.take_along_axis(tt, order_n[..., None, :, None], axis=-2)
    tt = xnp.take_along_axis(tt, order_r[1:][..., None, None, :], axis=-1)
    return (tk, tt), (mask_numpy(masks).take_along_axis(tkm, order_n, axis=-1), mask_numpy(masks).take_along_axis(ttm, order_r, axis=-1))
