# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Between a leg that lists its real slots, in order, and the leg of a uniform object, as wide as the padding: what relates a
ragged closing vector or open leg to a uniform one. Plain indexing, no library code. For the tests of both layers."""
import numpy as np


def on_slots(v, end_mask, junk=1e3):
    """A closing vector, ``lead+(k,)`` on the ``k`` real slots of a leg, as the uniform leg takes it, ``lead+(r,)``: its entries on the
    real slots, ``junk`` elsewhere. ``end_mask`` is ``C+(r,)`` and ``lead`` ends in ``C``, or is ``()`` where the mask is one over ``C``.
    A word stays."""
    if isinstance(v, str):
        return v
    v, mask = np.asarray(v), np.asarray(end_mask)
    if v.ndim < mask.ndim:
        if not np.all(mask == mask.reshape(-1, mask.shape[-1])[0]):       # one vector, gaps that differ: one row for each element
            return on_slots(np.broadcast_to(v, mask.shape[:-1] + v.shape), mask, junk)
        mask = mask.reshape(-1, mask.shape[-1])[0]
    out = np.full(v.shape[:-1] + mask.shape[-1:], junk)
    for c in np.ndindex(mask.shape[:-1]):
        out[(Ellipsis,) + c + (np.flatnonzero(mask[c]),)] = v[(Ellipsis,) + c + (slice(None),)]
    return out


def at_slots(T, end_mask, axis, stack_axis=0):
    """An open leg of a uniform result, axis ``axis`` of ``T``, at its real slots; it is zero at the others (checked). The stack ``C`` of
    ``end_mask`` starts at ``stack_axis``, before the leg, and has as many real slots at each element."""
    T, mask = np.asarray(T), np.asarray(end_mask)
    n = mask.ndim - 1
    front = [axis % T.ndim] + [stack_axis + j for j in range(n)]
    T = np.moveaxis(T, front, range(n + 1))                                # (r,) + C + the rest
    T = np.moveaxis(T, 0, n)                                               # C + (r,) + the rest
    assert T.shape[:n + 1] == mask.shape and not np.any(T[~mask])
    out = T[mask].reshape(mask.shape[:-1] + (-1,) + T.shape[n + 1:])
    return np.moveaxis(np.moveaxis(out, n, 0), range(n + 1), front)


def ends(u):
    """The end masks of a uniform T3's two legs, or of a uniform frame's, base point's or tangent's: ``left[0]`` and ``right[d]``."""
    if hasattr(u, 'masks') and hasattr(u.masks, 'tt_edge_mask'):
        return u.masks.tt_edge_mask[0], u.masks.tt_edge_mask[-1]
    masks = getattr(u, 'frame', u).masks
    return masks.frame_left_mask[0], masks.frame_right_mask[-1]


def wide(u, left, right):
    """Boundary arguments given on the real slots, as the legs of ``u`` take them; as they are for a ragged ``u``."""
    if not hasattr(getattr(u, 'frame', u), 'masks'):
        return left, right
    return tuple(on_slots(v, mask) for v, mask in zip((left, right), ends(u)))


def dense(u, left_boundary='ones', right_boundary='ones'):
    """``u.to_dense``, on either layer, with the arguments of the ragged one: closing vectors given on the real slots, and an open leg
    read there."""
    T = u.to_dense(*wide(u, left_boundary, right_boundary))
    if not hasattr(getattr(u, 'frame', u), 'masks'):
        return T
    left, right = ends(u)
    n = len(u.stack_shape)
    if isinstance(right_boundary, str) and right_boundary == 'open':
        T = at_slots(T, right, -1, n - (right.ndim - 1))
    return at_slots(T, left, n, n - (left.ndim - 1)) if isinstance(left_boundary, str) and left_boundary == 'open' else T
