# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The masks of a uniform T3, :py:class:`UT3Masks`, and of a frame, :py:class:`UT3FrameMasks`: which slots of the padded rank edges are real. The public names are in
:py:mod:`t3toolbox.uniform`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, List, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = ['UT3Masks', 'UT3FrameMasks']


def _all_of(
        cls:     type,    # the class every one must have
        things:  object,  # the pieces of a join, a sequence, or the elements of a stack, nested tuples or lists
        who:     str,     # the caller, for the message
) -> List:                # them, flat and in order
    """The pieces or elements given to ``concatenate`` or ``stack``. Refuses one of another class, a bundled T3 or frame among them, whose masks would be lost."""
    if isinstance(things, (tuple, list)):
        found = [x for thing in things for x in _all_of(cls, thing, who)]
        if not found:
            raise ValueError('%s needs at least one %s; got none' % (who, cls.__name__))
        return found
    if type(things) is not cls:
        raise TypeError('%s takes %s, in a tuple or a list; got a %s' % (who, cls.__name__, type(things).__name__))
    return [things]


def _pieces(
        cls:     type,    # the class every one must have
        pieces:  object,  # a tuple or a list of them, not nested
        who:     str,     # the caller, for the message
) -> List:                # them, in order
    """The pieces given to ``concatenate``."""
    if not isinstance(pieces, (tuple, list)) or any(isinstance(piece, (tuple, list)) for piece in pieces):
        raise TypeError('%s takes its pieces, %s, in one tuple or list that is not nested' % (who, cls.__name__))
    return _all_of(cls, pieces, who)


def _require_a_mode(
        who:  str,  # the class, for the message
        d:    int,  # the number of modes
) -> None:
    """A limitation of the uniform layer: an object has at least one mode. ``ValueError`` otherwise."""
    if d < 1:
        raise ValueError('%s: no modes (d = 0). A limitation of the uniform layer: an object has at least one mode' % who)


def _map_leaf_pairs(
        func,         # (a leaf of the first tree, the leaf of the second at the same place) -> anything
        cores_tree,   # nested tuples, `levels` deep; the leaves are tuples themselves
        masks_tree,   # of the same nesting
        levels: int,
):  # the nested tuple of the results
    if levels == 0:
        return func(cores_tree, masks_tree)
    return tuple(_map_leaf_pairs(func, cores, masks, levels - 1) for cores, masks in zip(cores_tree, masks_tree))


@dataclass(frozen=True, eq=False)  # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand (a bare
class UT3Masks(common.ValueHashedMasks):  # eq=True would fail on arrays). See ValueHashedMasks.
    """Which slots of the padded rank edges of a uniform Tucker tensor train are *real*, that is, hold the tensor: two boolean arrays, ``True`` at a real slot. The rest is
    padding, where any number may stand.

    ``tucker_edge_mask[i]`` is about the edge between Tucker core ``i`` and TT core ``i``. ``tt_edge_mask[i]`` is about bond ``i``, to the left of TT core
    ``i``; the first and the last are the boundary legs::

        tt_edge_mask[0]      tt_edge_mask[1]           tt_edge_mask[d-1]          tt_edge_mask[d]
              ---------- G0 ------------------ ... ------------------ G(d-1) ----------
                         |                                            |
                         | tucker_edge_mask[0]                        | tucker_edge_mask[d-1]
                         |                                            |
                         B0                                           B(d-1)
                         |                                            |

    The rank of an edge is the number of its real slots, and may differ over the stack ``C``. The real slots are often the first ones, but need not
    be: after :py:meth:`direct_sum` there can be gaps. The mode sizes are not here: they are the ``shape`` that stands with the arrays.

    Limitation: there is at least one mode. An edge of rank 0 has a row without a real slot.

    The methods from :py:meth:`direct_sum` on are those of the arrays, under the same names: ``masks.reverse()`` are the masks of ``x.reverse()``.

    **Under** ``jax.jit`` masks are data or constants, as you choose:

    - Pass them as an argument, ``jax.jit(f)(x, masks)``, and one program serves all ranks at one set of padded widths. The values are not known inside, so
      masks that do not fit are not noticed there.
    - Use them from the enclosing scope, or as a static argument (``static_argnums``), and they are constants of the program. Masks made anew with the same
      entries are equal, with one hash, and do not compile it again; other ranks do.

    Masks given as numpy arrays are copied, and the copies cannot be written to. Masks on jax, as a compiled function returns them, stay there.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> x, masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> print(masks.tucker_edge_mask.astype(int))
    [[1 1 0]
     [1 1 1]
     [1 1 0]]
    >>> print(masks.tucker_ranks, masks.tt_ranks)
    [2 3 2] [1 2 2 1]

    Made by hand, from the ranks:

    >>> tucker_ranks, tt_ranks = np.array([2, 3, 2]), np.array([1, 2, 2, 1])
    >>> print(ut3.UT3Masks(np.arange(3) < tucker_ranks[:, None], np.arange(2) < tt_ranks[:, None]) == masks)
    True
    """
    tucker_edge_mask:  Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(n,)',   value='mn')]
    tt_edge_mask:      Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mr')]

    def __post_init__(self):
        # Masks on jax, traced ones among them, stay as they are. Of others READ-ONLY copies: the value key is cached on this frozen
        # holder, so an aliased writeable caller array mutated in place would leave a stale jit cache key.
        for _f in ('tucker_edge_mask', 'tt_edge_mask'):
            _m = getattr(self, _f)
            if not common.is_jax_ndarray(_m):
                _m = np.array(_m, copy=True)
                _m.setflags(write=False)
                object.__setattr__(self, _f, _m)
        self.validate()

    def validate(self) -> None:
        """Check that these can be the masks of one tensor train: boolean, with one ``d``, one stack, and a TT mask for each of ``d + 1`` bonds. Run when the
        object is made.
        """
        match_types(UT3Masks.validate, locals(), who='UT3Masks')
        _require_a_mode('UT3Masks', len(self.tucker_edge_mask))

    def __repr__(self) -> str:
        return 'UT3Masks(tucker_ranks=%s, tt_ranks=%s, n=%d, r=%d, stack_shape=%s)' % (
            common.ranks_in_words(self.tucker_edge_mask), common.ranks_in_words(self.tt_edge_mask), self.tucker_edge_mask.shape[-1],
            self.tt_edge_mask.shape[-1], self.stack_shape)

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
    ]:
        """The two arrays, ``(tucker_edge_mask, tt_edge_mask)``, as the backend's functions take them."""
        return self.tucker_edge_mask, self.tt_edge_mask

    def to_jax(self) -> 'UT3Masks':
        """The masks on jax. Inside a compiled function called with them they are data either way; outside, what they meet is computed on jax."""
        return UT3Masks(*common.tree_to_jax(self.data))

    def to_numpy(self) -> 'UT3Masks':
        """The masks on the host. Take them back with the arrays: numpy arrays read through masks on jax give results on jax, in its precision."""
        return UT3Masks(*(np.asarray(m) for m in self.data))

    @cached_property
    def tucker_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]:
        """The Tucker ranks: the number of real slots on each Tucker edge, per stack element."""
        return self.tucker_edge_mask.sum(axis=-1)

    @cached_property
    def tt_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:
        """The TT ranks: the number of real slots on each bond, the two boundary legs included, per stack element."""
        return self.tt_edge_mask.sum(axis=-1)

    @property
    def n(self) -> int:
        """The padded Tucker rank, the width of ``tucker_edge_mask``."""
        return self.tucker_edge_mask.shape[-1]

    @property
    def r(self) -> int:
        """The padded TT rank, the width of ``tt_edge_mask``."""
        return self.tt_edge_mask.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.tucker_edge_mask.shape[1:-1]

    # ---- each of these is the masks of the result of the method of its name on the supercores
    def direct_sum(
            self,
            other: Annotated[
                'UT3Masks',
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
    ) -> Annotated[
        'UT3Masks',
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n+ny,)',   value='mn⊕mny'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r+ry,)', value='mr⊕mry')
    ]:
        """The masks of ``x.direct_sum(y)``: on every edge the mask of ``x``, then that of ``y``. If the first is padded, the real slots have a gap.

        >>> import t3toolbox.uniform as ut3
        >>> x, x_masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> y, y_masks = ut3.zeros((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
        >>> print(x_masks.direct_sum(y_masks).tucker_edge_mask.astype(int))
        [[1 1 0 1 1]
         [1 1 1 1 1]
         [1 1 0 1 1]]
        """
        match_types(UT3Masks.direct_sum, locals())
        return UT3Masks(*ut3_masking.ut3_direct_sum_masks(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'UT3Masks',
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
    ) -> Annotated[
        'UT3Masks',
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n*ny,)',   value='mn⊗mny'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r*ry,)', value='mr⊗mry')
    ]:
        """The masks of ``x.elementwise_product(y)``, the Kronecker products of those of ``x`` and ``y``: slot ``j ny + k`` of an edge is real where slot ``j`` of ``x`` and slot ``k`` of ``y`` both are. If ``y`` is padded,
        the real slots have gaps.

        >>> import t3toolbox.uniform as ut3
        >>> x, x_masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> y, y_masks = ut3.zeros((4, 5, 6), (1, 2, 2), (1, 2, 2, 1))
        >>> print(x_masks.kronecker(y_masks).tucker_edge_mask.astype(int))
        [[1 0 1 0 0 0]
         [1 1 1 1 1 1]
         [1 1 1 1 0 0]]
        """
        match_types(UT3Masks.kronecker, locals())
        return UT3Masks(*ut3_masking.ut3_kronecker_masks(self.data, other.data))

    def direct_sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: the whole stack
    ) -> Annotated[
        'UT3Masks',
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+S+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+S+(q,)', value='mq')
    ]:  # S what is kept of C; m = k n, q = k r, k the elements summed
        """The masks of ``x.direct_sum_stack(axis)``: on every edge, those of the elements summed, end to end."""
        return UT3Masks(*ut3_masking.ut3_direct_sum_stack_masks(self.data, axis))

    def reverse(self) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ]:  # mm[i] = mn[d-1-i], mq[i] = mr[d-i]
        """The masks of ``x.reverse()``."""
        return UT3Masks(*ut3_masking.ut3_reverse_masks(self.data))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(e,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(e+1,)+C+(r,)', value='mq')
    ]:  # e = stop - start; mm[i] = mn[start+i], mq[i] = mr[start+i]
        """The masks of ``x.segment(start, stop)``: those of the Tucker edges at its sites, and of the bonds ``start, ..., stop``, one more."""
        return UT3Masks(*ut3_masking.ut3_segment_masks(self.data, start, stop, 'UT3Masks.segment'))

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3Masks'],  # in order, with one stack and one n, r
    ) -> 'UT3Masks':
        """The masks of the pieces joined. The pieces are stored at one set of widths ``n``, ``r``, or the join is refused, ``ValueError``;
        :py:meth:`widened` widens them first.

        Where two pieces meet, slot ``k`` of one leg is joined with slot ``k`` of the other. So the two legs must have the same real slots, and not only the
        same number of them; ``ValueError`` otherwise.
        """
        pieces = _pieces(UT3Masks, pieces, 'UT3Masks.concatenate')
        return UT3Masks(*ut3_masking.ut3_concatenate_masks([m.data for m in pieces], 'UT3Masks.concatenate'))

    def widened(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The masks of ``x.widened(n, r)``: the new slots come last and are not real. ``None`` keeps a width."""
        return UT3Masks(*ut3_masking.ut3_widened_masks(self.data, n=n, r=r))

    def augmented(
            self,
            tucker_ranks: Union[
                Annotated[Sequence[int], Spec(len='d')],
                Annotated[NDArray, Spec(tags='int', shape='(d,)+S')]
            ],  # of the result, at least self.tucker_ranks; one per mode, S = (), or one per mode and stack element, S = C
            tt_ranks: Union[
                Annotated[Sequence[int], Spec(len='d+1')],
                Annotated[NDArray, Spec(tags='int', shape='(d+1,)+T')]
            ],  # of the result, at least self.tt_ranks; one per bond, T = (), or one per bond and stack element, T = C
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)')
    ]:  # m = n, q = r, the widths asked for; the real slots of self, and on every edge the new ones right after the last of them
        """Masks of larger ranks: these real slots and more, for a T3 that is padded with zeros to go on at the new ranks.

        On every edge the new slots follow the last real one, and gaps are not filled: ``1 1 . 1 . .`` at rank 4 is ``1 1 . 1 1 .``. If there is no room, ``ValueError`` says
        what width is needed. For another pattern make the masks yourself, ``UT3Masks(tucker_edge_mask, tt_edge_mask)``. Call it outside ``jit``, between
        compiled programs, since its errors read the masks. The masks it returns can be data of a compiled function like any others: at the same widths it is not compiled again.

        **Set the old padding of the arrays to zero first**, with :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply_masks` and the old masks. Then the tensor is the
        same through the new masks. Without it, what the padding held becomes part of the tensor, and there is no error.

        Lower ranks raise ``ValueError``: :py:func:`~t3toolbox.uniform.tucker_tensor_train.t3svd` rounds. Modes with one mask and one new rank get one mask, so tied Tucker
        factors stay tied.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> new_masks = masks.augmented((3, 4, 3), (1, 3, 3, 1), n=4, r=3)
        >>> y = ut3.apply_masks(x, masks).widened(n=4, r=3)                       # zeros in the padding, and room
        >>> print(new_masks.tucker_ranks, new_masks.tt_ranks, np.allclose(ut3.to_dense(y, new_masks), ut3.to_dense(x, masks)))
        [3 4 3] [1 3 3 1] True
        """
        match_types(UT3Masks.augmented, locals())
        return UT3Masks(*ut3_masking.ut3_augment_masks(self.data, tucker_ranks, tt_ranks, n=n, r=r))

    def narrowed(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at most self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at most self.r (None: self.r)
    ) -> Annotated[
        'UT3Masks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # m = n, q = r, the widths asked for; the same real slots
        """The masks of ``x.narrowed(n, r)``: the last slots of every edge dropped. ``None`` keeps a width.

        If one of those slots is real, ``ValueError``: dropping it would change the tensor.
        """
        for name, new, mask in (('n', n, self.tucker_edge_mask), ('r', r, self.tt_edge_mask)):
            if new is not None and not 0 <= new <= mask.shape[-1]:
                raise ValueError('UT3Masks.narrowed: %s=%d must be between 0 and the present width %d' % (name, new, mask.shape[-1]))
            if new is not None and mask[..., new:].any():
                raise ValueError('UT3Masks.narrowed: %s=%d drops real slots; the last one is slot %d'
                                 % (name, new, np.flatnonzero(mask.reshape(-1, mask.shape[-1]).any(axis=0))[-1]))
        return UT3Masks(self.tucker_edge_mask[..., :n], self.tt_edge_mask[..., :r])

    def unstack(self):  # a nested tuple shaped like C of UT3Masks without a stack
        """The masks of the elements of the stack, in a nested tuple of its shape: those of ``x.unstack()``."""
        return _map_leaf_pairs(lambda masks, _: UT3Masks(*masks), *(ut3_masking.ut3_unstack_masks(self.data),) * 2, len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # nested tuples or lists of UT3Masks, with or without a stack, of one n and r
    ) -> 'UT3Masks':
        """The inverse of :py:meth:`unstack`: from a nested tuple of masks, of one ``d``, ``n`` and ``r``, the masks of the stack. The ranks may differ from
        element to element.
        """
        sizes = {(len(m.tucker_edge_mask), m.n, m.r, m.stack_shape) for m in _all_of(UT3Masks, tree, 'UT3Masks.stack')}
        if len(sizes) > 1:
            raise ValueError('UT3Masks.stack: the elements must have one d, n, r and stack; got %s. Widen the narrower ones first: masks.widened(n=, r=)' % sorted(sizes))
        return UT3Masks(*ut3_masking.ut3_stack_masks(stacking.apply_func_to_leaf_subtrees(tree, lambda m: m.data, None)))


@dataclass(frozen=True, eq=False)  # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand
class UT3FrameMasks(common.ValueHashedMasks):
    """The masks of a uniform frame: which slots of its padded edges are *real*, that is, hold the frame. The rest is padding.

    A frame has four kinds of edges: a bond of the train is a ``left`` or a ``right`` edge, and an edge between a TT core and a Tucker core a ``down``
    or an ``up`` edge, by the family of cores it belongs to. There is a row of booleans for each edge, ``True`` where a slot is real: ``d`` rows of
    ``down`` and ``up``, and ``d + 1`` of ``left`` and ``right``.

    An entry of a core is real where the slot of each of its legs is::

        D[i]            down[i]  x  mode i
        U[i]            left[i]  x  up[i]    x  right[i+1]
        L[i]            left[i]  x  down[i]  x  left[i+1]
        R[i]            right[i] x  down[i]  x  right[i+1]

        V[i], Vc[i]     up[i]    x  mode i
        H[i], Hc[i]     left[i]  x  down[i]  x  right[i+1]

    The last two are the coordinates of a tangent vector or a covector and the centers of a point, which have no masks of their own. For example,
    ``L[i]`` seen along its two bonds, for ``rL = 4``::

                          left[i+1]:   T   T   F   T
                                     +---------------
            left[i]:   T             | r   r   .   r          r  real
                       F             | .   .   .   .          .  not real: any number may be there
                       T             | r   r   .   r
                       T             | r   r   .   r

    The real slots need not come first. They may differ from element to element of the stack ``C``, and so may the ranks.

    Limitation: there is at least one mode. An edge of rank 0 has a row without a real slot.

    You rarely make one by hand: masks come with the frame, from :py:func:`~t3toolbox.uniform.tangent_vectors.orthogonal_representations` for one. Under
    ``jax.jit`` they are data as an argument, and constants from the enclosing scope, as :py:class:`~t3toolbox.uniform.masks.UT3Masks` are.
    Masks given as numpy arrays are copied, and cannot be written to; masks on jax stay there. Two objects with the same entries are equal and have one hash.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> print(masks.down_mask.astype(int).tolist(), masks.down_ranks)
    [[1, 1, 0], [1, 1, 1], [1, 1, 0]] [2 3 2]
    >>> print(masks.left_ranks, masks == ut3.UT3FrameMasks(*masks.data))
    [1 2 2 1] True
    """
    down_mask:         Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(nD,)',   value='mnD')]
    up_mask:           Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(nU,)',   value='mnU')]
    frame_left_mask:   Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')]
    frame_right_mask:  Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')]

    def __post_init__(self):
        # Masks on jax, traced ones among them, stay as they are. Of others READ-ONLY copies: the value key is cached on this frozen
        # holder, so an aliased writeable caller array mutated in place would leave a stale jit cache key.
        for _f in ('down_mask', 'up_mask', 'frame_left_mask', 'frame_right_mask'):
            _m = getattr(self, _f)
            if not common.is_jax_ndarray(_m):
                _m = np.array(_m, copy=True)
                _m.setflags(write=False)
                object.__setattr__(self, _f, _m)
        self.validate()

    def validate(self) -> None:
        """Check that the arrays are the masks of one frame: boolean, with one ``d`` and one stack, and ``d + 1`` rows of left and right masks. Runs
        when one is made."""
        match_types(UT3FrameMasks.validate, locals(), who='UT3FrameMasks')
        _require_a_mode('UT3FrameMasks', len(self.down_mask))

    def __repr__(self) -> str:
        return 'UT3FrameMasks(%s, %s, stack_shape=%s)' % (
            ', '.join('%s_ranks=%s' % (edge, common.ranks_in_words(m)) for edge, m in zip(('down', 'up', 'left', 'right'), self.data)),
            ', '.join('%s=%d' % (width, m.shape[-1]) for width, m in zip(('nD', 'nU', 'rL', 'rR'), self.data)), self.stack_shape)

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ]:
        """The four arrays, ``(down_mask, up_mask, frame_left_mask, frame_right_mask)``, as the backend's functions take them."""
        return self.down_mask, self.up_mask, self.frame_left_mask, self.frame_right_mask

    def to_jax(self) -> 'UT3FrameMasks':
        """The masks on jax. Inside a compiled function called with them they are data either way; outside, what they meet is computed on jax."""
        return UT3FrameMasks(*common.tree_to_jax(self.data))

    def to_numpy(self) -> 'UT3FrameMasks':
        """The masks on the host. Take them back with the arrays: numpy arrays read through masks on jax give results on jax, in its precision."""
        return UT3FrameMasks(*(np.asarray(m) for m in self.data))

    @cached_property
    def down_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]:
        """The number of real slots on each down edge."""
        return self.down_mask.sum(axis=-1)

    @cached_property
    def up_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]:
        """The number of real slots on each up edge."""
        return self.up_mask.sum(axis=-1)

    @cached_property
    def left_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:
        """The number of real slots on each left edge, bond by bond."""
        return self.frame_left_mask.sum(axis=-1)

    @cached_property
    def right_ranks(self) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:
        """The number of real slots on each right edge, bond by bond."""
        return self.frame_right_mask.sum(axis=-1)

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.down_mask.shape[1:-1]

    # ---- each of these is the masks of the result of the method of its name on the arrays of a frame, or of what stands at it
    def reverse(self) -> Annotated[
        'UT3FrameMasks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(sR,)', value='msR')
    ]:  # mmD[i] = mnD[d-1-i], mmU[i] = mnU[d-1-i], msL[i] = mrR[d-i], msR[i] = mrL[d-i]
        """The masks of ``frame.reverse()``, and of what stands at the frame: the rows in the opposite order, left and right exchanged."""
        return UT3FrameMasks(*ufv_masking.ufv_frame_reverse_masks(self.data))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3FrameMasks',
        Spec(properties='prefix masks if self'),
        Spec(name='down_mask',        tags='bool', shape='(e,)+C+(mD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(e,)+C+(mU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(e+1,)+C+(sL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(e+1,)+C+(sR,)', value='msR')
    ]:  # e = stop - start; mmD[i] = mnD[start+i], and so mmU, msL, msR
        """The masks of ``frame.segment(start, stop)``, and of that piece of what stands at the frame: ``down`` and ``up`` at its modes, ``left`` and
        ``right`` at its bonds, one more than the modes."""
        return UT3FrameMasks(*ufv_masking.ufv_segment_masks(self.data, start, stop, 'UT3FrameMasks.segment'))

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3FrameMasks'],  # in order, with one stack and one nD, nU, rL, rR
    ) -> 'UT3FrameMasks':
        """The masks of pieces joined end to end. The pieces are stored at one set of widths ``nD, nU, rL, rR``, or the join is refused, ``ValueError``;
        :py:meth:`widened` widens them first.

        At a seam slot ``k`` of one piece meets slot ``k`` of the next, so the same slots must be real in both; otherwise ``ValueError``. The number
        of them is not enough: ``[1, 0, 1]`` does not fit ``[1, 1, 0]``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> frame, masks = ut3.random_orthogonal_frame((5, 6, 7), (2, 3, 2), (1, 2, 3, 1))
        >>> a, b, c = (masks.segment(i, i + 1) for i in range(3))
        >>> print(ut3.UT3FrameMasks.concatenate([a, b, c]) == masks)
        True
        >>> ut3.UT3FrameMasks.concatenate([a, c]) # Error! rank 2 meets rank 3  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError
        """
        pieces = _pieces(UT3FrameMasks, pieces, 'UT3FrameMasks.concatenate')
        return UT3FrameMasks(*ufv_masking.ufv_concatenate_masks([m.data for m in pieces], 'UT3FrameMasks.concatenate'))

    def widened(
            self,
            nD:  Optional[int] = None,  # the padded down width of the result,  at least the present one (None: the present one)
            nU:  Optional[int] = None,  # the padded up width of the result,    at least the present one (None: the present one)
            rL:  Optional[int] = None,  # the padded left width of the result,  at least the present one (None: the present one)
            rR:  Optional[int] = None,  # the padded right width of the result, at least the present one (None: the present one)
    ) -> Annotated[
        'UT3FrameMasks',
        Spec(properties='squashed if self, prefix masks if self'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(sR,)', value='msR')
    ]:  # mD = nD, mU = nU, sL = rL, sR = rR, the widths asked for; the same real slots
        """The masks of ``frame.widened(nD, nU, rL, rR)``, and of what stands at the frame: the new slots come last and are not real. ``None`` keeps a
        width. The modes have no mask, so there is no ``N`` here.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> frame, masks = ut3.random_orthogonal_frame((5, 6, 7), (2, 3, 2), (1, 2, 3, 1))
        >>> wide = masks.widened(rL=6)
        >>> print(masks.frame_left_mask.shape, wide.frame_left_mask.shape, wide.left_ranks)
        (4, 3) (4, 6) [1 2 3 1]
        """
        return UT3FrameMasks(*ufv_masking.ufv_widened_masks(self.data, nD, nU, rL, rR))

    def unstack(self):  # a nested tuple shaped like C of UT3FrameMasks without a stack
        """The masks of the elements of ``frame.unstack()``: a nested tuple of the shape of the stack ``C``."""
        return _map_leaf_pairs(lambda masks, _: UT3FrameMasks(*masks), *(ufv_masking.ufv_unstack_masks(self.data),) * 2, len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # nested tuples or lists of UT3FrameMasks, with or without a stack, of one nD, nU, rL, rR
    ) -> 'UT3FrameMasks':
        """The masks of a stack of frames, from a nested tuple of the masks of each; the inverse of :py:meth:`unstack`. They must have the same
        widths, but the real slots, and so the ranks, may differ."""
        sizes = {tuple(a.shape for a in m.data) for m in _all_of(UT3FrameMasks, tree, 'UT3FrameMasks.stack')}
        if len(sizes) > 1:
            raise ValueError('UT3FrameMasks.stack: the elements must have one d, one nD, nU, rL, rR and one stack; got masks of the shapes %s' % sorted(sizes))
        return UT3FrameMasks(*ufv_masking.ufv_stack_masks(stacking.apply_func_to_leaf_subtrees(tree, lambda m: m.data, None)))


def _manifold_ranks(
        shape:         Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # per mode, or HOST int (d,)+C
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  # per bond, or HOST int (d+1,)+C
        stack_shape:   Annotated[Tuple[int, ...], Spec(value='C')],
        sharing:       Optional[Annotated[Sequence, Spec(len='d')]],               # a hashable group label per mode
        who:           str,

        old_ranks: Optional[
            Tuple[
                Annotated[NDArray, Spec(name='tucker', tags='HOST int', shape='(d,)+C')],
                Annotated[NDArray, Spec(name='tt',     tags='HOST int', shape='(d+1,)+C')],
            ]
        ] = None,  # those of the old point, below which no rank is lowered
) -> Tuple[Union[Sequence[int], NDArray], Union[Sequence[int], NDArray]]:          # in the forms given, if a manifold has them
    """:py:func:`~t3toolbox.backend.algebra.ranks.manifold_ranks` of ranks each given per mode or per mode and stack element."""
    n, r = np.asarray(tucker_ranks), np.asarray(tt_ranks)
    if n.ndim == 1 and r.ndim == 1 and (old_ranks is None or not stack_shape):
        return ranks.manifold_ranks(shape, tuple(tucker_ranks), tuple(tt_ranks), sharing, who, *((tuple(k.tolist()) for k in old_ranks) if old_ranks else ()))
    full = lambda a: np.broadcast_to(a.reshape(a.shape + (1,) * (1 + len(stack_shape) - a.ndim)), a.shape[:1] + tuple(stack_shape))
    return ranks.manifold_ranks(shape, full(n), full(r), sharing, who, *(old_ranks or ()))


if common.jax_available:
    import jax

    # Masks by themselves are data, their arrays leaves: a function of (supercores, masks) is one program for every rank pattern. In
    # the aux of the class above, and as a static argument, they are constants, a key by value.
    jax.tree_util.register_pytree_node(
        UT3Masks,
        lambda m: (m.data, None),
        lambda _, arrays: common._rebuilt(UT3Masks, arrays, dict(tucker_edge_mask=arrays[0], tt_edge_mask=arrays[1])),
    )
    jax.tree_util.register_pytree_node(
        UT3FrameMasks,
        lambda m: (m.data, None),
        lambda _, arrays: common._rebuilt(UT3FrameMasks, arrays, dict(zip(('down_mask', 'up_mask', 'frame_left_mask', 'frame_right_mask'), arrays))),
    )
