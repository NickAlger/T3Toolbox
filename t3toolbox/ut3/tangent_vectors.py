# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames, points and tangent vectors of the uniform layer: :py:class:`UT3FrameSupercores`, :py:class:`UT3BasePointSupercores`,
:py:class:`UT3TangentSupercores`, and the functions of them and the frame's masks. The public names are in :py:mod:`t3toolbox.ut3`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, NoReturn, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform_tangent_vectors import UT3FrameMasks
from t3toolbox.ut3.tucker_tensor_train import UT3Masks, UT3Supercores, _given as _given_of_t3, _map_leaves

if common.jax_available:
    import jax

__all__ = ['UT3FrameSupercores', 'UT3FrameMasks', 'UT3BasePointSupercores', 'UT3TangentSupercores', 'UT3CotangentSupercores',
           'orthogonal_representations', 'tangent_to_dense', 'tangent_add', 'cotangent_add', 'stack_tangents', 'gauged']


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3FrameSupercores(common.ExplicitEquality):
    """The arrays of a uniform frame: the four families of :py:class:`~t3toolbox.tangent_vectors.T3Frame`, each padded and stacked into one supercore,
    and the ``shape`` of the tensors. A frame only with a :py:class:`UT3FrameMasks`, which says which slots of its four kinds of edges are in use.

    The mode index ``d`` leads, then the stack ``C``. What is in a slot that is not in use is arbitrary."""
    down_tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')]
    up_tt_supercore:        Annotated[NDArray, Spec(shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')]
    left_tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')]
    right_tt_supercore:     Annotated[NDArray, Spec(shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')]
    shape:                  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one width for each kind of edge, and ``shape`` within the padded ``N``."""
        match_types(UT3FrameSupercores.validate, locals(), who='UT3FrameSupercores')

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3FrameSupercores(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)' % (self.shape, self.N, self.nD, self.nU, self.rL, self.rR, ss)

    @property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    ]:
        """The four arrays, ``(down, up, left, right)``, as the backend's functions take them."""
        return self.down_tucker_supercore, self.up_tt_supercore, self.left_tt_supercore, self.right_tt_supercore

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.down_tucker_supercore.shape[0]

    @property
    def N(self) -> int:
        """The padded mode size."""
        return self.down_tucker_supercore.shape[-1]

    @property
    def nD(self) -> int:
        """The padded down rank."""
        return self.down_tucker_supercore.shape[-2]

    @property
    def nU(self) -> int:
        """The padded up rank."""
        return self.up_tt_supercore.shape[-2]

    @property
    def rL(self) -> int:
        """The padded left rank."""
        return self.left_tt_supercore.shape[-1]

    @property
    def rR(self) -> int:
        """The padded right rank."""
        return self.right_tt_supercore.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.down_tucker_supercore.shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UT3FrameSupercores':
        return UT3FrameSupercores(*(common.to_jax(A) for A in self.supercores), self.shape)

    def to_numpy(self) -> 'UT3FrameSupercores':
        return UT3FrameSupercores(*(common.to_numpy(A) for A in self.supercores), self.shape)

    def copy(self) -> 'UT3FrameSupercores':
        return UT3FrameSupercores(*(A.copy() for A in self.supercores), self.shape)

    # ---- the masks have the same method
    def reverse(self) -> Annotated[
        'UT3FrameSupercores',
        Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 value='(M[0],...,M[d-1])')
    ]:  # M[i] = N[d-1-i], mD = nD, mU = nU, sL = rR, sR = rL
        """The frame of the tensors with the modes in the other order: the cores in the other order, left and right exchanged, so an orthonormal frame gives an
        orthonormal one. The masks: :py:meth:`UT3FrameMasks.reverse`."""
        return UT3FrameSupercores(*ufv_operations.ufv_frame_reverse(self.supercores), self.shape[::-1])

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3FrameSupercores',
        Spec(name='down_tucker_supercore', shape='(e,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',       shape='(e,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(e,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(e,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 len='e')
    ]:  # e = stop - start; M[i] = N[start+i]; the widths stay
        """The piece at the sites ``start, ..., stop - 1``. Its boundary legs are the cut bonds. The masks: :py:meth:`UT3FrameMasks.segment`."""
        return UT3FrameSupercores(*ufv_operations.ufv_segment(self.supercores, start, stop), self.shape[start:stop])

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3FrameSupercores'],  # in order, with one stack
    ) -> 'UT3FrameSupercores':                       # the joined frame, at the largest widths of the pieces
        """The pieces joined end to end; the inverse of :py:meth:`segment`. The masks: :py:meth:`UT3FrameMasks.concatenate`, which refuses a seam whose
        slots in use differ."""
        pieces = list(pieces)
        return UT3FrameSupercores(*ufv_operations.ufv_concatenate([f.supercores for f in pieces]), tuple(N_i for f in pieces for N_i in f.shape))

    def unstack(self):  # a nested tuple shaped like C of UT3FrameSupercores without a stack
        """The elements of the stack, in a nested tuple of its shape. The masks: :py:meth:`UT3FrameMasks.unstack`."""
        return _map_leaves(lambda cores: UT3FrameSupercores(*cores, self.shape), ufv_operations.ufv_unstack(self.supercores), len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # a nested tuple of UT3FrameSupercores, of one shape and one N, nD, nU, rL, rR
    ) -> 'UT3FrameSupercores':
        """The inverse of :py:meth:`unstack`. The masks: :py:meth:`UT3FrameMasks.stack`; the ranks may differ from element to element."""
        shape = _one_layout(tree, 'UT3FrameSupercores.stack', lambda f: f)
        return UT3FrameSupercores(*ufv_operations.ufv_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda f: f.supercores, None)), shape)


def _one_layout(tree, who, frame_of):
    """The shape that the frames of the leaves share, checked with their widths."""
    layouts = set()
    stacking.apply_func_to_leaf_subtrees(tree, lambda x: layouts.add((frame_of(x).shape, frame_of(x).N, frame_of(x).nD, frame_of(x).nU, frame_of(x).rL,
                                                                      frame_of(x).rR)), None)
    if len(layouts) != 1:
        raise ValueError('%s: the elements must have one shape and one N, nD, nU, rL, rR; got %s' % (who, sorted(layouts)))
    return next(iter(layouts))[0]


class _AtFrame(common.ExplicitEquality):
    """A frame's arrays, and a pair of arrays in its ``2d`` slots: what a point, a vector and a covector share. The masks of all of it are the frame's. Not
    public. Each method that returns one returns one of its own class."""
    _pair_name = 'coordinates'  # the field that holds the pair

    @property
    def _pair(self) -> Tuple[NDArray, NDArray]:
        return getattr(self, self._pair_name)

    def __post_init__(self):
        if isinstance(self._pair, list):
            object.__setattr__(self, self._pair_name, tuple(self._pair))
        self.validate()

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        """The mode sizes of the tensor."""
        return self.frame.shape

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='S')]:
        """The whole stack: of vectors at one frame, ``K``, then of frames, ``C``."""
        return self._pair[0].shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax((self.frame.supercores, self._pair))

    def to_jax(self):
        return type(self)(self.frame.to_jax(), tuple(common.to_jax(A) for A in self._pair))

    def to_numpy(self):
        return type(self)(self.frame.to_numpy(), tuple(common.to_numpy(A) for A in self._pair))

    def copy(self):
        return type(self)(self.frame.copy(), tuple(A.copy() for A in self._pair))

    # ---- the masks have the same method
    def reverse(self):
        """At the reversed frame, :py:meth:`UT3FrameSupercores.reverse`. The masks: :py:meth:`UT3FrameMasks.reverse`."""
        return type(self)(self.frame.reverse(), ufv_operations.ufv_coordinates_reverse(self._pair))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ):
        """The piece at the sites ``start, ..., stop - 1``, at the frame's piece. The masks: :py:meth:`UT3FrameMasks.segment`."""
        frame, pair = utv_operations.utv_segment(self.frame.supercores, self._pair, start, stop)
        return type(self)(UT3FrameSupercores(*frame, self.shape[start:stop]), pair)

    @classmethod
    def concatenate(
            cls,
            pieces: Sequence,  # of this class, in order, with one stack
    ):
        """The pieces joined end to end, at their largest widths; the inverse of :py:meth:`segment`. A join does not keep the gauge. The masks:
        :py:meth:`UT3FrameMasks.concatenate`."""
        pieces = [cls._of_this_class(v, 'concatenate') for v in pieces]
        frame, pair = utv_operations.utv_concatenate([(v.frame.supercores, v._pair) for v in pieces])
        return cls(UT3FrameSupercores(*frame, tuple(N_i for v in pieces for N_i in v.shape)), pair)

    def unstack(self):  # a nested tuple shaped like C
        """The elements of the stack ``C`` of frames, in a nested tuple of its shape, each with the stack ``K``. The masks: :py:meth:`UT3FrameMasks.unstack`."""
        return _map_leaves(lambda leaf: type(self)(UT3FrameSupercores(*leaf[0], self.shape), leaf[1]),
                           utv_operations.utv_unstack_frame_stack(self.frame.supercores, self._pair), len(self.frame.stack_shape))

    @classmethod
    def stack(
            cls,
            tree,  # a nested tuple of objects of this class, of one shape, one N, nD, nU, rL, rR and one K
    ):
        """The inverse of :py:meth:`unstack`. The masks: :py:meth:`UT3FrameMasks.stack`; the ranks may differ from element to element."""
        shape = _one_layout(tree, cls.__name__ + '.stack', lambda v: cls._of_this_class(v, 'stack').frame)
        frame, pair = utv_operations.utv_stack_frame_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda v: (v.frame.supercores, v._pair), None))
        return cls(UT3FrameSupercores(*frame, shape), pair)

    @classmethod
    def _of_this_class(cls, v, who):
        if type(v) is not cls:
            raise TypeError('%s.%s takes objects of this class; got a %s' % (cls.__name__, who, type(v).__name__))
        return v


class _Coordinates(_AtFrame):
    """What a vector and a covector share: a stack ``K`` of them at one frame, and the operations of a vector space that need no masks. Not public."""
    _sum = None  # the name of the function that adds two

    def __repr__(self) -> str:
        return '%s(%r, tangent_stack_shape=%s)' % (type(self).__name__, self.frame, self.tangent_stack_shape)

    @property
    def tangent_stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K')]:
        """The stack ``K`` at one frame."""
        return self.stack_shape[:len(self.stack_shape) - len(self.frame.stack_shape)]

    @classmethod
    def zeros(
            cls,
            frame:  UT3FrameSupercores,
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),
    ):
        """Zeros in the slots of ``frame``."""
        xnp, _, _ = common.get_backend(True, frame.contains_jax)
        full = (frame.d,) + tuple(stack) + frame.stack_shape
        return cls(frame, tuple(xnp.zeros(full + slot, dtype=frame.up_tt_supercore.dtype) for slot in ((frame.nU, frame.N), (frame.rL, frame.nD, frame.rR))))

    # ---- the frame and the masks stay the same
    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):
        """Times a number, the same one for all of a stack."""
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.ndim(s) != 0:
            raise TypeError('%s times a number; got %s of shape %s' % (type(self).__name__, type(s).__name__, getattr(s, 'shape', None)))
        return type(self)(self.frame, corewise.corewise_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):
        """Times ``1/s``."""
        return self * (1.0 / s)

    def __neg__(self):
        return self * (-1.0)

    def _refuse_sum(self, other) -> NoReturn:
        raise TypeError('The sum of two is ut3.%s(u, v, masks), and the difference ut3.%s(u, -v, masks): they must be at one frame, and the masks say which slots '
                        'of the two frames are to be equal.' % (self._sum, self._sum))

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_sum

    def sum_tangents(
            self,
            axis: Union[None, int, Sequence[int]] = None,  # one or several of the axes of K; None: all
    ):
        """The sum over the stack ``K``, or over some of its axes."""
        return type(self)(self.frame, utv_operations.utv_sum_tangent_stack(self.coordinates, len(self.tangent_stack_shape), axis))

    def unstack_tangents(self):  # a nested tuple shaped like K
        """The elements of the stack ``K``, in a nested tuple of its shape, all at the one frame. :py:func:`stack_tangents` is the inverse."""
        return _map_leaves(lambda pair: type(self)(self.frame, pair), utv_operations.utv_unstack_tangent_stack(self.frame.supercores, self.coordinates),
                           len(self.tangent_stack_shape))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3BasePointSupercores(_AtFrame):
    """The arrays of a point ``x`` with a frame at it: the frame's, and the centers ``(Vc, Hc)``, one for each of its ``2d`` slots. Each center, alone in
    its slot of the frame, gives ``x``. The centers stand where the coordinates of a tangent vector do, and are read through the frame's masks as those are.

    :py:func:`orthogonal_representations` makes one from a :py:class:`~t3toolbox.ut3.UT3Supercores`."""
    frame: UT3FrameSupercores
    centers: Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _pair_name = 'centers'

    def validate(self) -> None:
        """Check that the centers fit the frame's slots, with the frame's stack."""
        match_types(UT3BasePointSupercores.validate, locals(), who='UT3BasePointSupercores')

    def __repr__(self) -> str:
        return 'UT3BasePointSupercores(%r)' % (self.frame,)

    def as_tangent(
            self: Annotated['UT3BasePointSupercores', Spec(frame='F')],
    ) -> Annotated['UT3TangentSupercores', Spec(frame='F')]:
        """The point as a tangent vector at its own frame, gauged: ``Hc[d-1]`` in the last slot, zeros in the others. With ``v`` a tangent vector there,
        ``ut3.tangent_add(p.as_tangent(), v, masks)`` has the tensor ``x + v``."""
        return UT3TangentSupercores(self.frame, ufv_operations.ufv_point_coordinates(self.centers))


@dataclass(frozen=True, eq=False, repr=False)
class UT3TangentSupercores(_Coordinates):
    """The arrays of a uniform tangent vector: a frame's, and coordinates ``(V, H)`` in its slots. ``V[i]`` stands on the frame's up edge and the mode,
    ``H[i]`` on its left, down and right edges, so the masks of a tangent vector are its frame's, the same for a whole stack ``K`` of vectors at a frame.

    The coordinates alone determine no tensor: at another frame the same numbers are another vector."""
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _sum = 'tangent_add'

    def validate(self) -> None:
        """Check that the coordinates fit the frame's slots, with a stack that ends with the frame's."""
        match_types(UT3TangentSupercores.validate, locals(), who='UT3TangentSupercores')


@dataclass(frozen=True, eq=False, repr=False)
class UT3CotangentSupercores(_Coordinates):
    """The arrays of a covector at a uniform frame, such as the gradient of a function of the tensor: a frame's, and coordinates ``(V, H)`` in its slots. Its value at a tangent
    vector is :py:func:`tangent_pair`. The masks are the frame's."""
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _sum = 'cotangent_add'

    def validate(self) -> None:
        """Check that the coordinates fit the frame's slots, with a stack that ends with the frame's."""
        match_types(UT3CotangentSupercores.validate, locals(), who='UT3CotangentSupercores')


def _given(frame: UT3FrameSupercores, masks: Union[UT3FrameMasks, None]) -> UT3FrameMasks:
    """The masks, or for ``None`` those on which every slot is in use."""
    if masks is not None:
        return masks
    d, C = frame.d, frame.stack_shape
    return UT3FrameMasks(*(np.ones((length,) + C + (width,), dtype=bool)
                           for length, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def _masked(v: UT3TangentSupercores, masks: Union[UT3FrameMasks, None]):
    """The frame's four supercores and the coordinates of ``v``, zero at the slots that are not in use."""
    return utv_operations.utv_apply_masks(v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data)


def _require_equal_frames(frame_a, masks_a, frame_b, masks_b, who):
    """Safe mode: the two frames, of one structure (the parse), are equal at the slots in use."""
    if frame_a is frame_b and all(a is b for a, b in zip(masks_a, masks_b)):
        return
    if not safety.frames_equal_or_skip(*(ufv_masking.ufv_apply_frame_masks(f.supercores, f.shape, m) for f, m in ((frame_a, masks_a), (frame_b, masks_b)))):
        raise ValueError('%s: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this '
                         'numerical check.' % who)


def _require_orthogonal_frame(frame, masks, who):
    """Safe mode: the frame is orthonormal at the slots in use, every element of the stack."""
    if safety.checks_active(frame.supercores):
        residual = ufv_operations.ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks)
        safety.require((residual <= safety.effective_rtol(frame.supercores)).all(),
                       '%s requires an orthonormal frame, and at the slots that the masks say are in use this one is not (the largest deviation is %.1e). Are '
                       'the masks those of this frame? To skip this check, run in unsafe mode (safety.unsafe()).' % (who, residual.max()))


def orthogonal_representations(
        x:      Annotated[UT3Supercores, Spec(point='X', properties='orthogonal(tt[d-1]) if already_left_orthogonal')],
        masks:  Union[UT3Masks, None],           # x's; required; None: every slot is in use

        already_left_orthogonal:  bool = False,  # x is left-orthogonal already, as t3svd returns it: skip that sweep
) -> Tuple[
    Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
    Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
]:  # at the widths nD = min(n, N), nU = min(nD, r r), rL = rR = r of x
    """The point ``x`` with an orthonormal frame at it, and the masks of the frame. The masks read all that is at the point, its centers and the coordinates of its
    tangent vectors; the masks of ``x`` are for ``x`` only.

    The slots in use come first on every edge, but on the two boundary legs, ``left[0]`` and ``right[d]``, which keep those of ``x``.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.orthogonal_representations(x, x_masks)
    >>> print(p.frame)
    UT3FrameSupercores(shape=(5, 6, 7), N=7, nD=3, nU=3, rL=2, rR=2)
    >>> V, H = (np.zeros_like(A) for A in p.centers)
    >>> H[1] = p.centers[1][1]                                         # one center in its slot: the point itself
    >>> v = ut3.UT3TangentSupercores(p.frame, (V, H))
    >>> print(np.allclose(ut3.tangent_to_dense(v, masks), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(orthogonal_representations, locals())
    safety.check_numerical_properties(orthogonal_representations, locals())
    frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(
        x.supercores, x.shape, _given_of_t3(x, masks).data, already_left_orthogonal=already_left_orthogonal)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, x.shape), centers), UT3FrameMasks(*frame_masks)


def tangent_to_dense(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(rL,) if left_open]+(N[0],...,N[d-1])+[(rR,) if right_open]')]:
    """The dense tensor of a tangent vector: the sum of the ``2d`` networks in which one core of the frame gives way to a coordinate.

    Its boundary legs are the frame's ``left[0]`` and ``right[d]``. A leg is closed with ones, or with a given vector whose entry ``k`` closes slot ``k``, one
    for all or one per frame; ``'open'`` makes it an axis, zero at the slots that are not in use (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))
    >>> T = ut3.tangent_to_dense(v, masks, left_boundary='open')
    >>> print(T.shape, np.allclose(T.sum(axis=0), ut3.tangent_to_dense(v, masks)))
    (3, 5, 6, 7) True
    """
    match_types(tangent_to_dense, locals())
    frame, coordinates = _masked(v, masks)
    return utv_operations.utv_to_dense(frame, coordinates, v.shape, left_boundary, right_boundary)



def tangent_add(
        u:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
) -> Annotated[UT3TangentSupercores, Spec(frame='F')]:
    """The sum of two tangent vectors at one frame, or of two stacks of them, one by one. Its frame is that of ``u``, and the masks stay the same.

    That the two frames are equal at the slots in use is checked in safe mode; what the other slots hold does not matter. The difference is
    ``tangent_add(u, -v, masks)``.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> u, v = (ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers)) for _ in range(2))
    >>> w = ut3.tangent_add(u, 2.0 * v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(u, masks) + 2.0 * ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_add, locals())
    safety.check_numerical_properties(tangent_add, locals())
    return UT3TangentSupercores(u.frame, corewise.corewise_add(u.coordinates, v.coordinates))


def cotangent_add(
        g:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        h:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
) -> Annotated[UT3CotangentSupercores, Spec(frame='F')]:
    """The sum of two covectors at one frame, as :py:func:`tangent_add` is that of two vectors."""
    match_types(cotangent_add, locals())
    safety.check_numerical_properties(cotangent_add, locals())
    return UT3CotangentSupercores(g.frame, corewise.corewise_add(g.coordinates, h.coordinates))


def stack_tangents(
        tree,                                # a nested tuple of vectors, or of covectors, all at one frame and of one stack
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
):  # of the class of the leaves
    """Vectors, or covectors, at one frame as one object with a stack ``K`` of the shape of ``tree``. That the frames are equal at the slots in use is
    checked in safe mode. The inverse is the method ``unstack_tangents``; vectors at different frames are stacked with ``UT3TangentSupercores.stack``."""
    leaves = []
    stacking.apply_func_to_leaf_subtrees(tree, leaves.append, None)
    first = leaves[0]
    if not isinstance(first, _Coordinates):
        raise TypeError('stack_tangents takes a nested tuple of UT3TangentSupercores or of UT3CotangentSupercores; got a %s in it' % type(first).__name__)
    for v in leaves:
        type(first)._of_this_class(v, 'stack_tangents')
        shapes = [tuple(A.shape for A in w.frame.supercores + w.coordinates) + (w.shape,) for w in (first, v)]
        if shapes[0] != shapes[1]:
            raise ValueError('stack_tangents: the elements are at one frame and have one stack; got %r and %r' % (first, v))
        given = _given(first.frame, masks).data
        _require_equal_frames(first.frame, given, v.frame, given, 'stack_tangents')
    return type(first)(first.frame, utv_operations.utv_stack_tangent_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda v: v.coordinates, None)))


def gauged(
        v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is in use
) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
    """The same tangent vector in gauged coordinates: ``V[i]`` is orthogonal to the frame's down core, and ``H[i]``, all but the last, to its left core. The frame and
    the masks stay the same. The projection is along the gauge directions, those in which the coordinates change and the vector does not.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))      # any coordinates, not gauged
    >>> g = ut3.gauged(v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(g, masks), ut3.tangent_to_dense(v, masks)))
    True
    >>> inner = [np.linalg.norm(w.coordinates[0] @ np.swapaxes(w.frame.down_tucker_supercore, -1, -2)) for w in (v, g)]
    >>> print(inner[0] > 1.0, inner[1] < 1e-12)
    True True
    """
    match_types(gauged, locals())
    safety.check_numerical_properties(gauged, locals())
    return UT3TangentSupercores(v.frame, utv_operations.utv_oblique_gauge_projection(
        v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data, who='gauged'))


if common.jax_available:
    jax.tree_util.register_pytree_node(                # the arrays are traced; the shape is static, a key by value
        UT3FrameSupercores,
        lambda f: (f.supercores, f.shape),
        lambda shape, cores: common._rebuilt(UT3FrameSupercores, cores, dict(
            down_tucker_supercore=cores[0], up_tt_supercore=cores[1], left_tt_supercore=cores[2], right_tt_supercore=cores[3], shape=shape)),
    )
    for _cls in (UT3BasePointSupercores, UT3TangentSupercores, UT3CotangentSupercores):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: ((v.frame, v._pair), None),
            (lambda cls: lambda _, parts: common._rebuilt(cls, jax.tree_util.tree_leaves(parts), {'frame': parts[0], cls._pair_name: parts[1]}))(_cls))
