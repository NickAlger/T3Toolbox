# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The core space of a uniform T3: its vectors and covectors, the tensor of a vector (:py:func:`pushforward`), and the derivatives of the sampling
functions in the cores. The public names are in :py:mod:`t3toolbox.uniform`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.corewise_vectors as cv
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform.tucker_tensor_train import UT3Supercores, _given, _masked, _notes
from t3toolbox.uniform_tucker_tensor_train import PackedVectors, UT3Masks, _NO_OPEN_RIGHT_LEG

if common.jax_available:
    import jax

__all__ = [
    'UT3CorewiseTangentSupercores', 'UT3CorewiseCotangentSupercores', 'coordinate_dot', 'coordinate_norm', 'pair',
    'from_t3corewisetangent', 'pushforward', 'pushforward_boundaries', 'entries_corewise_tangent',
    'apply_corewise_tangent', 'probe_corewise_tangent', 'entries_corewise_transpose', 'apply_corewise_transpose',
    'probe_corewise_transpose', 'entries_corewise_hessian', 'apply_corewise_hessian', 'probe_corewise_hessian',
]


# --------------------------------------------------------------------------------------------------
# Vectors and covectors of the core space
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class _CorewiseCoordinates(common.ExplicitEquality):
    """Two arrays ``(dB, dG)`` in the layout of a point's supercores, with its shape: what the vector and the covector class share. Not public."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]
    shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one ``n``, and ``shape`` within the padded ``N``."""
        match_types(_CorewiseCoordinates.validate, locals(), who=type(self).__name__)

    def __post_init__(self):
        if isinstance(self.coordinates, (tuple, list)):
            object.__setattr__(self, 'coordinates', tuple(self.coordinates))
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))

    def __repr__(self) -> str:
        dB, dG = self.coordinates
        return '%s(shape=%s, N=%d, n=%d, r=%d, stack_shape=%s)' % (type(self).__name__, self.shape, dB.shape[-1], dB.shape[-2], dG.shape[-1], self.stack_shape)

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.coordinates[0].shape[0]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='S')]:
        """The stack: of the vectors, ``K``, then of the point, ``C``."""
        return self.coordinates[0].shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.coordinates)

    def _like(self, coordinates):
        return type(self)(tuple(coordinates), self.shape)

    def to_jax(self) -> '_CorewiseCoordinates':  # of this class
        return self._like(common.to_jax(A) for A in self.coordinates)

    def to_numpy(self) -> '_CorewiseCoordinates':  # of this class
        return self._like(common.to_numpy(A) for A in self.coordinates)

    def copy(self) -> '_CorewiseCoordinates':  # of this class
        return self._like(A.copy() for A in self.coordinates)

    @classmethod
    def zeros(
            cls,
            x:      UT3Supercores,                                 # the point
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),  # of the vectors, in front of the point's
    ) -> '_CorewiseCoordinates':  # of this class
        """Zeros in the layout of ``x``."""
        match_types(_CorewiseCoordinates.zeros, locals(), who='%s.zeros' % cls.__name__)
        xnp, _, _ = common.get_backend(True, x.contains_jax)
        return cls(tuple(xnp.zeros(A.shape[:1] + tuple(stack) + A.shape[1:], dtype=A.dtype) for A in x.supercores), x.shape)

    def _combined(self, other, combine, op):
        if type(other) is not type(self):
            raise TypeError('v %s w takes two of one class; got a %s and a %s. The point x + v is ut3.COREWISE.retract(x, v, masks), and '
                            'the tensor of a vector ut3.pushforward(x, v, masks).'
                            % (op, type(self).__name__, type(other).__name__))
        shapes = [(v.shape, tuple(A.shape for A in v.coordinates)) for v in (self, other)]
        if shapes[0] != shapes[1]:
            raise ValueError('v %s w: the two have different layouts, %s and %s' % ((op,) + tuple(shapes)))
        return self._like(combine(self.coordinates, other.coordinates))

    def __add__(
            self,
            other: '_CorewiseCoordinates',  # of this class
    ) -> '_CorewiseCoordinates':  # of this class
        return self._combined(other, corewise.corewise_add, '+')

    def __sub__(
            self,
            other: '_CorewiseCoordinates',  # of this class
    ) -> '_CorewiseCoordinates':  # of this class
        return self._combined(other, corewise.corewise_sub, '-')

    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> '_CorewiseCoordinates':  # of this class
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.ndim(s) != 0:
            raise TypeError('%s times a number; got %s of shape %s' % (type(self).__name__, type(s).__name__, getattr(s, 'shape', None)))
        return self._like(corewise.corewise_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> '_CorewiseCoordinates':  # of this class
        match_types(_CorewiseCoordinates.__truediv__, locals(), who='%s / s' % type(self).__name__)
        return self * (1.0 / s)

    def __neg__(self) -> '_CorewiseCoordinates':  # of this class
        return self * (-1.0)


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseTangentSupercores(_CorewiseCoordinates):
    """A vector of the core space at a point: a direction in which its two supercores move. It is read through the point's masks, and like a
    :py:class:`UT3Supercores` it may hold anything at the slots that are not in use. Addition and scaling need no masks."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseCotangentSupercores(_CorewiseCoordinates):
    """A covector of the core space at a point, such as a gradient in the cores: its value at a vector is :py:func:`pair`. It is read through the
    point's masks."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]


def _masks_over_the_stack(u, masks):
    """The masks of the edges the coordinates of ``u`` stand on, over its stack; ``masks`` are the point's, whose stack ends that of ``u``."""
    if masks is None:
        full = [np.ones(u.coordinates[0].shape[:1] + (n,), dtype=bool) for n in u.coordinates[0].shape[-2:-1]] + [
            np.ones((u.d + 1, u.coordinates[1].shape[-1]), dtype=bool)]
        masks, C = tuple(full), ()
    else:
        masks, C = masks.data, masks.stack_shape
    return ufv_masking._masks_over_stack(ufv_masking.ufv_corewise_coordinate_masks(masks), C, u.stack_shape)


def _dot(u, v, masks) -> Annotated[NDArray, Spec(shape='S')]:
    """The dot of the entries in use, per stack element."""
    return utv_operations.utv_corewise_inner(u.coordinates, v.coordinates, u.shape, _masks_over_the_stack(u, masks), len(u.stack_shape))


def coordinate_dot(
        u: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The dot of two vectors of the core space, over the entries in use: the metric of the core space."""
    match_types(coordinate_dot, locals())
    return _dot(u, v, masks)


def coordinate_norm(
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The norm of a vector of the core space, over the entries in use."""
    match_types(coordinate_norm, locals())
    xnp, _, _ = common.get_backend(True, v.contains_jax)
    return xnp.sqrt(_dot(v, v, masks))


def pair(
        g: Annotated[
            UT3CorewiseCotangentSupercores,
            Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The covector ``g`` applied to the vector ``v``."""
    match_types(pair, locals())
    return _dot(g, v, masks)


def from_t3corewisetangent(
        v:      'cv.T3CorewiseTangent',  # of the ranks of x, the same for every element of its stack
        x:      UT3Supercores,           # the point, for the layout
        masks:  Union[UT3Masks, None],   # required; None: every slot is in use
) -> Annotated[
    UT3CorewiseTangentSupercores,
    Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """A ragged vector of the core space as a uniform one at the point ``x``: its entries at the slots in use, zeros elsewhere."""
    match_types(from_t3corewisetangent, locals())
    return UT3CorewiseTangentSupercores(ut3_conversions.ut3_corewise_from_t3(x.supercores, v.coordinates, x.shape, _given(x, masks).data), x.shape)


# --------------------------------------------------------------------------------------------------
# The derivative of the tensor in the cores
# --------------------------------------------------------------------------------------------------
def pushforward(
        x: UT3Supercores,
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ],
]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mq[0] = mr[0]⊕False and mq[d] = False⊕mr[d]
    """The tensor of the vector ``v`` of the core space at ``x``, the derivative of the tensor as the cores move along ``v``: a uniform T3 of doubled
    ranks, and its masks.

    Every TT core is ``[[G, dG], [0, G]]``. The left leg is in the first block of its bond and the right leg in the second;
    :py:func:`pushforward_boundaries` gives what closes them (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
    >>> v = ut3.UT3CorewiseTangentSupercores(tuple(np.random.randn(2, *A.shape).swapaxes(0, 1) for A in x.supercores), x.shape)     # two vectors, K = (2,)
    >>> z, z_masks = ut3.pushforward(x, v, masks)
    >>> print(z.stack_shape, z_masks.tt_ranks[:, 0])
    (2,) [1 4 6 1]
    >>> s = 1e-6
    >>> moved = ut3.UT3Supercores(*(A[:, None] + s * dA for A, dA in zip(x.supercores, v.coordinates)), x.shape)
    >>> over_K = ut3.UT3Masks.stack((masks, masks))
    >>> finite_difference = (ut3.to_dense(moved, over_K) - ut3.to_dense(x, masks)) / s
    >>> print(np.allclose(ut3.to_dense(z, z_masks), finite_difference, atol=1e-4))
    True
    """
    match_types(pushforward, locals())
    K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
    return (UT3Supercores(*ut3_operations.ut3_pushforward(x.supercores, v.coordinates), x.shape),
            UT3Masks(*ut3_masking.ut3_pushforward_masks(_given(x, masks).data, K)))


def pushforward_boundaries(
        x: UT3Supercores,
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(r,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(r,) if right_open]+(q,)')],  # (0, b); open: (0, I)
]:  # q = r+r
    """What closes ``pushforward(x, v, masks)`` where ``a``, ``b`` close ``x``: ``(a, 0)`` and ``(0, b)``. For ``'open'``, the matrices ``(I, 0)`` and
    ``(0, I)`` between the chain and an object on ``x``'s legs. It needs no masks: only sizes are read."""
    match_types(pushforward_boundaries, locals())
    return ut3_operations.ut3_pushforward_boundaries(x.supercores, v.coordinates, left_boundary, right_boundary)


# --------------------------------------------------------------------------------------------------
# The derivatives of the sampling functions
# --------------------------------------------------------------------------------------------------
def _masked_at(x, v, masks):
    """The arrays of a vector at ``x``, zero at the slots that are not in use."""
    return ut3_masking.ut3_apply_masks(v.coordinates, x.shape, _given(x, masks).data)


def entries_corewise_tangent(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='Y*', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`entries` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(entries_corewise_tangent, locals(), notes=_notes(x, (), index=index))
    z = ut3_sampling.ut3_entries_corewise_tangent(
        _masked(x, masks), uniform_index(index, x.shape), _masked_at(x, v, masks),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def apply_corewise_tangent(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='P', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`apply` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(apply_corewise_tangent, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_tangent')}, notes=_notes(x, order, ww=ww))
    z = ut3_sampling.ut3_apply_corewise_tangent(
        _masked(x, masks), ww.array, _masked_at(x, v, masks),
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def probe_corewise_tangent(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    PackedVectors,
    Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
]:
    """The derivative ``J v`` of :py:func:`probe` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(probe_corewise_tangent, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_tangent')}, notes={**_notes(x, order, ww=ww), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    z = ut3_sampling.ut3_probe_corewise_tangent(
        _masked(x, masks), ww.array, _masked_at(x, v, masks),
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, x.shape)


def entries_corewise_transpose(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        sum_over_samples: bool = True,  # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`entries`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, entries(x)>`` in
    the cores. ``c`` is a value of :py:func:`entries`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample."""
    match_types(entries_corewise_transpose, locals(), notes=_notes(x, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_transpose(
        _masked(x, masks), uniform_index(index, x.shape), c,
        sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def apply_corewise_transpose(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`apply`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, apply(x)>`` in
    the cores. ``c`` is a value of :py:func:`apply`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww, c = ut3.PackedVectors.pack([np.random.randn(2, N) for N in x.shape]), np.random.randn(2)
    >>> v = ut3.UT3CorewiseTangentSupercores(tuple(np.random.randn(*A.shape) for A in x.supercores), x.shape)
    >>> g = ut3.apply_corewise_transpose(x, ww, c, masks)
    >>> print(np.isclose(ut3.pair(g, v, masks), c @ ut3.apply_corewise_tangent(x, ww, v, masks)))
    True
    """
    match_types(apply_corewise_transpose, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_transpose')}, notes=_notes(x, order, ww=ww, c_array=c))
    z = ut3_sampling.ut3_apply_corewise_transpose(
        _masked(x, masks), ww.array, c,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def probe_corewise_transpose(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[
            PackedVectors,
            Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`probe`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, probe(x)>`` in
    the cores. ``c`` is a value of :py:func:`probe`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample."""
    match_types(probe_corewise_transpose, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_transpose')}, notes={**_notes(x, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    z = ut3_sampling.ut3_probe_corewise_transpose(
        _masked(x, masks), ww.array, c.array,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def entries_corewise_hessian(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        sum_over_samples: bool = True,  # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, entries(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(entries_corewise_hessian, locals(), notes=_notes(x, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_hessian(
        _masked(x, masks), uniform_index(index, x.shape), c, _masked_at(x, v, masks),
        sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def apply_corewise_hessian(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, apply(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(apply_corewise_hessian, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_hessian')}, notes=_notes(x, order, ww=ww, c_array=c))
    z = ut3_sampling.ut3_apply_corewise_hessian(
        _masked(x, masks), ww.array, c, _masked_at(x, v, masks),
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def probe_corewise_hessian(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[
            PackedVectors,
            Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, probe(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(probe_corewise_hessian, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_hessian')}, notes={**_notes(x, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    z = ut3_sampling.ut3_probe_corewise_hessian(
        _masked(x, masks), ww.array, c.array, _masked_at(x, v, masks),
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


if common.jax_available:
    for _cls in (UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: (v.coordinates, v.shape),
            (lambda cls: lambda shape, arrays: common._rebuilt(cls, arrays, dict(coordinates=tuple(arrays), shape=shape)))(_cls))
