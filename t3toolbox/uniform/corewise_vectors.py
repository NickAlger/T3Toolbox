# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The core space of a uniform T3: its vectors and covectors, and the derivatives of the sampling functions in the cores. For optimizers that move the
cores themselves, such as Adam or L-BFGS. The public names are in :py:mod:`t3toolbox.uniform`.

A point of the core space is the pair of supercores ``(B, G)`` of a T3, every real entry an independent variable. The space is flat: a vector is a
pair of arrays ``(dB, dG)`` of the same shapes, with no frame and no gauge condition, and a covector is such a pair too, read as a function of vectors
(:py:func:`pair`). The geometry is ``ut3.COREWISE``: its metric is :py:func:`coordinate_dot`, its retraction adds the arrays.

A tangent vector of the manifold (:py:class:`~t3toolbox.uniform.tangent_vectors.UT3TangentSupercores`) differs in what it stands for:

- It is a tensor, written in a frame. A vector of the core space is a motion of the cores. It has a tensor too, :py:func:`pushforward`, but many
  vectors share one: some motions of the cores leave the tensor where it is.
- Its metric is that of the tensors. The metric here depends on which cores represent the tensor.

``S`` below is one of the sampling functions ``entries``, ``apply``, ``probe``, and ``J`` its derivative in the cores at ``x``:

============================  ================================  =============================================
function                      computes                          from
============================  ================================  =============================================
``S_corewise_tangent``        ``J v``                           a vector ``v``
``S_corewise_transpose``      ``J^T c``, a covector             ``c``, of the form of a value of ``S``
``S_corewise_hessian``        ``D^2 <c, S(x)> v``, a covector   both
============================  ================================  =============================================

A least-squares fit ``f(x) = 1/2 <M r, r>``, with ``r = S(x) - y`` and a weight ``M`` for each sample, is made of these. Its derivative is
``J^T M r``, its Gauss-Newton product ``J^T M J v``, and ``D^2 <M r, S(x)> v``, with ``M r`` held fixed, is what the exact Hessian adds. The gradient
and the products as vectors are ``ut3.COREWISE.riesz`` of these covectors.

``J^T M J`` is singular here, along the motions that leave the tensor in place. A Gauss-Newton method needs a regularizer, or a solver that copes, as
conjugate gradients do.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)       # 20 samples
>>> M, v = np.random.rand(20), ut3.COREWISE.randn(x, masks)
>>> r = ut3.apply(x, ww, masks) - y
>>> g = ut3.apply_corewise_transpose(x, ww, M * r, masks)                                                # the derivative of f
>>> Jv = ut3.apply_corewise_tangent(x, ww, v, masks)
>>> gauss_newton = ut3.apply_corewise_transpose(x, ww, M * Jv, masks)                                    # the Gauss-Newton product
>>> Hv = gauss_newton + ut3.apply_corewise_hessian(x, ww, M * r, v, masks)                               # the exact one

Against differences of ``f`` along ``v``:

>>> f = lambda s: 0.5 * np.sum(M * (ut3.apply(ut3.COREWISE.retract(x, s * v, masks)[0], ww, masks) - y) ** 2)
>>> s = 1e-4
>>> print(np.isclose(ut3.pair(g, v, masks), (f(s) - f(-s)) / (2 * s)))
True
>>> print(np.isclose(ut3.pair(Hv, v, masks), (f(s) - 2 * f(0) + f(-s)) / s ** 2, rtol=1e-4))
True
"""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.stacking as stacking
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
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform.tucker_tensor_train import UT3Supercores, _all_of, _given, _map_leaves, _masked, _notes
from t3toolbox.uniform.masks import UT3Masks, _require_a_mode
from t3toolbox.uniform.packed_vectors import PackedVectors, _NO_OPEN_RIGHT_LEG

if common.jax_available:
    import jax

__all__ = [
    'UT3CorewiseTangentSupercores', 'UT3CorewiseCotangentSupercores', 'corewise_apply_masks', 'coordinate_dot',
    'coordinate_norm', 'pair', 'corewise_allclose', 'from_t3corewisetangent', 'to_t3corewisetangent',
    'from_t3corewisecotangent', 'to_t3corewisecotangent', 'pushforward', 'pushforward_boundaries', 'pushforward_fixed_environment',
    'entries_corewise_tangent', 'apply_corewise_tangent', 'probe_corewise_tangent', 'entries_corewise_transpose', 'apply_corewise_transpose',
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
        _require_a_mode(type(self).__name__, self.d)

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
        """The stack ``K + C``: of the vectors or covectors at a point, then of the points."""
        return self.coordinates[0].shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        """Whether an array is a jax array."""
        return common.tree_contains_jax(self.coordinates)

    def _like(self, coordinates):
        return type(self)(tuple(coordinates), self.shape)

    def to_jax(self) -> '_CorewiseCoordinates':  # of this class
        """The same with jax arrays."""
        return self._like(common.to_jax(A) for A in self.coordinates)

    def to_numpy(self) -> '_CorewiseCoordinates':  # of this class
        """The same with numpy arrays."""
        return self._like(common.to_numpy(A) for A in self.coordinates)

    def copy(self) -> '_CorewiseCoordinates':  # of this class
        """A copy, of the arrays too."""
        return self._like(A.copy() for A in self.coordinates)

    @classmethod
    def zeros(
            cls,
            x:      UT3Supercores,                                 # the point
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),  # of the vectors, in front of the point's
    ) -> '_CorewiseCoordinates':  # of this class
        """Zeros at the point ``x``; with ``stack=K``, a stack of them."""
        match_types(_CorewiseCoordinates.zeros, locals(), who='%s.zeros' % cls.__name__)
        xnp, _, _ = common.get_backend(True, x.contains_jax)
        return cls(tuple(xnp.zeros(A.shape[:1] + tuple(stack) + A.shape[1:], dtype=A.dtype) for A in x.supercores), x.shape)

    @property
    def tucker_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+S+(n, N)', real='(mn[i], N[i])')]:
        """``dB``, the first of the two ``coordinates``."""
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]:
        """``dG``, the second of the two ``coordinates``."""
        return self.coordinates[1]

    def unstack(self):  # a nested tuple shaped like the stack, of objects of this class without one
        """The elements of the whole stack ``K + C``, in a nested tuple of its shape. An element is read through the masks of its point,
        :py:meth:`UT3Masks.unstack <t3toolbox.uniform.masks.UT3Masks.unstack>`. The inverse is :py:meth:`stack`."""
        return _map_leaves(self._like, ut3_operations.ut3_unstack(self.coordinates), len(self.stack_shape))

    @classmethod
    def stack(
            cls,
            tree,  # nested tuples or lists of objects of this class, with or without a stack, of one layout
    ) -> '_CorewiseCoordinates':  # of this class
        """The elements of a nested tuple as one stack: the inverse of :py:meth:`unstack`. The new axes come first, so elements at one point give a stack ``K`` there, and its masks
        stay those of the point; for elements at different points stack the masks too."""
        who = '%s.stack' % cls.__name__
        layouts = {(v.shape,) + tuple(A.shape for A in v.coordinates) for v in _all_of(cls, tree, who)}
        if len(layouts) > 1:
            raise ValueError('%s: the elements must have one shape, one N, n, r and one stack; got (shape, shapes of the arrays) = %s' % (who, sorted(layouts)))
        return cls(ut3_operations.ut3_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda v: v.coordinates, None)), *(layout[0] for layout in layouts))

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
        """The sum, of two of one class and one layout."""
        return self._combined(other, corewise.corewise_add, '+')

    def __sub__(
            self,
            other: '_CorewiseCoordinates',  # of this class
    ) -> '_CorewiseCoordinates':  # of this class
        """The difference, of two of one class and one layout."""
        return self._combined(other, corewise.corewise_sub, '-')

    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | S')],
    ) -> '_CorewiseCoordinates':  # of this class
        """Times a number, or each vector of the stack times its own: an array ``s`` has the shape ``K + C`` of the whole stack."""
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.shape(s) not in ((), self.stack_shape):
            raise TypeError('%s times a number, or one number for each vector of the stack (shape %s); got %s of shape %s'
                            % (type(self).__name__, self.stack_shape, type(s).__name__, getattr(s, 'shape', None)))
        return self._like(utv_operations.utv_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | S')],
    ) -> '_CorewiseCoordinates':  # of this class
        """Divided by a number, or each vector of the stack by its own, with ``s`` as in ``v * s``."""
        match_types(_CorewiseCoordinates.__truediv__, locals(), who='%s / s' % type(self).__name__)
        return self._like(corewise._divided(self.coordinates, s if np.ndim(s) == 0 else s[None]))

    def __neg__(self) -> '_CorewiseCoordinates':  # of this class
        """The negative."""
        return self * (-1.0)


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseTangentSupercores(_CorewiseCoordinates):
    """A vector of the core space at a point ``x``: a direction ``(dB, dG)`` in which its supercores ``(B, G)`` move.

    It is read through the masks of ``x``, and like the supercores of ``x`` it may hold anything at the slots that are not real. Sums and multiples need
    no masks. ``ut3.COREWISE.randn(x, masks)`` draws one, and ``ut3.COREWISE.retract(x, v, masks)`` is the point ``x + v``.

    Limitation, as for the point: there is at least one mode.

    The tensor of a vector is :py:func:`pushforward`. Vectors with one tensor can still differ, by a motion of the cores that leaves the tensor of ``x``
    in place.

    Examples
    --------
    A matrix ``A`` and its negative, put in on the two sides of a bond, move the cores and not the tensor:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> G, A = x.tt_supercore, np.random.randn(2, 2)
    >>> dB, dG = np.zeros_like(x.tucker_supercore), np.zeros_like(G)
    >>> dG[0], dG[1] = np.einsum('aib,bc->aic', G[0], A), -np.einsum('ab,bic->aic', A, G[1])
    >>> v = ut3.UT3CorewiseTangentSupercores((dB, dG), x.shape)
    >>> print(ut3.coordinate_norm(v, masks) > 1.0)
    True
    >>> print(np.allclose(ut3.to_dense(*ut3.pushforward(x, v, masks), *ut3.pushforward_boundaries(x, v)), 0.0))
    True
    """
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]

    _compare_with = 'ut3.coordinate_norm(u - v, masks) is how far apart the two are'


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseCotangentSupercores(_CorewiseCoordinates):
    """A covector of the core space at a point ``x``, such as the derivative of a function of the cores: arrays ``(gB, gG)`` in the layout of the supercores
    of ``x``, read as the function ``v -> pair(g, v, masks)`` of the vectors there. The masks are those of ``x``.

    The transposes, such as :py:func:`apply_corewise_transpose`, give covectors, and ``ut3.COREWISE.riesz(g, masks)`` the vector that represents one, the
    gradient. A covector has no tensor.

    Limitation, as for the point: there is at least one mode.

    What the arrays hold at the slots that are not real is arbitrary, also in a result of the library, and two arrays that differ only there are the same
    covector. An optimizer from elsewhere that takes norms or dots of the raw arrays, as line searches and BFGS do, would count it: give that one the
    vector, masked, ``corewise_apply_masks(ut3.COREWISE.riesz(g, masks), masks)`` (:py:func:`corewise_apply_masks`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in x.shape])
    >>> g = ut3.apply_corewise_transpose(x, ww, np.ones(4), masks)                 # the derivative of the sum of four samples
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> print(np.isclose(ut3.pair(g, v, masks), np.sum(ut3.apply_corewise_tangent(x, ww, v, masks))))
    True
    >>> print(np.isclose(ut3.pair(g, v, masks), ut3.COREWISE.inner(ut3.COREWISE.riesz(g, masks), v, masks)))
    True
    """
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]

    _compare_with = 'ut3.coordinate_norm(ut3.COREWISE.riesz(g - h, masks), masks) is how far apart the two are'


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
    """The dot of the real entries, per stack element."""
    return utv_operations.utv_corewise_inner(u.coordinates, v.coordinates, u.shape, _masks_over_the_stack(u, masks), len(u.stack_shape))


def _norm(v, masks) -> Annotated[NDArray, Spec(shape='S')]:
    """The norm of the real entries, per stack element."""
    return utv_operations._utv_corewise_norm(v.coordinates, v.shape, _masks_over_the_stack(v, masks), len(v.stack_shape))


def corewise_apply_masks(
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
) -> Annotated[
    UT3CorewiseTangentSupercores,
    Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The same vector of the core space with zeros in all the padding: at the rank slots that are not real, and past the mode sizes.

    No function here needs it first. It is for an optimizer from elsewhere that takes norms or dots of the raw arrays, as line searches and BFGS do: they
    would count the padding, and the steps would go wrong. One that treats each entry by itself, such as Adam, does not need it.

    On the manifold it is :py:func:`~t3toolbox.uniform.tangent_vectors.tangent_apply_masks`.

    Examples
    --------
    The gradient of ``1/2 ||apply(x, ww) - y||^2`` in the cores, as arrays for another library:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> g = ut3.apply_corewise_transpose(x, ww, ut3.apply(x, ww, masks) - y, masks)          # the derivative, a covector
    >>> v = ut3.COREWISE.riesz(g, masks)                                                     # the gradient, a vector
    >>> dB, dG = ut3.corewise_apply_masks(v, masks).coordinates
    >>> raw_norm = lambda arrays: np.sqrt(sum(np.sum(A ** 2) for A in arrays))
    >>> print([bool(np.isclose(raw_norm(arrays), ut3.coordinate_norm(v, masks))) for arrays in (v.coordinates, (dB, dG))])
    [False, True]
    """
    match_types(corewise_apply_masks, locals())
    if masks is None:
        masks = _given(UT3Supercores(*v.coordinates, v.shape), None)               # every slot, over the whole stack K+C
    return v._like(ut3_masking.ut3_apply_masks(v.coordinates, v.shape, masks.data))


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
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The metric of the core space: the sum of the products of the real entries of ``u`` and ``v``, one number for each element of the stack.

    It is not the inner product of the tensors of ``u`` and ``v``, which is :py:func:`~t3toolbox.uniform.tucker_tensor_train.inner` of their
    :py:func:`pushforward`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> w = v.copy()
    >>> w.coordinates[0][0, 2] = 100.0                                             # mode 0 has Tucker rank 2: its row 2 is not real
    >>> print(np.isclose(ut3.coordinate_dot(v, v, masks), ut3.coordinate_dot(w, w, masks)))
    True
    """
    match_types(coordinate_dot, locals())
    return _dot(u, v, masks)


def coordinate_norm(
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The norm of a vector of the core space, ``sqrt(coordinate_dot(v, v, masks))``, one number for each element of the stack. It is not the norm of its
    tensor.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> v = ut3.COREWISE.randn(x, masks, (4,))                                     # four vectors
    >>> print(np.allclose(ut3.coordinate_norm(v, masks) ** 2, ut3.coordinate_dot(v, v, masks)))
    True
    """
    match_types(coordinate_norm, locals())
    return _norm(v, masks)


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
        masks: Union[UT3Masks, None],  # the point's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The covector ``g`` applied to the vector ``v``: the sum of the products of their real entries, one number for each element of the stack. Examples:
    :py:class:`UT3CorewiseCotangentSupercores`, and :py:func:`apply_corewise_transpose`."""
    match_types(pair, locals())
    return _dot(g, v, masks)


def corewise_allclose(
        u: Union[
            Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            Annotated[
                UT3CorewiseCotangentSupercores,
                Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
        ],
        v: Union[
            Annotated[
                UT3CorewiseTangentSupercores,
                Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
            Annotated[
                UT3CorewiseCotangentSupercores,
                Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',          value='(N[0],...,N[d-1])')
            ],
        ],  # of the class of u
        masks: Union[UT3Masks, None],  # those of the point; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
    """Whether two are the same vector, or the same covector, of the core space, for each element of the stack: ``||u - v|| <= atol + rtol * max(||u||, ||v||)``, in the norm
    of the real entries.

    Two vectors that are not close can have the same tensor, :py:func:`pushforward`: some motions of the cores leave the tensor where it is, to first order. They are different
    vectors, and steps along them lead to different points. To compare the tensors, compare those: ``ut3.allclose`` of the two pushforwards.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> u = ut3.COREWISE.randn(x, masks)
    >>> print(ut3.corewise_allclose(u, (1 + 1e-12) * u, masks), ut3.corewise_allclose(u, 1.1 * u, masks))
    True False

    The cores of a bond scaled up on one side and down on the other: a vector whose tensor is zero.

    >>> G = np.zeros_like(x.tt_supercore)
    >>> G[0], G[1] = x.tt_supercore[0], -x.tt_supercore[1]
    >>> v = u + ut3.UT3CorewiseTangentSupercores((np.zeros_like(x.tucker_supercore), G), x.shape)
    >>> tensors = [ut3.to_dense(*ut3.pushforward(x, w, masks), *ut3.pushforward_boundaries(x, w)) for w in (u, v)]
    >>> points = [ut3.to_dense(*ut3.COREWISE.retract(x, w, masks)) for w in (u, v)]
    >>> print(ut3.corewise_allclose(u, v, masks), np.allclose(*tensors), np.allclose(*points))
    False True False
    """
    match_types(corewise_allclose, locals())
    if type(u) is not type(v):
        raise TypeError('corewise_allclose compares two of one class; got a %s and a %s' % (type(u).__name__, type(v).__name__))
    xnp, _, _ = common.get_backend(True, u.contains_jax or v.contains_jax)
    rtol = safety.comparison_rtol(u.coordinates + v.coordinates) if rtol is None else rtol
    return _norm(u - v, masks) <= atol + rtol * xnp.maximum(_norm(u, masks), _norm(v, masks))


def from_t3corewisetangent(
        v:      'cv.T3CorewiseTangent',  # of the ranks of x, the same for every element of its stack
        x:      UT3Supercores,           # the point, for the layout
        masks:  Union[UT3Masks, None],   # required; None: every slot is real
) -> Annotated[
    UT3CorewiseTangentSupercores,
    Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """A ragged vector of the core space as a uniform one at ``x``: its entries in the real slots, in order, zeros elsewhere.

    ``x`` is the uniform form of the T3 at which ``v`` stands; its ranks must be those of ``v``, the same for every element of the stack.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> a = t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> v = t3t.COREWISE.randn(a)
    >>> x, masks = ut3.from_t3(a)
    >>> uv = ut3.from_t3corewisetangent(v, x, masks)
    >>> print(np.allclose(ut3.to_dense(*ut3.pushforward(x, uv, masks), *ut3.pushforward_boundaries(x, uv)), a.pushforward_fixed_environment(v).to_dense()))
    True
    """
    match_types(from_t3corewisetangent, locals())
    return UT3CorewiseTangentSupercores(ut3_conversions.ut3_corewise_from_t3(x.supercores, v.coordinates, x.shape, _given(x, masks).data), x.shape)


def from_t3corewisecotangent(
        g:      'cv.T3CorewiseCotangent',  # of the ranks of x, the same for every element of its stack
        x:      UT3Supercores,             # the point, for the layout
        masks:  Union[UT3Masks, None],     # required; None: every slot is real
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """A ragged covector of the core space as a uniform one at ``x``, as :py:func:`from_t3corewisetangent` does it for a vector."""
    match_types(from_t3corewisecotangent, locals())
    return UT3CorewiseCotangentSupercores(ut3_conversions.ut3_corewise_from_t3(x.supercores, g.coordinates, x.shape, _given(x, masks).data), x.shape)


def _to_ragged(cls, v, masks, who):
    masks = _given(UT3Supercores(*v.coordinates, v.shape), None) if masks is None else masks          # those given are the point's, without the stack K
    K = v.stack_shape[:len(v.stack_shape) - len(masks.stack_shape)]
    over = common.host_masks(ut3_masking.ut3_corewise_add_masks(masks.data, K), who)
    return _map_leaves(cls, ut3_conversions.ut3_to_t3(v.coordinates, v.shape, over), len(v.stack_shape))


def to_t3corewisetangent(
        v:      UT3CorewiseTangentSupercores,
        masks:  Union[UT3Masks, None],  # those of the point; required; None: every slot is real
):  # a cv.T3CorewiseTangent, or with a stack a nested tuple of its shape K + C
    """The ragged vector of the core space: the real entries of ``v``. With a stack, whose elements may have different ranks, a nested tuple of them.

    Without a stack it is the inverse of :py:func:`from_t3corewisetangent`. That one takes a stack as one ragged object, which
    ``T3CorewiseTangent.stack`` makes of the nested tuple if the ranks are the same.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> a = t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> x, masks = ut3.from_t3(a)
    >>> v = t3t.COREWISE.randn(a)
    >>> print(ut3.to_t3corewisetangent(ut3.from_t3corewisetangent(v, x, masks), masks).allclose(v))
    True
    """
    match_types(to_t3corewisetangent, locals())
    return _to_ragged(cv.T3CorewiseTangent, v, masks, 'to_t3corewisetangent')


def to_t3corewisecotangent(
        g:      UT3CorewiseCotangentSupercores,
        masks:  Union[UT3Masks, None],  # those of the point; required; None: every slot is real
):  # a cv.T3CorewiseCotangent, or with a stack a nested tuple of its shape K + C
    """The ragged covector of the core space, as :py:func:`to_t3corewisetangent` does it for a vector. Without a stack it is the inverse of
    :py:func:`from_t3corewisecotangent`."""
    match_types(to_t3corewisecotangent, locals())
    return _to_ragged(cv.T3CorewiseCotangent, g, masks, 'to_t3corewisecotangent')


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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mr[i]⊕mr[i], mn[i]⊕mn[i], mr[i+1]⊕mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mr⊕mr')
    ],
]:  # q = r+r
    """The tensor of the vector ``v`` of the core space at ``x``, which is the derivative of the tensor of ``x`` as its cores move along ``v``. A uniform T3
    of doubled ranks, and its masks.

    It is the sum of the ``2 d`` T3s with one core of ``x`` replaced by its direction, ``B[i]`` by ``dB[i]`` or ``G[i]`` by ``dG[i]``. With the Tucker
    cores contracted into the TT cores, ``A[i] = G[i] B[i]`` and ``dA[i] = dG[i] B[i] + G[i] dB[i]``, and closed, it is the chain::

        [a, 0] [A[0], dA[0]] [A[1], dA[1]]  ...  [A[d-1], dA[d-1]] [0]
               [ 0  ,  A[0]] [ 0  ,  A[1]]       [  0   ,  A[d-1]] [b]

    where ``a``, ``b`` close the legs of ``x``. **Close the result with the vectors** ``(a, 0)`` **and** ``(0, b)`` **of** :py:func:`pushforward_boundaries`;
    without boundary arguments they are those for ones. A boundary leg has two blocks like every bond, and the zeros say that ``a`` and ``b`` do not move.
    Where they move too, along ``a'`` and ``b'``, the closing vectors are ``(a, a')`` and ``(b', b)``, and the tensor has the terms ``a' X b + a X b'``
    besides. Ones on the whole leg, the default of :py:func:`~t3toolbox.uniform.tucker_tensor_train.to_dense`, would add such terms. More:
    :doc:`/boundary_legs`.

    To sample the tensor of ``v``, :py:func:`apply_corewise_tangent` and its siblings are cheaper than sampling this.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> z, z_masks = ut3.pushforward(x, v, masks)
    >>> print(z_masks.tucker_ranks, z_masks.tt_ranks)
    [4 6 4] [2 4 6 2]
    >>> moved = lambda s: ut3.to_dense(*ut3.COREWISE.retract(x, s * v, masks))
    >>> print(np.allclose(ut3.to_dense(z, z_masks, *ut3.pushforward_boundaries(x, v)), (moved(1e-4) - moved(-1e-4)) / 2e-4, atol=1e-5))
    True

    A stack of vectors at one point gives a stack of tensors:

    >>> w = ut3.COREWISE.randn(x, masks, (3,))
    >>> z, z_masks = ut3.pushforward(x, w, masks)
    >>> print(ut3.to_dense(z, z_masks, *ut3.pushforward_boundaries(x, w)).shape)
    (3, 4, 5, 6)
    """
    match_types(pushforward, locals())
    K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
    return (UT3Supercores(*ut3_operations.ut3_pushforward(x.supercores, v.coordinates), x.shape),
            UT3Masks(*ut3_masking.ut3_pushforward_masks(_given(x, masks).data, K)))


def pushforward_fixed_environment(
        x: UT3Supercores,
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ],
]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mq[0] = mr[0]⊕False and mq[d] = mr[d]⊕False
    """The derivative of :py:func:`pushforward` as a uniform T3, with the environment held fixed, and its masks. It has the boundary legs of ``x``, and can be added to ``x``.

    It is :py:func:`pushforward` with ``[I, 0]`` contracted into the left leg and ``[0; I]`` into the right one: slot ``k`` of each leg is slot ``k`` of
    the leg of ``x``. What closes ``x`` closes it, with anything appended to a vector to make it ``q`` long (:doc:`/boundary_legs`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 3))                   # legs of sizes 2 and 3
    >>> v, a, b = ut3.COREWISE.randn(x, masks), np.random.randn(x.r), np.random.randn(x.r)
    >>> y, y_masks = ut3.pushforward_fixed_environment(x, v, masks)
    >>> print(y_masks.tt_ranks)
    [2 4 6 3]
    >>> closed = ut3.to_dense(*ut3.pushforward(x, v, masks), *ut3.pushforward_boundaries(x, v, a, b))
    >>> wide = lambda c: np.concatenate([c, np.zeros(x.r)])                        # q = 2 r slots
    >>> print(np.allclose(ut3.to_dense(y, y_masks, wide(a), wide(b)), closed))
    True
    """
    match_types(pushforward_fixed_environment, locals())
    y, y_masks = pushforward(x, v, masks)
    return (UT3Supercores(*ut3_operations.ut3_fixed_environment(y.supercores, x.r), x.shape),
            UT3Masks(*ut3_masking.ut3_fixed_environment_masks(y_masks.data, x.r)))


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
    """What closes the legs of ``pushforward(x, v, masks)``, where ``a`` and ``b`` close those of ``x``: the vectors ``(a, 0)`` and ``(0, b)``. Closed with
    them, it is the derivative of the tensor of ``x`` closed with ``a`` and ``b``.

    For ``'open'`` it is a matrix, ``(I, 0)`` or ``(0, I)``, whose row ``k`` closes the chain where slot ``k`` of the leg of ``x`` would be read. It joins
    the chain to an object that stands on the legs of ``x``, as in :py:func:`~t3toolbox.uniform.tucker_tensor_train.inner`. Of ``v`` only the stack is
    read. See :doc:`/boundary_legs`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 3))                   # legs of sizes 2 and 3
    >>> v, a, b = ut3.COREWISE.randn(x, masks), np.random.randn(x.r), np.random.randn(x.r)
    >>> z, z_masks = ut3.pushforward(x, v, masks)
    >>> closed = ut3.to_dense(z, z_masks, *ut3.pushforward_boundaries(x, v, a, b))
    >>> moved = lambda s: ut3.to_dense(*ut3.COREWISE.retract(x, s * v, masks), a, b)
    >>> print(np.allclose(closed, (moved(1e-4) - moved(-1e-4)) / 2e-4, atol=1e-5))
    True
    """
    match_types(pushforward_boundaries, locals())
    ut3_masking._require_leg_widths('ut3.pushforward_boundaries', x.stack_shape, left=(left_boundary, x.r), right=(right_boundary, x.r))
    return ut3_operations.ut3_pushforward_boundaries(x.supercores, v.coordinates, left_boundary, right_boundary)


# --------------------------------------------------------------------------------------------------
# The derivatives of the sampling functions
# --------------------------------------------------------------------------------------------------
def _masked_at(x, v, masks):
    """The arrays of a vector at ``x``, zero at the slots that are not real."""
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='Y*', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`~t3toolbox.uniform.tucker_tensor_train.entries` as the cores of ``x`` move along ``v``: the entries of the tensor
    :py:func:`pushforward`, without forming it.

    ``index`` as in ``entries``; the other arguments as in :py:func:`apply_corewise_tangent`. The transpose: :py:func:`entries_corewise_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))                # three entries
    >>> Jv = ut3.entries_corewise_tangent(x, np.stack(idx), v, masks)
    >>> print(np.allclose(Jv, ut3.to_dense(*ut3.pushforward(x, v, masks), *ut3.pushforward_boundaries(x, v))[idx]))
    True
    """
    match_types(entries_corewise_tangent, locals(), notes=_notes(x, (), index=index))
    z = ut3_sampling.ut3_entries_corewise_tangent(
        _masked(x, masks), uniform_index(index, x.shape, 'entries_corewise_tangent'), _masked_at(x, v, masks),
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='P', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply` as the cores of ``x`` move along ``v``: the tensor
    :py:func:`pushforward` contracted with a vector in every mode, without forming it.

    ``ww``, ``order`` and ``compiled`` are as in ``apply``, and a stack ``K`` of vectors ``v`` gives a value for each. The legs are closed as in
    ``apply``, with vectors that stay as the cores move. Where the rest of the network moves too, what it sends is a
    :py:class:`~t3toolbox.backend.sampling.sampling_variables.BoundaryMessage`, whose ``plain`` and ``dot`` parts are read (:doc:`/boundary_legs`).

    The transpose: :py:func:`apply_corewise_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> ww = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape])                 # 20 samples
    >>> Jv = ut3.apply_corewise_tangent(x, ww, v, masks)
    >>> moved = lambda s: ut3.apply(ut3.COREWISE.retract(x, s * v, masks)[0], ww, masks)       # the masks stay
    >>> print(Jv.shape, np.allclose(Jv, (moved(1e-4) - moved(-1e-4)) / 2e-4))
    (20,) True
    """
    s = match_types(apply_corewise_tangent, locals(), given={'F': packing._box(order, 'apply_corewise_tangent')}, notes=_notes(x, order, ww=ww))
    packing._require_jet_slots(s['F_in'], 'ww', 'apply_corewise_tangent')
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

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
    """The derivative ``J v`` of :py:func:`~t3toolbox.uniform.tucker_tensor_train.probe` as the cores of ``x`` move along ``v``: the tensor
    :py:func:`pushforward` contracted with a vector in every mode but one, for each mode, without forming it.

    The result is a ``PackedVectors``, as from ``probe``. The arguments are as in :py:func:`apply_corewise_tangent`, but the right leg may not be open.
    The transpose: :py:func:`probe_corewise_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> ww = [np.random.randn(N) for N in x.shape]
    >>> Jv = ut3.probe_corewise_tangent(x, ut3.PackedVectors.pack(ww), v, masks).unpack()      # three vectors, of sizes 10, 11, 12
    >>> dT = ut3.to_dense(*ut3.pushforward(x, v, masks), *ut3.pushforward_boundaries(x, v))
    >>> print(np.allclose(Jv[1], np.einsum('ijk,i,k->j', dT, ww[0], ww[2])))
    True
    """
    s = match_types(probe_corewise_tangent, locals(), given={'F': packing._box(order, 'probe_corewise_tangent')}, notes={**_notes(x, order, ww=ww), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'probe_corewise_tangent')
    z = ut3_sampling.ut3_probe_corewise_tangent(
        _masked(x, masks), ww.array, _masked_at(x, v, masks),
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, x.shape)


def entries_corewise_transpose(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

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
    """The derivative of ``<c, entries(x)>`` in the cores of ``x``: the covector ``J^T c`` with ``<J^T c, v> = <c, J v>`` for every ``v``, where ``J v`` is
    :py:func:`entries_corewise_tangent`. At ``c = entries(x) - y`` it is the derivative of the misfit ``1/2 ||entries(x) - y||^2``.

    ``index`` as in :py:func:`~t3toolbox.uniform.tucker_tensor_train.entries`; ``c``, ``sum_over_samples`` and the other arguments as in
    :py:func:`apply_corewise_transpose`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> index = np.stack([np.random.randint(N, size=20) for N in x.shape])                     # 20 random entries
    >>> c, v = np.random.randn(20), ut3.COREWISE.randn(x, masks)
    >>> g = ut3.entries_corewise_transpose(x, index, c, masks)
    >>> print(np.isclose(ut3.pair(g, v, masks), np.sum(c * ut3.entries_corewise_tangent(x, index, v, masks))))
    True
    """
    match_types(entries_corewise_transpose, locals(), notes=_notes(x, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_transpose(
        _masked(x, masks), uniform_index(index, x.shape, 'entries_corewise_transpose'), c,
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
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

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
    """The derivative of ``<c, apply(x)>`` in the cores of ``x``: the covector ``J^T c`` with ``<J^T c, v> = <c, J v>`` for every ``v``, where ``J v`` is
    :py:func:`apply_corewise_tangent`. At ``c = apply(x) - y`` it is the derivative of the misfit ``1/2 ||apply(x) - y||^2``.

    - ``c`` has the form of a value of :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply`. A stack ``K`` in it, after the samples, gives a covector
      for each element.
    - ``sum_over_samples``: the default is the sum above, over all samples. ``False`` gives the covector of each sample, the sample stack in front.
    - ``ww``, ``order``, ``compiled`` and the closing of the legs are as in ``apply``. A leg that is open is an axis of ``c``, and is contracted. Of a
      ``BoundaryMessage`` only the ``plain`` part is read.

    The arrays of the result hold arbitrary numbers at the slots that are not real. For raw arrays without them, take ``ut3.COREWISE.riesz``, then
    :py:func:`corewise_apply_masks`. The derivative on the manifold is
    :py:func:`~t3toolbox.uniform.tangent_sampling.tangent_apply_transpose`; :doc:`/transposes` compares the two.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww, c = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> g = ut3.apply_corewise_transpose(x, ww, c, masks)
    >>> print(np.isclose(ut3.pair(g, v, masks), np.sum(c * ut3.apply_corewise_tangent(x, ww, v, masks))))
    True

    One covector for each sample:

    >>> each = ut3.apply_corewise_transpose(x, ww, c, masks, sum_over_samples=False)
    >>> v_each = ut3.UT3CorewiseTangentSupercores(tuple(np.stack([A] * 20, axis=1) for A in v.coordinates), x.shape)
    >>> print(each.stack_shape, np.allclose(ut3.pair(each, v_each, masks), c * ut3.apply_corewise_tangent(x, ww, v, masks)))
    (20,) True
    """
    s = match_types(apply_corewise_transpose, locals(), given={'F': packing._box(order, 'apply_corewise_transpose')}, notes=_notes(x, order, ww=ww, c_array=c))
    packing._require_jet_slots(s['F_in'], 'ww', 'apply_corewise_transpose')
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
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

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
    """The derivative of ``<c, probe(x)>`` in the cores of ``x``: the covector ``J^T c`` with ``<J^T c, v> = <c, J v>`` for every ``v``, where ``J v`` is
    :py:func:`probe_corewise_tangent`, and ``<., .>`` sums over the modes too. At ``c = probe(x) - y`` it is the derivative of the misfit
    ``1/2 ||probe(x) - y||^2``.

    ``c`` is a ``PackedVectors``, of the form of a value of :py:func:`~t3toolbox.uniform.tucker_tensor_train.probe`. It has the type of ``ww``, and often
    its shape, so the two are easily exchanged: the sample comes first. The other arguments are as in :py:func:`apply_corewise_transpose`, but the right
    leg may not be open, and of a ``BoundaryMessage`` the ``plain`` and ``tilde`` parts are read.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape])
    >>> c = [np.random.randn(20, N) for N in x.shape]
    >>> v = ut3.COREWISE.randn(x, masks)
    >>> g = ut3.probe_corewise_transpose(x, ww, ut3.PackedVectors.pack(c), masks)
    >>> Jv = ut3.probe_corewise_tangent(x, ww, v, masks).unpack()
    >>> print(np.isclose(ut3.pair(g, v, masks), sum(np.sum(c_i * z_i) for c_i, z_i in zip(c, Jv))))
    True
    """
    s = match_types(probe_corewise_transpose, locals(), given={'F': packing._box(order, 'probe_corewise_transpose')}, notes={**_notes(x, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'probe_corewise_transpose')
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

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
    """The Hessian of ``x -> <c, entries(x)>`` in the cores, applied to ``v``: the derivative along ``v`` of the covector
    :py:func:`entries_corewise_transpose`, with ``c`` held fixed. At ``c = entries(x) - y`` it is what the exact Hessian of the misfit
    ``1/2 ||entries(x) - y||^2`` adds to the Gauss-Newton product.

    ``index`` as in :py:func:`~t3toolbox.uniform.tucker_tensor_train.entries`, the other arguments as in :py:func:`apply_corewise_hessian`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> index, c = np.stack([np.random.randint(N, size=20) for N in x.shape]), np.random.randn(20)
    >>> u, v = ut3.COREWISE.randn(x, masks), ut3.COREWISE.randn(x, masks)
    >>> Hv = ut3.entries_corewise_hessian(x, index, c, v, masks)
    >>> g = lambda s: ut3.entries_corewise_transpose(ut3.COREWISE.retract(x, s * v, masks)[0], index, c, masks)
    >>> print(np.isclose(ut3.pair(Hv, u, masks), ut3.pair((g(1e-4) - g(-1e-4)) / 2e-4, u, masks)))
    True
    """
    match_types(entries_corewise_hessian, locals(), notes=_notes(x, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_hessian(
        _masked(x, masks), uniform_index(index, x.shape, 'entries_corewise_hessian'), c, _masked_at(x, v, masks),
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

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
    """The Hessian of ``x -> <c, apply(x)>`` in the cores, applied to ``v``: the derivative along ``v`` of the covector :py:func:`apply_corewise_transpose`,
    with ``c`` held fixed. At ``c = apply(x) - y`` it is what the exact Hessian of the misfit ``1/2 ||apply(x) - y||^2`` adds to the Gauss-Newton product;
    the module's example assembles the whole.

    - ``c`` has the form of a value of :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply`, with no stack ``K``: a stack is one of vectors ``v``, for
      one ``c``.
    - ``sum_over_samples`` as in :py:func:`apply_corewise_transpose`, and ``ww``, ``order``, ``compiled`` and the legs too. Of a ``BoundaryMessage`` the
      ``plain`` and ``dot`` parts are read.

    The arrays of the result hold arbitrary numbers at the slots that are not real. The Hessian on the manifold has a further term, from its curvature
    (:doc:`/fitting_and_optimization`).

    Examples
    --------
    It is symmetric:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww, c = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
    >>> u, v = ut3.COREWISE.randn(x, masks), ut3.COREWISE.randn(x, masks)
    >>> Hu, Hv = (ut3.apply_corewise_hessian(x, ww, c, w, masks) for w in (u, v))
    >>> print(np.isclose(ut3.pair(Hu, v, masks), ut3.pair(Hv, u, masks)))
    True
    """
    s = match_types(apply_corewise_hessian, locals(), given={'F': packing._box(order, 'apply_corewise_hessian')}, notes=_notes(x, order, ww=ww, c_array=c))
    packing._require_jet_slots(s['F_in'], 'ww', 'apply_corewise_hessian')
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
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is real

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
    """The Hessian of ``x -> <c, probe(x)>`` in the cores, applied to ``v``: the derivative along ``v`` of the covector :py:func:`probe_corewise_transpose`,
    with ``c`` held fixed. At ``c = probe(x) - y`` it is what the exact Hessian of the misfit ``1/2 ||probe(x) - y||^2`` adds to the Gauss-Newton product.

    ``c`` is a ``PackedVectors``, of the form of a value of :py:func:`~t3toolbox.uniform.tucker_tensor_train.probe`. The other arguments are as in
    :py:func:`apply_corewise_hessian`, but the right leg may not be open, and all four parts of a ``BoundaryMessage`` are read.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww, c = (ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]) for _ in range(2))
    >>> u, v = ut3.COREWISE.randn(x, masks), ut3.COREWISE.randn(x, masks)
    >>> Hv = ut3.probe_corewise_hessian(x, ww, c, v, masks)
    >>> g = lambda s: ut3.probe_corewise_transpose(ut3.COREWISE.retract(x, s * v, masks)[0], ww, c, masks)
    >>> print(np.isclose(ut3.pair(Hv, u, masks), ut3.pair((g(1e-4) - g(-1e-4)) / 2e-4, u, masks)))
    True
    """
    s = match_types(probe_corewise_hessian, locals(), given={'F': packing._box(order, 'probe_corewise_hessian')}, notes={**_notes(x, order, ww=ww, c=c), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'probe_corewise_hessian')
    z = ut3_sampling.ut3_probe_corewise_hessian(
        _masked(x, masks), ww.array, c.array, _masked_at(x, v, masks),
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


if common.jax_available:
    for _cls in (UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: (v.coordinates, v.shape),
            (lambda cls: lambda shape, arrays: common._rebuilt(cls, arrays, dict(coordinates=tuple(arrays), shape=shape)))(_cls))
