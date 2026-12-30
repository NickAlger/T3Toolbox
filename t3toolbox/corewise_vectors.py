# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Vectors and covectors of the core space: ``T3CorewiseTangent``, ``T3CorewiseCotangent`` and their uniform twins
``UT3CorewiseTangent``, ``UT3CorewiseCotangent``.

The core space of Tucker tensor trains of fixed shapes is flat: a point is a T3's cores ``(B, G)``, and a vector is
a pair of arrays ``(dB, dG)`` of the cores' shapes, with no frame and no base point. A covector is the same kind of
pair, read as the linear functional ``v ↦ Σ ⟨g, v⟩`` over all entries (:py:meth:`T3CorewiseCotangent.pair`). The
geometry of this space is :py:data:`~t3toolbox.manifold.COREWISE`: its metric is the coordinate dot, its Riesz map the
identity (on tied factors, the group mean), its retraction the addition of cores.

The tensor of a vector at ``x`` is ``x.pushforward(v)``, closed with ``x.pushforward_boundaries(v)``; the corewise sampling
methods of the tensor classes take a vector as a direction and return a covector from a transpose or a Hessian product.
"""
import functools as ft
import os
from dataclasses import dataclass
from typing import Annotated, BinaryIO, List, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.tucker_tensor_train as t3            # read when a signature is: the tensor modules import
import t3toolbox.uniform_tucker_tensor_train as ut3   #   this one
from t3toolbox.backend.base.common import NDArray, tree_contains_jax, to_jax, to_numpy
from t3toolbox.backend.base.type_patterns import Spec, class_pattern, match_types

_NOT_A_TENSOR = ('{}: a corewise vector or covector is not a tensor. The point with the cores x + v is '
                 'COREWISE.retract(x, v); the tensor of v at x is x.pushforward(v)')


def _refuse_tensor_arithmetic(
        other:  object,  # the other operand of a T3's arithmetic
        op:     str,     # 'x + v', 'x * v', ...
) -> None:
    """``TypeError`` when a T3's arithmetic meets a corewise vector or covector (structural, every mode)."""
    if isinstance(other, (_CorewiseCoordinates, _UniformCorewiseCoordinates)):
        raise TypeError(_NOT_A_TENSOR.format(op))


def _is_tensor(obj: object) -> bool:   # a TuckerTensorTrain or a UniformTuckerTensorTrain
    return isinstance(obj, (t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain))


def _core_shapes(
        arrays: Tuple[
            Annotated[Sequence[NDArray], Spec(name='dB', len='d', elm_shape='stack+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='dG', len='d', elm_shape='stack+(r[i], n[i], r[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[Tuple[int, int], ...],      Spec(name='shapes of dB', len='d', elm_value='(n[i], N[i])')],
    Annotated[Tuple[Tuple[int, int, int], ...], Spec(name='shapes of dG', len='d', elm_value='(r[i], n[i], r[i+1])')],
]:
    return (tuple(tuple(np.shape(a))[-2:] for a in arrays[0]), tuple(tuple(np.shape(a))[-3:] for a in arrays[1]))


# The point of a ragged vector is ragged: what to do with a uniform one.
_RAGGED_POINT_NOTES = {'x': 'A uniform point takes the uniform vectors (UT3CorewiseTangent.zeros(x)); x.to_t3() is the '
                            'ragged point.'}
_UNIFORM_POINT_NOTES = {'x': 'A ragged point takes the ragged vectors (T3CorewiseTangent.zeros(x)); '
                             'UniformTuckerTensorTrain.from_t3(x) is the uniform point.'}


############################################
##########    The ragged layer    ##########
############################################

@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class _CorewiseCoordinates(common.ExplicitEquality):
    """Core-shaped arrays ``(dB, dG)``: the fields and members :py:class:`T3CorewiseTangent` and
    :py:class:`T3CorewiseCotangent` share (structure, arithmetic, stacks, flattening, persistence). Not public."""
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]

    def __post_init__(self):
        pair = self.coordinates
        if isinstance(pair, (tuple, list)) and len(pair) == 2 and all(isinstance(f, (tuple, list)) for f in pair):
            object.__setattr__(self, 'coordinates', (tuple(pair[0]), tuple(pair[1])))
        self.validate()

    def validate(self) -> None:
        """Check that ``(dB, dG)`` have the shapes of a T3's cores, with one stack in front; raise otherwise."""
        match_types(type(self).__name__, coordinates=(self.coordinates, class_pattern(type(self)).body.patterns[0]))
        if not self.coordinates[0]:
            raise ValueError('%s: dB and dG must have one array per site, d >= 1; got none' % type(self).__name__)

    @property
    def tucker_coordinates(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='K+C+(n[i], N[i])')]:
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')]:
        return self.coordinates[1]

    @property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]:
        return self.coordinates

    @property
    def d(self) -> int:
        return len(self.coordinates[0])

    @ft.cached_property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        return tuple(int(np.shape(b)[-1]) for b in self.coordinates[0])

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K+C')]:
        """The leading axes of every array (a point's stack ``C`` is the trailing part when paired with it)."""
        return tuple(np.shape(self.coordinates[0][0]))[:-2]

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.coordinates)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries."""
        return sum(int(np.size(c)) for fam in self.coordinates for c in fam)

    def __repr__(self) -> str:
        n = tuple(int(np.shape(b)[-2]) for b in self.coordinates[0])
        r = tuple(int(np.shape(g)[-3]) for g in self.coordinates[1]) + (int(np.shape(self.coordinates[1][-1])[-1]),)
        return '%s(shape=%s, tucker_ranks=%s, tt_ranks=%s, stack_shape=%s)' % (
            type(self).__name__, self.shape, n, r, self.stack_shape)

    def _like(self, coordinates):
        return type(self)(coordinates)

    def to_jax(self):
        """Copy with every array converted to jax."""
        return self._like(tuple(tuple(to_jax(c) for c in fam) for fam in self.coordinates))

    def to_numpy(self):
        """Copy with every array converted to numpy."""
        return self._like(tuple(tuple(to_numpy(c) for c in fam) for fam in self.coordinates))

    def copy(self):
        """Deep copy."""
        return self._like(tuple(tuple(c.copy() for c in fam) for fam in self.coordinates))

    def _require_class(self, other: object, who: str, other_type: Optional[type] = None) -> None:
        """``TypeError`` unless ``other`` is of the class ``other_type`` (default this one); a tensor is named as one."""
        other_type = type(self) if other_type is None else other_type
        if _is_tensor(other):
            raise TypeError(_NOT_A_TENSOR.format('v %s x' % who if who in ('+', '-') else who))
        if type(other) is not other_type:
            raise TypeError('%s takes a %s, not a %s' % (who, other_type.__name__, type(other).__name__))

    def __add__(
            self,
            other: '_CorewiseCoordinates',  # of this class
    ):                                      # of this class
        """The sum, entry by entry; the same core shapes and stack."""
        self._require_class(other, '+')
        match_types(_CorewiseCoordinates.__add__, locals(), who='+')
        return self._like(cw.corewise_add(self.coordinates, other.coordinates))

    def __sub__(
            self,
            other: '_CorewiseCoordinates',  # of this class
    ):                                      # of this class
        """The difference, entry by entry; the same core shapes and stack."""
        self._require_class(other, '-')
        match_types(_CorewiseCoordinates.__sub__, locals(), who='-')
        return self._like(cw.corewise_sub(self.coordinates, other.coordinates))

    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ):  # of this class
        """Times a number, or each vector of the stack times its own: an array ``s`` has the shape ``K + C`` of the whole stack."""
        if _is_tensor(s):
            raise TypeError(_NOT_A_TENSOR.format('v * x'))
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('v * s takes a number s, or one for each vector of the stack (shape K + C = %s), for a %s v; got %s of shape %s'
                            % (self.stack_shape, type(self).__name__, type(s).__name__, np.shape(s)))
        return self._like(cw.corewise_stack_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ):  # of this class
        """Divided by a number, or each vector of the stack by its own, with ``s`` as in ``v * s``."""
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('%s / s takes a number s, or one for each vector of the stack (shape K + C = %s); got %s of shape %s'
                            % (type(self).__name__, self.stack_shape, type(s).__name__, np.shape(s)))
        return self._like(cw._divided(self.coordinates, s))

    def __neg__(self):
        return self * (-1.0)

    def _coordinate_dot(self, other: '_CorewiseCoordinates') -> Annotated[NDArray, Spec(shape='K+C')]:   # the dot of all entries
        return cw.corewise_stack_dot(self.coordinates, other.coordinates, len(self.stack_shape))

    def allclose(
            self,
            other: '_CorewiseCoordinates',  # of this class

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  float = 0.0,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per stack element, where ``||self - other|| <= atol + rtol * max(||self||, ||other||)``, the
        norms of the arrays. Both of this class, with the same core shapes and stack."""
        who = '%s.allclose' % type(self).__name__
        self._require_class(other, who)
        match_types(_CorewiseCoordinates.allclose, locals(), who=who)
        if rtol is None:
            rtol = safety.comparison_rtol(self.coordinates + other.coordinates)
        xnp, _, _ = common.get_backend(False, self.contains_jax or other.contains_jax)
        norm = lambda v: cw.corewise_stack_norm(v.coordinates, len(v.stack_shape))
        diff = self._like(cw.corewise_sub(self.coordinates, other.coordinates))
        return norm(diff) <= atol + rtol * xnp.maximum(norm(self), norm(other))

    @classmethod
    def zeros(
            cls,
            x:                    't3.TuckerTensorTrain',                    # the point
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ):  # of this class, stack K+C
        """Zero arrays of the shapes of ``x``'s cores, with the stack ``K + C`` (numpy or jax as ``x``)."""
        match_types(_CorewiseCoordinates.zeros, locals(), who='%s.zeros' % cls.__name__, notes=_RAGGED_POINT_NOTES)
        full = tuple(tangent_stack_shape) + tuple(x.stack_shape)
        return cls(fv_operations.fv_coordinates_zeros(_core_shapes(x.data), full, tree_contains_jax(x.data)))

    def to_vector(self) -> Annotated[NDArray, Spec(shape='(m,)')]:
        """The arrays flattened to one vector, ``dB`` then ``dG``, in the layout of ``x.to_vector()``;
        :py:meth:`from_vector` inverts it."""
        return t3_conversions.t3_to_vector(self.coordinates)

    @classmethod
    def from_vector(
            cls,
            flat:                 Annotated[NDArray, Spec(shape='(m,)')],  # from to_vector
            x:                    't3.TuckerTensorTrain',                  # the point
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ):  # of this class, stack K+C
        """The arrays of the shapes of ``x``'s cores, stack ``K + C``, from one flat vector; the inverse of
        :py:meth:`to_vector`."""
        match_types(_CorewiseCoordinates.from_vector, locals(), who='%s.from_vector' % cls.__name__,
                    notes=_RAGGED_POINT_NOTES)
        full = tuple(tangent_stack_shape) + tuple(x.stack_shape)
        return cls(fv_operations.fv_coordinates_from_vector(flat, _core_shapes(x.data), stack_shape=full))

    def save(
            self,
            file: Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
    ) -> None:
        """Save the arrays to a ``.npz`` file (load with :py:meth:`load`). A file holds one object: a second one saved into the same open
        file hides the first from ``load``."""
        common.save_core_families(file, self.coordinates, kind=type(self).__name__)

    @classmethod
    def load(
            cls,
            file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
            use_jax:  bool = False,
    ):  # of this class
        """Load what :py:meth:`save` saved; a file saved by another class raises ``ValueError``."""
        f = common.load_core_families(file, kind=cls.__name__)
        v = cls((f[0], f[1]))
        return v.to_jax() if use_jax else v

    def unstack(self):
        """Unstack over the whole stack into a nested tuple shaped like :py:attr:`stack_shape`."""
        tree = t3_operations.t3_unstack(self.coordinates)
        return _leaves_map(tree, len(self.stack_shape), lambda leaf: self._like(leaf))

    @classmethod
    def stack(
            cls,
            tree,  # nested tuples of objects of this class
    ):             # of this class, the tree's levels before the leaves' own stack
        """Stack a nested tuple of objects of this class, of one core shape and stack, over new leading axes; the
        inverse of :py:meth:`unstack`."""
        stacking.require_no_empty_branch(tree, '%s.stack' % cls.__name__)
        leaves = []                                     # (how the user writes it, the object), in order

        def _walk(t, path):
            if isinstance(t, (_CorewiseCoordinates, _UniformCorewiseCoordinates)):
                if not isinstance(t, cls):
                    raise TypeError('expected %s leaves, got a %s' % (cls.__name__, type(t).__name__))
                leaves.append((path, t))
            else:
                for k, sub in enumerate(t):
                    _walk(sub, '%s[%d]' % (path, k))
        _walk(tree, 'tree')
        match_types('%s.stack' % cls.__name__, **{path: (v.coordinates, class_pattern(cls).body.patterns[0])
                                                 for path, v in leaves})
        return cls(t3_operations.t3_stack(_leaves_map(tree, None, lambda leaf: leaf.coordinates)))


def _flatten(tree, cls: type) -> List:
    """The leaves of a nested tuple of objects of class ``cls``, in row-major order."""
    if isinstance(tree, (_CorewiseCoordinates, _UniformCorewiseCoordinates)):
        if not isinstance(tree, cls):
            raise TypeError('expected %s leaves, got a %s' % (cls.__name__, type(tree).__name__))
        return [tree]
    out = []
    for sub in tree:
        out.extend(_flatten(sub, cls))
    return out


def _leaves_map(tree, depth, func):
    """``func`` on each leaf of a nested tuple: at ``depth`` levels, or (``None``) at each vector object."""
    if depth == 0 or (depth is None and isinstance(tree, (_CorewiseCoordinates, _UniformCorewiseCoordinates))):
        return func(tree)
    return tuple(_leaves_map(sub, None if depth is None else depth - 1, func) for sub in tree)


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class T3CorewiseTangent(_CorewiseCoordinates):
    """A vector of the core space: arrays ``(dB, dG)`` of the shapes of a T3's cores, with no frame and no base point.

    ``dB[i]`` has shape ``S + (n[i], N[i])`` and ``dG[i]`` shape ``S + (r[i], n[i], r[i+1])``, with one stack ``S``
    (:py:attr:`stack_shape`) on every array. At a point ``x`` of stack ``C`` the stack is ``K + C``: ``K`` vectors at
    each point. Its tensor at ``x`` is ``x.pushforward(v)``, closed with ``x.pushforward_boundaries(v)``: the derivative of
    ``(B, G) ↦`` the tensor along ``v``; two vectors with the same tensor differ by a gauge direction of the cores, and are
    still different vectors here, since the core space has no gauge. The metric is the coordinate dot (:py:meth:`coordinate_dot`,
    ``COREWISE.inner``). A covector is a :py:class:`T3CorewiseCotangent`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
    >>> v = t3m.COREWISE.randn(x, (2,))                    # K = (2,): Gaussian arrays of x's core shapes
    >>> print(type(v).__name__, v.stack_shape, v.tt_coordinates[1].shape)
    T3CorewiseTangent (2,) (2, 2, 4, 2)
    >>> w = 2 * v - v
    >>> print(bool(np.all(w.allclose(v))), v.coordinate_dot(v).shape)
    True (2,)
    """
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='dB', space='X', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='dG', space='X', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]

    def coordinate_dot(
            self,
            other: 'T3CorewiseTangent',
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The dot of all entries, per stack element: the metric of the core space.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> u, v = t3m.COREWISE.randn(x), t3m.COREWISE.randn(x)
        >>> print(round(float(u.coordinate_dot(v)), 6))
        -13.389612
        >>> bool(np.isclose(u.coordinate_dot(v), np.dot(u.to_vector(), v.to_vector())))
        True
        """
        self._require_class(other, 'T3CorewiseTangent.coordinate_dot')
        match_types(T3CorewiseTangent.coordinate_dot, locals())
        return self._coordinate_dot(other)

    def coordinate_norm(self) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of all entries, per stack element."""
        return cw.corewise_stack_norm(self.coordinates, len(self.stack_shape))


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class T3CorewiseCotangent(_CorewiseCoordinates):
    """A covector of the core space: arrays ``g = (gB, gG)`` of the shapes of a T3's cores, read as the linear
    functional ``v ↦ Σ ⟨g, v⟩`` over all entries (:py:meth:`pair`).

    The shapes and the stack are those of :py:class:`T3CorewiseTangent`. The corewise transposes of the sampling
    maps return covectors (``x.apply_corewise_transpose(ww, c)``: the derivative of ``⟨c, x.apply(ww)⟩`` in the
    cores), as do the corewise Hessian products. ``COREWISE.riesz`` turns a covector into the vector it represents;
    a covector has no tensor (no ``pushforward``). Arithmetic, stacks and constructors are those of the vector.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(3, N) for N in x.shape]
    >>> g = x.apply_corewise_transpose(ww, np.ones(3))      # v -> the derivative of sum(x.apply(ww)) along v
    >>> v = t3m.COREWISE.randn(x)
    >>> print(type(g).__name__, bool(np.isclose(g.pair(v), np.sum(x.apply_corewise_tangent(ww, v)))))
    T3CorewiseCotangent True
    """
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='dB', space='X*', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='dG', space='X*', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ]

    def pair(
            self,
            v: T3CorewiseTangent,
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The covector applied to the vector ``v``: the dot of all entries, per stack element. The same core shapes
        and stack.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ww = [np.random.randn(3, N) for N in x.shape]
        >>> g = x.apply_corewise_transpose(ww, np.array([1.0, -2.0, 0.5]))
        >>> v = t3m.COREWISE.randn(x)
        >>> print(round(float(g.pair(v)), 6))
        16.761348
        >>> bool(np.isclose(g.pair(v), x.apply_corewise_tangent(ww, v) @ np.array([1.0, -2.0, 0.5])))
        True
        """
        self._require_class(v, 'T3CorewiseCotangent.pair', T3CorewiseTangent)
        match_types(T3CorewiseCotangent.pair, locals())
        return self._coordinate_dot(v)


############################################
##########    The uniform layer    #########
############################################

@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class _UniformCorewiseCoordinates(common.ExplicitEquality):
    """Core-shaped supercores ``(dB, dG)`` with the point's ``shape`` and masks: the fields and members
    :py:class:`UT3CorewiseTangent` and :py:class:`UT3CorewiseCotangent` share. Not public."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]
    shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]  # the real mode sizes
    masks:  'ut3.UT3Masks'                                               # the point's rank masks; their stack is C

    def __post_init__(self):
        if isinstance(self.coordinates, (tuple, list)) and len(self.coordinates) == 2:
            object.__setattr__(self, 'coordinates', tuple(self.coordinates))
        object.__setattr__(self, 'shape', tuple(int(s) for s in self.shape))
        self.validate()

    def validate(self) -> None:
        """Check that ``(dB, dG)`` have the padded shapes of the masks' T3, with a stack ending in the masks' stack, and
        that ``shape`` has ``d`` mode sizes within the padded ``N``. A misfit raises ``ValueError`` (``TypeError`` for a
        wrong container) naming the part."""
        match_types(_UniformCorewiseCoordinates.validate, locals(), who=type(self).__name__)

    @property
    def tucker_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(n, N)', real='(mn[i], N[i])')]:
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]:
        return self.coordinates[1]

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='dB',    shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG',    shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:  # as UniformTuckerTensorTrain.data, the supercores with the stack K+C
        return self.coordinates[0], self.coordinates[1], self.shape, self.masks.data

    @property
    def d(self) -> int:
        return int(np.shape(self.coordinates[0])[0])

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K+C')]:
        """The stack axes of the supercores, after the leading site axis."""
        return tuple(np.shape(self.coordinates[0]))[1:-2]

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.coordinates)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries, the padding included."""
        return sum(int(np.size(c)) for c in self.coordinates)

    @ft.cached_property
    def _full_masks(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n,)',   value='mn')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(r,)', value='mr')],
    ]:  # the masks over the whole stack
        return ufv_masking._masks_over_stack(self.masks.data, tuple(self.masks.data[0].shape[1:-1]), self.stack_shape)

    @ft.cached_property
    def _coordinate_masks(self) -> Tuple[
        Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+K+C+(n,)', value='mn')],
        Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+K+C+(n,)', value='mn')],
        Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+K+C+(r,)', value='mr')],
        Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+K+C+(r,)', value='mr[i+1]')],
    ]:  # the corewise frame's four masks over the whole stack, for the backend
        return ufv_masking._masks_over_stack(ufv_masking.ufv_corewise_coordinate_masks(self.masks.data),
                                             tuple(self.masks.data[0].shape[1:-1]), self.stack_shape)

    def __repr__(self) -> str:
        dB, dG = self.coordinates
        return '%s(shape=%s, N=%d, n=%d, r=%d, stack_shape=%s)' % (
            type(self).__name__, self.shape, np.shape(dB)[-1], np.shape(dB)[-2], np.shape(dG)[-1], self.stack_shape)

    def _like(self, coordinates, masks=None):
        return type(self)(tuple(coordinates), self.shape, self.masks if masks is None else masks)

    def to_jax(self):
        """Copy with the supercores converted to jax (the masks stay host numpy)."""
        return self._like(tuple(to_jax(c) for c in self.coordinates))

    def to_numpy(self):
        """Copy with the supercores converted to numpy."""
        return self._like(tuple(to_numpy(c) for c in self.coordinates))

    def copy(self):
        """Deep copy."""
        return self._like(tuple(c.copy() for c in self.coordinates))

    def _check_same(
            self,
            other: Annotated[
                '_UniformCorewiseCoordinates',
                Spec(name='coordinates.dB',         shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # S is K+C, and the masks over S are self's, whether their stack M is C or more of S

            who:         str,
            other_type:  Optional[type] = None,  # None: this class
    ) -> None:
        """``other`` of the class ``other_type`` (default this one), with the same padded shapes, mode sizes, stack and
        masks over the stack (structural, every mode)."""
        other_type = type(self) if other_type is None else other_type
        if _is_tensor(other):
            raise TypeError(_NOT_A_TENSOR.format('v %s x' % who if who in ('+', '-') else who))
        if type(other) is not other_type:
            raise TypeError('%s takes a %s, not a %s' % (who, other_type.__name__, type(other).__name__))
        match_types(_UniformCorewiseCoordinates._check_same, locals(), who=who)
        if tuple(np.shape(c) for c in self.coordinates) != tuple(np.shape(c) for c in other.coordinates):
            raise ValueError('%s: different supercore shapes (%s vs %s)' % (
                who, tuple(np.shape(c) for c in self.coordinates), tuple(np.shape(c) for c in other.coordinates)))

    def __add__(
            self,
            other: Annotated[
                '_UniformCorewiseCoordinates',
                Spec(name='coordinates.dB',         shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # of this class; S is K+C, with self's masks over it (its own may have more of S than C)
    ):  # of this class
        """The sum, entry by entry; the same masks."""
        self._check_same(other, '+')
        return self._like(cw.corewise_add(self.coordinates, other.coordinates))

    def __sub__(
            self,
            other: Annotated[
                '_UniformCorewiseCoordinates',
                Spec(name='coordinates.dB',         shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # of this class; S is K+C, with self's masks over it (its own may have more of S than C)
    ):  # of this class
        """The difference, entry by entry; the same masks."""
        self._check_same(other, '-')
        return self._like(cw.corewise_sub(self.coordinates, other.coordinates))

    def __mul__(
            self,
            scalar: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):  # of this class
        """Scaled by a scalar."""
        if _is_tensor(scalar):
            raise TypeError(_NOT_A_TENSOR.format('v * x'))
        if np.ndim(scalar) != 0:
            raise TypeError('v * s takes a scalar s, for a %s v; got %s of shape %s'
                            % (type(self).__name__, type(scalar).__name__, np.shape(scalar)))
        return self._like(cw.corewise_scale(self.coordinates, scalar))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):  # of this class
        """Scaled by ``1/s``, a scalar."""
        if np.ndim(s) != 0:
            raise TypeError('%s / s takes a scalar s; got %s' % (type(self).__name__, type(s).__name__))
        return self * (1.0 / s)

    def __neg__(self):
        return self * (-1.0)

    def _coordinate_dot(self, other) -> Annotated[NDArray, Spec(shape='K+C')]:   # the dot of the real entries
        return utv_operations.utv_corewise_inner(self.coordinates, other.coordinates, self.shape,
                                                 self._coordinate_masks, len(self.stack_shape))

    def allclose(
            self,
            other: Annotated[
                '_UniformCorewiseCoordinates',
                Spec(name='coordinates.dB',         shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # of this class; S is K+C, with self's masks over it (its own may have more of S than C)

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  float = 0.0,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per stack element, where ``||self - other|| <= atol + rtol * max(||self||, ||other||)``, the
        norms of the real entries. Both of this class, with the same padded shapes, stack and masks."""
        self._check_same(other, '%s.allclose' % type(self).__name__)
        if rtol is None:
            rtol = safety.comparison_rtol(self.coordinates + other.coordinates)
        xnp, _, _ = common.get_backend(True, self.contains_jax or other.contains_jax)
        norm = lambda v: xnp.sqrt(v._coordinate_dot(v))
        return norm(self - other) <= atol + rtol * xnp.maximum(norm(self), norm(other))

    @classmethod
    def zeros(
            cls,
            x:                    'ut3.UniformTuckerTensorTrain',                    # the point
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ):  # of this class, stack K+C, x's masks
        """Zero supercores of the padded shapes of ``x``'s, with the stack ``K + C`` and ``x``'s masks."""
        match_types(_UniformCorewiseCoordinates.zeros, locals(), who='%s.zeros' % cls.__name__, notes=_UNIFORM_POINT_NOTES)
        full = (x.d,) + tuple(tangent_stack_shape) + tuple(x.stack_shape)
        xnp, _, _ = common.get_backend(True, tree_contains_jax(x.supercores))
        return cls((xnp.zeros(full + (x.n, x.N)), xnp.zeros(full + (x.r, x.n, x.r))), x.shape, x.masks)

    def save(
            self,
            file: Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
    ) -> None:
        """Save the supercores, the mode sizes and the masks to a ``.npz`` file (load with :py:meth:`load`)."""
        ufv_operations.ufv_save(file, self.data[:2], *self.data[2:], kind=type(self).__name__)

    @classmethod
    def load(
            cls,
            file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
            use_jax:  bool = False,
    ):  # of this class
        """Load what :py:meth:`save` saved; a file saved by another class raises ``ValueError``."""
        (dB, dG), shape, masks = ufv_operations.ufv_load(file, use_jax=use_jax, kind=cls.__name__)
        return cls((dB, dG), shape, ut3.UT3Masks(*masks))

    def unstack(self):  # an array-like tree (shaped like the stack) of unstacked objects of this class
        """Unstack over the whole stack into a nested tuple shaped like :py:attr:`stack_shape`; each leaf has the
        masks of its stack element."""
        return ut3._map_leaf_pairs(lambda coordinates, masks: type(self)(coordinates, self.shape, ut3.UT3Masks(*masks)),
                                   ut3_operations.ut3_unstack(self.coordinates),
                                   ut3_masking.ut3_unstack_masks(self._full_masks), len(self.stack_shape))

    @classmethod
    def stack(
            cls,
            tree,  # an array-like tree of objects of this class
    ):         # of this class; its masks have the whole stack
        """Stack a nested tuple of objects of this class, of one padded shape, mode sizes and stack, over new leading
        axes (the masks are stacked too); the inverse of :py:meth:`unstack`."""
        leaves = _flatten(tree, cls)
        key = lambda v: (tuple(np.shape(c) for c in v.coordinates), v.shape)
        if any(key(v) != key(leaves[0]) for v in leaves[1:]):
            raise ValueError('%s.stack: every leaf must have the same padded shapes, mode sizes and stack' % cls.__name__)
        coordinates = ut3_operations.ut3_stack(_leaves_map(tree, None, lambda v: v.coordinates))
        masks = ut3_masking.ut3_stack_masks(_leaves_map(tree, None, lambda v: v._full_masks))
        return cls(coordinates, leaves[0].shape, ut3.UT3Masks(*masks))


    _ragged_class = None   # the ragged twin, set on the subclasses

    def _to_ragged(self):
        """The ragged vector or covector of the real entries; stacked, a nested tuple shaped like the stack."""
        tree = ut3_conversions.ut3_to_t3(self.coordinates, self.shape, self._full_masks)

        def wrap(t):
            if common.is_ndarray(t[0][0]):
                return self._ragged_class((t[0], t[1]))
            return tuple(wrap(sub) for sub in t)
        return wrap(tree)

    @classmethod
    def _from_ragged(cls, v, x, who: str):
        if type(v) is not cls._ragged_class:
            raise TypeError('%s: expected a %s, got %s' % (who, cls._ragged_class.__name__, type(v).__name__))
        if not isinstance(x, ut3.UniformTuckerTensorTrain):
            raise TypeError('%s: x must be the UniformTuckerTensorTrain of the point, got %s' % (who, type(x).__name__))
        return cls(ut3_conversions.ut3_corewise_from_t3(x.supercores, v.coordinates, x.shape, x.masks.data), x.shape, x.masks)


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class UT3CorewiseTangent(_UniformCorewiseCoordinates):
    """A vector of the uniform core space: two supercores of the padded shapes of a uniform T3's, with its mode sizes
    and rank masks.

    The uniform twin of :py:class:`T3CorewiseTangent`::

        dB   (d,) + S + (n, N)          dB[i]: real on  tucker_edge_mask[i] x shape[i]
        dG   (d,) + S + (r, n, r)       dG[i]: real on  tt_edge_mask[i] x tucker_edge_mask[i] x tt_edge_mask[i+1]

    The masks are the point's (``x.masks``, stack ``C``), the same for every vector of a stack ``K`` in front of it;
    the padding is don't-care. Element by element it is the ragged vector of the real entries. Two vectors combine
    when their masks agree, checked in every mode.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> v = t3m.COREWISE.randn(x, (2,))                   # K = (2,)
    >>> print(type(v).__name__, v.tt_coordinates.shape, v.coordinate_norm().shape)
    UT3CorewiseTangent (3, 2, 2, 4, 2) (2,)
    """

    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]

    def coordinate_dot(
            self,
            other: Annotated[
                'UT3CorewiseTangent',
                Spec(name='coordinates.dB',         space='X', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # of this class; S is K+C, with self's masks over it (its own may have more of S than C)
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The dot of the real entries, per stack element: the metric of the core space.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x, r=4)          # padded TT width 4
        >>> u, v = t3m.COREWISE.randn(ux), t3m.COREWISE.randn(ux)
        >>> print(round(float(u.coordinate_dot(v)), 6))
        23.07553
        >>> tkm, ttm = ux.masks.data
        >>> real = ttm[:-1, :, None, None] & tkm[:, None, :, None] & ttm[1:, None, None, :]   # dG's real entries
        >>> junk = type(u)((u.tucker_coordinates, np.where(real, u.tt_coordinates, 99.0)), ux.shape, ux.masks)
        >>> bool(np.isclose(junk.coordinate_dot(v), u.coordinate_dot(v)))     # the padding does not count
        True
        """
        self._check_same(other, 'UT3CorewiseTangent.coordinate_dot')
        return self._coordinate_dot(other)

    def to_t3corewisetangent(self):  # a T3CorewiseTangent if unstacked, else a nested tree (shaped like the stack) of them
        """The ragged :py:class:`T3CorewiseTangent` of the real entries; stacked, a nested tuple shaped like the stack
        of unstacked ones (the ranks may vary across the stack). :py:meth:`from_t3corewisetangent` inverts it."""
        return self._to_ragged()

    @classmethod
    def from_t3corewisetangent(
            cls,
            v:  T3CorewiseTangent,               # the real core shapes of x
            x:  'ut3.UniformTuckerTensorTrain',  # the uniform point: its padded widths and masks
    ) -> 'UT3CorewiseTangent':
        """The vector ``v`` at the uniform point ``x``: its arrays in ``x``'s padded shapes and real slots, the padding
        zero. ``v`` must have ``x``'s real core shapes on every stack element.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.corewise_vectors as cv
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=3)
        >>> v = t3m.COREWISE.randn(x)
        >>> uv = cv.UT3CorewiseTangent.from_t3corewisetangent(v, ux)
        >>> print(uv.tt_coordinates.shape, bool(np.isclose(uv.coordinate_norm(), v.coordinate_norm())))
        (3, 3, 4, 3) True
        >>> print(bool(np.all(uv.to_t3corewisetangent().allclose(v))))
        True
        """
        match_types(UT3CorewiseTangent.from_t3corewisetangent, locals(), notes=_UNIFORM_POINT_NOTES)
        return cls._from_ragged(v, x, 'UT3CorewiseTangent.from_t3corewisetangent')

    def coordinate_norm(self) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The norm of the real entries, per stack element."""
        xnp, _, _ = common.get_backend(True, self.contains_jax)
        return xnp.sqrt(self._coordinate_dot(self))


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class UT3CorewiseCotangent(_UniformCorewiseCoordinates):
    """A covector of the uniform core space: supercores read as ``v ↦ Σ ⟨g, v⟩`` over the real entries.

    The uniform twin of :py:class:`T3CorewiseCotangent`, in the layout of :py:class:`UT3CorewiseTangent`; its value on a
    vector is :py:meth:`pair`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(3, N) for N in x.shape])
    >>> g = x.apply_corewise_transpose(ww, np.ones(3))
    >>> v = t3m.COREWISE.randn(x)
    >>> print(type(g).__name__, bool(np.isclose(g.pair(v), np.sum(x.apply_corewise_tangent(ww, v)))))
    UT3CorewiseCotangent True
    """

    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]

    def pair(
            self,
            v: Annotated[
                UT3CorewiseTangent,
                Spec(name='coordinates.dB',         space='X', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='coordinates.dG',         space='X', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+M+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+M+(r,)', value='mr')
            ],  # of this class; S is K+C, with self's masks over it (its own may have more of S than C)
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The covector applied to the vector ``v``: the dot of the real entries, per stack element. The same padded
        shapes, stack and masks."""
        self._check_same(v, 'UT3CorewiseCotangent.pair', UT3CorewiseTangent)
        return self._coordinate_dot(v)

    def to_t3corewisecotangent(self):  # a T3CorewiseCotangent if unstacked, else a nested tree (shaped like the stack) of them
        """The ragged :py:class:`T3CorewiseCotangent` of the real entries; stacked, a nested tuple shaped like the stack
        of unstacked ones. :py:meth:`from_t3corewisecotangent` inverts it."""
        return self._to_ragged()

    @classmethod
    def from_t3corewisecotangent(
            cls,
            g:  T3CorewiseCotangent,             # the real core shapes of x
            x:  'ut3.UniformTuckerTensorTrain',  # the uniform point: its padded widths and masks
    ) -> 'UT3CorewiseCotangent':
        """The covector ``g`` at the uniform point ``x``, as :py:meth:`UT3CorewiseTangent.from_t3corewisetangent`."""
        match_types(UT3CorewiseCotangent.from_t3corewisecotangent, locals(), notes=_UNIFORM_POINT_NOTES)
        return cls._from_ragged(g, x, 'UT3CorewiseCotangent.from_t3corewisecotangent')


UT3CorewiseTangent._ragged_class = T3CorewiseTangent
UT3CorewiseCotangent._ragged_class = T3CorewiseCotangent


############################################
##########    At a point    ################
############################################

def _require_at_point(
        x:     Union['t3.TuckerTensorTrain', 'ut3.UniformTuckerTensorTrain'],
        v:     object,                                                         # a corewise vector or covector, as given
        who:   str,                                                            # the caller, for the messages
        what:  str,                                                            # 'v', 'core_directions', ...
        cls:   type,                                                           # the class v must be, of x's layer
) -> None:
    """Structural, every mode: ``v`` is a ``cls`` with ``x``'s core shapes (uniform: padded shapes, mode sizes and
    masks) and a stack ``K + C`` ending in ``x``'s stack ``C``."""
    if type(v) is not cls:
        wrap = '((dB, dG))' if cls is T3CorewiseTangent else '((dB, dG), x.shape, x.masks)'
        raise TypeError('%s: %s must be a %s, got a %s (arrays of the point\'s core shapes are wrapped as %s%s)'
                        % (who, what, cls.__name__, type(v).__name__, cls.__name__,
                           wrap if cls in (T3CorewiseTangent, UT3CorewiseTangent) else ''))
    C, S = tuple(x.stack_shape), v.stack_shape
    if len(C) > len(S) or S[len(S) - len(C):] != C:
        raise ValueError('%s: %s has the stack %s; it must end with the point\'s stack C = %s' % (who, what, S, C))
    if isinstance(v, _CorewiseCoordinates):
        if _core_shapes(v.coordinates) != _core_shapes(x.data):
            raise ValueError('%s: %s has the core shapes %s; the point\'s are %s'
                             % (who, what, _core_shapes(v.coordinates), _core_shapes(x.data)))
        return
    if (tuple(np.shape(v.coordinates[0]))[-2:], tuple(np.shape(v.coordinates[1]))[-3:]) != (
            tuple(np.shape(x.supercores[0]))[-2:], tuple(np.shape(x.supercores[1]))[-3:]) or v.d != x.d:
        raise ValueError('%s: %s has supercores of shapes %s; the point\'s padded cores need %s'
                         % (who, what, tuple(np.shape(c) for c in v.coordinates),
                            tuple(np.shape(c) for c in x.supercores)))
    if v.shape != tuple(x.shape):
        raise ValueError('%s: %s has the mode sizes %s; the point has %s' % (who, what, v.shape, tuple(x.shape)))
    point = ufv_masking._masks_over_stack(x.masks.data, C, S)
    if not all(np.array_equal(a, b) for a, b in zip(v._full_masks, point)):
        raise ValueError('%s: %s has other rank masks than the point (a vector at a point of other ranks)'
                         % (who, what))


if common.jax_available:
    import jax

    # jax pytrees: the arrays are the leaves; the uniform classes keep shape and masks (value-hashed) as aux.
    for _cls in (T3CorewiseTangent, T3CorewiseCotangent):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: (v.coordinates, None),
            (lambda cls: lambda aux, children: cls(children))(_cls))
    for _cls in (UT3CorewiseTangent, UT3CorewiseCotangent):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: (v.coordinates, (v.shape, v.masks)),
            (lambda cls: lambda aux, children: cls(tuple(children), aux[0], aux[1]))(_cls))
