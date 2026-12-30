# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Corewise (per-core) coordinate operations on trees of arrays.

The Euclidean coordinate layer: add/sub/scale/map/sum/dot/norm applied leaf-by-leaf to nested
tuples of cores (``NDArrayTree``), with no dense-tensor semantics -- "corewise" is the semantic
marker for exactly this. Gotcha: ``corewise_dot``/``corewise_norm`` collapse EVERY axis (stacks
included) to a scalar; the ``corewise_stack_*`` variants keep a leading stack.
"""
from typing import Annotated, Callable, List, Optional, Sequence, Tuple, Union
import numpy as np

import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec

__all__ = [
    'corewise_equal',
    'NDArrayTree',
    'corewise_add',
    'corewise_sub',
    'corewise_scale',
    'corewise_zeros_like',
    'corewise_map',
    'corewise_stack_scale',
    'corewise_neg',
    'corewise_sum',
    'corewise_stack_sum',
    'corewise_dot',
    'corewise_stack_dot',
    'corewise_norm',
    'corewise_stack_norm',
    'corewise_err',
    'corewise_relerr',
    'corewise_logical_not',
]


###############################################
########    Corewise linear algebra    ########
###############################################

NDArrayTree = Union[int, float, NDArray, List['NDArrayTree'], Tuple['NDArrayTree',...]]


def _require_one_shape(
        x:  Union[int, float, NDArray],  # a leaf
        y:  Union[int, float, NDArray],  # the leaf at the same place
) -> None:
    """Two vectors of one space have leaves of the same shapes; numpy would repeat the smaller one."""
    if np.shape(x) != np.shape(y):
        raise ValueError('corewise: leaves of different shapes, %s and %s' % (np.shape(x), np.shape(y)))


def corewise_add(
        X:  NDArrayTree,  # any nested tree of ints/floats/arrays
        Y:  NDArrayTree,  # same tree structure and leaf shapes as X
) -> NDArrayTree:  # X+Y. same tree structure as X
    '''Add nested objects, X,Y -> X+Y.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1, (), np.ones(2)))
    >>> Y = (2*np.ones(3), (3, (), -np.ones(2)))
    >>> print(cw.corewise_add(X, Y))
    (array([3., 3., 3.]), (4, (), array([0., 0.])))
    '''
    if isinstance(X, list) or isinstance(X, tuple):
        if not isinstance(Y, (list, tuple)):
            raise TypeError('corewise: expected a list/tuple of arrays matching X, got %s' % type(Y).__name__)
        if len(X) != len(Y):
            raise ValueError('corewise: core-tuple length mismatch, %d vs %d' % (len(X), len(Y)))
        return tuple([corewise_add(x, y) for x, y in zip(X, Y)])
    else:
        _require_one_shape(X, Y)
        return X + Y


def corewise_sub(
        X:  NDArrayTree,  # any nested tree of ints/floats/arrays
        Y:  NDArrayTree,  # same tree structure and leaf shapes as X
) -> NDArrayTree:  # X-Y. same tree structure as X
    '''Subtract nested objects, X,Y -> X-Y.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1, (), np.ones(2)))
    >>> Y = (2*np.ones(3), (3, (), -np.ones(2)))
    >>> print(cw.corewise_sub(X, Y))
    (array([-1., -1., -1.]), (-2, (), array([2., 2.])))
    '''
    if isinstance(X, list) or isinstance(X, tuple):
        if not isinstance(Y, (list, tuple)):
            raise TypeError('corewise: expected a list/tuple of arrays matching X, got %s' % type(Y).__name__)
        if len(X) != len(Y):
            raise ValueError('corewise: core-tuple length mismatch, %d vs %d' % (len(X), len(Y)))
        return tuple([corewise_sub(x, y) for x, y in zip(X, Y)])
    else:
        _require_one_shape(X, Y)
        return X - Y


def corewise_scale(
        X:  NDArrayTree,                 # any nested tree of ints/floats/arrays
        s:  Union[int, float, NDArray],  # scalar multiplier
) -> NDArrayTree:  # s*X. same tree structure as X
    '''Scale nested objects, X,s -> s*X.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1, (), np.ones(2)))
    >>> print(cw.corewise_scale(X, 1.5))
    (array([1.5, 1.5, 1.5]), (1.5, (), array([1.5, 1.5])))
    '''
    if isinstance(X, list) or isinstance(X, tuple):
        return tuple([corewise_scale(x, s) for x in X])
    else:
        return s*X


def corewise_zeros_like(
        X: NDArrayTree,  # any nested tree of ints/floats/arrays
) -> NDArrayTree:  # zeros with X's tree structure and leaf shapes (numpy/jax inferred from X)
    '''Tree of zeros matching ``X``'s structure and leaf shapes/backend. ``X``'s values are not read: a ``nan`` gives 0.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1.0, (), np.ones(2)))
    >>> print(cw.corewise_zeros_like(X))
    (array([0., 0., 0.]), (0.0, (), array([0., 0.])))
    '''
    use_jax = tree_contains_jax(X)
    xnp, _, _ = get_backend(False, use_jax)
    return corewise_map(lambda x: xnp.zeros_like(x) if is_ndarray(x) else type(x)(0), X)


def corewise_map(
        f:    Callable[..., Union[int, float, NDArray]],  # applied to matching leaves: f(leaf_X0, leaf_X1, ...) -> leaf
        *Xs:  NDArrayTree,                                # one or more identically-structured trees
) -> NDArrayTree:  # tree of f-results, same structure as the inputs
    '''Apply ``f`` elementwise over the leaves of one or more identically-structured trees (the general
    tree map the corewise ops are special cases of; used e.g. for an Adam moment update over the cores).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(2), (3.0,))
    >>> print(cw.corewise_map(lambda x: x + 1, X))
    (array([2., 2.]), (4.0,))
    >>> print(cw.corewise_map(lambda a, b: a * b, X, X))
    (array([1., 1.]), (9.0,))
    '''
    if isinstance(Xs[0], list) or isinstance(Xs[0], tuple):
        if any(not isinstance(X, (list, tuple)) or len(X) != len(Xs[0]) for X in Xs):
            raise ValueError('corewise_map: the trees have different structures')
        return tuple([corewise_map(f, *xs) for xs in zip(*Xs)])
    return f(*Xs)


def corewise_neg(X: NDArrayTree) -> NDArrayTree:
    '''Negate nested objects, X -> -X.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1, (), np.ones(2)))
    >>> print(cw.corewise_neg(X))
    (array([-1., -1., -1.]), (-1, (), array([-1., -1.])))
    '''
    if isinstance(X, list) or isinstance(X, tuple):
        return tuple([corewise_neg(x) for x in X])
    else:
        return -X


def corewise_sum(
        X:     NDArrayTree,                             # any nested tree of ints/floats/arrays
        axis:  Union[int, Sequence[int], None] = None,  # axis/axes summed in every leaf (None -> all)
) -> NDArrayTree:  # same tree structure as X, summed axes removed
    '''Sum each array in a nested object along the given axis or axes, X -> sum(X, axis).

    The same axis or axes are summed in every leaf array, leaving the tree structure intact.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones((2,3)), (np.ones((2,4)),))
    >>> print(cw.corewise_sum(X, axis=0))
    (array([2., 2., 2.]), (array([2., 2., 2., 2.]),))
    '''
    use_jax = tree_contains_jax(X)
    xnp, _, _ = get_backend(False, use_jax)

    if isinstance(X, list) or isinstance(X, tuple):
        return tuple([corewise_sum(x, axis=axis) for x in X])
    else:
        return xnp.sum(X, axis=axis)


def corewise_dot(
        X:  NDArrayTree,  # any nested tree of ints/floats/arrays
        Y:  NDArrayTree,  # same tree structure and leaf shapes as X

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves, each broadcast to its leaf
) -> NDArray:  # X.Y, a scalar (collapses EVERY axis, stacks included); entries outside mask contribute 0
    '''Dot product of nested objects, X,Y -> X.Y. With ``mask``, the entries outside it contribute nothing.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones(3), (1, (), np.ones(2)))
    >>> Y = (2*np.ones(3), (3, (), -np.ones(2)))
    >>> print(cw.corewise_dot(X, Y))
    7.0
    '''
    use_jax = tree_contains_jax((X, Y))
    xnp, _, _ = get_backend(False, use_jax)

    if isinstance(X, list) or isinstance(X, tuple):
        if not isinstance(Y, (list, tuple)):
            raise TypeError('corewise: expected a list/tuple of arrays matching X, got %s' % type(Y).__name__)
        if len(X) != len(Y):
            raise ValueError('corewise: core-tuple length mismatch, %d vs %d' % (len(X), len(Y)))
        return xnp.sum(xnp.array([corewise_dot(x, y, m) for x, y, m in zip(X, Y, _mask_children(X, mask))]))
    else:
        _require_one_shape(X, Y)
        return xnp.sum(_selected(X, mask) * _selected(Y, mask))


def corewise_stack_dot(
        X:        NDArrayTree,  # tree; each leaf shape = stack_shape + (core dims)
        Y:        NDArrayTree,  # same tree structure / leaf shapes as X
        n_stack:  int,          # number of leading stack axes kept (contract the rest)

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves, each broadcast to its leaf
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of the leaves; entries outside mask contribute 0
    '''Like corewise_dot, but vectorized over the leading ``n_stack`` (stack) axes.

    Each leaf is contracted over its trailing (non-stack) axes only, keeping the leading ``n_stack``
    axes, and the per-leaf results are summed. Returns an array of shape equal to the common leading
    stack shape (a scalar when ``n_stack == 0``, matching :py:func:`corewise_dot`). With ``mask``, the
    entries outside it contribute nothing (a mask may carry the stack axes: one per stack slice).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones((2, 3)), np.ones((2, 4, 5)))   # stack=(2,), then core axes
    >>> Y = (2*np.ones((2, 3)), np.ones((2, 4, 5)))
    >>> print(cw.corewise_stack_dot(X, Y, 1))       # per-stack-slice: 2*3 + 4*5 = 26
    [26. 26.]
    >>> M = (np.array([[True, True, False], [True, True, True]]), np.ones((2, 4, 5), dtype=bool))
    >>> print(cw.corewise_stack_dot(X, Y, 1, mask=M))   # slice 0 without its last Tucker entry: 2*2 + 20
    [24. 26.]
    '''
    use_jax = tree_contains_jax((X, Y))
    xnp, _, _ = get_backend(False, use_jax)

    if isinstance(X, list) or isinstance(X, tuple):
        if not isinstance(Y, (list, tuple)):
            raise TypeError('corewise: expected a list/tuple of arrays matching X, got %s' % type(Y).__name__)
        if len(X) != len(Y):
            raise ValueError('corewise: core-tuple length mismatch, %d vs %d' % (len(X), len(Y)))
        parts = [corewise_stack_dot(x, y, n_stack, m) for x, y, m in zip(X, Y, _mask_children(X, mask))]
        return sum(parts[1:], parts[0]) if parts else 0.0          # from the first part: 0.0 + a float32 is float64 on numpy 1
    else:
        _require_one_shape(X, Y)
        return xnp.sum(_selected(X, mask) * _selected(Y, mask), axis=tuple(range(n_stack, xnp.ndim(X))))


def corewise_stack_scale(
        X:  NDArrayTree,                              # tree; each leaf shape = stack_shape + (core dims)
        s:  Annotated[NDArray, Spec(shape='stack')],  # one factor per stack element; stack is the leading s.ndim axes
                                                      #   of each leaf
) -> NDArrayTree:  # same tree structure as X, each leaf scaled
    '''Scale each leaf by a per-stack-slice factor ``s``, broadcasting ``s`` over each leaf's trailing
    (non-stack) axes.

    ``s`` has shape equal to the leading stack shape; each leaf has shape ``stack_shape + (core dims)``.
    A scalar ``s`` (ndim 0) scales every entry uniformly, matching :py:func:`corewise_scale`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones((2, 3)), np.ones((2, 4, 5)))   # stack=(2,), then core axes
    >>> out = cw.corewise_stack_scale(X, np.array([10., 100.]))
    >>> print(out[0][:, 0], out[1][:, 0, 0])
    [ 10. 100.] [ 10. 100.]
    '''
    use_jax = tree_contains_jax((X, s))
    xnp, _, _ = get_backend(False, use_jax)
    s = xnp.asarray(s)
    k = s.ndim
    def go(x):
        if isinstance(x, list) or isinstance(x, tuple):
            return tuple([go(xi) for xi in x])
        return x * s.reshape(s.shape + (1,) * (xnp.ndim(x) - k))
    return go(X)


def _divided(
        X:  NDArrayTree,                                                      # a tree, as in corewise_stack_scale
        s:  Annotated[Union[int, float, NDArray], Spec(shape='() | stack')],  # a number, or one per stack element
) -> NDArrayTree:  # X / s. same tree structure as X
    '''``X / s``, with ``s`` against the leaves as in :py:func:`corewise_stack_scale`. Not ``X`` times ``1 / s``, which overflows
    for ``s`` below about 6e-309 (3e-39 in single precision), also where the quotient is an ordinary number.'''
    if type(s) in (bool, int, float) and s == 0:
        raise ZeroDivisionError('division by zero')     # as Python's own numbers do; an array over 0 is inf or nan
    k = np.ndim(s)
    return corewise_map(lambda x: x / (s if k == 0 else s[(...,) + (None,) * (np.ndim(x) - k)]), X)


def corewise_stack_sum(
        X:        NDArrayTree,                      # tree; each leaf shape = stack_shape + (core dims)
        axis:     Union[int, Sequence[int], None],  # stack axis/axes (None -> all; negatives wrap rel. to n_stack)
        n_stack:  int,                              # number of leading stack axes axis is normalized against
) -> NDArrayTree:  # same tree structure as X, summed stack axes removed
    '''Sum each leaf over stack axes, vectorized.

    Normalizes ``axis`` against the ``n_stack`` leading (stack) axes (``None`` -> all of them; negative
    axes wrap relative to ``n_stack``), then :py:func:`corewise_sum` over those axes.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones((2, 3, 4)),)   # stack=(2, 3), then a core axis
    >>> print(cw.corewise_stack_sum(X, None, 2)[0].shape)   # sum both stack axes
    (4,)
    '''
    if axis is None:
        axis = tuple(range(n_stack))
    axes = axis if isinstance(axis, (tuple, list)) else (axis,)
    for ax in axes:
        if not -n_stack <= ax < n_stack:
            raise ValueError('corewise_stack_sum: axis %d out of range for %d stack axes' % (ax, n_stack))
    return corewise_sum(X, axis=tuple(ax % n_stack for ax in axes))


def corewise_norm(
        X: NDArrayTree,  # any nested tree of ints/floats/arrays

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves (as corewise_dot)
) -> NDArray:  # ||X||, a scalar (collapses EVERY axis, stacks included); over the entries inside mask
    '''Norm of nested objects, X -> ||X||. With ``mask``, over the entries inside it only. It is right wherever the norm is
    representable, also where its square, the :py:func:`corewise_dot` of ``X`` with itself, is not.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.array([1,2,3]), (4, (), np.array([5,6])))
    >>> print(cw.corewise_norm(X))
    9.539392014169456
    >>> print(np.sqrt(1**2 + 2**2 + 3**2 + 4**2 + 5**2 + 6**2))
    9.539392014169456
    '''
    return corewise_stack_norm(X, 0, mask)


def corewise_stack_norm(
        X:        NDArrayTree,  # tree; each leaf shape = stack_shape + (core dims)
        n_stack:  int,          # number of leading stack axes kept (one norm per stack slice)

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves (as corewise_stack_dot)
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of the leaves; over the entries inside mask
    '''Like :py:func:`corewise_norm`, but vectorized over the leading ``n_stack`` (stack) axes.

    Returns an array of shape equal to the common leading stack shape -- one norm per stack slice
    (a scalar when ``n_stack == 0``, matching :py:func:`corewise_norm`). It is right wherever the norm is
    representable, also where its square, the :py:func:`corewise_stack_dot` of ``X`` with itself, is not. Use this (not
    :py:func:`corewise_norm`, which collapses *every* axis including the stack) for a vectorized norm.
    With ``mask``, over the entries inside it only.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.ones((2, 3)), np.ones((2, 4, 5)))   # stack=(2,), then core axes
    >>> print(cw.corewise_stack_norm(X, 1))         # sqrt(3 + 20) per slice
    [4.79583152 4.79583152]
    '''
    use_jax = tree_contains_jax(X)
    xnp, _, _ = get_backend(False, use_jax)

    def rows(x, m):  # the leaves below x, each flattened behind its stack
        if isinstance(x, (list, tuple)):
            return [row for child, m_child in zip(x, _mask_children(x, m)) for row in rows(child, m_child)]
        stack, core = xnp.shape(x)[:n_stack], xnp.shape(x)[n_stack:]
        return [xnp.reshape(_selected(x, m), stack + (int(np.prod(core)),))]
    leaves = rows(X, mask)
    if not leaves:
        return 0.0
    row = xnp.concatenate(leaves, axis=-1)
    largest = linalg._largest_magnitude(row, 1)
    scaled = row / largest                          # squared in place of row, whose squares may overflow
    return largest[..., 0] * xnp.sqrt(xnp.sum(scaled * scaled, axis=-1))


def corewise_err(
        X_true:  NDArrayTree,  # reference tree of ints/floats/arrays
        X:       NDArrayTree,  # same tree structure and leaf shapes as X_true

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves (as corewise_dot)
) -> NDArray:  # ||X_true - X||, a scalar; over the entries inside mask
    return corewise_norm(corewise_sub(X_true, X), mask)


def corewise_relerr(
        X_true:  NDArrayTree,  # reference tree of ints/floats/arrays
        X:       NDArrayTree,  # same tree structure and leaf shapes as X_true

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves (as corewise_dot)
) -> NDArray:  # ||X_true - X|| / ||X_true||, a scalar; over the entries inside mask
    return corewise_err(X_true, X, mask) / corewise_norm(X_true, mask)


def corewise_logical_not(X: NDArrayTree) -> NDArrayTree:
    '''Perform logical not operation on nested objects

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> X = (np.array([True, False, False]), (True, (), np.array([False, True, False])))
    >>> Y = cw.corewise_logical_not(X)
    >>> print(Y[0], bool(Y[1][0]), Y[1][1], Y[1][2])   # scalar via bool(): numpy-1/2-stable repr
    [False  True  True] False () [ True False  True]
    '''
    use_jax = tree_contains_jax(X)
    xnp, _, _ = get_backend(False, use_jax)

    if isinstance(X, list) or isinstance(X, tuple):
        if not X:
            return ()
        else:
            return tuple([corewise_logical_not(x) for x in X])
    else:
        return xnp.logical_not(X)



def corewise_equal(
        X:  NDArrayTree,  # tree of arrays
        Y:  NDArrayTree,  # tree to compare against

        mask: Optional[NDArrayTree] = None,  # None, or X's tree of bool leaves, each broadcast to its leaf
) -> bool:  # single bool: identical trees (inside mask)
    """Bitwise equality of two array trees: the same nesting structure and every leaf
    ``np.array_equal`` (shape and values exactly). Returns ``False`` on ANY mismatch -- structure,
    shape, or values -- and never raises: representational equality is a total question (the
    ``np.array_equal`` convention). The representation-level half of the library's explicit equality
    checks (the numerical half is each class's ``allclose``).

    With ``mask``, the structure and the leaf shapes are compared as before, and the values only inside
    the mask (by numpy's rule: a ``nan`` inside is unequal to itself); entries outside it are ignored. A
    mask whose tree does not match ``X``'s raises ``ValueError`` (a caller's error, not an inequality).
    """
    if isinstance(X, Sequence) != isinstance(Y, Sequence):
        return False
    if isinstance(X, Sequence):
        masks = _mask_children(X, mask)
        return len(X) == len(Y) and all(corewise_equal(x, y, m) for x, y, m in zip(X, Y, masks))
    x, y = np.asarray(X), np.asarray(Y)
    if mask is None:
        return bool(np.array_equal(x, y))
    return x.shape == y.shape and bool(np.array_equal(_selected(x, mask), _selected(y, mask)))


def _mask_children(
        X:     Sequence[NDArrayTree],  # a tuple/list node of a tree
        mask:  Optional[NDArrayTree],  # None, or the matching node of a mask tree
) -> Sequence[Optional[NDArrayTree]]:  # one mask (or None) per child of X
    """The masks of ``X``'s children: all ``None`` without a mask; else ``mask``'s own children, which must
    match ``X``'s (a ``ValueError`` otherwise)."""
    if mask is None:
        return [None] * len(X)
    if not isinstance(mask, (list, tuple)) or len(mask) != len(X):
        raise ValueError('corewise: the mask tree does not match X (a %s where X has a %d-tuple)'
                         % (type(mask).__name__, len(X)))
    return mask


def _selected(
        x:     NDArray,                # a leaf of X (numpy or jax)
        mask:  Optional[NDArrayTree],  # None, or the matching node of a mask tree
) -> NDArray:  # x, or x masked, on x's own array module and dtype
    """``x`` with the entries outside ``mask`` set to zero;
    ``x`` itself when there is no mask, so ``mask=None`` runs today's code."""
    if mask is None:
        return x
    if isinstance(mask, (list, tuple)) or np.broadcast_shapes(np.shape(mask), np.shape(x)) != np.shape(x):
        raise ValueError('corewise: the mask leaf does not broadcast to the leaf of shape %s' % (np.shape(x),))
    xnp, _, _ = get_backend(False, is_jax_ndarray(x) or is_jax_ndarray(mask))
    return xnp.where(mask_numpy(mask).asarray(mask, dtype=bool), x, xnp.zeros((), dtype=xnp.result_type(x)))

