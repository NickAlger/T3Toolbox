# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Convert a Python tree of separate objects <-> one stacked object.

``stack``/``unstack``, ``tree_zip``, ``apply_func_to_leaf_subtrees``, and the basic
ragged/uniform twins. This is one of three distinct meanings of "stacking" in the library --
distinct from leading ``stack_shape`` batch axes on one object's cores, and from the uniform
supercore representation (``docs/batching_and_stacking.md``).

``tree_depth``, ``require_no_empty_branch``, ``get_first_leaf`` and ``trees_have_same_structure`` are internal to the library.
"""
import math
import numpy as np
from typing import Annotated, Any, Callable, List, Sequence, Tuple, Union
# from dataclasses import dataclass

from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec

# This is the "tree of separate objects <-> one stacked object" machinery -- meaning (2) of "stack"
# (NOT jax pytrees, NOT a core's stack_shape). It underpins the two-axis T3Tangent stack/unstack.
# For where this fits the broader batching design, see docs/batching_and_stacking.md (§1, §6).

__all__ = [
    'apply_func_to_leaf_subtrees',
    'stack',
    'unstack',
    'sum_leafs_along_axes',
    'basic_ragged_unstack',
    'basic_ragged_stack',
    'basic_uniform_unstack',
    'basic_uniform_stack',
    'tree_zip',
]


def _is_branch(t: Any) -> bool:
    """A tree BRANCH is a non-string sequence. ``str``/``bytes`` are sequences of themselves, so
    treating them as branches recurses forever; every tree recursion here uses this."""
    return isinstance(t, Sequence) and not isinstance(t, (str, bytes))


def tree_depth(
        t: Any,  # nested tuples of leaves
) -> int:  # nesting depth (0 for a bare leaf)
    if not _is_branch(t):
        return 0
    return tree_depth(t[0])+1

def require_no_empty_branch(
        t:    Any,  # nested tuples of objects to be stacked
        who:  str,  # the calling function, for the message
) -> None:
    """``ValueError`` where a tuple of the tree, or the tree itself, is empty: a stack of no element has no shape."""
    if _is_branch(t):
        if len(t) == 0:
            raise ValueError('%s: the tree has an empty tuple in it, or is one; a stack of no element has no shape' % who)
        for branch in t:
            require_no_empty_branch(branch, who)

def get_first_leaf(
        xx: Any,  # nested tuples of leaves
) -> Any:  # the first leaf, drilling down xx[0]...[0]
    if not _is_branch(xx):
        return xx
    return get_first_leaf(xx[0])

def trees_have_same_structure(
        tree1: Any,  # nested tuples of leaves (the structure to check)
        tree2: Any,  # nested tuples of leaves (the structure to check against)
) -> bool:  # True iff tree1 and tree2 have identical nesting structure
    """Checks if two trees (nested sequences) have the same structure.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = ((1, (2,3)),4,(5,6,7))
    >>> LS = ((None, (None, None)), None, (None, None, None))
    >>> stacking.trees_have_same_structure(T, LS)
    True

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = ((1, (2,3)),4,(5,6,7))
    >>> LS = ((None, (None)), None, (None, None, None))
    >>> stacking.trees_have_same_structure(T, LS)
    False

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = ((1, (2,3)),4,(5,6,7), ())
    >>> LS = ((None, (None)), None, (None, None, None))
    >>> stacking.trees_have_same_structure(T, LS)
    False

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T1 = ((1, (2,3)),4,(5,6,7))
    >>> T2 = ((8, (9,10)),11,(12,13,14))
    >>> T = (T1, T2)
    >>> LS = ((None, (None, None)), None, (None, None, None))
    >>> stacking.trees_have_same_structure(T, LS)
    False

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = ()
    >>> LS = ()
    >>> stacking.trees_have_same_structure(T, LS)
    True

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = (1,2,3)
    >>> LS = (4,5,6)
    >>> stacking.trees_have_same_structure(T, LS)
    True

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T = (1,2,3)
    >>> LS = (4,5,6,7)
    >>> stacking.trees_have_same_structure(T, LS)
    False
    """
    if not _is_branch(tree1): # t1 is a leaf -> t2 must be a leaf
        return not _is_branch(tree2)
    elif not _is_branch(tree2): # t2 is a leaf -> t1 must be a leaf
        return False
    else: # recurse subtrees
        if len(tree1) != len(tree2):
            return False
        return all([trees_have_same_structure(sub1, sub2) for sub1, sub2 in zip(tree1, tree2)])


def apply_func_to_leaf_subtrees(
        tree:            Any,                   # nested tuples; each leaf is itself a subtree shaped like leaf_structure
        func:            Callable[[Any], Any],  # applied to each leaf-subtree
        leaf_structure:  Any,                   # nested-tuple template defining what counts as one leaf
) -> Any:  # the tree with each leaf-subtree replaced by func of it
    """Apply a function to all "leafs" in a tree.
    A "leaf" is, itself, a subtree with the structure given in leaft_structure.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> func = lambda x: (x[0] - x[1][0], x[0] + x[1][1]) # (a,(b,c)) -> (a-b, a+c)
    >>> LS = (None, (None, None))
    >>> T1 = (1, (2, 3))
    >>> T2 = (4, (5, 6))
    >>> T3 = (7, (8, 9))
    >>> T = ((T1, T2), ((T3,),))
    >>> print(stacking.apply_func_to_leaf_subtrees(T, func, LS))
    (((-1, 4), (-1, 10)), (((-1, 16),),))
    """
    if trees_have_same_structure(tree, leaf_structure):
        return func(tree)
    else:
        return tuple([apply_func_to_leaf_subtrees(x, func, leaf_structure) for x in tree])


def stack(
        T:     Union[NDArray, float, Tuple[Any, ...]],  # nested tuples, a level per stacking level; each leaf one object: an array or
                                                        #   number, or nested tuples of them, of one structure and the same shapes
        axes:  Sequence[int],                           # one per stacking level: the target array axis of that level
) -> Union[NDArray, Tuple[Any, ...]]:  # one object of that structure, each array with the stack at axes
    """Stack array-like nested tree structure.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> randn = np.random.randn
    >>> a00, a01, a10, a11 = randn(3), randn(3), randn(3), randn(3)
    >>> b00, b01, b10, b11 = randn(4,5), randn(4,5), randn(4,5), randn(4,5)
    >>> c00, c01, c10, c11 = randn(), randn(), randn(), randn()
    >>> T00 = (a00, (b00, c00))
    >>> T01 = (a01, (b01, c01))
    >>> T10 = (a10, (b10, c10))
    >>> T11 = (a11, (b11, c11))
    >>> T = ((T00, T01), (T10, T11))
    >>> (a, (b, c)) = stacking.stack(T, axes=(0,1))
    >>> float(np.linalg.norm(a - np.array([[a00, a01], [a10, a11]])))
    0.0
    >>> float(np.linalg.norm(b - np.array([[b00, b01], [b10, b11]])))
    0.0
    >>> float(np.linalg.norm(c - np.array([[c00, c01], [c10, c11]])))
    0.0

    Stacking along different axes

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> randn = np.random.randn
    >>> a00, a01, a10, a11 = randn(3,2,1), randn(3,2,1), randn(3,2,1), randn(3,2,1)
    >>> b00, b01, b10, b11 = randn(4,5,6,9), randn(4,5,6,9), randn(4,5,6,9), randn(4,5,6,9)
    >>> c00, c01, c10, c11 = randn(7,8), randn(7,8), randn(7,8), randn(7,8)
    >>> T00 = (a00, (b00, c00))
    >>> T01 = (a01, (b01, c01))
    >>> T10 = (a10, (b10, c10))
    >>> T11 = (a11, (b11, c11))
    >>> T = ((T00, T01), (T10, T11))
    >>> (a, (b, c)) = stacking.stack(T, axes=(1,2))
    >>> float(np.linalg.norm(a - np.moveaxis(np.array([[a00, a01], [a10, a11]]), 2, 0)))
    0.0
    >>> float(np.linalg.norm(b - np.moveaxis(np.array([[b00, b01], [b10, b11]]), 2, 0)))
    0.0
    >>> float(np.linalg.norm(c - np.moveaxis(np.array([[c00, c01], [c10, c11]]), 2, 0)))
    0.0

    Stacking when there is only one, non-nested, object

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> randn = np.random.randn
    >>> a, b, c = randn(3), randn(4,5), randn()
    >>> T = (a, (b, c))
    >>> (a2, (b2, c2)) = stacking.stack(T, ())
    >>> print(np.linalg.norm(a - a2))
    0.0
    >>> print(np.linalg.norm(b - b2))
    0.0
    >>> print(np.linalg.norm(c - c2))
    0.0

    Stack non-nested single array

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> randn = np.random.randn
    >>> T = randn(3)
    >>> LS = None
    >>> T2 = stacking.stack(T, ())
    >>> print(np.linalg.norm(T - T2))
    0.0

    Stack nothing

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> randn = np.random.randn
    >>> T = ()
    >>> LS = ()
    >>> print(stacking.stack(T, ()))
    ()
    """
    use_jax = tree_contains_jax(T)
    xnp, _, _ = get_backend(False, use_jax)

    # 1. Drill down to find the 'template' of the original structure
    def get_template(obj, depth):
        if depth == 0: return obj
        return get_template(obj[0], depth - 1)

    num_stacking_levels = len(axes)
    template = get_template(T, num_stacking_levels)

    # what is read off the first branch must hold of all: nothing beyond it would be kept
    def check(node, lengths):
        if not lengths:
            if not trees_have_same_structure(node, template):
                raise ValueError('stack: the objects of a stack have one structure; one of them differs from the first')
            return
        if not _is_branch(node) or len(node) != lengths[0]:
            raise ValueError('stack: at each level the tree has branches of one length; the first has %d' % lengths[0])
        for branch in node:
            check(branch, lengths[1:])

    lengths, node = [], T
    for _ in range(num_stacking_levels):
        lengths.append(len(node))
        node = node[0]
    check(T, lengths)

    # 2. Recursive function to rebuild the structure
    def reconstruct(template_node, path_to_leaf):
        if not isinstance(template_node, Sequence):
            # Collect the sliced pieces from across the 'unstacked' tree
            def collect(current_tree, current_depth):
                if current_depth == num_stacking_levels:
                    # Navigate the original tree structure to find this specific leaf
                    node = current_tree
                    for step in path_to_leaf:
                        node = node[step]
                    return node
                return [collect(branch, current_depth + 1) for branch in current_tree]

            # xnp.array() nests the lists, putting stacking axes at the front
            stacked = xnp.array(collect(T, 0))

            # Move axes from the front (0, 1, ...) to their target positions
            # static Python ints for the axes: under jit an xnp.arange is a tracer, and moveaxis needs
            # concrete axis indices (every frontend stack() used to fail inside jit for that reason)
            stacked = xnp.moveaxis(stacked, source=tuple(range(len(axes))), destination=tuple(axes))

            # Ensure the final array is in contiguous memory order (numpy only;
            # jax arrays are managed by the compiler and have no ascontiguousarray;
            # it would give an array of shape () an axis)
            if use_jax or stacked.ndim == 0:
                return stacked
            return xnp.ascontiguousarray(stacked)

        if isinstance(template_node, Sequence):
            return tuple(reconstruct(template_node[i], path_to_leaf + [i])
                         for i in range(len(template_node)))
        return template_node

    return reconstruct(template, [])


def unstack(
        S:     Union[NDArray, Tuple[Any, ...]],  # an array, or nested tuples of arrays, all with the stack at axes
        axes:  Sequence[int],                    # one per stacking level: the array axis unstacked into that level
) -> Union[NDArray, Tuple[Any, ...]]:  # nested tuples, a level per axis; each leaf one object of the structure of S
    """Unstack nested sequence of arrays along specificed array axes.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.random.randn(4, 2,3, 5,6)
    >>> B = np.random.randn(7, 2,3, 8)
    >>> C = np.random.randn(9, 2,3)
    >>> S = ((A, B), C)
    >>> T = stacking.unstack(S, axes=(1,2))
    >>> ii, jj = 1, 2
    >>> ((Aij, Bij), Cij) = T[ii][jj]
    >>> print(np.linalg.norm(Aij - A[:,ii,jj,:,:]))
    0.0
    >>> print(np.linalg.norm(Bij - B[:,ii,jj,:]))
    0.0
    >>> print(np.linalg.norm(Cij - C[:,ii,jj]))
    0.0

    Stack then unstack:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> import t3toolbox.backend.base.corewise as cw
    >>> randn = np.random.randn
    >>> a00, a01, a10, a11 = randn(3,2), randn(3,2), randn(3,2), randn(3,2)
    >>> b00, b01, b10, b11 = randn(4,5), randn(4,5), randn(4,5), randn(4,5)
    >>> c00, c01, c10, c11 = randn(7), randn(7), randn(7), randn(7)
    >>> T00 = (a00, (b00, c00))
    >>> T01 = (a01, (b01, c01))
    >>> T10 = (a10, (b10, c10))
    >>> T11 = (a11, (b11, c11))
    >>> T = ((T00, T01), (T10, T11))
    >>> S = stacking.stack(T, axes=(0,2))
    >>> T2 = stacking.unstack(S, axes=(0,2))
    >>> print(cw.corewise_norm(cw.corewise_sub(T, T2)))
    0.0

    Unstack then stack:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.random.randn(4, 2,3, 5,6)
    >>> B = np.random.randn(7, 2,3, 8)
    >>> C = np.random.randn(9, 2,3)
    >>> S = ((A, B), C)
    >>> T = stacking.unstack(S, axes=(1,2))
    >>> ii, jj = 1, 2
    >>> S2 = stacking.stack(T, axes=(1,2))
    >>> ((A2, B2), C2) = S2
    >>> print(np.linalg.norm(A - A2))
    0.0
    >>> print(np.linalg.norm(B - B2))
    0.0
    >>> print(np.linalg.norm(C - C2))
    0.0

    When there are no axes to unstack:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.random.randn(4, 5, 6)
    >>> B = np.random.randn(7, 8)
    >>> C = np.random.randn(9)
    >>> S = ((A, B), C)
    >>> T = stacking.unstack(S, axes=())
    >>> ((A2, B2), C2) = T
    >>> print(np.linalg.norm(A2 - A))
    0.0
    >>> print(np.linalg.norm(B2 - B))
    0.0
    >>> print(np.linalg.norm(C2 - C))
    0.0

    When the tree is a single object:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.random.randn(4, 2,3, 5,6)
    >>> T = stacking.unstack(A, axes=(1,2))
    >>> ii, jj = 1, 2
    >>> Aij = T[ii][jj]
    >>> print(np.linalg.norm(Aij - A[:, ii, jj, :]))
    0.0

    When the tree is a single object and there are no objects to unstack

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.random.randn(4, 5,6)
    >>> T = stacking.unstack(A, axes=())
    >>> print(np.linalg.norm(A - T))
    0.0
    """
    def stack_shapes(x):                             # each array's own: a negative axis counts from its own end
        if is_ndarray(x):
            return [tuple(x.shape[ax] for ax in axes)]
        return [found for item in x for found in stack_shapes(item)] if isinstance(x, (list, tuple)) else []

    found = stack_shapes(S)
    if len(set(found)) > 1:
        raise ValueError('unstack: the arrays have different sizes at the axes %s: %s' % (tuple(axes), sorted(set(found))))
    stack_shape = found[0] if found else ()

    def slice_leaves(obj, current_indices):
        if is_ndarray(obj):
            idx = [slice(None)] * obj.ndim
            for ax, val in zip(axes, current_indices):
                idx[ax] = val
            return obj[tuple(idx)]
        if isinstance(obj, (list, tuple)):
            return tuple(slice_leaves(item, current_indices) for item in obj)
        return obj

    def build_tree(dim_idx, current_indices):
        if dim_idx == len(axes):
            return slice_leaves(S, current_indices)
        return tuple(build_tree(dim_idx + 1, current_indices + [ii]) for ii in range(stack_shape[dim_idx]))

    return build_tree(0, [])


def sum_leafs_along_axes(
        S:     Union[NDArray, Tuple[Any, ...]],  # tree of NDArrays (or single NDArray)
        axes:  Union[int, Tuple[int, ...]],      # array axes summed in every leaf
) -> Union[NDArray, Tuple[Any, ...]]:  # the same tree, those axes gone
    """Sum leafs of a tree of NDArrays along specified axes.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> A = np.ones((1,2,3,4))
    >>> B = np.ones((9,8,7,6,5))
    >>> C = np.ones((6,7,6,9))
    >>> S = (A, (B,C))
    >>> T = stacking.sum_leafs_along_axes(S, (1,3))
    >>> (A2, (B2, C2)) = T
    >>> print(np.linalg.norm(np.sum(A, axis=(1,3)) - A2))
    0.0
    >>> print(np.linalg.norm(np.sum(B, axis=(1,3)) - B2))
    0.0
    >>> print(np.linalg.norm(np.sum(C, axis=(1,3)) - C2))
    0.0
    """
    if is_ndarray(S):
        return S.sum(axis=axes)

    return tuple(sum_leafs_along_axes(s, axes) for s in S)


def basic_ragged_unstack(
        x:                                Tuple[Tuple[NDArray, ...], ...],  # stacked ragged array tuple (leading axes are the stack)
        first_leaf_num_nonstacking_axes:  int,                              # ndim of x[0][0] excluding stack axes -> infers stack rank
) -> Tuple[Any, ...]:  # array-like tree of ragged array tuples
    """Unstack stacked ragged array tuple into array-like tree
    """
    num_stacking_axes = len(x[0][0].shape) - first_leaf_num_nonstacking_axes
    axes = tuple(range(num_stacking_axes))
    return unstack(x, axes=axes)


def basic_ragged_stack(
        xx: Tuple[Any, ...],  # array-like tree of ragged array tuples (innermost tuple = one ragged object)
) -> Tuple[Tuple[NDArray, ...], ...]:  # single ragged array tuple, tree levels stacked into leading axes
    """Stack array-like tree of ragged array tuples into single ragged array tuple.
    """
    use_jax = tree_contains_jax(xx)
    xnp, _, _ = get_backend(False, use_jax)

    num_stacking_axes = tree_depth(xx) - 2
    stacking_axes = tuple(range(num_stacking_axes))
    return stack(xx, axes=stacking_axes)


def basic_uniform_unstack(
        x:                                Tuple[NDArray, ...],  # stacked uniform array tuple (supercores; axis 0 reserved, stack follows)
        first_leaf_num_nonstacking_axes:  int,                  # ndim of x[0] excluding stack axes -> infers stack rank
) -> Tuple[Any, ...]:  # array-like tree of uniform array tuples
    """Unstack stacked uniform array tuple into array-like tree
    """
    num_stacking_axes = len(x[0].shape) - first_leaf_num_nonstacking_axes
    axes = tuple(range(1, 1+num_stacking_axes))
    return unstack(x, axes=axes)


def basic_uniform_stack(
        xx: Tuple[Any, ...],  # array-like tree of uniform array tuples (innermost tuple = one uniform object)
) -> Tuple[NDArray, ...]:  # single uniform array tuple, tree levels stacked after axis 0
    """Stack array-like tree of uniform array tuples into single uniform array tuple.
    """
    use_jax = tree_contains_jax(xx)
    xnp, _, _ = get_backend(False, use_jax)

    num_stacking_axes = tree_depth(xx) - 1
    stacking_axes = tuple(range(1, 1+num_stacking_axes))
    return stack(xx, axes=stacking_axes)


def tree_zip(
        T1:  Any,  # nested tuples of leaves
        T2:  Any,  # nested tuples of leaves; same structure as T1
) -> Tuple[Any, ...]:  # same structure, each leaf a pair (t1, t2)
    """Zips two trees with the same structure.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.stacking as stacking
    >>> T1 = (1,(2,(3,4,5)),((6,7),8))
    >>> T2 = ('a',('b',('c','d','e')),(('f','g'),'h'))
    >>> print(stacking.tree_zip(T1, T2))
    ((1, 'a'), ((2, 'b'), ((3, 'c'), (4, 'd'), (5, 'e'))), (((6, 'f'), (7, 'g')), (8, 'h')))
    """
    if not _is_branch(T1):
        return (T1, T2)
    if not _is_branch(T2) or len(T1) != len(T2):
        raise ValueError(
            'tree_zip: trees differ in structure (a branch of length %d paired with %r); zipping them would '
            'silently truncate to the shorter branch'
            % (len(T1), ('a leaf' if not _is_branch(T2) else 'length %d' % len(T2))))
    return tuple(tree_zip(t1, t2) for t1, t2 in zip(T1, T2))


def _stack_axes(
        axis:  Union[int, Sequence[int], None],  # counted within the stack, negative from its end; None: all of them
        m:     int,                              # the number of stack axes
        who:   str,                              # the function named in an error
) -> List[int]:  # sorted, in 0..m-1
    """The stack axes an ``axis=`` argument names."""
    if axis is None:
        return list(range(m))
    axes = [int(a) for a in np.atleast_1d(np.asarray(axis, dtype=int))]
    for a in axes:
        if not -m <= a < m:
            raise ValueError('%s: axis %d is out of range for a stack C of %d axes.' % (who, a, m))
    axes = sorted(a % m for a in axes)
    if len(set(axes)) < len(axes):
        raise ValueError('%s: axis = %s names an axis of the stack C twice.' % (who, axis))
    return axes


def _summed_axes_last(
        array:   Annotated[NDArray, Spec(shape='(e,)+C+own')],
        summed:  Sequence[int],  # the axes of C to gather, from _stack_axes
        m:       int,            # the number of axes of C
) -> Annotated[NDArray, Spec(shape='(e,)+S+(k,)+own')]:  # S what is kept of C, k the product of the rest
    """A supercore, or a mask, with some of its stack axes gathered into one after the others, the last of them varying fastest."""
    kept = [a for a in range(m) if a not in summed]
    moved = array.transpose([0] + [1 + a for a in kept] + [1 + a for a in summed] + list(range(1 + m, array.ndim)))
    k = math.prod(array.shape[1 + a] for a in summed)
    return moved.reshape(moved.shape[:1 + len(kept)] + (k,) + moved.shape[1 + m:])
