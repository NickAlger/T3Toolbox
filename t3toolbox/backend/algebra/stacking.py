# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Convert a Python tree of separate objects <-> one stacked object.

``stack``/``unstack``, ``tree_zip``, ``apply_func_to_leaf_subtrees``, and the basic
ragged/uniform twins. This is one of three distinct meanings of "stacking" in the library --
distinct from leading ``stack_shape`` batch axes on one object's cores, and from the uniform
supercore representation (``docs/batching_and_stacking.md``).

``tree_depth``, ``get_first_leaf`` and ``trees_have_same_structure`` are internal to the library.
"""
import numpy as np
import typing as typ
# from dataclasses import dataclass
# import functools as ft

from t3toolbox.backend.base.common import *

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


def _is_branch(t) -> bool:
    """A tree BRANCH is a non-string sequence. ``str``/``bytes`` are sequences of themselves, so
    treating them as branches recurses forever; every tree recursion here uses this."""
    return isinstance(t, typ.Sequence) and not isinstance(t, (str, bytes))


def tree_depth(
        t,  # nested tuples of leaves
) -> int:   # nesting depth (0 for a bare leaf)
    if not _is_branch(t):
        return 0
    return tree_depth(t[0])+1

def get_first_leaf(
        xx,  # nested tuples of leaves
):           # the first leaf, drilling down xx[0]...[0]
    if not _is_branch(xx):
        return xx
    return get_first_leaf(xx[0])

def trees_have_same_structure(
        tree1,  # nested tuples of leaves (the structure to check)
        tree2,  # nested tuples of leaves (the structure to check against)
) -> bool:      # True iff tree1 and tree2 have identical nesting structure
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
    if not isinstance(tree1, typ.Sequence): # t1 is a leaf -> t2 must be a leaf
        return not isinstance(tree2, typ.Sequence)
    elif not isinstance(tree2, typ.Sequence): # t2 is a leaf -> t1 must be a leaf
        return False
    else: # recurse subtrees
        if len(tree1) != len(tree2):
            return False
        return all([trees_have_same_structure(sub1, sub2) for sub1, sub2 in zip(tree1, tree2)])


def apply_func_to_leaf_subtrees(
        tree,                  # nested tuples; each leaf is itself a subtree shaped like leaf_structure
        func: typ.Callable,    # applied to each leaf-subtree
        leaf_structure,        # nested-tuple template defining what counts as one leaf
):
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
        T,                              # array-like tree: nested tuples of arrays, one per stack element
        axes: typ.Sequence[int],        # len=num stacking levels; target array axis for each stack level
):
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

    # 2. Recursive function to rebuild the structure
    def reconstruct(template_node, path_to_leaf):
        if not isinstance(template_node, typ.Sequence):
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
            # jax arrays are managed by the compiler and have no ascontiguousarray)
            if use_jax:
                return stacked
            return xnp.ascontiguousarray(stacked)

        if isinstance(template_node, typ.Sequence):
            return tuple(reconstruct(template_node[i], path_to_leaf + [i])
                         for i in range(len(template_node)))
        return template_node

    return reconstruct(template, [])



def unstack(
        S,                              # tree of arrays (or single array) carrying stack axes to split out
        axes: typ.Sequence[int],        # len=num stacking levels; array axes to unstack into tree levels
):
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
    def get_stack_info(x):
        if is_ndarray(x):
            return x.shape, x.ndim
        for item in x:
            res = get_stack_info(item)
            if res: return res

    full_shape, ndim = get_stack_info(S)

    # Normalize axes: convert negative integers to positive equivalents
    norm_axes = [ax if ax >= 0 else ax + ndim for ax in axes]
    stack_shape = [full_shape[ax] for ax in norm_axes]

    def slice_leaves(obj, current_indices):
        if is_ndarray(obj):
            idx = [slice(None)] * obj.ndim
            for ax, val in zip(norm_axes, current_indices):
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
        S,                              # tree of NDArrays (or single NDArray)
        axes: typ.Union[int, typ.Tuple[int, ...]],  # array axes summed in every leaf
):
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
        x:                               typ.Tuple[
            typ.Tuple[NDArray, ...],     # stacked ragged array tuple (leading axes are the stack)
            ...,
        ],
        first_leaf_num_nonstacking_axes: int,  # ndim of x[0][0] excluding stack axes -> infers stack rank
):                                       # array-like tree of ragged array tuples
    """Unstack stacked ragged array tuple into array-like tree
    """
    num_stacking_axes = len(x[0][0].shape) - first_leaf_num_nonstacking_axes
    axes = tuple(range(num_stacking_axes))
    return unstack(x, axes=axes)


def basic_ragged_stack(
        xx,  # array-like tree of ragged array tuples (innermost tuple = one ragged object)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # single ragged array tuple, tree levels stacked into leading axes
    ...,
]:
    """Stack array-like tree of ragged array tuples into single ragged array tuple.
    """
    use_jax = tree_contains_jax(xx)
    xnp, _, _ = get_backend(False, use_jax)

    num_stacking_axes = tree_depth(xx) - 2
    stacking_axes = tuple(range(num_stacking_axes))
    return stack(xx, axes=stacking_axes)


def basic_uniform_unstack(
        x:                               typ.Tuple[
            NDArray,                     # stacked uniform array tuple (supercores; axis 0 reserved, stack follows)
            ...,
        ],
        first_leaf_num_nonstacking_axes: int,  # ndim of x[0] excluding axis-0 + stack axes -> infers stack rank
):                                       # array-like tree of uniform array tuples
    """Unstack stacked uniform array tuple into array-like tree
    """
    num_stacking_axes = len(x[0].shape) - first_leaf_num_nonstacking_axes
    axes = tuple(range(1, 1+num_stacking_axes))
    return unstack(x, axes=axes)


def basic_uniform_stack(
        xx,  # array-like tree of uniform array tuples (innermost tuple = one uniform object)
) -> typ.Tuple[
    NDArray,  # single uniform array tuple, tree levels stacked after axis 0
    ...,
]:
    """Stack array-like tree of uniform array tuples into single ragged array tuple.
    """
    use_jax = tree_contains_jax(xx)
    xnp, _, _ = get_backend(False, use_jax)

    num_stacking_axes = tree_depth(xx) - 1
    stacking_axes = tuple(range(1, 1+num_stacking_axes))
    return stack(xx, axes=stacking_axes)



def tree_zip(
        T1,  # nested tuples of leaves
        T2,  # nested tuples of leaves; same structure as T1
):           # same structure, each leaf a pair (t1, t2)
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


