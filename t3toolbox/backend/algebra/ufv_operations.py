# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Stateless stack/unstack for the uniform frame-coordinates layer (a UT3Frame, and coordinates at it).

Mirror of ``ut3_operations.ut3_unstack`` / ``ut3_stack`` for the bv ``.data`` layout
``(*supercores, shape, masks)``, generic over the supercore count (4 for a frame; its four rank masks). The
coordinates at a frame are bare supercores ``(V, H)``, read through the frame's masks, and stack with
:py:mod:`~t3toolbox.backend.algebra.stacking` directly. The stack lives at axes ``1 .. len(stack_shape)`` (axis 0 is
the mode index ``d``, NOT a stack axis); the supercores and all four masks unstack along it, while the
int-tuple ``shape`` is shared and woven onto every leaf. The masks' differing leading axis (``d`` vs
``d+1``) is irrelevant -- only axes ``1..k`` are sliced.

It also holds the uniform twins of the frame-level constructions of
:py:mod:`~t3toolbox.backend.algebra.fv_operations` that the optimizers need: the canonical zero-point frame
(``ufv_zero_point_frame``) and the exact Hessian's lift factors (``ufv_lift_factors``; at a shared point
``ufv_tied_lift_factors``).
"""
import dataclasses as dc
import os
import numpy as np
from typing import Annotated, Any, BinaryIO, Callable, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.sharing as sharing_module
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.algebra_types import UNIFORM_FRAME
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ufv_leaf_structure',
    'ufv_unstack',
    'ufv_stack',
    'ufv_unstack_axes',
    'ufv_stack_axes',
    'ufv_coordinates_sum_stack',
    'ufv_frame_reverse',
    'ufv_coordinates_reverse',
    'ufv_squash_tails',
    'ufv_segment',
    'ufv_concatenate',
    'ufv_save',
    'ufv_load',
    'ufv_frame_orthogonality_residual',
    'ufv_centers_consistency_residual',
    'ufv_point_cores',
    'ufv_point_coordinates',
    'ufv_zero_point_frame',
    'ufv_lift_factors',
    'ufv_tied_lift_factors',
    'ufv_absorb_weights',
    'ufv_weights_from_ut3_weights',
    'ufv_reciprocal_weights',
    'ufv_sqrt_weights',
    'ufv_concatenate_weights',
    'ufv_kronecker_weights',
    'ufv_coordinate_shapes',
]

# Uniform frame weights are (down, up, left, right, (4 coordinate edge masks)): NO `shape` (weights have no
# physical legs) and NO K: a frame weight is FRAME-LIKE -- one metric per base point, carrying the frame
# stack C, broadcast over the coordinates' K+C at absorb (docs/contributor/weighted_internals.md).

N_MASKS = 4  # a uniform frame .data holds four edge masks



def ufv_coordinate_shapes(
        frame_data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='tucker coordinate supercore shape', value='(d,)+C+(nU, M)')],
    Annotated[Tuple[int, ...], Spec(name='tt coordinate supercore shape',     value='(d,)+C+(rL, nD, rR)')],
]:  # at the padded widths; M is that of N
    """The uniform coordinate supercore shapes of a frame -- the backend twin of the frontend
    ``UT3Frame.uniform_coordinate_shapes`` (which omits the stack; this one includes it).

    The ONE place the uniform frame-to-coordinate axis convention lives, so it cannot drift. The padded
    dims are read exactly as ``UT3Frame`` and :py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations`
    read them::

        nD = down.shape[-2]    nU = up.shape[-2]    rL = left.shape[-1]    rR = right.shape[-1]    N = down.shape[-1]

    Note ``rL`` comes off the left supercore's **last** axis. Every uniform bond pads to a single ``r``,
    so the left supercore's leading and trailing bond axes happen to be equal and ``shape[-3]`` gives the
    same number today -- but that is a coincidence of the padding, not the contract, and it would break
    silently under per-edge padding. Use this function rather than indexing by hand.
    """
    match_types(ufv_coordinate_shapes, locals())
    down_sc, up_sc, left_sc, right_sc = frame_data[0], frame_data[1], frame_data[2], frame_data[3]
    d_and_stack = tuple(down_sc.shape[:-2])                                     # (d,) + C
    nD, N = down_sc.shape[-2], down_sc.shape[-1]
    nU, rL, rR = up_sc.shape[-2], left_sc.shape[-1], right_sc.shape[-1]
    return d_and_stack + (nU, N), d_and_stack + (rL, nD, rR)


def ufv_leaf_structure(
        d:             int,  # number of modes (length of the int-tuple `shape`)
        n_supercores:  int,  # the number of supercores: 4 for a UT3Frame .data leaf
) -> Tuple[Union[None, Tuple[None, ...]], ...]:  # leaf-structure template for stacking.apply_func_to_leaf_subtrees
    """Template marking one bv ``.data`` leaf ``(*supercores, shape, masks)`` for the tree machinery.

    The int-tuple ``shape`` has ``d`` int leaves, so the template must spell its length out: a bare
    ``None`` there fails to match (an int tuple is a ``Sequence``, unlike the ndarray leaves, so the
    walker would recurse into it). Mirrors ``ut3_operations.ut3_leaf_structure``.
    """
    return (None,) * n_supercores + ((None,) * d,) + ((None,) * N_MASKS,)


def _first_data_leaf(xx: Tuple) -> Tuple:  # drill to the first .data leaf without recursing into the int-tuple `shape`
    # A .data leaf has an ndarray (the first supercore) at [0]; a nesting node has a subtree (tuple) there.
    # (get_first_leaf can't be used: it would drill into `shape`, itself a Sequence.)
    while not is_ndarray(xx[0]):
        xx = xx[0]
    return xx


def ufv_unstack_axes(
        data:          Tuple,          # (*supercores, shape, masks): n_supercores arrays, int-tuple, 4-tuple of masks
        n_supercores:  int,            # the number of supercores: 4 for a frame
        axes:          Sequence[int],  # the array axes to peel into tree levels (a CONTIGUOUS run within the stack)
) -> Tuple:  # nested tuple (shaped like the peeled axes) of bv .data leaves carrying the remaining stack
    """Unstack a bv ``.data`` tuple along the GIVEN array axes (a sub-run of the stack), leaving the rest.

    Generalizes :py:func:`ufv_unstack` (which peels the whole stack) to a contiguous sub-run. The supercores and all four rank masks slice along ``axes`` (they share those stack-axis
    positions; the masks' leading ``d`` vs ``d+1`` is irrelevant since only ``axes`` are touched); ``shape``
    is shared and replicated onto every leaf.
    """
    supercores = tuple(data[:n_supercores])
    shape      = data[n_supercores]
    masks      = tuple(data[n_supercores + 1])

    tree = stacking.unstack(supercores + masks, axes=tuple(axes))

    return stacking.apply_func_to_leaf_subtrees(
        tree,
        lambda leaf: tuple(leaf[:n_supercores]) + (shape, tuple(leaf[n_supercores:])),
        (None,) * (n_supercores + len(masks)),
    )


def ufv_stack_axes(
        xx:            Tuple,  # nested tuple (shaped like the stacked sub-run) of bv .data leaves
        n_supercores:  int,    # the number of supercores: 4 for a frame
        axes_start:    int,    # array axis the OUTERMOST new stack level lands on (others follow contiguously)
) -> Tuple:                    # one stacked bv .data tuple (*supercores, shape, masks)
    """Stack an array-like tree of bv ``.data`` leaves onto a CONTIGUOUS run of array axes starting at
    ``axes_start``. Inverse of :py:func:`ufv_unstack_axes`.

    Generalizes :py:func:`ufv_stack` (which stacks onto axes ``1 ..``) so the tangent layer can slot a new
    stack run at the right place -- e.g. the frame stack ``C`` *after* an existing tangent stack ``K`` (at
    ``axes_start = 1 + |K|``), keeping ``C`` inner. ``shape`` is read once (shared) and supercores/masks are
    stacked in SEPARATE :py:func:`stacking.stack` calls so the host-numpy masks are not promoted to jax.
    """
    first = _first_data_leaf(xx)        # shape is shared across the stack -> read once (manual drill)
    shape = first[n_supercores]
    d     = first[0].shape[0]
    template = ufv_leaf_structure(d, n_supercores)

    shapes = []
    stacking.apply_func_to_leaf_subtrees(xx, lambda leaf: shapes.append(tuple(leaf[n_supercores])), template)
    if len(set(shapes)) > 1:
        raise ValueError('a stack has one shape: the mode sizes N of its elements must be the same; got %s'
                         % sorted(set(shapes)))

    sc_tree   = stacking.apply_func_to_leaf_subtrees(xx, lambda leaf: tuple(leaf[:n_supercores]), template)
    mask_tree = stacking.apply_func_to_leaf_subtrees(xx, lambda leaf: tuple(leaf[n_supercores + 1]), template)

    num_levels = stacking.tree_depth(sc_tree) - 1   # minus the 1 flat-tuple leaf level
    axes = tuple(range(axes_start, axes_start + num_levels))

    supercores = stacking.stack(sc_tree, axes)      # supercores: xnp-inferred (jax-aware)
    masks      = stacking.stack(mask_tree, axes)    # masks: all host -> stay host numpy
    return tuple(supercores) + (shape, tuple(masks))


def ufv_unstack(
        data:          Tuple,  # (*supercores, shape, masks): n_supercores arrays, int-tuple, 4-tuple of masks
        n_supercores:  int,    # the number of supercores: 4 for a frame
) -> Tuple:  # nested tuple (shaped like stack_shape) of unstacked bv .data leaves
    """Unstack a (stacked) bv ``.data`` tuple into an array-like tree of unstacked ones (the WHOLE stack).

    The supercores and the four rank masks unstack along the stack axes ``1 .. len(stack_shape)``;
    ``shape`` is shared and replicated onto every leaf. Mirrors :py:func:`ut3_operations.ut3_unstack`;
    thin wrapper over :py:func:`ufv_unstack_axes` over the full stack.
    """
    stack_shape = data[0].shape[1:-2]   # first supercore is the tucker one: (d,)+stack+(n, N)
    return ufv_unstack_axes(data, n_supercores, tuple(range(1, 1 + len(stack_shape))))


def ufv_stack(
        xx:            Tuple,  # nested tuple (shaped like stack_shape) of unstacked bv .data leaves
        n_supercores:  int,    # the number of supercores: 4 for a frame
) -> Tuple:                    # one stacked bv .data tuple (*supercores, shape, masks)
    """Stack an array-like tree of bv ``.data`` leaves into one (the WHOLE stack at axes ``1 ..``). Inverse
    of :py:func:`ufv_unstack`; thin wrapper over :py:func:`ufv_stack_axes` with ``axes_start = 1``."""
    return ufv_stack_axes(xx, n_supercores, axes_start=1)


def ufv_coordinates_sum_stack(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+S+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+S+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+S+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+S+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        axis: Optional[int] = None,  # stack axis to sum (None = whole stack); 0-based within the stack
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+T+(nU, N)',      real='(mmU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+T+(rL, nD, rR)', real='(msL[i], mmD[i], msR[i+1])')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+T+(nD,)', value='mmD')],
        Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+T+(nU,)', value='mmU')],
        Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+T+(rL,)', value='msL')],
        Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+T+(rR,)', value='msR[i+1]')],
    ],
]:  # T is S without the summed axes; mmD is mnD, OR over them, and so mmU, msL, msR
    """Sum uniform coordinates over stack axes (a batch of tangents -> their sum; corewise == tangent sum by
    linearity). The supercores sum via ``xnp``; the masks **OR** over the same axes (host ``np``) -- the
    union of real slots, a no-op for a same-mask stack (``docs/uniform_masks_vs_ranks.md``). The stack
    lives at axes ``1 ..`` (after the leading mode index ``d``), shared by supercores and masks."""
    s = match_types(ufv_coordinates_sum_stack, locals())
    tkv, ttv = coordinates
    n_stack = len(s['S'])
    use_jax = tree_contains_jax((tkv, ttv))
    xnp, _, _ = get_backend(True, use_jax)

    if axis is None:
        stack_axes = tuple(range(1, 1 + n_stack))
    else:
        # numpy semantics within the stack: a negative axis counts from the last STACK axis (the raw
        # `1 + axis` sent axis=-1 to array axis 0, the mode index -- a silent sum over modes when K == d)
        if not -n_stack <= axis < n_stack:
            raise ValueError('sum_stack: axis %d out of range for %d stack axes' % (axis, n_stack))
        stack_axes = (1 + axis % n_stack,)
    # Mask on entry: a slot that is padding in one stack element may be real in another (the masks OR), so
    # an element's padding would otherwise be summed into a real slot of the result.
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    new_tkv = xnp.sum(tkv, axis=stack_axes)
    new_ttv = xnp.sum(ttv, axis=stack_axes)
    new_masks = tuple(np.any(m, axis=stack_axes) for m in masks)   # host np: OR the real slots over the stack
    return (new_tkv, new_ttv), new_masks


def ufv_frame_reverse(
        data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)',      real='(mmD[i], M[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',                 value='(M[0],...,M[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(mD,)',   value='mmD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(mU,)',   value='mmU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthonormal frame if data, prefix masks if data')
]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
    """Reverse the mode order of a UT3Frame ``.data``. The left/right supercores **and** their masks
    **swap roles** (reversing a left-orthogonal chain yields a right-orthogonal one) and reverse; down/up
    reverse (up with a bond swap, via :py:func:`tt_operations.tt_reverse`). The redundant L/R store
    makes this exact -- no re-orthogonalization. Inverse of itself."""
    match_types(ufv_frame_reverse, locals())
    down_sc, up_sc, left_sc, right_sc, shape, (dm, um, lm, rm) = data
    rev = tt_operations.tt_reverse
    return (
        down_sc[::-1],
        rev(up_sc),
        rev(right_sc),                              # old right -> new left
        rev(left_sc),                               # old left  -> new right
        tuple(shape[::-1]),
        (dm[::-1], um[::-1], rm[::-1], lm[::-1]),   # down/up reverse; left/right masks swap + reverse
    )


def ufv_coordinates_reverse(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+S+(mU, M)',      real='(mmU[i], M[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+S+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')],
]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
    """Reverse the mode order of uniform coordinates: the tucker-coordinate supercore reverses; the
    tt-coordinate supercore reverses with a bond swap (:py:func:`tt_operations.tt_reverse`). They are read at the
    reversed frame (:py:func:`ufv_frame_reverse`), whose masks reverse with them. Inverse of itself."""
    match_types(ufv_coordinates_reverse, locals())
    tkv, ttv = coordinates
    return tkv[::-1], tt_operations.tt_reverse(ttv)


def ufv_squash_tails(
        frame_data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, nU, sR)', real='(msL[i], mnU[i], msR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, nD, sL)', real='(msL[i], mnD[i], msL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, nD, sR)', real='(msR[i], mnD[i], msR[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='prefix masks if frame_data')
]:  # sL[0] = 1 at a closed left end, its one real slot slot 0, else rL[0]; sR[d] likewise
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_squash_tails`: the closing vectors
    contracted into ``L[0]``, ``U[0]`` (left leg) and ``R[d-1]``, ``U[d-1]`` (right leg).

    A closing vector has the leg's real length and closes its real slots in order, as for a uniform T3
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`); a closed leg is left with one real slot,
    slot 0. The supercores are masked first. ``None`` leaves a leg as it is.
    """
    match_types(ufv_squash_tails, locals())
    D, U, L, R, shape, (dm, um, lm, rm) = frame_data
    D, U, L, R = ufv_masking.ufv_apply_frame_masks(frame_data)
    b_L_Cr = ut3_masking.ut3_boundary_vector(left_boundary, lm[0], 'left', L)
    b_R_Cr = ut3_masking.ut3_boundary_vector(right_boundary, rm[-1], 'right', R)
    squash = tt_operations.tt_squash_tails
    U, L, R = squash(U, b_L_Cr, b_R_Cr), squash(L, b_L_Cr, None), squash(R, None, b_R_Cr)
    # np (host): the one-slot boundary masks are static structure.
    one_slot = lambda m: np.broadcast_to(prefix_mask(1, m.shape[-1]), m.shape[1:])[None]
    lm = lm if b_L_Cr is None else np.concatenate([one_slot(lm), lm[1:]], axis=0)
    rm = rm if b_R_Cr is None else np.concatenate([rm[:-1], one_slot(rm)], axis=0)
    return D, U, L, R, tuple(shape), (dm, um, lm, rm)


def ufv_segment(
        frame_data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(e,)+C+(nD, N)',      real='(mmD[i], M[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(e,)+C+(rL, nU, rR)', real='(msL[i], mmU[i], msR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(e,)+C+(rL, nD, rL)', real='(msL[i], mmD[i], msL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(e,)+C+(rR, nD, rR)', real='(msR[i], mmD[i], msR[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape', len='e')],  # (M[0], ..., M[e-1])
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(e,)+C+(nD,)',   value='mmD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(e,)+C+(nU,)',   value='mmU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(e+1,)+C+(rL,)', value='msL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(e+1,)+C+(rR,)', value='msR')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthonormal frame if frame_data, prefix masks if frame_data')
]:  # e = stop - start; M[i] = N[start+i], mmD[i] = mnD[start+i], and so mmU, msL, msR; the padded widths stay
    """The piece of a uniform frame at the sites ``start, ..., stop - 1``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_segment`. The supercores and the down and up masks are
    sliced over the sites, the left and right masks over the bonds ``start .. stop``; the padded widths stay."""
    s = match_types(ufv_segment, locals())
    D, U, L, R, shape, (dm, um, lm, rm) = frame_data
    sites = range(s['d'])[slice(start, stop)]
    if len(sites) < 1 or sites.step != 1:
        raise ValueError('a segment has at least one site; got start=%r, stop=%r for d=%d' % (start, stop, s['d']))
    i0, i1 = sites.start, sites.stop
    return (D[i0:i1], U[i0:i1], L[i0:i1], R[i0:i1], tuple(shape[i0:i1]),
            (dm[i0:i1], um[i0:i1], lm[i0:i1 + 1], rm[i0:i1 + 1]))


def _pad_trailing(
        A:       NDArray,        # (...,)+(a1, ..., ak), a supercore (numpy or jax) or a HOST mask
        widths:  Sequence[int],  # len=k, each >= a
) -> NDArray:                    # (...,)+widths: A in the leading slots, zeros (False) elsewhere
    """Junk slots appended (zeros); nothing moves."""
    nl = A.ndim - len(widths)
    return linalg.pad_or_truncate(A, [(0, 0)] * nl + [(0, w - a) for w, a in zip(widths, A.shape[nl:])])


def ufv_concatenate(
        frames: Sequence[
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, NDArray, NDArray, NDArray]]
        ],  # uniform frame .data pieces in order; equal stacks C; seam masks equal slot by slot
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        Spec(name='masks')
    ],
]:  # the joined frame, at the largest padded widths of the pieces
    """Join uniform frame pieces end to end: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_concatenate` (inverse of :py:func:`ufv_segment`).

    The pieces are zero-padded to common widths ``N, nD, nU, rL, rR``. At each seam the last left and right masks
    of one piece must equal the first ones of the next, slot by slot (the join contracts slot with slot), and the
    pieces must have one stack ``C``; otherwise ``ValueError``.
    """
    if len(frames) < 1:
        raise ValueError('ufv_concatenate needs at least one piece; got none')
    for k, f in enumerate(frames):
        match_types('ufv_concatenate', **{'frames[%d]' % k: (f, UNIFORM_FRAME)})
    stacks = {tuple(f[0].shape[1:-2]) for f in frames}
    if len(stacks) > 1:
        raise ValueError('ufv_concatenate: the pieces have different stacks C %s' % sorted(stacks))
    N, nD, nU = (max(f[k].shape[-j] for f in frames) for k, j in ((0, 1), (0, 2), (1, 2)))
    rL, rR = max(f[2].shape[-1] for f in frames), max(f[3].shape[-1] for f in frames)
    xnp, _, _ = get_backend(True, tree_contains_jax([f[:4] for f in frames]))
    padded = []
    for D, U, L, R, shape, (dm, um, lm, rm) in frames:
        padded.append((_pad_trailing(D, (nD, N)), _pad_trailing(U, (rL, nU, rR)),
                       _pad_trailing(L, (rL, nD, rL)), _pad_trailing(R, (rR, nD, rR)), tuple(shape),
                       (_pad_trailing(dm, (nD,)), _pad_trailing(um, (nU,)),
                        _pad_trailing(lm, (rL,)), _pad_trailing(rm, (rR,)))))
    for i, (a, b) in enumerate(zip(padded[:-1], padded[1:])):
        for name, k in (('left', 2), ('right', 3)):
            if not np.array_equal(a[5][k][-1], b[5][k][0]):
                raise ValueError('ufv_concatenate: at seam %d the %s mask of one piece and of the next differ (%s and '
                                 '%s); they must agree slot by slot' % (i, name, a[5][k][-1].astype(int).tolist(),
                                                                        b[5][k][0].astype(int).tolist()))
    stores = tuple(xnp.concatenate([f[k] for f in padded], axis=0) for k in range(4))
    shape = sum((f[4] for f in padded), ())
    masks = tuple(np.concatenate([f[5][k] for f in padded], axis=0) for k in (0, 1)) + tuple(   # host np
        np.concatenate([padded[0][5][k]] + [f[5][k][1:] for f in padded[1:]], axis=0) for k in (2, 3))
    return stores + (shape, masks)


def ufv_save(
        file:  Union[str, 'os.PathLike', BinaryIO],  # path or open file object to write the .npz to
        data:  Tuple,                                # (*supercores, shape, masks), e.g. a UT3Frame's .data
        kind:  Optional[str] = None,                 # a class name, recorded
) -> None:
    """Save a bv ``.data`` tuple to a ``.npz`` (3 families: the supercores, the rank masks, the ``shape``
    ints), with ``kind`` (a class name) recorded when given. Generic over the supercore count; mirrors
    :py:func:`ut3_constructors.ut3_save`. ``np.savez`` keeps the boolean mask dtype, so :py:func:`ufv_load` recovers
    host bool masks."""
    *supercores, shape, masks = data
    save_core_families(file, (tuple(supercores), tuple(masks), (np.asarray(shape, dtype=int),)), kind=kind)


def ufv_load(
        file:     Union[str, 'os.PathLike', BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                         # the supercores' type; masks always come back numpy bool
        kind:     Optional[str] = None,                 # the class name the file must record, if it records one
) -> Tuple:  # (*supercores, shape, masks)
    """Load a bv ``.data`` tuple saved by :py:func:`ufv_save`. The supercores follow ``use_jax``; the
    masks always come back **numpy (host) bool** (a jax mask is a tracer under jit). The caller wraps the
    returned tuple into the OO class (the supercore count is fixed per class). With ``kind``, a file that records
    another kind raises ``ValueError``."""
    supercores, masks, shape_family = load_core_families(file, kind=kind)
    if use_jax:
        supercores = tuple(to_jax(s) for s in supercores)
    masks = tuple(np.asarray(m, dtype=bool) for m in masks)
    shape = tuple(int(x) for x in shape_family[0])
    return tuple(supercores) + (shape, masks)


def ufv_frame_orthogonality_residual(
        data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # max orthogonality deviation, per stack element
    """Max deviation of the four masked frame supercores from orthonormality, **per stack element** (shape
    ``stack_shape``). Each masked supercore slice IS a hypothetical ragged core (mask the padding to zero);
    require its Gram == ``diag(outgoing_mask)`` -- the masked-Gram pattern, over the four senses (down ``D``,
    up ``U``, left ``L``, right ``R``), with the correct outgoing mask per sense (left core ``i`` ->
    ``frame_left_mask[i+1]``). The uniform analog of
    :py:func:`fv_operations.fv_frame_orthogonality_residual`, every core of every store; the per-element oracle is
    the ragged one via ``to_t3frame``."""
    match_types(ufv_frame_orthogonality_residual, locals())
    down_sc, up_sc, left_sc, right_sc, shape, (dm, um, lm, rm) = data
    mdown, mup, mleft, mright = ufv_masking.ufv_apply_frame_masks(data)   # zero the padding (mask-once)
    use_jax = tree_contains_jax((down_sc, up_sc, left_sc, right_sc))
    xnp, _, _ = get_backend(True, use_jax)
    nD, nU, rL, rR = mdown.shape[-2], mup.shape[-2], mleft.shape[-1], mright.shape[-1]

    def dev(G, mask, n):  # max over the leading core axis + the two gram axes -> keep stack; an empty core is 0
        return xnp.max(xnp.abs(G - xnp.eye(n) * mask[..., None, :]), axis=(0, -2, -1), initial=0.0)

    devs = [
        dev(xnp.einsum('...io,...jo->...ij', mdown, mdown), dm, nD),      # down: rows orthonormal over mode
        dev(xnp.einsum('...iaj,...ibj->...ab', mup, mup), um, nU),        # up: mode orthonormal over bonds
        dev(xnp.einsum('...iaj,...iak->...jk', mleft, mleft), lm[1:], rL),      # left: outgoing bonds 1..d
        dev(xnp.einsum('...iaj,...kaj->...ik', mright, mright), rm[:-1], rR),   # right: incoming bonds 0..d-1
    ]
    return xnp.max(xnp.stack(devs), axis=0)   # max over the four senses, keep stack_shape


def _zero_the_padding(
        apply_masks:  Callable[[Tuple], Tuple[NDArray, ...]],  # ufv_masking.ufv_apply_frame_masks, or one taking the supercores alone
        supercores:   Sequence[NDArray],                       # the supercores of a frame or of coordinates
        statics:      Tuple = (),                              # (shape, masks): the rest of the .data that apply_masks takes
) -> Tuple[NDArray, ...]:                                      # the supercores, masked
    """The supercores, masked: the real slots are selected (``where``) with the indicator that ``apply_masks``
    gives on ones."""
    xnp, _, _ = get_backend(True, tree_contains_jax(tuple(supercores)))
    real = apply_masks(tuple(xnp.ones_like(sc) for sc in supercores) + tuple(statics))
    return tuple(xnp.where(keep != 0, sc, xnp.zeros_like(sc)) for sc, keep in zip(supercores, real))


def _masked_frame_as_ragged(
        data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD, M)')],
    Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL, nU, rR)')],
    Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL, nD, rL)')],
    Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR, nD, rR)')],
]:  # at the padded widths; M is that of N
    """The masked frame supercores as four tuples of ``d`` zero-padded cores: a ragged frame of the padded
    widths that stands for the same tensors, stack element by stack element (a zero slot of a bond or of a
    Tucker edge contributes nothing to a contraction; a zero column of a Tucker core is a zero slice of the
    tensor). It is NOT the ragged frame of ``ufv_conversions.ut3frame_to_t3frame`` (which slices to the real
    ranks and cannot keep a stack whose ranks vary): it serves functions of the tensors a frame stands for
    that accept any cores, such as the consistency residuals."""
    s = match_types(_masked_frame_as_ragged, locals())
    d = s['d']
    masked = _zero_the_padding(ufv_masking.ufv_apply_frame_masks, data[:4], data[4:])
    return tuple(tuple(masked_sc[ii] for ii in range(d)) for masked_sc in masked)


def ufv_centers_consistency_residual(
        data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Sequence[int], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
        centers: Tuple[
            Optional[Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')]],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:
    """How far the centers ``(Vc, Hc)`` are from being coordinate vectors of one point at the frame.

    **Per stack element**; the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual` (which states what consistency
    of the centers means), equal to it on each stack element's real part. A checker: it returns the residual
    and never raises on its value. No dense tensor is formed. ``Hc`` is required; ``Vc`` may be ``None``, and is
    then not checked.

    The centers are two bare supercores of the shapes of the coordinate supercores
    (:py:func:`ufv_coordinate_shapes`), as
    :py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations` returns them beside the frame.
    They are masked with the frame's coordinate masks
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`), and the frame with its own, so garbage in
    the padding of either does not reach the result.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1)))
    >>> frame_data, (Vc_sc, Hc_sc) = ufvc.ut3_orthogonal_representations(x.data)
    >>> bool(ufvo.ufv_centers_consistency_residual(frame_data, (Vc_sc, Hc_sc)) < 1e-12)
    True
    >>> bool(np.isclose(ufvo.ufv_centers_consistency_residual(frame_data, (1.5 * Vc_sc, Hc_sc)), 0.5))
    True
    """
    Vc_sc, Hc_sc = centers
    if Hc_sc is None:
        raise ValueError('centers = (Vc, None): the TT centers Hc are required (the point is read through Hc[d-1])')
    match_types(ufv_centers_consistency_residual, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((data[:4], centers)))
    Vc_shape, Hc_shape = ufv_coordinate_shapes(data)
    d, shape, frame_masks = Vc_shape[0], data[4], data[5]
    masked_Vc_sc, masked_Hc_sc = _zero_the_padding(
        lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, ufv_masking.ufv_coordinate_masks(frame_masks)),
        (xnp.zeros(Vc_shape) if Vc_sc is None else Vc_sc, Hc_sc))   # no Vc: a placeholder, masked and dropped
    Vc = None if Vc_sc is None else tuple(masked_Vc_sc[ii] for ii in range(d))
    Hc = tuple(masked_Hc_sc[ii] for ii in range(d))
    return fv_operations.fv_centers_consistency_residual(_masked_frame_as_ragged(data), (Vc, Hc))


def ufv_point_cores(
        frame_data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rG,)', value='mrG')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='prefix masks if frame_data')
]:  # tt: L[0], ..., L[d-2], Hc[d-1]; rG[i] = rL[i] for i < d, rG[d] = rR[d]; one padded width, the larger of rL's and rR's
    '''The point's cores in left-canonical form, as uniform T3 ``.data``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`, the TT cores ``L[0], ..., L[d-2], Hc[d-1]``
    over the Tucker cores ``D``.

    The TT supercore is padded to one width ``r = max(rL, rR)``: the last core's right leg is in the right basis
    and the others in the left. Its mask has the frame's left masks at bonds ``0 .. d-1`` and the right mask at
    bond ``d``. The padding is not cleaned.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3c
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame_data, (Vc_sc, Hc_sc) = ufvc.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x).data)
    >>> bool(np.allclose(ut3c.ut3_to_dense(ufvo.ufv_point_cores(frame_data, (Vc_sc, Hc_sc))), x.to_dense()))
    True
    '''
    match_types(ufv_point_cores, locals())
    down_sc, _up_sc, left_sc, _right_sc, shape, (down_mask, _up_mask, left_mask, right_mask) = frame_data
    _Vc_sc, Hc_sc = centers
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, Hc_sc)))
    r = max(left_sc.shape[-1], Hc_sc.shape[-1])

    def pad_bonds(G):   # (k,)+C+(a, n, b) -> (k,)+C+(r, n, r), zeros in the new slots
        return xnp.pad(G, [(0, 0)] * (G.ndim - 3) + [(0, r - G.shape[-3]), (0, 0), (0, r - G.shape[-1])])

    tt_sc = xnp.concatenate([pad_bonds(left_sc[:-1]), pad_bonds(Hc_sc[-1:])], axis=0)
    return down_sc, tt_sc, tuple(shape), (down_mask, _point_tt_mask(left_mask, right_mask, r))


def _point_tt_mask(
        left_mask:   Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],  # the frame's left masks
        right_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],  # the frame's right masks
        r:           int,                                                                              # padded width >= max(rL, rR)
) -> Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rG,)', value='mrG')]:  # left at bonds 0 .. d-1, right at bond d
    '''The bond masks of the point's TT cores ``(L[0], ..., L[d-2], Hc[d-1])`` in the layout of
    :py:func:`ufv_point_cores`.'''
    match_types(_point_tt_mask, locals())
    pad = lambda m: np.pad(np.asarray(m, dtype=bool), [(0, 0)] * (np.ndim(m) - 1) + [(0, r - np.shape(m)[-1])])
    return np.concatenate([pad(left_mask[:-1]), pad(right_mask[-1:])], axis=0)


def ufv_point_coordinates(
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_coordinates', space='X', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_coordinates',     space='X', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged')
]:  # zero, except Hc[d-1] in the last TT slice
    '''The point as coordinates at its own frame, bare supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`, zero except the last TT slice, which is
    ``Hc[d-1]``.'''
    match_types(ufv_point_coordinates, locals())
    Vc_sc, Hc_sc = centers
    xnp, _, _ = get_backend(True, tree_contains_jax(centers))
    return xnp.zeros_like(Vc_sc), xnp.concatenate([xnp.zeros_like(Hc_sc[:-1]), Hc_sc[-1:]], axis=0)


def ufv_zero_point_frame(
        frame_data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(limitations='prefix masks')
        ],  # no stack: a limitation
        groups:  Tuple[Tuple[int, ...], ...] = (),              # sharing partition (canonical_groups); () = unshared
        seed:    int = fv_operations.ZERO_FRAME_SEED,           # the Haar stream seed: a fixed convention
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+(nD,)',   value='mnD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+(nU,)',   value='mnU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+(rL,)', value='mrL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+(rR,)', value='mrR')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthonormal frame, prefix masks')
]:  # at the zero tensor, with the template's masks
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_zero_point_frame`: the canonical
    orthonormal frame at the zero tensor, with ``frame_data``'s structure.

    It unpacks the template's real blocks (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3frame_to_t3frame`),
    builds the ragged canonical frame from their shapes, and packs it back at the template's own padded
    sizes (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.t3frame_to_ut3frame`). So its real blocks are the
    ragged construction's exactly, and the zero-tensor reference built on it is the same number on both
    layers. The output masks are the template's; the padding is zero.

    **Host-side and eager by design**: it reads the masks (host numpy) to unpack, so it is never traced. The
    optimizers call it once per ``newton_cg`` / ``gradient_descent`` run, outside any jit. A stacked
    template raises ``ValueError``, as the ragged function does.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> x = t3.TuckerTensorTrain.zeros((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> uframe = ufc.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x).data)[0]
    >>> zframe = ufo.ufv_zero_point_frame(uframe)
    >>> ragged = fvo.fv_zero_point_frame(fvc.t3_orthogonal_representations(x.data)[0])
    >>> all(np.allclose(a, b) for fa, fb in zip(ufc.ut3frame_to_t3frame(zframe), ragged)
    ...     for a, b in zip(fa, fb))                     # the same real blocks as the ragged construction
    True
    >>> zframe[5] is uframe[5]                           # the template's masks
    True
    """
    match_types(ufv_zero_point_frame, locals())
    down_sc, up_sc, left_sc, right_sc, _shape, masks = frame_data
    ragged = fv_operations.fv_zero_point_frame(ufv_conversions.ut3frame_to_t3frame(frame_data), groups, seed)
    packed = ufv_conversions.t3frame_to_ut3frame(
        ragged, N=down_sc.shape[-1], nD=down_sc.shape[-2], nU=up_sc.shape[-2], rL=left_sc.shape[-1], rR=right_sc.shape[-1])
    return packed[:5] + (masks,)


def _real_rcond(
        rows:   Annotated[NDArray, Spec(tags='HOST bool', shape='(slots,)+C+(m,)')],  # row masks of a factor family
        cols:   Annotated[NDArray, Spec(tags='HOST bool', shape='(slots,)+C+(n,)')],  # column masks
        dtype:  np.dtype,                                                             # the factors' dtype
) -> Annotated[NDArray, Spec(tags='HOST float', shape='(slots,)+C+(1,)')]:  # dtype eps * max(m_real, n_real)
    """``numpy.linalg.pinv``'s default relative clip, ``dtype eps * max(m, n)``, evaluated at each block's REAL
    dimensions -- the ragged lift's clip, slot by slot and stack element by stack element, so the uniform
    lift keeps exactly the singular values the ragged one keeps (the padded dimensions would loosen it)."""
    real = np.maximum(np.sum(rows, axis=-1), np.sum(cols, axis=-1))
    return (float(np.finfo(dtype).eps) * real)[..., None]


def _real_values(
        rows:   Annotated[NDArray, Spec(tags='HOST bool', shape='(slots,)+C+(m,)')],  # row masks of a factor family
        cols:   Annotated[NDArray, Spec(tags='HOST bool', shape='(slots,)+C+(n,)')],  # column masks
        k:      int,                                                                  # the padded spectrum length, min(m, n)
) -> Annotated[NDArray, Spec(tags='HOST bool', shape='(slots,)+C+(k,)')]:  # True on the leading min(m_real, n_real)
    """Which entries of a padded block's descending spectrum are its real block's: the first ``min(m, n)`` at the
    real dimensions (the masked block's padded singular values are exactly 0 and sort last)."""
    q = np.minimum(np.sum(rows, axis=-1), np.sum(cols, axis=-1))
    return np.arange(k) < q[..., None]


def ufv_lift_factors(
        frame_data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        curvature_damping:  Union[float, NDArray],   # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0; shape () or C
        rcond:              Optional[float] = None,  # relative clip; None -> the ragged default per REAL block
        left_boundary:      Optional[Literal['ones']] = 'ones',
        right_boundary:     Optional[Literal['ones']] = 'ones',
        who:                Optional[str] = None,    # the caller named in an error; None: this function
) -> fv_operations.LiftFactors:  # supercore-valued, stack C (the field shapes below)
    '''The uniform twin of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors`: the damped
    pseudo-inverses that lift a uniform frame's coordinates to raw core variations of its point.

    The frame and the centers are masked once (padded slots must not pair up), then the same local contractions
    run on the supercores, ``d``-prefixed: the Tucker factors ``S_i^T = <U_i, Hc_i>`` and the bond factors
    ``T_i = <L_i, Hc_i>`` (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_center_factors`), and ONE batched
    damped pseudo-inverse per family (:py:func:`~t3toolbox.backend.base.linalg.damped_pseudo_inverse`). The
    returned :py:class:`~t3toolbox.backend.algebra.fv_operations.LiftFactors` holds supercores where the ragged one
    holds tuples:

    - ``tucker_pinvs`` ``(d,)+C+(nD, nU)`` and ``tucker_svals`` ``(d,)+C+(min(nU, nD),)``;
    - ``bond_pinvs`` ``(d,)+C+(rR, r)``, ``r = max(rL, rR)``: the ``d - 1`` bond factors ``T_i^{+eps}`` (into the
      left basis, its padded width widened to ``r``) and, in the last slot, the boundary pass-through: the identity on
      the right basis's real slots at bond ``d``, so the undamped last TT slot ``Gdot_{d-1} = H_{d-1}`` is one more
      slice of the same contraction, its right leg in the right basis as the point's last core is
      (:py:func:`ufv_point_cores`' layout);
    - ``bond_svals`` ``(d-1,)+C+(min(rL, rR),)`` and ``eps`` ``C``, as the ragged twin.

    **Padding.** A masked factor is the real block bordered by exact zeros, so its padded singular values are
    exactly 0 and the clip maps them to a filter of exactly 0 (``padded sigma = 0 -> f = 0``); the pinvs are
    re-masked with the frame's masks as well, so their padding is exactly zero whatever the SVD's singular
    vectors hold there. ``rcond=None`` clips each block at its REAL dimensions (the ragged default,
    ``dtype eps * max(m, n)``, per slot and stack element), so a varying-rank stack keeps exactly the singular
    values the ragged lift keeps. The padded singular values are reported as exactly 0 (zeroed by the host
    masks): a consumer reading the smallest one must restrict to the real slots (the geometry's ``sigma_min``
    does, from the same masks).

    Requires an orthogonal frame (check-free, like all backend functions). Dispatch is inferred; the masks
    stay host numpy. The boundary arguments are those of the ragged twin: each leg open or of size 1.

    Examples
    --------
    On a frame packed from a ragged one -- with padding forced on every family -- the real blocks are the
    ragged factors, and the padding is exactly zero:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> uframe = ufc.t3frame_to_ut3frame(frame, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> lf, ulf = fvo.fv_lift_factors(frame, centers, 1e-3), ufo.ufv_lift_factors(uframe, ucenters, 1e-3)
    >>> ulf.tucker_pinvs.shape, ulf.bond_pinvs.shape
    ((3, 4, 4), (3, 3, 3))
    >>> all(np.allclose(ulf.tucker_pinvs[i][:P.shape[0], :P.shape[1]], P) for i, P in enumerate(lf.tucker_pinvs))
    True
    >>> all(np.allclose(ulf.bond_pinvs[i][:P.shape[0], :P.shape[1]], P) for i, P in enumerate(lf.bond_pinvs))
    True
    >>> float(np.abs(ulf.tucker_pinvs[1][3:, :]).max()), ulf.bond_pinvs[2].tolist()   # padding; the boundary slot
    (0.0, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    >>> bool(np.isclose(ulf.eps, lf.eps))
    True
    '''
    s = match_types(ufv_lift_factors, locals(), notes={'left_boundary': fv_operations._METRIC_BOUNDARY_NOTE,
                                                       'right_boundary': fv_operations._METRIC_BOUNDARY_NOTE})
    if isinstance(curvature_damping, (int, float)) and curvature_damping < 0:
        raise ValueError('ufv_lift_factors: curvature_damping must be >= 0 (it is relative to ||X||_HS); '
                         'got %r' % (curvature_damping,))
    down_mask, up_mask, left_mask, right_mask = frame_data[5]
    for side, is_open, end_mask in (('left', s['left_open'], left_mask[0]), ('right', s['right_open'], right_mask[-1])):
        tt_operations.require_open_or_size_one(                    # a leg's size: its most real slots over the stack
            who or 'ufv_lift_factors', side, is_open, int(np.max(end_mask.sum(axis=-1), initial=0)),
            fv_operations._METRIC_NEEDS_OPEN_LEG.format(side=side))
    shape = frame_data[4]
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)   # guards: host masks
    _Vc_sc, Hc_sc = ufv_masking.ufv_apply_coordinates_masks(centers, shape,
                                                            ufv_masking.ufv_coordinate_masks(frame_data[5]))
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, Hc_sc, curvature_damping)))
    d, C = s['d'], s['C']
    rL, rR = left_sc.shape[-1], right_sc.shape[-1]

    # the center factors (fv_center_factors, on the supercores): S_i^T = <U_i, Hc_i>, T_i = <L_i, Hc_i>
    tucker_factors_T = contractions.contract('dCaxb,dCaub->dCxu', up_sc, Hc_sc)     # (d,)+C+(nU, nD)

    S0T = tucker_factors_T[0]
    norm_X = xnp.sqrt(xnp.sum(S0T * S0T, axis=(-2, -1)))                  # ||X||_HS = ||S_0^T||_F, shape=C
    eps = curvature_damping * norm_X

    dtype = tucker_factors_T.dtype
    tk_rcond = _real_rcond(up_mask, down_mask, dtype) if rcond is None else rcond
    tucker_pinvs, tucker_svals = linalg.damped_pseudo_inverse(tucker_factors_T, eps, tk_rcond)
    tucker_pinvs = tucker_pinvs * (down_mask[..., :, None] & up_mask[..., None, :])   # (d,)+C+(nD, nU)
    tucker_svals = tucker_svals * _real_values(up_mask, down_mask, tucker_svals.shape[-1])

    r = max(rL, rR)                                                       # the width of the point's TT cores
    boundary = np.asarray(right_mask[-1:], dtype=bool)[..., :, None] & np.eye(rR, r, dtype=bool)
    boundary = boundary.astype(float)                                     # (1,)+C+(rR, r): Gdot_{d-1} = H_{d-1}
    if d == 1:
        bond_pinvs = xnp.asarray(boundary, dtype=dtype)
        bond_svals = xnp.zeros((0,) + C + (min(rL, rR),), dtype=dtype)
    else:
        bonds = contractions.contract('dCaib,dCaic->dCbc', left_sc[:-1], Hc_sc[:-1])   # (d-1,)+C+(rL, rR): T_i, bond i+1
        rows, cols = left_mask[1:-1], right_mask[1:-1]
        bd_rcond = _real_rcond(rows, cols, dtype) if rcond is None else rcond
        bond_pinvs, bond_svals = linalg.damped_pseudo_inverse(bonds, eps, bd_rcond)
        bond_pinvs = bond_pinvs * (cols[..., :, None] & rows[..., None, :])           # (d-1,)+C+(rR, rL)
        bond_svals = bond_svals * _real_values(rows, cols, bond_svals.shape[-1])
        bond_pinvs = xnp.pad(bond_pinvs, [(0, 0)] * (bond_pinvs.ndim - 1) + [(0, r - rL)])      # (d-1,)+C+(rR, r)
        bond_pinvs = xnp.concatenate([bond_pinvs, xnp.asarray(boundary, dtype=bond_pinvs.dtype)], axis=0)
    return fv_operations.LiftFactors(tucker_pinvs=tucker_pinvs, bond_pinvs=bond_pinvs, tucker_svals=tucker_svals,
                                     bond_svals=bond_svals, eps=eps)


def _real_group_levels(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        group:  Tuple[int, ...],  # one nontrivial sharing group
        k:      int,              # the padded group spectrum length q
) -> Tuple[
    Annotated[NDArray, Spec(tags='HOST bool', shape='C+(k,)')],   # the REAL levels of s_g
    Annotated[NDArray, Spec(tags='HOST float', shape='C+(1,)')],  # max(sum_i nU_i, nD), real
]:
    """Which levels of a uniform group spectrum ``s_g`` are the group's real ones, and the real dimensions its clip
    is taken at. The uniform companion's stacked ``M_g = [S_i1^T; ...]`` is the real block (``sum_i nU_i`` rows,
    the group's ``nD`` columns, per stack element) bordered by exact zeros, so its real levels are the first
    ``min(sum_i nU_i, nD)`` of its descending spectrum; the rest are padded levels at roundoff. Returns that mask
    and ``max(sum_i nU_i, nD)`` (the ragged tied solve's clip is ``dtype eps`` times it), read off the host masks."""
    down, up = frame_masks[0], frame_masks[1]
    rows = sum(np.sum(up[ii], axis=-1) for ii in group)                  # C: sum_i nU_i (real)
    cols = np.sum(down[group[0]], axis=-1)                               # C: the group's real nD
    real = np.arange(k) < np.minimum(rows, cols)[..., None]
    return real, np.maximum(rows, cols)[..., None].astype(float)


def ufv_tied_lift_factors(
        frame_data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                        Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                        Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                        Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        curvature_damping:  Union[float, NDArray],            # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0; shape () or C
        shared_data:        sharing_module.SharedFrameData,   # the frame's UNIFORM companion (ufv_shared_frame_data)
        rcond:              Optional[float] = None,           # relative clip; None -> the ragged default per REAL block
) -> fv_operations.LiftFactors:  # supercore-valued; shared_data + one tied filter per group
    '''The uniform twin of :py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`: the lift factors of a uniform
    SHARED point -- :py:func:`ufv_lift_factors` plus, per nontrivial sharing group, the damped filter of the group's
    tied solve -- so that :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift` lifts each group's Tucker
    slots to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``, solved against the companion's stacked-``S``
    SVD (:py:func:`~t3toolbox.backend.algebra.sharing.ufv_shared_frame_data`). The frame's boundary legs must have
    size 1, as for the ragged twin.

    **The padded levels.** The uniform companion is built on the frame's padded supercores, so its group spectrum
    ``s_g`` carries, beyond the group's real levels, padded levels that the SVD does not guarantee to be exact
    zeros (roundoff, or garbage in a hand-built companion). The filter ``f(s_g) = s_g / (s_g^2 + eps^2)``
    (:py:func:`~t3toolbox.backend.base.linalg.filtered_reciprocal`) is therefore zeroed on every padded level by the
    host masks (the group's real level count is ``min(sum_i nU_i, nD)`` per stack element), not only by its
    relative clip; and the clip itself
    (``rcond=None``) is the ragged one, ``dtype eps * max(sum_i nU_i, nD)``, at the REAL dimensions. So per stack
    element the filter is the ragged filter on the real levels and exactly 0 beyond them, and the tied lift is the
    ragged one. A real level that is zero -- a zero-padded warm start's new level -- is clipped to 0 like the ragged
    one, and stays a real level (the smallest lift singular value reports it).

    The per-mode fields are :py:func:`ufv_lift_factors`'s, bit for bit (a group mode's entries go unused). Requires
    an orthogonal frame and its own uniform companion (check-free; the lift checks the companion's layout).
    Dispatch is inferred; the masks stay host numpy.

    Examples
    --------
    On a frame packed from a ragged shared one, the filter is the ragged filter on the real levels and exactly 0 on
    the padded ones, and the lift ties the group's slices:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> import t3toolbox.backend.algebra.utv_operations as utvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 4), (4, 4, 2), (1, 2, 2, 1))
    >>> x = (sharing.tucker_tie_factors(x.tucker_cores, (0, 0, 1)), x.tt_cores)    # a tied point
    >>> frame, centers = fvc.t3_orthogonal_representations(x)
    >>> groups = sharing.validate_sharing((0, 0, 1), (6, 6, 4))
    >>> lf = sharing.fv_tied_lift_factors(frame, centers, 1e-3, sharing.fv_shared_frame_data(frame, centers, groups))
    >>> uframe = ufc.t3frame_to_ut3frame(frame, N=7, nD=5, nU=5, rL=3, rR=3)       # padding on every edge
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=7, nD=5, nU=5, rL=3, rR=3)
    >>> usfd = sharing.ufv_shared_frame_data(uframe, ucenters, groups)
    >>> ulf = ufo.ufv_tied_lift_factors(uframe, ucenters, 1e-3, usfd)
    >>> f, uf = lf.tied_filters[0], ulf.tied_filters[0]
    >>> f.shape, uf.shape, bool(np.allclose(uf[:4], f)), uf[4:].tolist()
    ((4,), (5,), True, [0.0])
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
    >>> uv = ufc.t3coordinates_to_ut3coordinates(v, N=7, nD=5, nU=5, rL=3, rR=3)
    >>> theta_hat = utvo.utv_corewise_lift(uframe, uv, ulf)
    >>> bool(np.array_equal(theta_hat[0][0], theta_hat[0][1]))                   # one factor direction per group
    True
    '''
    match_types(ufv_tied_lift_factors, locals())
    lift_factors = ufv_lift_factors(frame_data, centers, curvature_damping, rcond, who='ufv_tied_lift_factors')
    frame_masks = frame_data[5]
    tied_filters = []
    for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups)):
        real, dims = _real_group_levels(frame_masks, group, shared_data.svd_s[gi].shape[-1])
        eff_rcond = float(np.finfo(shared_data.svd_s[gi].dtype).eps) * dims if rcond is None else rcond
        tied_filters.append(sharing_module._tied_filter(shared_data, gi, lift_factors.eps, eff_rcond) * real)
    return dc.replace(lift_factors, shared_data=shared_data, tied_filters=tuple(tied_filters))


def ufv_absorb_weights(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='weighted V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='weighted H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """Absorb the four-family metric weights into the COORDINATE supercores -- the uniform twin of
    ``fv_absorb_weights`` (the tangent metric on coordinates: ``up`` -> V's ``nU`` leg;
    ``down``/``left``/``right`` -> H's ``nD``/``rL``/``rR`` legs). The frame is left orthonormal and
    untouched, so this is O(ranks) and does not disturb the tangent space.

    **The weight is frame-like (stack ``C``) and the coordinates are ``K + C``, and the broadcast is
    free**: the ellipsis in ``'d...i,d...io->d...io'`` right-aligns, so a ``C``-stacked weight lifts over
    the tangent stack ``K`` at no cost. That works *only because* ``C`` is innermost -- the library-wide
    frame-inner convention (``docs/batching_and_stacking.md``). One metric, shared by the ``K`` tangent
    vectors at that frame.

    **No entry masking**, for the same reason as ``ut3_absorb_weights``: this is a pointwise scale along
    each edge axis, not a reduction, so garbage never mixes into a real slot (garbage-transparent). The
    reduction that follows (``ufv_weighted_norm``/``_inner``) masks its own input.

    **The weight's masks, the same for every tangent in ``K``, equal ``masks``**, those the coordinates are read
    through, and a misfit raises ``ValueError``. Ragged sees a rank mismatch in the shapes, but uniform pads both to
    the common widths, so only the masks show it: a weight whose mask calls slot ``i`` padding carries a canonical
    zero there, and absorbing it would zero a real coordinate slot.
    """
    match_types(ufv_absorb_weights, locals(),
                notes={'weights': "The weights' edges are the frame's, so their padding and masks are the same."})
    xnp, _, _ = get_backend(True, tree_contains_jax((tuple(coordinates), weights[:4])))
    tucker_coordinates, tt_coordinates = coordinates
    down, up, left, right, _ = weights

    weighted_tucker = xnp.einsum('d...i,d...io->d...io', up, tucker_coordinates)
    weighted_tt = xnp.einsum('d...aib,d...a,d...i,d...b->d...aib', tt_coordinates, left, down, right)
    return weighted_tucker, weighted_tt


def ufv_weights_from_ut3_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(n,)', real='(mn[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(n,)', real='(mn[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(r,)', real='(mr[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(r,)', real='(mr[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(r,)', value='mr')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(r,)', value='mr[i+1]')],
        ],
        Spec(name='masks')
    ],
]:  # a tangent metric: down = up = tucker, left = tt[:-1], right = tt[1:]
    """Build uniform frame weights (a tangent metric) from uniform base-point edge weights -- the twin of
    ``t3weights_to_t3frameweights``, and the same slicing, applied to supercores **and** masks:

    ``down = up = tucker``; ``left = tt[:-1]``, ``right = tt[1:]``. The TT slicing encodes the ``H_i`` bond
    convention (``H_i``'s left bond is TT bond ``i``, its right bond is bond ``i+1``), which turns the
    ``d+1`` bond supercore into the two ``d``-length families -- non-obvious, hence a named function.

    The result pairs with a **minimal-rank** tangent (where the complement rank ``nU`` equals the Tucker
    rank ``nD``, as for ``ut3svd`` output). A non-minimal tangent has ``nU < nD`` and would mismatch the
    ``up`` family at use, which :py:func:`ufv_absorb_weights` refuses.
    """
    match_types(ufv_weights_from_ut3_weights, locals())
    tucker_weight_supercore, tt_weight_supercore, (tucker_mask, tt_mask) = weights
    down = up = tucker_weight_supercore
    left, right = tt_weight_supercore[:-1], tt_weight_supercore[1:]
    masks = (tucker_mask, tucker_mask, tt_mask[:-1], tt_mask[1:])   # np: host structure, sliced not rebuilt
    return down, up, left, right, masks


def _ufv_map_real_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        fn: Callable,  # (xnp, w) -> w, applied elementwise to the REAL slots only
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:  # fn on the real slots; padding forced to a canonical, finite 0
    """Apply ``fn`` to the real slots of all four families, forcing the padding to a finite ``0``. The
    frame-weight twin of ``_ut3_map_real_weights``; see it for why the double-``where`` is required (``fn``
    may be undefined or non-differentiable at the padding's canonical zero, and a ``nan`` from a dead
    branch still propagates through the gradient)."""
    match_types(_ufv_map_real_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(weights[:4]))
    masks = weights[4]

    def go(w, m):
        neutral = xnp.where(m, w, 1.0)              # padding (canonical 0 OR garbage) -> 1: fn safe, grad finite
        return xnp.where(m, fn(xnp, neutral), 0.0)  # real slots: fn(w). padding: the canonical finite 0

    return tuple(go(w, m) for w, m in zip(weights[:4], masks)) + (masks,)


def ufv_reciprocal_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Elementwise ``1/w`` on the real slots of all four families (masks unchanged); the padding stays a
    canonical, **finite** zero rather than becoming ``inf``. See ``ut3_reciprocal_weights`` -- this is the
    Grasedyck-Kramer path (``from_ut3weights(from_ut3svd(x)).reciprocal()``), so the guard is on the
    headline route. Real-slot zeros are deliberately NOT guarded."""
    match_types(ufv_reciprocal_weights, locals())
    return _ufv_map_real_weights(weights, lambda xnp, w: 1.0 / w)


def ufv_sqrt_weights(
        weights: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Elementwise ``sqrt`` on the real slots of all four families; the padding stays a canonical, finite
    zero (masks unchanged)."""
    match_types(ufv_sqrt_weights, locals())
    return _ufv_map_real_weights(weights, lambda xnp, w: xnp.sqrt(w))


def ufv_concatenate_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA,)', real='(mnDA[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA,)', real='(mnUA[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA,)', real='(mrLA[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA,)', real='(mrRA[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA,)', value='mnDA')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA,)', value='mnUA')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA,)', value='mrLA')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA,)', value='mrRA[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDB,)', real='(mnDB[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUB,)', real='(mnUB[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLB,)', real='(mrLB[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRB,)', real='(mrRB[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDB,)', value='mnDB')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUB,)', value='mnUB')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLB,)', value='mrLB')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRB,)', value='mrRB[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA+nDB,)', real='(mnDA[i]⊕mnDB[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA+nUB,)', real='(mnUA[i]⊕mnUB[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA+rLB,)', real='(mrLA[i]⊕mrLB[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA+rRB,)', real='(mrRA[i+1]⊕mrRB[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA+nDB,)', value='mnDA⊕mnDB')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA+nUB,)', value='mnUA⊕mnUB')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA+rLB,)', value='mrLA⊕mrLB')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA+rRB,)', value='mrRA[i+1]⊕mrRB[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge concatenation of two frame-weight 4-tuples (the ``+`` combine; ranks add). Supercores and
    masks concatenate on the last axis -- the same operation applied twice, because concatenation commutes
    with elementwise multiply. Output masks may go **gappy** (expected; ``docs/uniform_masks_vs_ranks.md``)."""
    match_types(ufv_concatenate_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:4], weights_B[:4])))
    families = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(weights_A[:4], weights_B[:4]))
    # np (host): masks are static structure.
    masks = tuple(np.concatenate([a, b], axis=-1) for a, b in zip(weights_A[4], weights_B[4]))
    return families + (masks,)


def ufv_kronecker_weights(
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA,)', real='(mnDA[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA,)', real='(mnUA[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA,)', real='(mrLA[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA,)', real='(mrRA[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA,)', value='mnDA')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA,)', value='mnUA')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA,)', value='mrLA')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA,)', value='mrRA[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDB,)', real='(mnDB[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUB,)', real='(mnUB[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLB,)', real='(mrLB[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRB,)', real='(mrRB[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDB,)', value='mnDB')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUB,)', value='mnUB')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLB,)', value='mrLB')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRB,)', value='mrRB[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nDA*nDB,)', real='(mnDA[i]⊗mnDB[i],)')],
    Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nUA*nUB,)', real='(mnUA[i]⊗mnUB[i],)')],
    Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rLA*rLB,)', real='(mrLA[i]⊗mrLB[i],)')],
    Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rRA*rRB,)', real='(mrRA[i+1]⊗mrRB[i+1],)')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nDA*nDB,)', value='mnDA⊗mnDB')],
            Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nUA*nUB,)', value='mnUA⊗mnUB')],
            Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rLA*rLB,)', value='mrLA⊗mrLB')],
            Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rRA*rRB,)', value='mrRA[i+1]⊗mrRB[i+1]')],
        ],
        Spec(name='masks')
    ],
]:
    """Per-edge Kronecker product of two frame-weight 4-tuples (the Hadamard combine; ranks multiply).

    Kronecker the weights, Kronecker the masks -- one operation applied twice, since the Kronecker product
    commutes with elementwise multiply (see ``ut3_kronecker_weights`` for the argument). A **last-axis
    outer product broadcasting the shared prefix**, A-major -- NOT ``np.kron``. Output masks are strided
    (gappy), which is correct."""
    match_types(ufv_kronecker_weights, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((weights_A[:4], weights_B[:4])))

    def kron_last(a, b, np_module):  # (...,pA),(...,pB) -> (...,pA*pB), A-major, shared prefix broadcast
        prefix = np_module.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        return (a[..., :, None] * b[..., None, :]).reshape(prefix + (a.shape[-1] * b.shape[-1],))

    families = tuple(kron_last(a, b, xnp) for a, b in zip(weights_A[:4], weights_B[:4]))
    masks = tuple(kron_last(a, b, np) for a, b in zip(weights_A[4], weights_B[4]))
    return families + (masks,)
