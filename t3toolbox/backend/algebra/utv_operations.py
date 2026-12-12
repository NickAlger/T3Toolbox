# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Stateless tangent-stack reshuffles for the uniform tangent layer (UT3Tangent).

The uniform mirror of the ragged ``tv_operations`` stack/unstack helpers, for the ``.data`` layout
``(*supercores, shape, masks)`` with a leading mode index ``d`` and the stack at axes ``1 ..``. A uniform
tangent's variations carry the full ``K + C`` stack (tangent stack ``K`` outermost, frame stack ``C``
inner); the frame carries only ``C``. These functions split that stack into a Python tree of per-element
objects and recombine -- a tree<->array conversion, NOT an axis permutation of the supercores. They are
the backend the UT3Tangent ``unstack_tangents`` / ``unstack_frame`` / ``stack_tangents`` / ``stack_frame``
/ ``sum_tangents`` methods delegate to.

Varying ranks across the frame ``C`` stack are first-class here (the rank-sweep use case): the per-element
masks may differ, and ``utv_stack_frame_stack`` stacks frames of different ranks into one batch (the masks just
ride along). Uniform rank is required only across ``K`` (one shared frame = one tangent space), which
``utv_stack_tangent_stack`` gets for free (the leaves share a frame). See
``docs/uniform_ranks_and_varieties.md``.
"""
import numpy as np
import typing as typ

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import _supercore_real_slots, _select_real_slots

__all__ = [
    'utv_to_ut3',
    'utv_retract',
    'utv_corewise_retract',
    'utv_corewise_inner',
    'utv_orthogonal_gauge_projection',
    'utv_oblique_gauge_projection',
    'utv_gauge_residual',
    'utv_project_ut3_onto_tangent_space',
    'utv_corewise_lift',
    'utv_corewise_lift_transpose',
    'utv_unstack_tangent_stack',
    'utv_stack_tangent_stack',
    'utv_unstack_frame_stack',
    'utv_stack_frame_stack',
    'utv_sum_tangent_stack',
    'utv_squash_tails',
    'utv_segment',
    'utv_concatenate',
    'ufv_weighted_norm',
    'ufv_weighted_inner',
]


def _tangent_stack_split(
        frame_data,        # (down, up, left, right, shape, masks), each supercore stack = C
        variations_data,   # (tkv, ttv, shape, masks),             each supercore stack = K + C
) -> typ.Tuple[int, int]:  # (|K|, |C|)
    """Recover the tangent / frame stack split (|K|, |C|) from a (frame, variations) ``.data`` pair.

    The frame supercores carry only the frame stack ``C`` (down: ``(d,)+C+(nD, N)``); the variation supercores
    carry the full ``K + C`` (tucker variation: ``(d,)+K+C+(nU, N)``). So ``|C|`` comes from a frame core
    and ``|K|`` is the remainder.
    """
    n_frame = frame_data[0].ndim - 3       # |C|   (down supercore: (d,) + C + (nD, N))
    n_full = variations_data[0].ndim - 3   # |K+C| (tucker variation: (d,) + K + C + (nU, N))
    return n_full - n_frame, n_frame


def _pair_leaves(frame_tree, variations_tree, n_frame):  # mirror tv_operations._pair_frame_leaves
    """Pair a frame-data tree and a variations-data tree (same ``C``-shaped outer structure, ``n_frame``
    levels deep) leaf-by-leaf into one tree of ``(frame_data, variations_data)`` pairs. NOT a
    :py:func:`stacking.tree_zip`: the data-tuple leaves are themselves sequences (and carry the int-tuple
    ``shape``), so a generic zip would recurse into them -- we stop at the known frame depth ``n_frame``."""
    if n_frame == 0:
        return (frame_tree, variations_tree)  # both are single .data tuples -> one pair
    return tuple(_pair_leaves(b, v, n_frame - 1) for b, v in zip(frame_tree, variations_tree))


def _unpair_leaves(paired_tree, n_frame):  # inverse of _pair_leaves
    """Split a ``C``-shaped tree of ``(frame_data, variations_data)`` pairs back into
    ``(frame_tree, variations_tree)``."""
    if n_frame == 0:
        return paired_tree  # already a single (frame_data, variations_data) pair
    split = [_unpair_leaves(p, n_frame - 1) for p in paired_tree]
    return tuple(s[0] for s in split), tuple(s[1] for s in split)


def _depth_to_pair(paired_tree) -> int:  # |C|: nesting levels above a (frame_data, variations_data) leaf
    """Count the nesting depth of a ``C``-shaped tree of ``(frame_data, variations_data)`` pairs without
    recursing into the data tuples (whose int-tuple ``shape`` would fool :py:func:`stacking.tree_depth`).
    A leaf pair is reached when ``node[0][0]`` -- the first frame supercore of ``frame_data`` -- is an
    ndarray; until then ``node[0]`` is a subtree."""
    depth, node = 0, paired_tree
    while not is_ndarray(node[0][0]):
        node, depth = node[0], depth + 1
    return depth


def utv_unstack_tangent_stack(
        frame_data,       # frame .data,      supercore stack = C
        variations_data,  # variations .data, supercore stack = K + C
):  # -> array-like tree (shape K) of variations .data tuples (each stack = C)
    """Peel the tangent stack ``K`` off the variations, returning a ``K``-shaped tree of variation-``.data``.

    The frame is shared across ``K``, so the frame is untouched (the caller pairs the same frame with every
    leaf). Inverse of :py:func:`utv_stack_tangent_stack`."""
    n_tangent, _ = _tangent_stack_split(frame_data, variations_data)
    return ufv_operations.ufv_unstack_axes(variations_data, 2, range(1, 1 + n_tangent))


def utv_stack_tangent_stack(
        variations_tree,  # array-like tree (shape K) of variations .data tuples (each stack = C)
):  # -> variations .data tuple (stack = K + C)
    """Stack a ``K``-shaped tree of variation-``.data`` over the tangent stack ``K`` (outermost; ``C`` stays
    inner). Inverse of :py:func:`utv_unstack_tangent_stack`. The leaves share one frame, so ranks are uniform
    across ``K`` (the masks, constant along ``K``, just replicate)."""
    return ufv_operations.ufv_stack(variations_tree, 2)


def utv_unstack_frame_stack(
        frame_data,       # frame .data,      supercore stack = C
        variations_data,  # variations .data, supercore stack = K + C
):  # -> array-like tree (shape C) of (frame_data, variations_data) pairs
    """Peel the frame stack ``C`` off both the frame and the variations, returning a ``C``-shaped tree whose
    leaves are ``(frame_data, variations_data)`` pairs -- one single-base-point tangent per leaf.

    Each frame-``.data`` leaf has stack ``()`` (a single frame); each variations-``.data`` leaf has stack
    ``K``. The frame stack is the *inner* part of the ``K + C`` variation stack, so it is peeled from the
    interior axes ``1+|K| .. 1+|K|+|C|`` of the variation supercores; the frame's whole stack is ``C``. The
    leaves are paired for you (a plain :py:func:`stacking.tree_zip` would recurse into the data tuples).
    Inverse of :py:func:`utv_stack_frame_stack`."""
    n_tangent, n_frame = _tangent_stack_split(frame_data, variations_data)
    frame_tree = ufv_operations.ufv_unstack(frame_data, 4)  # frame stack is all C
    variations_tree = ufv_operations.ufv_unstack_axes(variations_data, 2,
                                                      range(1 + n_tangent, 1 + n_tangent + n_frame))
    return _pair_leaves(frame_tree, variations_tree, n_frame)


def utv_stack_frame_stack(
        paired_tree,  # array-like tree (shape C) of (frame_data, variations_data) pairs
):  # -> (frame_data [stack C], variations_data [stack K + C])
    """Stack a ``C``-shaped tree of ``(frame_data, variations_data)`` pairs over the frame stack ``C``.

    The frame stack is placed *innermost* (the variation stack becomes ``K + C``), matching the frame-inner
    convention. Frames of DIFFERENT ranks stack into one batch (varying-``C`` -- the per-element masks just
    ride along); the shared requirement is only matching padded dims and tangent stack ``K``. Takes exactly
    the layout :py:func:`utv_unstack_frame_stack` produces (its inverse)."""
    n_frame = _depth_to_pair(paired_tree)
    frame_tree, variations_tree = _unpair_leaves(paired_tree, n_frame)
    frame_data = ufv_operations.ufv_stack(frame_tree, 4)                 # C at axes 1.. (frame stack = C)
    n_tangent = ufv_operations._first_data_leaf(variations_tree)[0].ndim - 3  # |K| of a variations leaf
    variations_data = ufv_operations.ufv_stack_axes(variations_tree, 2, axes_start=1 + n_tangent)  # C after K
    return frame_data, variations_data


def utv_sum_tangent_stack(
        variations_data,         # variations .data, supercore stack = K + C
        n_tangent:   int,        # |K|
        axis:        typ.Optional[int] = None,  # 0-based index WITHIN K (None = the whole tangent stack)
):  # -> variations .data with the summed K axes removed (stack = C, or K-with-one-axis-removed)
    """Sum the variations over the tangent stack ``K`` (a batch of tangents at one frame -> their sum;
    corewise == the tangent sum, by linearity). The frame stack ``C`` is preserved.

    The supercores sum via ``xnp``; the masks **OR** over the same axes (host ``np``). Because a ``K`` stack
    shares one frame, its masks are constant along ``K``, so the OR is a no-op (the summed tangent carries
    the frame's gauge masks) -- but it is the correct reduction in general. ``axis`` indexes within ``K``."""
    tkv, ttv, shape, masks = variations_data
    xnp, _, _ = get_backend(True, tree_contains_jax((tkv, ttv)))

    if axis is None:
        k_axes = tuple(range(1, 1 + n_tangent))
    else:
        # numpy semantics within K: a negative axis counts from the last TANGENT axis (the raw `1 + axis`
        # sent axis=-1 to array axis 0, the mode index)
        if not -n_tangent <= axis < n_tangent:
            raise ValueError('sum_tangents: axis %d out of range for %d tangent-stack axes' % (axis, n_tangent))
        k_axes = (1 + axis % n_tangent,)
    new_tkv = xnp.sum(tkv, axis=k_axes)
    new_ttv = xnp.sum(ttv, axis=k_axes)
    new_masks = tuple(np.any(m, axis=k_axes) for m in masks)   # host np: OR the real slots over K
    return new_tkv, new_ttv, shape, new_masks


def utv_to_ut3(
        frame_data,       # UT3Frame .data:      (down, up, left, right, shape, (4 masks)),  supercore stack = C
        variations_data,  # uniform variations .data: (tkv, ttv, shape, (4 masks)),               supercore stack = K + C
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied embedding (SF-T3)
):  # -> doubled-rank UniformTuckerTensorTrain .data: (tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask))
    """Doubled-rank uniform Tucker tensor train representing a uniform frame-variations tangent vector.

    The uniform mirror of :py:func:`tv_operations.tv_to_t3`.
    The Tucker supercore becomes ``[D ; V]`` (concat along the
    Tucker-rank axis); the TT supercore is the block-bidiagonal embedding, uniform-padded to bonds
    ``rL+rR`` for every core with the **frame-inner ``[R, L]`` bond order** (mirroring the ragged build).
    The doubled rank masks are concatenations of the existing masks (the **#1 trap**: the appended boundary
    slots are FULL ``ones`` -- the supercore is zero there, so to_dense's mask-then-contract is unaffected):
    ``tucker_mask = concat([down, up])``; ``tt_mask = concat([right_ext, left_ext])`` with
    ``left_ext = [var_left, ones]`` and ``right_ext = [ones, var_right]``.

    Stack-aware: the variation supercores carry ``K + C``; the frame supercores (stack ``C``) are broadcast
    up to ``K + C`` (mirror ragged ``bcast``), and the masks (host numpy, carrying ``K + C`` already from
    the variations) are concatenated on the host. The result is a new tensor, masked with the doubled masks.
    For the point plus the tangent, add ``Hc[d-1]`` to the last TT slice of the variations first, slice by slice:
    ``ttv[-1] + Hc[-1]`` broadcasts over the tangent stack ``K``, where adding whole supercores would not.

    With ``shared_data`` (the frame's uniform SF-T3 companion), the embedding is built TIED, mirroring
    the ragged branch: per nontrivial group the common gauged ambient direction ``Ddot``
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_ambient_directions` -- garbage-immune through the
    companion's masked ``U_M``) takes the variation slot at EVERY group mode, and the companion's
    center core ``H_i`` replaces ``U_i`` (an exact rewrite of each Tucker term). ``Ddot`` has the DOWN
    width, so the variation block is rebuilt at height ``nD``: singleton slices zero-pad from ``nU``
    (block masks pad with False); group block masks are the frame's DOWN mask."""
    down_sc, up_sc, left_sc, right_sc, shape, _base_masks = frame_data
    tkv, ttv, _shape_v, var_masks = variations_data
    var_down_mask, var_up_mask, var_left_mask, var_right_mask = var_masks

    use_jax = tree_contains_jax((down_sc, up_sc, left_sc, right_sc, tkv, ttv))
    xnp, _, _ = get_backend(True, use_jax)

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        ddots = sharing_module.fv_tied_ambient_directions((tkv, ttv), shared_data)
        nD_pad, nU_pad = down_sc.shape[-2], up_sc.shape[-2]
        pad = nD_pad - nU_pad
        d0 = down_sc.shape[0]
        ss_v = tkv.shape[1:-2]                              # K + C
        n_K0 = len(ss_v) - (down_sc.ndim - 3)
        down_mask_frame = frame_data[5][0]                  # (d,)+C+(nD,), HOST
        down_mask_v = np.broadcast_to(                      # (d,)+K+C+(nD,): the frame mask over K
            down_mask_frame.reshape(down_mask_frame.shape[:1] + (1,) * n_K0 + down_mask_frame.shape[1:]),
            down_mask_frame.shape[:1] + tuple(ss_v) + down_mask_frame.shape[-1:])
        mode_slot = {ii: (gi, jj)
                     for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups))
                     for jj, ii in enumerate(group)}
        tkv_slices, up_slices, block_masks = [], [], []
        for ii in range(d0):
            if ii in mode_slot:
                gi, jj = mode_slot[ii]
                tkv_slices.append(ddots[gi])                             # ONE array per group, (K+C)+(nD, N)
                up_slices.append(shared_data.centers[gi][jj])            # H_i replaces U_i, (C)+(rL, nD, rR)
                block_masks.append(down_mask_v[ii])
            else:
                v = tkv[ii]
                tkv_slices.append(xnp.concatenate(
                    [v, xnp.zeros(v.shape[:-2] + (pad, v.shape[-1]))], axis=-2))
                U = up_sc[ii]
                up_slices.append(xnp.concatenate(
                    [U, xnp.zeros(U.shape[:-2] + (pad, U.shape[-1]))], axis=-2))
                block_masks.append(np.concatenate(
                    [var_up_mask[ii], np.zeros(var_up_mask[ii].shape[:-1] + (pad,), bool)], axis=-1))
        tkv = xnp.stack(tkv_slices, axis=0)                 # (d,)+K+C+(nD, N)
        up_sc = xnp.stack(up_slices, axis=0)                # (d,)+C+(rL, nD, rR)
        var_up_mask = np.stack(block_masks, axis=0)         # (d,)+K+C+(nD,), HOST

    d  = down_sc.shape[0]
    nD = down_sc.shape[-2]; N = down_sc.shape[-1]; nU = up_sc.shape[-2]
    rL = left_sc.shape[-1]; rR = right_sc.shape[-1]
    frame_stack = down_sc.shape[1:-2]                 # C
    ss = tkv.shape[1:-2]                              # K + C (the variation/output stack)
    n_K = len(ss) - len(frame_stack)

    def bcast(sc):  # frame supercore (d,)+C+(core) -> (d,)+K+C+(core): insert |K| size-1 axes after d
        return xnp.broadcast_to(sc.reshape(sc.shape[:1] + (1,) * n_K + sc.shape[1:]),
                                sc.shape[:1] + tuple(ss[:n_K]) + sc.shape[1:])

    D = bcast(down_sc); U = bcast(up_sc); L = bcast(left_sc); R = bcast(right_sc)
    Z = lambda nd, a, b, c: xnp.zeros((nd,) + ss + (a, b, c))   # nd cores of a (a, b, c) zero block

    # ---- Tucker supercore: [D ; V] along the Tucker-rank axis (-2). Fully vectorized over d. ----
    tucker_supercore = xnp.concatenate([D, tkv], axis=-2)       # (d,)+ss+(nD+nU, N)

    # ---- TT supercore: first / mid / last cores, [R, L] bond order, padded to (rR+rL, nD+nU, rR+rL). ----
    def first_core():     # left bond is the boundary (the L-block); pad the R-block (rR rows) with zeros
        Gtop = xnp.concatenate([ttv[:1], L[:1]], axis=-1)                      # (rL, nD, rR+rL)
        Gbot = xnp.concatenate([U[:1], Z(1, rL, nU, rL)], axis=-1)             # (rL, nU, rR+rL)
        G = xnp.concatenate([Gtop, Gbot], axis=-2)                             # (rL, nD+nU, rR+rL)
        return xnp.concatenate([Z(1, rR, nD + nU, rR + rL), G], axis=-3)       # (rR+rL, nD+nU, rR+rL)

    def mid_cores():      # the full block-bidiagonal core (ragged-middle), vectorized over [1:-1]
        nd = d - 2
        Gtop = xnp.concatenate([
            xnp.concatenate([R[1:-1], Z(nd, rR, nD, rL)], axis=-1),            # [R, Z001] -> (rR, nD, rR+rL)
            xnp.concatenate([ttv[1:-1], L[1:-1]], axis=-1),                    # [H, L]    -> (rL, nD, rR+rL)
        ], axis=-3)                                                            # (rR+rL, nD, rR+rL)
        Gbot = xnp.concatenate([
            xnp.concatenate([Z(nd, rR, nU, rR), Z(nd, rR, nU, rL)], axis=-1),  # (rR, nU, rR+rL)
            xnp.concatenate([U[1:-1], Z(nd, rL, nU, rL)], axis=-1),            # [U, Z111] -> (rL, nU, rR+rL)
        ], axis=-3)                                                            # (rR+rL, nU, rR+rL)
        return xnp.concatenate([Gtop, Gbot], axis=-2)                          # (rR+rL, nD+nU, rR+rL)

    def last_core():      # right bond is the boundary (the R-block); pad the L-block (rL cols) with zeros
        H = ttv[-1:]
        Gtop = xnp.concatenate([R[-1:], H], axis=-3)                           # [R, H] -> (rR+rL, nD, rR)
        Gbot = xnp.concatenate([Z(1, rR, nU, rR), U[-1:]], axis=-3)            # (rR+rL, nU, rR)
        G = xnp.concatenate([Gtop, Gbot], axis=-2)                             # (rR+rL, nD+nU, rR)
        return xnp.concatenate([G, Z(1, rR + rL, nD + nU, rL)], axis=-1)       # (rR+rL, nD+nU, rR+rL)

    if d < 2:
        # d==1 is degenerate: the single core's two boundaries don't double into a square (rR+rL) bond,
        # so it does not fit the square-bond uniform tt_supercore (r, n, r) when rL != rR. A single-mode T3
        # is a plain Tucker decomposition; support it separately if a real use case appears.
        raise NotImplementedError(
            'utv_to_ut3 requires d >= 2 (the d == 1 single-mode case does not fit the square-bond '
            'uniform doubled-rank format).')
    blocks = [first_core()] + ([mid_cores()] if d > 2 else []) + [last_core()]
    tt_supercore = xnp.concatenate(blocks, axis=0)                             # (d,)+ss+(rR+rL, nD+nU, rR+rL)

    # ---- Doubled rank masks (HOST numpy; carry K+C from the variation masks). The order respects the
    # block structure: Tucker axis [D | V] = [down | up]; the TT bond is [R | L], so
    # the right-chain mask sits in the R block and the left-chain mask in the L block -- the unique
    # concatenation where each diagonal mask multiplies the core block it belongs to. At the two boundary
    # bonds the global "1" sits in the CONTENT block (L at bond 0, R at bond d); the opposite (free) block
    # has no core, hence rank 0 -- appended as zeros (not phantom ones), so the doubled ranks stay honest. ----
    tucker_mask = np.concatenate([var_down_mask, var_up_mask], axis=-1)        # (d,)+ss+(nD+nU,)  [D | V]
    left_ext  = np.concatenate([var_left_mask,  np.zeros((1,) + ss + (rL,), bool)], axis=0)  # (d+1,)+ss+(rL,): L-part
    right_ext = np.concatenate([np.zeros((1,) + ss + (rR,), bool), var_right_mask], axis=0)  # (d+1,)+ss+(rR,): R-part
    tt_mask = np.concatenate([right_ext, left_ext], axis=-1)                   # (d+1,)+ss+(rR+rL,)  [R | L] order

    # a new tensor, masked
    tucker_supercore, tt_supercore = _select_real_slots(
        ut3_masking.ut3_apply_masks, (tucker_supercore, tt_supercore), (shape, (tucker_mask, tt_mask)))
    return tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask)


def utv_retract(
        frame_data,       # UT3Frame .data:      supercore stack = C
        centers:          typ.Tuple[
            NDArray,      # Vc_sc, the Tucker centers. (d,)+C+(nU, N)
            NDArray,      # Hc_sc, the TT centers.     (d,)+C+(rL, nD, rR)
        ],
        variations_data,  # uniform variations .data: supercore stack = K + C
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied retraction (SF-T3)
):  # -> retracted UniformTuckerTensorTrain .data (at the point's ranks; stack = K + C)
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_retract`: ``x + v`` truncated back
    to the point's ranks.

    ``x + v`` is the tangent whose coordinates are ``v``'s with ``Hc[d-1]`` added to the last TT slice (the point's
    coordinates, :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_coordinates`), as a doubled-rank UT3
    (:py:func:`utv_to_ut3`). It is truncated by the mask-truncated uniform T3-SVD to the point's ranks, read off the
    frame masks: the Tucker ``down`` ranks and the interior ``left`` ranks. The boundary legs are kept open, so the
    result has the point's legs. The output is a UT3 at the frame's padded widths, one retracted point per stack
    element.

    **Varying ranks across ``C``** work for free: the per-``C`` frame ranks are the per-element truncation
    targets. **The ``K`` (tangent) stack:** the frame ranks have stack ``C`` while the shifted UT3 has stack
    ``K + C``, so the frame ranks are broadcast over ``K`` (the ``K`` tangents share the frame, hence the same
    truncation targets).

    With ``shared_data``, the SF-T3 tied retraction (mirroring ragged ``tv_retract``): the TIED
    doubled-rank embedding (:py:func:`utv_to_ut3` with ``shared_data``) followed by the GROUPED
    mask-truncated SVD (``ut3svd(sharing=...)``), so the retracted point's factors stay exactly tied."""
    doubled = utv_to_ut3(frame_data, _add_point_coordinates(centers, variations_data),
                         shared_data=shared_data)    # .data, stack K + C
    ss = doubled[0].shape[1:-2]                       # K + C (the shifted UT3 stack)
    C = frame_data[0].shape[1:-2]                     # C (the frame stack)
    n_K = len(ss) - len(C)

    down_mask, _up_mask, frame_left_mask, frame_right_mask = frame_data[5]
    down_ranks = down_mask.sum(axis=-1)               # (d,)   + C, HOST int
    tt_ranks = np.concatenate([frame_left_mask[:-1].sum(axis=-1),        # bonds 0 .. d-1: the left basis
                               frame_right_mask[-1:].sum(axis=-1)])      # bond d: the right basis (Hc[d-1]'s leg)

    def bcast_over_K(ranks):  # (L,)+C -> (L,)+K+C: the K tangents share the base point's truncation targets
        return np.broadcast_to(ranks.reshape(ranks.shape[:1] + (1,) * n_K + ranks.shape[1:]),
                               ranks.shape[:1] + ss)

    sharing_labels = (None if shared_data is None
                      else sharing_module.groups_to_labels(shared_data.groups))
    new_data, _ss_tucker, _ss_tt = ut3_svd.ut3svd(
        doubled, max_tucker_ranks=bcast_over_K(down_ranks), max_tt_ranks=bcast_over_K(tt_ranks),
        sharing=sharing_labels, left_boundary=None, right_boundary=None)
    # ut3svd slices its output to the max rank it kept; the retracted point must live at the FRAME's padded
    # dims (the docstring's promise, and what the optimizers' loop-invariant masks need) -- a slack-padded
    # x0 (from_t3(x, n=, r=) above the real ranks) used to crash every uniform manifold optimizer at step 2.
    return ut3_operations.ut3_pad_ranks(new_data, frame_data[0].shape[-2], frame_data[2].shape[-1])


def _add_point_coordinates(
        centers:          typ.Tuple[
            NDArray,      # Vc_sc, the Tucker centers. (d,)+C+(nU, N)
            NDArray,      # Hc_sc, the TT centers.     (d,)+C+(rL, nD, rR)
        ],
        variations_data,  # (tkv, ttv) or (tkv, ttv, shape, masks): supercore stack = K + C
):  # -> variations_data with Hc[d-1] added to the last TT slice; the rest as given
    """The coordinates of ``v + x``: ``Hc[d-1]`` added to the last TT slice, over any tangent stack ``K``. The
    centers have no ``K`` axes, so they are added slice by slice: adding whole supercores would line the leading
    ``d`` axis of the centers up with ``K``."""
    tkv, ttv = variations_data[0], variations_data[1]
    xnp, _, _ = get_backend(True, tree_contains_jax((ttv, centers[1])))
    last = ttv[-1] + centers[1][-1]                   # K+C + C: C innermost, so the center broadcasts over K
    return (tkv, xnp.concatenate([ttv[:-1], last[None]], axis=0)) + tuple(variations_data[2:])


def utv_corewise_retract(
        frame_data,       # UT3Frame .data: the (B, G, G, G) corewise frame, supercore stack = C
        variations_data,  # uniform variations .data: free core perturbations (dB, dG), stack = K + C
):  # -> retracted UniformTuckerTensorTrain .data (at the base point's ranks; stack = K + C)
    """Additive (corewise) retraction: ``cores += variations``.

    The uniform mirror of the additive retraction on the corewise frame ``(B, G, G, G)`` (the
    ``(U, L, R) -> G`` substitution): recovers the point ``(B, G)`` from the frame
    (``down_tucker_supercore`` and ``left_tt_supercore``, which the corewise frame sets to the single core
    ``G``) and adds the variation supercores, giving a uniform Tucker tensor train at the base point's own
    ranks. Mirrors ``CorewiseGeometry.utv_retract`` / ``corewise.corewise_add`` -- but the uniform supercores are
    ``d``-leading (stack interior), so a ``K`` tangent stack cannot be added by plain numpy broadcasting (it
    would misalign ``d`` with ``K``): the base point (stack ``C``) is broadcast up to ``K + C`` by inserting
    ``n_K`` size-1 axes *after* the leading mode axis -- the ``K`` perturbations share one base point. The
    result masks are the frame plain-UT3 masks (``down_mask``, ``frame_left_mask``) broadcast over ``K``, and it is
    masked with them.
    """
    down_sc = frame_data[0]     # (d,)   + C + (n, N)         -- the point's Tucker core B
    G_sc    = frame_data[2]     # (d,)   + C + (rL, n, rR)    -- the point's TT core G (left == right == G)
    shape   = frame_data[4]
    down_mask, _up_mask, frame_left_mask, _frame_right_mask = frame_data[5]

    dB, dG = variations_data[0], variations_data[1]   # (d,) + K + C + (n, N), (d,) + K + C + (rL, n, rR)
    C  = down_sc.shape[1:-2]    # frame stack C
    ss = dB.shape[1:-2]         # K + C (the variation stack)
    n_K = len(ss) - len(C)

    def bcast_sc(sc):    # (d,)+C+core -> (d,)+(1,)*n_K+C+core: insert K size-1 axes after the leading mode axis
        return sc.reshape(sc.shape[:1] + (1,) * n_K + sc.shape[1:])

    def bcast_mask(m):   # (L,)+C+(rank,) -> (L,)+K+C+(rank,); host numpy (masks are np)
        return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * n_K + m.shape[1:]),
                               m.shape[:1] + ss + m.shape[-1:])

    masks = (bcast_mask(down_mask), bcast_mask(frame_left_mask))
    new_tk, new_tt = _select_real_slots(   # a new point, masked
        ut3_masking.ut3_apply_masks, (bcast_sc(down_sc) + dB, bcast_sc(G_sc) + dG), (shape, masks))
    return (new_tk, new_tt, shape, masks)


def utv_corewise_inner(
        variations_a:  typ.Tuple,  # uniform variations .data: (tkv, ttv, shape, masks), supercore stack = K + C
        variations_b:  typ.Tuple,  # uniform variations .data: same structure as variations_a
        n_stack:       int,        # number of leading stack axes (K + C) to keep; 0 -> a single scalar
) -> NDArray:                      # coordinate inner product, shape = stack_shape[:n_stack] (scalar if n_stack==0)
    """The raw coordinate (corewise) inner product of two uniform tangents' variations -- mask-applied and
    stack-keeping; **not** the Hilbert-Schmidt metric.

    The raw-tuple backend twin of :py:meth:`~t3toolbox.uniform_manifold.UT3Tangent.corewise_inner` (which
    delegates here). Masks both variation supercores once (each by its own masks -- so the garbage
    padding is zeroed, never summed into the dot), then sums the elementwise product over the leading mode
    index ``d`` and the trailing core axes, **keeping the first** ``n_stack`` **stack axes** (one dot per
    stacked tangent). Pass ``n_stack = len(stack_shape)`` to keep the whole ``K + C`` stack, or
    ``n_stack = 0`` to collapse to a single scalar -- the unstacked optimizer's coordinate ``⟨·,·⟩``, the
    check-free twin the geometries' ``inner`` binds (it equals Hilbert-Schmidt only on an orthonormal,
    gauged frame). The reduction runs over the real slots only.
    """
    use_jax = tree_contains_jax((variations_a[0], variations_a[1], variations_b[0], variations_b[1]))
    xnp, _, _ = get_backend(True, use_jax)
    def masked(v):   # (tkv, ttv) masked by its own masks (stack = K + C)
        real = _supercore_real_slots(ufv_masking.ufv_apply_variations_masks, v[:2], v[2:])
        return tuple(xnp.where(m, sc, xnp.zeros((), dtype=sc.dtype)) for sc, m in zip(v[:2], real))
    masked_a, masked_b = masked(variations_a), masked(variations_b)
    total = 0.0
    for sa, sb in zip(masked_a, masked_b):
        total = total + xnp.sum(sa * sb, axis=(0,) + tuple(range(1 + n_stack, sa.ndim)))
    return total


def utv_orthogonal_gauge_projection(
        frame_data,       # UT3Frame .data
        variations_data,  # uniform variations .data
        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied post-pass (SF-T3)
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
):  # -> gauged variations .data (same masks; the tangent VECTOR changes)
    """Orthogonally project the variations onto the gauge-satisfying subspace (the uniform mirror of
    :py:func:`tv_operations.tv_orthogonal_gauge_projection`). Removes the component of each Tucker
    variation parallel to its down-core ``D`` and of each left-interior TT variation parallel to its
    left-core ``L``, which enforces the gauge conditions. The
    represented tangent vector CHANGES (orthogonal, not oblique).

    Mask-once up front (the frame and variation padding zeroed), then mask-agnostic einsums vectorized over
    the leading mode axis ``d`` (a per-core *map*); the last TT variation is left unchanged (the ``[:-1]``
    boundary). The output carries the variation's masks unchanged (gauge preserves the rank structure).

    With ``shared_data`` (the frame's uniform SF-T3 companion,
    :py:func:`~t3toolbox.backend.algebra.sharing.ufv_shared_frame_data`), the tied post-pass fires after the
    gauge loops (``P_tied = P_tied o P_gauge``, tied within gauged), mirroring the ragged threading. Each boundary
    leg must be open or of size 1 (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_require_legs_open_or_size_one`)."""
    fv_operations.fv_require_legs_open_or_size_one(frame_data, left_boundary, right_boundary,
                                                   who or 'utv_orthogonal_gauge_projection')
    return _orthogonal_gauge_projection(frame_data, variations_data, shared_data)


def _orthogonal_gauge_projection(frame_data, variations_data, shared_data):
    """:py:func:`utv_orthogonal_gauge_projection` after its check of the boundary legs."""
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)
    _tkv0, _ttv0, shape, masks = variations_data
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, tkv, ttv)))

    # TT variations: remove the L-parallel component (vectorized over d); keep the last core unchanged.
    gram = xnp.einsum('d...iaj,d...iak->d...jk', left_sc, ttv)                 # (L^L)^T H^L, (d,)+stack+(rL, rR)
    parallel = xnp.einsum('d...iaj,d...jk->d...iak', left_sc, gram)
    new_ttv = xnp.concatenate([(ttv - parallel)[:-1], ttv[-1:]], axis=0)       # last TT variation untouched

    # Tucker variations: remove the D-parallel component (all d cores).
    gram_tk = xnp.einsum('d...jo,d...ko->d...jk', tkv, down_sc)                  # V D^T, (d,)+stack+(nU, nD)
    new_tkv = tkv - xnp.einsum('d...jk,d...ko->d...jo', gram_tk, down_sc)

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        return sharing_module.ufv_share_tucker_variations((new_tkv, new_ttv, shape, masks), shared_data)
    return new_tkv, new_ttv, shape, masks


def _utv_oblique_gauge_step(
        X_prev: NDArray,                               # carry: previous core's (L^L)^T H^L, K+C+(rL, rR)
        core:   typ.Tuple[NDArray, NDArray, NDArray],  # (L, R, H): C+(rL,n,rL) ; C+(rR,n,rR) ; K+C+(rL,n,rR)
) -> typ.Tuple[NDArray, typ.Tuple[NDArray, NDArray]]:  # (next carry, (projected core, corrected core))
    '''One core of the TT sweep of :py:func:`utv_oblique_gauge_projection`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((X_prev, core)))      # only xnp; it ignores the flag
    L, R, H_in = core                                                     # slices: L,R (stack C), H (stack K+C)
    H = H_in + xnp.einsum('...jk,...kbl->...jbl', X_prev, R)              # incoming correction X_prev @ R_ii
    Xi = xnp.einsum('...iaj,...iak->...jk', L, H)                         # (L^L)^T H^L, stack+(rL, rR)
    proj = H - xnp.einsum('...iaj,...jk->...iak', L, Xi)
    return Xi, (proj, H)


def utv_oblique_gauge_projection(
        frame_data,       # UT3Frame .data
        variations_data,  # uniform variations .data
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
):  # -> gauged variations .data (same masks; the tangent VECTOR is PRESERVED)
    """Project the variations onto the gauge-satisfying subspace while PRESERVING the tangent vector (the
    uniform mirror of :py:func:`tv_operations.tv_oblique_gauge_projection`). The Tucker perturbation is
    made perpendicular to ``D`` (compensating through the up core ``U``), then the TT variations are made
    left-perpendicular (compensating through the right core ``R``).

    The Tucker step is independent per core -> vectorized over ``d``. The TT step carries a correction
    forward to the next core (a left-to-right sweep), implemented as an ``xscan`` over ``d`` -- NOT a Python
    loop: an unrolled loop bakes ``d`` copies of the step into the jit graph (compile time superlinear in
    the tensor order ``d``), while a scan compiles the body once. Mask-once up front. Enforces the gauge
    conditions. Each boundary leg must be open or of size 1, as for the ragged twin."""
    fv_operations.fv_require_legs_open_or_size_one(frame_data, left_boundary, right_boundary,
                                                   who or 'utv_oblique_gauge_projection')
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)
    _tkv0, _ttv0, shape, masks = variations_data
    xnp, _, xscan = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, right_sc, tkv, ttv)))

    # Make Tucker variations perpendicular to D; compensate through the up core U (vectorized over d).
    X = xnp.einsum('d...jo,d...io->d...ji', tkv, down_sc)                      # V D^T, (d,)+stack+(nU, nD)
    new_tkv = tkv - xnp.einsum('d...ji,d...io->d...jo', X, down_sc)
    ttv = ttv + xnp.einsum('d...aib,d...ij->d...ajb', up_sc, X)                # U-compensation into the TT vars

    # Make TT variations left-perpendicular; compensate through the right core R. Left-to-right SCAN: the
    # carry is the previous core's X = (L^L)^T H^L (shape stack+(rL, rR)); at core ii it first applies the
    # incoming correction X_prev @ R_ii, then projects. The last core is left un-projected (its emitted
    # H -- the corrected-but-not-projected core -- is used instead of its projection).
    ss = tkv.shape[1:-2]                                                       # variation stack K+C
    rL, rR = left_sc.shape[-1], right_sc.shape[-1]

    _, (proj_stack, H_stack) = xscan(_utv_oblique_gauge_step, xnp.zeros(ss + (rL, rR)), (left_sc, right_sc, ttv))
    new_ttv = xnp.concatenate([proj_stack[:-1], H_stack[-1:]], axis=0)         # last core: un-projected

    return new_tkv, new_ttv, shape, masks


def utv_gauge_residual(
        frame_data,       # UT3Frame .data
        variations_data,  # uniform variations .data

        scale:  typ.Optional[NDArray] = None,  # operand scale, broadcastable to K+C (trailing axes), >= 0; None = own norm
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
) -> NDArray:  # shape = variation stack (K+C); per stack element (scalar/0-d when unstacked)
    """Max violation of the gauge conditions for a uniform tangent vector, **per stack element** (the
    uniform mirror of :py:func:`tv_operations.tv_gauge_residual`).

    Each Tucker variation must be orthogonal to its down-core (``D V^T = 0``) and each left-interior TT
    variation orthogonal to its left-core (``(L^L)^T H^L = 0``). Mask-once, then the gauge grams vectorized
    over ``d``, max-abs reduced over the gram axes (keeping the stack), then the max over all checks (the
    last TT core is excluded -- the ``[:-1]`` boundary). **Relative**, like the ragged twin: the max gram is
    divided by the coordinate norm of the whole (masked) tangent per stack element, so the result is in
    ``[0, 1]`` and scale-free; a caller thresholds it against a relative tolerance.

    ``scale`` is the **operand scale** of the ragged twin (a tangent formed by cancellation, ``a - b``, is
    measured against ``max(||a||, ||b||)`` rather than its own tiny norm): the grams are divided by
    ``max(||v||, scale)``, a floor that never makes the check stricter; ``None`` (the default) is the
    self-relative residual, unchanged. Per stack element, broadcast against ``K+C`` by the trailing-axis rule
    (a scalar, ``C`` or ``K+C``; any other shape raises); the norms are the MASKED coordinate norms
    (:py:func:`utv_corewise_inner`), padding don't-care. See :py:func:`tv_operations.tv_gauge_residual`. Each boundary
    leg must be open or of size 1, as for the ragged twin."""
    fv_operations.fv_require_legs_open_or_size_one(frame_data, left_boundary, right_boundary,
                                                   who or 'utv_gauge_residual')
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, tkv, ttv, scale)))

    g_tk = xnp.einsum('d...ia,d...ja->d...ij', down_sc, tkv)                   # D V^T,         (d,)+stack+(nD, nU)
    dev_tk = xnp.max(xnp.abs(g_tk), axis=(-2, -1))                             # (d,)+stack
    g_tt = xnp.einsum('d...abi,d...abj->d...ij', left_sc, ttv)                 # (L^L)^T H^L,   (d,)+stack+(rL, rR)
    dev_tt = xnp.max(xnp.abs(g_tt), axis=(-2, -1))                             # (d,)+stack
    # the tangent's coordinate norm per stack element (all cores): the scale the grams are relative to
    norm_sq = xnp.sum(tkv * tkv, axis=(0, -2, -1)) + xnp.sum(ttv * ttv, axis=(0, -3, -2, -1))
    if scale is None:
        denominator = xnp.maximum(xnp.sqrt(norm_sq), np.finfo(float).tiny)
    else:
        own_norm = xnp.sqrt(norm_sq)
        tv_operations._check_gauge_scale_shape(scale, own_norm.shape, 'utv_gauge_residual')
        denominator = xnp.maximum(xnp.maximum(own_norm, scale), np.finfo(float).tiny)   # the operands' floor

    devs = xnp.concatenate([dev_tk, dev_tt[:-1]], axis=0)                      # d Tucker + (d-1) interior TT
    return xnp.max(devs, axis=0) / denominator                                 # max over checks, keep the stack; relative


def utv_project_ut3_onto_tangent_space(
        frame_data,  # UT3Frame .data (an orthogonal frame), supercore stack = C
        x_data,      # UniformTuckerTensorTrain .data to project, supercore stack = K + C (K tangents at the frame)

        shared_data: typ.Optional['sharing_module.SharedFrameData'] = None,  # tied post-pass (SF-T3)
        left_boundary:   typ.Union[None, typ.Literal['ones']] = 'ones',
        right_boundary:  typ.Union[None, typ.Literal['ones']] = 'ones',
        who:             typ.Optional[str] = None,                       # the caller named in an error; None: this function
):  # -> gauged variations .data (the orthogonal projection of x onto the tangent space at the frame); stack K + C
    """Orthogonal projection of a uniform Tucker tensor train onto the tangent space at an orthogonal frame
    (the uniform mirror of :py:func:`tv_operations.tv_project_t3_onto_tangent_space`). Returns gauged
    variations representing the projection of ``x`` *directly* onto the tangent space (the linear subspace;
    it does NOT subtract the base point). The frame must be orthogonal (minimal rank not required).
    ``shared_data`` (SF-T3): tie the projection onto the SHARED tangent space, exactly as the ragged twin
    does -- without it a raw-``.data`` user of a shared frame gets an untied projection.

    Mask-once up front, then: re-express ``x``'s TT cores in the frame's down-Tucker basis (a per-core map
    vectorized over ``d``); accumulate the left/right TT environments with the polymorphic
    :py:func:`tv_operations.tt_zipper_*` (uniform ``xscan``, mask-free since the operands are masked);
    contract each environment into the ungauged Tucker/TT variations (a ``d``-axis map); then gauge.

    Each boundary leg of the frame must be open or of size 1. With ``'ones'`` the leg of ``x`` is closed with ones;
    with ``None`` it is contracted with the frame's open leg real slot by real slot, and their real lengths must
    agree (``ValueError`` otherwise), as in :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner_product`."""
    fv_operations.fv_require_legs_open_or_size_one(frame_data, left_boundary, right_boundary,
                                                   who or 'utv_project_ut3_onto_tangent_space')
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)
    other_tk, other_tt = ut3_masking.ut3_apply_masks(x_data)
    shape = frame_data[4]
    down_mask, up_mask, frame_left_mask, frame_right_mask = frame_data[5]
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, right_sc, other_tk, other_tt)))

    # Re-express x's TT cores in the frame's down-Tucker basis (vectorized over d).
    BD1 = xnp.einsum('d...iz,d...xz->d...ix', other_tk, down_sc)               # B_x D^T, (d,)+stack+(n_x, nD)
    other_tt2 = xnp.einsum('d...aib,d...ix->d...axb', other_tt, BD1)           # (d,)+stack+(rA, nD, rB)

    # Accumulate the left/right TT environments, each from its boundary matrix: x's leg against the frame's
    # (ut3_inner_product's boundary, so an open leg pairs real slots in order; masks may have gaps).
    stack = other_tt2.shape[1:-3]                                              # K + C: the scan's carry keeps it
    def start(boundary, side, end):   # the boundary matrix at one end, (K+C)+(rA, r_frame)
        mask = frame_left_mask[0] if side == 'left' else frame_right_mask[-1]
        M = ut3_linalg.ut3_zipper_boundary(boundary, x_data[3][1][end], mask, side, other_tt2)
        return xnp.asarray(xnp.broadcast_to(M, stack + M.shape[-2:]), dtype=other_tt2.dtype)
    zl = xnp.stack(tt_operations.tt_zipper_left_to_right(other_tt2[:-1], left_sc[:-1],
                                                         start=start(left_boundary, 'left', 0)), axis=0)
    zr = xnp.stack(tt_operations.tt_zipper_right_to_left(other_tt2[1:], right_sc[1:],
                                                         start=start(right_boundary, 'right', -1)), axis=0)

    # Contract the environments into the ungauged variations (vectorized over d).
    env = xnp.einsum('d...ax,d...aib,d...by->d...xiy', zl, other_tt, zr)       # (d,)+stack+(rL, n_x, rR)
    BD = xnp.einsum('d...io,d...jo->d...ij', other_tk, down_sc)                # B_x D^T, (d,)+stack+(n_x, nD)
    H  = xnp.einsum('d...xiy,d...ij->d...xjy', env, BD)                        # tt variation, (d,)+stack+(rL, nD, rR)
    M  = xnp.einsum('d...xiy,d...xjy->d...ij', env, up_sc)                     # (d,)+stack+(n_x, nU)
    V  = xnp.einsum('d...ij,d...io->d...jo', M, other_tk)                      # tucker variation, (d,)+stack+(nU, N)

    # Gauge the ungauged variations (they carry the frame's gauge-shifted masks).
    # the gauge masks over the projected tensor's stack K + C (C = the frame's; the einsums above broadcast
    # a C-stacked frame over x's extra leading K for free because C is innermost)
    gauge_masks = ufv_masking.ufv_variation_masks_over_stack(
        (down_mask, up_mask, frame_left_mask, frame_right_mask), frame_data[0].shape[1:-2], V.shape[1:-2])
    return _orthogonal_gauge_projection(frame_data, (V, H, shape, gauge_masks), shared_data)


def _check_uniform_lift_factors(
        frame_data,                     # uniform frame .data
        lift_factors,                   # fv_operations.LiftFactors from ufv_lift_factors / ufv_tied_lift_factors
        caller:  str,
) -> typ.Tuple[typ.Tuple[int, ...], ...]:   # the nontrivial sharing groups the lift ties; () unshared
    """Structural guard: supercore-valued lift factors with one slot per mode (``d`` Tucker, ``d`` bond -- the last
    the boundary pass-through), as :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_lift_factors` builds them; tied
    ones (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`) carry one filter per nontrivial group
    and the frame's UNIFORM companion, whose stacked rows are the group modes' padded ``nU`` blocks."""
    d, nU = frame_data[0].shape[0], frame_data[1].shape[-2]
    if not (is_ndarray(lift_factors.tucker_pinvs) and is_ndarray(lift_factors.bond_pinvs)
            and lift_factors.tucker_pinvs.shape[0] == d and lift_factors.bond_pinvs.shape[0] == d):
        raise ValueError('%s: the lift factors must be the uniform frame\'s supercore-valued ones, d=%d slots each '
                         '(build them with ufv_operations.ufv_lift_factors)' % (caller, d))
    groups = tv_operations._tied_lift_groups(lift_factors)
    for group, splits in zip(groups, lift_factors.shared_data.row_splits if groups else ()):
        if tuple(splits) != tuple(jj * nU for jj in range(len(group) + 1)):
            raise ValueError('%s: the tied lift factors\' companion is not this uniform frame\'s (its stacked row '
                             'splits %r are not the padded nU=%d blocks of group %r; build it with '
                             'sharing.ufv_shared_frame_data)' % (caller, tuple(splits), nU, group))
    return groups


def _tie_group_slices(
        sc,             # a supercore (d,)+K+C+(...): the per-mode lift (or transpose) of every slot
        groups,         # the nontrivial sharing groups the lift ties
        group_blocks,   # per group: per group mode, the tied block, (K+C)+(...)
):                      # -> the supercore with each group mode's slice replaced by its tied block
    """Write each sharing group's tied blocks into the group modes' slices of a supercore: one supercore slice per
    group mode, rebuilt by a stack (no in-place write, so numpy and jax alike)."""
    if not groups:
        return sc
    xnp, _, _ = get_backend(True, tree_contains_jax((sc, group_blocks)))
    slices = [sc[ii] for ii in range(sc.shape[0])]
    for group, blocks in zip(groups, group_blocks):
        for ii, block in zip(group, blocks):
            slices[ii] = block
    return xnp.stack(slices, axis=0)


def _group_sum(sc, group):   # (d,)+K+C+(...) -> (K+C)+(...): the sum of a group's slices (T^T), in the ragged order
    total = sc[group[0]]
    for ii in group[1:]:
        total = total + sc[ii]
    return total


def utv_corewise_lift(
        frame_data,         # UT3Frame .data (an orthogonal frame), supercore stack = C
        variations_data,    # uniform variations .data, supercore stack = K + C (masks over K + C)
        lift_factors,       # fv_operations.LiftFactors of the frame, ufv_operations.ufv_lift_factors; stack C
):  # -> plain-UT3 .data of the raw direction theta_hat = (Bdot, Gdot, shape, (down, left) masks over K + C)
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`: frame coordinates ->
    raw core variations of the point's cores (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`),
    ``theta_hat``, the lift of ``v``,

    ``Bdot_i = (S_i^T)^{+eps} V_i``,   ``Gdot_i = H_i x_3 T_i^{+eps}`` (``i <= d-2``),   ``Gdot_{d-1} = H_{d-1}``,

    as two ``d``-prefixed grouped contractions over the whole supercores (the last TT slot is the factors'
    boundary pass-through slice, so it needs no special case). The variations are masked on entry with their
    own masks. The output is in the layout of the point's cores
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`): TT supercore padded to ``max(rL, rR)``,
    the last core's right leg in the right basis; it carries those masks, broadcast over ``K``, and is re-masked with
    them, so its padding is exactly zero. Per stack element, the real block is the ragged
    lift of the real blocks (``to_uniform -> lift -> to_ragged == lift``).

    **Shared points.** With tied lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`)
    each nontrivial sharing group's Tucker slots lift to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``
    against the companion's stacked ``M_g`` (the ragged tied solve, on the masked supercore slices), written into
    every group mode's slice -- the same values at each, as the ragged lift's one array per group -- then re-masked
    with the rest.

    Batching: factors ``C``; variations and output ``K + C`` (the factors broadcast over ``K``).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_masking as ufm
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> import t3toolbox.backend.algebra.utv_operations as utvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> v = fvo.fv_variations_randn(fvo.fv_variation_shapes(frame), ())
    >>> uframe = ufc.t3frame_to_ut3frame(frame, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> ucenters = ufc.t3variations_to_ut3variations(centers, N=8, nD=4, nU=4, rL=3, rR=3)[:2]
    >>> uv = ufc.t3variations_to_ut3variations(v, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> theta_hat = utvo.utv_corewise_lift(uframe, uv, ufo.ufv_lift_factors(uframe, ucenters, 0.0))
    >>> ragged = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
    >>> theta_hat[0].shape, theta_hat[1].shape                       # (d,)+(nD, N), (d,)+(rL, nD, rL)
    ((3, 4, 8), (3, 3, 4, 3))
    >>> all(np.allclose(theta_hat[1][i][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ragged[1]))
    True
    """
    groups = _check_uniform_lift_factors(frame_data, lift_factors, 'utv_corewise_lift')
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)            # mask on entry (own masks)
    shape = tuple(frame_data[4])
    Bdot = contractions.contract('dCux,dKCxn->dKCun', lift_factors.tucker_pinvs, tkv)
    Bdot = _tie_group_slices(Bdot, groups, [                                      # the tied lift: Bdot_g at each
        (sharing_module._tied_filtered_solve(lift_factors.shared_data, gi, tkv, lift_factors.tied_filters[gi]),)
        * len(group) for gi, group in enumerate(groups)])
    Gdot = contractions.contract('dKCaib,dCbc->dKCaic', ttv, lift_factors.bond_pinvs)
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    xnp, _, _ = get_backend(True, tree_contains_jax((Gdot,)))
    Gdot = xnp.pad(Gdot, [(0, 0)] * (Gdot.ndim - 3) + [(0, r - Gdot.shape[-3]), (0, 0), (0, 0)])
    down_mask, _up, left_mask, right_mask = frame_data[5]
    point_masks = (down_mask, ufv_operations._point_tt_mask(left_mask, right_mask, r))
    masks = ufv_masking._masks_over_stack(point_masks, frame_data[0].shape[1:-2], tkv.shape[1:-2])
    return tuple(ut3_masking.ut3_apply_masks((Bdot, Gdot, shape, masks))) + (shape, masks)


def utv_corewise_lift_transpose(
        frame_data,         # UT3Frame .data (an orthogonal frame), supercore stack = C
        core_variations,    # plain-UT3 .data of raw core variations (Bdot, Gdot, shape, masks), stack K + C
        lift_factors,       # fv_operations.LiftFactors of the frame, ufv_operations.ufv_lift_factors; stack C
):  # -> UNGAUGED uniform variations .data (V, H, shape, the frame's variation masks over K + C)
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift_transpose`: raw core
    variations back to frame coordinates, ``V_i = ((S_i^T)^{+eps})^T Bdot_i``, ``H_i = Gdot_i x_3 (T_i^{+eps})^T``
    (the last TT slot through the boundary pass-through), the exact adjoint of :py:func:`utv_corewise_lift` in the
    masked coordinate inner products, per ``K + C`` element, at every damping. The input is masked on entry
    with its own masks (``ut3_apply_masks`` broadcasts ``C`` masks over ``K``); the output carries the frame's
    gauge-shifted variation masks over ``K + C``, re-masked with them. Ungauged, as the ragged twin. With tied lift
    factors each group's raw Tucker variations are summed over the group modes' slices (``T^T``) and mapped back by
    the tied solve's adjoint into the group modes' slices; the result is untied, as the ragged twin's."""
    groups = _check_uniform_lift_factors(frame_data, lift_factors, 'utv_corewise_lift_transpose')
    Bd, Gd = ut3_masking.ut3_apply_masks(core_variations)                          # mask on entry (own masks)
    shape = tuple(frame_data[4])
    V = contractions.contract('dCux,dKCun->dKCxn', lift_factors.tucker_pinvs, Bd)
    V = _tie_group_slices(V, groups, [                                             # T^T, then the solve's adjoint
        sharing_module._tied_filtered_solve_transpose(lift_factors.shared_data, gi, _group_sum(Bd, group),
                                                      lift_factors.tied_filters[gi])
        for gi, group in enumerate(groups)])
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    xnp, _, _ = get_backend(True, tree_contains_jax((Gd,)))
    Gd = Gd[..., :frame_data[2].shape[-1], :, :]                                   # the left leg: rL's width
    Gd = xnp.pad(Gd, [(0, 0)] * (Gd.ndim - 1) + [(0, r - Gd.shape[-1])])           # the right leg: r (it may be rL)
    H = contractions.contract('dKCaic,dCbc->dKCaib', Gd, lift_factors.bond_pinvs)
    masks = ufv_masking.ufv_variation_masks_over_stack(frame_data[5], frame_data[0].shape[1:-2], Bd.shape[1:-2])
    return tuple(ufv_masking.ufv_apply_variations_masks((V, H, shape, masks))) + (shape, masks)


def ufv_weighted_norm(
        variations: typ.Tuple,  # uniform variations .data: (tkv, ttv, shape, masks), stack = K + C
        weights:    typ.Tuple,  # UT3FrameWeights .data: (down, up, left, right, masks), stack = C
        n_stack:    int,        # leading K+C stack axes to keep; 0 -> a single scalar
) -> NDArray:                   # weighted coordinate norm, shape = stack_shape[:n_stack]
    """Weighted (Grasedyck-Kramer) coordinate norm of a uniform tangent's variations: absorb the metric
    into the variation supercores, then take the corewise stack-norm. Uniform twin of ``fv_weighted_norm``.

    The frame (orthonormal) is not needed and not touched, so this is O(ranks). The inserted diagonal is
    **squared** by the norm, so ``weights = 1/sigma`` penalises by ``1/sigma^2``. Like ``corewise_norm``
    this is the coordinate metric (= Hilbert-Schmidt only on an orthonormal, gauged frame) -- and note that
    absorbing weights **breaks the gauge**, so the HS reading does not survive the weighting.

    Weighting does not mask; the reduction does (``utv_corewise_inner`` masks its own input), so garbage
    padding is zeroed where the sum happens. **Precondition:** the weight's masks (broadcast over ``K``)
    must equal the variations' -- ``ufv_weights_consistent``; the frontend enforces it.

    **Named for its operand, placed for its imports.** The prefix is ``ufv_`` because the operands are
    variations + weights with no frame (the ``fv`` family), matching the ragged twin ``fv_weighted_norm``
    so the pair is findable by name. It nonetheless *lives* in ``utv_operations`` beside its siblings,
    because the corewise reduction it needs is ``utv_corewise_inner`` and ``utv_operations`` already
    imports ``ufv_operations`` -- the other placement would be a circular import. A module hosting more
    than one family is not unusual here (``backend/algebra/sharing.py`` hosts four); the prefix tracks the data,
    not the file. (Ragged has no such constraint: its ``fv_weighted_norm`` reaches a standalone
    ``corewise`` module.)
    """
    weighted = ufv_operations.ufv_absorb_weights(variations, weights)
    xnp, _, _ = get_backend(True, tree_contains_jax(weighted[:2]))
    return xnp.sqrt(xnp.abs(utv_corewise_inner(weighted, weighted, n_stack)))


def ufv_weighted_inner(
        variations_a: typ.Tuple,  # uniform variations .data of A, stack = K + C
        variations_b: typ.Tuple,  # uniform variations .data of B, stack = K + C (same frame as A)
        weights:      typ.Tuple,  # ONE metric: UT3FrameWeights .data, stack = C
        n_stack:      int,        # leading K+C stack axes to keep; 0 -> a single scalar
) -> NDArray:                     # weighted coordinate inner product, shape = stack_shape[:n_stack]
    """Weighted coordinate inner product ``<absorb(W, A), absorb(W, B)>`` w.r.t. **one** metric -- absorb
    into both tangents' variations and dot. Uniform twin of ``fv_weighted_inner``. The caller checks
    same-frame; the frontend also checks the metric against the frame."""
    weighted_a = ufv_operations.ufv_absorb_weights(variations_a, weights)
    weighted_b = ufv_operations.ufv_absorb_weights(variations_b, weights)
    return utv_corewise_inner(weighted_a, weighted_b, n_stack)


def utv_squash_tails(
        frame_data,                                                               # UT3Frame .data, stack C
        coordinates:     typ.Tuple[NDArray, NDArray],                             # bare (V, H), stack K + C
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> typ.Tuple[
    typ.Tuple,                                                                    # the frame, squashed (ufv_squash_tails)
    typ.Tuple[NDArray, NDArray],                                                  # (V, H): H[0], H[d-1] closed
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_squash_tails`: the frame squashed
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_squash_tails`), and ``H[0]``, ``H[d-1]`` closed on the
    tensor's legs. A closing vector has the leg's real length and the frame's stack ``C`` (or none); the coordinates
    are bare supercores read through the frame's masks (centers too), masked first."""
    D, U, L, R, shape, masks = frame_data
    V, H = coordinates
    squashed = ufv_operations.ufv_squash_tails(frame_data, left_boundary, right_boundary)
    var_masks = ufv_masking.ufv_variation_masks_over_stack(masks, D.shape[1:-2], V.shape[1:-2])
    V, H = ufv_masking.ufv_apply_variations_masks((V, H, shape, var_masks))
    xnp, _, _ = get_backend(True, tree_contains_jax((V, H, left_boundary, right_boundary)))
    stack = H.shape[1:-3]                                                         # K + C

    def over_K(boundary, mask, side):   # the vector at the padded slots, broadcast from C to K + C
        b = ut3_masking.ut3_boundary_vector(boundary, mask, side, H)
        return None if b is None else xnp.broadcast_to(b, stack + b.shape[-1:])

    H = tt_operations.tt_squash_tails(H, over_K(left_boundary, masks[2][0], 'left'),
                                      over_K(right_boundary, masks[3][-1], 'right'))
    return squashed, (V, H)


def utv_segment(
        frame_data,                                         # UT3Frame .data
        coordinates:  typ.Tuple[NDArray, NDArray],          # bare (V, H)
        start:        typ.Optional[int] = None,             # Python slice start (None -> 0; negatives wrap)
        stop:         typ.Optional[int] = None,             # Python slice stop  (None -> d; negatives wrap)
) -> typ.Tuple[typ.Tuple, typ.Tuple[NDArray, NDArray]]:     # (the frame's piece, (V, H) at the sites start .. stop-1)
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_segment`: the frame's piece
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_segment`) and the coordinates (or centers) sliced over
    the same sites."""
    piece = ufv_operations.ufv_segment(frame_data, start, stop)          # checks the sites
    sites = range(frame_data[0].shape[0])[slice(start, stop)]
    return piece, tuple(c[sites.start:sites.stop] for c in coordinates)


def utv_concatenate(
        pieces:  typ.Sequence[typ.Tuple[typ.Tuple, typ.Tuple[NDArray, NDArray]]],   # (frame .data, (V, H)) in order
) -> typ.Tuple[typ.Tuple, typ.Tuple[NDArray, NDArray]]:                            # (the frame, (V, H)), joined
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_concatenate`: the frames joined
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_concatenate`, which pads to common widths), and the
    coordinates zero-padded to the same widths and concatenated. The coordinates must have one stack ``K + C``."""
    if len(pieces) < 1:
        raise ValueError('utv_concatenate needs at least one piece; got none')
    frame = ufv_operations.ufv_concatenate([f for f, _ in pieces])
    stacks = {tuple(c[0].shape[1:-2]) for _, c in pieces}
    if len(stacks) > 1:
        raise ValueError('utv_concatenate: the pieces have different stacks K + C %s' % sorted(stacks))
    D, U, L, R = frame[:4]
    N, nD, nU, rL, rR = D.shape[-1], D.shape[-2], U.shape[-2], L.shape[-1], R.shape[-1]
    xnp, _, _ = get_backend(True, tree_contains_jax([c for _, c in pieces]))
    V = xnp.concatenate([ufv_operations._pad_trailing(c[0], (nU, N)) for _, c in pieces], axis=0)
    H = xnp.concatenate([ufv_operations._pad_trailing(c[1], (rL, nD, rR)) for _, c in pieces], axis=0)
    return frame, (V, H)
