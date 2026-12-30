# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform T3-SVD: rank reduction of ut3 data, with prefix masks on every edge but the boundary legs.

``ut3svd`` / ``ut3_rank_adjustment_sweep`` -- SVD-based so the output
masks are a deterministic prefix (``docs/contributor/uniform_svd_prefix_orthogonalization.md``). The boundary legs are not
re-based: they keep their masks, gaps included, and the sweeps read them as they are.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ut3svd',
    'ut3_rank_adjustment_sweep',
    'ut3_continuation_ranks',
]


def _cap_ranks(
        current:  Annotated[NDArray, Spec(tags='int', shape='(length,)+C')],
        spec:     Union[None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='length')]],
        length:   int,
        name:     str,  # the argument of ut3svd, for the messages
) -> Annotated[NDArray, Spec(tags='int', shape='(length,)+C')]:
    """Cap current real ranks by a max-rank spec (None = no cap; per-position None entries allowed).

    Computed where the ranks are, on the host or on jax.
    """
    if spec is None:
        return current
    spec = ranks.normalize_max_ranks(spec, length, 'ut3svd', name)  # tuple, entries int|array|None
    for cap in spec:
        if cap is not None and np.shape(cap) not in ((), current.shape[1:]):
            raise ValueError('a rank cap is one number, or one per element of the stack %s; got an array of shape %s'
                             % (current.shape[1:], np.shape(cap)))
    xnp = mask_numpy(current, spec)
    capped = [current[i] if spec[i] is None else xnp.minimum(current[i], xnp.maximum(spec[i], 0))
              for i in range(length)]
    return xnp.stack(capped)


def ut3svd(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],

        max_tucker_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d')]
        ] = None,  # one cap, one per mode, or one per mode and stack element, (d,)+C
        max_tt_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d+1')]
        ] = None,  # one cap, one per bond, or one per bond and stack element, (d+1,)+C

        assume_orthogonal:  bool = False,                                         # cores is not orthogonalized first
        sharing:            Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='orthogonal(tt[d-1]), tied if sharing')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
        ],
        Spec(properties='squashed if masks, prefix masks')
    ],
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:  # the widths of the input, and the raw sweep's ranks: not necessarily minimal under truncation. mm and mq are prefixes, but at
    #   the two boundary legs: mq[0] = mr[0], mq[d] = mr[d]
    """Mask-truncated T3-SVD of a uniform Tucker tensor train -- the basic algorithm, matching ragged
    ``t3svd`` on real parts. Always **left-orthogonal**; under truncation **not** necessarily minimal.

    Truncation is by **max rank only** (no rtol/atol -- those would make data-dependent shapes): a single
    left-to-right sweep. The new ranks (`compute_raw_sweep_ranks`) are in the masks; the padded widths stay the
    input's, whatever the ranks
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_narrowed` drops trailing padding).
    It does **not** re-tune to minimal ranks -- use
    :py:func:`ut3_rank_adjustment_sweep`. Per-stack-element ``max_*_ranks`` arrays are allowed (the
    variety / rank sweep). ``assume_orthogonal=True`` skips the orthogonalization, asserting the input is
    already right-orthogonal (not enforced). See ``docs/t3svd_minimal_ranks.md``.

    ``sharing`` (SF-T3 grouped truncation, matching ragged ``t3svd(sharing=)`` on real parts): the
    input's masked factors must be tied within groups (the frontend checks in safe mode; ranks/caps
    equal within groups is structural, checked here). ``sharing=None`` and all-singleton partitions
    dispatch to the literal unshared sweep above (bit-identical); a real group runs the two-phase
    grouped sweep (:py:func:`_ut3svd_shared_supercores`), with ONE group rank mask assigned to every
    group mode, and the reported spectra masked to the FINAL ranks (the ragged two-phase's trimming;
    group modes carry the group spectrum ``s_g``, ``sqrt(k)``-inflated -- see
    :py:class:`~t3toolbox.backend.algebra.sharing.SharedFrameData`).

    The boundary legs are kept as outer legs, their masks and slots as they are, and never truncated (a cap on one is
    ignored); as in the ragged ``t3svd``, close a leg first if it is to be closed (:doc:`/boundary_legs`). The singular values
    of a leg stand on its real slots, the largest on the first.
    """
    match_types(ut3svd, locals())
    if sharing is not None:                          # the slots of tied factors correspond place by place
        sharing_module._validate_group_tucker_rank_masks(masks[0], sharing_module.validate_sharing(sharing, shape))
    cores, masks = ut3_masking._real_slots_first(cores, masks)
    masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(cores, shape, masks) 
    tucker_mask, tt_mask = masks

    d = masked_tucker.shape[0]
    n, r = masked_tucker.shape[-2], masked_tt.shape[-1]

    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups
        # trivial partition -> the literal unshared sweep below (bit-identical)

    # Ranks and masks are computed where the masks are (mask_numpy): host masks stay on the host beside supercores on jax.
    capped_tucker = _cap_ranks(tucker_mask.sum(axis=-1), max_tucker_ranks, d, 'max_tucker_ranks')
    capped_tt = _cap_ranks(tt_mask.sum(axis=-1), max_tt_ranks, d + 1, 'max_tt_ranks')
    for end in (0, -1):                              # the boundary legs are never capped
        capped_tt = with_entry(capped_tt, end, tt_mask[end].sum(axis=-1))

    # The ranks the sweep gives; with groups, this also validates that the input ranks AND the caps are equal within a group.
    new_tucker, new_tt = ranks.compute_raw_sweep_ranks(
        shape, tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1), capped_tucker, capped_tt,
        sharing=sharing, assume_orthogonal=assume_orthogonal)
    truncation = ut3_masking.ut3_make_masks(new_tucker, new_tt, n, r)       # counts singular values, also at a leg
    new_masks = truncation[0], ut3_orthogonalization._rebased_bond_masks(tt_mask, new_tt, r)
    if groups is None:
        # truncated by the new ranks, not by the caps: a cap above the rank of the content would keep columns that
        # complete the basis, of size 1 and outside the new masks
        (out_tucker, out_tt), ss_tucker, ss_tt = _ut3svd_supercores(
            (masked_tucker, masked_tt), truncation,
            skip_orthogonalization=assume_orthogonal, content=(shape, tucker_mask, tt_mask))
    else:
        # the bond rounding comes before the Tucker truncation here, so it is capped by the caps: the new TT ranks can be lower
        cap_masks = ut3_masking.ut3_make_masks(new_tucker, capped_tt, n, r)
        (out_tucker, out_tt), ss_tucker, ss_tt = _ut3svd_shared_supercores(
            (masked_tucker, masked_tt), cap_masks, groups, skip_orthogonalization=assume_orthogonal,
            content=(shape, tucker_mask, tt_mask))
        ss_tucker, ss_tt = ss_tucker * truncation[0], ss_tt * truncation[1]    # to the FINAL ranks, as the ragged two-phase
    xnp, _, _ = get_backend(False, tree_contains_jax((ss_tt, new_masks)))
    kth_real_slot = real_slots_first_order(new_masks[1])
    ss_tt = xnp.take_along_axis(ss_tt, mask_numpy(new_masks).argsort(kth_real_slot, axis=-1), axis=-1)  # onto the real slots: moves a leg's only
    return (out_tucker, out_tt), new_masks, ss_tucker, ss_tt


def ut3_rank_adjustment_sweep(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='tied if sharing')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        direction:  Literal['right_to_left', 'left_to_right'] = 'right_to_left',
        sharing:    Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='tied if sharing')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
        ],
        Spec(properties='squashed if masks, prefix masks')
    ],
]:  # at the input's padded widths, and the ranks one sweep reaches: the minimal ones if the input is orthogonal in the
    #   opposite direction. mm and mq are prefixes, but at the two boundary legs: mq[0] = mr[0], mq[d] = mr[d]
    """A single lossless directional sweep that drops structurally-redundant ranks -- the uniform analog
    of ragged ``rank_adjustment_sweep`` (the minimization step; :py:func:`ut3svd` does not minimize).

    If the Tucker cores of the input have orthonormal rows, ``'right_to_left'`` returns a **right-orthogonal** result and
    ``'left_to_right'`` a **left-orthogonal** one. The sweep keeps orthonormal Tucker cores and does not make them: on another
    input only the TT cores come out orthogonal. It is lossless on any input, and reaches the minimal ranks if the input is already orthogonal in the
    opposite direction -- a :py:func:`ut3svd` result is left-orthogonal, so ``'right_to_left'`` minimizes it.
    On another input it is a partial reduction, to the ranks the ragged sweep gives; compose both directions
    for a minimal result in a chosen gauge.

    With ``sharing``, the reduction is the grouped one (SHARED minimal ranks -- the group ceiling, so a
    shared rank exceeding a single mode's local ceiling is kept, where the per-mode reduction would clip
    it and untie the group) and the sweep is the grouped two-phase (tied factors stay tied, one array's
    worth of content at every group mode). The partition is remapped through the mode reversal.

    The padded widths stay the input's; the new ranks are in the masks. The boundary legs are kept with
    their masks and slots, as in :py:func:`ut3svd`, and bound the minimal ranks next to them (:doc:`/boundary_legs`).
    """
    match_types(ut3_rank_adjustment_sweep, locals())
    if sharing is not None:                          # the slots of tied factors correspond place by place
        sharing_module._validate_group_tucker_rank_masks(masks[0], sharing_module.validate_sharing(sharing, shape))
    cores, masks = ut3_masking._real_slots_first(cores, masks)
    # n_i > N_i, which the TT steps cannot see. Traced ranks cannot be compared: the step is then taken wherever the width allows it, and
    # where it is not needed it changes the cores and not the tensor
    if (cores[0].shape[-2] > min(shape)) if is_traced(masks) else np.any(np.moveaxis(masks[0].sum(axis=-1), 0, -1) > np.asarray(shape)):
        n, r = cores[0].shape[-2], cores[1].shape[-1]
        cores, masks = ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores(cores, shape, masks)
        cores, masks = ut3_operations.ut3_widened(cores, n, r), ut3_masking.ut3_widened_masks(masks, n, r)
    if direction == 'right_to_left':
        def reverse(cores, masks):
            return ut3_operations.ut3_reverse(cores), ut3_masking.ut3_reverse_masks(masks)
        rev_sharing = None if sharing is None else tuple(reversed(tuple(sharing)))
        cores, masks = reverse(cores, masks)
        return reverse(*_reduce_left_to_right(cores, tuple(shape)[::-1], masks, sharing=rev_sharing))
    elif direction == 'left_to_right':
        return _reduce_left_to_right(cores, shape, masks, sharing=sharing)
    raise ValueError("direction must be 'left_to_right' or 'right_to_left'; got %r" % (direction,))


def _reduce_left_to_right(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='tied if sharing')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],  # mn and the interior mr prefixes
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='tied if sharing')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
        ],
        Spec(properties='squashed if masks, prefix masks')
    ],
]:  # at the input's padded widths and the ranks of the left-to-right pass; mq[0] = mr[0], mq[d] = mr[d]
    """Single left-to-right pass with no orthogonalization first and no caps, lossless on any input: the ranks it
    reaches (with ``sharing``, those of the grouped two-phase sweep) are in the masks, the padded widths stay."""
    masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(cores, shape, masks) 
    tucker_mask, tt_mask = masks
    n, r = masked_tucker.shape[-2], masked_tt.shape[-1]

    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups

    # ranks/masks on the host (np). See docs/contributor/uniform_pytree_composition.md.
    n_in, r_in = tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1)
    new_tucker, new_tt = ranks.compute_raw_sweep_ranks(shape, n_in, r_in, n_in, r_in, sharing=sharing,
                                                       assume_orthogonal=True)
    truncation = ut3_masking.ut3_make_masks(new_tucker, new_tt, n, r)       # counts singular values, also at a leg
    if groups is None:
        (out_tucker, out_tt), _, _ = _ut3svd_supercores(
            (masked_tucker, masked_tt), truncation, skip_orthogonalization=True,
            content=(shape, tucker_mask, tt_mask))
    else:
        no_caps = ut3_masking.ut3_make_masks(new_tucker, r_in, n, r)         # on the bond rounding, as in ut3svd
        (out_tucker, out_tt), _, _ = _ut3svd_shared_supercores(
            (masked_tucker, masked_tt), no_caps, groups, skip_orthogonalization=True,
            content=(shape, tucker_mask, tt_mask))
    new_masks = truncation[0], ut3_orthogonalization._rebased_bond_masks(tt_mask, new_tt, r)
    return (out_tucker, out_tt), new_masks


def _ut3svd_step(
        carry: Annotated[NDArray, Spec(shape='C+(r, r)')],  # Y, the running bond factor
        x: Tuple[
            Annotated[NDArray, Spec(name='B',          shape='C+(n, N)')],
            Annotated[NDArray, Spec(name='G',          shape='C+(r, n, r)')],
            Annotated[NDArray, Spec(name='frame_mask', tags='bool', shape='C+(n,)')],
            Annotated[NDArray, Spec(name='tt_mask_i',  tags='bool', shape='C+(r,)')],
        ],  # one mode
) -> Tuple[
    Annotated[NDArray, Spec(name='Y_next', shape='C+(r, r)')],
    Tuple[
        Annotated[NDArray, Spec(name='new_B',    shape='C+(n, N)')],
        Annotated[NDArray, Spec(name='new_G',    shape='C+(r, n, r)')],
        Annotated[NDArray, Spec(name='ss_frame', shape='C+(n,)')],
        Annotated[NDArray, Spec(name='ss_tt',    shape='C+(r,)')],
    ],
]:
    '''One mode of the uniform T3-SVD sweep of :py:func:`_ut3svd_supercores`. Closure-free scan
    body -- ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    Y = carry  # (r, r)
    B, G, frame_mask, tt_mask_i = x
    stack_shape = carry.shape[:-2]
    r = carry.shape[-1]
    n = G.shape[-2]                                    # before the einsum below rebinds G

    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.swapaxes(-2, -1).reshape(stack_shape + (r * r, n))
    U, ss_frame, Vt = xnp.linalg.svd(M, full_matrices=False)
    nb = ss_frame.shape[-1]
    U = xnp.concatenate([U, xnp.zeros(stack_shape + (r * r, n - nb), dtype=G.dtype)], axis=-1)
    ss_frame = xnp.concatenate([ss_frame, xnp.zeros(stack_shape + (n - nb,), dtype=G.dtype)], axis=-1)
    Vt = xnp.concatenate([Vt, xnp.zeros(stack_shape + (n - nb, n), dtype=G.dtype)], axis=-2)
    U = U * frame_mask.reshape(stack_shape + (1, -1))
    ss_frame = ss_frame * frame_mask
    Vt = Vt * frame_mask.reshape(stack_shape + (-1, 1))

    new_B = xnp.einsum('...ij,...jk->...ik', Vt, B)

    M = xnp.einsum('...ij,...j->...ij', U, ss_frame).reshape(
        stack_shape + (r, r, n)).swapaxes(-1, -2).reshape(stack_shape + (r * n, r))
    U, ss_tt, Vt = xnp.linalg.svd(M, full_matrices=False)
    U = U * tt_mask_i.reshape(stack_shape + (1, -1))
    ss_tt = ss_tt * tt_mask_i
    Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))

    new_G = U.reshape(stack_shape + (r, n, r))
    Y_next = xnp.einsum('...i,...ij->...ij', ss_tt, Vt)
    return Y_next, (new_B, new_G, ss_frame, ss_tt)


def _ut3svd_step_pad_safe(
        carry: Annotated[NDArray, Spec(shape='C+(r, r)')],  # Y, the running bond factor
        x: Tuple[
            Annotated[NDArray, Spec(name='B',          shape='C+(n, N)')],
            Annotated[NDArray, Spec(name='G',          shape='C+(r, n, r)')],
            Annotated[NDArray, Spec(name='frame_mask', tags='bool', shape='C+(n,)')],
            Annotated[NDArray, Spec(name='tt_mask_i',  tags='bool', shape='C+(r,)')],
            Annotated[NDArray, Spec(name='row1',       tags='bool', shape='C+(rr,)')],
            Annotated[NDArray, Spec(name='col1',       tags='bool', shape='C+(n,)')],
            Annotated[NDArray, Spec(name='row2',       tags='bool', shape='C+(rn,)')],
            Annotated[NDArray, Spec(name='col2',       tags='bool', shape='C+(r,)')],
        ],  # one mode, rr = r r, rn = r n; the last four are the pad-safe content masks, from the raw-sweep recurrence
) -> Tuple[
    Annotated[NDArray, Spec(name='Y_next', shape='C+(r, r)')],
    Tuple[
        Annotated[NDArray, Spec(name='new_B',    shape='C+(n, N)')],
        Annotated[NDArray, Spec(name='new_G',    shape='C+(r, n, r)')],
        Annotated[NDArray, Spec(name='ss_frame', shape='C+(n,)')],
        Annotated[NDArray, Spec(name='ss_tt',    shape='C+(r,)')],
    ],
]:
    """Pad-safe twin of :py:func:`_ut3svd_step`: both kept-basis SVDs go through
    :py:func:`~t3toolbox.backend.base.linalg.pad_safe_svd`, so at a numerically rank-deficient point the
    sigma~0 completion columns stay OFF the padded slots -- which matters when the output cores
    become a FRAME (``ut3svd_orthogonal_representations`` / ``already_left_orthogonal=True``).
    Closure-free scan body; masks ride the scan ``xs`` as HOST arrays (constants under jit)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    Y = carry  # (r, r)
    B, G, frame_mask, tt_mask_i, row1, col1, row2, col2 = x
    stack_shape = carry.shape[:-2]
    r = carry.shape[-1]
    n = G.shape[-2]                                    # before the einsum below rebinds G

    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.swapaxes(-2, -1).reshape(stack_shape + (r * r, n))
    U, ss_frame, Vt = linalg.pad_safe_svd(M, row1, col1)         # K = min(r*r, n) columns
    nb = ss_frame.shape[-1]
    U = xnp.concatenate([U, xnp.zeros(stack_shape + (r * r, n - nb), dtype=G.dtype)], axis=-1)
    ss_frame = xnp.concatenate([ss_frame, xnp.zeros(stack_shape + (n - nb,), dtype=G.dtype)], axis=-1)
    Vt = xnp.concatenate([Vt, xnp.zeros(stack_shape + (n - nb, n), dtype=G.dtype)], axis=-2)
    U = U * frame_mask.reshape(stack_shape + (1, -1))
    ss_frame = ss_frame * frame_mask
    Vt = Vt * frame_mask.reshape(stack_shape + (-1, 1))

    new_B = xnp.einsum('...ij,...jk->...ik', Vt, B)

    M = xnp.einsum('...ij,...j->...ij', U, ss_frame).reshape(
        stack_shape + (r, r, n)).swapaxes(-1, -2).reshape(stack_shape + (r * n, r))
    U, ss_tt, Vt = linalg.pad_safe_svd(M, row2, col2)
    U = U * tt_mask_i.reshape(stack_shape + (1, -1))
    ss_tt = ss_tt * tt_mask_i
    Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))

    new_G = U.reshape(stack_shape + (r, n, r))
    Y_next = xnp.einsum('...i,...ij->...ij', ss_tt, Vt)
    return Y_next, (new_B, new_G, ss_frame, ss_tt)


def _raw_sweep_step_masks(
        shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tkm:      Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(n,)',   value='mn')],  # input content masks
        ttm:      Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mr')],  # input content masks
        cap_tkm:  Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(n,)',   value='mcn')],  # the truncation cap masks
        cap_ttm:  Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mcr')],  # the truncation cap masks
        skip_orthogonalization: bool = False,  # the scan starts from the input's own content ranks
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='row1', tags='bool', shape='(d,)+C+(rr,)')],  # rr = r r, the padded widths
        Annotated[NDArray, Spec(name='col1', tags='bool', shape='(d,)+C+(n,)', value='mm')],
        Annotated[NDArray, Spec(name='row2', tags='bool', shape='(d,)+C+(rn,)')],  # rn = r n, the padded widths
        Annotated[NDArray, Spec(name='col2', tags='bool', shape='(d,)+C+(r,)', value='mq[i+1]')],
    ],
    Annotated[NDArray, Spec(name='n0', tags='int', shape='(d,)+C')],    # the content ranks before the scan: of mm, of mq
    Annotated[NDArray, Spec(name='rr', tags='int', shape='(d+1,)+C')],  # the content ranks before the scan
]:
    """Per-step pad-safe masks for the (unshared) ut3svd scan: the raw-sweep rank recurrence
    (:py:func:`~t3toolbox.backend.algebra.ranks.compute_raw_sweep_ranks`), evaluated stepwise.
    Returns stacked (d, ...) arrays (row1, col1, row2, col2) plus the pre-scan content ranks
    (n0, rr) the pre-orthogonalization needs. The first step reads the left leg's own mask and the last the right leg's,
    gaps included; the bonds between are re-based by the sweep, so there a rank is a prefix."""
    d = tkm.shape[0]
    n_w = tkm.shape[-1]
    r_w = ttm.shape[-1]
    shape_col = np.asarray(shape).reshape((d,) + (1,) * (tkm.ndim - 2))
    n0 = tkm.sum(axis=-1)
    rr = list(ttm.sum(axis=-1))
    xnp = mask_numpy(tkm, ttm, cap_tkm, cap_ttm)
    if not skip_orthogonalization:
        n0 = xnp.minimum(n0, shape_col)                         # after down-orthogonalization
        for ii in range(d - 1, 0, -1):                         # after right-orthogonalization
            rr[ii] = xnp.minimum(rr[ii], n0[ii] * rr[ii + 1])
    cap_n = cap_tkm.sum(axis=-1)
    cap_r = cap_ttm.sum(axis=-1)
    rin = rr[0]                                                # evolving capped left bond
    row1 = []; col1 = []; row2 = []; col2 = []
    for ii in range(d):
        lm = ttm[0] if ii == 0 else prefix_mask(rin, r_w)
        rm = ttm[d] if ii == d - 1 else prefix_mask(rr[ii + 1], r_w)
        k2 = lm[..., :, None] & rm[..., None, :]
        row1.append(k2.reshape(k2.shape[:-2] + (-1,)))
        col1.append(prefix_mask(n0[ii], n_w))
        nS = xnp.minimum(xnp.minimum(n0[ii], rin * rr[ii + 1]), cap_n[ii])
        k2 = lm[..., :, None] & prefix_mask(nS, n_w)[..., None, :]
        row2.append(k2.reshape(k2.shape[:-2] + (-1,)))
        col2.append(rm)
        rin = xnp.minimum(xnp.minimum(rin * nS, rr[ii + 1]), cap_r[ii + 1])
    return ((xnp.stack(row1), xnp.stack(col1), xnp.stack(row2), xnp.stack(col2)), n0, xnp.stack(rr))


def _ut3svd_supercores(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='orthogonal(tt[0]) if skip_orthogonalization')
        ],  # assumed masked; orthogonal on the real slots
        rank_truncation_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mcn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mcr')],
        ],  # prefix truncation masks; the rows mcr[0], mcr[d] keep at least as many slots as the leg has real ones
        skip_orthogonalization: bool = False,  # the cores are not orthogonalized first

        content: Optional[
            Annotated[
                Tuple[
                    Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(properties='prefix masks if skip_orthogonalization')
            ]
        ] = None,  # of the INPUT. Given -> every kept-basis SVD (pre-orthogonalization + scan) is PAD-SAFE
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mcn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mcn[i], mq[i+1])')],
    ],  # at the INPUT padded widths. mq = mcr, but at the two boundary legs the input's own slots: mq[0] = mr[0], mq[d] = mr[d]
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mcn[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mcr[i],)')],  # at a leg too: in the first slots, by size
]:
    """The T3-SVD sweep: orthogonalize, then a left-to-right scan that SVDs each Tucker/TT edge, pads the
    factors back to the padded size, and multiplies by the prefix truncation masks. Operates at the input
    padded ``(n, r)``; :py:func:`ut3svd` builds the masks.

    **What it returns.** The tensor of the input, truncated edge by edge where the masks cut: the same tensor where they keep the ranks
    of the sweep (:py:func:`~t3toolbox.backend.algebra.ranks.compute_raw_sweep_ranks`) or more. The boundary legs stay open, their
    slots as they are. The new cores are left-orthogonal if ``content`` is given and no mask keeps more than the rank the sweep
    reaches with the other masks as its caps, as :py:func:`ut3svd` sees to; without ``content``, no singular value that is kept may
    be zero either. The singular values at an edge are those of the tensor as
    truncated so far, in the order ``tt[0]``, ``tucker[0]``, ``tt[1]``, ..., ``tt[d]``: of the input at the left leg, of the result at
    the right one. They are zero where the masks do not keep.

    **What it asks of its caller.** Only the last is checked:

    - **Zero padding**: both supercores are masked (``ut3_masking.ut3_apply_masks``); nonzero padding changes the result.
    - **The boundary legs are not truncated**: the two end rows of the TT truncation mask keep at least as many slots as the leg has
      real ones. A shorter row at the right leg cuts the tensor; at the left leg it only zeroes reported singular values.
    - With ``skip_orthogonalization=True``, **a right-orthogonal input** (Tucker down-orthogonal, TT right-orthogonal: the gauge
      the left-to-right scan needs). On another input the singular values are wrong, a truncation is a poor one and the new Tucker
      cores are not orthonormal; but if nothing is truncated the tensor is the same, which is all that
      :py:func:`_reduce_left_to_right` uses.
    - With ``skip_orthogonalization=True`` and ``content``, **content whose real slots come first** at every Tucker edge and
      interior bond (``ut3_masking._real_slots_first``): the scan reads those edges by their ranks alone. A gap at an
      interior bond gives another tensor; one at a Tucker edge can too, or gives Tucker cores that are not orthonormal. The
      orthogonalization, where it is not skipped, puts the real slots first itself. The masks of the boundary legs may have gaps.
    """
    match_types(_ut3svd_supercores, locals())
    use_jax = tree_contains_jax(cores)
    xnp, _, xscan = get_backend(True, use_jax)

    frame_supercore, tt_supercore = cores
    frame_masks, tt_masks = rank_truncation_masks

    d = frame_supercore.shape[0]
    stack_shape = frame_supercore.shape[1:-2]
    n, N = frame_supercore.shape[-2:]
    r = tt_supercore.shape[-1]

    step_masks = None
    if content is not None:
        shape_c, tkm_c, ttm_c = content
        stack_c = tkm_c.shape[1:-1]
        step_masks, n0_c, rr_c = _raw_sweep_step_masks(shape_c, tkm_c, ttm_c, frame_masks, tt_masks,
                                                          skip_orthogonalization)

    if not skip_orthogonalization:
        if content is None:
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore)
            tt_supercore = orth.tt_right_orthogonalize(tt_supercore)
        else:
            shape_col = np.asarray(shape_c).reshape((d,) + (1,) * len(stack_c))
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore,
                row_mask=prefix_mask(shape_col, N), col_mask=tkm_c,
                out_mask=prefix_mask(n0_c, min(n, N)))
            n0_masks = prefix_mask(n0_c, tt_supercore.shape[-2])
            tt_supercore = orth.tt_right_orthogonalize(
                tt_supercore,
                pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                    ttm_c[::-1], n0_masks[::-1], rr_c[::-1]))

    # keep everything the same shape, for consistency with masks
    n2 = frame_supercore.shape[-2]
    frame_supercore = xnp.concatenate(
        [frame_supercore, xnp.zeros((d,) + stack_shape + (n - n2, N), dtype=frame_supercore.dtype)], axis=-2)
    tt_supercore = xnp.concatenate(
        [tt_supercore, xnp.zeros((d,) + stack_shape + (r, n - n2, r), dtype=tt_supercore.dtype)], axis=-2)

    _, ss_tt00, _ = xnp.linalg.svd(tt_supercore[0].reshape(stack_shape + (r, n * r)), full_matrices=False)
    ss_tt0 = xnp.concatenate([ss_tt00, xnp.zeros(stack_shape + (r - ss_tt00.shape[-1],), dtype=tt_supercore.dtype)], axis=-1)
    ss_tt0 = ss_tt0 * tt_masks[0]

    Y0 = xnp.eye(r, dtype=tt_supercore.dtype)
    if stack_shape:
        Y0 = xnp.tensordot(xnp.ones(stack_shape, dtype=tt_supercore.dtype), Y0, axes=[(), ()])

    if step_masks is None:
        Yf, (new_frame_cores, new_tt_cores, frame_singular_values, tt_singular_values0) = xscan(
            _ut3svd_step, Y0, (frame_supercore, tt_supercore, frame_masks, tt_masks[1:]))
    else:
        Yf, (new_frame_cores, new_tt_cores, frame_singular_values, tt_singular_values0) = xscan(
            _ut3svd_step_pad_safe, Y0,
            (frame_supercore, tt_supercore, frame_masks, tt_masks[1:]) + step_masks)

    G_last = xnp.einsum('d...iaj,...jk->d...iak', new_tt_cores[-1:], Yf)
    new_tt_cores = xnp.concatenate([new_tt_cores[:-1], G_last], axis=0)

    tt_singular_values = xnp.concatenate([ss_tt0.reshape((1,) + stack_shape + (r,)), tt_singular_values0], axis=0)
    return (new_frame_cores, new_tt_cores), frame_singular_values, tt_singular_values


def _ut3svd_shared_step(
        carry: Annotated[NDArray, Spec(shape='C+(r, r)')],  # Y, the running bond factor
        x: Tuple[
            Annotated[NDArray, Spec(name='G',         shape='C+(r, n, r)')],
            Annotated[NDArray, Spec(name='tt_mask_i', tags='bool', shape='C+(r,)')],
        ],  # one mode
) -> Tuple[
    Annotated[NDArray, Spec(name='Y_next', shape='C+(r, r)')],
    Tuple[
        Annotated[NDArray, Spec(name='new_G', shape='C+(r, n, r)')],
        Annotated[NDArray, Spec(name='ss',    shape='C+(r,)')],
    ],
]:
    '''One mode of the TT-bond rounding scan of :py:func:`_ut3svd_shared_supercores` -- :py:func:`_ut3svd_step`
    without the Tucker steps. Closure-free scan body -- ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    Y = carry  # (r, r)
    G, tt_mask_i = x
    stack_shape = carry.shape[:-2]
    r = carry.shape[-1]
    n = G.shape[-2]                                    # before the einsum below rebinds G

    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.reshape(stack_shape + (r * n, r))
    U, ss, Vt = xnp.linalg.svd(M, full_matrices=False)   # thin: exactly r columns (r <= r*n)
    U = U * tt_mask_i.reshape(stack_shape + (1, -1))
    ss = ss * tt_mask_i
    Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))

    new_G = U.reshape(stack_shape + (r, n, r))
    Y_next = xnp.einsum('...i,...ij->...ij', ss, Vt)
    return Y_next, (new_G, ss)


def _ut3svd_shared_step_pad_safe(
        carry: Annotated[NDArray, Spec(shape='C+(r, r)')],  # Y, the running bond factor
        x: Tuple[
            Annotated[NDArray, Spec(name='G',         shape='C+(r, n, r)')],
            Annotated[NDArray, Spec(name='tt_mask_i', tags='bool', shape='C+(r,)')],
            Annotated[NDArray, Spec(name='row1',      tags='bool', shape='C+(rn,)')],
            Annotated[NDArray, Spec(name='col1',      tags='bool', shape='C+(r,)')],
        ],  # one mode, rn = r n; the last two are the pad-safe content masks
) -> Tuple[
    Annotated[NDArray, Spec(name='Y_next', shape='C+(r, r)')],
    Tuple[
        Annotated[NDArray, Spec(name='new_G', shape='C+(r, n, r)')],
        Annotated[NDArray, Spec(name='ss',    shape='C+(r,)')],
    ],
]:
    """Pad-safe twin of :py:func:`_ut3svd_shared_step`: the bond-rounding SVD goes
    through :py:func:`~t3toolbox.backend.base.linalg.pad_safe_svd`. Closure-free scan body; masks ride
    the scan ``xs`` as HOST arrays."""
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    Y = carry  # (r, r)
    G, tt_mask_i, row1, col1 = x
    stack_shape = carry.shape[:-2]
    r = carry.shape[-1]
    n = G.shape[-2]                                    # before the einsum below rebinds G

    G = xnp.einsum('...ij,...jak->...iak', Y, G)
    M = G.reshape(stack_shape + (r * n, r))
    U, ss, Vt = linalg.pad_safe_svd(M, row1, col1)       # thin: exactly r columns (r <= r*n)
    U = U * tt_mask_i.reshape(stack_shape + (1, -1))
    ss = ss * tt_mask_i
    Vt = Vt * tt_mask_i.reshape(stack_shape + (-1, 1))

    new_G = U.reshape(stack_shape + (r, n, r))
    Y_next = xnp.einsum('...i,...ij->...ij', ss, Vt)
    return Y_next, (new_G, ss)


def _ut3svd_shared_supercores(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='tied, orthogonal(tt[0]) if skip_orthogonalization')
        ],  # assumed masked; tied and orthogonal on the real slots
        rank_truncation_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mcn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mcr')],
        ],  # prefix cap masks; equal within groups (validated upstream)
        groups:                  Tuple[Tuple[int, ...], ...],  # static; canonical partition with >= 1 real group
        skip_orthogonalization:  bool = False,                 # the cores are not orthogonalized first

        content: Optional[
            Tuple[
                Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
            ]
        ] = None,  # of the INPUT. Given -> every kept-basis SVD (pre-orthogonalization + all four phases) is PAD-SAFE
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
    ],  # at the INPUT padded widths
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],  # group modes: the group spectrum s_g
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],  # at a leg: in the first slots, by size
]:
    """The grouped (SF-T3) uniform T3-SVD sweep -- the two-phase rounding of ragged ``_t3svd_shared``
    on supercores (Molozhavenko & Rakhuba 2026, Algorithm 1): (1) a TT-bond rounding scan with the
    Tucker steps deliberately SKIPPED (skipping is what keeps the tied factors tied -- a per-mode
    rotation would untie them); (2) one lossless polymorphic right sweep collects every mode's center
    of the SAME TT-rounded tensor; (3) all Tucker truncations at once -- each group truncates ONE SVD
    of its statically-gathered concatenation ``[W2_i1 | ... | W2_ik]`` (zero-padded columns contribute
    zero singular values, so the fixed padded widths are harmless), applying the rotation to the shared
    factor once per group; (4) a lossless left re-orthogonalization restores the left-orthogonal output
    contract. The boundary legs are taken as they are, their slots and gaps included. Operates at the input padded
    ``(n, r)``: masks multiply, nothing is sliced -- :py:func:`ut3svd` builds the masks (same conventions as
    :py:func:`_ut3svd_supercores`).
    """
    use_jax = tree_contains_jax(cores)
    xnp, _, xscan = get_backend(True, use_jax)

    frame_supercore, tt_supercore = cores
    frame_masks, tt_masks = rank_truncation_masks

    d = frame_supercore.shape[0]
    stack_shape = frame_supercore.shape[1:-2]
    n, N = frame_supercore.shape[-2:]
    r = tt_supercore.shape[-1]

    # tied to rounding is tied: made exact BEFORE the factors are orthogonalized, as the ragged sweep says why
    ref_index = np.arange(d)
    for group in groups:
        for jj in group:
            ref_index[jj] = group[0]
    frame_supercore = frame_supercore[ref_index]

    # -- pad-safe content recurrences, phase by phase --
    ph = None
    if content is not None:
        shape_c, tkm_c, ttm_c = content
        stack_c = tkm_c.shape[1:-1]
        bonds = lambda ranks_: ut3_orthogonalization._rebased_bond_masks(ttm_c, ranks_, r)   # prefixes, but for the legs' own
        shape_col = np.asarray(shape_c).reshape((d,) + (1,) * len(stack_c))
        n0 = tkm_c.sum(axis=-1)
        rr = list(ttm_c.sum(axis=-1))
        mnp = mask_numpy(tkm_c, ttm_c, frame_masks, tt_masks)
        if not skip_orthogonalization:
            n0 = mnp.minimum(n0, shape_col)                             # after down-orth
            for ii in range(d - 1, 0, -1):                             # after right-orth
                rr[ii] = mnp.minimum(rr[ii], n0[ii] * rr[ii + 1])
        n0m = prefix_mask(n0, n)
        cap_r = tt_masks.sum(axis=-1)
        rin = list(rr)                                                 # phase 1: capped bond rounding
        for ii in range(d - 1):
            rin[ii + 1] = mnp.minimum(mnp.minimum(rin[ii + 1], rin[ii] * n0[ii]), cap_r[ii + 1])
        rrm, rinm = bonds(mnp.stack(rr)), bonds(mnp.stack(rin))
        row1 = []; col1 = []
        for ii in range(d):
            k2 = rinm[ii][..., :, None] & n0m[ii][..., None, :]
            row1.append(k2.reshape(k2.shape[:-2] + (-1,)))
            col1.append(rrm[ii + 1])
        r2 = list(rin)                                                 # phase 2: lossless right sweep
        for ii in range(d - 1, 0, -1):
            r2[ii] = mnp.minimum(rin[ii], n0[ii] * r2[ii + 1])
        cap_n = frame_masks.sum(axis=-1)
        n3 = [None] * d                                                # phase 3: group truncations
        for group in groups:
            cols_g = sum(r2[ii] * r2[ii + 1] for ii in group)
            n_g = mnp.minimum(mnp.minimum(n0[group[0]], cols_g), cap_n[group[0]])
            for ii in group:
                n3[ii] = n_g
        r4 = list(r2)                                                  # phase 4: lossless left sweep
        for ii in range(d - 1):
            r4[ii + 1] = mnp.minimum(r4[ii + 1], r4[ii] * n3[ii])
        ph = dict(n0=n0, n0m=n0m, rr=mnp.stack(rr), rinm=rinm, r2=mnp.stack(r2), r2m=bonds(mnp.stack(r2)),
                  n3=mnp.stack(n3), r4=mnp.stack(r4),
                  row1=mnp.stack(row1), col1=mnp.stack(col1), shape_col=shape_col)

    if not skip_orthogonalization:
        if ph is None:
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore)
            tt_supercore = orth.tt_right_orthogonalize(tt_supercore)
        else:
            frame_supercore, tt_supercore = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
                frame_supercore, tt_supercore,
                row_mask=prefix_mask(ph['shape_col'], N), col_mask=tkm_c,
                out_mask=prefix_mask(ph['n0'], min(n, N)))
            n0m_now = prefix_mask(ph['n0'], tt_supercore.shape[-2])
            tt_supercore = orth.tt_right_orthogonalize(
                tt_supercore,
                pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                    ttm_c[::-1], n0m_now[::-1], ph['rr'][::-1]))

    # keep everything the same shape, for consistency with masks
    n2 = frame_supercore.shape[-2]
    frame_supercore = xnp.concatenate(
        [frame_supercore, xnp.zeros((d,) + stack_shape + (n - n2, N), dtype=frame_supercore.dtype)], axis=-2)
    tt_supercore = xnp.concatenate(
        [tt_supercore, xnp.zeros((d,) + stack_shape + (r, n - n2, r), dtype=tt_supercore.dtype)], axis=-2)

    # boundary spectrum of the right-orthogonalized tensor's first core (as the ragged sweep reports)
    _, ss_tt00, _ = xnp.linalg.svd(tt_supercore[0].reshape(stack_shape + (r, n * r)), full_matrices=False)
    ss_tt0 = xnp.concatenate([ss_tt00, xnp.zeros(stack_shape + (r - ss_tt00.shape[-1],), dtype=tt_supercore.dtype)], axis=-1)
    ss_tt0 = ss_tt0 * tt_masks[0]

    # ---- phase 1: TT-bond rounding scan (Tucker steps deliberately skipped) ----
    Y0 = xnp.eye(r, dtype=tt_supercore.dtype)
    if stack_shape:
        Y0 = xnp.tensordot(xnp.ones(stack_shape, dtype=tt_supercore.dtype), Y0, axes=[(), ()])
    if ph is None:
        Yf, (rounded_tt, ss_tt_scan) = xscan(_ut3svd_shared_step, Y0, (tt_supercore, tt_masks[1:]))
    else:
        Yf, (rounded_tt, ss_tt_scan) = xscan(
            _ut3svd_shared_step_pad_safe, Y0,
            (tt_supercore, tt_masks[1:], ph['row1'], ph['col1']))
    G_last = xnp.einsum('d...iaj,...jk->d...iak', rounded_tt[-1:], Yf)
    rounded_tt = xnp.concatenate([rounded_tt[:-1], G_last], axis=0)

    # ---- phase 2: collect every mode's center of the TT-rounded tensor (lossless) ----
    if ph is None:
        right_tt, HH = orth.tt_right_orthogonalize(rounded_tt, return_coordinate_cores=True)
    else:
        right_tt, HH = orth.tt_right_orthogonalize(
            rounded_tt, return_coordinate_cores=True,
            pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                ph['rinm'][::-1], ph['n0m'][::-1], ph['r2'][::-1]))

    # ---- phase 3: all Tucker truncations at once, per group (static gathers, no segment sums) ----
    new_tucker_modes = [None] * d
    new_tt_modes = [None] * d
    ss_tucker_modes = [None] * d
    for group in groups:
        mats = [HH[ii].swapaxes(-3, -2).reshape(stack_shape + (n, r * r)) for ii in group]
        M = xnp.concatenate(mats, axis=-1)      # the group concatenation [W2_i1 | ... | W2_ik]
        if ph is None:
            Y, ss, _ = xnp.linalg.svd(M, full_matrices=False)
        else:
            col_blocks = []
            for ii in group:                     # per-mode kron of the phase-2 bond masks
                k2 = ph['r2m'][ii][..., :, None] & ph['r2m'][ii + 1][..., None, :]
                col_blocks.append(k2.reshape(k2.shape[:-2] + (-1,)))
            Y, ss, _ = linalg.pad_safe_svd(
                M, ph['n0m'][group[0]], mask_numpy(col_blocks).concatenate(col_blocks, axis=-1))
        q = ss.shape[-1]
        Y = xnp.concatenate([Y, xnp.zeros(stack_shape + (n, n - q), dtype=tt_supercore.dtype)], axis=-1)
        ss = xnp.concatenate([ss, xnp.zeros(stack_shape + (n - q,), dtype=tt_supercore.dtype)], axis=-1)
        group_mask = frame_masks[group[0]]      # the cap mask; equal at every group mode (validated)
        Y = Y * group_mask.reshape(stack_shape + (1, -1))
        ss = ss * group_mask
        B_shared = xnp.einsum('...ux,...uo->...xo', Y, frame_supercore[group[0]])
        for ii in group:
            new_tucker_modes[ii] = B_shared     # ONE shared factor content at every group mode
            new_tt_modes[ii] = xnp.einsum('...aub,...ux->...axb', right_tt[ii], Y)
            ss_tucker_modes[ii] = ss            # the group spectrum s_g, reported at every group mode
    new_frame_cores = xnp.stack(new_tucker_modes, axis=0)
    new_tt_cores = xnp.stack(new_tt_modes, axis=0)
    frame_singular_values = xnp.stack(ss_tucker_modes, axis=0)

    # ---- phase 4: restore the left-orthogonal output contract (lossless) ----
    if ph is None:
        new_tt_cores = orth.tt_left_orthogonalize(new_tt_cores)
    else:
        new_tt_cores = orth.tt_left_orthogonalize(
            new_tt_cores,
            pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                ph['r2m'], prefix_mask(ph['n3'], n), ph['r4']))

    # boundary norm at the right edge (of the FINAL tensor), as the ragged sweep reports it
    _, ss_last0, _ = xnp.linalg.svd(new_tt_cores[-1].reshape(stack_shape + (r * n, r)), full_matrices=False)
    ss_last = ss_last0 * tt_masks[-1]

    tt_singular_values = xnp.concatenate(
        [ss_tt0.reshape((1,) + stack_shape + (r,)),
         ss_tt_scan[:-1],
         ss_last.reshape((1,) + stack_shape + (r,))], axis=0)
    return (new_frame_cores, new_tt_cores), frame_singular_values, tt_singular_values


def ut3_continuation_ranks(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='tied if sharing')
        ],  # no stack: a limitation
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+(r,)', value='mr')],
        ],

        tau:          float = 10.0,             # as compute_continuation_ranks
        n_chunk:      int = 1,
        kappa_guard:  float = 1e12,
        max_grow:     Optional[int] = None,
        rtol:         Optional[float] = None,   # go on from the numerical rank at this tolerance, relative or
        atol:         Optional[float] = None,   #   absolute: the discarded tail of a spectrum has a smaller norm

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(value='(m[0],...,m[d-1])')],  # the new Tucker ranks
    Annotated[Tuple[int, ...], Spec(value='(q[0],...,q[d])')],    # the new TT ranks
]:
    """The ranks to go on with in a rank continuation, from the spectra of this T3: :py:func:`~t3toolbox.backend.algebra.ranks.compute_continuation_ranks` of its
    T3-SVD, whose padded spectra are read through the masks here. A decision on the host, so the masks must have values. New ranks above the padded widths are
    given as they are: the caller widens.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
    >>> from t3toolbox.backend.algebra.ut3_svd import ut3_continuation_ranks
    >>> i, j, k = np.ogrid[1:7, 1:7, 1:7]
    >>> X = t3.TuckerTensorTrain.t3svd_dense(1.0 / (i + 2 * j + 4 * k), max_tucker_ranks=2, max_tt_ranks=2)[0]
    >>> print(X.continuation_ranks(tau=1.5), ut3_continuation_ranks(*t3_to_ut3(X.data), tau=1.5))
    ((2, 3, 3), (1, 2, 3, 1)) ((2, 3, 3), (1, 2, 3, 1))
    """
    match_types(ut3_continuation_ranks, locals())
    masks, cores = host_masks(masks, 'ut3_continuation_ranks'), tree_to_numpy(tuple(cores))

    def spectra(max_tucker_ranks=None, max_tt_ranks=None):
        _, (tucker_mask, tt_mask), ss_tucker, ss_tt = ut3svd(cores, shape, masks, max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks, sharing=sharing)
        return tuple(tuple(np.asarray(s)[np.asarray(m)] for s, m in zip(ss, mask)) for ss, mask in ((ss_tucker, tucker_mask), (ss_tt, tt_mask)))

    def kept(s):                                                 # the least rank whose discarded tail is within the tolerance, at least 1
        tails = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1])           # tails[k] = ||s[k:]||
        return max(1, int(np.sum(tails >= max(atol or 0.0, (rtol or 0.0) * tails[0])))) if s.size and tails[0] > 0 else min(1, s.size)

    ss_tucker, ss_tt = spectra()
    if rtol is not None or atol is not None:
        ss_tucker, ss_tt = spectra([kept(s) for s in ss_tucker], [None] + [kept(s) for s in ss_tt[1:-1]] + [None])
    return ranks.compute_continuation_ranks(shape, ss_tucker, ss_tt, tau=tau, n_chunk=n_chunk, kappa_guard=kappa_guard, max_grow=max_grow, sharing=sharing)
