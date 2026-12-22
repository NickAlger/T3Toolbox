# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform T3-SVD: minimal-rank reduction of ut3 data with prefix-mask output.

``ut3svd`` / ``ut3svd_supercores`` / ``ut3_rank_adjustment_sweep`` -- SVD-based so the output
masks are a deterministic prefix (``docs/contributor/uniform_svd_prefix_orthogonalization.md``).
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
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
    'ut3svd_supercores',
    'ut3_rank_adjustment_sweep',
]


def _cap_ranks(
        current:  Annotated[NDArray, Spec(tags='HOST int', shape='(length,)+C')],
        spec:     Union[None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='length')]],
        length:   int,
) -> Annotated[NDArray, Spec(tags='HOST int', shape='(length,)+C')]:
    """Cap current real ranks by a max-rank spec (None = no cap; per-position None entries allowed).

    np (host): ranks are mask (structure) metadata, computed on the host (a jax rank under jit is a
    tracer -> shape-extraction / mask leaks). See docs/contributor/uniform_pytree_composition.md.
    """
    if spec is None:
        return current
    spec = ranks.normalize_max_ranks(spec, length)  # tuple, entries int|array|None
    capped = [current[i] if spec[i] is None else np.minimum(current[i], spec[i]) for i in range(length)]
    return np.stack(capped)


def _leg_size(
        end_mask: Annotated[NDArray, Spec(tags='HOST bool', shape='C+(r,)')],  # one boundary row of a tt_edge_mask
) -> int:  # its most real slots over the stack
    return int(np.asarray(end_mask).sum(axis=-1).max(initial=0))


def _close_or_compact_ends(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]],
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if data, prefix masks if data')
]:  # the same open tensor; a closed leg squashed to slot 0, an open leg's real slots moved to a prefix
    """The boundary legs in the form the sweeps take: a closed leg is contracted into its end core
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`); an open leg keeps its real slots,
    in order, moved to the front of the padded leg (the sweeps read the end masks as prefixes)."""
    data = ut3_operations.ut3_squash_tails(data, left_boundary, right_boundary)
    tk, tt, shape, (tkm, ttm) = data
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    r = tt.shape[-1]
    new_ttm = np.array(ttm)
    for side, b, end in (('left', left_boundary, 0), ('right', right_boundary, -1)):
        if b is not None or np.array_equal(ttm[end], prefix_mask(ttm[end].sum(axis=-1), r)):
            continue
        E_Ckr = ut3_masking.ut3_end_slots(ttm[end], side)
        k = E_Ckr.shape[-2]
        P_Cjr = np.concatenate([E_Ckr, np.zeros(E_Ckr.shape[:-2] + (r - k, r))], axis=-2).astype(tt.dtype)
        if side == 'left':
            G0_Cjib = contractions.contract('Cjs,Csib->Cjib', P_Cjr, tt[0])
            tt = xnp.concatenate([G0_Cjib[None], tt[1:]], axis=0)
        else:
            Gf_Caij = contractions.contract('Cais,Cjs->Caij', tt[-1], P_Cjr)
            tt = xnp.concatenate([tt[:-1], Gf_Caij[None]], axis=0)
        new_ttm[end] = prefix_mask(np.full(ttm[end].shape[:-1], k), r)
    return tk, tt, shape, (tkm, new_ttm)


def ut3svd(
        data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')
        ],

        max_tucker_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d')]
        ] = None,  # one cap, one per mode, or one per mode and stack element, (d,)+C
        max_tt_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d+1')]
        ] = None,  # one cap, one per bond, or one per bond and stack element, (d+1,)+C

        assume_orthogonal:  bool = False,                                         # data is not orthogonalized first
        sharing:            Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
                ],
                Spec(name='masks')
            ],
        ],
        Spec(properties='orthogonal(tt[d-1]), tied if sharing, squashed if data, prefix masks')
    ],  # at the raw sweep's ranks: not necessarily minimal under truncation
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(m,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(q,)', real='(mq[i],)')],
]:
    """Mask-truncated T3-SVD of a uniform Tucker tensor train -- the basic algorithm, matching ragged
    ``t3svd`` on real parts. Always **left-orthogonal**; under truncation **not** necessarily minimal.

    Truncation is by **max rank only** (no rtol/atol -- those would make data-dependent shapes): a single
    left-to-right sweep, shrinking the padded supercore to the raw-sweep content ranks
    (`compute_raw_sweep_ranks`). It does **not** re-tune to minimal ranks -- use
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

    Boundary legs as in the ragged ``t3svd`` (:doc:`/boundary_legs`): a closed leg is contracted into its end
    core first, so the result has one real slot there; an open leg (``None``) is kept as an outer leg and
    never truncated (a cap on it is ignored), its real slots moved to a prefix of the padded leg, in order.
    With ``assume_orthogonal=True`` a closed right leg wider than one slot raises ``ValueError``: closing it
    would void the right-orthogonality of the last core.
    """
    match_types(ut3svd, locals())
    if assume_orthogonal and data[0].shape[0] > 1:
        tt_operations.tt_require_open_or_size_one(right_boundary, _leg_size(data[3][1][-1]), 'right',
                                                  'ut3svd(assume_orthogonal=True)')
    data = _close_or_compact_ends(data, left_boundary, right_boundary)
    masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(data)   # guards: masks must be host
    shape = data[2]                                                     # static int tuple
    tucker_mask, tt_mask = data[3]                                      # HOST bool rank masks

    d = masked_tucker.shape[0]
    n, r = masked_tucker.shape[-2], masked_tt.shape[-1]

    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups
        # trivial partition -> the literal unshared sweep below (bit-identical)

    # All rank/mask computation is np (host) -- masks are static structure (a jax rank/mask is a tracer
    # under jit); only the SVD sweep below touches the supercores via xnp. See docs/contributor/uniform_pytree_composition.md.
    capped_tucker = _cap_ranks(tucker_mask.sum(axis=-1), max_tucker_ranks, d)
    capped_tt = _cap_ranks(tt_mask.sum(axis=-1), max_tt_ranks, d + 1)
    capped_tt[0], capped_tt[-1] = tt_mask[0].sum(axis=-1), tt_mask[-1].sum(axis=-1)   # end legs: never capped
    boundaries = dict(left_boundary=left_boundary, right_boundary=right_boundary)

    cap_masks = ut3_masking.ut3_make_masks(capped_tucker, capped_tt, n, r)
    if groups is None:
        (out_tucker, out_tt), ss_tucker, ss_tt = ut3svd_supercores(
            (masked_tucker, masked_tt), cap_masks, squash_tails_first=False,
            skip_orthogonalization=assume_orthogonal, content=(shape, tucker_mask, tt_mask))
        raw_tucker, raw_tt = ranks.compute_raw_sweep_ranks(
            shape, tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1), capped_tucker, capped_tt,
            assume_orthogonal=assume_orthogonal, **boundaries)
    else:
        (out_tucker, out_tt), ss_tucker, ss_tt = _ut3svd_shared_supercores(
            (masked_tucker, masked_tt), cap_masks, groups, skip_orthogonalization=assume_orthogonal,
            content=(shape, tucker_mask, tt_mask))
        # the grouped recurrence also validates within-group equality of the input ranks AND the caps
        raw_tucker, raw_tt = ranks.compute_raw_sweep_ranks(
            shape, tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1), capped_tucker, capped_tt,
            sharing=sharing, assume_orthogonal=assume_orthogonal, **boundaries)

    # Shrink the (left-orthogonal) result to the raw-sweep content ranks -- the actual ranks the SVDs
    # kept (= what the masks would be once the loose padding is removed; possibly non-minimal).
    n2 = int(np.max(raw_tucker))
    r2 = int(np.max(raw_tt))
    out_tucker = out_tucker[..., :n2, :]
    out_tt = out_tt[..., :r2, :n2, :r2]
    raw_masks = ut3_masking.ut3_make_masks(raw_tucker, raw_tt, n, r)
    new_masks = (raw_masks[0][..., :n2], raw_masks[1][..., :r2])
    ss_tucker, ss_tt = ss_tucker[..., :n2], ss_tt[..., :r2]
    if groups is not None:
        # trim the reported spectra to the FINAL ranks (the ragged two-phase trims its phase-1 bond
        # spectra to the final bond dims; masking is the uniform trim)
        ss_tucker = ss_tucker * new_masks[0]
        ss_tt = ss_tt * new_masks[1]
    return (out_tucker, out_tt, shape, new_masks), ss_tucker, ss_tt


def ut3_rank_adjustment_sweep(
        data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='tied if sharing')
        ],
        direction:  Literal['right_to_left', 'left_to_right'] = 'right_to_left',
        sharing:    Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='tied if sharing, squashed if data, prefix masks')
]:  # at the ranks one sweep reaches: the minimal ones if the input is orthogonal in the opposite direction
    """A single lossless directional sweep that drops structurally-redundant ranks -- the uniform analog
    of ragged ``rank_adjustment_sweep`` (the minimization step; :py:func:`ut3svd` does not minimize).

    ``'right_to_left'`` returns a **right-orthogonal** result; ``'left_to_right'`` a **left-orthogonal**
    one. It is lossless on any input, and reaches the minimal ranks if the input is already orthogonal in the
    opposite direction -- a :py:func:`ut3svd` result is left-orthogonal, so ``'right_to_left'`` minimizes it.
    On another input it is a partial reduction, to the ranks the ragged sweep gives; compose both directions
    for a minimal result in a chosen gauge.

    With ``sharing``, the reduction is the grouped one (SHARED minimal ranks -- the group ceiling, so a
    shared rank exceeding a single mode's local ceiling is kept, where the per-mode reduction would clip
    it and untie the group) and the sweep is the grouped two-phase (tied factors stay tied, one array's
    worth of content at every group mode). The partition is remapped through the mode reversal.

    Boundary legs as in :py:func:`ut3svd`: a closed leg is contracted into its end core first; an open one is
    kept, its real slots moved to a prefix, and bounds the minimal ranks next to it (:doc:`/boundary_legs`).
    Closing a leg wider than one slot at the end the input is orthogonal at voids that orthogonality, so the
    result may then not be minimal.
    """
    match_types(ut3_rank_adjustment_sweep, locals())
    data = _close_or_compact_ends(data, left_boundary, right_boundary)
    if np.any(np.moveaxis(data[3][0].sum(axis=-1), 0, -1) > np.asarray(data[2])):   # n_i > N_i, which the TT steps cannot see
        data = ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores(data)
    if direction == 'right_to_left':
        rev_sharing = None if sharing is None else tuple(reversed(tuple(sharing)))
        return ut3_operations.ut3_reverse(
            _reduce_left_to_right(ut3_operations.ut3_reverse(data), sharing=rev_sharing,
                                  left_boundary=right_boundary, right_boundary=left_boundary))
    elif direction == 'left_to_right':
        return _reduce_left_to_right(data, sharing=sharing,
                                     left_boundary=left_boundary, right_boundary=right_boundary)
    raise ValueError("direction must be 'left_to_right' or 'right_to_left'; got %r" % (direction,))


def _reduce_left_to_right(
        data: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='tied if sharing')
        ],  # closed legs squashed, open legs a prefix
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode, static

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(a,) | C+(a,)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(b,) | C+(b,)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='tied if sharing, squashed if data, prefix masks')
]:  # at the ranks of the left-to-right pass
    """Single left-to-right pass with no orthogonalization first and no caps, lossless on any input; the padded
    supercores and masks shrink to the ranks it reaches (with ``sharing``: those of the grouped two-phase sweep).
    Only whether a boundary argument is ``None`` is read."""
    masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(data)   # guards: masks must be host
    shape = data[2]                                                     # static int tuple
    tucker_mask, tt_mask = data[3]                                      # HOST bool rank masks
    n, r = masked_tucker.shape[-2], masked_tt.shape[-1]

    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups

    # ranks/masks on the host (np). See docs/contributor/uniform_pytree_composition.md.
    n_in, r_in = tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1)
    new_tucker, new_tt = ranks.compute_raw_sweep_ranks(shape, n_in, r_in, n_in, r_in, sharing=sharing,
                                                       left_boundary=left_boundary, right_boundary=right_boundary,
                                                       assume_orthogonal=True)
    no_caps = ut3_masking.ut3_make_masks(n_in, r_in, n, r)
    if groups is None:
        (out_tucker, out_tt), _, _ = ut3svd_supercores(
            (masked_tucker, masked_tt), no_caps, squash_tails_first=False, skip_orthogonalization=True,
            content=(shape, tucker_mask, tt_mask))
    else:
        (out_tucker, out_tt), _, _ = _ut3svd_shared_supercores(
            (masked_tucker, masked_tt), no_caps, groups, skip_orthogonalization=True,
            content=(shape, tucker_mask, tt_mask))

    n2 = int(np.max(new_tucker))
    r2 = int(np.max(new_tt))
    out_tucker = out_tucker[..., :n2, :]
    out_tt = out_tt[..., :r2, :n2, :r2]
    new_masks = ut3_masking.ut3_make_masks(new_tucker, new_tt, n2, r2)
    return (out_tucker, out_tt, shape, new_masks)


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
    '''One mode of the uniform T3-SVD sweep of :py:func:`ut3svd_supercores`. Closure-free scan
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
    U = xnp.concatenate([U, xnp.zeros(stack_shape + (r * r, n - nb))], axis=-1)
    ss_frame = xnp.concatenate([ss_frame, xnp.zeros(stack_shape + (n - nb,))], axis=-1)
    Vt = xnp.concatenate([Vt, xnp.zeros(stack_shape + (n - nb, n))], axis=-2)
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
    U = xnp.concatenate([U, xnp.zeros(stack_shape + (r * r, n - nb))], axis=-1)
    ss_frame = xnp.concatenate([ss_frame, xnp.zeros(stack_shape + (n - nb,))], axis=-1)
    Vt = xnp.concatenate([Vt, xnp.zeros(stack_shape + (n - nb, n))], axis=-2)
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
        tkm:      Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],  # input content masks
        ttm_sq:   Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],  # input content masks, the
                                                                                                  #   boundaries POST-SQUASH
        cap_tkm:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n,)',   value='mcn')],  # the truncation cap masks
        cap_ttm:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(r,)', value='mcr')],  # the truncation cap masks
        skip_orthogonalization: bool = False,  # the scan starts from the input's own content ranks
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='row1', tags='HOST bool', shape='(d,)+C+(rr,)')],  # rr = r r, the padded widths
        Annotated[NDArray, Spec(name='col1', tags='HOST bool', shape='(d,)+C+(n,)', value='mm')],
        Annotated[NDArray, Spec(name='row2', tags='HOST bool', shape='(d,)+C+(rn,)')],  # rn = r n, the padded widths
        Annotated[NDArray, Spec(name='col2', tags='HOST bool', shape='(d,)+C+(r,)', value='mq[i+1]')],
    ],
    Annotated[NDArray, Spec(name='n0', tags='HOST int', shape='(d,)+C')],    # the content ranks before the scan: of mm, of mq
    Annotated[NDArray, Spec(name='rr', tags='HOST int', shape='(d+1,)+C')],  # the content ranks before the scan
]:
    """Per-step pad-safe masks for the (unshared) ut3svd scan: the raw-sweep rank recurrence
    (:py:func:`~t3toolbox.backend.algebra.ranks.compute_raw_sweep_ranks`), evaluated stepwise on the host.
    Returns stacked (d, ...) arrays (row1, col1, row2, col2) plus the pre-scan content ranks
    (n0, rr) the pre-orthogonalization needs."""
    d = tkm.shape[0]
    n_w = tkm.shape[-1]
    r_w = ttm_sq.shape[-1]
    shape_col = np.asarray(shape).reshape((d,) + (1,) * (tkm.ndim - 2))
    n0 = tkm.sum(axis=-1)
    rr = ttm_sq.sum(axis=-1).copy()
    if not skip_orthogonalization:
        n0 = np.minimum(n0, shape_col)                         # after down-orthogonalization
        for ii in range(d - 1, 0, -1):                         # after right-orthogonalization
            rr[ii] = np.minimum(rr[ii], n0[ii] * rr[ii + 1])
    cap_n = cap_tkm.sum(axis=-1)
    cap_r = cap_ttm.sum(axis=-1)
    rin = rr[0]                                                # evolving capped left bond
    row1 = []; col1 = []; row2 = []; col2 = []
    for ii in range(d):
        lm = prefix_mask(rin, r_w)
        rm = prefix_mask(rr[ii + 1], r_w)
        k2 = lm[..., :, None] & rm[..., None, :]
        row1.append(k2.reshape(k2.shape[:-2] + (-1,)))
        col1.append(prefix_mask(n0[ii], n_w))
        nS = np.minimum(np.minimum(n0[ii], rin * rr[ii + 1]), cap_n[ii])
        k2 = lm[..., :, None] & prefix_mask(nS, n_w)[..., None, :]
        row2.append(k2.reshape(k2.shape[:-2] + (-1,)))
        col2.append(rm)
        rin = np.minimum(np.minimum(rin * nS, rr[ii + 1]), cap_r[ii + 1])
    return ((np.stack(row1), np.stack(col1), np.stack(row2), np.stack(col2)), n0, rr)


def ut3svd_supercores(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            ],
            Spec(properties='orthogonal(tt[0]) if skip_orthogonalization')
        ],  # assumed masked; orthogonal on the real slots
        rank_truncation_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mcn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mcr')],
        ],  # prefix truncation masks
        squash_tails_first:      bool = True,
        skip_orthogonalization:  bool = False,  # the cores are not orthogonalized first

        content: Optional[
            Tuple[
                Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ]
        ] = None,  # of the INPUT. Given -> every kept-basis SVD (pre-orthogonalization + scan) is PAD-SAFE
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
    ],  # at the INPUT padded widths
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:
    """The T3-SVD sweep: orthogonalize, then a left-to-right scan that SVDs each Tucker/TT edge, pads the
    factors back to the padded size, and multiplies by the prefix truncation masks. Operates at the input
    padded ``(n, r)``; :py:func:`ut3svd` builds the masks and shrinks afterward.

    A raw primitive: **zero padding in** -- both supercores must be masked (as :py:func:`ut3svd` does with
    ``ut3_masking.ut3_apply_masks``); nonzero padding changes the result.

    ``skip_orthogonalization=True`` assumes the input is already right-orthogonal (Tucker down-orthogonal,
    TT right-orthogonal -- the gauge the L->R scan needs) and skips the orthogonalization passes. Silently
    wrong if the input is not in that form (not checked). With ``squash_tails_first`` it raises ``ValueError``
    when the right leg (its real slots in ``content``, else in the cap mask) is wider than one slot.
    """
    match_types(ut3svd_supercores, locals())
    use_jax = tree_contains_jax(cores)
    xnp, _, xscan = get_backend(True, use_jax)

    frame_supercore, tt_supercore = cores
    frame_masks, tt_masks = rank_truncation_masks

    if skip_orthogonalization and squash_tails_first and tt_supercore.shape[0] > 1:
        right_mask = tt_masks[-1] if content is None else content[2][-1]
        tt_operations.tt_require_open_or_size_one(
            'ones', _leg_size(right_mask), 'right', 'ut3svd_supercores(skip_orthogonalization=True)',
            open_hint='squash_tails_first=False')
    if squash_tails_first:
        tt_supercore = tt_operations.tt_squash_tails(tt_supercore)

    d = frame_supercore.shape[0]
    stack_shape = frame_supercore.shape[1:-2]
    n, N = frame_supercore.shape[-2:]
    r = tt_supercore.shape[-1]

    step_masks = None
    if content is not None:
        shape_c, tkm_c, ttm_c = content
        stack_c = tkm_c.shape[1:-1]
        one_r = prefix_mask(np.ones((1,) + stack_c, dtype=int), r)     # squash -> boundary rank 1
        ttm_sq = np.concatenate([one_r, ttm_c[1:-1], one_r], axis=0) if squash_tails_first else ttm_c
        step_masks, n0_c, rr_c = _raw_sweep_step_masks(shape_c, tkm_c, ttm_sq, frame_masks, tt_masks,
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
            bond_in = prefix_mask(ttm_sq.sum(axis=-1), r)
            tt_supercore = orth.tt_right_orthogonalize(
                tt_supercore,
                pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                    bond_in[::-1], n0_masks[::-1], rr_c[::-1]))

    # keep everything the same shape, for consistency with masks
    n2 = frame_supercore.shape[-2]
    frame_supercore = xnp.concatenate([frame_supercore, xnp.zeros((d,) + stack_shape + (n - n2, N))], axis=-2)
    tt_supercore = xnp.concatenate([tt_supercore, xnp.zeros((d,) + stack_shape + (r, n - n2, r))], axis=-2)

    _, ss_tt00, _ = xnp.linalg.svd(tt_supercore[0].reshape(stack_shape + (r, n * r)), full_matrices=False)
    ss_tt0 = xnp.concatenate([ss_tt00, xnp.zeros(stack_shape + (r - ss_tt00.shape[-1],))], axis=-1)
    ss_tt0 = ss_tt0 * tt_masks[0]

    Y0 = xnp.eye(r)
    if stack_shape:
        Y0 = xnp.tensordot(xnp.ones(stack_shape), Y0, axes=[(), ()])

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
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mcn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mcr')],
        ],  # prefix cap masks; equal within groups (validated upstream)
        groups:                  Tuple[Tuple[int, ...], ...],  # static; canonical partition with >= 1 real group
        skip_orthogonalization:  bool = False,                 # the cores are not orthogonalized first

        content: Optional[
            Tuple[
                Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ]
        ] = None,  # of the INPUT. Given -> every kept-basis SVD (pre-orthogonalization + all four phases) is PAD-SAFE
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
    ],  # at the INPUT padded widths
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],  # group modes: the group spectrum s_g
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:
    """The grouped (SF-T3) uniform T3-SVD sweep -- the two-phase rounding of ragged ``_t3svd_shared``
    on supercores (Molozhavenko & Rakhuba 2026, Algorithm 1): (1) a TT-bond rounding scan with the
    Tucker steps deliberately SKIPPED (skipping is what keeps the tied factors tied -- a per-mode
    rotation would untie them); (2) one lossless polymorphic right sweep collects every mode's center
    of the SAME TT-rounded tensor; (3) all Tucker truncations at once -- each group truncates ONE SVD
    of its statically-gathered concatenation ``[W2_i1 | ... | W2_ik]`` (zero-padded columns contribute
    zero singular values, so the fixed padded widths are harmless), applying the rotation to the shared
    factor once per group; (4) a lossless left re-orthogonalization restores the left-orthogonal output
    contract. The boundary legs are taken as they are: a caller closes them first (:py:func:`ut3svd` does), and an
    end mask must be a prefix. Operates at the input padded ``(n, r)``: masks multiply, nothing is sliced --
    :py:func:`ut3svd` builds the masks and shrinks afterward (same conventions as
    :py:func:`ut3svd_supercores`).
    """
    use_jax = tree_contains_jax(cores)
    xnp, _, xscan = get_backend(True, use_jax)

    frame_supercore, tt_supercore = cores
    frame_masks, tt_masks = rank_truncation_masks
    require_concrete_masks(frame_masks, tt_masks)  # masks (constant operands) are host

    d = frame_supercore.shape[0]
    stack_shape = frame_supercore.shape[1:-2]
    n, N = frame_supercore.shape[-2:]
    r = tt_supercore.shape[-1]

    # -- pad-safe content recurrences (HOST), phase by phase --
    ph = None
    if content is not None:
        shape_c, tkm_c, ttm_c = content
        stack_c = tkm_c.shape[1:-1]
        ttm_sq = ttm_c                                                 # the ends as given (prefix masks)
        shape_col = np.asarray(shape_c).reshape((d,) + (1,) * len(stack_c))
        n0 = tkm_c.sum(axis=-1)
        rr = ttm_sq.sum(axis=-1).copy()
        if not skip_orthogonalization:
            n0 = np.minimum(n0, shape_col)                             # after down-orth
            for ii in range(d - 1, 0, -1):                             # after right-orth
                rr[ii] = np.minimum(rr[ii], n0[ii] * rr[ii + 1])
        n0m = prefix_mask(n0, n)
        cap_r = tt_masks.sum(axis=-1)
        rin = list(rr)                                                 # phase 1: capped bond rounding
        for ii in range(d - 1):
            rin[ii + 1] = np.minimum(np.minimum(rin[ii + 1], rin[ii] * n0[ii]), cap_r[ii + 1])
        row1 = []; col1 = []
        for ii in range(d):
            k2 = prefix_mask(rin[ii], r)[..., :, None] & n0m[ii][..., None, :]
            row1.append(k2.reshape(k2.shape[:-2] + (-1,)))
            col1.append(prefix_mask(rr[ii + 1], r))
        r2 = list(rin)                                                 # phase 2: lossless right sweep
        for ii in range(d - 1, 0, -1):
            r2[ii] = np.minimum(rin[ii], n0[ii] * r2[ii + 1])
        cap_n = frame_masks.sum(axis=-1)
        n3 = [None] * d                                                # phase 3: group truncations
        for group in groups:
            cols_g = sum(r2[ii] * r2[ii + 1] for ii in group)
            n_g = np.minimum(np.minimum(n0[group[0]], cols_g), cap_n[group[0]])
            for ii in group:
                n3[ii] = n_g
        r4 = list(r2)                                                  # phase 4: lossless left sweep
        for ii in range(d - 1):
            r4[ii + 1] = np.minimum(r4[ii + 1], r4[ii] * n3[ii])
        ph = dict(n0=n0, n0m=n0m, rr=rr, rin=np.stack(rin), r2=np.stack(r2),
                  n3=np.stack(n3), r4=np.stack(r4),
                  row1=np.stack(row1), col1=np.stack(col1), ttm_sq=ttm_sq, shape_col=shape_col)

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
            bond_in = prefix_mask(ph['ttm_sq'].sum(axis=-1), r)
            tt_supercore = orth.tt_right_orthogonalize(
                tt_supercore,
                pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                    bond_in[::-1], n0m_now[::-1], ph['rr'][::-1]))

    # keep everything the same shape, for consistency with masks
    n2 = frame_supercore.shape[-2]
    frame_supercore = xnp.concatenate([frame_supercore, xnp.zeros((d,) + stack_shape + (n - n2, N))], axis=-2)
    tt_supercore = xnp.concatenate([tt_supercore, xnp.zeros((d,) + stack_shape + (r, n - n2, r))], axis=-2)

    # tie insurance (the ragged re-assign, as a static gather): copy the group reference factor to
    # every group mode -- exact on tied input, roundoff repair otherwise
    ref_index = np.arange(d)
    for group in groups:
        for jj in group:
            ref_index[jj] = group[0]
    frame_supercore = frame_supercore[np.asarray(ref_index)]

    # boundary spectrum of the right-orthogonalized tensor's first core (as the ragged sweep reports)
    _, ss_tt00, _ = xnp.linalg.svd(tt_supercore[0].reshape(stack_shape + (r, n * r)), full_matrices=False)
    ss_tt0 = xnp.concatenate([ss_tt00, xnp.zeros(stack_shape + (r - ss_tt00.shape[-1],))], axis=-1)
    ss_tt0 = ss_tt0 * tt_masks[0]

    # ---- phase 1: TT-bond rounding scan (Tucker steps deliberately skipped) ----
    Y0 = xnp.eye(r)
    if stack_shape:
        Y0 = xnp.tensordot(xnp.ones(stack_shape), Y0, axes=[(), ()])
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
        rin_m = prefix_mask(ph['rin'], r)
        right_tt, HH = orth.tt_right_orthogonalize(
            rounded_tt, return_coordinate_cores=True,
            pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
                rin_m[::-1], ph['n0m'][::-1], ph['r2'][::-1]))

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
                k2 = (prefix_mask(ph['r2'][ii], r)[..., :, None]
                      & prefix_mask(ph['r2'][ii + 1], r)[..., None, :])
                col_blocks.append(k2.reshape(k2.shape[:-2] + (-1,)))
            Y, ss, _ = linalg.pad_safe_svd(
                M, ph['n0m'][group[0]], np.concatenate(col_blocks, axis=-1))
        q = ss.shape[-1]
        Y = xnp.concatenate([Y, xnp.zeros(stack_shape + (n, n - q))], axis=-1)
        ss = xnp.concatenate([ss, xnp.zeros(stack_shape + (n - q,))], axis=-1)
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
                prefix_mask(ph['r2'], r), prefix_mask(ph['n3'], n), ph['r4']))

    # boundary norm at the right edge (of the FINAL tensor), as the ragged sweep reports it
    _, ss_last0, _ = xnp.linalg.svd(new_tt_cores[-1].reshape(stack_shape + (r * n, r)), full_matrices=False)
    ss_last = ss_last0 * tt_masks[-1]

    tt_singular_values = xnp.concatenate(
        [ss_tt0.reshape((1,) + stack_shape + (r,)),
         ss_tt_scan[:-1],
         ss_last.reshape((1,) + stack_shape + (r,))], axis=0)
    return (new_frame_cores, new_tt_cores), frame_singular_values, tt_singular_values
