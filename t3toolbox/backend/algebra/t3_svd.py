# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""T3-SVD: minimal-rank reduction / rank truncation of ragged t3 data.

``t3svd`` (the production sweep), ``t3_rank_adjustment_sweep``, and the dense reference
implementations (``dense_tucker_svd``/``dense_ttsvd``/``dense_t3svd``) used for verification.
Design + minimal-rank discussion: the ``docs/t3svd_*`` notes.
"""
import math
import numpy as np
import typing as typ

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.t3_operations as ragged_ops
import t3toolbox.backend.algebra.t3_orthogonalization as ragged_orth
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.backend.algebra.algebra_types import T3, T3_LEFT_BOUNDARY, T3_RIGHT_BOUNDARY

__all__ = [
    't3svd',
    't3_rank_adjustment_sweep',
    't3_share_tucker_factors',
    'dense_tucker_svd',
    'dense_ttsvd',
    'dense_t3svd',
]


def t3svd(
        x:                  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                       #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        max_tt_ranks:       typ.Union[int, typ.Sequence[int], None] = None,           # None | an int | d+1 of them, each an int or None
        max_tucker_ranks:   typ.Union[int, typ.Sequence[int], None] = None,           # None | an int | d of them, each an int or None
        rtol:               float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()
        atol:               float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()
        assume_orthogonal:  bool = False,                                             # x is right-orthogonal: skip orthogonalizing it
        sharing:            typ.Optional[typ.Sequence] = None,                        # None | len=d; a hashable group label per mode

        left_boundary:      typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (tucker_cores, tt_cores), each len=d,
                                                                  #   elm_shapes C+(m[i], N[i]), C+(q[i], m[i], q[i+1]);
                                                                  #   q[0] = 1 at a closed end, else r[0]; q[d] likewise
    typ.Tuple[NDArray, ...],                                      # ss_tucker: len=d, elm_shape=C+(m[i],)
    typ.Tuple[NDArray, ...],                                      # ss_tt:     len=d+1, elm_shape=C+(k[i],); k[i] = q[i] for 0 < i < d
]:
    '''Compute (truncated) T3-SVD of TuckerTensorTrain.

    The implicit T3-SVD: the basic algorithm, analogous to Oseledets' TT-SVD.

    Orthogonalize, then a single left-to-right truncating sweep. The result is **always left-orthogonal**.

    A closed boundary leg (an array or ``'ones'``) is first contracted into its end core, so the result has
    that leg of size 1; an open leg (``None``) is kept as an outer leg of the chain and never truncated, and
    its end of ``ss_tt`` is then the spectrum of that leg. See :doc:`/boundary_legs`.
    It is **not** re-tuned to minimal ranks: a hard rank cap can leave a Tucker rank / bond above its
    structural minimum (non-minimal). To reduce to minimal ranks,
    follow with :py:func:`t3_rank_adjustment_sweep` -- the output is left-orthogonal, so
    ``t3_rank_adjustment_sweep(x, 'right_to_left')`` minimizes it; check with
    ``TuckerTensorTrain.has_minimal_ranks``. See ``docs/t3svd_minimal_ranks.md``.

    ``assume_orthogonal=True`` skips the initial orthogonalization, asserting the input is already
    **right-orthogonal** (Tucker down-orthogonal + TT right-orthogonal -- the form the L->R sweep needs).
    **Not enforced** (verify with ``TuckerTensorTrain.is_right_orthogonal``). A left-orthogonal input must
    be reversed by the caller (a left-orthogonal T3 reversed is right-orthogonal). Closing a right leg wider
    than 1 would void the right-orthogonality of the last core, so that raises ``ValueError``.

    ``sharing`` (SF-T3 grouped truncation): a per-mode tuple of hashable group labels ties the
    Tucker factors within each group -- ONE truncated SVD of the concatenated group centers picks
    one shared basis per group, applied to every group mode (the input's factors must already be
    tied within groups; the frontend checks this in safe mode). ``sharing=None`` and all-singleton
    partitions dispatch to the literal unshared sweep above (bit-identical); any partition with a
    real group runs the two-phase grouped algorithm of :py:func:`_t3svd_shared` for ALL modes
    (Molozhavenko & Rakhuba 2026, Algorithm 1) -- so under truncation, shared and unshared results
    differ even on exactly-shared input; only the lossless case agrees. The returned Tucker
    singular values carry the GROUP spectrum ``s_g`` at every mode of a group: the singular values
    of the concatenated matricization ``[T_(i1) | ... | T_(ik)]`` of the (phase-1 TT-rounded)
    tensor -- equivalently the Jacobian spectrum of the shared factor (see
    :py:class:`~t3toolbox.backend.algebra.sharing.SharedFrameData`). Scale note: ``sum_j s_gj^2 =
    k * ||T||^2``, so at group modes the per-mode norm identity ``||ss_tucker[i]|| = ||T||`` is
    replaced by the ``sqrt(k)``-inflated group version (cancels in condition-number ratios).
    '''
    sharing = None if sharing is None else tuple(sharing)
    s = match_types('t3svd', x=(x, T3), sharing=(sharing, 'None | len=d'),
                    left_boundary=(left_boundary, T3_LEFT_BOUNDARY), right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    num_cores = s['d']
    if assume_orthogonal and num_cores > 1:   # the last core is claimed right-orthogonal, its right leg included
        tt_operations.require_open_or_size_one(
            't3svd', 'right', s['right_open'], s['r'][num_cores],
            'With assume_orthogonal=True the last core is claimed right-orthogonal, and closing the leg contracts a '
            'vector into it, which voids its orthogonality. Keep the leg open (right_boundary=None), or squash first '
            '(squash_tails) and drop the claim of orthogonality.')

    # Accept scalar or per-position max ranks (None entry = no cap at that position).
    max_tucker_ranks = ranks.normalize_max_ranks(max_tucker_ranks, num_cores)
    max_tt_ranks = ranks.normalize_max_ranks(max_tt_ranks, num_cores + 1)

    if sharing is not None:
        groups = sharing_module.validate_sharing(sharing, s['N'])
        if sharing_module.nontrivial_groups(groups):
            return _t3svd_shared(x, groups, max_tt_ranks, max_tucker_ranks, rtol, atol,
                                 assume_orthogonal, left_boundary, right_boundary)
        # all-singleton partition: fall through to the literal unshared sweep (bit-identical)

    # close the closed legs (then of size 1); an open leg stays an outer leg, never truncated below
    x = (x[0], tt_operations.tt_squash_tails(x[1], left_boundary, right_boundary))

    # Orthogonalize (Tucker down-orthogonal, TT right-orthogonal) -- skipped if asserted right-orthogonal
    if not assume_orthogonal:
        x = ragged_orth.t3_down_orthogonalize_tucker_cores(x)
        x = (x[0], orth.tt_right_orthogonalize(x[1]))

    G0 = x[1][0]
    _, ss_first, _ = linalg.right_svd(G0)

    # Single left-to-right truncating sweep (-> left-orthogonal). No minimal-rank re-tuning.
    all_ss_tucker = []
    all_ss_tt = [ss_first]
    for ii in range(num_cores):
        x, ss_tucker = ragged_orth.t3_down_svd_tt_core(  # SVD between TT core and Tucker core
            x, ii, max_rank=max_tucker_ranks[ii], rtol=rtol, atol=atol)
        all_ss_tucker.append(ss_tucker)

        if ii < num_cores-1:
            x, ss_tt = ragged_orth.t3_left_svd_tt_core(   # SVD between ith and (i+1)th TT core
                x, ii, max_rank=max_tt_ranks[ii+1], rtol=rtol, atol=atol)
        else:
            Gf = x[1][-1]
            _, ss_tt, _ = linalg.left_svd(Gf)
        all_ss_tt.append(ss_tt)

    return x, tuple(all_ss_tucker), tuple(all_ss_tt)


def _up_matricization(
        H:  NDArray,  # shape=stack+(rL, n, rR); a TT core
) -> NDArray:         # shape=stack+(n, m); m = rL rR
    '''The up-matricization W2 of a TT core (Tucker leg to rows), stack-aware.'''
    Hn = H.swapaxes(-3, -2)
    return Hn.reshape(Hn.shape[:-2] + (Hn.shape[-2] * Hn.shape[-1],))


def _reversed_groups(
        groups: typ.Tuple[typ.Tuple[int, ...], ...],  # static; canonical partition
        d:      int,                                  # number of modes
) -> typ.Tuple[typ.Tuple[int, ...], ...]:             # static; the partition of the REVERSED mode order
    '''Remap a canonical partition through the mode reversal ``i -> d-1-i`` (re-canonicalized).'''
    remapped = [tuple(sorted(d - 1 - ii for ii in group)) for group in groups]
    return tuple(sorted(remapped, key=lambda group: group[0]))


def _t3svd_shared(
        x:                  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                       #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1]);
                                                                                       #   tied within groups (checked by the frontend)
        groups:             typ.Tuple[typ.Tuple[int, ...], ...],                      # the partition, canonical (validate_sharing)
        max_tt_ranks:       typ.Sequence,                                             # len=d+1; each an int or None
        max_tucker_ranks:   typ.Sequence,                                             # len=d; each an int or None, equal within each group
        rtol:               float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()
        atol:               float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()
        assume_orthogonal:  bool = False,                                             # x is right-orthogonal: skip orthogonalizing it

        left_boundary:      typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (tucker_cores, tt_cores), each len=d,
                                                                  #   elm_shapes C+(m[i], N[i]), C+(q[i], m[i], q[i+1]); one array per group
    typ.Tuple[NDArray, ...],                                      # ss_tucker: len=d, elm_shape=C+(m[i],); a group's modes have its spectrum
    typ.Tuple[NDArray, ...],                                      # ss_tt:     len=d+1, elm_shape=C+(k[i],); k[i] = q[i] for 0 < i < d
]:
    '''The grouped (SF-T3) T3-SVD: the two-phase rounding of Molozhavenko & Rakhuba (2026),
    Algorithm 1, generalized to an arbitrary partition -- TT-round first, then collect every
    mode's center simultaneously, then ALL Tucker truncations at once (HOSVD-style), then
    restore the left-orthogonal output contract. Under truncation this treats singleton modes
    differently than the interlaced unshared sweep (all Tucker steps see the same TT-rounded
    tensor); the two agree exactly in the lossless case.

    Phases:

    1. **TT rounding**: the unshared left-to-right bond sweep with the Tucker steps skipped
       (skipping is what keeps the tied factors tied -- a per-mode rotation would untie them).
       Output left-orthogonal at the TT caps.
    2. **Collect**: one lossless right sweep (``tt_right_orthogonalize(...,
       return_coordinate_cores=True)``) yields every mode's center core ``H_i`` of the SAME
       TT-rounded tensor, simultaneously -- Molozhavenko & Rakhuba's ``NonOrthCores``.
    3. **Tucker steps, simultaneous**: singleton modes truncate the SVD of their center's
       up-matricization ``W2_i``; each group truncates ONE SVD of the concatenation
       ``[W2_{i_1} | ... | W2_{i_k}]``, whose singular values ARE the group spectrum ``s_g``
       (the singular values of the concatenated matricizations of the represented tensor --
       the stacked-skeleton factorization, ``docs/shared_t3_math.tex`` Lemma 1). The rotation
       ``Y_g`` is applied to the shared factor ONCE (the same array assigned to every group
       mode) and to every group core's up leg. Note the tolerance acts on the concatenation,
       whose Frobenius norm is ``sqrt(k) * ||T||``.
    4. **Restore left orthogonality** (lossless ``tt_left_orthogonalize``): the Tucker
       rotations broke the phase-2 gauge. This can shrink bonds that became structurally
       excessive against the reduced Tucker ranks (the same raw-sweep, non-minimal-caveat
       semantics as the unshared ``t3svd``); the reported TT spectra are trimmed to the final
       bond dims (the trimmed tail is the removed structural excess).

    **Rank upper bound** (tolerance-based truncation; the grouped generalization of
    ``docs/contributor/t3svd_verification.md``): every selected group rank satisfies

        n_g'  <=  rank_eps( [X_(i_1) | ... | X_(i_k)] )   of the ORIGINAL input,

    with ``rank_eps`` counted by tail Frobenius energy at threshold
    ``max(rtol * sqrt(k) * ||output||, atol)``, and the TT bounds unchanged. Proof sketch
    (edge monotonicity): every truncation performed at another edge multiplies the group's
    concatenated matricization on the right by block orthogonal-projection factors (the
    factors stay orthonormal on the left), which cannot increase any singular value, hence
    cannot increase any tail energy; and the running norm only decreases during the sweep, so
    ``rtol * sqrt(k) * ||output||`` lower-bounds every per-step threshold. The same argument
    gives the unshared per-edge bounds for the singleton modes and the TT bonds.
    '''
    num_cores = len(x[0])
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)
    nontrivial = sharing_module.nontrivial_groups(groups)

    # structural: tied factors need equal ranks and equal caps within each group
    sharing_module._validate_group_tucker_ranks(x[0], groups)
    for group in nontrivial:
        caps = tuple(max_tucker_ranks[ii] for ii in group)
        if len(set(caps)) > 1:
            raise ValueError(
                'max_tucker_ranks must be equal within a sharing group (one shared rank per '
                'group); group %r has caps %r' % (group, caps))

    x = (x[0], tt_operations.tt_squash_tails(x[1], left_boundary, right_boundary))
    if not assume_orthogonal:
        x = ragged_orth.t3_down_orthogonalize_tucker_cores(x)
        x = (x[0], orth.tt_right_orthogonalize(x[1]))

    # Insurance: make the ties structural (per-mode orthogonalization of bit-identical tied
    # factors is bit-identical, so this is a no-op on exactly-tied input; on input tied only to
    # roundoff it repairs the drift at roundoff level).
    tucker_cores = list(x[0])
    for group in nontrivial:
        for ii in group[1:]:
            tucker_cores[ii] = tucker_cores[group[0]]
    x = (tuple(tucker_cores), x[1])

    # ---- phase 1: TT rounding (bond sweep only; Tucker steps deliberately skipped) ----
    G0 = x[1][0]
    _, ss_first, _ = linalg.right_svd(G0)
    all_ss_tt = [ss_first]
    for ii in range(num_cores - 1):
        x, ss_tt = ragged_orth.t3_left_svd_tt_core(   # SVD between ith and (i+1)th TT core
            x, ii, max_rank=max_tt_ranks[ii + 1], rtol=rtol, atol=atol)
        all_ss_tt.append(ss_tt)

    # ---- phase 2: collect every mode's center of the TT-rounded tensor (lossless) ----
    right_tt_cores, HH = orth.tt_right_orthogonalize(x[1], return_coordinate_cores=True)
    x = (x[0], right_tt_cores)

    # ---- phase 3: all Tucker truncations at once, from the collected centers ----
    new_tucker = list(x[0])
    new_tt = list(x[1])
    all_ss_tucker = [None] * num_cores
    for group in groups:
        if len(group) == 1:
            ii = group[0]
            W2 = _up_matricization(HH[ii])
            Y, ss, _ = linalg.truncated_svd(W2, max_rank=max_tucker_ranks[ii], rtol=rtol, atol=atol)
            new_tucker[ii] = xnp.einsum('...ux,...uo->...xo', Y, new_tucker[ii])
            new_tt[ii] = xnp.einsum('...aub,...ux->...axb', new_tt[ii], Y)
            all_ss_tucker[ii] = ss
        else:
            M = xnp.concatenate([_up_matricization(HH[ii]) for ii in group], axis=-1)
            Y, s_g, _ = linalg.truncated_svd(M, max_rank=max_tucker_ranks[group[0]],
                                             rtol=rtol, atol=atol)
            B_shared = xnp.einsum('...ux,...uo->...xo', Y, new_tucker[group[0]])
            for ii in group:
                new_tucker[ii] = B_shared         # the SAME array object at every group mode
                new_tt[ii] = xnp.einsum('...aub,...ux->...axb', new_tt[ii], Y)
                all_ss_tucker[ii] = s_g
    x = (tuple(new_tucker), tuple(new_tt))

    # ---- phase 4: restore the left-orthogonal output contract (lossless) ----
    x = (x[0], orth.tt_left_orthogonalize(x[1]))

    # boundary norm at the right edge (of the FINAL tensor), as the unshared sweep reports it
    _, ss_last, _ = linalg.left_svd(x[1][-1])
    all_ss_tt.append(ss_last)
    # trim the phase-1 bond spectra to the final bond dims (phase 4 may have removed
    # structural excess created by the Tucker truncations)
    final_bonds = (1,) + tuple(G.shape[-1] for G in x[1][:-1]) + (1,)
    all_ss_tt = [ss[..., :final_bonds[ii]] if ii not in (0, num_cores) else ss
                 for ii, ss in enumerate(all_ss_tt)]

    return x, tuple(all_ss_tucker), tuple(all_ss_tt)


def t3_rank_adjustment_sweep(
        x:               typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                    #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        direction:       str = 'right_to_left',                                    # 'right_to_left' or 'left_to_right'
        sharing:         typ.Optional[typ.Sequence] = None,                        # None | len=d; a hashable group label per mode

        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(m[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(q[i], m[i], q[i+1]); q[0] = 1 at a closed end, else r[0]; q[d] likewise
]:
    '''A single lossless directional sweep that drops structurally-redundant ranks (re-SVD each Tucker
    edge and TT bond with **no cap**). The represented tensor is unchanged.

    ``'right_to_left'`` produces a **right-orthogonal** result; ``'left_to_right'`` a **left-orthogonal**
    one -- in the full sense (Tucker cores orthonormal too) **when the input's Tucker cores are already
    orthonormal**, e.g. any :py:func:`t3svd` result: the sweep re-SVDs the TT cores and their bonds and
    *preserves* Tucker orthonormality (``Q <- V^T Q`` keeps orthonormal rows), it never re-orthonormalizes
    a Tucker core. On a generic input the TT cores come out orthogonal and the Tucker cores stay as they
    were (so ``is_right_orthogonal`` is False and ``t3svd(assume_orthogonal=True)`` would be wrong on it).
    A single sweep reaches the minimal ranks **only if the input is already orthogonal in the
    opposite direction** -- e.g. a :py:func:`t3svd` result is left-orthogonal, so
    ``t3_rank_adjustment_sweep(result, 'right_to_left')`` minimizes it (verify with ``has_minimal_ranks``).
    On a general input it is a partial reduction; compose both directions for guaranteed minimal ranks
    (a Tucker rank above its mode size, ``n_i > N_i``, is reduced by a Tucker down-SVD first -- the one case
    the TT-side steps cannot see).

    ``sharing``: a partition with a real group routes through the grouped lossless reduction
    (:py:func:`_t3svd_shared` with no caps -- the per-mode Tucker step would untie the group).
    The group Tucker rank drops to the STRUCTURAL rank of the concatenated centers,
    ``min(n_g, sum_i rL_i * rR_i)`` -- which may exceed an individual mode's ``rL_i * rR_i``
    (the group ceiling; that is not a reducible redundancy). Direction and orthogonality
    contracts are as above (``'right_to_left'`` is implemented by mode reversal); the same
    compose-both-directions rule gives guaranteed shared-minimal ranks. ``sharing=None`` and
    all-singleton partitions run the literal unshared sweep.

    Boundary legs as in :py:func:`t3svd`: a closed leg is contracted into its end core first, an open
    leg is kept (:doc:`/boundary_legs`).
    '''
    sharing = None if sharing is None else tuple(sharing)
    s = match_types('t3_rank_adjustment_sweep', x=(x, T3), sharing=(sharing, 'None | len=d'),
                    left_boundary=(left_boundary, T3_LEFT_BOUNDARY), right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    num_cores = s['d']
    if direction not in ('left_to_right', 'right_to_left'):
        raise ValueError("t3_rank_adjustment_sweep: direction must be 'left_to_right' or 'right_to_left'; got %r"
                         % (direction,))
    if sharing is not None:
        groups = sharing_module.validate_sharing(sharing, s['N'])
        if sharing_module.nontrivial_groups(groups):
            no_tk = (None,) * num_cores
            no_tt = (None,) * (num_cores + 1)
            if direction == 'left_to_right':
                y, _, _ = _t3svd_shared(x, groups, no_tt, no_tk, None, None,
                                        assume_orthogonal=True,   # no prep, like the unshared sweep
                                        left_boundary=left_boundary, right_boundary=right_boundary)
                return y
            else:
                xr = (tuple(x[0][::-1]), tt_operations.tt_reverse(x[1]))
                yr, _, _ = _t3svd_shared(xr, _reversed_groups(groups, num_cores), no_tt, no_tk,
                                         None, None, assume_orthogonal=True,
                                         left_boundary=right_boundary, right_boundary=left_boundary)
                return (tuple(yr[0][::-1]), tt_operations.tt_reverse(yr[1]))
        # all-singleton partition: fall through to the literal unshared sweep (bit-identical)

    x = (x[0], tt_operations.tt_squash_tails(x[1], left_boundary, right_boundary))
    for ii in range(num_cores):
        if s['n'][ii] > s['N'][ii]:                       # n_i > N_i: only a Tucker down-SVD can reduce it
            x, _ = ragged_orth.t3_down_svd_tucker_core(x, ii)
    if direction == 'right_to_left':
        for ii in range(num_cores - 1, -1, -1):
            x, _ = ragged_orth.t3_down_svd_tt_core(x, ii)        # Tucker: drop n above rL*rR
            if ii > 0:
                x, _ = ragged_orth.t3_right_svd_tt_core(x, ii)   # bond: drop r above n*rR (push left)
    else:
        for ii in range(num_cores):
            x, _ = ragged_orth.t3_down_svd_tt_core(x, ii)        # Tucker
            if ii < num_cores - 1:
                x, _ = ragged_orth.t3_left_svd_tt_core(x, ii)    # bond (push right)
    return x


def t3_share_tucker_factors(
        x:                 typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                      #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        sharing:           typ.Sequence,                                             # len=d; a hashable group label per mode
        max_tt_ranks:      typ.Union[int, typ.Sequence[int], None] = None,           # None | an int | d+1 of them, each an int or None
        max_tucker_ranks:  typ.Union[int, typ.Sequence[int], None] = None,           # None | an int | d of them, each an int or None
        rtol:              float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()
        atol:              float = None,                                             # tail tolerance, as in truncated_svd; requires C = ()

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (tucker_cores, tt_cores), each len=d,
                                                                  #   elm_shapes C+(m[i], N[i]), C+(q[i], m[i], q[i+1]); one array per group
    typ.Tuple[NDArray, ...],                                      # ss_tucker: len=d, elm_shape=C+(m[i],); a group's modes have its spectrum
    typ.Tuple[NDArray, ...],                                      # ss_tt:     len=d+1, elm_shape=C+(k[i],); k[i] = q[i] for 0 < i < d
]:
    '''Quasi-optimal projection of an arbitrary (unshared) T3 onto the shared format.

    The shared initializer (``docs/shared_t3_math.tex``, Algorithm 3, simplified): two steps.

    1. **Exact common-span rewrite**, per group: one SVD of the row-stacked factors
       ``[B_{i_1}; ...; B_{i_k}] = W diag(s) V^T`` gives the common basis (``V^T``'s rows span
       every group factor's rows) and, for free, each factor's exact coefficients in it
       (``B_i = (W_i diag(s)) V^T`` -- the SVD's own row blocks). The shared factor ``V^T`` is
       assigned as ONE array per group and each group core's up leg absorbs its coefficient
       block. This is a LOSSLESS re-representation (no orthogonality assumptions on the
       input); the group rank becomes the structural span ``m = min(sum_i n_i, N_g)``.
    2. The grouped :py:func:`t3svd` at the requested ranks/tolerances does ALL the selection
       (the optimal shared basis lies in the span of the group's factors, so nothing is lost
       to step 1; the large dimension ``N_g`` is touched only in step 1's stacked SVD).

    On an already-shared input this reports exactly the grouped ``t3svd``'s spectra (the
    rewrite changes the representation, not the tensor, and the group spectrum is
    representation-independent), and the result is quasi-optimal with respect to the best
    shared approximation with the constant ``C(d) = sqrt(d) + sqrt(d) sqrt(d-1) + sqrt(d-1)``
    (the composition argument of the grouped rounding). Singleton-only partitions reduce to
    the plain :py:func:`t3svd`. Stack-aware (tolerances require an unstacked input, as
    everywhere). Without any cap or tolerance the result is the lossless common-span rewrite
    at rank ``m`` -- dropping numerically-zero directions requires a tolerance, exactly as in
    the unshared ``t3svd``. Boundary legs as in :py:func:`t3svd` (:doc:`/boundary_legs`).
    '''
    sharing = tuple(sharing)
    s = match_types('t3_share_tucker_factors', x=(x, T3), sharing=(sharing, 'len=d'),
                    left_boundary=(left_boundary, T3_LEFT_BOUNDARY), right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    groups = sharing_module.validate_sharing(sharing, s['N'])
    nontrivial = sharing_module.nontrivial_groups(groups)
    if not nontrivial:
        return t3svd(x, max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks,
                     rtol=rtol, atol=atol, left_boundary=left_boundary, right_boundary=right_boundary)

    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    new_tucker = list(x[0])
    new_tt = list(x[1])
    for group in nontrivial:
        # common row basis of the group's factors + exact per-factor coefficients, one SVD
        B_stack = xnp.concatenate([new_tucker[ii] for ii in group], axis=-2)  # C+(sum n_i, N)
        W_q, s_q, Vt_q = xnp.linalg.svd(B_stack, full_matrices=False)         # basis rows: C+(m, N)
        offsets = np.cumsum([0] + [s['n'][ii] for ii in group])
        for jj, ii in enumerate(group):
            W_block = W_q[..., offsets[jj]:offsets[jj + 1], :]                # C+(n_i, m)
            P_i = xnp.einsum('...ux,...x->...ux', W_block, s_q)               # B_i = P_i @ Vt_q, exact
            new_tucker[ii] = Vt_q                             # the SAME array object at every group mode
            new_tt[ii] = xnp.einsum('...aub,...ux->...axb', new_tt[ii], P_i)

    # step 2: the grouped rounding does ALL the rank/tolerance selection
    return t3svd((tuple(new_tucker), tuple(new_tt)),
                 max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks,
                 rtol=rtol, atol=atol, sharing=sharing,
                 left_boundary=left_boundary, right_boundary=right_boundary)


def dense_tucker_svd(
        T:          common.NDArray,                                      # shape=(N[0],...,N[d-1])
        min_ranks:  typ.Union[typ.Sequence[int], NDArray, None] = None,  # None | len=d | int, uniform, len=d, elm_shape=(); each an int or None
        max_ranks:  typ.Union[typ.Sequence[int], NDArray, None] = None,  # None | len=d | int, uniform, len=d, elm_shape=(); each an int or None
        rtol:       float = None,                                        # tail tolerance, as in truncated_svd
        atol:       float = None,                                        # tail tolerance, as in truncated_svd
) -> typ.Tuple[
    typ.Tuple[
        typ.Tuple[common.NDArray, ...],  # bases: len=d, elm_shape=(m[i], N[i])
        common.NDArray,                  # core:  shape=(m[0],...,m[d-1])
    ],
    typ.Tuple[common.NDArray, ...],      # ss: len=d, elm_shape=(m[i],); of the matricizations
]:
    '''Compute Tucker decomposition and matricization singular values for dense tensor.

    Parameters
    ----------
    T: NDArray
        The dense tensor. shape=(N1, ..., Nd)
    min_ranks: typ.Sequence[int]
        Minimum Tucker ranks for truncation. len=d
    max_ranks: typ.Sequence[int]
        Maximum Tucker ranks for truncation. len=d
    rtol: float
        Relative tolerance for truncation.
    atol: float
        Absolute tolerance for truncation.

    Returns
    -------
    typ.Tuple[typ.Tuple[NDArray,...],NDArray]
        Tucker decomposition (tucker_bases, tucker_core). tucker_bases[ii].shape=(ni,Ni). tucker_core.shape=(n1,...,nd)
    typ.Tuple[NDArray,...]
        Singular values of matricizations

    See Also
    --------
    truncated_svd
    tt_svd_dense
    t3_svd_dense
    t3_svd

    Examples
    --------
    No truncation -- a lossless Tucker decomposition. The factors reconstruct ``T``, and
    ``bases[ii].shape = (ni, Ni)`` (the small rank ``ni`` first), one singular-value vector per mode:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(5, 6, 7)
    >>> (bases, core), ss = t3_svd.dense_tucker_svd(T)
    >>> print(core.shape, [B.shape for B in bases])
    (5, 6, 7) [(5, 5), (6, 6), (7, 7)]
    >>> T2 = np.einsum('abc,ai,bj,ck->ijk', core, bases[0], bases[1], bases[2])
    >>> print(np.allclose(T, T2))                          # exact reconstruction
    True

    The mode-``i`` singular values ARE the singular values of the mode-``i`` matricization (shown for
    mode 0; the other modes are analogous):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(5, 6, 7)
    >>> _, ss = t3_svd.dense_tucker_svd(T)
    >>> dense_svals = np.linalg.svd(T.reshape(5, 6 * 7), compute_uv=False)   # mode-0 matricization
    >>> print(np.allclose(ss[0], dense_svals[:len(ss[0])]))
    True

    Truncation -- a smooth tensor has gradually decaying matricization spectra, so ``rtol`` truncates
    meaningfully (a sharp random spectrum would not):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> i, j, k = np.ogrid[1:9, 1:9, 1:9]
    >>> T = 1.0 / (i + j + k)                                      # graded-spectrum tensor
    >>> (bases_f, _), ss_full = t3_svd.dense_tucker_svd(T)         # full (untruncated) spectra
    >>> (bases, core), _ = t3_svd.dense_tucker_svd(T, rtol=1e-3)   # truncate at rtol
    >>> print(tuple(B.shape[0] for B in bases_f), '->', tuple(B.shape[0] for B in bases))
    (8, 8, 8) -> (3, 3, 3)
    >>> T2 = np.einsum('abc,ai,bj,ck->ijk', core, bases[0], bases[1], bases[2])
    >>> ranks = tuple(B.shape[0] for B in bases)
    >>> dropped_sq = sum(float(np.sum(s[r:]**2)) for s, r in zip(ss_full, ranks))
    >>> print(bool(np.linalg.norm(T - T2) <= np.sqrt(dropped_sq)))  # accuracy bound [Oseledets]
    True
    '''
    s = match_types('dense_tucker_svd', T=(T, 'shape=(N[0],...,N[d-1])'),
                    min_ranks=(min_ranks, 'None | len=d | int, uniform, len=d, elm_shape=()'),
                    max_ranks=(max_ranks, 'None | len=d | int, uniform, len=d, elm_shape=()'))
    bases = []
    singular_values_of_matricizations = []
    C = T
    for ii in range(s['d']):
        C_swap = C.swapaxes(ii,0)
        old_shape_swap = C_swap.shape

        min_rank = None if min_ranks is None else min_ranks[ii]
        max_rank = None if max_ranks is None else max_ranks[ii]

        C_swap_mat = C_swap.reshape((old_shape_swap[0], -1))
        U, ss, Vt = linalg.truncated_svd(
            C_swap_mat, min_rank, max_rank, rtol, atol,
        )
        rM_new = len(ss)

        singular_values_of_matricizations.append(ss)
        bases.append(U.T)
        C_swap = (ss.reshape((-1,1)) * Vt).reshape((rM_new,) + old_shape_swap[1:])
        C = C_swap.swapaxes(0, ii)

    return (tuple(bases), C), tuple(singular_values_of_matricizations)


def dense_ttsvd(
        T:          common.NDArray,                                      # shape=(N[0],...,N[d-1])
        min_ranks:  typ.Union[typ.Sequence[int], NDArray, None] = None,  # None | len=d+1 | int, uniform, len=d+1, elm_shape=(); each an int or None
        max_ranks:  typ.Union[typ.Sequence[int], NDArray, None] = None,  # None | len=d+1 | int, uniform, len=d+1, elm_shape=(); each an int or None
        rtol:       float = None,                                        # tail tolerance, as in truncated_svd
        atol:       float = None,                                        # tail tolerance, as in truncated_svd
) -> typ.Tuple[
    typ.Tuple[common.NDArray, ...],  # tt_cores: len=d, elm_shape=(q[i], N[i], q[i+1])
    typ.Tuple[common.NDArray, ...],  # ss:       len=d+1, elm_shape=(q[i],); of the unfoldings, ||T|| at the ends
]:
    '''Compute tensor train (TT) decomposition and unfolding singular values for dense tensor.

    Parameters
    ----------
    T: NDArray
        The dense tensor. shape=(N1, ..., Nd)
    min_ranks: typ.Sequence[int]
        Minimum TT-ranks for truncation. len=d+1. e.g., (1,3,3,3,1)
    max_ranks: typ.Sequence[int]
        Maximum TT-ranks for truncation. len=d+1. e.g., (1,5,5,5,1)
    rtol: float
        Relative tolerance for truncation.
    atol: float
        Absolute tolerance for truncation.

    Returns
    -------
    typ.Tuple[NDArray,...]
        TT cores. len=d, elm_shape=(ri, ni, r(i+1))
    typ.Tuple[NDArray,...]
        Singular values of unfoldings. len=d+1, elm_shape=(ri,)

    See Also
    --------
    truncated_svd
    dense_tucker_svd
    t3_svd_dense
    t3_svd

    Examples
    --------
    No truncation -- a lossless TT decomposition. The cores reconstruct ``T``; there are ``d`` cores
    and ``d+1`` singular-value vectors (the two boundary entries are both just ``||T||``):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(5, 6, 7)
    >>> cores, ss = t3_svd.dense_ttsvd(T)
    >>> print([G.shape for G in cores])               # cores[i].shape = (ri, ni, r(i+1))
    [(1, 5, 5), (5, 6, 7), (7, 7, 1)]
    >>> T2 = np.einsum('aib,bjc,ckd->ijk', cores[0], cores[1], cores[2])
    >>> print(np.allclose(T, T2))                     # exact reconstruction
    True
    >>> print(len(ss), np.allclose(ss[0], np.linalg.norm(T)), np.allclose(ss[-1], np.linalg.norm(T)))
    4 True True

    The internal singular values ARE the singular values of the matrix unfoldings (shown for the first
    unfolding; the others are analogous):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(5, 6, 7)
    >>> _, ss = t3_svd.dense_ttsvd(T)
    >>> dense_svals = np.linalg.svd(T.reshape(5, 6 * 7), compute_uv=False)   # first unfolding
    >>> print(np.allclose(ss[1], dense_svals[:len(ss[1])]))
    True

    Truncation -- a smooth tensor has gradually decaying unfolding spectra, so ``rtol`` truncates
    meaningfully (a sharp random spectrum would not):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> i, j, k = np.ogrid[1:9, 1:9, 1:9]
    >>> T = 1.0 / (i + j + k)                              # graded-spectrum tensor
    >>> cores_f, ss_full = t3_svd.dense_ttsvd(T)           # full (untruncated) spectra
    >>> cores, ss = t3_svd.dense_ttsvd(T, rtol=1e-3)       # truncate at rtol
    >>> full_ranks = tuple(G.shape[0] for G in cores_f) + (1,)
    >>> tt_ranks = tuple(G.shape[0] for G in cores) + (1,)
    >>> print(full_ranks, '->', tt_ranks)
    (1, 8, 8, 1) -> (1, 3, 3, 1)
    >>> T2 = np.einsum('aib,bjc,ckd->ijk', cores[0], cores[1], cores[2])
    >>> dropped_sq = sum(float(np.sum(s[r:]**2)) for s, r in zip(ss_full[1:-1], tt_ranks[1:-1]))
    >>> print(bool(np.linalg.norm(T - T2) <= np.sqrt(dropped_sq)))  # accuracy bound [Oseledets]
    True
    '''
    match_types('dense_ttsvd', T=(T, 'shape=(N[0],...,N[d-1])'),
                min_ranks=(min_ranks, 'None | len=d+1 | int, uniform, len=d+1, elm_shape=()'),
                max_ranks=(max_ranks, 'None | len=d+1 | int, uniform, len=d+1, elm_shape=()'))
    use_jax = common.is_jax_ndarray(T)
    xnp, xmap, xscan = common.get_backend(False, use_jax)

    #
    nn = T.shape

    X = T.reshape((1,) + T.shape)
    singular_values_of_unfoldings = []
    cores = []
    for ii in range(len(nn)-1):
        rL = X.shape[0]

        min_rank = None if min_ranks is None else min_ranks[ii+1]
        max_rank = None if max_ranks is None else max_ranks[ii+1]

        U, ss, Vt = linalg.truncated_svd(
            X.reshape((rL * nn[ii], -1)), min_rank, max_rank, rtol, atol,
        )
        rR = len(ss)

        singular_values_of_unfoldings.append(ss)
        cores.append(U.reshape((rL, nn[ii], rR)))
        X = ss.reshape((-1,1)) * Vt
    cores.append(X.reshape(X.shape + (1,)))

    norm_T_vec = xnp.array([xnp.linalg.norm(T)])
    singular_values_of_unfoldings = [norm_T_vec,] + singular_values_of_unfoldings + [norm_T_vec,]

    return tuple(cores), tuple(singular_values_of_unfoldings)


def dense_t3svd(
        T:                 common.NDArray,                                  # shape=C+(N[0],...,N[d-1])
        stack_shape:       typ.Sequence[int] = (),                          # value=C
        max_tucker_ranks:  typ.Union[int, typ.Sequence[int], None] = None,  # None | an int | d of them, each an int or None
        max_tt_ranks:      typ.Union[int, typ.Sequence[int], None] = None,  # None | an int | d+1 of them, each an int or None
        rtol:              float = None,                                    # tail tolerance, as in truncated_svd; requires C = ()
        atol:              float = None,                                    # tail tolerance, as in truncated_svd; requires C = ()
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[common.NDArray, ...], typ.Tuple[common.NDArray, ...]],  # (tucker_cores, tt_cores), each len=d,
                                                                                #   elm_shapes C+(m[i], N[i]), C+(q[i], m[i], q[i+1])
    typ.Tuple[common.NDArray, ...],                                             # ss_tucker: len=d, elm_shape=C+(m[i],)
    typ.Tuple[common.NDArray, ...],                                             # ss_tt:     len=d+1, elm_shape=C+(q[i],)
]:
    '''Compute TuckerTensorTrain and edge singular values for dense tensor.

    Examples
    --------
    No truncation -- a lossless T3 (Tucker + tensor-train) decomposition. Each Tucker basis ``B`` is
    contracted into its TT core ``G`` to rebuild the dense tensor:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(5, 6, 7)
    >>> (tucker_cores, tt_cores), ss_tucker, ss_tt = t3_svd.dense_t3svd(T)
    >>> print([B.shape for B in tucker_cores], [G.shape for G in tt_cores])
    [(5, 5), (6, 6), (7, 7)] [(1, 5, 5), (5, 6, 7), (7, 7, 1)]
    >>> GG_big = [np.einsum('io,aib->aob', B, G) for B, G in zip(tucker_cores, tt_cores)]
    >>> T2 = np.einsum('aib,bjc,ckd->ijk', *GG_big)
    >>> print(np.allclose(T, T2))                      # exact reconstruction
    True
    >>> print(len(ss_tucker), len(ss_tt))              # d Tucker spectra, d+1 TT spectra
    3 4

    Stacked -- a leading ``stack_shape`` rides along on every core; the decomposition is vectorized
    over the stack:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(2, 3, 5, 6, 7)
    >>> (tucker_cores, tt_cores), _, _ = t3_svd.dense_t3svd(T, stack_shape=(2, 3))
    >>> print([B.shape for B in tucker_cores])         # stack_shape=(2,3) prefixes each core
    [(2, 3, 5, 5), (2, 3, 6, 6), (2, 3, 7, 7)]
    >>> GG_big = [np.einsum('...io,...aib->...aob', B, G) for B, G in zip(tucker_cores, tt_cores)]
    >>> T2 = np.einsum('...aib,...bjc,...ckd->...ijk', *GG_big)
    >>> print(np.allclose(T, T2))
    True

    Truncation -- a smooth tensor has gradually decaying spectra, so ``rtol`` truncates meaningfully
    (a sharp random spectrum would not):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> i, j, k = np.ogrid[1:9, 1:9, 1:9]
    >>> T = 1.0 / (i + j + k)                                               # graded-spectrum tensor
    >>> (tk_f, tt_f), ss_tk_full, ss_tt_full = t3_svd.dense_t3svd(T)        # full spectra
    >>> (tk, tt), _, _ = t3_svd.dense_t3svd(T, rtol=1e-3)                   # truncate at rtol
    >>> tucker_ranks = tuple(B.shape[0] for B in tk)
    >>> tt_ranks = tuple(G.shape[0] for G in tt) + (1,)
    >>> print(tuple(B.shape[0] for B in tk_f), '->', tucker_ranks)          # Tucker ranks drop
    (8, 8, 8) -> (3, 3, 3)
    >>> print(tuple(G.shape[0] for G in tt_f) + (1,), '->', tt_ranks)       # TT ranks drop
    (1, 8, 8, 1) -> (1, 3, 3, 1)
    >>> GG_big = [np.einsum('io,aib->aob', B, G) for B, G in zip(tk, tt)]
    >>> T2 = np.einsum('aib,bjc,ckd->ijk', *GG_big)
    >>> dropped_sq = (sum(float(np.sum(s[r:]**2)) for s, r in zip(ss_tt_full, tt_ranks))
    ...             + sum(float(np.sum(s[r:]**2)) for s, r in zip(ss_tk_full, tucker_ranks)))
    >>> print(bool(np.linalg.norm(T - T2) <= np.sqrt(dropped_sq)))  # accuracy bound [Oseledets]
    True

    Tolerances need a single (unstacked) tensor -- ``rtol``/``atol`` with a non-empty ``stack_shape``
    raise, since different slices could truncate to different ranks (use ``max_*_ranks`` instead):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_svd as t3_svd
    >>> np.random.seed(0)
    >>> T = np.random.randn(2, 3, 5, 6, 7)
    >>> t3_svd.dense_t3svd(T, stack_shape=(2, 3), rtol=1e-3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError
    '''
    s = match_types('dense_t3svd', T=(T, 'shape=C+(N[0],...,N[d-1])'), stack_shape=(stack_shape, 'value=C'))
    stack_shape, shape = s['C'], s['N']
    use_jax = common.is_jax_ndarray(T)
    xnp, xmap, xscan = common.get_backend(False, use_jax)

    # Accept scalar or per-position max ranks (None entry = no cap at that position).
    max_tucker_ranks    = ranks.normalize_max_ranks(max_tucker_ranks, len(shape))
    max_tt_ranks        = ranks.normalize_max_ranks(max_tt_ranks, len(shape)+1)

    ss_tt0 = xnp.linalg.norm(T.reshape(stack_shape+(-1,)), axis=-1).reshape(stack_shape + (1,))

    max_tt_ranks = list(max_tt_ranks)[1:]
    max_tucker_ranks = list(max_tucker_ranks)

    T = T.reshape(stack_shape + (1,) + shape)

    tucker_cores = []
    tt_cores = []
    ss_tucker = []
    ss_tt = [ss_tt0]
    while len(T.shape) > len(stack_shape)+1:
        rL = T.shape[len(stack_shape)]
        N = T.shape[len(stack_shape)+1]
        mm = T.shape[len(stack_shape)+2:]
        M = math.prod(mm)
        A = T.reshape(stack_shape + (rL, N, M)).swapaxes(-3, -2)
        A = A.reshape(stack_shape+(N, rL*M))

        U, ss, Vt = linalg.truncated_svd(A, max_rank=max_tucker_ranks[0], rtol=rtol, atol=atol)
        max_tucker_ranks = max_tucker_ranks[1:]
        n = ss.shape[-1]

        tucker_cores.append(U.swapaxes(-2,-1).copy())
        ss_tucker.append(ss)

        T = xnp.einsum(
            '...n,...nx->...nx', ss, Vt
        ).reshape(stack_shape + (n, rL, M)).swapaxes(-3, -2) # shape=stack_shape+(rL, n, M)

        A = T.reshape(stack_shape + (rL*n, M))
        U, ss, Vt = linalg.truncated_svd(A, max_rank=max_tt_ranks[0], rtol=rtol, atol=atol)
        max_tt_ranks = max_tt_ranks[1:]
        rR = ss.shape[-1]

        G = U.reshape(stack_shape + (rL, n, rR))
        tt_cores.append(G)
        ss_tt.append(ss)

        T = xnp.einsum('...r,...rx->...rx', ss, Vt).reshape(stack_shape + (rR,) + mm)

    Gf = tt_cores[-1]

    Gf = xnp.einsum('...aib,...b->...aib', Gf, T)
    tt_cores[-1] = Gf

    return (tuple(tucker_cores), tuple(tt_cores)), tuple(ss_tucker), tuple(ss_tt)
