# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Shared Tucker factors (SF-T3): the sharing partition, the tied-factors checkers, and the
per-frame companion.

``validate_sharing`` canonicalizes a per-mode label spec into the static ``groups`` form;
``tucker_sharing_residual`` / ``tucker_factors_shared`` are the non-enforcing tied-factors
checkers (the safe-mode precondition behind the shared operations); ``tucker_tie_factors``
is the plain per-group mean (drift repair for nearly-tied POINTS -- never the metric
projection of a tangent, which is geometry-specific and lives with the shared geometry).
``fv_shared_frame_data`` derives the :py:class:`SharedFrameData` companion from an
orthogonal frame -- the per-group center cores and the thin SVD of the stacked ``S`` factors
that the shared geometry's projection, retraction, and spectrum diagnostics consume -- and
``fv_tied_lift_factors`` turns it into the exact Hessian's TIED lift (one group factor, solved
against the same SVD with a damped filter).

A shared T3 is an ordinary Tucker tensor train whose Tucker factors are equal within
user-specified groups of modes -- the SF-ETT decomposition of Molozhavenko & Rakhuba (2026),
"Optimization on the extended tensor-train manifold with shared factors" (Comput. Appl. Math.
45:221), generalized to an arbitrary partition of the modes into sharing groups. The
shared-factor format originates with SF-Tucker: Peshekhonov, Arzhantsev & Rakhuba (2024),
"Training a Tucker model with shared factors: a Riemannian optimization approach"
(AISTATS, PMLR 238).
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union
import dataclasses as dc
from dataclasses import dataclass
from types import ModuleType

import t3toolbox.backend.algebra.tt_orthogonalization as tt_orthogonalization
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'validate_sharing',
    'nontrivial_groups',
    'canonical_groups',
    'groups_to_labels',
    'tucker_sharing_residual',
    'tucker_factors_shared',
    'tucker_tie_factors',
    'ut3_tie_tucker_factors',
    'SharedFrameData',
    'fv_shared_frame_data',
    'fv_share_tucker_coordinates',
    'fv_share_tucker_coordinates_corewise',
    'fv_tied_coordinates_residual',
    'fv_tied_ambient_directions',
    'fv_tied_lift_factors',
    'ut3_sharing_residual',
    'ut3_tucker_factors_shared',
    'ufv_shared_frame_data',
    'ufv_share_tucker_coordinates',
    'ufv_share_tucker_coordinates_corewise',
    'ufv_tied_coordinates_residual',
    't3_tucker_weights_sharing_residual',
    't3_tucker_weights_shared',
    'ut3_tucker_weights_sharing_residual',
    'ut3_tucker_weights_shared',
]


def validate_sharing(
        sharing:  Annotated[Sequence, Spec(len='d')],                         # a hashable group label per mode, e.g. (0, 1, 1)
        shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],  # modes sharing a label need equal sizes
) -> Tuple[Tuple[int, ...], ...]:  # the groups: the modes of each, ascending, in the order of their first mode
    '''Validate a sharing partition and return its canonical ``groups`` form.

    ``sharing`` assigns one hashable group label per mode; modes with equal labels share one
    Tucker factor. The canonical form lists each group's mode indices (ascending), groups
    ordered by first mode, singleton groups included -- static structure (a jit aux / closure
    constant), never traced. Structural problems -- wrong length, unhashable labels, unequal
    mode sizes within a group -- raise unconditionally (both safety modes).

    Examples
    --------
    Labels are arbitrary hashables; groups come back as mode-index tuples, ordered by first
    mode, singletons included:

    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> sharing.validate_sharing((0, 1, 1, 2, 2, 2), (4, 5, 5, 6, 6, 6))
    ((0,), (1, 2), (3, 4, 5))
    >>> sharing.validate_sharing(('in', 'out', 'in'), (7, 5, 7))   # non-adjacent groups are fine
    ((0, 2), (1,))

    Gotcha: modes in a group must have equal mode sizes (a shared factor needs one ambient
    dimension) -- a mismatch is a structural error:

    >>> sharing.validate_sharing((0, 0), (4, 5))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError
    '''
    s = match_types(validate_sharing, locals())
    sharing = tuple(sharing)
    shape = s['N']
    groups = _groups_from_labels(sharing, s['d'])
    for group in groups:
        sizes = tuple(shape[ii] for ii in group)
        if len(set(sizes)) > 1:
            raise ValueError(
                'validate_sharing: modes in a sharing group must have equal mode sizes (one shared factor needs '
                'one ambient dimension); group %r has sizes %r' % (group, sizes))
    return groups


def _groups_from_labels(
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
        d:        int,                                 # the number of modes
) -> Tuple[Tuple[int, ...], ...]:  # the groups, as validate_sharing gives them, with no check of mode sizes
    '''The label-grouping core of :py:func:`validate_sharing`, without the equal-mode-sizes check --
    for objects that carry no mode sizes (the edge-weight checkers: weights live on internal edges
    only). Length and hashability are structural errors.'''
    sharing = tuple(sharing)
    if len(sharing) != d:
        raise ValueError(
            'sharing must assign one group label per mode: len(sharing) = %d != %d = number of modes'
            % (len(sharing), d))
    modes_by_label = {}                       # insertion-ordered -> groups ordered by first mode
    for ii, label in enumerate(sharing):
        try:
            hash(label)
        except TypeError:
            raise ValueError(
                'sharing labels must be hashable; got %r at mode %d' % (label, ii))
        modes_by_label.setdefault(label, []).append(ii)
    return tuple(tuple(modes) for modes in modes_by_label.values())


def canonical_groups(
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],               # a hashable group label per mode
        shape:    Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],  # modes sharing a label need equal sizes
) -> Tuple[Tuple[int, ...], ...]:  # the groups, as validate_sharing gives them; () if none ties two modes
    """Normalize a ``sharing`` spec to a canonical partition, collapsing "nothing is tied" to ``()``.

    ``None`` and an all-singleton partition both give ``()``, so a consumer that stores the partition
    has exactly ONE representation of the unshared case -- which matters when the partition is part of
    an object's value identity (a jit ``aux_data`` key). :py:func:`validate_sharing` +
    :py:func:`nontrivial_groups` do the work; this just names the pairing, which callers otherwise
    open-code."""
    match_types(canonical_groups, locals())
    sharing = None if sharing is None else tuple(sharing)
    if sharing is None:
        return ()
    all_groups = validate_sharing(sharing, shape)
    return all_groups if nontrivial_groups(all_groups) else ()


def nontrivial_groups(
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical form (validate_sharing)
) -> Tuple[Tuple[int, ...], ...]:  # static; the groups with >= 2 modes
    '''The sharing groups that actually tie anything (two or more modes), in canonical order.

    An all-singleton result means the partition is trivial -- shared operations dispatch to
    their unshared code paths in that case.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> groups = sharing.validate_sharing((0, 1, 1, 2), (4, 5, 5, 6))
    >>> sharing.nontrivial_groups(groups)
    ((1, 2),)
    >>> sharing.nontrivial_groups(sharing.validate_sharing((0, 1, 2), (4, 5, 6)))
    ()
    '''
    return tuple(group for group in groups if len(group) > 1)


def groups_to_labels(
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical form (validate_sharing)
) -> Annotated[Tuple[int, ...], Spec(len='d')]:  # static; the per-mode label spec
    '''The inverse of :py:func:`validate_sharing`: per-mode integer labels for a canonical
    partition (``validate_sharing(groups_to_labels(g), shape) == g``).

    Examples
    --------
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> sharing.groups_to_labels(((0, 2), (1,)))
    (0, 1, 0)
    '''
    d = sum(len(group) for group in groups)
    labels = [None] * d
    for gi, group in enumerate(groups):
        for ii in group:
            labels[ii] = gi
    return tuple(labels)


def _validate_group_tucker_ranks(
        tucker_cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack+(n[i], N[i])')],
        groups:        Tuple[Tuple[int, ...], ...],  # static; from validate_sharing
) -> None:
    '''Structural check: tied factors need equal Tucker ranks within each group (always raises).'''
    for group in groups:
        ranks = tuple(tucker_cores[ii].shape[-2] for ii in group)
        if len(set(ranks)) > 1:
            raise ValueError(
                'modes in a sharing group must have equal Tucker ranks (their factors are one '
                'shared array); group %r has ranks %r' % (group, ranks))


def tucker_sharing_residual(
        tucker_factors: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack+(n[i], N[i])')],

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and n[i]
) -> Annotated[NDArray, Spec(shape='stack')]:  # the largest relative deviation, 0 when tied
    '''Non-enforcing check of the shared-factors property, **per stack element**.

    Returns the max over groups and group modes of ``||B_i - B_ref||_F / ||B_ref||_F``
    (``B_ref`` = the group's first factor), reduced over the non-stack axes. Exactly-tied
    factors give 0; the measure is relative (the factors' overall scale cancels), so a caller
    thresholds against a relative tolerance (``<= rtol``). A zero reference with a nonzero
    other factor gives ``inf``. This is the residual behind the shared operations' safe-mode
    tied-factors precondition (paired with ``safety.effective_rtol`` at the frontend check
    sites). Structural problems -- invalid partition, unequal Tucker ranks within a group --
    raise unconditionally.

    The factors are the Tucker cores of a T3, or of any network that shares Tucker factors around another center (a
    plain Tucker decomposition), or a tangent's Tucker coordinates (a stack ``K+C``).

    Examples
    --------
    Exactly-tied factors (one array used at both modes) give exactly 0; independent random
    factors do not:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
    >>> tk = x.tucker_cores
    >>> print(float(sharing.tucker_sharing_residual((tk[0], tk[0], tk[2]), (0, 0, 1))))   # tie modes 0, 1
    0.0
    >>> print(bool(sharing.tucker_sharing_residual(tk, (0, 0, 1)) > 0.1))
    True

    Stack-aware -- one verdict per stack element (perturb one element of a tied stack):

    >>> xs = t3.TuckerTensorTrain.randn((6, 6), (3, 3), (1, 2, 1), stack_shape=(2,))
    >>> tks = xs.tucker_cores
    >>> B2 = np.asarray(tks[0]).copy()
    >>> B2[1] += 1e-3 * np.random.randn(3, 6)                    # perturb stack element 1 only
    >>> r = sharing.tucker_sharing_residual((tks[0], B2), (0, 0))
    >>> print(r.shape, bool(r[0] == 0.0), bool(r[1] > 1e-5))
    (2,) True True
    '''
    s = match_types(tucker_sharing_residual, locals())
    sharing = tuple(sharing)
    groups = validate_sharing(sharing, s['N'])
    _validate_group_tucker_ranks(tucker_factors, groups)

    use_jax = tree_contains_jax(tucker_factors)
    xnp, _, _ = get_backend(False, use_jax)

    devs = []
    for group in groups:
        if len(group) < 2:
            continue
        B_ref = tucker_factors[group[0]]
        denom = xnp.sqrt(xnp.sum(B_ref * B_ref, axis=(-2, -1)))   # keep stack
        for ii in group[1:]:
            diff = tucker_factors[ii] - B_ref
            num = xnp.sqrt(xnp.sum(diff * diff, axis=(-2, -1)))
            pos = denom > 0.0
            devs.append(xnp.where(pos, num / xnp.where(pos, denom, 1.0),   # branch-free zero guard
                                  xnp.where(num > 0.0, xnp.inf, 0.0)))
    if not devs:                                                  # all-singleton: trivially tied
        return xnp.zeros(s['stack'])
    return xnp.max(xnp.stack(devs), axis=0)   # max over the checks, keep the stack


def tucker_factors_shared(
        tucker_factors: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack+(n[i], N[i])')],

        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and n[i]
        rtol:     float = 1e-9,                        # relative tolerance on the factor deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='stack')]:
    '''True (per stack element) where the Tucker factors are tied within every sharing group.

    The boolean form of :py:func:`tucker_sharing_residual` (``residual <= rtol``) -- a
    non-enforcing checker with an explicit tolerance (the backend is check-free; frontend
    safe-mode sites pair the residual with ``safety.effective_rtol`` instead). Reduce with
    ``.all()`` for a single verdict on a stack of factors.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
    >>> tk = x.tucker_cores
    >>> print(bool(sharing.tucker_factors_shared((tk[0], tk[0], tk[2]), (0, 0, 1))))
    True
    >>> print(bool(sharing.tucker_factors_shared(tk, (0, 0, 1))))
    False
    '''
    match_types(tucker_factors_shared, locals())
    sharing = tuple(sharing)
    return tucker_sharing_residual(tucker_factors, sharing) <= rtol


def tucker_tie_factors(
        tucker_factors: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(n[i], N[i])')],

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and n[i]
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]:  # one array object at the modes of a group
    '''Tie the Tucker factors exactly, by per-group arithmetic averaging.

    Each group's factor is replaced by the group mean, and the SAME array is assigned to every
    mode of the group -- the tie is exact by construction, never floating-point agreement. The
    represented tensor changes unless the factors were already tied
    (drift repair for NEARLY-tied points, e.g. insurance after an operation that guarantees
    ties only to roundoff). The mean is computed as ``B_ref + mean(B_i - B_ref)``, so an
    exactly-tied group is a **bitwise fixed point** for any group size (the plain
    ``sum(B_i)/k`` would perturb the last ulp already at ``k = 3``).

    The factors are those of a point: of a T3, whose TT cores are then kept as they are
    (``TuckerTensorTrain(tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)``), or of any network that shares
    Tucker factors around another center. This is a repair of a POINT's representation, **not** the metric
    projection of a tangent onto the tied tangent space -- tangent tying is geometry-specific (the manifold geometry
    weights coordinates by the frame's ``S`` factors; the corewise geometry averages raw core
    perturbations) and lives with the shared geometry.

    Examples
    --------
    The group factor becomes the mean, assigned as one array (identity, not just equality),
    and the result passes the tied-factors check exactly:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
    >>> tk = x.tucker_cores
    >>> tk2 = sharing.tucker_tie_factors(tk, (0, 0, 1))
    >>> print(tk2[0] is tk2[1])
    True
    >>> print(bool(np.allclose(np.asarray(tk2[0]), (np.asarray(tk[0]) + np.asarray(tk[1])) / 2)))
    True
    >>> print(float(sharing.tucker_sharing_residual(tk2, (0, 0, 1))))
    0.0
    >>> y = t3.TuckerTensorTrain(tk2, x.tt_cores)                  # the tied T3

    Already-tied input comes back with unchanged factor values:

    >>> tk3 = sharing.tucker_tie_factors((tk[0], tk[0], tk[2]), (0, 0, 1))
    >>> print(bool(np.array_equal(np.asarray(tk3[0]), np.asarray(tk[0]))))
    True
    '''
    s = match_types(tucker_tie_factors, locals())
    sharing = tuple(sharing)
    groups = validate_sharing(sharing, s['N'])
    _validate_group_tucker_ranks(tucker_factors, groups)

    new_factors = list(tucker_factors)
    for group in groups:
        if len(group) < 2:
            continue
        # mean = B_ref + mean(B_i - B_ref): algebraically the group mean, but an exactly-tied
        # group is a bitwise fixed point (the differences are exactly zero) for ANY group size
        # -- the plain (sum B_i)/k rounds twice and perturbs the last ulp already at k=3.
        B_ref = tucker_factors[group[0]]
        drift = tucker_factors[group[1]] - B_ref
        for ii in group[2:]:
            drift = drift + (tucker_factors[ii] - B_ref)
        mean = B_ref + drift / len(group)
        for ii in group:
            new_factors[ii] = mean       # the SAME array object at every group mode
    return tuple(new_factors)


def ut3_tie_tucker_factors(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and mn[i]
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='tied')
]:  # each group's Tucker slices set to the group mean; the TT supercore, shape and masks are the input's
    '''The uniform twin of :py:func:`tucker_tie_factors`: tie the Tucker factors exactly, by
    per-group arithmetic averaging of the supercore slices.

    Use this to repair **numerical drift** away from equal factors without round-tripping through the
    ragged layer -- e.g. after many low-precision first-order steps, where an exactly-tied start can
    creep apart. TT cores, shape and masks are untouched: averaging changes factor *values*, never
    ranks, and a group's Tucker rank masks are required equal anyway (structural, raises otherwise).

    **Garbage-transparent, so no masking is needed.** A group's rank masks are equal, so every real
    slot is real at every mode of the group and the mean of the real content uses only real values;
    the padding averages to other padding, which is don't-care either way
    (``docs/uniform_equivalence_contract.md``).

    As in the ragged twin the mean is computed as ``B_ref + mean(B_i - B_ref)``, so an exactly-tied
    group is a **bitwise fixed point** for any group size. Unlike the ragged twin there is no array
    identity to preserve -- a supercore holds one slice per mode -- so ties are exact by *value*, which
    is what the uniform checkers compare.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
    >>> u = ut3.UniformTuckerTensorTrain.from_t3(x)                      # untied
    >>> print(bool(sharing.ut3_sharing_residual(u.data, (0, 0, 1)) > 0.1))
    True
    >>> tied = sharing.ut3_tie_tucker_factors(u.data, (0, 0, 1))
    >>> print(float(sharing.ut3_sharing_residual(tied, (0, 0, 1))))
    0.0

    Masks and TT cores come back untouched, and re-tying is a bitwise fixed point:

    >>> print(bool(np.array_equal(tied[1], u.data[1])), tied[2] == u.data[2])
    True True
    >>> again = sharing.ut3_tie_tucker_factors(tied, (0, 0, 1))
    >>> print(bool(np.array_equal(np.asarray(again[0]), np.asarray(tied[0]))))
    True
    '''
    match_types(ut3_tie_tucker_factors, locals())
    tucker_supercore, tt_supercore, shape, masks = data
    groups = validate_sharing(sharing, shape)
    _validate_group_tucker_rank_masks(masks[0], groups)

    xnp, _, _ = get_backend(True, tree_contains_jax(data[:2]))
    slices = [tucker_supercore[ii] for ii in range(len(shape))]
    for group in groups:
        if len(group) < 2:
            continue
        B_ref = slices[group[0]]
        drift = slices[group[1]] - B_ref
        for ii in group[2:]:
            drift = drift + (slices[ii] - B_ref)
        mean = B_ref + drift / len(group)
        for ii in group:
            slices[ii] = mean
    return xnp.stack(slices), tt_supercore, shape, masks


# The group spectra of a frame's companion (SharedFrameData.svd_s): one per nontrivial group, on the frame's stack C.
# Parsed beside a tangent's coordinates, they set C, and K is what the coordinates have beyond it.
_COMPANION_SPECTRA = 'len=g, elm_shape=C+(q[i],)'


@dataclass(frozen=True, eq=False)  # eq=False -> identity hash/eq (array fields; value-eq is ambiguous)
class SharedFrameData:
    '''The per-frame companion of the shared geometry: everything the tied projection,
    the shared retraction, and the group-spectrum diagnostics need, derived from an
    orthogonal frame by :py:func:`fv_shared_frame_data` (never stored inside a frame).

    All array fields carry the frame stack ``C`` leading; ``groups`` / ``row_splits`` are
    static structure (jax aux). One entry per NONTRIVIAL group (>= 2 modes), in canonical
    order; ``svd_*`` is the thin SVD of the stacked matrix
    ``M_g = concat_i(S_i^T)`` -- deliberately an SVD, never a Cholesky/Gram: the solve gets
    the intrinsic least-squares sensitivity, ``svd_s`` IS the group spectrum ``s_g`` at full
    (non-squared) accuracy, and the clipped pseudoinverse is well-defined at the
    rank-deficient points rank continuation visits.

    **What ``s_g`` is** (representation-independent -- a property of the represented tensor
    ``T`` and the partition alone): the singular values of the concatenated matricization
    ``[T_(i1) | ... | T_(ik)]`` over the group's modes; equivalently
    ``s_g^2 = eig(sum_i Gamma_i)`` (the summed mode Grams), equivalently the singular values
    of the Jacobian of ``T`` with respect to a gauged tied motion of the shared factor -- the
    exact analog of what a per-mode Tucker spectrum is to an unshared factor. Note the scale:
    every mode carries the full norm, so ``sum_j s_gj^2 = k * ||T||^2`` (a group of ``k``
    modes inflates the spectrum by ``sqrt(k)``; the factor cancels in every condition-number
    ratio). Cf. Peshekhonov, Arzhantsev & Rakhuba (2024, SF-Tucker) and Molozhavenko &
    Rakhuba (2026, SF-ETT), whose algorithms compute this same object.
    '''
    groups:      Tuple[Tuple[int, ...], ...]      # static; the FULL canonical partition (validate_sharing form)
    row_splits:  Tuple[Tuple[int, ...], ...]      # static; per nontrivial group: row offsets of the stacked S^T blocks, len=k+1
    centers:     Tuple[Tuple[NDArray, ...], ...]  # per nontrivial group: the center cores H_i, each C+(rLi, nDi, rR(i+1))
    svd_U:       Tuple[NDArray, ...]              # per nontrivial group: left factor of thin SVD of M_g,  shape=C+(sum_nU, q)
    svd_s:       Tuple[NDArray, ...]              # per nontrivial group: the group spectrum s_g, shape=C+(q,)
    svd_Vt:      Tuple[NDArray, ...]              # per nontrivial group: right factor of thin SVD of M_g, shape=C+(q, n_g)
    layout:      Literal['ragged', 'uniform'] = 'ragged'  # static; which of fv_ or ufv_shared_frame_data made it. The arrays
                                                          #   have one form in both: on the uniform layer they are slices of
                                                          #   the masked supercores, at the padded widths


def fv_shared_frame_data(
        frame_data: Annotated[
            Tuple[
                Annotated[RaggedOrUniform, Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[RaggedOrUniform, Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[RaggedOrUniform, Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical partition (validate_sharing)
) -> SharedFrameData:
    '''Derive the shared-geometry companion from an **orthogonal** frame and the point's centers.

    1. Per mode of each nontrivial group, ``S_i^T = <U_i, Hc_i>`` against the frame's up core
       (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_center_factors`), and the group's TT centers
       ``Hc_i`` kept in ``centers``. These need the ``Hc_i`` that pair with the frame's ``U_i``: the centers the
       construction returns beside its frame (no re-SVD, so no sign or degenerate-block hazard).
    2. Per nontrivial group, one thin (batched) SVD of the stacked
       ``M_g = concat_i(S_i^T)``, shape ``C + (sum_i nU_i, n_g)``.

    Requires an orthogonal frame and its own centers (the identities above presume them); the
    shared geometry enforces that in safe mode at its check sites -- this backend function is
    check-free. Of the centers only ``Hc`` is read. ``svd_s`` is the group spectrum: the singular values of the
    concatenated matricizations ``[X_(i1) | ... | X_(ik)]`` of the represented tensor. Stack-aware (frame
    stack ``C`` rides every array). The uniform twin is
    :py:func:`ufv_shared_frame_data`. Design + measurements: ``docs/contributor/sharing_internals.md``
    (the tilted subspace and the SVD-not-normal-equations measurement).

    Examples
    --------
    The companion of a shared frame: the centers reproduce the construction's own centers
    exactly, and ``svd_s`` is the concatenated-matricization spectrum of the tensor:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 6), (3, 3, 3), (1, 2, 2, 1))
    >>> tk, tt = x.data
    >>> x = t3.TuckerTensorTrain((tk[0],) * 3, tt)                # tie all three modes
    >>> p = bvf.t3_orthogonal_representations(x)
    >>> groups = sharing.validate_sharing((0, 0, 0), x.shape)
    >>> sfd = sharing.fv_shared_frame_data(p.frame.data, p.centers, groups)
    >>> print(len(sfd.centers[0]), sfd.svd_s[0].shape, sfd.row_splits[0])
    3 (3,) (0, 2, 5, 7)
    >>> print(all(np.allclose(np.asarray(H), np.asarray(V))
    ...           for H, V in zip(sfd.centers[0], p.tt_centers)))
    True
    >>> Xd = np.asarray(x.to_dense())
    >>> mats = [np.moveaxis(Xd, ii, 0).reshape(6, -1) for ii in range(3)]
    >>> s_dense = np.linalg.svd(np.concatenate(mats, axis=1), compute_uv=False)
    >>> print(bool(np.allclose(np.asarray(sfd.svd_s[0]), s_dense[:3])))
    True
    '''
    match_types(fv_shared_frame_data, locals())
    use_jax = tree_contains_jax(frame_data)
    xnp, _, _ = get_backend(False, use_jax)

    HH = centers[1]
    SS_T, _ = fv_operations.fv_center_factors(frame_data, centers)   # S_i^T = <U_i, Hc_i>

    centers, row_splits, svd_U, svd_s, svd_Vt = [], [], [], [], []
    for group in nontrivial_groups(groups):
        SS_gT = tuple(SS_T[ii] for ii in group)                           # S_i^T, C+(nUi, nD)
        splits = (0,)
        for S_T in SS_gT:
            splits = splits + (splits[-1] + S_T.shape[-2],)
        M = xnp.concatenate(SS_gT, axis=-2)                                # C+(sum nU, nD)
        U_M, s_g, Vt_M = xnp.linalg.svd(M, full_matrices=False)
        centers.append(tuple(HH[ii] for ii in group))
        row_splits.append(splits)
        svd_U.append(U_M)
        svd_s.append(s_g)
        svd_Vt.append(Vt_M)

    return SharedFrameData(groups=tuple(groups), row_splits=tuple(row_splits),
                             centers=tuple(centers), svd_U=tuple(svd_U),
                             svd_s=tuple(svd_s), svd_Vt=tuple(svd_Vt))


def fv_share_tucker_coordinates(
        coordinates_data: Tuple[
            Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        shared_data:  'SharedFrameData',       # the frame's companion (fv_shared_frame_data)
        rcond:        Optional[float] = None,  # relative clip on the group spectrum; None -> dtype eps * max dim
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ],
    Spec(properties='tied, gauged if coordinates_data')
]:  # V: the row blocks of one solve in each group; H: untouched
    '''The tied post-pass of the shared MANIFOLD geometry: orthogonally project gauged Tucker
    coordinates onto the tied subspace ``{V_i = S_i^T Ddot, common gauged Ddot}``.

    Per nontrivial group, one clipped least-squares solve against the companion's stacked-``S``
    SVD (``Ddot = M_g^+ [V_{i_1}; ...; V_{i_k}]``, sensitivity ``kappa_g`` -- never the
    ``kappa_g^2`` normal equations) followed by the exact redistribution ``V_i <- S_i^T Ddot``
    (the row blocks of ``M_g Ddot``). Gauge is preserved identically (each ``S_i^T Ddot`` is
    gauged when ``Ddot`` is, and ``Ddot`` inherits the gauge from gauged inputs); the
    projection is idempotent and fixes exactly-tied inputs. TT coordinates are untouched
    (sharing constrains only the Tucker factors). The clip makes the solve well-defined
    (minimum-norm) at rank-deficient points -- which zero-padded warm starts visit by
    construction, where the gated directions correctly receive zero.

    Broadcasting: the companion carries the frame stack ``C``; the coordinates carry ``K + C``
    -- the library-wide frame-inner layout makes the solve broadcast for free. Verified against
    the dense orthogonal projection onto the tied tangent subspace (design round, 1.6e-13;
    promoted to the permanent tests). The uniform twin is :py:func:`ufv_share_tucker_coordinates`.

    Examples
    --------
    Gauge a raw direction at a tied frame, then tie it; the post-pass is idempotent and the
    result stays gauged:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6), (3, 3), (1, 2, 1))
    >>> tk, tt = x.data
    >>> frame_d, centers = fvc.t3_orthogonal_representations(((tk[0], tk[0]), tt))
    >>> groups = sharing.validate_sharing((0, 0), (6, 6))
    >>> sfd = sharing.fv_shared_frame_data(frame_d, centers, groups)
    >>> raw = (tuple(np.random.randn(U.shape[-2], D.shape[-1])
    ...              for U, D in zip(frame_d[1], frame_d[0])),
    ...        tuple(np.random.randn(*H.shape[-3:]) for H in frame_d[2]))
    >>> tied = tvo.tv_orthogonal_gauge_projection(frame_d, raw, shared_data=sfd)
    >>> tied2 = sharing.fv_share_tucker_coordinates(tied, sfd)
    >>> print(bool(np.allclose(np.asarray(tied[0][0]), np.asarray(tied2[0][0]))))   # idempotent
    True
    >>> print(float(tvo.tv_gauge_residual(frame_d, tied)) < 1e-12)                  # still gauged
    True
    '''
    match_types(fv_share_tucker_coordinates, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    tucker_coordinates, tt_coordinates = coordinates_data
    use_jax = tree_contains_jax(coordinates_data)
    xnp, _, _ = get_backend(False, use_jax)

    new_tucker = list(tucker_coordinates)
    for gi, group in enumerate(nontrivial_groups(shared_data.groups)):
        Ddot = _tied_filtered_solve(shared_data, gi, tucker_coordinates, _tied_filter(shared_data, gi, None, rcond))
        # R = M_g @ Ddot: the tied coordinates of every group mode in one stack
        U_M, s_g, Vt_M = shared_data.svd_U[gi], shared_data.svd_s[gi], shared_data.svd_Vt[gi]
        splits = shared_data.row_splits[gi]
        r = xnp.einsum('...wy,...yn->...wn', Vt_M, Ddot)
        r = xnp.einsum('...w,...wn->...wn', s_g, r)
        R = xnp.einsum('...xw,...wn->...xn', U_M, r)          # (K+C)+(sum nU, N)
        for jj, ii in enumerate(group):
            new_tucker[ii] = R[..., splits[jj]:splits[jj + 1], :]
    return tuple(new_tucker), tuple(tt_coordinates)


def _tied_filter(
        shared_data:  SharedFrameData,
        gi:           int,                                            # index into the companion's nontrivial-group tuples
        eps:          Optional[Annotated[NDArray, Spec(shape='C')]],  # damping; None -> the exact clipped reciprocal

        rcond: Optional[Union[float, NDArray]],  # relative clip, a number or an array of the stack C and an axis of size 1;
                                                 #   None -> dtype eps * max(sum nU_i, n_g)
) -> Annotated[NDArray, Spec(shape='C+(q,)')]:  # f(s_g); 0 where clipped
    '''The filter of group ``gi``'s tied solve: :py:func:`~t3toolbox.backend.base.linalg.filtered_reciprocal` of
    the group spectrum ``s_g``, with the solve's default clip ``dtype eps * max(sum_i nU_i, n_g)`` --
    ``numpy.linalg.pinv``'s for the stacked ``M_g``. ``eps=None`` is the clipped pseudo-inverse of the tied
    projection, bit for bit the filter it always used; a damping ``eps`` is the exact Hessian's tied lift.
    A per-element ``rcond`` array (the uniform tied lift's clip at each stack element's REAL group
    dimensions) broadcasts against ``s_g[..., :1]``.'''
    s_g, Vt_M, splits = shared_data.svd_s[gi], shared_data.svd_Vt[gi], shared_data.row_splits[gi]
    eff_rcond = (float(np.finfo(s_g.dtype).eps) * max(splits[-1], Vt_M.shape[-1])
                 if rcond is None else rcond)
    return linalg.filtered_reciprocal(s_g, eps, eff_rcond)


def _tied_filtered_solve(
        shared_data:         SharedFrameData,
        gi:                  int,  # index into the companion's nontrivial-group tuples
        tucker_coordinates:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(nU[i], N[i])')],  # the group's are read
        s_filter:            Annotated[NDArray, Spec(shape='C+(q,)')],                                  # f(s_g); (_tied_filter)
) -> Annotated[NDArray, Spec(name='Ddot', shape='K+C+(nG, NG)')]:  # Vt_M^T f(s_g) U_M^T [V_i1; ...], at the group's rank and mode size
    '''The filtered least-squares solve ``Ddot = M_g^{+f} [stacked V_i]`` against the companion's stacked-``S``
    SVD ``M_g = U_M diag(s_g) Vt_M`` (sensitivity ``kappa_g``, never the normal equations' ``kappa_g^2``).

    With the clipped filter (``_tied_filter(..., eps=None, ...)``) it is the minimum-norm solve of the tied
    projection and retraction; with a damped one it is the exact Hessian's tied lift of the group factor.
    Exactly :py:func:`_tied_filtered_solve_transpose`'s adjoint.'''
    group = nontrivial_groups(shared_data.groups)[gi]
    U_M, Vt_M = shared_data.svd_U[gi], shared_data.svd_Vt[gi]
    Vgroup = [tucker_coordinates[ii] for ii in group]
    xnp, _, _ = get_backend(False, tree_contains_jax((Vgroup, U_M, Vt_M, s_filter)))

    Vstack = xnp.concatenate(Vgroup, axis=-2)                 # (K+C)+(sum nU, N)
    t = xnp.einsum('...xw,...xn->...wn', U_M, Vstack)         # U_M^T Vstack, (K+C)+(q, N)
    t = xnp.einsum('...w,...wn->...wn', s_filter, t)          # the filter
    return xnp.einsum('...wy,...wn->...yn', Vt_M, t)          # Ddot, (K+C)+(n_g, N)


def _tied_filtered_solve_transpose(
        shared_data:  SharedFrameData,
        gi:           int,                                             # index into the companion's nontrivial-group tuples
        Ddot:         Annotated[NDArray, Spec(shape='K+C+(nG, NG)')],  # a direction on the group factor
        s_filter:     Annotated[NDArray, Spec(shape='C+(q,)')],        # f(s_g); (_tied_filter)
) -> Annotated[
    Tuple[NDArray, ...], Spec(len='k', elm_shape='K+C+(nUg[i], NG)')
]:  # the row blocks of U_M f(s_g) Vt_M Ddot, one for each of the k modes of the group; nUg[i] is nU at the i-th
    '''The adjoint of :py:func:`_tied_filtered_solve` -- ``(M_g^{+f})^T Ddot = U_M diag(f(s_g)) Vt_M Ddot``,
    split into the group modes' row blocks by ``row_splits`` -- in the coordinate inner product, per ``K + C``
    element: ``<solve(V), Y> == sum_i <V_i, transpose(Y)_i>``. The same filter serves both directions, so
    ``L^T K L`` stays symmetric at every damping.'''
    U_M, Vt_M = shared_data.svd_U[gi], shared_data.svd_Vt[gi]
    splits = shared_data.row_splits[gi]
    t_KCan = contractions.contract('Cau,KCun->KCan', Vt_M, Ddot)            # Vt_M Ddot, (K+C)+(q, N)
    t_KCan = contractions.contract('Ca,KCan->KCan', s_filter, t_KCan)       # the filter
    V_KCxn = contractions.contract('Cxa,KCan->KCxn', U_M, t_KCan)           # (K+C)+(sum nU, N)
    return tuple(V_KCxn[..., splits[jj]:splits[jj + 1], :] for jj in range(len(splits) - 1))


def fv_tied_ambient_directions(
        coordinates_data: Tuple[
            Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        shared_data:  'SharedFrameData',       # the frame's companion (fv_shared_frame_data)
        rcond:        Optional[float] = None,  # relative clip on the group spectrum; None -> dtype eps * max dim
) -> Annotated[
    Tuple[NDArray, ...], Spec(name='Ddot', len='g', elm_shape='K+C+(nG[i], NG[i])')
]:  # one per nontrivial group, its rank and mode size
    '''Recover each group's common gauged ambient direction ``Ddot`` from (tied) Tucker
    coordinates -- the clipped least-squares solve of
    :py:func:`fv_share_tucker_coordinates`, returning ``Ddot`` itself instead of the
    redistributed coordinates. Exact on exactly-tied input (``V_i = S_i^T Ddot``); on untied
    input it returns the least-squares fit (the tied projection's ambient direction). The
    shared retraction uses this to build the TIED doubled-rank embedding
    (``[D_g | Ddot]`` per group, with the center cores as the paired blocks).'''
    match_types(fv_tied_ambient_directions, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    tucker_coordinates, _ = coordinates_data
    return tuple(_tied_filtered_solve(shared_data, gi, tucker_coordinates, _tied_filter(shared_data, gi, None, rcond))
                 for gi in range(len(nontrivial_groups(shared_data.groups))))


def fv_tied_lift_factors(
        frame: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            Spec(properties='orthonormal frame', limitations='squashed')
        ],
        centers: Tuple[
            Annotated[Sequence[NDArray], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        curvature_damping:  Union[float, NDArray],   # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0; shape () or C
        shared_data:        SharedFrameData,         # the frame's companion (fv_shared_frame_data)
        rcond:              Optional[float] = None,  # relative clip, per mode and per group
) -> fv_operations.LiftFactors:  # with shared_data and one tied filter per nontrivial group
    '''The lift factors of a SHARED point -- :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors` plus,
    per nontrivial sharing group, the damped filter of the group's tied solve -- so that
    :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift` lifts the group's Tucker slots TIED.

    It is the optimizers' (the exact Hessian), which work at boundary size 1: the frame's boundary legs must have
    size 1 (``ValueError`` otherwise, :doc:`/boundary_legs`).

    On the shared set the point is ``Phi(T theta_sh)``, with ``T`` copying each group's factor to all its modes,
    and a tied coordinate ``V_i = S_i^T Bdot`` has ONE raw factor direction per group. The lift recovers it
    from all the group's coordinates at once,

    ``Bdot_g = M_g^{+eps} [V_i1; ...; V_ik]``,  ``M_g = [S_i1^T; ...; S_ik^T]`` (the companion's stacked SVD),

    and puts it at every group mode; singleton modes and every TT slot lift as unshared. The group filter
    ``f(s_g) = s_g / (s_g^2 + eps^2)``, clipped (:py:func:`~t3toolbox.backend.base.linalg.filtered_reciprocal`), uses
    the same absolute ``eps = curvature_damping * ||X||_HS`` as the per-mode factors and the same SVD as the
    tied projection, so the two agree about the tied subspace. The per-mode Tucker factors of a group mode are
    still built but not used: ``M_g`` is what the tied lift inverts, so ``s_g`` (not a group mode's own
    spectrum) is the lift's singular value there -- the per-mode ``S_i^T`` can be rank-deficient on a perfectly
    regular shared point, when the group rank exceeds a mode's own ceiling.

    - **Exactness.** At ``eps = 0`` the tied lift satisfies ``dPhi[L v] = E v`` on tied coordinates wherever
      the stacked ``M_g`` has full column rank, which is the shared analogue of a numerically full-rank frame
      (the group spectrum ``s_g`` is the Jacobian spectrum of the shared factor, ``docs/sharing.md``). That is
      sufficient, not necessary: the group part stays exact at a zero-padded warm start too (a tied tangent's group
      coordinates lie in the range of ``M_g``, so the filter's zeros lose nothing; measured 8.8e-16), while the
      singleton Tucker and TT slots carry the unshared lift's caveat (exact on a numerically full-rank frame).
    - **Warm starts (zero-padded).** A zero-padded shared warm start's new ``s_g`` levels are zero, so their filter is
      exactly 0: the gated tied channel gets no curvature in the new directions, as it gets no first-order
      motion; the escape through the TT coordinates (their per-bond lift) is untouched.

    Requires an orthogonal frame and its own companion (check-free). Stack-aware (frame stack ``C``);
    dispatch is inferred. The uniform twin is :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`.

    Examples
    --------
    The tied lift of a tied tangent is one factor direction per group, and it represents the tangent:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 4), (4, 4, 2), (1, 2, 2, 1))
    >>> x = t3.TuckerTensorTrain(sharing.tucker_tie_factors(x.tucker_cores, (0, 0, 1)), x.tt_cores)   # a tied point
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> sfd = sharing.fv_shared_frame_data(frame, centers, sharing.validate_sharing((0, 0, 1), x.shape))
    >>> v = tvo.tv_orthogonal_gauge_projection(frame, fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame)),
    ...                                        shared_data=sfd)                 # a tied, gauged tangent
    >>> lf = sharing.fv_tied_lift_factors(frame, centers, 0.0, sfd)
    >>> Bdot, Gdot = tvo.tv_corewise_lift(frame, v, lf)
    >>> print(Bdot[0] is Bdot[1], [b.shape for b in Bdot])
    True [(4, 6), (4, 6), (2, 4)]
    >>> corewise_frame = fvc.t3_corewise_frame(fvo.fv_point_cores(frame, centers))
    >>> print(np.allclose(tvo.tv_to_dense(corewise_frame, (Bdot, Gdot)), tvo.tv_to_dense(frame, v)))
    True

    Mode 0's own ``S_0^T`` is ``2 x 4`` here (the group rank 4 exceeds the mode's ceiling ``1 * 2``), so the
    per-mode lift -- a minimum-norm solve per mode -- still represents the tangent but is not TIED: it is no
    direction of the shared parametrization, and its second derivative (the curvature) is not the shared
    manifold's:

    >>> Bdot_pm, Gdot_pm = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
    >>> print(frame[1][0].shape[-2], np.allclose(tvo.tv_to_dense(corewise_frame, (Bdot_pm, Gdot_pm)),
    ...                                          tvo.tv_to_dense(frame, v)), np.allclose(Bdot_pm[0], Bdot_pm[1]))
    2 True False
    '''
    match_types(fv_tied_lift_factors, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    lift_factors = fv_operations.fv_lift_factors(frame, centers, curvature_damping, rcond, who='fv_tied_lift_factors')
    tied_filters = tuple(_tied_filter(shared_data, gi, lift_factors.eps, rcond)
                         for gi in range(len(nontrivial_groups(shared_data.groups))))
    return dc.replace(lift_factors, shared_data=shared_data, tied_filters=tied_filters)


def fv_share_tucker_coordinates_corewise(
        coordinates_data: Tuple[
            Annotated[RaggedOrUniform, Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical (validate_sharing)
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
    ],
    Spec(properties='tied')
]:  # dB: one mean array per group; dG: untouched
    '''The tied post-pass of the shared COREWISE geometry: orthogonally project raw core
    perturbations onto the tied subspace ``{dB_i all equal within each group}``.

    On the corewise geometry the coordinates are raw factor copies and the metric is Euclidean
    on the core entries, so the projection is the per-group arithmetic mean, assigned as ONE
    array per group (the additive corewise retraction then preserves tying exactly). Computed
    in the drift form (``ref + mean of differences``) so an exactly-tied group is a bitwise
    fixed point. TT coordinates untouched. This is NOT the manifold geometry's post-pass -- the
    two geometries tie by orthogonal projection in their OWN metrics on their OWN coordinates,
    and the formulas differ (see :py:func:`fv_share_tucker_coordinates`).
    '''
    match_types(fv_share_tucker_coordinates_corewise, locals())
    tucker_coordinates, tt_coordinates = coordinates_data
    new_tucker = list(tucker_coordinates)
    for group in nontrivial_groups(groups):
        ref = tucker_coordinates[group[0]]
        drift = tucker_coordinates[group[1]] - ref
        for ii in group[2:]:
            drift = drift + (tucker_coordinates[ii] - ref)
        mean = ref + drift / len(group)
        for ii in group:
            new_tucker[ii] = mean             # the SAME array object at every group mode
    return tuple(new_tucker), tuple(tt_coordinates)


############################################################
def fv_tied_coordinates_residual(
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        shared_data:  'SharedFrameData',       # the frame's companion (fv_shared_frame_data)
        rcond:        Optional[float] = None,  # relative clip on the group spectrum; None -> dtype eps
) -> Annotated[NDArray, Spec(shape='K+C')]:  # relative deviation per stack element (0 == already tied)
    '''How far a tangent's coordinates are from the TIED tangent subspace, per stack element.

    One **global Frobenius** ratio: ``||Pi_sh(V) - V||_F / ||V||_F``, with both norms taken over all
    ``d`` Tucker coordinate cores at once (sum of squares, then one square root) and the stack axes
    ``K + C`` kept. Only the Tucker coordinates can be untied -- the TT coordinates are unrestricted --
    so they alone enter the norm. Zero reference with a nonzero deviation gives ``inf``, branch-free,
    matching :py:func:`tucker_sharing_residual`.

    This is the non-enforcing checker behind the shared geometry's TIED-tangent precondition. It costs
    one tied projection, which is strictly cheaper than the retraction it guards.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> sh = (0, 0, 1)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1)).share(sh)
    >>> geom = t3m.shared(t3m.MANIFOLD, sh)
    >>> p = geom.base_point(x)
    >>> companion = geom.shared_frame_data(p)

    A tangent produced by the shared geometry is already tied; a raw one from the base geometry is not:

    >>> tied = geom.randn(p)
    >>> print(bool(sharing.fv_tied_coordinates_residual(tied.coordinates, companion) < 1e-12))
    True
    >>> raw = t3m.MANIFOLD.randn(p.frame)
    >>> print(bool(sharing.fv_tied_coordinates_residual(raw.coordinates, companion) > 0.1))
    True
    '''
    match_types(fv_tied_coordinates_residual, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    tucker_coordinates, _ = coordinates
    tied, _ = fv_share_tucker_coordinates(coordinates, shared_data, rcond=rcond)
    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_coordinates, shared_data.svd_s)))

    num_sq = den_sq = None
    for V, T in zip(tucker_coordinates, tied):
        diff = T - V
        n_i = xnp.sum(diff * diff, axis=(-2, -1))     # sum the CORE axes, keep the K+C stack
        d_i = xnp.sum(V * V, axis=(-2, -1))
        num_sq = n_i if num_sq is None else num_sq + n_i
        den_sq = d_i if den_sq is None else den_sq + d_i
    num, den = xnp.sqrt(num_sq), xnp.sqrt(den_sq)
    pos = den > 0.0
    return xnp.where(pos, num / xnp.where(pos, den, 1.0),   # branch-free zero guard
                     xnp.where(num > 0.0, xnp.inf, 0.0))


############################################################
##########    Uniform-layer twins (supercores)    ##########
############################################################


def _validate_group_tucker_rank_masks(
        tucker_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n,)', value='mn')],
        groups:       Tuple[Tuple[int, ...], ...],  # static; canonical (validate_sharing)
) -> None:
    '''Structural: tied factors need equal Tucker rank masks within each group (per stack element).'''
    for group in nontrivial_groups(groups):
        for jj in group[1:]:
            if not np.array_equal(tucker_mask[group[0]], tucker_mask[jj]):
                raise ValueError(
                    'Tucker rank masks must be equal within a sharing group (tied factors have one '
                    'shared rank); group %r differs at modes %d and %d' % (group, group[0], jj))


def ut3_sharing_residual(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and mn[i]
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest relative factor deviation, 0 when tied
    '''The uniform twin of :py:func:`tucker_sharing_residual`: per stack element, the max over groups and
    group modes of ``||B_i - B_ref||_F / ||B_ref||_F`` on the MASKED factor content (padding is
    don't-care garbage, so it is zeroed before comparing -- two elements tied on their real content
    are tied regardless of their padding). Structural problems -- invalid partition, unequal Tucker
    rank masks within a group -- raise unconditionally.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1))
    >>> tk, tt = x.data
    >>> tied = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)   # tie modes 0, 1
    >>> u = ut3.UniformTuckerTensorTrain.from_t3(tied)
    >>> print(float(sharing.ut3_sharing_residual(u.data, (0, 0, 1))))
    0.0
    >>> u2 = ut3.UniformTuckerTensorTrain.from_t3(x)             # untied
    >>> print(bool(sharing.ut3_sharing_residual(u2.data, (0, 0, 1)) > 0.1))
    True
    '''
    match_types(ut3_sharing_residual, locals())
    shape = data[2]
    tucker_mask, _tt_mask = data[3]
    groups = validate_sharing(sharing, shape)
    _validate_group_tucker_rank_masks(tucker_mask, groups)

    masked_tucker, _ = ut3_masking.ut3_apply_masks(data)
    use_jax = tree_contains_jax(data[:2])
    xnp, _, _ = get_backend(True, use_jax)

    devs = []
    for group in groups:
        if len(group) < 2:
            continue
        B_ref = masked_tucker[group[0]]
        denom = xnp.sqrt(xnp.sum(B_ref * B_ref, axis=(-2, -1)))   # keep stack
        for ii in group[1:]:
            diff = masked_tucker[ii] - B_ref
            num = xnp.sqrt(xnp.sum(diff * diff, axis=(-2, -1)))
            pos = denom > 0.0
            devs.append(xnp.where(pos, num / xnp.where(pos, denom, 1.0),   # branch-free zero guard
                                  xnp.where(num > 0.0, xnp.inf, 0.0)))
    if not devs:                                                  # all-singleton: trivially tied
        return xnp.zeros(masked_tucker.shape[1:-2])
    return xnp.max(xnp.stack(devs), axis=0)   # max over the checks, keep stack_shape


def ut3_tucker_factors_shared(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Sequence[int], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],

        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal N[i] and mn[i]
        rtol:     float = 1e-9,                        # relative tolerance on the factor deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True (per stack element) where the MASKED Tucker factors are tied within every sharing group --
    the uniform twin of :py:func:`tucker_factors_shared` (the boolean form of
    :py:func:`ut3_sharing_residual`; a non-enforcing checker).'''
    match_types(ut3_tucker_factors_shared, locals())
    return ut3_sharing_residual(data, sharing) <= rtol


def ufv_shared_frame_data(
        frame_data: Annotated[
            Tuple[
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
            Spec(properties='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical partition (validate_sharing)
) -> 'SharedFrameData':
    '''The uniform twin of :py:func:`fv_shared_frame_data`: the IDENTICAL polymorphic derivation
    (``S_i^T = <U_i, Hc_i>`` per mode, one batched thin SVD per group of the statically-gathered
    concatenation) on the frame's and the centers' MASKED supercores.

    Masked first: ``S_i^T`` contracts the up core against the center over both bond legs, and the padded slots must
    not pair up. The padded rows and columns of each ``S_i^T`` are then exact zeros. The SVD of the zero-bordered
    stacked ``M_g`` is not exact there: ``svd_U``'s padded rows and the padded levels of ``svd_s`` come back at
    roundoff, so its consumers re-mask (:py:func:`ufv_share_tucker_coordinates`) or zero by the masks (the uniform
    tied lift, :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`, which also clips at the
    group's REAL dimensions).

    Container reuse: the returned :py:class:`SharedFrameData` holds SUPERCORE SLICES at the padded
    dims (frame stack ``C`` leading; ``row_splits`` are multiples of the padded ``nU``).
    '''
    match_types(ufv_shared_frame_data, locals())
    masked_centers = ufv_masking.ufv_apply_coordinates_masks(centers, frame_data[4],
                                                             ufv_masking.ufv_coordinate_masks(frame_data[5]))
    ragged_form = fv_shared_frame_data(tuple(ufv_masking.ufv_apply_frame_masks(frame_data)), masked_centers, groups)
    return dc.replace(ragged_form, layout='uniform')


def ufv_share_tucker_coordinates(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        shared_data:  'SharedFrameData',       # the frame's UNIFORM companion (ufv_shared_frame_data)
        rcond:        Optional[float] = None,  # relative clip on the group spectrum; None -> dtype eps * max dim
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='tied, gauged if coordinates')
]:  # read through the same masks; padded rows exactly zero
    '''The uniform twin of :py:func:`fv_share_tucker_coordinates` (the manifold tied post-pass):
    mask the coordinate supercores, delegate to the polymorphic ragged solve on the mode slices,
    re-stack, re-mask. The redistribution ``U_M diag(s_g) Vt_M Ddot`` reaches the padded rows only through
    ``U_M``'s padded-row entries, which the SVD leaves at roundoff (~1e-16), not at an exact zero; the
    re-mask makes the output masked-clean (the real blocks are untouched, bit for bit). ``masks`` are those of the
    coordinates' legs: the frame's gauge-shifted masks over ``K``.'''
    match_types(ufv_share_tucker_coordinates, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    use_jax = tree_contains_jax(tuple(coordinates))
    xnp, _, _ = get_backend(True, use_jax)
    new_tk_slices, _ = fv_share_tucker_coordinates((tkv, ttv), shared_data, rcond=rcond)
    return ufv_masking.ufv_apply_coordinates_masks((xnp.stack(list(new_tk_slices), axis=0), ttv), shape, masks)


def ufv_share_tucker_coordinates_corewise(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+S+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+S+(n,)', value='mn')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+S+(r,)', value='mr')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+S+(r,)', value='mr[i+1]')],
        ],  # the corewise frame's four (ufv_corewise_coordinate_masks), over the stack of the coordinates
        groups: Tuple[Tuple[int, ...], ...],  # static; canonical (validate_sharing)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='dB', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ],
    Spec(properties='tied')
]:  # the per-group drift-form mean
    '''The uniform twin of :py:func:`fv_share_tucker_coordinates_corewise` (the corewise tied post-pass):
    mask, delegate to the polymorphic per-group drift-form mean on the mode slices, re-stack. ``masks`` are those
    of the corewise frame ``(B, G, G, G)``
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_corewise_coordinate_masks`), over ``K + C``.'''
    match_types(ufv_share_tucker_coordinates_corewise, locals())
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    use_jax = tree_contains_jax(tuple(coordinates))
    xnp, _, _ = get_backend(True, use_jax)
    new_tk_slices, _ = fv_share_tucker_coordinates_corewise((tkv, ttv), groups)
    return xnp.stack(list(new_tk_slices), axis=0), ttv


def ufv_tied_coordinates_residual(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        shared_data:  'SharedFrameData',       # the frame's UNIFORM companion (ufv_shared_frame_data)
        rcond:        Optional[float] = None,  # relative clip on the group spectrum; None -> dtype eps
) -> Annotated[NDArray, Spec(shape='K+C')]:  # relative deviation per stack element (0 == already tied)
    '''The uniform twin of :py:func:`fv_tied_coordinates_residual`, on the MASKED coordinate content.

    Same single global Frobenius ratio with the ``K + C`` stack kept -- masked first, because padding is
    don't-care garbage and two tangents tied on their real content are tied whatever their padding
    holds. The core axes summed over are the supercore's trailing ``(nUi, Ni)``; the leading ``d`` axis
    is summed as well, since the norm spans all ``d`` cores.
    '''
    match_types(ufv_tied_coordinates_residual, locals(), **{'shared_data.svd_s': (shared_data.svd_s, _COMPANION_SPECTRA)})
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    tied_sc = ufv_share_tucker_coordinates(coordinates, shape, masks, shared_data, rcond=rcond)[0]
    xnp, _, _ = get_backend(True, tree_contains_jax((tuple(coordinates), shared_data.svd_s)))

    diff = tied_sc - tkv
    num = xnp.sqrt(xnp.sum(diff * diff, axis=(0, -2, -1)))   # over d and the core axes; keep K+C
    den = xnp.sqrt(xnp.sum(tkv * tkv, axis=(0, -2, -1)))
    pos = den > 0.0
    return xnp.where(pos, num / xnp.where(pos, den, 1.0),    # branch-free zero guard
                     xnp.where(num > 0.0, xnp.inf, 0.0))


############################################################
##########    Edge-weight sharing compatibility    #########
############################################################


def _weights_deviation(
        vectors:   Annotated[RaggedOrUniform, Spec(len='d', elm_shape='stack+(n[i],)')],
        groups:    Tuple[Tuple[int, ...], ...],  # static; canonical, equal n[i] within a group
        xnp:       ModuleType,                   # numpy or jax.numpy
        stack_of:  Annotated[Tuple[int, ...], Spec(value='stack')],
) -> Annotated[NDArray, Spec(shape='stack')]:  # the largest relative deviation, 0 when equal
    '''Max relative deviation of per-mode weight VECTORS within each group (the shared core of the
    two weight checkers): ``||w_i - w_ref|| / ||w_ref||`` per stack element, branch-free zero guard
    (zero reference + nonzero other -> inf); all-singleton -> 0.'''
    devs = []
    for group in groups:
        if len(group) < 2:
            continue
        w_ref = vectors[group[0]]
        denom = xnp.sqrt(xnp.sum(w_ref * w_ref, axis=-1))
        for ii in group[1:]:
            diff = vectors[ii] - w_ref
            num = xnp.sqrt(xnp.sum(diff * diff, axis=-1))
            pos = denom > 0.0
            devs.append(xnp.where(pos, num / xnp.where(pos, denom, 1.0),
                                  xnp.where(num > 0.0, xnp.inf, 0.0)))
    if not devs:
        return xnp.zeros(stack_of)
    return xnp.max(xnp.stack(devs), axis=0)


def t3_tucker_weights_sharing_residual(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal n[i]
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest relative deviation, 0 when equal
    '''Non-enforcing check that edge weights are COMPATIBLE with a sharing partition, per stack
    element: the max over groups and group modes of ``||w_i - w_ref|| / ||w_ref||`` on the TUCKER
    weight vectors. TT-bond weights are unconstrained (they are absorbed into the TT cores and
    never touch the factors -- only equal group Tucker weights keep ``absorb_weights`` on a tied
    T3 tied). Weights carry no mode sizes, so the size check of :py:func:`validate_sharing` does
    not apply; unequal weight LENGTHS within a group (unequal Tucker ranks) raise (structural).
    ``T3Weights.from_t3svd(x, sharing=...)`` produces group-equal weights by construction (the
    group spectrum at every group mode), and ``concatenate``/``kronecker``/``reciprocal``/``sqrt``
    all preserve group-equality.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1))
    >>> tk, tt = x.data
    >>> xs = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)          # a tied point
    >>> W = t3.T3Weights.from_t3svd(xs, sharing=(0, 0, 1))            # grouped svals: group-equal
    >>> print(float(sharing.t3_tucker_weights_sharing_residual(W.data, (0, 0, 1))))
    0.0
    >>> W2 = t3.T3Weights.from_t3svd(xs)                              # per-mode svals: NOT group-equal
    >>> print(bool(sharing.t3_tucker_weights_sharing_residual(W2.data, (0, 0, 1)) > 1e-3))
    True
    '''
    s = match_types(t3_tucker_weights_sharing_residual, locals())
    sharing = tuple(sharing)
    tucker_weights, _tt_weights = weights
    groups = _groups_from_labels(sharing, s['d'])
    for group in groups:
        lengths = tuple(s['n'][ii] for ii in group)
        if len(set(lengths)) > 1:
            raise ValueError(
                't3_tucker_weights_sharing_residual: Tucker weights in a sharing group must have equal lengths (one '
                'shared rank per group); group %r has lengths %r' % (group, lengths))
    use_jax = tree_contains_jax(weights)
    xnp, _, _ = get_backend(False, use_jax)
    return _weights_deviation(tucker_weights, groups, xnp, s['C'])


def t3_tucker_weights_shared(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
        ],
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal n[i]
        rtol:     float = 1e-9,                        # relative tolerance on the Tucker-weight deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True (per stack element) where the Tucker weights are equal within every sharing group --
    the boolean form of :py:func:`t3_tucker_weights_sharing_residual`. A non-enforcing checker:
    absorbing group-UNEQUAL weights into a tied T3 is legitimate (it just unties the result --
    repair with :py:func:`tucker_tie_factors` or re-enter with ``share`` if wanted).'''
    match_types(t3_tucker_weights_shared, locals())
    sharing = tuple(sharing)
    return t3_tucker_weights_sharing_residual(weights, sharing) <= rtol


def ut3_tucker_weights_sharing_residual(
        weights_data: Tuple[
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

        sharing: Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal mn[i]
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest relative deviation of the masked Tucker weights, 0 when equal
    '''The uniform twin of :py:func:`t3_tucker_weights_sharing_residual`: the comparison runs on the
    MASKED Tucker weight vectors (padding is don't-care), and unequal group rank masks raise
    (structural -- unequal ranks cannot carry one shared weight).'''
    s = match_types(ut3_tucker_weights_sharing_residual, locals())
    tucker_w_sc, _tt_w_sc, (tucker_mask, _tt_mask) = weights_data
    groups = _groups_from_labels(sharing, s['d'])
    _validate_group_tucker_rank_masks(tucker_mask, groups)
    use_jax = tree_contains_jax(weights_data[:2])
    xnp, _, _ = get_backend(True, use_jax)
    masked = tucker_w_sc * tucker_mask
    return _weights_deviation(masked, groups, xnp, masked.shape[1:-1])


def ut3_tucker_weights_shared(
        weights_data: Tuple[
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

        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode; equal labels need equal mn[i]
        rtol:     float = 1e-9,                        # relative tolerance on the Tucker-weight deviation
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True (per stack element) where the MASKED Tucker weights are equal within every sharing
    group -- the boolean form of :py:func:`ut3_tucker_weights_sharing_residual` (non-enforcing).'''
    match_types(ut3_tucker_weights_shared, locals())
    return ut3_tucker_weights_sharing_residual(weights_data, sharing) <= rtol


if jax_available:
    import jax

    # The companion is a jax pytree: the per-group arrays (centers + SVD factors) are LEAVES
    # (they flow as traced data beside the frame), the partition and the static row offsets are
    # aux_data -- so a companion crossing a jit boundary keeps a stable, static structure key.
    jax.tree_util.register_pytree_node(
        SharedFrameData,
        lambda s: ((s.centers, s.svd_U, s.svd_s, s.svd_Vt), (s.groups, s.row_splits, s.layout)),
        lambda aux, ch: SharedFrameData(groups=aux[0], row_splits=aux[1], centers=ch[0],
                                          svd_U=ch[1], svd_s=ch[2], svd_Vt=ch[3], layout=aux[2]),
    )
