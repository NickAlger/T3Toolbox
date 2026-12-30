# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Rank bookkeeping: minimal/continuation ranks, manifold dimension, rank-spec normalization.

Mostly cheap structural integer arithmetic -- bare ``minimal_ranks`` means the structural notion,
per the naming convention; the SVD-based ``numerically_minimal`` checkers live with their
operations -- plus edge condition-number diagnostics.

``normalize_max_ranks`` is internal to the library.
"""
import warnings

import numpy as np
from typing import Annotated, Optional, Sequence, Tuple, Union

import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.sharing as sharing_module
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_nonnegative
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    't3_ranks',
    'compute_minimal_ranks',
    'numerical_rank',
    'compute_continuation_ranks',
    'manifold_ranks',
    'oversampled_ranks',
    'edge_condition_numbers',
    'compute_raw_sweep_ranks',
    'compute_orthogonal_representation_ranks',
    'compute_manifold_dim',
    'has_minimal_ranks',
    'frame_has_minimal_ranks',
    'compute_orthonormal_frame_ranks',
    'frame_has_orthonormal_ranks',
    'compute_frame_minimal_ranks',
    'compute_tangent_space_dim',
    'frame_has_tangent_space_ranks',
]


def normalize_max_ranks(
        spec:    Union[None, int, Sequence[Optional[int]]],  # a sequence has length members
        length:  int,                                        # d for Tucker ranks, d+1 for TT ranks
        who:     str = 'normalize_max_ranks',                # the caller and what it calls spec, for the messages
        name:    str = 'spec',
) -> Annotated[Tuple[Optional[int], ...], Spec(len='length')]:  # None where there is no cap
    '''Normalize a max-rank specification to a per-position tuple.

    ``None`` -> no cap anywhere; a scalar caps every position uniformly; a sequence is per-position
    (length-checked). A negative cap raises ``ValueError``. Shared by :py:func:`t3svd` and the
    elementwise-multiply (``t3m``) backends so a scalar like ``max_tt_ranks=4`` works the same everywhere.
    '''
    if spec is None:
        return (None,) * length
    if isinstance(spec, (int, np.integer)):
        spec = (int(spec),) * length
    spec = tuple(spec)
    if len(spec) != length:
        raise ValueError(
            'max-rank sequence has length %d, expected %d' % (len(spec), length))
    require_nonnegative(who, [(name, cap) for cap in spec if cap is not None])
    return spec


def t3_ranks(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='tucker_ranks', value='(n[0],...,n[d-1])')],
    Annotated[Tuple[int, ...], Spec(name='tt_ranks',     value='(r[0],...,r[d])')],
]:
    """The ranks of a Tucker tensor train, read off its cores: the sizes of its Tucker edges and of its bonds, the two
    boundary legs included.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> x = ((np.ones((2, 5)), np.ones((3, 6))), (np.ones((1, 2, 4)), np.ones((4, 3, 1))))
    >>> print(ranks.t3_ranks(x))
    ((2, 3), (1, 4, 1))
    """
    s = match_types(t3_ranks, locals())
    return tuple(s['n']), tuple(s['r'])


def compute_minimal_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
        use_jax:  bool = False,                                         # jax arrays for array ranks
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],  # the minimal Tucker ranks, in the form of tucker_ranks
    Union[
        Annotated[Tuple[int, ...], Spec(name='tt ranks', value='(q[0],...,q[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],  # the minimal TT ranks, in the form of tucker_ranks
]:
    '''Find minimal ranks for a generic Tucker tensor train with a given structure.

    The boundary legs are legs of the tensor: they keep their sizes, and the bonds next to them are bounded by them
    (:doc:`/boundary_legs`).

    With ``sharing`` (one hashable group label per mode --
    :py:func:`~t3toolbox.backend.algebra.sharing.validate_sharing`),
    minimality is with respect to Tucker factors tied within each group: Tucker reductions apply
    group-wide, and the per-mode ceiling ``n_i <= min(N_i, rL_i*rR_i)`` is replaced by the group
    ceiling

        ``n_g <= min(N_g, sum_{i in g} min(N_g, rL_i*rR_i))``

    re-evaluated at every group-mode visit of the left-to-right phase. A shared basis column is
    useless only if it is useless for EVERY mode of the group, so the per-mode ceilings ADD across
    the group and ``n_g`` may legitimately exceed ``rL_i*rR_i`` at individual modes -- the unshared
    reduction applied to a shared structure clips such ranks and unties the group. The result equals
    the generic dense edge-cut ranks of a tied T3 (group Tucker rank = the rank of the concatenated
    matricization ``[X_(i1)|...|X_(ik)]``), and a single pass reaches the fixed point -- a second
    pass changes nothing (asserted property-based in the tests, per the single-pass theorem's
    sensitivity to the phase ordering). Input Tucker ranks must already be equal within each group
    (structural error otherwise -- an unequal proposal is not a shared rank vector).
    ``sharing=None`` or an all-singleton partition is the existing unshared reduction exactly.
    '''
    s = match_types(compute_minimal_ranks, locals())
    sharing = None if sharing is None else tuple(sharing)
    d, shape = s['d'], s['N']
    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups
        # trivial partition -> the unshared sweep below (identical: singleton ceilings reduce per-mode)

    xnp, _, _ = get_backend(False, use_jax or tree_contains_jax((tucker_ranks, tt_ranks)))

    is_sequence = isinstance(tucker_ranks, Sequence)

    tucker_ranks = xnp.array(tucker_ranks)
    tt_ranks = xnp.array(tt_ranks)
    if tucker_ranks.shape[1:] != tt_ranks.shape[1:]:
        raise ValueError('compute_minimal_ranks: tucker_ranks have the stack %s and tt_ranks the stack %s; give both as '
                         'integers, or both as arrays with one stack' % (tucker_ranks.shape[1:], tt_ranks.shape[1:]))

    if groups is not None:
        for group in sharing_module.nontrivial_groups(groups):
            for jj in group[1:]:
                if not is_traced(tucker_ranks) and not np.array_equal(np.asarray(tucker_ranks[group[0]]), np.asarray(tucker_ranks[jj])):
                    raise ValueError(
                        'input Tucker ranks must be equal within a sharing group (an unequal proposal '
                        'is not a shared rank vector); group %r has unequal ranks at modes %d and %d'
                        % (group, group[0], jj))

    new_tucker_ranks   = list(tucker_ranks)
    new_tt_ranks       = list(tt_ranks)

    for ii in range(d):
        new_tucker_ranks[ii] = xnp.minimum(new_tucker_ranks[ii], shape[ii])

    for ii in range(d-1, 0, -1):
        n   = new_tucker_ranks[ii]
        rL  = new_tt_ranks[ii]
        rR  = new_tt_ranks[ii+1]

        new_tt_ranks[ii] = xnp.minimum(rL, n*rR)

    if groups is None:
        for ii in range(d):
            n   = new_tucker_ranks[ii]
            rL  = new_tt_ranks[ii]
            rR  = new_tt_ranks[ii+1]

            n = xnp.minimum(n, rL*rR)
            if ii < d - 1:     # the boundary leg keeps its size: it bounds its bond, not the reverse
                rR = xnp.minimum(rR, rL*n)
            new_tucker_ranks[ii] = n
            new_tt_ranks[ii+1] = rR
    else:
        # Left-to-right phase, Tucker step BEFORE TT step at each core (the single-pass theorem
        # depends on this ordering): a group mode re-evaluates the group ceiling with the CURRENT
        # bond ranks and assigns the cap group-wide; the TT step is the standard per-mode cap.
        mode_group = {ii: group for group in groups for ii in group}
        for ii in range(d):
            group = mode_group[ii]
            N_g = shape[ii]
            ceiling = xnp.minimum(N_g, new_tt_ranks[group[0]] * new_tt_ranks[group[0] + 1])
            for jj in group[1:]:
                ceiling = ceiling + xnp.minimum(N_g, new_tt_ranks[jj] * new_tt_ranks[jj + 1])
            n_g = xnp.minimum(new_tucker_ranks[ii], xnp.minimum(N_g, ceiling))
            for jj in group:
                new_tucker_ranks[jj] = n_g
            if ii < d - 1:     # the boundary leg keeps its size
                new_tt_ranks[ii+1] = xnp.minimum(new_tt_ranks[ii+1], new_tt_ranks[ii] * n_g)

    if is_sequence:
        new_tucker_ranks = tuple(int(n) for n in new_tucker_ranks)
        new_tt_ranks = tuple(int(r) for r in new_tt_ranks)
    else:
        new_tucker_ranks = xnp.array(new_tucker_ranks)
        new_tt_ranks = xnp.array(new_tt_ranks)

    return new_tucker_ranks, new_tt_ranks


def manifold_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],  # the boundary ranks are kept
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
        who:      Optional[str] = None,                                 # the caller named in the warning; None: this function

        old_tucker_ranks: Optional[Union[
            Annotated[Sequence[int], Spec(value='(old_n[0],...,old_n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ]] = None,  # those of a point that is taken to larger ranks: no rank is lowered below its own; None: no such point
        old_tt_ranks: Optional[Union[
            Annotated[Sequence[int], Spec(value='(old_r[0],...,old_r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ]] = None,
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='tt ranks', value='(q[0],...,q[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
]:  # the ranks given if some manifold has them, else the largest within them that one has, or the old ranks where these are larger
    '''The ranks of the manifold that a point is taken to when these ranks are asked for: the ranks themselves where they are minimal,
    and otherwise :py:func:`compute_minimal_ranks` of them, with a ``RuntimeWarning`` that names both. Rank continuation raises
    every rank by the same amount, and near the ends of the chain that asks for more than the modes allow.

    The ranks of a point need not be minimal, and a point does not fit in ranks below its own. Given them, as ``old_tucker_ranks`` and
    ``old_tt_ranks``, no rank is lowered below the old one there. A rank that is asked for below the old one is not raised.

    Examples
    --------
    >>> from t3toolbox.backend.algebra.ranks import manifold_ranks
    >>> manifold_ranks((5, 6, 7), (3, 4, 3), (1, 3, 3, 1))
    ((3, 4, 3), (1, 3, 3, 1))
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter('always')
    ...     print(manifold_ranks((3, 6, 7), (5, 5, 5), (1, 5, 5, 1)))
    ((3, 5, 5), (1, 3, 5, 1))
    >>> print(caught[0].message)
    manifold_ranks: no manifold of tensors of shape (3, 6, 7) has the Tucker ranks (5, 5, 5) and TT ranks (1, 5, 5, 1); using (3, 5, 5) and (1, 3, 5, 1), the largest within them.

    From a point whose last bond has rank 5 beside a Tucker rank 3:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter('ignore')
    ...     print(manifold_ranks((5, 6, 7), (4, 4, 4), (1, 4, 6, 1)))
    ...     print(manifold_ranks((5, 6, 7), (4, 4, 4), (1, 4, 6, 1), old_tucker_ranks=(3, 3, 3), old_tt_ranks=(1, 3, 5, 1)))
    ((4, 4, 4), (1, 4, 4, 1))
    ((4, 4, 4), (1, 4, 5, 1))
    '''
    match_types(manifold_ranks, locals())
    tucker, tt = compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=sharing)
    within = 'the largest within them'
    if old_tucker_ranks is not None and old_tt_ranks is not None:
        kept = tuple(np.maximum(low, np.minimum(asked, old))                                 # not below the old, nor above the asked
                     for low, asked, old in ((tucker, tucker_ranks, old_tucker_ranks), (tt, tt_ranks, old_tt_ranks)))
        if not (np.array_equal(kept[0], np.asarray(tucker)) and np.array_equal(kept[1], np.asarray(tt))):
            tucker, tt = kept if np.ndim(tucker_ranks) > 1 else (tuple(int(k) for k in r) for r in kept)
            within = 'lowered no further than the old ranks'
    if np.array_equal(np.asarray(tucker), np.asarray(tucker_ranks)) and np.array_equal(np.asarray(tt), np.asarray(tt_ranks)):
        return tucker_ranks, tt_ranks
    show = lambda r: np.asarray(r).tolist() if np.ndim(r) > 1 else tuple(int(k) for k in r)
    warnings.warn('%s: no manifold of tensors of shape %s has the Tucker ranks %s and TT ranks %s; using %s and %s, %s.'
                  % (who or 'manifold_ranks', tuple(shape), show(tucker_ranks), show(tt_ranks), show(tucker), show(tt), within),
                  RuntimeWarning, stacklevel=3)
    return tucker, tt


def oversampled_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        p:        int,                                                  # the rank increment, p >= 0
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='Tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='TT ranks', value='(q[0],...,q[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
]:  # tuples if tucker_ranks and tt_ranks both are sequences, else arrays
    '''Oversampled working ranks: ``+p`` on every Tucker rank and interior bond, structurally minimal,
    never below the input.

    Returns the elementwise maximum of the input ranks and
    ``compute_minimal_ranks(shape, n + p, (1, r1 + p, ..., r(d-1) + p, 1), sharing)``, where an open end keeps
    ``r0`` or ``rd`` in place of its 1. The reduction is the
    structural one (integer arithmetic, no SVD), with the shared notion under ``sharing``, so a sharing group
    keeps one Tucker rank. Consequences, all structural:

    * a minimal input gives a minimal output (the reduction is monotone, so the maximum is the reduced
      ``+p`` ranks), and ``p = 0`` returns a minimal input unchanged;
    * the output is never below the input -- a non-minimal input keeps its slack, so a working structure
      built from these ranks never undercuts the structure it oversamples.

    This is the one home of the working-rank rule of the augmented start (iterate at the oversampled ranks,
    then truncate to the target). Integer sequences give Python-int tuples. integer arrays ``(d,)+C`` /
    ``(d+1,)+C`` -- ranks per stack element, as :py:func:`compute_minimal_ranks` takes them -- give integer
    arrays of the same shapes, every element its own sequence call. The boundary legs keep their sizes, and bound the bonds next to them. A
    negative or non-integer ``p`` is a ``ValueError``, as are wrong lengths and arrays of different stacks;
    non-integer ranks are a ``TypeError``.

    Examples
    --------
    ``+p`` where the structure has room for it, capped where it does not (``N0 = 3``; the last interior bond
    is capped by ``N2 = 4`` through the boundary bond):

    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> ranks.oversampled_ranks((3, 10, 4), (2, 3, 2), (1, 2, 2, 1), 1)
    ((3, 4, 3), (1, 3, 3, 1))
    >>> ranks.oversampled_ranks((3, 10, 4), (2, 3, 2), (1, 2, 2, 1), 5)
    ((3, 8, 4), (1, 3, 4, 1))

    ``p = 0`` returns a minimal input unchanged, and a non-minimal input keeps its slack (here Tucker rank 5
    at ``N0 = 3``) -- the output is never below the input:

    >>> ranks.oversampled_ranks((3, 10, 4), (2, 3, 2), (1, 2, 2, 1), 0)
    ((2, 3, 2), (1, 2, 2, 1))
    >>> ranks.oversampled_ranks((3, 10, 4), (5, 3, 2), (1, 2, 2, 1), 1)
    ((5, 4, 3), (1, 3, 3, 1))

    With sharing, a group keeps one Tucker rank. Modes 0 and 2 tied: the group ceiling adds the per-mode
    ceilings, so the tied rank grows to 3 although mode 0's bond product is ``1 * 2``; unshared, the same
    input grows only to 2 there:

    >>> ranks.oversampled_ranks((8, 3, 8), (2, 1, 2), (1, 1, 1, 1), 1, sharing=('a', 'b', 'a'))
    ((3, 2, 3), (1, 2, 2, 1))
    >>> ranks.oversampled_ranks((8, 3, 8), (2, 1, 2), (1, 1, 1, 1), 1)
    ((2, 2, 2), (1, 2, 2, 1))

    Ranks per stack element (columns of ``(d,)+C`` arrays, here ``C = (2,)``) are oversampled element by element:

    >>> import numpy as np
    >>> tucker, tt = ranks.oversampled_ranks((3, 10, 4), np.array([[2, 2], [3, 5], [2, 1]]),
    ...                                      np.array([[1, 1], [2, 2], [2, 1], [1, 1]]), 1)
    >>> print(tucker.tolist(), tt.tolist())
    [[3, 3], [4, 6], [3, 2]] [[1, 1], [3, 3], [3, 2], [1, 1]]
    >>> print(ranks.oversampled_ranks((3, 10, 4), (2, 5, 1), (1, 2, 1, 1), 1))     # the second column alone
    ((3, 6, 2), (1, 3, 2, 1))
    '''
    s = match_types(oversampled_ranks, locals())
    sharing = None if sharing is None else tuple(sharing)
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p < 0:
        raise ValueError('oversampled_ranks: p must be a non-negative int, got %r' % (p,))
    p = int(p)
    if isinstance(tucker_ranks, Sequence) and isinstance(tt_ranks, Sequence):
        tucker_ranks, tt_ranks = s['n'], s['r']

        plus_tucker = tuple(n + p for n in tucker_ranks)
        plus_tt = tt_ranks[:1] + tuple(r + p for r in tt_ranks[1:-1]) + tt_ranks[-1:]
        min_tucker, min_tt = compute_minimal_ranks(shape, plus_tucker, plus_tt, sharing=sharing)
        return (tuple(max(a, b) for a, b in zip(tucker_ranks, min_tucker)),
                tuple(max(a, b) for a, b in zip(tt_ranks, min_tt)))

    xnp = mask_numpy(tucker_ranks, tt_ranks)
    tucker_ranks, tt_ranks = xnp.asarray(tucker_ranks), xnp.asarray(tt_ranks)
    if tucker_ranks.shape[1:] != tt_ranks.shape[1:]:                  # one a sequence, the other an array with a stack
        raise ValueError('oversampled_ranks: tucker_ranks has the shape %s and tt_ranks the shape %s; they share one '
                         'stack C, (d,)+C and (d+1,)+C.' % (tucker_ranks.shape, tt_ranks.shape))

    plus_tucker = tucker_ranks + p
    plus_tt = xnp.concatenate([tt_ranks[:1], tt_ranks[1:-1] + p, tt_ranks[-1:]], axis=0)
    min_tucker, min_tt = compute_minimal_ranks(shape, plus_tucker, plus_tt, sharing=sharing)
    return xnp.maximum(tucker_ranks, min_tucker), xnp.maximum(tt_ranks, min_tt)


def numerical_rank(
        singular_values:  Annotated[NDArray, Spec(shape='(k,)')],  # nonnegative, descending
        rtol:             Optional[float] = None,                  # relative to ||singular_values||
        atol:             Optional[float] = None,
) -> int:
    '''The numerical rank of a matrix with singular values ``s``: the least ``r`` whose tail ``||s[r:]||`` is below ``max(atol, rtol * ||s||)``.

    This is the rank to which :py:func:`~t3toolbox.backend.base.linalg.truncated_svd` truncates. It is at least 1, also for a matrix of zeros. Without a
    tolerance it is ``k``.

    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ranks import numerical_rank
    >>> s = np.array([4.0, 3.0, 0.4, 0.3])                                 # ||s|| is about 5, and the last two have norm 0.5
    >>> print(numerical_rank(s, atol=0.45), numerical_rank(s, atol=0.55), numerical_rank(s, rtol=0.11), numerical_rank(0 * s, rtol=0.11))
    3 2 2 1
    '''
    s = np.asarray(singular_values, dtype=float)
    if (rtol is None and atol is None) or s.size == 0:
        return s.size
    tails = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1])           # tails[r] = ||s[r:]||
    if tails[0] == 0.0:
        return 1
    return max(1, int(np.sum(tails >= max(atol or 0.0, (rtol or 0.0) * tails[0]))))


def _edge_condition_number(
        singular_values: Annotated[NDArray, Spec(shape='(k,)')],  # nonnegative, descending
) -> float:  # sigma_1 / sigma_k, with degenerate-edge conventions (see below)
    s = np.asarray(singular_values, dtype=float)
    if s.size == 0:
        return 1.0
    s_max = float(s.max())
    s_min = float(s.min())
    if s_max <= 0.0:   # entire edge ~ zero (e.g. the zero tensor): trivial, treat as well conditioned
        return 1.0
    if s_min <= 0.0:   # rank-deficient edge (sigma_1 > 0, sigma_k ~ 0): worst-conditioned, never grow it
        return float(np.inf)
    return s_max / s_min


def edge_condition_numbers(
        tucker_singular_values:  Annotated[Sequence[NDArray], Spec(len='p', elm_shape='(n[i],)')],  # each descending
        tt_singular_values:      Annotated[Sequence[NDArray], Spec(len='q', elm_shape='(r[i],)')],  # each descending
) -> Tuple[
    Annotated[Tuple[float, ...], Spec(len='p')],  # the Tucker edge condition numbers
    Annotated[Tuple[float, ...], Spec(len='q')],  # the TT edge condition numbers
]:
    '''Edge condition numbers ``kappa_i = sigma_{i,1} / sigma_{i,r_i}`` of the matricizations and unfoldings.

    The ratio of the largest to the smallest *retained* singular value on each Tucker matricization and each
    TT unfolding, as returned by the implicit T3-SVD (:py:meth:`TuckerTensorTrain.t3svd`): ``p = d`` and
    ``q = d+1`` there, and the two length-1 boundary TT bonds give ``1.0``. Each edge is taken on its own, so the
    two sequences may have any lengths. Degenerate-edge conventions keep the value defined on any
    iterate (including the zero tensor): an all-zero edge -> ``1.0``; a rank-deficient edge -> ``+inf``.
    '''
    match_types(edge_condition_numbers, locals())
    kappa_tucker = tuple(_edge_condition_number(s) for s in tucker_singular_values)
    kappa_tt     = tuple(_edge_condition_number(s) for s in tt_singular_values)
    return kappa_tucker, kappa_tt


def _grow_capped_edges(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Tuple[int, ...], Spec(value='(n[0],...,n[d-1])')],  # the current ranks
        tt_ranks:      Annotated[Tuple[int, ...], Spec(value='(r[0],...,r[d])')],    # the current ranks
        candidates: Annotated[
            Sequence[Tuple[float, int, int]], Spec(len='k')
        ],  # each (kappa, kind, index): kind 0 a Tucker mode, 1 a TT bond

        n_chunk:   int,                                                  # the increment of a grown edge
        max_grow:  int,                                                  # >= 1; the most edges grown
        sharing:   Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a kind-0 candidate is a whole group
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(value='(m[0],...,m[d-1])')],  # the new Tucker ranks
    Annotated[Tuple[int, ...], Spec(value='(q[0],...,q[d])')],    # the new TT ranks
]:
    '''Grow up to ``max_grow`` of the candidate edges, best-conditioned (smallest kappa) first, taking
    each only if it survives useless-rank removal -- so a structurally-capped edge is skipped and the
    next candidate tried. Ties break deterministically (kappa, then Tucker before TT, then index).
    With ``sharing``, a kind-0 candidate (indexed by the group's first mode) is a whole sharing group:
    it counts as ONE candidate, the increment applies group-wide, and the cleanup is the shared
    useless-rank removal.
    '''
    mode_group = None
    if sharing is not None:
        groups = sharing_module.validate_sharing(sharing, shape)
        mode_group = {ii: group for group in groups for ii in group}
    tucker = list(tucker_ranks)
    tt = list(tt_ranks)
    grown = 0
    for _, kind, index in sorted(candidates):   # ascending (kappa, kind, index)
        if grown >= max_grow:
            break
        trial_tucker = list(tucker)
        trial_tt = list(tt)
        if kind == 0:
            for jj in (mode_group[index] if mode_group is not None else (index,)):
                trial_tucker[jj] += n_chunk
        else:
            trial_tt[index] += n_chunk
        clean_tucker, clean_tt = compute_minimal_ranks(shape, tuple(trial_tucker), tuple(trial_tt),
                                                       sharing=sharing)
        if (tuple(clean_tucker), tuple(clean_tt)) != (tuple(tucker), tuple(tt)):
            tucker, tt = list(clean_tucker), list(clean_tt)   # this edge actually grew -> keep it
            grown += 1
    return tuple(tucker), tuple(tt)


def compute_continuation_ranks(
        shape:                   Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_singular_values:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(n[i],)')],    # each descending
        tt_singular_values:      Annotated[Sequence[NDArray], Spec(len='d+1', elm_shape='(r[i],)')],  # each descending

        tau:          float = 10.0,          # grow edge i only if kappa_i < kappa_max / tau  (tau > 1)
        n_chunk:      int = 1,               # rank increment added to each grown edge
        kappa_guard:  float = 1e12,          # absolute safety cap: never grow an edge with kappa_i >= this
        max_grow:     Optional[int] = None,  # cap on #edges grown per call (None = all eligible)

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(value='(m[0],...,m[d-1])')],  # the new Tucker ranks
    Annotated[Tuple[int, ...], Spec(value='(q[0],...,q[d])')],    # the new TT ranks
]:
    '''Rank-continuation update: choose new ranks from the current iterate's matricization and unfolding singular values.

    Grow only the *well-conditioned* edges -- those a factor ``tau`` below the
    worst-conditioned edge -- so the increases bring all edges toward comparable conditioning::

        n_i' = n_i + n_chunk  if kappa^Tucker_i < kappa_max / tau  else n_i
        r_i' = r_i + n_chunk  if kappa^TT_i     < kappa_max / tau  else r_i

    with ``kappa_max`` the largest condition number (:py:func:`edge_condition_numbers`) of the edges that can grow: the
    Tucker edges and the interior bonds. An edge whose last singular value is zero has an infinite condition number. It is then the
    worst edge, as it is where rounding makes that value tiny instead: it does not grow, and every other edge below ``kappa_guard`` does.
    The boundary legs ``r_0, r_d`` keep their sizes, and their conditioning is not compared with (:doc:`/boundary_legs`). Their two
    spectra are read for their lengths only, which are taken as the legs' sizes: give each the length of its leg (a T3-SVD reports fewer
    values at a leg that is wider than the network can fill; pad those with zeros).

    The current ranks ``n_i = len(tucker_singular_values[i])`` and ``r_i = len(tt_singular_values[i])``
    are read off the provided singular values. These are meant to be the spectra of one tensor: those of ``t3svd()`` with no
    truncation. To go on from the numerical ranks at a tolerance, cut each of them to its :py:func:`numerical_rank`, the two legs excepted. (A
    truncating ``t3svd`` reports the spectra of the tensor as truncated so far, a different one at each edge.) If these ranks are not
    minimal, as can happen when each edge is cut on its own, their minimal part (:py:func:`compute_minimal_ranks`) is what the rule starts from.

    .. warning::
        **Do not pass uniform (``ut3svd``) singular values here.** This is a ragged, host-side function
        and it infers the current ranks from ``len(s[i])``. Uniform spectra are padded to the supercore's
        *nominal* rank, so every ``len`` is the padded width rather than the true rank, and the padding
        zeros make ``kappa_i`` infinite -- the call type-checks and returns silently wrong ranks (in a
        measured case ``((2,2,2),(1,2,2,1))`` where the truth was ``((3,3,3),(1,3,3,1))``, i.e. a
        spurious "stop continuing"). Rank continuation is deliberately a ragged-layer activity: run the
        bookkeeping on the ragged point and drop into the uniform layer only for the fit itself
        (``docs/rank_continuation.md``, "On the uniform layer"), or call
        :py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks`, which reads the spectra through the masks.

    Proposed ranks are then de-degenerated by
    :py:func:`compute_minimal_ranks` (removal of useless rank: shape and ranks only, no
    linear algebra); if that leaves the ranks unchanged (every edge already comparably conditioned, or
    all increases removed) every (below-guard) rank is bumped by ``n_chunk`` and re-cleaned, so
    continuation makes progress unless the structure is already maximal.

    **Absolute conditioning guard** (``kappa_guard``, a numerical safety net distinct from the relative
    ``tau`` rule): an edge is grown only if ``kappa_i < kappa_guard`` as well -- so an edge that is well
    conditioned *relative to a catastrophic edge* but ill conditioned *in absolute terms* is still
    frozen. If **no** edge is below the guard (every growable edge is extremely ill conditioned or
    rank-deficient), nothing grows -- the caller's signal to stop the whole continuation. The default ``1e12`` is large: it should fire only on genuine
    near-degeneracy, never during a well-behaved fit. (Nothing grows either when the structure is already maximal;
    both mean "stop". The caller can call :py:func:`edge_condition_numbers` to tell the two apart for reporting.)
    When nothing grows, the current ranks are returned: the lengths of the spectra, if these are minimal.

    **Edges per round** (``max_grow``): ``None`` (default) grows *every* eligible edge at once -- the
    Section 5.4.1 rule. An integer ``k`` grows only the ``k`` **best-conditioned** eligible edges that
    survive useless-rank removal (greedy, smallest condition number first, skipping a structurally-capped
    edge for the next candidate). ``max_grow=1`` is **one edge at a time** (the ``tau -> infinity``
    intent, made robust against the spectrum-dependence and structural caps that make a large ``tau``
    unreliable); pair it with ``tau=1.0`` to grow the single best-conditioned edge each round regardless
    of the conditioning spread. The uniform-bump fallback is **not** capped by ``max_grow``, so
    continuation can still escape a degenerate start (e.g. all-ones, where no *single* edge can grow --
    a Tucker rank and its neighboring bond must grow together).

    Typical values are ``tau = 10.0`` and ``n_chunk = 1``. Pure host arithmetic on ranks
    (structure), hence numpy-only -- a between-solves decision, never inside a jit trace.

    With ``sharing`` (one hashable group label per mode --
    :py:func:`~t3toolbox.backend.algebra.sharing.validate_sharing`), a sharing group's Tucker edges are ONE
    edge: the group modes must carry the IDENTICAL spectrum (the group spectrum ``s_g``, as the
    grouped ``t3svd`` reports at every group mode; a mismatch raises -- unequal spectra are not a
    shared spectrum family), the group contributes one ``kappa_g = s_g[0]/s_g[-1]`` to the pool, one
    growth decision applies group-wide (``kappa_guard`` guards ``kappa_g``; ``max_grow`` counts the
    group as ONE candidate; the uniform-bump fallback bumps the group once), and useless-rank
    removal is the shared one (:py:func:`compute_minimal_ranks` with ``sharing`` -- the group
    ceiling, so a shared rank is never clipped to a single mode's local ceiling).

    ``s_g`` is representation-independent -- the singular values of the concatenated matricization
    ``[T_(i1)|...|T_(ik)]``, equivalently the Jacobian spectrum of a gauged tied motion of the
    shared factor (see :py:class:`~t3toolbox.backend.algebra.sharing.SharedFrameData`) -- so ``kappa_g``
    is exactly the conditioning of the tied Tucker subproblem, playing the same role the per-edge
    condition number plays for unshared edges in Section 5.4.1. It is never worse than the group's
    worst per-mode condition number, and can be far better (under tying, a direction is
    well-determined if SOME mode of the group informs it); the ``sqrt(k)`` scale inflation of
    ``s_g`` cancels in every ratio, so group and singleton edges compete fairly in one pool.
    Cf. Molozhavenko & Rakhuba (2026, SF-ETT); the shared-factor format originates with SF-Tucker
    (Peshekhonov, Arzhantsev & Rakhuba, 2024).
    '''
    s = match_types(compute_continuation_ranks, locals())
    sharing = None if sharing is None else tuple(sharing)
    if not (max_grow is None or max_grow >= 1):
        raise ValueError('compute_continuation_ranks: max_grow must be None or >= 1; got %r' % (max_grow,))
    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups
        # trivial partition -> the per-mode logic below (identical: every group is one mode)

    d = s['d']
    if groups is not None:
        for group in sharing_module.nontrivial_groups(groups):
            for jj in group[1:]:
                if not np.array_equal(np.asarray(tucker_singular_values[group[0]]),
                                      np.asarray(tucker_singular_values[jj])):
                    raise ValueError(
                        'sharing group %r: modes %d and %d carry different Tucker spectra -- a shared '
                        'group has ONE spectrum s_g (t3svd(sharing=...) reports it at every group '
                        'mode); pass the grouped t3svd singular values' % (group, group[0], jj))

    # the current ranks: the lengths of the spectra, without useless rank (numerical ranks can have some)
    tucker_ranks, tt_ranks = compute_minimal_ranks(shape, s['n'], s['r'], sharing=sharing)
    kappa_tucker, kappa_tt = edge_condition_numbers([ss[:n] for ss, n in zip(tucker_singular_values, tucker_ranks)],
                                                    [ss[:r] for ss, r in zip(tt_singular_values, tt_ranks)])
    kappa_max = max(kappa_tucker + kappa_tt[1:-1])        # not the boundary legs, which never grow; may be +inf
    threshold = kappa_max / tau

    # An edge is eligible only if it is well conditioned relative to the worst edge (the Section 5.4.1
    # rule) AND below the absolute safety guard; boundary TT bonds (i in {0, d}) are structural, never grow.
    grow_tucker = tuple(kappa_tucker[i] < threshold and kappa_tucker[i] < kappa_guard
                        for i in range(d))
    grow_tt = tuple((0 < i < d) and kappa_tt[i] < threshold and kappa_tt[i] < kappa_guard
                    for i in range(d + 1))

    if max_grow is None:
        # per-mode decisions are group-consistent for free: group modes carry the identical spectrum,
        # hence identical kappa and identical grow verdicts -- the increment applies group-wide
        proposed_tucker = tuple(n + n_chunk if grow_tucker[i] else n for i, n in enumerate(tucker_ranks))
        proposed_tt     = tuple(r + n_chunk if grow_tt[i]     else r for i, r in enumerate(tt_ranks))
        new_tucker, new_tt = compute_minimal_ranks(shape, proposed_tucker, proposed_tt,
                                                   sharing=sharing,  # useless-rank removal
                                                   )
    else:
        if groups is None:
            eligible_tucker = [(kappa_tucker[i], 0, i) for i in range(d) if grow_tucker[i]]
        else:
            # one candidate per GROUP (indexed by its first mode; a group is one edge) -- the greedy
            # trials the group-wide increment, so max_grow counts the group as one
            eligible_tucker = [(kappa_tucker[g[0]], 0, g[0]) for g in groups if grow_tucker[g[0]]]
        eligible = eligible_tucker + [(kappa_tt[i], 1, i) for i in range(d + 1) if grow_tt[i]]
        new_tucker, new_tt = _grow_capped_edges(shape, tucker_ranks, tt_ranks, eligible, n_chunk,
                                                max_grow, sharing=sharing)

    if tuple(new_tucker) == tucker_ranks and tuple(new_tt) == tt_ranks:
        # Nothing grew by the rule -> uniform-bump fallback over every below-guard edge (NOT capped by
        # max_grow: this is the "edges comparably conditioned / get off the ground" escape, and from a
        # degenerate start no single edge can grow). If no edge is below the guard the bump is empty ->
        # ranks return unchanged -> the caller stops (the safety stop). Boundary bonds are held fixed.
        bump_tucker = tuple(n + n_chunk if kappa_tucker[i] < kappa_guard else n
                            for i, n in enumerate(tucker_ranks))   # group modes bump together (equal kappa)
        bump_tt = tuple(r + n_chunk if (0 < i < d and kappa_tt[i] < kappa_guard) else r
                        for i, r in enumerate(tt_ranks))
        new_tucker, new_tt = compute_minimal_ranks(shape, bump_tucker, bump_tt, sharing=sharing)

    return new_tucker, new_tt


def compute_raw_sweep_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        cap_tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(cn[0],...,cn[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        cap_tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(cr[0],...,cr[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
        use_jax:  bool = False,                                         # jax arrays for array ranks


        assume_orthogonal: bool = False,  # no orthogonalization before the pass, as in t3svd
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],  # the Tucker ranks the sweep gives, in the form of tucker_ranks
    Union[
        Annotated[Tuple[int, ...], Spec(name='tt ranks', value='(q[0],...,q[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],  # the TT ranks the sweep gives, in the form of tucker_ranks
]:
    '''Ranks the T3-SVD sweep produces under hard rank caps -- i.e. the ranks ``t3svd`` returns (it does
    not minimize; see :py:func:`rank_adjustment_sweep`). The sweep is down-orthogonalize,
    right-orthogonalize, then a left-to-right pass that caps each Tucker/TT edge: at each mode the SVD
    keeps ``min(structural rank, cap)``, so a downstream cap can leave an upstream rank above the
    structural minimum (non-minimal -- see :py:func:`compute_minimal_ranks`). The caps enter the forward
    pass via the pre-capped ranks. (Uniform ``ut3svd`` builds its output masks from
    these ranks.) With ``assume_orthogonal`` the two orthogonalizations are skipped, and with them the
    ranks they drop: these are the ranks of the left-to-right pass alone.

    With ``sharing`` (a partition with a real group), the predicted ranks are those of the TWO-PHASE
    grouped sweep (``_t3svd_shared`` / its uniform twin), which is a different pipeline: TT-bond
    rounding first (capped), then a lossless right sweep, then all Tucker truncations at once (each
    group keeps ``min(n_g, sum_{i in g} rL_i*rR_i, cap)`` of its concatenation -- the structural size
    of the group SVD, assigned group-wide), then a lossless left re-orthogonalization that can shrink
    bonds against the reduced Tucker ranks. Verified == the ragged grouped ``t3svd`` output ranks over
    randomized structures/caps. Input Tucker ranks and caps must be equal within each group
    (structural error otherwise). ``sharing=None`` or an all-singleton partition is the unshared
    recurrence above.

    A boundary leg keeps its size and is never truncated, as in ``t3svd`` (:doc:`/boundary_legs`).
    '''
    s = match_types(compute_raw_sweep_ranks, locals())
    sharing = None if sharing is None else tuple(sharing)
    d, shape = s['d'], s['N']
    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups

    xnp, _, _ = get_backend(False, use_jax or tree_contains_jax((tucker_ranks, tt_ranks, cap_tucker_ranks, cap_tt_ranks)))

    is_sequence = isinstance(tucker_ranks, Sequence)
    tucker_ranks = xnp.array(tucker_ranks)
    tt_ranks = xnp.array(tt_ranks)
    cap_tucker_ranks = xnp.array(cap_tucker_ranks)
    cap_tt_ranks = xnp.array(cap_tt_ranks)

    if groups is not None:
        for group in sharing_module.nontrivial_groups(groups):
            for jj in group[1:]:
                for name, arr in (('Tucker ranks', tucker_ranks), ('Tucker rank caps', cap_tucker_ranks)):
                    if not is_traced(arr) and not np.array_equal(np.asarray(arr[group[0]]), np.asarray(arr[jj])):
                        raise ValueError(
                            'input %s must be equal within a sharing group (one shared rank per group); '
                            'group %r differs at modes %d and %d' % (name, group, group[0], jj))

    n = list(tucker_ranks)
    r = list(tt_ranks)

    if not assume_orthogonal:
        for ii in range(d):
            n[ii] = xnp.minimum(n[ii], shape[ii])          # down-orthogonalize: n_i <= N_i

    rd = r[-1]                                              # the right boundary leg is never truncated
    if not assume_orthogonal:
        for ii in range(d - 1, 0, -1):                      # right-orthogonalize: r_i <- min(r_i, n_i*r_{i+1})
            r[ii] = xnp.minimum(r[ii], n[ii] * r[ii + 1])

    if groups is None:
        for ii in range(d):                                 # L->R sweep, each edge capped
            n[ii] = xnp.minimum(xnp.minimum(n[ii], r[ii] * r[ii + 1]), cap_tucker_ranks[ii])
            r[ii + 1] = xnp.minimum(xnp.minimum(r[ii] * n[ii], r[ii + 1]), cap_tt_ranks[ii + 1])
    else:
        for ii in range(d - 1):                             # phase 1: L->R TT-bond rounding, capped
            r[ii + 1] = xnp.minimum(xnp.minimum(r[ii + 1], r[ii] * n[ii]), cap_tt_ranks[ii + 1])
        for ii in range(d - 1, 0, -1):                      # phase 2: lossless right sweep (collect)
            r[ii] = xnp.minimum(r[ii], n[ii] * r[ii + 1])
        for group in groups:                                # phase 3: group SVDs of the concatenations
            cols = r[group[0]] * r[group[0] + 1]
            for jj in group[1:]:
                cols = cols + r[jj] * r[jj + 1]
            n_g = xnp.minimum(xnp.minimum(n[group[0]], cols), cap_tucker_ranks[group[0]])
            for jj in group:
                n[jj] = n_g
        for ii in range(d - 1):                             # phase 4: lossless left re-orthogonalization
            r[ii + 1] = xnp.minimum(r[ii + 1], r[ii] * n[ii])
    r[-1] = rd

    if is_sequence:
        return tuple(int(v) for v in n), tuple(int(v) for v in r)
    return xnp.array(n), xnp.array(r)


def compute_orthogonal_representation_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        use_jax: bool = False,  # not read
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='down_ranks', value='(nD[0],...,nD[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='up_ranks', value='(nU[0],...,nU[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='left_ranks', value='(rL[0],...,rL[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='right_ranks', value='(rR[0],...,rR[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
]:  # in the form of tucker_ranks
    '''The ranks of the frame that the orthogonal representation of a T3 with these ranks has, without computing it.

    The recurrence follows the sweeps of
    :py:func:`~t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations` in their order:

    1. the Tucker cores down: ``nD[i] = min(n[i], N[i])``;
    2. the left sweep, on the T3's own bonds: ``rL[i+1] = min(rL[i] * nD[i], r[i+1])`` for ``i < d-1``;
    3. the right sweep, over the left chain: ``rR[i] = min(rL[i], nD[i] * rR[i+1])`` for ``i >= 1``;
    4. the two end cores, one more step of each sweep: ``rL[d] = min(rL[d-1] * nD[d-1], rR[d])`` and
       ``rR[0] = min(rL[0], nD[0] * rR[1])``;
    5. the up cores: ``nU[i] = min(nD[i], rL[i] * rR[i+1])``.

    The tensor's own boundary legs are ``rL[0] = r[0]`` and ``rR[d] = r[d]``. Each end has a second size, ``rR[0]`` and
    ``rL[d]``, which is smaller than the first only when a leg is wider than the rest of the network can fill
    (:doc:`/boundary_legs`). Host integers; ``use_jax`` is ignored.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> ranks.compute_orthogonal_representation_ranks((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    ((2, 3, 2), (2, 3, 2), (1, 2, 2, 1), (1, 2, 2, 1))

    With wide boundary legs, the last mode's Tucker rank 1 leaves room for only ``2 * 1 = 2`` of the right leg's 5 in
    the left basis at bond ``d``:

    >>> ranks.compute_orthogonal_representation_ranks((5, 6, 7), (3, 4, 1), (2, 3, 2, 5))
    ((3, 4, 1), (3, 4, 1), (2, 3, 2, 2), (2, 3, 2, 5))
    '''
    s = match_types(compute_orthogonal_representation_ranks, locals())
    d, shape = s['d'], s['N']
    xnp = mask_numpy(tucker_ranks, tt_ranks)
    tucker_ranks_arr = xnp.asarray(tucker_ranks)
    tt_ranks_arr = xnp.asarray(tt_ranks)
    stack_shape = tt_ranks_arr.shape[1:]
    one = xnp.ones(stack_shape, dtype=int)
    down = [xnp.minimum(tucker_ranks_arr[i], shape[i]) * one for i in range(d)]
    left = [tt_ranks_arr[i] * one for i in range(d + 1)]
    right_leg = tt_ranks_arr[d] * one
    for i in range(d - 1):                                   # the left sweep, on the T3's own bonds
        left[i + 1] = xnp.minimum(left[i] * down[i], tt_ranks_arr[i + 1])
    left[d] = xnp.minimum(left[d - 1] * down[d - 1], right_leg)
    right = list(left)                                       # the right sweep, over the left chain
    right[d] = right_leg
    for i in range(d - 1, 0, -1):
        right[i] = xnp.minimum(left[i], down[i] * right[i + 1])
    right[0] = xnp.minimum(left[0], down[0] * right[1])
    up = [xnp.minimum(down[i], left[i] * right[i + 1]) for i in range(d)]
    if isinstance(tucker_ranks, Sequence):
        return (tuple(int(n) for n in down), tuple(int(n) for n in up),
                tuple(int(r) for r in left), tuple(int(r) for r in right))
    return xnp.stack(down), xnp.stack(up), xnp.stack(left), xnp.stack(right)

def compute_manifold_dim(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Union[int, Annotated[NDArray, Spec(tags='int', shape='C')]]:  # an int where C = ()
    '''Dimension of the fixed-rank Tucker tensor train manifold for the given structure, one for each element of a stack of ranks.

    Computed from the structurally-minimal ranks (gauge already quotiented). Because the reduction to
    minimal ranks happens here, this is the true tangent-space dimension for **any** structure of the
    given ranks, minimal or not: a rank the rest of the network cannot support adds no tangent
    directions, and passing the non-reduced ranks gives the same answer as passing the reduced ones.

    With ``sharing``, the dimension of the shared-factor manifold (Tucker factors tied within each
    group): the reduction to minimal ranks is the SHARED one (:py:func:`compute_minimal_ranks` with
    ``sharing`` -- the unshared reduction can clip a group rank the group ceiling admits, and the
    formula applied to the clipped ranks miscounts), the TT-core term is unchanged (TT cores are
    never tied), and there is one Stiefel term ``n_g*(N_g - n_g)`` per GROUP instead of per mode.
    Cf. Molozhavenko & Rakhuba (2026), Thm. 5, which proves a single trailing block (and
    over-subtracts by one: the boundary bond ``r_d = 1`` carries no gauge); arbitrary partitions
    are our extension, validated empirically against dense tied-tangent ranks.

    The boundary legs are legs of the tensor: the manifold is that of the tensors with their legs (:doc:`/boundary_legs`).
    '''
    s = match_types(compute_manifold_dim, locals())
    sharing = None if sharing is None else tuple(sharing)
    tucker_ranks, tt_ranks = host_masks((tucker_ranks, tt_ranks), 'compute_manifold_dim', 'ranks')              # the dimension is a Python integer
    if np.ndim(tucker_ranks) > 1:
        n, r = np.asarray(tucker_ranks), np.asarray(tt_ranks)
        dims = np.empty(n.shape[1:], dtype=int)
        for c in np.ndindex(*dims.shape):
            dims[c] = compute_manifold_dim(shape, tuple(map(int, n[(slice(None),) + c])), tuple(map(int, r[(slice(None),) + c])), sharing=sharing)
        return dims
    min_tucker_ranks, min_tt_ranks = compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=sharing)

    num_cores = s['d']
    manifold_dim: int = 0
    for ii in range(num_cores):
        n  = min_tucker_ranks[ii]
        rL = min_tt_ranks[ii]
        rR = min_tt_ranks[ii + 1]
        if ii == num_cores - 1:
            manifold_dim += rL * n * rR
        else:
            manifold_dim += (rL * n - rR) * rR

    if sharing is None:
        groups = tuple((ii,) for ii in range(num_cores))
    else:
        groups = sharing_module.validate_sharing(sharing, shape)
    for group in groups:   # one Stiefel term per group (a singleton group = the standard per-mode term)
        n = min_tucker_ranks[group[0]]
        N = shape[group[0]]
        manifold_dim += (N - n) * n

    return int(manifold_dim)


def has_minimal_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True, per stack element, if the ranks are the minimal ones of :py:func:`compute_minimal_ranks`. With ``sharing``,
    those of a T3 whose factors are tied within each group; ``False`` where the Tucker ranks of a group differ.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> n, r = (4, 4, 3), (1, 2, 2, 1)
    >>> bool(ranks.has_minimal_ranks((6, 6, 4), n, r)), bool(ranks.has_minimal_ranks((6, 6, 4), n, r, sharing=(0, 0, 1)))
    (False, False)
    >>> n = (4, 4, 2)
    >>> bool(ranks.has_minimal_ranks((6, 6, 4), n, r)), bool(ranks.has_minimal_ranks((6, 6, 4), n, r, sharing=(0, 0, 1)))
    (False, True)
    '''
    match_types(has_minimal_ranks, locals())
    xnp = mask_numpy(tucker_ranks, tt_ranks)
    tucker, tt = xnp.asarray(tucker_ranks), xnp.asarray(tt_ranks)
    tied = tucker
    if sharing is not None:                 # the largest in each group: where they differ, one of them is not the minimal one
        for group in sharing_module.validate_sharing(tuple(sharing), shape):
            for i in group:
                tied = with_entry(tied, i, tucker[np.array(group)].max(axis=0))
    min_tucker, min_tt = compute_minimal_ranks(shape, tied, tt, sharing=sharing)
    return xnp.all(tucker == min_tucker, axis=0) & xnp.all(tt == min_tt, axis=0)


def frame_has_minimal_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True, per stack element, if a frame with these (redundant) ranks is structurally minimal.

    Requires the left and right rank stores to agree, each up rank to be ``min(nD, rL*rR)``, the rank that the mode's TT core
    can fill (the down rank itself, but where a group shares a larger one), and the down ranks and the tensors' TT ranks (the left
    ranks at bonds ``0 .. d-1``, the right rank at bond ``d``) to equal the minimal ranks for the shape. At a boundary
    bond the second size, that of the end core's outer leg, is the one the frame of a T3 with these ranks has
    (:py:func:`compute_orthogonal_representation_ranks`): smaller than the leg where the network cannot fill it. With ``sharing``, minimality is the SHARED notion
    (:py:func:`compute_minimal_ranks` with ``sharing``): down ranks must additionally be equal within
    each group (False otherwise -- untied ranks cannot carry tied factors), and the group ceiling
    can keep a rank the per-mode reduction would clip. A diagnostic, never a precondition (minimal
    rank -- shared or not -- is not a correctness precondition for any verified operation, and a
    freshly rank-padded warm start legitimately sits below full shared rank).
    '''
    match_types(frame_has_minimal_ranks, locals())
    xnp = mask_numpy(down_ranks, up_ranks, left_ranks, right_ranks)
    down, up, left, right = (xnp.asarray(m) for m in (down_ranks, up_ranks, left_ranks, right_ranks))
    ends = (right[0] == xnp.minimum(left[0], down[0] * right[1])) & (left[-1] == xnp.minimum(left[-2] * down[-1], right[-1]))
    filled = xnp.all(up == xnp.minimum(down, left[:-1] * right[1:]), axis=0)                         # what each mode's TT core can fill
    return (xnp.all(left[1:-1] == right[1:-1], axis=0) & ends & filled
            & has_minimal_ranks(shape, down, xnp.concatenate([left[:-1], right[-1:]]), sharing=sharing))     # the tensors' TT ranks


def compute_orthonormal_frame_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='down_ranks', value='(mD[0],...,mD[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='up_ranks', value='(mU[0],...,mU[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='left_ranks', value='(qL[0],...,qL[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='right_ranks', value='(qR[0],...,qR[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
]:  # in the form of down_ranks
    '''The largest ranks, within those given, that an orthonormal frame can have: no core has more orthonormal vectors
    than the space they lie in.

    1. The down cores: ``nD[i] = min(nD[i], N[i])``.
    2. The left cores, left to right: ``rL[i+1] = min(rL[i+1], rL[i] * nD[i])``.
    3. The right cores, right to left: ``rR[i] = min(rR[i], nD[i] * rR[i+1])``.
    4. The up cores: ``nU[i] = min(nU[i], rL[i] * rR[i+1])``.

    The boundary legs ``rL[0]`` and ``rR[d]`` keep their sizes (:doc:`/boundary_legs`). They are also the ranks that
    generic cores of the given ranks have as matrices, each core between the bases that the cores before it span.

    Examples
    --------
    Three left vectors do not fit in ``rL[0] * nD[0] = 1 * 2`` dimensions:

    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> ranks.compute_orthonormal_frame_ranks((3, 4), (2, 2), (1, 2), (1, 3, 1), (1, 1, 1))
    ((2, 2), (1, 2), (1, 2, 1), (1, 1, 1))
    '''
    s = match_types(compute_orthonormal_frame_ranks, locals())
    d, shape = s['d'], s['N']
    xnp = mask_numpy(down_ranks, up_ranks, left_ranks, right_ranks)
    down, up, left, right = (list(xnp.asarray(k)) for k in (down_ranks, up_ranks, left_ranks, right_ranks))
    for i in range(d):
        down[i] = xnp.minimum(down[i], shape[i])
    for i in range(d):
        left[i + 1] = xnp.minimum(left[i + 1], left[i] * down[i])
    for i in range(d - 1, -1, -1):
        right[i] = xnp.minimum(right[i], down[i] * right[i + 1])
    for i in range(d):
        up[i] = xnp.minimum(up[i], left[i] * right[i + 1])
    if isinstance(down_ranks, Sequence):
        return (tuple(int(n) for n in down), tuple(int(n) for n in up),
                tuple(int(r) for r in left), tuple(int(r) for r in right))
    return xnp.stack(down), xnp.stack(up), xnp.stack(left), xnp.stack(right)


def frame_has_orthonormal_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True, per stack element, if an orthonormal frame can have these ranks: they are their own
    :py:func:`compute_orthonormal_frame_ranks`. The ranks of an orthonormal frame always are.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> print(ranks.frame_has_orthonormal_ranks((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)))
    True
    >>> print(ranks.frame_has_orthonormal_ranks((3, 4), (2, 2), (1, 2), (1, 3, 1), (1, 1, 1)))    # 3 > 1 * 2
    False
    '''
    match_types(frame_has_orthonormal_ranks, locals())
    given = (down_ranks, up_ranks, left_ranks, right_ranks)
    xnp = mask_numpy(given)
    down, up, left, right = (xnp.all(xnp.asarray(a) == xnp.asarray(b), axis=0)
                             for a, b in zip(given, compute_orthonormal_frame_ranks(shape, *given)))
    return down & up & left & right


def _require_ranks_of_a_t3_frame(
        shape, down_ranks, up_ranks, left_ranks, right_ranks,  # as below
        who: str,                                              # the caller, for the message
) -> None:
    """The limitation of ``sharing=`` at a frame: the ranks are those of the frame of a T3, in every stack element. ``rR[0]`` and ``rL[d]``
    are on no coordinate and are not looked at. The values of traced ranks are not known, and are not checked."""
    if is_traced((down_ranks, up_ranks, left_ranks, right_ranks)):
        return
    down, up, left, right = (np.asarray(k) for k in (down_ranks, up_ranks, left_ranks, right_ranks))
    of_t3 = compute_orthogonal_representation_ranks(shape, down, np.concatenate([left[:-1], right[-1:]]))
    if not (np.array_equal(down, of_t3[0]) and np.array_equal(up, of_t3[1])
            and np.array_equal(left[:-1], of_t3[2][:-1]) and np.array_equal(right[1:], of_t3[3][1:])):
        raise ValueError('%s: sharing= is limited, for now, to a frame with the ranks of the frame of a T3 '
                         '(compute_orthogonal_representation_ranks); these are not: down %s, up %s, left %s, right %s'
                         % (who, down.tolist(), up.tolist(), left.tolist(), right.tolist()))


def compute_frame_minimal_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Union[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
    ],
    Union[
        Annotated[Tuple[int, ...], Spec(name='tt ranks', value='(q[0],...,q[d])')],
        Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
    ],
]:  # in the form of down_ranks
    '''The Tucker and TT ranks of the largest T3 that can be a base point at a frame of these ranks: the
    :py:func:`compute_minimal_ranks` of ``n[i] = min(nD[i], nU[i])`` and ``r[k] = min(rL[k], rR[k])``, with the boundary
    legs ``r[0] = rL[0]`` and ``r[d] = rR[d]``. At the frame of a T3 they are the T3's own minimal ranks.

    They are the ranks of the manifold whose tangent space the frame's can be; :py:func:`frame_has_tangent_space_ranks`
    says whether, as far as the ranks can tell, it is one.

    With ``sharing``, for Tucker factors tied within each group (:doc:`/sharing`). Limitation: the ranks must then be
    those of the frame of a T3 (:py:func:`compute_orthogonal_representation_ranks`), ``ValueError`` otherwise.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> ranks.compute_frame_minimal_ranks((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1))
    ((1, 1), (1, 1, 1))
    '''
    match_types(compute_frame_minimal_ranks, locals())
    xnp = mask_numpy(down_ranks, up_ranks, left_ranks, right_ranks)
    down, up, left, right = (xnp.asarray(k) for k in (down_ranks, up_ranks, left_ranks, right_ranks))
    if sharing is None:
        n, r = xnp.minimum(down, up), xnp.concatenate([left[:1], xnp.minimum(left[1:-1], right[1:-1]), right[-1:]])
    else:
        _require_ranks_of_a_t3_frame(shape, down, up, left, right, 'compute_frame_minimal_ranks')
        n, r = down, xnp.concatenate([left[:-1], right[-1:]])
    if isinstance(down_ranks, Sequence):
        n, r = tuple(n.tolist()), tuple(r.tolist())
    return compute_minimal_ranks(shape, n, r, sharing=sharing)


def compute_tangent_space_dim(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Union[int, Annotated[NDArray, Spec(tags='int', shape='C')]]:  # an int where C = ()
    '''The dimension of the space of tangents at a frame of these ranks, one for each element of a stack: at the ranks of
    :py:func:`compute_orthonormal_frame_ranks`, the number of coordinates minus the number of gauge directions::

          sum_i nU[i] N[i]   +  sum_i rL[i] nD[i] rR[i+1]
        - sum_i nU[i] nD[i]  -  sum_(0<k<d) rL[k] rR[k]

    It is the dimension of the span of the tangents' tensors, boundary legs open, where the cores have full rank within
    their ranks, as those of an orthonormal frame and generic cores do. The proof: :doc:`/tangent_space_dimension`. It is
    :py:func:`compute_manifold_dim` at the frame of a T3, and can be larger than that of
    :py:func:`compute_frame_minimal_ranks` at another frame (:py:func:`frame_has_tangent_space_ranks`).

    With ``sharing``, the dimension of the space of tied vectors (:doc:`/sharing`). Limitation: the ranks must then be
    those of the frame of a T3 (:py:func:`compute_orthogonal_representation_ranks`), ``ValueError`` otherwise.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> ranks.compute_tangent_space_dim((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1))      # the frame of no T3
    9
    '''
    match_types(compute_tangent_space_dim, locals())
    host = host_masks((down_ranks, up_ranks, left_ranks, right_ranks), 'compute_tangent_space_dim', 'ranks')   # the dimension is a Python integer
    if sharing is not None:
        _require_ranks_of_a_t3_frame(shape, *host, 'compute_tangent_space_dim')
        down, _, left, right = host
        return compute_manifold_dim(shape, down, np.concatenate([left[:-1], right[-1:]]), sharing=sharing)
    nD, nU, rL, rR = compute_orthonormal_frame_ranks(shape, *host)
    N = np.reshape(shape, (-1,) + (1,) * (nD.ndim - 1))
    coordinates = np.sum(nU * N, axis=0) + np.sum(rL[:-1] * nD * rR[1:], axis=0)
    gauge_directions = np.sum(nU * nD, axis=0) + np.sum(rL[1:-1] * rR[1:-1], axis=0)
    dimension = coordinates - gauge_directions
    return dimension if np.ndim(dimension) else int(dimension)


def frame_has_tangent_space_ranks(
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    '''True, per stack element, if the space of tangents at a frame of these ranks (:py:func:`compute_tangent_space_dim`) is no
    larger than the tangent space at a T3 of the frame's minimal ranks (:py:func:`compute_frame_minimal_ranks`,
    :py:func:`compute_manifold_dim`). It is never smaller.

    True at the frame of any T3, of minimal ranks or not. Where it is False, the space is the tangent space of no manifold of
    T3s with those ranks. Where it is True the space can be one, as far as the ranks can tell: they do not show a frame that is
    not the frame of a T3 of those ranks, such as one at the zero tensor or an augmented frame at a zero-padded point.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ranks as ranks
    >>> print(ranks.frame_has_tangent_space_ranks((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)))     # dimension 9, manifold 6
    False
    >>> of_a_t3 = ranks.compute_orthogonal_representation_ranks((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))
    >>> print(ranks.frame_has_tangent_space_ranks((6, 6, 6), *of_a_t3), ranks.frame_has_minimal_ranks((6, 6, 6), *of_a_t3))
    True False
    '''
    match_types(frame_has_tangent_space_ranks, locals())
    given = (down_ranks, up_ranks, left_ranks, right_ranks)
    of_the_manifold = compute_manifold_dim(shape, *compute_frame_minimal_ranks(shape, *given))
    return np.equal(compute_tangent_space_dim(shape, *given), of_the_manifold)
