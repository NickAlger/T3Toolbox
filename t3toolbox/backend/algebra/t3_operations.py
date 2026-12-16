# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Structural operations on ragged t3 data.

Squash tails, segment/concatenate, stack/unstack, core-shape utilities, and the weighted-layer core ops
(``t3_absorb_weights`` / ``t3_{concatenate,kronecker}_weights`` / ``t3_weights_consistent``).
"""
from typing import Annotated, Any, List, Literal, Optional, Sequence, Tuple, Union
import math

import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.stacking as stacking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.algebra.algebra_types import T3
from t3toolbox.backend.algebra.tt_operations import tt_reverse, tt_squash_tails, tt_change_core_shapes

__all__ = [
    't3_absorb_tucker_into_tt',
    't3_squash_tails',
    't3_pushforward',
    't3_segment',
    't3_concatenate',
    'tucker_change_core_shapes',
    't3_unstack',
    't3_stack',
    't3_core_shapes',
    't3_sum',
    't3_absorb_weights',
    't3_weights_consistent',
    't3_concatenate_weights',
    't3_kronecker_weights',
]


def t3_absorb_tucker_into_tt(
        tucker_cores:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(n[i], N[i])')],
        tt_cores:      Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
) -> Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], N[i], r[i+1])')]:
    """Absorb each Tucker core into its TT core, replacing the mode (``n``) leg with the physical (``N``)
    leg: ``big_tt[...,a,o,b] = sum_n tt[...,a,n,b] * tucker[...,n,o]``.

    Representation-agnostic: a single batched einsum over ``(d,)+stack`` for a uniform supercore (the
    vectorization win), a per-core list-comp for ragged tuples. The opening step of both :py:func:`t3_to_dense`
    (`t3_to_dense_chain`) and the inner-product/norm zipper. The two families are in one form.
    """
    s = match_types(t3_absorb_tucker_into_tt, locals())
    is_uniform = s['form'] == 'uniform'
    use_jax = tree_contains_jax((tucker_cores, tt_cores))
    xnp, _, _ = get_backend(is_uniform, use_jax)

    if is_uniform:
        return xnp.einsum('d...anb,d...no->d...aob', tt_cores, tucker_cores)
    return tuple(xnp.einsum('...anb,...no->...aob', G, B) for G, B in zip(tt_cores, tucker_cores))


def _jet_cores(
        B:  NDArray,  # the point's Tucker core; its stack broadcasts to the stack of dB
        G:  NDArray,  # the point's TT core; its stack broadcasts to the stack of dG

        dB:  Annotated[NDArray, Spec(shape='stack+(n, N)')],     # its direction
        dG:  Annotated[NDArray, Spec(shape='stack+(a, n, b)')],  # its direction
        xnp,                                                     # numpy or jax.numpy
) -> Tuple[
    Annotated[NDArray, Spec(name='[B; dB]',        shape='stack+(m, N)')],       # m = 2n
    Annotated[NDArray, Spec(name='the block core', shape='stack+(a2, m, b2)')],  # a2 = 2a, m = 2n, b2 = 2b
]:
    """One site of the first-order jet of a T3: the Tucker core ``[B; dB]`` and the TT core whose first ``n`` mode
    slots (read through ``B``) hold ``[[G, dG], [0, G]]`` and last ``n`` (read through ``dB``) ``[[0, G], [0, 0]]``,
    so that the site contracts to ``[[G B, dG B + G dB], [0, G B]]``. Shared by both layers."""
    B, G = xnp.broadcast_to(B, dB.shape), xnp.broadcast_to(G, dG.shape)
    Z = xnp.zeros_like(G)
    block = lambda a, b, c, e: xnp.concatenate([xnp.concatenate([a, b], axis=-1),
                                                xnp.concatenate([c, e], axis=-1)], axis=-3)
    return (xnp.concatenate([B, dB], axis=-2),
            xnp.concatenate([block(G, dG, Z, G), block(Z, G, Z, Z)], axis=-2))


def t3_pushforward(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        directions: Tuple[
            Annotated[Sequence[NDArray], Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')],
]:  # m[i] = 2n[i]; q[i] = 2r[i] for 0 < i < d, q[0] = r[0], q[d] = r[d]
    """The derivative of ``(B, G) ↦ the tensor of (B, G)`` along ``(dB, dG)``, as a T3 of doubled ranks.

    It is the sum of the ``2d`` T3s that each have one core of ``x`` replaced by its direction. Site ``i`` is the
    block core of :py:func:`_jet_cores`; the first TT core keeps its top block row and the last its right block
    column, so the result has ``x``'s boundary legs ``r0`` and ``rd``. The direction may carry a stack ``K`` in front
    of ``x``'s stack ``C``. The uniform twin is :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_pushforward`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.t3_operations as t3_operations
    >>> np.random.seed(0)
    >>> x, y = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)) for _ in range(2))
    >>> J = t3.TuckerTensorTrain(*t3_operations.t3_pushforward(x.data, y.data))
    >>> print(J.tucker_ranks, J.tt_ranks)
    (4, 6, 4) (1, 4, 6, 1)
    >>> s = 1e-6                                        # the tensor is multilinear in the cores
    >>> step = t3.TuckerTensorTrain(*[tuple(a + s * b for a, b in zip(p, q)) for p, q in zip(x.data, y.data)])
    >>> bool(np.allclose(J.to_dense(), (step.to_dense() - x.to_dense()) / s, atol=1e-4))
    True
    """
    s = match_types(t3_pushforward, locals())
    tucker_cores, tt_cores = x
    dB, dG = directions
    xnp, _, _ = get_backend(False, tree_contains_jax((x, directions)))
    sites = [_jet_cores(B, G, b, g, xnp) for B, G, b, g in zip(tucker_cores, tt_cores, dB, dG)]
    new_tucker = tuple(site[0] for site in sites)
    new_tt = [site[1] for site in sites]
    r0, rd = s['r'][0], s['r'][s['d']]
    new_tt[0] = new_tt[0][..., :r0, :, :]               # [1 0] closes the block rows at bond 0
    new_tt[-1] = new_tt[-1][..., :, :, rd:]             # [0 1] closes the block columns at bond d
    return new_tucker, tuple(new_tt)


def t3_squash_tails(
        data: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')],
]:  # q[0] = 1 at a closed end, else r[0]; q[d] likewise; else q[i] = r[i]
    """Contract the boundary vectors into the end TT cores of a T3, so that each closed end has size 1.

    The Tucker cores are untouched; the TT chain goes through
    :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_squash_tails`. See :doc:`/boundary_legs`.
    """
    match_types(t3_squash_tails, locals())
    tucker_cores, tt_cores = data
    return tuple(tucker_cores), tt_squash_tails(tt_cores, left_boundary, right_boundary)


def t3_segment(
        data: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Tuple[
    Tuple[NDArray, ...],  # tucker_cores[start:stop]
    Tuple[NDArray, ...],  # tt_cores[start:stop]
]:
    """Contiguous mode-segment of a T3: slice both core families over modes ``start:stop``.

    ``start``/``stop`` follow Python slice semantics (``None`` -> the ends; negatives wrap), with a
    length >= 1 guard. Inverse of :py:func:`t3_concatenate`.
    """
    s = match_types(t3_segment, locals())
    d = s['d']
    tucker_cores, tt_cores = data
    start0, stop0 = start, stop
    if start is None:
        start = 0
    if stop is None:
        stop = d
    if start < 0:
        start = d + start
    if stop < 0:
        stop = d + stop
    if stop <= start:
        raise ValueError('t3_segment: start = %s and stop = %s select no mode of the %d; a segment has at least one.'
                         % (start0, stop0, d))
    return tuple(tucker_cores[start:stop]), tuple(tt_cores[start:stop])


def t3_concatenate(
        xx: Sequence[Tuple[Sequence[NDArray], Sequence[NDArray]]],  # the T3s' data, in order, with one stack
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Concatenate a sequence of T3 segments into one T3 (inverse of :py:func:`t3_segment`).

    The segments have one stack ``C``, and at each seam the TT ranks must match -- the trailing TT rank of one
    segment equals the leading TT rank of the next -- otherwise a ``ValueError`` is raised. The join is structural
    (core-tuple concatenation); no re-orthogonalization.
    """
    if len(xx) < 1:
        raise ValueError('t3_concatenate: xx has no segment; give at least one T3.')
    parses = [match_types('t3_concatenate', **{'xx[%d]' % k: (x, T3)}) for k, x in enumerate(xx)]
    for k in range(1, len(xx)):
        before, after = parses[k - 1], parses[k]
        if after['C'] != before['C']:
            raise ValueError('t3_concatenate: xx[%d] and xx[%d] have different stacks C, %s and %s; the segments of '
                             'one T3 have one stack.' % (k - 1, k, before['C'], after['C']))
        if after['r'][0] != before['r'][before['d']]:
            raise ValueError('t3_concatenate: xx[%d] and xx[%d] do not meet at their seam: the last TT rank of xx[%d] '
                             'is %d and the first TT rank of xx[%d] is %d.'
                             % (k - 1, k, k - 1, before['r'][before['d']], k, after['r'][0]))
    if len(xx) == 1:
        return xx[0]
    return (sum((tuple(x[0]) for x in xx), ()), sum((tuple(x[1]) for x in xx), ()))


def tucker_change_core_shapes(
        tucker_cores:      Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(n[i], N[i])')],
        new_shape:         Annotated[Sequence[int], Spec(value='(new_N[0],...,new_N[d-1])')],
        new_tucker_ranks:  Annotated[Sequence[int], Spec(value='(new_n[0],...,new_n[d-1])')],
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(new_n[i], new_N[i])')]:
    """Increase/decrease the Tucker ranks and/or the mode sizes of Tucker cores using zero padding/truncation.
    """
    s = match_types(tucker_change_core_shapes, locals())
    n, N, new_n, new_N = s['n'], s['N'], s['new_n'], s['new_N']
    stack_pad = ((0, 0),) * len(s['C'])
    return tuple(linalg.pad_or_truncate(tucker_cores[i], stack_pad + ((0, new_n[i] - n[i]), (0, new_N[i] - N[i])))
                 for i in range(s['d']))


def _t3_leaves(
        xx,            # a tree of T3 data tuples: nested sequences, the T3s at depth levels
        levels:  int,  # the number of levels above the T3s
        path:    str,  # how xx is written, for messages
) -> List[Tuple[str, Any]]:  # the T3s in order, each beside how it is written
    if levels == 0:
        return [(path, xx)]
    return [leaf for k, x in enumerate(xx) for leaf in _t3_leaves(x, levels - 1, '%s[%d]' % (path, k))]


def t3_stack(
        xx,  # array-like structure of nested tuples containing Tucker tensor trains (stack tree)
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Stack a tree of T3s into one T3, the tree's levels before the T3s' own stack: ``C`` is the tree's shape
    followed by that stack. The T3s have one structure (shape, ranks and stack), or a ``ValueError`` names the
    first two that differ and where.
    """
    num_stacking_axes = stacking.tree_depth(xx) - 2
    if num_stacking_axes >= 0:
        match_types('t3_stack', **{path: (x, T3) for path, x in _t3_leaves(xx, num_stacking_axes, 'xx')})
    stacking_axes = tuple(range(num_stacking_axes))
    stacked_xx = stacking.stack(xx, stacking_axes)
    return stacked_xx


def t3_unstack(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
):  # -> array-like structure of nested tuples containing Tucker tensor trains (shape = stack_shape)
    """Given multiple stacked T3s, this unstacks them
    into an array-like structure of nested tuples with the same "shape" as the stacking shape ``C``.
    """
    s = match_types(t3_unstack, locals())
    x_unstacked = stacking.unstack(x, tuple(range(len(s['C']))))
    return x_unstacked


# def t3_sum_stack(
#         x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
# ) -> typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]]:  # (summed_tucker_cores, summed_tt_cores)
#     """If this object contains multiple stacked T3s, this sums them.
#     """
#     num_stacking_axes = len(x[0][0].shape) - 2
#     axes = tuple(range(num_stacking_axes))
#     return stacking.sum_leafs_along_axes(x, axes=axes)


def t3_core_shapes(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
) -> Tuple[
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='tucker_core_shapes', len='d', elm_value='C+(n[i], N[i])')],
    Annotated[Tuple[Tuple[int, ...], ...], Spec(name='tt_core_shapes',     len='d', elm_value='C+(r[i], n[i], r[i+1])')],
]:
    """Determines the shapes of the T3 cores based on the ranks.
    """
    s = match_types(t3_core_shapes, locals())
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    return tuple(C + (n[i], N[i]) for i in range(d)), tuple(C + (r[i], n[i], r[i + 1]) for i in range(d))


def t3_sum(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        axis: Union[int, Sequence[int], None] = None,  # modes to sum (None -> all); negatives wrap

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Union[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='e', elm_shape='C+(m[i], M[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='e', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],  # some modes kept: a T3 over the e modes kept
    Annotated[NDArray, Spec(shape='C+[(r[0],)]+[(r[d],)]')],  # all modes summed
]:
    """Sum the tensor over some or all of its modes.

    Summing every mode gives the tensor closed as the boundary arguments say (:doc:`/boundary_legs`), an
    array of shape ``C+[(r[0],)]+[(r[d],)]``, with the open legs as its last axes, left before right. Summing some
    gives a T3 over the rest, a chain: an array is contracted into its end core, while ``'ones'`` and ``None``
    leave the leg as it is.
    """
    s = match_types(t3_sum, locals())
    tucker_cores, tt_cores = x
    # only an array is contracted in now; a leg given 'ones' is summed (closed with ones) at a full sum below
    as_array = lambda b: None if b is None or isinstance(b, str) else b
    tt_cores = tt_squash_tails(tt_cores, as_array(left_boundary), as_array(right_boundary))
    d = s['d']

    use_jax = tree_contains_jax((tucker_cores, tt_cores))
    xnp, _, _ = get_backend(False, use_jax)

    if axis is None:
        axis = list(range(d))
    elif not isinstance(axis, Sequence):
        axis = [axis]
    else:
        axis = list(axis)

    for ii, ax in enumerate(axis):
        if ax < 0:
            ax = d + ax
            axis[ii] = ax
        if not (0 <= ax < d):
            raise ValueError('t3_sum: axis %d is out of range for a T3 of %d modes.' % (ax, d))

    axis = sorted(list(set(axis))) # remove duplicates

    S = (tuple(tucker_cores), tuple(tt_cores))
    while len(axis) > 0:
        ax = axis[-1]
        axis = axis[:-1]

        B, G = S[0][ax], S[1][ax]

        M = xnp.einsum('...aib,...io->...ab', G, B)

        if len(S[0]) == 1:      # close a closed end with ones (an array end already has size 1); keep an open one
            if not s['left_open']:
                M = M.sum(axis=-2)
            S = M if s['right_open'] else M.sum(axis=-1)
        else:
            left_tucker,    right_tucker    = list(S[0][:ax]), list(S[0][ax+1:])
            left_tt,        right_tt        = list(S[1][:ax]), list(S[1][ax+1:])

            if ax == 0:
                right_tt[0] = xnp.einsum('...ab,...bic->...aic', M, right_tt[0])
            else:
                left_tt[-1] = xnp.einsum('...aib,...bc->...aic', left_tt[-1], M)

            S = (tuple(left_tucker + right_tucker), tuple(left_tt + right_tt))

    return S


def t3_absorb_weights(
        x0: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='S+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='S+(r[i],)')],
        ],  # S is C or ()
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Contract diagonal edge weights into a Tucker tensor train's cores (shape-preserving).

    ``weights = (tucker_weights, tt_weights)`` with ``tucker_weights`` len=d, elm_shape
    ``S+(n[i],)`` and ``tt_weights`` len=d+1, elm_shape ``S+(r[i],)`` -- one diagonal
    (stored as its vector) per internal edge. The weights' stack ``S`` is the T3's stack ``C``, one set of
    weights per T3, or ``()``, one set shared by the whole stack. The result is a plain ``(tucker_cores, tt_cores)``
    whose dense value is the fully-weighted network. Side-convention (library-decided):

    - **Tucker weights → the Tucker cores** (the rank leg): ``'...i,...io->...io'``.
    - **TT bond weights leftward**: bond ``r(k+1)`` into its left-neighbour core ``G_k``'s right leg;
      the leftmost boundary bond ``r0`` (no left neighbour) is absorbed **rightward** into ``G_0``'s left
      leg. Each of the d+1 bonds is absorbed exactly once.

    jax-ness is inferred.
    """
    s = match_types(t3_absorb_weights, locals())
    if s['S'] not in ((), s['C']):
        raise ValueError('t3_absorb_weights: the weights have the stack %s and the T3 x0 has the stack %s; the weights '
                         'have the T3\'s stack, or none (one set of weights for the whole stack).' % (s['S'], s['C']))
    xnp, _, _ = get_backend(False, tree_contains_jax((x0, weights)))
    tucker_cores0, tt_cores0 = x0
    tucker_weights, tt_weights = weights

    tucker_cores = tuple(xnp.einsum('...i,...io->...io', w, B)
                         for w, B in zip(tucker_weights, tucker_cores0))

    tt_cores = []
    for k, G in enumerate(tt_cores0):
        Gk = xnp.einsum('...iaj,...j->...iaj', G, tt_weights[k + 1])   # bond r(k+1) leftward into G_k's right leg
        if k == 0:
            Gk = xnp.einsum('...i,...iaj->...iaj', tt_weights[0], Gk)  # boundary r0 rightward into G_0's left leg
        tt_cores.append(Gk)

    return tucker_cores, tuple(tt_cores)


def t3_weights_consistent(
        x0: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='S+(n[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='S+(r[i],)')],
        ],  # S is C or ()
) -> bool:  # whether the weights fit x0
    """True iff the weights fit the T3 ``x0`` as :py:func:`t3_absorb_weights` takes them: their lengths ``d`` and
    ``d+1``, their widths the T3's ranks, and their stack the T3's or none. A predicate: it does not raise on any
    such misfit.
    """
    try:
        s = match_types(t3_weights_consistent, locals())
    except (TypeError, ValueError):
        return False
    return s['S'] in ((), s['C'])


def t3_concatenate_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rA[i],)')],
        ],
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='C+(nB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='C+(rB[i],)')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d', elm_shape='C+(m[i],)')],    # m[i] = nA[i] + nB[i]
    Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(q[i],)')],  # q[i] = rA[i] + rB[i]
]:
    """Per-edge concatenation of two weight tuples (the ``+`` / direct-sum combine: ranks add). Last-axis
    ``concatenate``; the shared ``C`` stack rides along."""
    match_types(t3_concatenate_weights, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))
    (twA, ttA), (twB, ttB) = weights_A, weights_B
    tucker = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(twA, twB))
    tt = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(ttA, ttB))
    return tucker, tt


def t3_kronecker_weights(
        weights_A: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='SA+(nA[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='SA+(rA[i],)')],
        ],  # SA is C or ()
        weights_B: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_weights', len='d', elm_shape='SB+(nB[i],)')],
            Annotated[Sequence[NDArray], Spec(name='tt_weights',     len='d+1', elm_shape='SB+(rB[i],)')],
        ],  # SB is C or ()
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d', elm_shape='C+(m[i],)')],    # m[i] = nA[i] nB[i]
    Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(q[i],)')],  # q[i] = rA[i] rB[i]
]:
    """Per-edge Kronecker product of two weight tuples (the Hadamard ``*`` combine: ranks multiply). The
    weights of ``A ⊙ B`` (elementwise product of the represented tensors) are the Kronecker products of the
    edge weights (verified). This is a **last-axis outer product over the stack ``C``** --
    ``(wA ⊗ wB)[..., a*rB + b] = wA[..., a]·wB[..., b]`` (A-major) -- **not** ``np.kron`` (which would
    Kronecker the stack axes too). The A-major order must match the Hadamard core-combine's.

    Each operand's weights have the stack ``C``, or none: weights with no stack are the same for every element of
    the stack, as :py:func:`t3_absorb_weights` takes them, so a product with stacked weights has the stack ``C``."""
    s = match_types(t3_kronecker_weights, locals())
    if () not in (s['SA'], s['SB']) and s['SA'] != s['SB']:
        raise ValueError('t3_kronecker_weights: weights_A have the stack %s and weights_B the stack %s; each operand\'s '
                         'weights have one stack C, or none.' % (s['SA'], s['SB']))
    C = s['SA'] or s['SB']

    def kron_vec(a, b):  # C+(rA,) or (rA,), C+(rB,) or (rB,) -> C+(rA*rB,), A-major
        return (a[..., :, None] * b[..., None, :]).reshape(C + (a.shape[-1] * b.shape[-1],))

    (twA, ttA), (twB, ttB) = weights_A, weights_B
    tucker = tuple(kron_vec(a, b) for a, b in zip(twA, twB))
    tt = tuple(kron_vec(a, b) for a, b in zip(ttA, ttB))
    return tucker, tt
