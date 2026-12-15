# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Structural operations on ragged t3 data.

Squash tails, segment/concatenate, stack/unstack, broadcast-to-common-stack, core-shape
utilities, and the weighted-layer core ops (``t3_absorb_weights`` / ``t3_{concatenate,kronecker}_weights``
/ ``t3_weights_consistent``).
"""
import numpy as np
import typing as typ
import math

import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.stacking as stacking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.backend.algebra.algebra_types import T3, COREWISE_COORDINATES, T3_WEIGHTS, MODE_SIZES, TUCKER_RANKS
from t3toolbox.backend.algebra.algebra_types import TT_RANKS, T3_LEFT_BOUNDARY, T3_RIGHT_BOUNDARY
from t3toolbox.backend.algebra.tt_operations import tt_reverse, tt_squash_tails, tt_change_core_shapes

__all__ = [
    't3_absorb_tucker_into_tt',
    't3_broadcast_to_common_stack',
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


def t3_broadcast_to_common_stack(
        tucker_cores:  typ.Sequence[NDArray],  # the Tucker cores of a T3, each with a stack of its own
        tt_cores:      typ.Sequence[NDArray],  # the TT cores of that T3, each with a stack of its own
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # the Tucker cores, on the common stack
    typ.Tuple[NDArray, ...],  # the TT cores, on the common stack
]:
    """Broadcast every core of a T3 up to the common (broadcast) stack of all its cores.

    Cores may carry different but broadcastable leading stack axes -- e.g. a single-core-replacement
    term (``fv_to_t3``) or a tangent term mixes a V+G-stacked coordinate core with G-stacked frame
    cores (the shared base point replicated over the tangent stack V). Returns the cores all stacked
    at the common ``np.broadcast_shapes`` stack ``C``, so the result is a valid uniform-stack T3. A no-op
    when every core already shares one stack. Only the stacks are read: the cores of a T3, ``C+(n[i], N[i])`` and
    ``C+(r[i], n[i], r[i+1])`` with ``C`` the common stack, give a T3. The language of the signature comments has
    no form for a stack per core, so the comments are words.
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((tucker_cores, tt_cores)))
    vs = np.broadcast_shapes(                       # common stack_shape
        *(B.shape[:-2] for B in tucker_cores),
        *(G.shape[:-3] for G in tt_cores),
    )
    new_tucker_cores = tuple(xnp.broadcast_to(B, vs + B.shape[-2:]) for B in tucker_cores)
    new_tt_cores     = tuple(xnp.broadcast_to(G, vs + G.shape[-3:]) for G in tt_cores)
    return new_tucker_cores, new_tt_cores


def t3_absorb_tucker_into_tt(
        tucker_cores:  typ.Union[typ.Sequence[NDArray], NDArray],  # ragged or uniform, len=d, elm_shape=C+(n[i], N[i])
        tt_cores:      typ.Union[typ.Sequence[NDArray], NDArray],  # ragged or uniform, len=d, elm_shape=C+(r[i], n[i], r[i+1])
) -> typ.Union[typ.Tuple[NDArray, ...], NDArray]:                  # ragged or uniform, len=d, elm_shape=C+(r[i], N[i], r[i+1])
    """Absorb each Tucker core into its TT core, replacing the mode (``n``) leg with the physical (``N``)
    leg: ``big_tt[...,a,o,b] = sum_n tt[...,a,n,b] * tucker[...,n,o]``.

    Representation-agnostic: a single batched einsum over ``(d,)+stack`` for a uniform supercore (the
    vectorization win), a per-core list-comp for ragged tuples. The opening step of both :py:func:`t3_to_dense`
    (`t3_to_dense_chain`) and the inner-product/norm zipper. The two families are in one form.
    """
    s = match_types('t3_absorb_tucker_into_tt',
                    tucker_cores=(tucker_cores, 'ragged or uniform, len=d, elm_shape=C+(n[i], N[i])'),
                    tt_cores=(tt_cores, 'ragged or uniform, len=d, elm_shape=C+(r[i], n[i], r[i+1])'))
    is_uniform = s['form'] == 'uniform'
    use_jax = tree_contains_jax((tucker_cores, tt_cores))
    xnp, _, _ = get_backend(is_uniform, use_jax)

    if is_uniform:
        return xnp.einsum('d...anb,d...no->d...aob', tt_cores, tucker_cores)
    return tuple(xnp.einsum('...anb,...no->...aob', G, B) for G, B in zip(tt_cores, tucker_cores))


def _jet_cores(
        B:   NDArray,   # the point's Tucker core; its stack broadcasts to the stack of dB
        G:   NDArray,   # the point's TT core; its stack broadcasts to the stack of dG
        dB:  NDArray,   # its direction: shape=stack+(n, N)
        dG:  NDArray,   # its direction: shape=stack+(a, n, b)
        xnp,            # numpy or jax.numpy
) -> typ.Tuple[
    NDArray,            # [B; dB]: shape=stack+(m, N); m = 2n
    NDArray,            # the block core: shape=stack+(a2, m, b2); a2 = 2a, m = 2n, b2 = 2b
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
        x:           typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        directions:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (dB, dG), each len=d,
                                                                                #   elm_shapes K+C+(n[i], N[i]), K+C+(r[i], n[i], r[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],        # tucker_cores: len=d, elm_shape=K+C+(m[i], N[i]); m[i] = 2n[i]
    typ.Tuple[NDArray, ...],        # tt_cores:     len=d, elm_shape=K+C+(q[i], m[i], q[i+1]); q[i] = 2r[i] for 0 < i < d, q[0] = r[0], q[d] = r[d]
]:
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
    s = match_types('t3_pushforward', x=(x, T3), directions=(directions, COREWISE_COORDINATES))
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
        data:            typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                    #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(q[i], n[i], q[i+1]); q[0] = 1 at a closed end, else r[0]; q[d] likewise; else q[i] = r[i]
]:
    """Contract the boundary vectors into the end TT cores of a T3, so that each closed end has size 1.

    The Tucker cores are untouched; the TT chain goes through
    :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_squash_tails`. See :doc:`/boundary_legs`.
    """
    match_types('t3_squash_tails', data=(data, T3), left_boundary=(left_boundary, T3_LEFT_BOUNDARY),
                right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    tucker_cores, tt_cores = data
    return tuple(tucker_cores), tt_squash_tails(tt_cores, left_boundary, right_boundary)


def t3_segment(
        data:   typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                           #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        start:  typ.Optional[int] = None,                                 # Python slice start (None -> 0; negatives wrap)
        stop:   typ.Optional[int] = None,                                 # Python slice stop  (None -> d; negatives wrap)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores[start:stop]
    typ.Tuple[NDArray, ...],  # tt_cores[start:stop]
]:
    """Contiguous mode-segment of a T3: slice both core families over modes ``start:stop``.

    ``start``/``stop`` follow Python slice semantics (``None`` -> the ends; negatives wrap), with a
    length >= 1 guard. Inverse of :py:func:`t3_concatenate`.
    """
    d = match_types('t3_segment', data=(data, T3))['d']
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
        xx:  typ.Sequence[typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]]],  # T3 data tuples, each (tucker_cores, tt_cores) with one stack
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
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
        tucker_cores:      typ.Sequence[NDArray],  # len=d, elm_shape=C+(n[i], N[i])
        new_shape:         typ.Sequence[int],      # value=(new_N[0],...,new_N[d-1])
        new_tucker_ranks:  typ.Sequence[int],      # value=(new_n[0],...,new_n[d-1])
) -> typ.Tuple[NDArray, ...]:                      # len=d, elm_shape=C+(new_n[i], new_N[i])
    """Increase/decrease the Tucker ranks and/or the mode sizes of Tucker cores using zero padding/truncation.
    """
    s = match_types('tucker_change_core_shapes', tucker_cores=(tucker_cores, 'len=d, elm_shape=C+(n[i], N[i])'),
                    new_shape=(new_shape, 'value=(new_N[0],...,new_N[d-1])'),
                    new_tucker_ranks=(new_tucker_ranks, 'value=(new_n[0],...,new_n[d-1])'))
    n, N, new_n, new_N = s['n'], s['N'], s['new_n'], s['new_N']
    stack_pad = ((0, 0),) * len(s['C'])
    return tuple(linalg.pad_or_truncate(tucker_cores[i], stack_pad + ((0, new_n[i] - n[i]), (0, new_N[i] - N[i])))
                 for i in range(s['d']))


def _t3_leaves(
        xx,                  # a tree of T3 data tuples: nested sequences, the T3s at depth levels
        levels:  int,        # the number of levels above the T3s
        path:    str,        # how xx is written, for messages
) -> typ.List[typ.Tuple[str, typ.Any]]:   # the T3s in order, each beside how it is written
    if levels == 0:
        return [(path, xx)]
    return [leaf for k, x in enumerate(xx) for leaf in _t3_leaves(x, levels - 1, '%s[%d]' % (path, k))]


def t3_stack(
        xx,  # array-like structure of nested tuples containing Tucker tensor trains (stack tree)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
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
        x:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                       #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
):  # -> array-like structure of nested tuples containing Tucker tensor trains (shape = stack_shape)
    """Given multiple stacked T3s, this unstacks them
    into an array-like structure of nested tuples with the same "shape" as the stacking shape ``C``.
    """
    s = match_types('t3_unstack', x=(x, T3))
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
        shape:         typ.Sequence[int],       # value=(N[0],...,N[d-1])
        tucker_ranks:  typ.Sequence[int],       # value=(n[0],...,n[d-1])
        tt_ranks:      typ.Sequence[int],       # value=(r[0],...,r[d])
        stack_shape:   typ.Sequence[int] = (),  # value=C
) -> typ.Tuple[
    typ.Tuple[typ.Tuple[int, ...], ...],  # tucker_core_shapes: len=d, elm_value=C+(n[i], N[i])
    typ.Tuple[typ.Tuple[int, ...], ...],  # tt_core_shapes:     len=d, elm_value=C+(r[i], n[i], r[i+1])
]:
    """Determines the shapes of the T3 cores based on the ranks.
    """
    s = match_types('t3_core_shapes', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                    tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    return tuple(C + (n[i], N[i]) for i in range(d)), tuple(C + (r[i], n[i], r[i + 1]) for i in range(d))


def t3_sum(
        x:               typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                    #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        axis:            typ.Union[int, typ.Sequence[int], None] = None,           # modes to sum (None -> all); negatives wrap

        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> typ.Union[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # some modes kept: T3 data over the kept modes
    NDArray,                                                      # all modes summed: shape=C+[(r[0],)]+[(r[d],)]
]:
    """Sum the tensor over some or all of its modes.

    Summing every mode gives the tensor closed as the boundary arguments say (:doc:`/boundary_legs`), an
    array of shape ``C+[(r[0],)]+[(r[d],)]``, with the open legs as its last axes, left before right. Summing some
    gives a T3 over the rest, a chain: an array is contracted into its end core, while ``'ones'`` and ``None``
    leave the leg as it is.
    """
    s = match_types('t3_sum', x=(x, T3), left_boundary=(left_boundary, T3_LEFT_BOUNDARY),
                    right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    tucker_cores, tt_cores = x
    # only an array is contracted in now; a leg given 'ones' is summed (closed with ones) at a full sum below
    as_array = lambda b: None if b is None or isinstance(b, str) else b
    tt_cores = tt_squash_tails(tt_cores, as_array(left_boundary), as_array(right_boundary))
    d = s['d']

    use_jax = tree_contains_jax((tucker_cores, tt_cores))
    xnp, _, _ = get_backend(False, use_jax)

    if axis is None:
        axis = list(range(d))
    elif not isinstance(axis, typ.Sequence):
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


# The weights of a T3, with a stack S of their own: S is the T3's stack C, or () for one set of weights shared by the
# whole stack. "S is C or ()" is a line on the parse in each function that takes weights.
_T3_WEIGHTS_ON_S = T3_WEIGHTS.renamed(C='S')


def t3_absorb_weights(
        x0:       typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                             #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        weights:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                             #   elm_shapes S+(n[i],), S+(r[i],); S is C or ()
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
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
    s = match_types('t3_absorb_weights', x0=(x0, T3), weights=(weights, _T3_WEIGHTS_ON_S))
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
        x0:       typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                             #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        weights:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                             #   elm_shapes S+(n[i],), S+(r[i],); S is C or ()
) -> bool:                                                                   # whether the weights fit x0
    """True iff the weights fit the T3 ``x0`` as :py:func:`t3_absorb_weights` takes them: their lengths ``d`` and
    ``d+1``, their widths the T3's ranks, and their stack the T3's or none. A predicate: it does not raise on any
    such misfit.
    """
    try:
        s = match_types('t3_weights_consistent', x0=(x0, T3), weights=(weights, _T3_WEIGHTS_ON_S))
    except (TypeError, ValueError):
        return False
    return s['S'] in ((), s['C'])


def t3_concatenate_weights(
        weights_A:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                               #   elm_shapes C+(nA[i],), C+(rA[i],)
        weights_B:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                               #   elm_shapes C+(nB[i],), C+(rB[i],)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_weights: len=d, elm_shape=C+(m[i],); m[i] = nA[i] + nB[i]
    typ.Tuple[NDArray, ...],  # tt_weights:     len=d+1, elm_shape=C+(q[i],); q[i] = rA[i] + rB[i]
]:
    """Per-edge concatenation of two weight tuples (the ``+`` / direct-sum combine: ranks add). Last-axis
    ``concatenate``; the shared ``C`` stack rides along."""
    match_types('t3_concatenate_weights', weights_A=(weights_A, T3_WEIGHTS.renamed(n='nA', r='rA')),
                weights_B=(weights_B, T3_WEIGHTS.renamed(n='nB', r='rB')))
    xnp, _, _ = get_backend(False, tree_contains_jax((weights_A, weights_B)))
    (twA, ttA), (twB, ttB) = weights_A, weights_B
    tucker = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(twA, twB))
    tt = tuple(xnp.concatenate([a, b], axis=-1) for a, b in zip(ttA, ttB))
    return tucker, tt


def t3_kronecker_weights(
        weights_A:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                               #   elm_shapes SA+(nA[i],), SA+(rA[i],); SA is C or ()
        weights_B:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights, tt_weights), lens d, d+1,
                                                                               #   elm_shapes SB+(nB[i],), SB+(rB[i],); SB is C or ()
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_weights: len=d, elm_shape=C+(m[i],); m[i] = nA[i] nB[i]
    typ.Tuple[NDArray, ...],  # tt_weights:     len=d+1, elm_shape=C+(q[i],); q[i] = rA[i] rB[i]
]:
    """Per-edge Kronecker product of two weight tuples (the Hadamard ``*`` combine: ranks multiply). The
    weights of ``A ⊙ B`` (elementwise product of the represented tensors) are the Kronecker products of the
    edge weights (verified). This is a **last-axis outer product over the stack ``C``** --
    ``(wA ⊗ wB)[..., a*rB + b] = wA[..., a]·wB[..., b]`` (A-major) -- **not** ``np.kron`` (which would
    Kronecker the stack axes too). The A-major order must match the Hadamard core-combine's.

    Each operand's weights have the stack ``C``, or none: weights with no stack are the same for every element of
    the stack, as :py:func:`t3_absorb_weights` takes them, so a product with stacked weights has the stack ``C``."""
    s = match_types('t3_kronecker_weights', weights_A=(weights_A, T3_WEIGHTS.renamed(n='nA', r='rA', C='SA')),
                    weights_B=(weights_B, T3_WEIGHTS.renamed(n='nB', r='rB', C='SB')))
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
