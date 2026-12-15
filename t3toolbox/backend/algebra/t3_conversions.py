# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Conversions between a (ragged) Tucker tensor train and other representations
(dense tensor, flat vector, plain tensor train, canonical/CP factors)."""
import math
import numpy as np
import typing as typ

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tt_operations
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.backend.algebra.algebra_types import T3, TT_CHAIN, MODE_SIZES, TUCKER_RANKS, TT_RANKS
from t3toolbox.backend.algebra.algebra_types import T3_LEFT_BOUNDARY, T3_RIGHT_BOUNDARY
from t3toolbox.backend.algebra.t3_operations import t3_absorb_tucker_into_tt, t3_broadcast_to_common_stack

__all__ = [
    't3_to_dense',
    't3_to_dense_chain',
    't3_to_vector',
    't3_from_vector',
    't3_to_tensor_train',
    't3_from_tensor_train',
    't3_from_canonical',
]


def t3_to_dense(
        x:               typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                                    #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # 'ones' | None | (r[d],) | C+(r[d],)
) -> NDArray:                                                                       # shape=C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]
    """The dense tensor of a Tucker tensor train, with its boundary legs closed or open as given.

    An open leg (``None``) is an axis of the result: the left leg before the modes, the right leg after.
    See :doc:`/boundary_legs`.

    The cores are first broadcast to one stack ``C``: ``tv_to_dense`` passes the single-core-replacement terms of a
    stack of tangents, whose one coordinate core carries the tangents' stack ``K`` in front of the frame's ``C``
    (:py:func:`~t3toolbox.backend.algebra.t3_operations.t3_broadcast_to_common_stack`). That call path is to be
    revisited with the tangents' stage of the matcher arc; a T3 is otherwise one stack throughout.
    """
    tucker_cores, tt_cores = t3_broadcast_to_common_stack(*x)
    match_types('t3_to_dense', x=((tucker_cores, tt_cores), T3), left_boundary=(left_boundary, T3_LEFT_BOUNDARY),
                right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    return t3_to_dense_chain(tucker_cores, tt_cores, left_boundary, right_boundary)


def t3_to_dense_chain(
        tucker_cores:    typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=C+(n[i], N[i])
        tt_cores:        typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=C+(r[i], n[i], r[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (r[0],) | C+(r[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (r[d],) | C+(r[d],)
) -> NDArray:                                                                     # shape=C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]
    """Chain-contract (Tucker-absorbed) TT cores into a dense tensor -- the representation-agnostic core
    of :py:func:`t3_to_dense`, with the same boundary arguments.

    Works on a ragged core tuple *or* a uniform supercore array: it only zips/indexes the cores and uses
    a leading ``'...'`` for the stack, so a supercore's leading mode axis is consumed by iteration just
    like a tuple. Callers handle the representation-specific pre/post steps (ragged: broadcast to a common
    stack; uniform: mask, then static prefix-slice to the real shape). On a uniform supercore every size is a
    padded width, a closing vector's included.
    """
    s = match_types('t3_to_dense_chain', tucker_cores=(tucker_cores, 'ragged or uniform, len=d, elm_shape=C+(n[i], N[i])'),
                    tt_cores=(tt_cores, TT_CHAIN), left_boundary=(left_boundary, T3_LEFT_BOUNDARY),
                    right_boundary=(right_boundary, T3_RIGHT_BOUNDARY))
    vs = s['C']

    big_tt_cores = t3_absorb_tucker_into_tt(tucker_cores, tt_cores)

    T = big_tt_cores[0]
    for G in big_tt_cores[1:]:
        ts = T.shape[len(vs):-1]
        cs = (T.shape[-1],)
        T_a_b_c_xyz_r = T.reshape(vs + (math.prod(ts),) + cs)

        ts2 = G.shape[-2:]
        G_a_b_c_r_lm = G.reshape(vs + cs + (math.prod(ts2),))
        T_a_b_c_xyzlm = T_a_b_c_xyz_r @ G_a_b_c_r_lm
        T = T_a_b_c_xyzlm.reshape(vs + ts + ts2)

    mu_L_Ca = tt_operations.tt_boundary_vector(left_boundary, big_tt_cores[0], 'left')
    mu_R_Cb = tt_operations.tt_boundary_vector(right_boundary, big_tt_cores[-1], 'right')

    modes = T.shape[len(vs) + 1:-1]
    r0, rd = T.shape[len(vs)], T.shape[-1]
    T_Caob = T.reshape(vs + (r0, math.prod(modes), rd))
    if mu_L_Ca is not None:
        T_Caob = contractions.contract('Ca,Caob->Cob', mu_L_Ca, T_Caob)[..., None, :, :]
    if mu_R_Cb is not None:
        T_Caob = contractions.contract('Caob,Cb->Cao', T_Caob, mu_R_Cb)[..., None]

    out_shape = vs + (() if mu_L_Ca is not None else (r0,)) + modes + (() if mu_R_Cb is not None else (rd,))
    return T_Caob.reshape(out_shape)


def t3_to_vector(
        x:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # a T3's two sequences of cores, or any two of arrays
) -> NDArray:                                                          # shape=(m,); m the number of entries
    """The entries of every core in one vector: the Tucker cores, then the TT cores, each core flattened in C
    order. It reads only that ``x`` is two sequences of arrays, so it serves for a tangent's or a corewise
    vector's coordinates too.
    """
    xnp, _, _ = get_backend(False, tree_contains_jax(x))

    x_flats = []
    for B in x[0]:
        x_flats.append(B.reshape(-1))
    for G in x[1]:
        x_flats.append(G.reshape(-1))

    return xnp.concatenate(x_flats)


def _require_vector_length(
        who:  str,          # the function, for its refusal
        s:    'TypeMatch',  # its parse, as t3_from_vector's
) -> None:
    """``x_flat`` has one entry per core entry: ``m = prod(C) (sum_i n[i] N[i] + sum_i r[i] n[i] r[i+1])``."""
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    size = math.prod(C) * (sum(n[i] * N[i] for i in range(d)) + sum(r[i] * n[i] * r[i + 1] for i in range(d)))
    if s['m'] != size:
        raise ValueError('%s: x_flat has length %d; it needs length %d, one entry per core entry of this shape, '
                         'these ranks and this stack.' % (who, s['m'], size))


def t3_from_vector(
        x_flat:        NDArray,                 # shape=(m,); the core entries, as t3_to_vector lays them out
        shape:         typ.Sequence[int],       # value=(N[0],...,N[d-1])
        tucker_ranks:  typ.Sequence[int],       # value=(n[0],...,n[d-1])
        tt_ranks:      typ.Sequence[int],       # value=(r[0],...,r[d])
        stack_shape:   typ.Sequence[int] = (),  # value=C
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
]:
    """Constructs a T3 from a 1D vector containing the core entries, as :py:func:`t3_to_vector` lays them out.

    The vector has exactly as many entries as the cores; another length raises ``ValueError``.
    """
    s = match_types('t3_from_vector', x_flat=(x_flat, 'shape=(m,)'), shape=(shape, MODE_SIZES),
                    tucker_ranks=(tucker_ranks, TUCKER_RANKS), tt_ranks=(tt_ranks, TT_RANKS),
                    stack_shape=(stack_shape, 'value=C'))
    _require_vector_length('t3_from_vector', s)
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    tucker_core_shapes = [C + (n[i], N[i]) for i in range(d)]
    tt_core_shapes = [C + (r[i], n[i], r[i + 1]) for i in range(d)]

    start = 0
    tucker_cores = []
    for B_shape in tucker_core_shapes:
        stop = start + math.prod(B_shape)
        B = x_flat[start:stop].copy().reshape(B_shape)
        tucker_cores.append(B)
        start = stop

    tt_cores = []
    for G_shape in tt_core_shapes:
        stop = start + math.prod(G_shape)
        B = x_flat[start:stop].copy().reshape(G_shape)
        tt_cores.append(B)
        start = stop

    return tuple(tucker_cores), tuple(tt_cores)


def t3_to_tensor_train(
        x:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores), each len=d,
                                                                       #   elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
) -> typ.Tuple[NDArray, ...]:                                          # len=d, elm_shape=C+(r[i], N[i], r[i+1])
    """Convert TuckerTensorTrain to tensor train by contracting Tucker bases with TT cores.
    """
    s = match_types('t3_to_tensor_train', x=(x, T3))
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    return tuple(
        xnp.einsum('...aib,...io->...aob', G, B)
        for G, B in zip(x[1], x[0])
        )


def t3_from_tensor_train(
        tt_cores:  typ.Sequence[NDArray],  # len=d, elm_shape=C+(r[i], N[i], r[i+1])
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(N[i], N[i]); identities
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], N[i], r[i+1])
]:
    """Convert tensor train into Tucker tensor train by using identity matrices for Tucker bases.
    """
    s = match_types('t3_from_tensor_train', tt_cores=(tt_cores, 'len=d, elm_shape=C+(r[i], N[i], r[i+1])'))
    use_jax = tree_contains_jax(tt_cores)
    xnp, _, _ = get_backend(False, use_jax)

    tucker_cores = tuple(
        xnp.tensordot(xnp.ones(s['C']), xnp.eye(N), axes=[(), ()]) for N in s['N']
    )
    return tucker_cores, tuple(tt_cores)


def t3_from_canonical(
        factors:  typ.Sequence[NDArray],  # len=d, elm_shape=C+(k, N[i]); k the canonical rank
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(k, N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(k, k, k); superdiagonal
]:
    """Constructs Tucker tensor train from Canonical decomposition.
    """
    s = match_types('t3_from_canonical', factors=(factors, 'len=d, elm_shape=C+(k, N[i])'))
    use_jax = tree_contains_jax(factors)
    xnp, _, _ = get_backend(False, use_jax)

    #
    n = s['k']  # canonical_rank
    I = xnp.eye(n)
    I3 = xnp.einsum('ij,jk,ki->ijk', I, I, I) # 3D tensor with ones on the superdiagonal and zeros elsewhere
    G = xnp.tensordot(xnp.ones(s['C']), I3, axes=[(), ()])

    tt_cores = tuple(G for _ in range(s['d']))
    tucker_cores = tuple(factors)
    return tucker_cores, tt_cores
