# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Conversions between a (ragged) Tucker tensor train and other representations
(dense tensor, flat vector, plain tensor train, canonical/CP factors)."""
import math
from typing import Annotated, Literal, Sequence, Tuple, Union

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tt_operations
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.algebra.t3_operations import t3_absorb_tucker_into_tt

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
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]:
    """The dense tensor of a Tucker tensor train, with its boundary legs closed or open as given.

    An open leg (``'open'``) is an axis of the result: the left leg before the modes, the right leg after.
    See :doc:`/boundary_legs`.
    """
    match_types(t3_to_dense, locals())
    tucker_cores, tt_cores = x
    return t3_to_dense_chain(tucker_cores, tt_cores, left_boundary, right_boundary)


def t3_to_dense_chain(
        tucker_cores:    Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(n[i], N[i])')],
        tt_cores:        Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]:
    """Chain-contract (Tucker-absorbed) TT cores into a dense tensor -- the representation-agnostic core
    of :py:func:`t3_to_dense`, with the same boundary arguments.

    Works on a ragged core tuple *or* a uniform supercore array: it only zips/indexes the cores and uses
    a leading ``'...'`` for the stack, so a supercore's leading mode axis is consumed by iteration just
    like a tuple. Callers handle the representation-specific pre/post steps (ragged: broadcast to a common
    stack; uniform: mask, then static prefix-slice to the real shape). On a uniform supercore every size is a
    padded width, a closing vector's included.
    """
    s = match_types(t3_to_dense_chain, locals())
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
        x: Tuple[Sequence[NDArray], Sequence[NDArray]],  # a T3's two sequences of cores, or any two of arrays
) -> Annotated[NDArray, Spec(shape='(m,)')]:  # m the number of entries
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
        x_flat:        Annotated[NDArray, Spec(shape='(m,)')],  # the core entries, as t3_to_vector lays them out
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Constructs a T3 from a 1D vector containing the core entries, as :py:func:`t3_to_vector` lays them out.

    The vector has exactly as many entries as the cores; another length raises ``ValueError``.
    """
    s = match_types(t3_from_vector, locals())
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
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(r[i], N[i], r[i+1])')]:
    """Convert TuckerTensorTrain to tensor train by contracting Tucker bases with TT cores.
    """
    s = match_types(t3_to_tensor_train, locals())
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    return tuple(
        xnp.einsum('...aib,...io->...aob', G, B)
        for G, B in zip(x[1], x[0])
        )


def t3_from_tensor_train(
        tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], N[i], r[i+1])')],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(N[i], N[i])')],  # identities
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], N[i], r[i+1])')],
]:
    """Convert tensor train into Tucker tensor train by using identity matrices for Tucker bases.
    """
    s = match_types(t3_from_tensor_train, locals())
    use_jax = tree_contains_jax(tt_cores)
    xnp, _, _ = get_backend(False, use_jax)

    dtype = xnp.result_type(*tt_cores)
    tucker_cores = tuple(
        xnp.tensordot(xnp.ones(s['C'], dtype=dtype), xnp.eye(N, dtype=dtype), axes=[(), ()]) for N in s['N']
    )
    return tucker_cores, tuple(tt_cores)


def t3_from_canonical(
        factors: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(k, N[i])')],  # k the canonical rank
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(k, N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], k, q[i+1])')],
]:  # q[i] = k for 0 < i < d, q[0] = q[d] = 1; the inner TT cores superdiagonal
    """Constructs Tucker tensor train from Canonical decomposition.
    """
    s = match_types(t3_from_canonical, locals())
    use_jax = tree_contains_jax(factors)
    xnp, _, _ = get_backend(False, use_jax)

    #
    n = s['k']  # canonical_rank
    dtype = xnp.result_type(*factors)
    I = xnp.eye(n, dtype=dtype)
    I3 = xnp.einsum('ij,jk,ki->ijk', I, I, I) # 3D tensor with ones on the superdiagonal and zeros elsewhere
    G = xnp.tensordot(xnp.ones(s['C'], dtype=dtype), I3, axes=[(), ()])

    tt_cores = [G for _ in range(s['d'])]
    tt_cores[0] = tt_cores[0].sum(axis=-3, keepdims=True)      # the legs of size 1: the sum over j
    tt_cores[-1] = tt_cores[-1].sum(axis=-1, keepdims=True)
    tt_cores = tuple(tt_cores)
    tucker_cores = tuple(factors)
    return tucker_cores, tt_cores
