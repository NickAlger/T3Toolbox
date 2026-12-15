# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Constructors for (ragged) Tucker tensor trains from a structure spec (zeros, ones,
corewise-iid Gaussian). Mirrors ``ut3_constructors``."""
import math
import numpy as np
import typing as typ

from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.backend.algebra.algebra_types import MODE_SIZES, TUCKER_RANKS, TT_RANKS

__all__ = [
    't3_zeros',
    't3_ones',
    't3_corewise_randn',
]


def t3_zeros(
        shape:         typ.Sequence[int],         # value=(N[0],...,N[d-1])
        tucker_ranks:  typ.Sequence[int],         # value=(n[0],...,n[d-1])
        tt_ranks:      typ.Sequence[int],         # value=(r[0],...,r[d])
        stack_shape:   typ.Sequence[int] = (),    # value=C

        use_jax:       bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
]:
    """Construct a Tucker tensor train of zeros.
    """
    s = match_types('t3_zeros', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                    tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    xnp, _, _ = get_backend(False, use_jax)
    tucker_cores = tuple(xnp.zeros(C + (n[i], N[i])) for i in range(d))
    tt_cores = tuple(xnp.zeros(C + (r[i], n[i], r[i + 1])) for i in range(d))
    return tucker_cores, tt_cores


def t3_ones(
        shape:        typ.Sequence[int],         # value=(N[0],...,N[d-1])
        stack_shape:  typ.Sequence[int] = (),    # value=C

        use_jax:      bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(1, N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(1, 1, 1)
]:
    """Construct the rank-1 Tucker tensor train representing a tensor full of ones.
    """
    s = match_types('t3_ones', shape=(shape, MODE_SIZES), stack_shape=(stack_shape, 'value=C'))
    d, C, N = s['d'], s['C'], s['N']
    xnp, _, _ = get_backend(False, use_jax)
    tucker_cores = tuple(xnp.ones(C + (1, N[i])) for i in range(d))
    tt_cores = tuple(xnp.ones(C + (1, 1, 1)) for i in range(d))
    return tucker_cores, tt_cores


def t3_corewise_randn(
        shape:         typ.Sequence[int],         # value=(N[0],...,N[d-1])
        tucker_ranks:  typ.Sequence[int],         # value=(n[0],...,n[d-1])
        tt_ranks:      typ.Sequence[int],         # value=(r[0],...,r[d])
        stack_shape:   typ.Sequence[int] = (),    # value=C

        use_jax:       bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
]:
    """Construct a Tucker tensor train with random cores: the entries are independent draws from ``N(0, 1)``, the
    TT cores first, then the Tucker cores.
    """
    s = match_types('t3_corewise_randn', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                    tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    tt_cores = tuple(randn(*(C + (r[i], n[i], r[i + 1])), use_jax=use_jax) for i in range(d))
    tucker_cores = tuple(randn(*(C + (n[i], N[i])), use_jax=use_jax) for i in range(d))
    return tucker_cores, tt_cores
