# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Constructors for (ragged) Tucker tensor trains from a structure spec (zeros, ones,
corewise-iid Gaussian). Mirrors ``ut3_constructors``."""
import math
import numpy as np
from typing import Annotated, Sequence, Tuple

from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    't3_zeros',
    't3_ones',
    't3_corewise_randn',
]


def t3_zeros(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),

        use_jax: bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Construct a Tucker tensor train of zeros.
    """
    s = match_types(t3_zeros, locals())
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    xnp, _, _ = get_backend(False, use_jax)
    tucker_cores = tuple(xnp.zeros(C + (n[i], N[i])) for i in range(d))
    tt_cores = tuple(xnp.zeros(C + (r[i], n[i], r[i + 1])) for i in range(d))
    return tucker_cores, tt_cores


def t3_ones(
        shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),

        use_jax: bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(1, N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(1, 1, 1)')],
]:
    """Construct the rank-1 Tucker tensor train representing a tensor full of ones.
    """
    s = match_types(t3_ones, locals())
    d, C, N = s['d'], s['C'], s['N']
    xnp, _, _ = get_backend(False, use_jax)
    tucker_cores = tuple(xnp.ones(C + (1, N[i])) for i in range(d))
    tt_cores = tuple(xnp.ones(C + (1, 1, 1)) for i in range(d))
    return tucker_cores, tt_cores


def t3_corewise_randn(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),

        use_jax: bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """Construct a Tucker tensor train with random cores: the entries are independent draws from ``N(0, 1)``, the
    TT cores first, then the Tucker cores.
    """
    s = match_types(t3_corewise_randn, locals())
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    tt_cores = tuple(randn(*(C + (r[i], n[i], r[i + 1])), use_jax=use_jax) for i in range(d))
    tucker_cores = tuple(randn(*(C + (n[i], N[i])), use_jax=use_jax) for i in range(d))
    return tucker_cores, tt_cores
