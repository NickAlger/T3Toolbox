# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Directional orthogonalization sweeps for ragged t3 data.

``t3_left/right_orthogonalize``, the up/down core sweeps, the single-core SVD steps they are
built from, the relative-orthogonalization helpers, and ``t3_orthogonality_residual`` (the
non-enforcing checker behind the safe-mode orthogonal-frame precondition).
"""
import numpy as np
import typing as typ

import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.tt_orthogonalization as orth
from t3toolbox.backend.base.common import *

__all__ = [
    't3_left_orthogonalize',
    't3_right_orthogonalize',
    't3_up_orthogonalize_tt_cores',
    't3_down_orthogonalize_tucker_cores',
    't3_down_svd_tucker_core',
    't3_left_svd_tt_core',
    't3_right_svd_tt_core',
    't3_down_svd_tt_core',
    't3_up_svd_tt_core',
    't3_orthogonalize_relative_to_tucker_core',
    't3_orthogonalize_relative_to_tt_core',
    't3_orthogonality_residual',
]


def t3_orthogonality_residual(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        side: str,  # 'left' or 'right'
) -> NDArray:  # shape = stack_shape; max abs deviation from orthonormality per stack element (0 == exact)
    '''Non-enforcing check of T3 *left/right-orthogonal form*: Tucker cores down-orthogonal AND TT
    cores left- (``side='left'``) or right- (``side='right'``) orthogonal, **per stack element**.

    Returns the max-abs deviation from the identity over (each stacked block of), reduced over the
    **non-stack** axes (shape ``stack_shape``):

    - Tucker B_i, all i:                 ``einsum('...io,...jo->...ij', B, B) = I``
    - TT G_i, left  (i = 0..d-2):        ``einsum('...aib,...aic->...bc', G, G) = I``
    - TT G_i, right (i = 1..d-1):        ``einsum('...aib,...cib->...ac', G, G) = I``

    The boundary TT core (last for left, first for right) is the center remainder and is not checked.
    This is the form :py:func:`t3_left_orthogonalize` / :py:func:`t3_right_orthogonalize` produce and
    the form ``t3svd(..., assume_orthogonal=...)`` may assume.
    '''
    side = side.lower()
    tucker_cores, tt_cores = x
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    devs = []
    for B in tucker_cores:
        M = xnp.einsum('...io,...jo->...ij', B, B)
        devs.append(xnp.max(xnp.abs(M - xnp.eye(B.shape[-2])), axis=(-2, -1)))   # keep stack

    if side == 'left':
        for G in tt_cores[:-1]:
            M = xnp.einsum('...aib,...aic->...bc', G, G)
            devs.append(xnp.max(xnp.abs(M - xnp.eye(G.shape[-1])), axis=(-2, -1)))
    elif side == 'right':
        for G in tt_cores[1:]:
            M = xnp.einsum('...aib,...cib->...ac', G, G)
            devs.append(xnp.max(xnp.abs(M - xnp.eye(G.shape[-3])), axis=(-2, -1)))
    else:
        raise ValueError("side must be 'left' or 'right'; got %r" % (side,))

    return xnp.max(xnp.stack(devs), axis=0)   # max over the checks, keep stack_shape


def t3_left_orthogonalize(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_tucker_cores
    typ.Tuple[NDArray, ...],  # left_tt_cores
]:
    """Left orthogonalize T3.
    """
    down_tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)
    left_tt_cores = orth.tt_left_orthogonalize(tt_cores)
    return (down_tucker_cores, left_tt_cores)


def t3_right_orthogonalize(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_tucker_cores
    typ.Tuple[NDArray, ...],  # right_tt_cores
]:
    """Right orthogonalize T3.
    """
    down_tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)
    right_tt_cores = orth.tt_right_orthogonalize(tt_cores)
    return (down_tucker_cores, right_tt_cores)


def _up_orthogonalize_tt_cores_step(
        x: typ.Tuple[NDArray, NDArray],   # (Bio, Haib): C+(ni,Ni) ; C+(rLi,ni,rR(i+1))
) -> typ.Tuple[
    NDArray,  # Vxo.  tucker coordinate, C+(n2,Ni)
    NDArray,  # Uaxb. up-orthogonal tt core, C+(rLi,n2,rR(i+1))
]:
    """One core of the map of :py:func:`t3_up_orthogonalize_tt_cores`. Closure-free map body --
    ``docs/contributor/scan_body_principles.md``."""
    Bio, Haib = x
    xnp, _, _ = get_backend(False, tree_contains_jax(x))

    stack_shape = Bio.shape[:-2]        # the core stack C (equivalently Haib.shape[:-3])

    rL, n, rR = Haib.shape[-3:]
    H_ab_i = Haib.swapaxes(-2, -1).reshape(stack_shape + (rL * rR, n))

    U_ab_x, ssx, WTxi = xnp.linalg.svd(H_ab_i, full_matrices=False)
    n2 = ssx.shape[-1]
    Uaxb = U_ab_x.reshape(stack_shape + (rL, rR, n2)).swapaxes(-2, -1)

    Cxi = ssx.reshape(stack_shape + (-1, 1)) * WTxi

    Vxo = xnp.einsum('...xi,...io->...xo', Cxi, Bio)
    return (Vxo, Uaxb)


def t3_up_orthogonalize_tt_cores(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_coordinates
    typ.Tuple[NDArray, ...],  # outer_tt_cores
]:
    """Up-orthogonalize the TT cores, pushing the remainders down onto the Tucker cores below.
    """
    use_jax = any([is_jax_ndarray(c) for c in tuple(x[0]) + tuple(x[1])])
    is_uniform = False
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)

    tucker_coordinates, outer_tt_cores = xmap(_up_orthogonalize_tt_cores_step, x)
    return (tucker_coordinates, outer_tt_cores)


def _down_orthogonalize_tucker_cores_step(
        x: typ.Tuple[NDArray, NDArray],   # (Bio, Gaib): C+(ni,Ni) ; C+(rLi,ni,rR(i+1))
) -> typ.Tuple[
    NDArray,  # new_Bxo.  down-orthogonal tucker core, C+(x,Ni)
    NDArray,  # new_Gaxb. tt core with the remainder absorbed, C+(rLi,x,rR(i+1))
]:
    """One core of the map of :py:func:`t3_down_orthogonalize_tucker_cores`. Closure-free map body
    -- ``docs/contributor/scan_body_principles.md``."""
    Bio, Gaib = x
    xnp, _, _ = get_backend(False, tree_contains_jax(x))

    Boi = Bio.swapaxes(-1,-2)

    Uox, ssx, WTxi = xnp.linalg.svd(Boi, full_matrices=False)
    Rxi = xnp.einsum('...x,...xi->...xi', ssx, WTxi)

    new_Gaxb = xnp.einsum('...aib,...xi->...axb', Gaib, Rxi)
    new_Bxo = Uox.swapaxes(-1,-2)
    return (new_Bxo, new_Gaxb)


def t3_down_orthogonalize_tucker_cores(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # down_tucker_cores
    typ.Tuple[NDArray, ...],  # new_tt_cores
]:
    """Down-orthogonalize the Tucker cores, pushing the remainders up onto the TT cores above.
    """
    use_jax = any([is_jax_ndarray(c) for c in tuple(x[0]) + tuple(x[1])])
    is_uniform = False
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)

    down_tucker_cores, new_tt_cores = xmap(_down_orthogonalize_tucker_cores_step, x)
    return (down_tucker_cores, new_tt_cores)


def t3_down_svd_tucker_core(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
        ii: int,  # which frame backend to orthogonalize
        min_rank: int = None,
        max_rank: int = None,
        rtol: float = None,
        atol: float = None,
) -> typ.Tuple[
    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # new_x
    NDArray,  # ss_x. singular values
]:
    '''Compute SVD of ith tucker core and contract non-orthogonal factor up into the TT-core above.
    '''
    tucker_cores, tt_cores = x

    G_a_i_b = tt_cores[ii]
    B_i_o = tucker_cores[ii]

    new_G, new_B, ss_x = linalg.down_svd_pair(
        G_a_i_b, B_i_o, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = new_G

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = new_B

    new_x = (tuple(new_tucker_cores), tuple(new_tt_cores))

    return new_x, ss_x


def t3_left_svd_tt_core(
        x:              typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        ii:             int,                                                      # which tt core to orthogonalize
        min_rank:       int = None,
        max_rank:       int = None,
        rtol:           float = None,
        atol:           float = None,

        right_boundary: typ.Union[NDArray, typ.Literal['ones']] = 'ones',  # shape=(rd,) or stack_shape+(rd,)
) -> typ.Tuple[
    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # new_x
    NDArray,                                                  # singular values, shape=(r(i+1),)
]:
    '''Compute SVD of ith TT-core left unfolding and contract non-orthogonal factor into the TT-core to the right.

    At the last core (``ii = d-1``) the factor goes into the right boundary leg: ``S V^T`` is contracted with
    ``right_boundary`` (:doc:`/boundary_legs`), so the result closed with ones is the input closed with that
    vector. ``None`` there raises ``ValueError``: an open leg has nowhere to take the factor.
    '''
    use_jax = any([is_jax_ndarray(c) for c in tuple(x[0]) + tuple(x[1])])
    is_uniform = False
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)

    #
    tucker_cores, tt_cores = x

    A0_a_i_b = tt_cores[ii]
    new_tt_cores = list(tt_cores)

    if ii < len(x[0]) - 1:
        B0_b_j_c = tt_cores[ii + 1]

        A_a_i_x, B_x_j_c, ss_x = linalg.left_svd_pair(
            A0_a_i_b, B0_b_j_c, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )

        new_tt_cores[ii] = A_a_i_x
        new_tt_cores[ii + 1] = B_x_j_c
    else:
        b_R_Cb = tt_operations.tt_boundary_vector(right_boundary, A0_a_i_b, 'right')
        if b_R_Cb is None:
            raise ValueError('left_svd_tt_core at the last core needs a closed right boundary leg '
                             '(an array or \'ones\'), not None: an open leg cannot take the factor')
        U_i_a_x, ss_x, Vt_x_b = linalg.left_svd(
            A0_a_i_b, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        A_a_i_x = contractions.contract('Ciax,Cx,Cxb,Cb->Ciax', U_i_a_x, ss_x, Vt_x_b, b_R_Cb)
        new_tt_cores[ii] = A_a_i_x

    return (tuple(tucker_cores), tuple(new_tt_cores)), ss_x


def t3_right_svd_tt_core(
        x:             typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        ii:            int,                                                      # which tt core to orthogonalize
        min_rank:      int = None,
        max_rank:      int = None,
        rtol:          float = None,
        atol:          float = None,

        left_boundary: typ.Union[NDArray, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
) -> typ.Tuple[
    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # new_x
    NDArray,                                                  # singular values, shape=(new_ri,)
]:
    '''Compute SVD of ith TT-core right unfolding and contract non-orthogonal factor into the TT-core to the left.

    At the first core (``ii = 0``) the factor goes into the left boundary leg: ``U S`` is contracted with
    ``left_boundary`` (:doc:`/boundary_legs`), so the result closed with ones is the input closed with that
    vector. ``None`` there raises ``ValueError``: an open leg has nowhere to take the factor.
    '''
    use_jax = any([is_jax_ndarray(c) for c in tuple(x[0]) + tuple(x[1])])
    is_uniform = False
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)

    #
    tucker_cores, tt_cores = x

    B0_b_j_c = tt_cores[ii]
    new_tt_cores = list(tt_cores)

    if ii > 0:
        A0_a_i_b = tt_cores[ii - 1]

        A_a_i_x, B_x_j_c, ss_x = linalg.right_svd_pair(
            A0_a_i_b, B0_b_j_c, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )

        new_tt_cores[ii-1] = A_a_i_x
        new_tt_cores[ii] = B_x_j_c
    else:
        b_L_Ca = tt_operations.tt_boundary_vector(left_boundary, B0_b_j_c, 'left')
        if b_L_Ca is None:
            raise ValueError('right_svd_tt_core at the first core needs a closed left boundary leg '
                             '(an array or \'ones\'), not None: an open leg cannot take the factor')
        U_a_x, ss_x, Vt_x_j_c = linalg.right_svd(
            B0_b_j_c, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        B_x_j_c = contractions.contract('Ca,Cax,Cx,Cxjc->Cxjc', b_L_Ca, U_a_x, ss_x, Vt_x_j_c)

        new_tt_cores[ii] = new_tt_cores[ii] = B_x_j_c

    return (tuple(tucker_cores), tuple(new_tt_cores)), ss_x


def t3_down_svd_tt_core(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
        ii: int,  # which tt core to orthogonalize
        min_rank: int = None,
        max_rank: int = None,
        rtol: float = None,
        atol: float = None,
) -> typ.Tuple[
    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # new_x
    NDArray,  # singular values, shape=(new_ni,)
]:
    '''Compute SVD of ith TT-core matricization and keep non-orthogonal factor with this core.
    '''
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    #

    tucker_cores, tt_cores = x

    G0_a_i_b = tt_cores[ii]
    Q0_i_o = tucker_cores[ii]

    U_a_x_b, ss_x, Vt_x_i = linalg.up_svd(G0_a_i_b, min_rank, max_rank, rtol, atol)

    G_a_x_b = xnp.einsum('...axb,...x->...axb', U_a_x_b, ss_x)
    Q_x_o = xnp.einsum('...xi,...io->...xo', Vt_x_i, Q0_i_o)

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = G_a_x_b

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = Q_x_o

    return (tuple(new_tucker_cores), tuple(new_tt_cores)), ss_x


def t3_up_svd_tt_core(
        x: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]], # (tucker_cores, tt_cores)
        ii: int,  # which tt core to orthogonalize
        min_rank: int = None,
        max_rank: int = None,
        rtol: float = None,
        atol: float = None,
) -> typ.Tuple[
    typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # new_x
    NDArray,  # singular values, shape=(new_ni,)
]:
    '''Compute SVD of ith TT-core matricization and contract non-orthogonal factor down into the tucker core below.
    '''
    tucker_cores, tt_cores = x

    G0_a_i_b = tt_cores[ii]
    Q0_i_o = tucker_cores[ii]

    new_G, new_B, ss_x = linalg.up_svd_pair(
        G0_a_i_b, Q0_i_o, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = new_G

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = new_B

    return (tuple(new_tucker_cores), tuple(new_tt_cores)), ss_x


def t3_orthogonalize_relative_to_tucker_core(
        x:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        ii: int,  # index of the tucker core kept non-orthogonal
) -> typ.Tuple[
    typ.Sequence[NDArray],  # tucker_cores
    typ.Sequence[NDArray],  # tt_cores
]:
    '''Orthogonalize all cores in the TuckerTensorTrain except for the ith tucker core.
    '''
    tucker_cores, tt_cores = x

    left_tk = tucker_cores[:ii+1]
    left_tt = tt_cores[:ii+1]
    if len(left_tk) > 0:
        left_tk, left_tt = t3_down_orthogonalize_tucker_cores((left_tk, left_tt))
        left_tt = orth.tt_left_orthogonalize(left_tt)

    right_tk = xprepend(left_tk[ii], tucker_cores[ii+1:])
    right_tt = xprepend(left_tt[ii], tt_cores[ii+1:])
    if len(right_tk) > 0:
        right_tk, right_tt = t3_down_orthogonalize_tucker_cores((right_tk, right_tt))
        right_tt = orth.tt_right_orthogonalize(right_tt)

    B = right_tk[0]
    G = right_tt[0]
    new_G, new_B, _ = linalg.up_svd_pair(G, B)

    new_tk = xcat(left_tk[:ii], xprepend(new_B, right_tk[1:]))
    new_tt = xcat(left_tt[:ii], xprepend(new_G, right_tt[1:]))
    return new_tk, new_tt


def t3_orthogonalize_relative_to_tt_core(
        x:  typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        ii: int,  # index of the TT-core kept non-orthogonal
) -> typ.Tuple[
    typ.Sequence[NDArray],  # tucker_cores
    typ.Sequence[NDArray],  # tt_cores
]:
    '''Orthogonalize all cores in the TuckerTensorTrain except for the ith TT-core.
    '''
    tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)

    left_tk = tucker_cores[:ii+1]
    left_tt = tt_cores[:ii+1]
    if len(left_tk) > 0:
        left_tt = orth.tt_left_orthogonalize(left_tt)

    right_tk = xprepend(left_tk[ii], tucker_cores[ii+1:])
    right_tt = xprepend(left_tt[ii], tt_cores[ii+1:])
    if len(right_tk) > 0:
        right_tt = orth.tt_right_orthogonalize(right_tt)

    new_tk = xcat(left_tk[:ii], right_tk)
    new_tt = xcat(left_tt[:ii], right_tt)
    return new_tk, new_tt




