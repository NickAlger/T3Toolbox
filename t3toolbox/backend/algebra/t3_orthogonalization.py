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
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.tt_orthogonalization as orth
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import xcat, xprepend
from t3toolbox.backend.base.type_patterns import Spec, match_types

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


# A Tucker core and a TT core per mode, the TT cores not necessarily a chain: the operand of the per-mode sweeps.
_CORES = '(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(rL[i], n[i], rR[i+1])'


def _mode(
        who:  str,  # the function, for its refusal
        ii:   int,  # a mode, 0 <= ii < d; a negative one counts from the end, as a Python index does
        d:    int,  # the number of modes
) -> int:  # the mode, 0 <= ii < d
    """The mode ``ii`` names, or a ``ValueError`` naming the function and ``ii``."""
    if not -d <= ii < d:
        raise ValueError('%s: ii = %d is not a mode of a T3 with %d modes; give 0 <= ii < %d.' % (who, ii, d, d))
    return ii % d


def t3_orthogonality_residual(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        side: str,  # 'left' or 'right', in any case
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest deviation, 0 when exact
    '''Non-enforcing check of T3 *left/right-orthogonal form*: Tucker cores down-orthogonal AND TT
    cores left- (``side='left'``) or right- (``side='right'``) orthogonal, **per stack element**.

    Returns the max-abs deviation from the identity over (each stacked block of), reduced over the
    **non-stack** axes (shape ``C``):

    - Tucker B_i, all i:                 ``einsum('...io,...jo->...ij', B, B) = I``
    - TT G_i, left  (i = 0..d-2):        ``einsum('...aib,...aic->...bc', G, G) = I``
    - TT G_i, right (i = 1..d-1):        ``einsum('...aib,...cib->...ac', G, G) = I``

    The boundary TT core (last for left, first for right) is the center remainder and is not checked.
    This is the form :py:func:`t3_left_orthogonalize` / :py:func:`t3_right_orthogonalize` produce and
    the form ``t3svd(..., assume_orthogonal=...)`` may assume.
    '''
    s = match_types(t3_orthogonality_residual, locals())
    d, n, r = s['d'], s['n'], s['r']
    side = side.lower()
    tucker_cores, tt_cores = x
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    devs = []
    for i in range(d):
        M = xnp.einsum('...io,...jo->...ij', tucker_cores[i], tucker_cores[i])
        devs.append(xnp.max(xnp.abs(M - xnp.eye(n[i])), axis=(-2, -1)))   # keep stack

    if side == 'left':
        for i in range(d - 1):
            M = xnp.einsum('...aib,...aic->...bc', tt_cores[i], tt_cores[i])
            devs.append(xnp.max(xnp.abs(M - xnp.eye(r[i + 1])), axis=(-2, -1)))
    elif side == 'right':
        for i in range(1, d):
            M = xnp.einsum('...aib,...cib->...ac', tt_cores[i], tt_cores[i])
            devs.append(xnp.max(xnp.abs(M - xnp.eye(r[i])), axis=(-2, -1)))
    else:
        raise ValueError("t3_orthogonality_residual: side must be 'left' or 'right'; got %r" % (side,))

    return xnp.max(xnp.stack(devs), axis=0)   # max over the checks, keep the stack C


def t3_left_orthogonalize(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left_tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='orthogonal(tt[d-1]), minimal ranks if x, squashed if x')
]:  # m[i] = min(n[i], N[i]); q[0] = r[0], q[d] = r[d]
    """Left orthogonalize T3: the Tucker cores down-orthogonal, then the TT cores left-orthogonal but the last
    (:py:func:`~t3toolbox.backend.algebra.tt_orthogonalization.tt_left_orthogonalize`), which keeps the right leg.
    """
    match_types(t3_left_orthogonalize, locals())
    down_tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)
    left_tt_cores = orth.tt_left_orthogonalize(tt_cores)
    return (down_tucker_cores, left_tt_cores)


def t3_right_orthogonalize(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right_tt_cores',    len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='orthogonal(tt[0]), minimal ranks if x, squashed if x')
]:  # m[i] = min(n[i], N[i]); q[0] = r[0], q[d] = r[d]
    """Right orthogonalize T3: the Tucker cores down-orthogonal, then the TT cores right-orthogonal but the first
    (:py:func:`~t3toolbox.backend.algebra.tt_orthogonalization.tt_right_orthogonalize`), which keeps the left leg.
    """
    match_types(t3_right_orthogonalize, locals())
    down_tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)
    right_tt_cores = orth.tt_right_orthogonalize(tt_cores)
    return (down_tucker_cores, right_tt_cores)


def _up_orthogonalize_tt_cores_step(
        x: Tuple[
            Annotated[NDArray, Spec(name='B', shape='C+(n, N)')],
            Annotated[NDArray, Spec(name='G', shape='C+(rL, n, rR)')],
        ],  # at one mode: the Tucker core, the TT core
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='C+(m, N)')],       # the Tucker coordinate at that mode, m = min(rL rR, n)
    Annotated[NDArray, Spec(name='U', shape='C+(rL, m, rR)')],  # the up-orthogonal TT core at that mode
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
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rL[i], n[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_coordinates', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='outer_tt_cores',     len='d', elm_shape='C+(rL[i], m[i], rR[i+1])')],
]:  # m[i] = min(rL[i] rR[i+1], n[i])
    """Up-orthogonalize the TT cores, pushing the remainders down onto the Tucker cores below.

    Each mode is done on its own, so the TT cores need not form a chain: a tangent's TT coordinates,
    ``(rL[i], nD[i], rR[i+1])``, are up-orthogonalized the same way.
    """
    match_types(t3_up_orthogonalize_tt_cores, locals())
    _, xmap, _ = get_backend(False, tree_contains_jax(x))
    tucker_coordinates, outer_tt_cores = xmap(_up_orthogonalize_tt_cores_step, x)
    return (tucker_coordinates, outer_tt_cores)


def _down_orthogonalize_tucker_cores_step(
        x: Tuple[
            Annotated[NDArray, Spec(name='B', shape='C+(n, N)')],
            Annotated[NDArray, Spec(name='G', shape='C+(rL, n, rR)')],
        ],  # at one mode: the Tucker core, the TT core
) -> Tuple[
    Annotated[NDArray, Spec(name='new_B', shape='C+(m, N)')],       # the down-orthogonal Tucker core at that mode, m = min(n, N)
    Annotated[NDArray, Spec(name='new_G', shape='C+(rL, m, rR)')],  # the TT core at that mode, the remainder absorbed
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
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rL[i], n[i], rR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],  # m[i] = min(n[i], N[i])
    Annotated[Tuple[NDArray, ...], Spec(name='new_tt_cores',      len='d', elm_shape='C+(rL[i], m[i], rR[i+1])')],
]:
    """Down-orthogonalize the Tucker cores, pushing the remainders up onto the TT cores above.

    Each mode is done on its own, so the TT cores need not form a chain.
    """
    match_types(t3_down_orthogonalize_tucker_cores, locals())
    _, xmap, _ = get_backend(False, tree_contains_jax(x))
    down_tucker_cores, new_tt_cores = xmap(_down_orthogonalize_tucker_cores_step, x)
    return (down_tucker_cores, new_tt_cores)


def t3_down_svd_tucker_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii:        int,                     # the mode; negatives count from the end
        min_rank:  Optional[int] = None,    # a floor on the kept rank k
        max_rank:  Optional[int] = None,    # a cap on the kept rank k
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')],
        ],
        Spec(properties='squashed if x')
    ],  # m[i] = n[i] but at ii
    Annotated[NDArray, Spec(name='ss', shape='C+(k,)')],  # k = m[ii]
]:
    '''Compute SVD of ith tucker core and contract non-orthogonal factor up into the TT-core above.
    '''
    s = match_types(t3_down_svd_tucker_core, locals())
    ii = _mode('t3_down_svd_tucker_core', ii, s['d'])
    tucker_cores, tt_cores = x

    new_G, new_B, ss_x = linalg.down_svd_pair(
        tt_cores[ii], tucker_cores[ii], min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = new_G

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = new_B

    return (tuple(new_tucker_cores), tuple(new_tt_cores)), ss_x


def t3_left_svd_tt_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii:        int,                     # the TT core; negatives count from the end
        min_rank:  Optional[int] = None,    # a floor on the kept rank k
        max_rank:  Optional[int] = None,    # a cap on the kept rank k
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()

        right_boundary: Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')],
        ],
        Spec(properties='squashed if x')
    ],  # q[i] = r[i] but at ii+1
    Annotated[NDArray, Spec(name='ss', shape='C+(k,)')],  # k = q[ii+1]
]:
    '''Compute SVD of ith TT-core left unfolding and contract non-orthogonal factor into the TT-core to the right.

    At the last core (``ii = d-1``) the factor goes into the right boundary leg: ``S V^T`` is contracted with
    ``right_boundary`` (:doc:`/boundary_legs`), so the result closed with ones is the input closed with that
    vector, and its right leg has the size ``k``. ``None`` there raises ``ValueError``: an open leg has nowhere to
    take the factor. Elsewhere ``right_boundary`` is not read.
    '''
    s = match_types(t3_left_svd_tt_core, locals())
    d = s['d']
    ii = _mode('t3_left_svd_tt_core', ii, d)
    tucker_cores, tt_cores = x

    A0_a_i_b = tt_cores[ii]
    new_tt_cores = list(tt_cores)

    if ii < d - 1:
        A_a_i_x, B_x_j_c, ss_x = linalg.left_svd_pair(
            A0_a_i_b, tt_cores[ii + 1], min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )

        new_tt_cores[ii] = A_a_i_x
        new_tt_cores[ii + 1] = B_x_j_c
    else:
        if s['right_open']:
            raise ValueError('t3_left_svd_tt_core: right_boundary is None, and at the last core (ii = %d) the factor '
                             'goes into the right boundary leg; an open leg has nowhere to take it. Close the leg '
                             "(right_boundary='ones' or a vector)." % ii)
        b_R_Cb = tt_operations.tt_boundary_vector(right_boundary, A0_a_i_b, 'right')
        U_i_a_x, ss_x, Vt_x_b = linalg.left_svd(
            A0_a_i_b, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        A_a_i_x = contractions.contract('Ciax,Cx,Cxb,Cb->Ciax', U_i_a_x, ss_x, Vt_x_b, b_R_Cb)
        new_tt_cores[ii] = A_a_i_x

    return (tuple(tucker_cores), tuple(new_tt_cores)), ss_x


def t3_right_svd_tt_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii:        int,                     # the TT core; negatives count from the end
        min_rank:  Optional[int] = None,    # a floor on the kept rank k
        max_rank:  Optional[int] = None,    # a cap on the kept rank k
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()

        left_boundary: Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')],
        ],
        Spec(properties='squashed if x')
    ],  # q[i] = r[i] but at ii
    Annotated[NDArray, Spec(name='ss', shape='C+(k,)')],  # k = q[ii]
]:
    '''Compute SVD of ith TT-core right unfolding and contract non-orthogonal factor into the TT-core to the left.

    At the first core (``ii = 0``) the factor goes into the left boundary leg: ``U S`` is contracted with
    ``left_boundary`` (:doc:`/boundary_legs`), so the result closed with ones is the input closed with that
    vector, and its left leg has the size ``k``. ``None`` there raises ``ValueError``: an open leg has nowhere to
    take the factor. Elsewhere ``left_boundary`` is not read.
    '''
    s = match_types(t3_right_svd_tt_core, locals())
    ii = _mode('t3_right_svd_tt_core', ii, s['d'])
    tucker_cores, tt_cores = x

    B0_b_j_c = tt_cores[ii]
    new_tt_cores = list(tt_cores)

    if ii > 0:
        A_a_i_x, B_x_j_c, ss_x = linalg.right_svd_pair(
            tt_cores[ii - 1], B0_b_j_c, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )

        new_tt_cores[ii-1] = A_a_i_x
        new_tt_cores[ii] = B_x_j_c
    else:
        if s['left_open']:
            raise ValueError('t3_right_svd_tt_core: left_boundary is None, and at the first core (ii = 0) the factor '
                             'goes into the left boundary leg; an open leg has nowhere to take it. Close the leg '
                             "(left_boundary='ones' or a vector).")
        b_L_Ca = tt_operations.tt_boundary_vector(left_boundary, B0_b_j_c, 'left')
        U_a_x, ss_x, Vt_x_j_c = linalg.right_svd(
            B0_b_j_c, min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
        )
        new_tt_cores[ii] = contractions.contract('Ca,Cax,Cx,Cxjc->Cxjc', b_L_Ca, U_a_x, ss_x, Vt_x_j_c)

    return (tuple(tucker_cores), tuple(new_tt_cores)), ss_x


def t3_down_svd_tt_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii:        int,                     # the TT core; negatives count from the end
        min_rank:  Optional[int] = None,    # a floor on the kept rank k
        max_rank:  Optional[int] = None,    # a cap on the kept rank k
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')],
        ],
        Spec(properties='squashed if x')
    ],  # m[i] = n[i] but at ii
    Annotated[NDArray, Spec(name='ss', shape='C+(k,)')],  # k = m[ii]
]:
    '''Compute SVD of ith TT-core matricization and keep non-orthogonal factor with this core.
    '''
    s = match_types(t3_down_svd_tt_core, locals())
    ii = _mode('t3_down_svd_tt_core', ii, s['d'])
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    tucker_cores, tt_cores = x

    U_a_x_b, ss_x, Vt_x_i = linalg.up_svd(tt_cores[ii], min_rank, max_rank, rtol, atol)

    G_a_x_b = xnp.einsum('...axb,...x->...axb', U_a_x_b, ss_x)
    Q_x_o = xnp.einsum('...xi,...io->...xo', Vt_x_i, tucker_cores[ii])

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = G_a_x_b

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = Q_x_o

    return (tuple(new_tucker_cores), tuple(new_tt_cores)), ss_x


def t3_up_svd_tt_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii:        int,                     # the TT core; negatives count from the end
        min_rank:  Optional[int] = None,    # a floor on the kept rank k
        max_rank:  Optional[int] = None,    # a cap on the kept rank k
        rtol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:      Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], m[i], r[i+1])')],
        ],
        Spec(properties='squashed if x')
    ],  # m[i] = n[i] but at ii
    Annotated[NDArray, Spec(name='ss', shape='C+(k,)')],  # k = m[ii]
]:
    '''Compute SVD of ith TT-core matricization and contract non-orthogonal factor down into the tucker core below.
    '''
    s = match_types(t3_up_svd_tt_core, locals())
    ii = _mode('t3_up_svd_tt_core', ii, s['d'])
    tucker_cores, tt_cores = x

    new_G, new_B, ss_x = linalg.up_svd_pair(
        tt_cores[ii], tucker_cores[ii], min_rank=min_rank, max_rank=max_rank, rtol=rtol, atol=atol,
    )

    new_tt_cores = list(tt_cores)
    new_tt_cores[ii] = new_G

    new_tucker_cores = list(tucker_cores)
    new_tucker_cores[ii] = new_B

    return (tuple(new_tucker_cores), tuple(new_tt_cores)), ss_x


def t3_orthogonalize_relative_to_tucker_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii: int,  # the Tucker core kept non-orthogonal; negatives count from the end
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='orthogonal(tucker[ii]), minimal ranks if x, squashed if x')
]:  # q[0] = r[0], q[d] = r[d]
    '''Orthogonalize all cores in the TuckerTensorTrain except for the ith tucker core.
    '''
    s = match_types(t3_orthogonalize_relative_to_tucker_core, locals())
    ii = _mode('t3_orthogonalize_relative_to_tucker_core', ii, s['d'])
    tucker_cores, tt_cores = x

    left_tk, left_tt = t3_down_orthogonalize_tucker_cores((tucker_cores[:ii+1], tt_cores[:ii+1]))
    left_tt = orth.tt_left_orthogonalize(left_tt)

    right_tk = xprepend(left_tk[ii], tucker_cores[ii+1:])
    right_tt = xprepend(left_tt[ii], tt_cores[ii+1:])
    right_tk, right_tt = t3_down_orthogonalize_tucker_cores((right_tk, right_tt))
    right_tt = orth.tt_right_orthogonalize(right_tt)

    new_G, new_B, _ = linalg.up_svd_pair(right_tt[0], right_tk[0])

    new_tk = xcat(left_tk[:ii], xprepend(new_B, right_tk[1:]))
    new_tt = xcat(left_tt[:ii], xprepend(new_G, right_tt[1:]))
    return new_tk, new_tt


def t3_orthogonalize_relative_to_tt_core(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        ii: int,  # the TT core kept non-orthogonal; negatives count from the end
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='orthogonal(tt[ii]), minimal ranks if x, squashed if x')
]:  # m[i] = min(n[i], N[i]); q[0] = r[0], q[d] = r[d]
    '''Orthogonalize all cores in the TuckerTensorTrain except for the ith TT-core.
    '''
    s = match_types(t3_orthogonalize_relative_to_tt_core, locals())
    ii = _mode('t3_orthogonalize_relative_to_tt_core', ii, s['d'])
    tucker_cores, tt_cores = t3_down_orthogonalize_tucker_cores(x)

    left_tk = tucker_cores[:ii+1]
    left_tt = orth.tt_left_orthogonalize(tt_cores[:ii+1])

    right_tk = xprepend(left_tk[ii], tucker_cores[ii+1:])
    right_tt = xprepend(left_tt[ii], tt_cores[ii+1:])
    right_tt = orth.tt_right_orthogonalize(right_tt)

    new_tk = xcat(left_tk[:ii], right_tk)
    new_tt = xcat(left_tt[:ii], right_tt)
    return new_tk, new_tt
