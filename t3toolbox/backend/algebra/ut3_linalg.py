# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Linear algebra on uniform supercores (dense-tensor semantics) with mask bookkeeping.

``ut3_scale``/``ut3_add``/``ut3_sum_stack``/``ut3_inner_product``/``ut3_norm_orthogonalized``, plus the
weighted-layer ``ut3_weighted_norm``/``ut3_weighted_inner`` (uniform twins of ``t3_weighted_norm``/
``t3_weighted_inner``), and the uniform twins of the core-coordinate gradient and Hessian of
``<z, Phi(theta)>`` (``ut3_inner_product_corewise_*``, the exact Riemannian Hessian's T3-T3 term). Output
masks follow the rank recurrences (add = mask concatenation) on the host (``np``), while the supercores flow
through ``xnp`` (``docs/uniform_masks_vs_ranks.md``).
"""
import numpy as np
from typing import Annotated, Callable, Literal, Optional, Sequence, Tuple, Union
import math

import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

if jax_available:          # the custom_jvp rules below need jax itself, not only jnp
    import jax

__all__ = [
    'ut3_zipper_boundary',
    'ut3_scale',
    'ut3_add',
    'ut3_sum_stack',
    'ut3_inner_product',
    'ut3_norm_orthogonalized',
    'ut3_norm',
    'ut3_distance',
    'ut3_inner',
    'ut3_weighted_norm',
    'ut3_weighted_inner',
    'ut3_inner_product_corewise_transpose',
    'ut3_precompute_inner_product_sweep',
    'ut3_inner_product_corewise_hessian',
    'ut3_inner_product_corewise_hessian_from_sweep',
]


def ut3_scale(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if x, minimal ranks if x, prefix masks if x, orthogonal(tucker[d-1]) if x')
]:  # s * x, with x's shape and masks
    """Scale a uniform Tucker tensor train by a number, or each tensor of a stack by its own number (scales the
    last Tucker supercore slice; shape and masks unchanged).

    A stack of numbers (shape ``C``) lines up with the stack axes, as in
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_scale`: tensor ``c`` is scaled by ``s[c]``.
    """
    p = match_types(ut3_scale, locals())
    tk, tt, shape, masks = x
    s_C11 = s if p.took['s'] == 'shape=()' else s[..., None, None]  # a stack of numbers, against a core's two axes
    use_jax = tree_contains_jax((x[:2], s))
    xnp, _, _ = get_backend(True, use_jax)
    scaled = xnp.concatenate([tk[:-1], s_C11 * tk[-1:]], axis=0)
    return scaled, tt, shape, masks


def ut3_add(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)',      real='(mnx[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)', real='(mrx[i], mnx[i], mrx[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
                ],
                Spec(name='masks')
            ],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)',      real='(mny[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
                ],
                Spec(name='masks')
            ],
        ],  # at x's padded width N; its n and r may be other widths
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx+ny, N)',            real='(mnx[i]⊕mny[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx+ry, nx+ny, rx+ry)', real='(mrx[i]⊕mry[i], mnx[i]⊕mny[i], mrx[i+1]⊕mry[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx+ny,)',   value='mnx⊕mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx+ry,)', value='mrx⊕mry')],
        ],
        Spec(name='masks')
    ],
]:  # not squashed
    """Add two uniform Tucker tensor trains (direct sum): concatenate Tucker supercores along the rank
    axis, block-diagonalize the TT supercores, and concatenate the masks (``shape`` via OR). Vectorized
    over ``(d,)+stack`` (the ``xnp.block`` acts on the last 3 axes). ``x``,``y`` need not share padded
    ``n``/``r``; only ``N``, ``d``, ``stack_shape`` must match (the frontend enforces that).
    """
    s = match_types(ut3_add, locals())
    use_jax = tree_contains_jax((x[:2], y[:2]))
    xnp, _, _ = get_backend(True, use_jax)

    tk_x, tt_x, shape, (tkm_x, ttm_x) = x
    tk_y, tt_y, _,     (tkm_y, ttm_y) = y
    d, stack = s['d'], s['C']
    rx, nx = tt_x.shape[-1], tt_x.shape[-2]
    ry, ny = tt_y.shape[-1], tt_y.shape[-2]

    z_tk = xnp.concatenate([tk_x, tk_y], axis=-2)

    Z = lambda a, b, c: xnp.zeros((d,) + stack + (a, b, c), dtype=xnp.result_type(tt_x, tt_y))
    z_tt = xnp.block([
        [[tt_x,            Z(rx, nx, ry)], [Z(rx, ny, rx), Z(rx, ny, ry)]],
        [[Z(ry, nx, rx),   Z(ry, nx, ry)], [Z(ry, ny, rx), tt_y]],
    ])

    # masks via np (host): + concatenates the rank masks -- the closure under +. The physical `shape` is
    # shared (the frontend enforces x.shape == y.shape), so it passes straight through.
    # np, not xnp: masks are static structure (a jax mask is a tracer under jit). See the module note.
    z_tkm = np.concatenate([tkm_x, tkm_y], axis=-1)         # Tucker ranks add
    z_ttm = np.concatenate([ttm_x, ttm_y], axis=-1)         # TT ranks add
    return z_tk, z_tt, shape, (z_tkm, z_ttm)


def ut3_sum_stack(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+(m, N)',    real='(mm[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+(m,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+(q,)', value='mq')],
        ],
        Spec(name='masks')
    ],
]:  # m[i], q[i]: the sums of n[i], r[i] over C, the boundary legs included
    """Sum the represented dense tensors over the whole stack (the genuine tensor sum, not a corewise
    sum): fold the stack ``S`` into the Tucker rank (merge) and into the TT ranks (block-diagonal over
    all three TT axes via three identities), and likewise reshape the masks. ``S``-fold generalization of
    :py:func:`ut3_add`: the result is the direct sum of the ``S`` chains, the boundary legs included, so closed
    with ones it is the sum of the tensors closed with ones (:doc:`/boundary_legs`).
    """
    s = match_types(ut3_sum_stack, locals())
    use_jax = tree_contains_jax(x[:2])
    xnp, _, _ = get_backend(True, use_jax)

    tk, tt, shape, (tkm, ttm) = x
    d, stack = s['d'], s['C']
    if len(stack) == 0:
        return x
    S = math.prod(stack)

    n, N = tk.shape[-2:]
    rL, nt, rR = tt.shape[-3:]
    I_S = xnp.eye(S, dtype=tt.dtype)

    new_tk = tk.reshape((d, S, n, N)).reshape((d, S * n, N))                       # merge S into Tucker rank
    tt_dSaib = tt.reshape((d, S, rL, nt, rR))
    tt_block = xnp.einsum('dsaib,sx,sy,sz->dxayizb', tt_dSaib, I_S, I_S, I_S)      # block-diagonal in s
    new_tt = tt_block.reshape((d, S * rL, S * nt, S * rR))

    new_tkm = tkm.reshape((d, S * n))                                              # masks reshape the same way
    new_ttm = ttm.reshape((d + 1, S * rR))
    return new_tk, new_tt, shape, (new_tkm, new_ttm)


def _ut3_inner_product_step(
        M_ab: Annotated[NDArray, Spec(shape='C+(a, b)')],  # the carry
        G_x_y: Tuple[
            Annotated[NDArray, Spec(name='Gx', shape='C+(a, o, p)')],
            Annotated[NDArray, Spec(name='Gy', shape='C+(b, o, q)')],
        ],  # one mode
) -> Tuple[
    Annotated[NDArray, Spec(name='M_pq', shape='C+(p, q)')],  # the next carry
    Tuple[int],                                               # (0,): only the last carry is used
]:
    '''One mode of the zipper of :py:func:`ut3_inner_product`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((M_ab, G_x_y)))   # only xnp; it ignores the flag
    Gx_aob, Gy_cod = G_x_y
    M_cd = xnp.einsum('...ab,...aoc,...bod->...cd', M_ab, Gx_aob, Gy_cod)
    return M_cd, (0,)


def ut3_zipper_boundary(
        boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(k,) | C+(k,)')]],  # k = the leg's real length
        mask_x:    Annotated[NDArray, Spec(tags='HOST bool', shape='K+C+(rx,)')],                  # x's end mask at this leg
        mask_y:    Annotated[NDArray, Spec(tags='HOST bool', shape='C+(ry,)')],                    # y's end mask at this leg
        side:      Literal['left', 'right'],                                                       # which end
        like:      NDArray,                                                                        # its dtype; numpy or jax
) -> Annotated[NDArray, Spec(shape='K+C+(rx, ry)')]:
    """The matrix a uniform zipper of ``x`` against ``y`` starts from (left) or ends on (right), at one boundary leg.

    For a closed leg ``v_x v_y^T``, each operand's closing vector in its own real slots (``'ones'``: ones on the real
    slots; an array: the leg's real length). For an open leg (``None``) the 0/1 matrix pairing the ``k``-th real slot
    of ``x`` with the ``k``-th real slot of ``y``, whatever the gaps and the padded widths; the real lengths must agree
    (``ValueError`` otherwise). It is the uniform form of the start of
    :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right` (pass it as ``start=``). An open leg
    gives a host array (static structure). See :doc:`/boundary_legs`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_linalg as ut3la
    >>> mask_x, mask_y = np.array([True, False, True]), np.array([False, True, True, False])
    >>> ut3la.ut3_zipper_boundary(None, mask_x, mask_y, 'left', np.zeros(1)).tolist()   # slot 0 with 1, slot 2 with 2
    [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    """
    match_types(ut3_zipper_boundary, locals())
    if boundary is None:
        E_x = ut3_masking.ut3_end_slots(mask_x, side)
        E_y = ut3_masking.ut3_end_slots(mask_y, side)
        if E_x.shape[-2] != E_y.shape[-2]:
            raise ValueError('an open %s boundary leg is contracted between the operands, so its real lengths '
                             'must agree; got %d and %d' % (side, E_x.shape[-2], E_y.shape[-2]))
        return np.einsum('...ka,...kb->...ab', E_x, E_y).astype(like.dtype)    # HOST: static structure
    if not isinstance(boundary, str) and boundary.ndim > 1:         # one per element of C: the same for all of K
        xnp, _, _ = get_backend(False, tree_contains_jax(boundary))
        boundary_x = xnp.broadcast_to(boundary, mask_x.shape[:-1] + boundary.shape[-1:])
    else:
        boundary_x = boundary
    v_x = ut3_masking.ut3_boundary_vector(boundary_x, mask_x, side, like)
    v_y = ut3_masking.ut3_boundary_vector(boundary, mask_y, side, like)
    return v_x[..., :, None] * v_y[..., None, :]


def ut3_inner_product(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)',      real='(mnx[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)', real='(mrx[i], mnx[i], mrx[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
                ],
                Spec(name='masks')
            ],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)',      real='(mny[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
                ],
                Spec(name='masks')
            ],
        ],  # at x's padded width N; its n and r may be other widths

        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rx[0],) | C+(rx[0],)')]
        ] = 'ones',  # None or a vector needs ry[0] = rx[0], the real lengths
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rx[d],) | C+(rx[d],)')]
        ] = 'ones',  # None or a vector needs ry[d] = rx[d], the real lengths
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains by the plain zipper (no
    orthogonalization; :py:func:`ut3_inner` is the stable form).

    The boundary arguments act as in :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product`:
    ``'ones'`` closes each operand's leg with ones, an array of the leg's real length closes both, ``None``
    contracts the leg between the operands real slot by real slot. See :doc:`/boundary_legs`.
    """
    match_types(ut3_inner_product, locals())
    use_jax = tree_contains_jax((x[:2], y[:2], left_boundary, right_boundary))
    xnp, _, xscan = get_backend(True, use_jax)

    mtk_x, mtt_x = ut3_masking.ut3_apply_masks(x)
    mtk_y, mtt_y = ut3_masking.ut3_apply_masks(y)
    big_x = t3_operations.t3_absorb_tucker_into_tt(mtk_x, mtt_x)   # (d,)+stack+(rL, N, rR)
    big_y = t3_operations.t3_absorb_tucker_into_tt(mtk_y, mtt_y)

    ttm_x, ttm_y = x[3][1], y[3][1]
    dtype = xnp.result_type(big_x, big_y)
    M0 = ut3_zipper_boundary(left_boundary, ttm_x[0], ttm_y[0], 'left', big_x)
    M_end = ut3_zipper_boundary(right_boundary, ttm_x[-1], ttm_y[-1], 'right', big_x)
    M0 = xnp.asarray(xnp.broadcast_to(M0, mtk_x.shape[1:-2] + M0.shape[-2:]), dtype=dtype)
    Mf, _ = xscan(_ut3_inner_product_step, M0, (big_x, big_y))
    return contractions.contract('Cab,Cab->C', Mf, M_end)


def ut3_norm_orthogonalized(
        x: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='orthogonal(tt[d-1])')
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # the norm of the tensor with both boundary legs open
    """Hilbert-Schmidt norm of a left-orthogonal uniform T3 (Tucker cores down-orthogonal, every TT core but
    the last left-orthogonal), read off its last TT core: the Frobenius norm of that core over all its legs.

    It is the norm with both boundary legs open, which is the norm of the closed tensor when each leg has one
    real slot; :py:func:`ut3_norm` closes the legs and orthogonalizes first. Mirrors the ragged ``t3_norm``.
    """
    match_types(ut3_norm_orthogonalized, locals())
    use_jax = tree_contains_jax(x[:2])
    xnp, _, _ = get_backend(True, use_jax)

    _, mtt = ut3_masking.ut3_apply_masks(x)
    Gf = mtt[-1]                                   # last TT core, stack+(r, n, r)
    norm_sq = (Gf * Gf).sum(axis=(-3, -2, -1))     # over all its legs; keep the stack
    return xnp.sqrt(xnp.abs(norm_sq))


def _ut3_left_orthogonalized(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthogonal(tt[d-1]), squashed if data, minimal ranks if data, prefix masks if data')
]:  # down-orthogonal Tucker cores, then left-orthogonal TT cores; q[0] = r[0], q[d] = r[d]
    """The two-step chain the norm fast path assumes: down-orthogonalize the Tucker supercores, then
    left-orthogonalize the TT supercores. Order matters, and neither step alone suffices.

    """
    return ut3_orthogonalization.ut3_left_orthogonalize_tt_cores(
        ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores(data))


# --------------------------------------------------------------------------------------------------
# ut3_norm / ut3_inner: the orthogonalize-then-reduce twins of the ragged t3_norm / t3_inner_product, with
# an autodiff rule that keeps the SVD out of the derivative.
#
# The VALUE goes through the SVD-based left-orthogonalization (precise: the norm of an orthogonal chain is
# the norm of its last core). Differentiating THROUGH that path is not an option: jax's SVD JVP carries
# 1/(s_i^2 - s_j^2) terms, and a padded uniform train has several exactly-zero singular values, so every
# gradient came out NaN. The derivative is instead the exact multilinear rule
#     d<T(x), T(x)> = 2 <T(x), dT>,   d<T(x), T(y)> = <dT_x, T(y)> + <T(x), dT_y>,
# with dT the directional derivative of the represented tensor along the core perturbation, obtained by
# jax.jvp of the zipper inner product with the ORTHOGONALIZED other side held fixed: the zipper is plain
# einsums (exact derivative), one operand is orthonormal (well conditioned), and the SVD only ever sees
# primals. Eigenvalue-sensitivity-based derivatives are future work.
# --------------------------------------------------------------------------------------------------
def _norm_sq_value(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # ‖T(x)‖², precise path
    n = ut3_norm_orthogonalized(_ut3_left_orthogonalized(x))
    return n * n


def _inner_value(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)',      real='(mnx[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)', real='(mrx[i], mnx[i], mrx[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
                ],
                Spec(name='masks')
            ],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)',      real='(mny[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # <T(x), T(y)>, legs open, both orthogonalized first
    return ut3_inner_product(_ut3_left_orthogonalized(x), _ut3_left_orthogonalized(y), None, None)


def _norm_sq_jax(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Callable[[NDArray, NDArray], NDArray]:
    """``(tk, tt) -> ‖T‖²`` as a jax custom_jvp closing over the static structure (shape ints, host masks)."""
    @jax.custom_jvp
    def f(tk, tt):
        return _norm_sq_value((tk, tt, shape, masks))

    @f.defjvp
    def f_jvp(primals, tangents):
        tk, tt = primals
        dtk, dtt = tangents
        xo = _ut3_left_orthogonalized((tk, tt, shape, masks))                 # primals only: no SVD derivative
        _, d_inner = jax.jvp(lambda a, b: ut3_inner_product(xo, (a, b, shape, masks), None, None),
                             (tk, tt), (dtk, dtt))
        return _norm_sq_value((tk, tt, shape, masks)), 2.0 * d_inner
    return f


def _inner_jax(
        shape_x: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks_x: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
        ],
        shape_y: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks_y: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
        ],
) -> Callable[[NDArray, NDArray, NDArray, NDArray], NDArray]:  # (tkx, ttx, tky, tty) -> <T(x), T(y)>
    @jax.custom_jvp
    def f(tkx, ttx, tky, tty):
        return _inner_value((tkx, ttx, shape_x, masks_x), (tky, tty, shape_y, masks_y))

    @f.defjvp
    def f_jvp(primals, tangents):
        tkx, ttx, tky, tty = primals
        dtkx, dttx, dtky, dtty = tangents
        xo = _ut3_left_orthogonalized((tkx, ttx, shape_x, masks_x))
        yo = _ut3_left_orthogonalized((tky, tty, shape_y, masks_y))
        _, d_y = jax.jvp(lambda a, b: ut3_inner_product(xo, (a, b, shape_y, masks_y), None, None),
                         (tky, tty), (dtky, dtty))
        _, d_x = jax.jvp(lambda a, b: ut3_inner_product((a, b, shape_x, masks_x), yo, None, None),
                         (tkx, ttx), (dtkx, dttx))
        return ut3_inner_product(xo, yo, None, None), d_x + d_y
    return f


def ut3_norm(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        use_orthogonalization: bool = True,  # orthogonalize first, the stable path

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt norm of a uniform Tucker tensor train -- the twin of the ragged ``t3_norm``.

    A closed leg is first contracted with its vector (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`);
    with an open leg (``None``) it is the norm of the tensor with that leg as an axis. See :doc:`/boundary_legs`.
    ``use_orthogonalization=True`` (default) then left-orthogonalizes and reads the last core's norm
    (numerically stable; the zipper alternative accumulates roundoff along the chain); its jax derivative is
    the exact multilinear rule above, so ``jax.grad`` through it is finite on any padded train.
    ``False`` is the raw zipper ``sqrt(<x, x>)`` (cheaper, less stable; differentiable by plain autodiff)."""
    match_types(ut3_norm, locals())
    x = ut3_operations.ut3_squash_tails(x, left_boundary, right_boundary)   # a closed leg: one real slot
    tk, tt, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    if not use_orthogonalization:
        return xnp.sqrt(xnp.abs(ut3_inner_product(x, x, None, None)))
    if jax_available and tree_contains_jax((tk, tt)):
        return xnp.sqrt(xnp.abs(_norm_sq_jax(shape, masks)(tk, tt)))
    return xnp.sqrt(xnp.abs(_norm_sq_value(x)))


def ut3_inner(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)',      real='(mnx[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)', real='(mrx[i], mnx[i], mrx[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
                ],
                Spec(name='masks')
            ],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)',      real='(mny[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
                ],
                Spec(name='masks')
            ],
        ],  # at x's padded width N; its n and r may be other widths
        use_orthogonalization: bool = True,  # orthogonalize both first, the stable path

        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rx[0],) | C+(rx[0],)')]
        ] = 'ones',  # None or a vector needs ry[0] = rx[0], the real lengths
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rx[d],) | C+(rx[d],)')]
        ] = 'ones',  # None or a vector needs ry[d] = rx[d], the real lengths
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains -- the twin of the ragged
    ``t3_inner_product``. ``'ones'`` closes each operand's leg with ones, an array of the leg's real length
    closes both, ``None`` contracts the leg between the operands, whose real lengths must agree
    (:doc:`/boundary_legs`). See :py:func:`ut3_norm` for the orthogonalization / autodiff story."""
    match_types(ut3_inner, locals())
    # close the closed legs (each then has one real slot), so what is left is the inner product with legs open
    x = ut3_operations.ut3_squash_tails(x, left_boundary, right_boundary)
    y = ut3_operations.ut3_squash_tails(y, left_boundary, right_boundary)
    if not use_orthogonalization:
        return ut3_inner_product(x, y, None, None)
    if jax_available and tree_contains_jax((x[:2], y[:2])):
        return _inner_jax(x[2], x[3], y[2], y[3])(x[0], x[1], y[0], y[1])
    return _inner_value(x, y)


def ut3_distance(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)',      real='(mnx[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)', real='(mrx[i], mnx[i], mrx[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx,)',   value='mnx')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx,)', value='mrx')],
                ],
                Spec(name='masks')
            ],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)',      real='(mny[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')],
                ],
                Spec(name='masks')
            ],
        ],  # at x's padded width N; its n and r may be other widths
) -> Annotated[NDArray, Spec(shape='C')]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_distance`: ``||x - y||`` with the boundary legs open. The legs
    are compared real slot by real slot, wherever these are."""
    match_types(ut3_distance, locals())
    x, y = ut3_masking._real_slots_first(x), ut3_masking._real_slots_first(y)
    count = lambda z, end: np.asarray(z[3][1][end]).sum(axis=-1)
    for side, end in (('left', 0), ('right', -1)):
        if not np.array_equal(count(x, end), count(y, end)):
            raise ValueError('the %s boundary legs have sizes %s and %s, so these are tensors of different shapes; squash_tails closes '
                             'the legs' % (side, count(x, end), count(y, end)))
    rx, ry = x[1].shape[-1], y[1].shape[-1]
    tucker, tt, shape, (tkm, ttm) = ut3_add(x, ut3_scale(y, -1.0))
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker, tt)))
    m, r = min(rx, ry), rx + ry           # the sum's legs are x's slots, then y's: slot by slot they are one leg
    one = np.zeros((r, r))                # maps the leg: slot k of either to slot k
    one[np.arange(m), np.arange(m)] = one[np.arange(m), rx + np.arange(m)] = 1.0
    one = xnp.asarray(one, dtype=tt.dtype)
    first = xnp.einsum('jk,...kib->...jib', one, tt[0] * ttm[0][..., :, None, None])
    tt = xnp.concatenate([first[None], tt[1:]], axis=0)
    last = xnp.einsum('...aik,jk->...aij', tt[-1] * ttm[-1][..., None, None, :], one)
    tt = xnp.concatenate([tt[:-1], last[None]], axis=0)
    ends = np.array(ttm)
    for end in (0, -1):
        ends[end] = prefix_mask(count(x, end), r)
    return ut3_norm((tucker, tt, shape, (tkm, ends)), left_boundary=None, right_boundary=None)


def ut3_weighted_norm(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
        weights: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x's
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm of a uniform Tucker tensor train -- the norm of the fully-weighted
    network, ``norm(absorb(x, weights))``, a wide boundary leg read against ones. Uniform twin of ``t3_weighted_norm``.

    The plain norm **squares** the inserted diagonals, so ``weights = 1/sigma`` penalises by
    ``1/sigma^2``. Absorbing breaks any orthogonality ``x`` had (that is what the weights do), so the
    orthogonalization here runs on the *weighted* train, as in ragged.

    Weighting does not mask, but the norm does: the reduction is the existing plain uniform norm, which
    masks its own input on entry -- so the garbage padding ``absorb`` passes through is zeroed there,
    where reductions are, not here (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    ``weights``' masks equal ``x``'s (a ``ValueError`` otherwise, from
    :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_absorb_weights`).
    """
    match_types(ut3_weighted_norm, locals(),
                notes={'weights': "The weights' edges are the edges of x, so their padding and masks are the same."})
    weighted = ut3_operations.ut3_absorb_weights(x, weights)
    return ut3_norm(weighted, use_orthogonalization)


def ut3_weighted_inner(
        x_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nA, N)',      real='(mnA[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rA, nA, rA)', real='(mrA[i], mnA[i], mrA[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_A: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nA,)',   real='(mnA[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rA,)', real='(mrA[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(nA,)',   value='mnA')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(rA,)', value='mrA')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x_A's
        x_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nB, N)',      real='(mnB[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rB, nB, rB)', real='(mrB[i], mnB[i], mrB[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],
        weights_B: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nB,)',   real='(mnB[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rB,)', real='(mrB[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+~C+(nB,)',   value='mnB')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+~C+(rB,)', value='mrB')],
                ],
                Spec(name='masks')
            ],
        ],  # an axis of size 1: one set of weights for that axis of the stack; masks equal to x_B's
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt inner product ``<absorb(A, weights_A), absorb(B, weights_B)>`` of two
    weighted uniform Tucker tensor trains, a wide boundary leg read against ones. Uniform twin of ``t3_weighted_inner``.

    A and B must share physical ``shape`` (the same ambient space); their ranks, masks and weights may
    differ from each other. Each operand's weights have *its own* object's masks (a ``ValueError`` otherwise, from
    :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_absorb_weights`).
    """
    match_types(ut3_weighted_inner, locals())
    weighted_A = ut3_operations.ut3_absorb_weights(x_A, weights_A)
    weighted_B = ut3_operations.ut3_absorb_weights(x_B, weights_B)
    return ut3_inner(weighted_A, weighted_B, use_orthogonalization)


# --------------------------------------------------------------------------------------------------
# The inner product <z, Phi(theta)> as a function of the cores: its gradient and Hessian (the T3-T3 term
# of the exact Riemannian Hessian). The uniform twins of t3_linalg's: mask z and theta (and the direction
# theta_hat, with theta's masks) on entry, delegate to the polymorphic ragged kernels, re-mask the output.
# --------------------------------------------------------------------------------------------------
def _masked_core_pair(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:  # masked
    return tuple(ut3_masking.ut3_apply_masks(data))


def _masked_directions(
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point the directions are at
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:  # masked with theta's masks, alike over K
    return tuple(ut3_masking.ut3_apply_masks((core_directions[0], core_directions[1], theta[2], theta[3])))


def _corewise_inputs(
        z: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],  # the fixed uniform T3
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]],
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(RZ, nZ, RZ)', real='(mRZ[i], mnZ[i], mRZ[i+1])')],
    ],  # z's masked supercores, the legs prepared
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(R, n, R)', real='(mR[i], mn[i], mR[i+1])')],
    ],  # theta's masked supercores
    Optional[str],  # the kernel's boundary argument, both legs: 'ones' or None
]:  # R = r and RZ = rZ with 'ones' on both legs; else both are max(r, rZ), the same real slots
    """What the ragged kernels take for the uniform ``<z, Phi(theta)>``. With ``'ones'`` on both legs: the masked
    cores, closed with ones by the kernel. Otherwise both are padded to one width ``r``, each of z's legs is
    contracted with the uniform boundary matrix (:py:func:`ut3_zipper_boundary`), which leaves it in theta's
    slots, and the kernel contracts the legs slot by slot (``None``); the caller cuts the output back to
    theta's width."""
    if isinstance(left_boundary, str) and isinstance(right_boundary, str):
        return _masked_core_pair(z), _masked_core_pair(theta), 'ones'
    xnp, _, _ = get_backend(True, tree_contains_jax((z[:2], theta[:2], left_boundary, right_boundary)))
    r = max(z[1].shape[-1], theta[1].shape[-1])
    z = ut3_operations.ut3_pad_ranks(z, z[0].shape[-2], r)
    theta = ut3_operations.ut3_pad_ranks(theta, theta[0].shape[-2], r)
    z_tk, z_tt = _masked_core_pair(z)
    Q_L = xnp.asarray(ut3_zipper_boundary(left_boundary, z[3][1][0], theta[3][1][0], 'left', z_tt))
    Q_R = xnp.asarray(ut3_zipper_boundary(right_boundary, z[3][1][-1], theta[3][1][-1], 'right', z_tt))
    G0_Caib = contractions.contract('Cxa,Cxib->Caib', Q_L, z_tt[0])
    z_tt = xnp.concatenate([G0_Caib[None], z_tt[1:]], axis=0)
    Gf_Caib = contractions.contract('Caix,Cxb->Caib', z_tt[-1], Q_R)
    z_tt = xnp.concatenate([z_tt[:-1], Gf_Caib[None]], axis=0)
    return (z_tk, z_tt), _masked_core_pair(theta), None


def _cut_to(
        grads: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(R, n, R)', real='(mR[i], mn[i], mR[i+1])')],
        ],  # dG at a width R >= theta's r
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point
) -> Tuple[
    Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:  # at theta's width, masked with theta's masks
    r = theta[1].shape[-1]
    tt = grads[1][..., :r, :, :r]
    return tuple(ut3_masking.ut3_apply_masks((grads[0], tt, theta[2], theta[3])))


def ut3_inner_product_corewise_transpose(
        z: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],  # the fixed uniform T3
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point: its raw cores are the variables

        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
        ] = 'ones',  # None or a vector needs rZ[0] = r[0], the real lengths
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
        ] = 'ones',  # None or a vector needs rZ[d] = r[d], the real lengths
) -> Tuple[
    Annotated[NDArray, Spec(name='Tucker gradient', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
    Annotated[NDArray, Spec(name='TT gradient',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_transpose`: the
    gradient of ``theta -> <z, Phi(theta)>`` with respect to ``theta``'s raw supercores, the legs closed as in
    :py:func:`ut3_inner` with the same boundary arguments (:doc:`/boundary_legs`). ``z`` and ``theta`` are
    masked on entry with their own masks; the output is re-masked with ``theta``'s, so its padding is exactly
    zero. Per stack element, the real block is the ragged gradient of the real blocks."""
    match_types(ut3_inner_product_corewise_transpose, locals())
    use_jax = tree_contains_jax((z[:2], theta[:2], left_boundary, right_boundary))
    xnp, _, _ = get_backend(True, use_jax)
    z_cores, theta_cores, b = _corewise_inputs(z, theta, left_boundary, right_boundary)
    cores = lambda pair: tuple(tuple(supercore) for supercore in pair)       # the kernel runs core by core, on tuples
    grad_tk, grad_tt = t3_linalg.t3_inner_product_corewise_transpose(cores(z_cores), cores(theta_cores), b, b)
    return _cut_to((xnp.stack(tuple(grad_tk), axis=0), xnp.stack(tuple(grad_tt), axis=0)), theta)


def ut3_precompute_inner_product_sweep(
        z: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],  # the fixed uniform T3
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point

        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
        ] = 'ones',  # None or a vector needs rZ[0] = r[0], the real lengths
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
        ] = 'ones',  # None or a vector needs rZ[d] = r[d], the real lengths
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(RZ, nZ, RZ)', real='(mRZ[i], mnZ[i], mRZ[i+1])')],
        ],
        Spec(name='z_cores')
    ],  # z's supercores as the kernel takes them, masked, the legs prepared
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(R, n, R)', real='(mR[i], mn[i], mR[i+1])')],
        ],
        Spec(name='theta_cores')
    ],  # theta's supercores, masked, at the kernel's width
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='zB',  shape='(d,)+C+(nZ, n)',     real='(mnZ[i], mn[i])')],
            Annotated[NDArray, Spec(name='G2',  shape='(d,)+C+(RZ, n, RZ)', real='(mRZ[i], mn[i], mRZ[i+1])')],
            Annotated[NDArray, Spec(name='ZL',  shape='(d,)+C+(RZ, R)',     real='(mRZ[i], mR[i])')],
            Annotated[NDArray, Spec(name='ZR',  shape='(d,)+C+(RZ, R)',     real='(mRZ[i+1], mR[i+1])')],
            Annotated[NDArray, Spec(name='env', shape='(d,)+C+(R, nZ, R)',  real='(mR[i], mnZ[i], mR[i+1])')],
        ],
        Spec(name='sweep')
    ],  # the kernel's sweep on them (t3_precompute_inner_product_sweep)
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_precompute_inner_product_sweep`: the
    ``(z, theta)``-dependent intermediates of the T3-T3 two-hole, once per frame, with the legs closed as in
    :py:func:`ut3_inner` (:doc:`/boundary_legs`). ``z`` and ``theta`` are masked on entry, then the polymorphic
    sweep runs (``d``-prefixed contractions, the zippers' uniform scan). The result carries the cores the sweep
    was computed on, so :py:func:`ut3_inner_product_corewise_hessian_from_sweep` needs only it, ``theta`` and the
    directions."""
    match_types(ut3_precompute_inner_product_sweep, locals())
    z_cores, theta_cores, b = _corewise_inputs(z, theta, left_boundary, right_boundary)
    return z_cores, theta_cores, t3_linalg.t3_precompute_inner_product_sweep(z_cores, theta_cores, b, b)


def ut3_inner_product_corewise_hessian_from_sweep(
        z: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],  # the fixed uniform T3
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        sweep: Tuple[
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
                    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(RZ, nZ, RZ)', real='(mRZ[i], mnZ[i], mRZ[i+1])')],
                ],
                Spec(name='z_cores')
            ],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(R, n, R)', real='(mR[i], mn[i], mR[i+1])')],
                ],
                Spec(name='theta_cores')
            ],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='zB',  shape='(d,)+C+(nZ, n)',     real='(mnZ[i], mn[i])')],
                    Annotated[NDArray, Spec(name='G2',  shape='(d,)+C+(RZ, n, RZ)', real='(mRZ[i], mn[i], mRZ[i+1])')],
                    Annotated[NDArray, Spec(name='ZL',  shape='(d,)+C+(RZ, R)',     real='(mRZ[i], mR[i])')],
                    Annotated[NDArray, Spec(name='ZR',  shape='(d,)+C+(RZ, R)',     real='(mRZ[i+1], mR[i+1])')],
                    Annotated[NDArray, Spec(name='env', shape='(d,)+C+(R, nZ, R)',  real='(mR[i], mnZ[i], mR[i+1])')],
                ],
                Spec(name='sweep')
            ],
        ],  # ut3_precompute_inner_product_sweep(z, theta, ...)
) -> Tuple[
    Annotated[NDArray, Spec(shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],            # Tucker block of K_z theta_hat
    Annotated[NDArray, Spec(shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],  # TT block of K_z theta_hat
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian_from_sweep`:
    the core-coordinate Hessian of ``theta -> <z, Phi(theta)>`` applied to ``theta_hat``, on supercores.

    ``z`` and ``theta`` are masked with their own masks and **``theta_hat`` with ``theta``'s** (a ``K + C``
    direction broadcasts against the ``C`` masks): a second derivative multiplies a direction's padded slot into
    real slots, so garbage there would corrupt the real block. The output is re-masked with ``theta``'s masks
    (exactly-zero padding). Per stack element the real block is the ragged two-hole of the real blocks. The legs
    are closed as the boundary arguments of the sweep say (:doc:`/boundary_legs`); the sweep carries ``z``'s
    cores as it prepared them, so ``z`` is not read again.

    Examples
    --------
    On a varying-rank stack (two elements of different ranks) with forced padding, every element's real block
    is the ragged two-hole's, and the padding is exactly zero:

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.t3_constructors as t3k
    >>> import t3toolbox.backend.algebra.t3_linalg as t3la
    >>> import t3toolbox.backend.algebra.ut3_linalg as ut3la
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> ranks = [((2, 3, 2), (1, 2, 2, 1)), ((3, 2, 2), (1, 3, 2, 1))]   # the two stack elements' ranks
    >>> thetas = [t3k.t3_corewise_randn(shape, *rk) for rk in ranks]
    >>> zs = [t3k.t3_corewise_randn(shape, (3, 3, 3), (1, 3, 3, 1)) for _ in thetas]
    >>> dirs = [t3k.t3_corewise_randn(shape, *rk) for rk in ranks]
    >>> pack = lambda xs: ut3.UniformTuckerTensorTrain.stack(
    ...     [ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x), N=7, n=4, r=4) for x in xs]).data
    >>> Z, TH, D = pack(zs), pack(thetas), pack(dirs)
    >>> sweep = ut3la.ut3_precompute_inner_product_sweep(Z, TH)
    >>> KB, KG = ut3la.ut3_inner_product_corewise_hessian_from_sweep(Z, TH, D[:2], sweep)
    >>> KB.shape, KG.shape                                        # (d,)+C+(n, N), (d,)+C+(r, n, r)
    ((3, 2, 4, 7), (3, 2, 4, 4, 4))
    >>> ok = []
    >>> for c in range(2):
    ...     ref = t3la.t3_inner_product_corewise_hessian(zs[c], thetas[c], dirs[c])
    ...     ok += [np.allclose(KG[i, c][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ref[1])]
    ...     ok += [np.allclose(KB[i, c][:B.shape[0], :B.shape[1]], B) for i, B in enumerate(ref[0])]
    >>> all(ok), float(np.abs(KG[0, 0, 1:]).max())                # real blocks; a padded boundary slot
    (True, 0.0)
    """
    match_types(ut3_inner_product_corewise_hessian_from_sweep, locals())
    z_cores, theta_cores, kernel_sweep = sweep
    dir_tk, dir_tt = _masked_directions(core_directions, theta)
    R, r = theta_cores[1].shape[-1], theta[1].shape[-1]
    if R > r:                                      # theta was padded to z's width: pad the directions alike
        xnp, _, _ = get_backend(True, tree_contains_jax((dir_tk, dir_tt)))
        dir_tt = xnp.pad(dir_tt, ((0, 0),) * (dir_tt.ndim - 3) + ((0, R - r), (0, 0), (0, R - r)))
    grads = t3_linalg.t3_inner_product_corewise_hessian_from_sweep(z_cores, theta_cores, (dir_tk, dir_tt),
                                                                   kernel_sweep)
    return _cut_to(grads, theta)


def ut3_inner_product_corewise_hessian(
        z: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],  # the fixed uniform T3
        theta: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],  # the point
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],

        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
        ] = 'ones',  # None or a vector needs rZ[0] = r[0], the real lengths
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
        ] = 'ones',  # None or a vector needs rZ[d] = r[d], the real lengths
) -> Tuple[
    Annotated[NDArray, Spec(shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],            # Tucker block of K_z theta_hat
    Annotated[NDArray, Spec(shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],  # TT block of K_z theta_hat
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian` (the one-shot
    form: the sweep computed here); see :py:func:`ut3_inner_product_corewise_hessian_from_sweep`. The boundary
    arguments close the legs as in :py:func:`ut3_inner` (:doc:`/boundary_legs`)."""
    match_types(ut3_inner_product_corewise_hessian, locals())
    sweep = ut3_precompute_inner_product_sweep(z, theta, left_boundary, right_boundary)
    return ut3_inner_product_corewise_hessian_from_sweep(z, theta, core_directions, sweep)
