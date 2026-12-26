# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Linear algebra on uniform supercores (dense-tensor semantics) with mask bookkeeping.

``ut3_scale``/``ut3_add``/``ut3_sum_stack``/``ut3_inner_product``/``ut3_norm_orthogonalized``, and the uniform twins of the core-coordinate gradient and Hessian of
``<z, Phi(theta)>`` (``ut3_inner_product_corewise_*``, the exact Riemannian Hessian's T3-T3 term). Output
masks follow the rank recurrences (add = mask concatenation) on the host (``np``), while the supercores flow
through ``xnp`` (``docs/uniform_masks_vs_ranks.md``).
"""
import numpy as np
from typing import Annotated, Callable, Literal, Optional, Sequence, Tuple, Union
import math

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

if jax_available:          # the custom_jvp rules below need jax itself, not only jnp
    import jax

__all__ = [
    'ut3_zipper_boundary',
    'ut3_even_out',
    'ut3_scale',
    'ut3_add',
    'ut3_direct_sum',
    'ut3_sum_stack',
    'ut3_inner_product',
    'ut3_norm_orthogonalized',
    'ut3_norm',
    'ut3_inner',
    'ut3_inner_product_corewise_transpose',
    'ut3_precompute_inner_product_sweep',
    'ut3_inner_product_corewise_hessian',
    'ut3_inner_product_corewise_hessian_from_sweep',
]


def ut3_even_out(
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
]:
    """The same tensor with the scale spread evenly over the cores: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_even_out`, whose docstring says what for."""
    s = match_types(ut3_even_out, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(x[:2]))
    tk, tt = ut3_masking.ut3_apply_masks(x)
    largest_tk, largest_tt = linalg._largest_magnitude(tk, 2), linalg._largest_magnitude(tt, 3)
    scaled_tk, scaled_tt = tk / largest_tk, tt / largest_tt      # squared in place of tk, tt, whose squares may overflow
    norms = xnp.concatenate([largest_tk[..., 0, 0] * xnp.sqrt(xnp.sum(scaled_tk * scaled_tk, axis=(-2, -1))),
                             largest_tt[..., 0, 0, 0] * xnp.sqrt(xnp.sum(scaled_tt * scaled_tt, axis=(-3, -2, -1)))])
    f = t3_linalg._evening_factors(norms)
    d = s['d']
    return f[:d][..., None, None] * tk, f[d:][..., None, None, None] * tt, x[2], x[3]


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
    Spec(properties='squashed if x, minimal ranks if x, prefix masks if x, orthogonal(tt[d-1]) if x')
]:  # s * x, with x's shape and masks
    """Scale a uniform Tucker tensor train by a number, or each tensor of a stack by its own number (scales the
    last TT supercore slice, so tied Tucker factors stay tied; shape and masks unchanged).

    A stack of numbers (shape ``C``) lines up with the stack axes, as in
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_scale`: tensor ``c`` is scaled by ``s[c]``.
    """
    p = match_types(ut3_scale, locals())
    tk, tt, shape, masks = x
    s_C111 = s if p.took['s'] == 'shape=()' else s[..., None, None, None]  # a stack of numbers, against a core's three axes
    use_jax = tree_contains_jax((x[:2], s))
    xnp, _, _ = get_backend(True, use_jax)
    return tk, xnp.concatenate([tt[:-1], s_C111 * tt[-1:]], axis=0), shape, masks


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
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])')],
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
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx+ny, M)',            real='(mnx[i]⊕mny[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx+ry, nx+ny, rx+ry)', real='(mq[i], mnx[i]⊕mny[i], mq[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx+ny,)',   value='mnx⊕mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx+ry,)', value='mq')],
        ],
        Spec(name='masks')
    ],
]:  # M = max(N, Ny); mq[i] = mrx[i]⊕mry[i] for 0 < i < d, but at the two ends mrx[i]⊕(no slot): the legs are shared
    """The sum of two uniform Tucker tensor trains: the ranks and the masks are concatenated, and the boundary legs are
    shared, the ``k``-th real slot of ``y``'s leg with the ``k``-th of ``x``'s. Their real sizes must agree
    (``ValueError``). ``x`` and ``y`` need not share a padded width; the mode sizes ``shape`` and the stack must match.
    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_add`.
    """
    match_types(ut3_add, locals())
    tk, tt, shape, (tkm, ttm) = ut3_direct_sum(x, y)
    end_masks = [(x[3][1][k], y[3][1][k]) for k in (0, -1)]
    tt, ttm = _share_boundary_legs(tt, ttm, *end_masks, 'ut3_add')
    return tk, tt, shape, (tkm, ttm)


def _share_boundary_legs(
        tt:           Annotated[NDArray, Spec(shape='(d,)+S+(q, m, q)')],                                # the direct sum of some chains
        tt_mask:      Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+S+(q,)')],                 # its mask
        left_masks:   Annotated[Sequence[NDArray], Spec(tags='HOST bool', len='k', elm_shape='S+(a[i],)')],  # the chains' masks at the left leg
        right_masks:  Annotated[Sequence[NDArray], Spec(tags='HOST bool', len='k', elm_shape='S+(b[i],)')],  # at the right leg
        who:          str,                                                                               # the sum, for the message
) -> Tuple[
    Annotated[NDArray, Spec(shape='(d,)+S+(q, m, q)')],
    Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+S+(q,)')],
]:  # the real slots of an end: the first chain's
    """A direct sum of chains with their boundary legs made one, the ``k``-th real slots of all of them in the ``k``-th real
    slot of the first chain's leg."""
    match_types(_share_boundary_legs, locals())
    xnp, _, _ = get_backend(True, is_jax_ndarray(tt))

    def onto_the_first(masks, side):   # HOST, S+(q, q): entry (x, a) is 1 where the leg's slot x goes to slot a
        sizes = [np.asarray(m).sum(axis=-1) for m in masks]         # per element of the stack: they may vary over it
        if any(np.any(size != sizes[0]) for size in sizes):
            raise ValueError('%s: a sum shares its boundary legs, so they need one size; the %s legs have sizes %s. A direct sum joins '
                             'the legs; squash_tails closes them.' % (who, side, ', '.join(str(size.tolist()) for size in sizes)))
        nth = [np.cumsum(m, axis=-1) for m in masks]                # the k-th real slot holds k
        columns = np.concatenate([(n[..., :, None] == nth[0][..., None, :]) & m[..., :, None] & masks[0][..., None, :]
                                  for n, m in zip(nth, masks)], axis=-2)
        others = np.zeros(columns.shape[:-1] + (columns.shape[-2] - columns.shape[-1],))
        return np.concatenate([columns, others], axis=-1).astype(tt.dtype)

    left, right = onto_the_first(left_masks, 'left'), onto_the_first(right_masks, 'right')
    first = contractions.contract('Cxa,Cxib->Caib', left, tt[0])
    tt = xnp.concatenate([first[None], tt[1:]], axis=0)
    last = contractions.contract('Caix,Cxb->Caib', tt[-1], right)
    tt = xnp.concatenate([tt[:-1], last[None]], axis=0)

    new_mask = np.array(tt_mask)
    for k, masks in ((0, left_masks), (-1, right_masks)):
        new_mask[k] = False
        new_mask[k][..., :masks[0].shape[-1]] = masks[0]
    return tt, new_mask


def ut3_direct_sum(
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
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])')],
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
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx+ny, M)',            real='(mnx[i]⊕mny[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx+ry, nx+ny, rx+ry)', real='(mrx[i]⊕mry[i], mnx[i]⊕mny[i], mrx[i+1]⊕mry[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nx+ny,)',   value='mnx⊕mny')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rx+ry,)', value='mrx⊕mry')],
        ],
        Spec(name='masks')
    ],
]:  # M = max(N, Ny); not squashed
    """The direct sum of two uniform chains: every rank adds, the boundary legs included, and the masks are concatenated.
    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_direct_sum`, whose docstring says what for;
    :py:func:`ut3_add` shares the legs. ``x`` and ``y`` need not share a padded width.
    """
    s = match_types(ut3_direct_sum, locals())
    use_jax = tree_contains_jax((x[:2], y[:2]))
    xnp, _, _ = get_backend(True, use_jax)

    tk_x, tt_x, shape, (tkm_x, ttm_x) = x
    tk_y, tt_y, _,     (tkm_y, ttm_y) = y
    d, stack = s['d'], s['C']
    rx, nx = tt_x.shape[-1], tt_x.shape[-2]
    ry, ny = tt_y.shape[-1], tt_y.shape[-2]

    N = max(tk_x.shape[-1], tk_y.shape[-1])
    z_tk = xnp.concatenate([ut3_operations._widen_modes(tk, N) for tk in (tk_x, tk_y)], axis=-2)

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
        axis: Union[int, Sequence[int], None] = None,  # the axes of C summed over; None sums them all
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(m, N)',    real='(mm[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(q, m, q)', real='(mq[i], mm[i], mq[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+S+(m,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+S+(q,)', value='mq')],
        ],
        Spec(name='masks')
    ],
]:  # S what is kept of C; m[i], q[i]: the sums of n[i], r[i] over the axes summed, but q[0] = r[0], q[d] = r[d]
    """Sum the represented dense tensors over stack axes, or over the whole stack: the genuine tensor sum, not a
    corewise sum. The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_sum_stack`.

    The ``k`` elements summed fold into the Tucker rank (merged) and into the TT ranks (block-diagonal), and the masks
    are joined in the same order, so the ranks of the kept elements may still differ. The ``k`` chains share their
    boundary legs, as in :py:func:`ut3_add`, so these need one size over the stack (:doc:`/boundary_legs`).
    """
    s = match_types(ut3_sum_stack, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(x[:2]))

    tk, tt, shape, (tkm, ttm) = x
    C = s['C']
    summed = stacking._stack_axes(axis, len(C), 'ut3_sum_stack')
    if len(summed) == 0:
        return x
    kept = [a for a in range(len(C)) if a not in summed]
    S, k = tuple(C[a] for a in kept), math.prod(C[a] for a in summed)

    def gathered(np_or_jnp, array):  # (d,)+C+own -> (d,)+S+(k,)+own
        moved = np_or_jnp.transpose(array, [0] + [1 + a for a in kept + summed] + list(range(1 + len(C), array.ndim)))
        return moved.reshape((array.shape[0],) + S + (k,) + array.shape[1 + len(C):])

    lead = (s['d'],) + S
    n, N = tk.shape[-2:]
    r = tt.shape[-1]
    I_kk = xnp.eye(k, dtype=tt.dtype)
    new_tk = gathered(xnp, tk).reshape(lead + (k * n, N))                                    # merged into the Tucker rank
    blocks = xnp.einsum('...saib,sx,sy,sz->...xayizb', gathered(xnp, tt), I_kk, I_kk, I_kk)  # block-diagonal in s
    new_tt = blocks.reshape(lead + (k * r, k * n, k * r))
    ttm = gathered(np, ttm)                                                                  # (d+1,)+S+(k, r)
    new_tt, new_ttm = _share_boundary_legs(
        new_tt, ttm.reshape((s['d'] + 1,) + S + (k * r,)), [ttm[0][..., t, :] for t in range(k)],
        [ttm[-1][..., t, :] for t in range(k)], 'ut3_sum_stack')
    return new_tk, new_tt, shape, (gathered(np, tkm).reshape(lead + (k * n,)), new_ttm)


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
        boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(kx, ky) | C+(kx, ky)')]],  # kx = rx, ky = ry; 'open' needs ry = rx
        mask_x:    Annotated[NDArray, Spec(tags='HOST bool', shape='K+C+(rx,)')],                  # x's end mask at this leg
        mask_y:    Annotated[NDArray, Spec(tags='HOST bool', shape='C+(ry,)')],                    # y's end mask at this leg
        side:      Literal['left', 'right'],                                                       # which end
        like:      NDArray,                                                                        # its dtype; numpy or jax
) -> Annotated[NDArray, Spec(shape='K+C+(rx, ry)')]:
    """The matrix a uniform zipper of ``x`` against ``y`` starts from (left) or ends on (right), at one boundary leg:
    zero but between a real slot of ``x`` and a real slot of ``y``.

    ``'ones'`` is ones there; a matrix is taken entry by entry; for an open leg (``'open'``) it is the identity, slot ``k`` of
    ``x`` against slot ``k`` of ``y``. An open leg is one leg of both operands, so its two widths must agree (``ValueError``
    otherwise). It is the uniform form of the start of
    :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right` (pass it as ``start=``). A word
    gives a host array (static structure). See :doc:`/boundary_legs`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_linalg as ut3la
    >>> mask_x, mask_y = np.array([True, False, True]), np.array([False, True, True])
    >>> ut3la.ut3_zipper_boundary('open', mask_x, mask_y, 'left', np.zeros(1)).tolist()   # slot 2 is real in both
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    """
    match_types(ut3_zipper_boundary, locals())
    real = np.asarray(mask_x)[..., :, None] & np.asarray(mask_y)[..., None, :]      # HOST: static structure
    if tt_operations.tt_boundary_is_open(boundary):
        rx, ry = real.shape[-2:]
        if rx != ry:
            raise ValueError('an open %s boundary leg is contracted between the operands, slot k with slot k, so the two must be '
                             'of one width; got %d and %d. Bring the narrower operand to the width of the other with '
                             'widened(r=%d)' % (side, rx, ry, max(rx, ry)))
        real = real & np.eye(rx, dtype=bool)
    real = real.astype(like.dtype)
    if isinstance(boundary, str):
        return real
    if boundary.shape[-2:] != real.shape[-2:]:
        raise ValueError('%s_boundary has shape %s, where the legs are %d and %d slots wide: a matrix between two uniform legs has '
                         'their widths, real slots or not' % ((side, boundary.shape) + real.shape[-2:]))
    xnp, _, _ = get_backend(False, tree_contains_jax((boundary, like)))
    return xnp.asarray(boundary, dtype=like.dtype) * real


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
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])')],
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

        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs ry = rx
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs ry = rx
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains by the plain zipper (no
    orthogonalization; :py:func:`ut3_inner` is the stable form).

    The boundary arguments act as in :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product`:
    ``'ones'`` closes each operand's leg with ones, a matrix as wide as the two legs stands between them, ``'open'``
    contracts the leg between the operands slot by slot. See :doc:`/boundary_legs`.
    """
    match_types(ut3_inner_product, locals())
    use_jax = tree_contains_jax((x[:2], y[:2], left_boundary, right_boundary))
    xnp, _, xscan = get_backend(True, use_jax)

    mtk_x, mtt_x = ut3_masking.ut3_apply_masks(x)
    mtk_y, mtt_y = ut3_masking.ut3_apply_masks(y)
    N = max(mtk_x.shape[-1], mtk_y.shape[-1])
    mtk_x, mtk_y = ut3_operations._widen_modes(mtk_x, N), ut3_operations._widen_modes(mtk_y, N)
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
    largest = linalg._largest_magnitude(Gf, 3)
    scaled = Gf / largest                          # squared in place of Gf, whose squares may overflow
    return largest[..., 0, 0, 0] * xnp.sqrt((scaled * scaled).sum(axis=(-3, -2, -1)))   # over all its legs; keep the stack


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
#     d||T(x)|| = <T(x) / ||T(x)||, dT>,   d<T(x), T(y)> = <dT_x, T(y)> + <T(x), dT_y>,
# with dT the directional derivative of the represented tensor along the core perturbation, obtained by
# jax.jvp of the zipper inner product with the ORTHOGONALIZED other side held fixed: the zipper is plain
# einsums (exact derivative), one operand is orthonormal (well conditioned), and the SVD only ever sees
# primals. Eigenvalue-sensitivity-based derivatives are future work.
# --------------------------------------------------------------------------------------------------
def _norm_value(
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
) -> Annotated[NDArray, Spec(shape='C')]:  # ‖T(x)‖, precise path
    return ut3_norm_orthogonalized(_ut3_left_orthogonalized(x))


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
        legs: Tuple[Literal['open', 'ones'], Literal['open', 'ones']],  # the two boundary arguments
) -> Annotated[NDArray, Spec(shape='C')]:  # <T(x), T(y)>, both orthogonalized first
    return ut3_inner_product(_ut3_left_orthogonalized(x), _ut3_left_orthogonalized(y), *legs)


def _norm_jax(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Callable[[NDArray, NDArray], NDArray]:
    """``(tk, tt) -> ‖T‖`` as a jax custom_jvp closing over the static structure (shape ints, host masks)."""
    @jax.custom_jvp
    def f(tk, tt):
        return _norm_value((tk, tt, shape, masks))

    @f.defjvp
    def f_jvp(primals, tangents):
        tk, tt = primals
        dtk, dtt = tangents
        xo = _ut3_left_orthogonalized((tk, tt, shape, masks))                 # primals only: no SVD derivative
        n = ut3_norm_orthogonalized(xo)
        unit = ut3_scale(xo, 1.0 / n)
        _, d_norm = jax.jvp(lambda a, b: ut3_inner_product(unit, (a, b, shape, masks), 'open', 'open'),
                            (tk, tt), (dtk, dtt))
        return n, d_norm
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
        legs: Tuple[Literal['open', 'ones'], Literal['open', 'ones']],  # the two boundary arguments
) -> Callable[[NDArray, NDArray, NDArray, NDArray], NDArray]:  # (tkx, ttx, tky, tty) -> <T(x), T(y)>
    @jax.custom_jvp
    def f(tkx, ttx, tky, tty):
        return _inner_value((tkx, ttx, shape_x, masks_x), (tky, tty, shape_y, masks_y), legs)

    @f.defjvp
    def f_jvp(primals, tangents):
        tkx, ttx, tky, tty = primals
        dtkx, dttx, dtky, dtty = tangents
        xo = _ut3_left_orthogonalized((tkx, ttx, shape_x, masks_x))
        yo = _ut3_left_orthogonalized((tky, tty, shape_y, masks_y))
        _, d_y = jax.jvp(lambda a, b: ut3_inner_product(xo, (a, b, shape_y, masks_y), *legs),
                         (tky, tty), (dtky, dtty))
        _, d_x = jax.jvp(lambda a, b: ut3_inner_product((a, b, shape_x, masks_x), yo, *legs),
                         (tkx, ttx), (dtkx, dttx))
        return ut3_inner_product(xo, yo, *legs), d_x + d_y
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
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # orthogonalize first, the stable path
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt norm of a uniform Tucker tensor train -- the twin of the ragged ``t3_norm``.

    A closed leg is first contracted with its vector (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`);
    with an open leg (``'open'``) it is the norm of the tensor with that leg as an axis. See :doc:`/boundary_legs`.
    ``use_orthogonalization=True`` (default) then left-orthogonalizes and reads the last core's norm
    (numerically stable; the zipper alternative accumulates roundoff along the chain); its jax derivative is
    the exact multilinear rule above, so ``jax.grad`` through it is finite on any padded train.
    ``False`` is the raw zipper ``sqrt(<x, x>)`` (cheaper, less stable; differentiable by plain autodiff)."""
    match_types(ut3_norm, locals())
    x = ut3_operations.ut3_squash_tails(x, left_boundary, right_boundary)   # a closed leg: one real slot
    tk, tt, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    if not use_orthogonalization:
        x = ut3_even_out(x)         # the products along the zipper then lie between 1 and ||x||^2, up to the sizes
        return xnp.sqrt(xnp.abs(ut3_inner_product(x, x, 'open', 'open')))
    if jax_available and tree_contains_jax((tk, tt)):
        return _norm_jax(shape, masks)(tk, tt)
    return _norm_value(x)


def _absorb_boundary_matrices(x, y, left_boundary, right_boundary):  # uniform T3 data; two boundary arguments
    """A matrix between the legs of ``x`` and ``y`` contracted into the end core of ``x``, whose leg is then ``y``'s: ``x``
    and ``y`` at one padded bond width, and the two boundary arguments, each matrix now ``'open'``."""
    if isinstance(left_boundary, str) and isinstance(right_boundary, str):
        return x, y, left_boundary, right_boundary
    M_Cxa, M_Cxb = _leg_matrices(left_boundary, right_boundary, x[3][1], y[3][1], x[1])
    r = M_Cxa.shape[-1]                                                  # the wider of the two
    x, y = (ut3_operations.ut3_widened(z, z[0].shape[-2], r) for z in (x, y))
    xnp, _, _ = get_backend(True, tree_contains_jax((x[:2], left_boundary, right_boundary)))
    tk, tt = ut3_masking.ut3_apply_masks(x)
    bonds, bonds_y = np.array(x[3][1]), y[3][1]                          # host
    if not isinstance(left_boundary, str):
        tt = xnp.concatenate([contractions.contract('Cxa,Cxib->Caib', M_Cxa, tt[0])[None], tt[1:]], axis=0)
        bonds[0], left_boundary = bonds_y[0], 'open'
    if not isinstance(right_boundary, str):
        tt = xnp.concatenate([tt[:-1], contractions.contract('Caix,Cxb->Caib', tt[-1], M_Cxb)[None]], axis=0)
        bonds[-1], right_boundary = bonds_y[-1], 'open'
    return (tk, tt, x[2], (x[3][0], bonds)), y, left_boundary, right_boundary


def _leg_matrices(
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
        bonds_x:         Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rx,)')],
        bonds_y:         Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(ry,)')],
        like:            NDArray,  # their dtype; numpy or jax
) -> Tuple[
    Annotated[NDArray, Spec(shape='C+(r, r)')],
    Annotated[NDArray, Spec(shape='C+(r, r)')],
]:  # r = max(rx, ry)
    """The matrices between the two legs of ``x`` and ``y`` at each end (:py:func:`ut3_zipper_boundary`), zeros appended to the
    width that both have once widened."""
    r = max(bonds_x.shape[-1], bonds_y.shape[-1])

    def matrix(boundary, end, side):
        M = ut3_zipper_boundary(boundary, bonds_x[end], bonds_y[end], side, like)
        xnp, _, _ = get_backend(True, is_jax_ndarray(M))
        return xnp.pad(M, [(0, 0)] * (M.ndim - 2) + [(0, r - M.shape[-2]), (0, r - M.shape[-1])])
    return matrix(left_boundary, 0, 'left'), matrix(right_boundary, -1, 'right')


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
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])')],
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
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs ry = rx
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs ry = rx

        *,
        use_orthogonalization: bool = True,  # orthogonalize both first, the stable path
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains -- the twin of the ragged
    ``t3_inner_product``. ``'ones'`` closes each operand's leg with ones, a matrix as wide as the two legs
    stands between them, ``'open'`` contracts the leg between the operands slot by slot, so it must have one width in both
    (:doc:`/boundary_legs`). See :py:func:`ut3_norm` for the orthogonalization / autodiff story."""
    match_types(ut3_inner, locals())
    N = max(x[0].shape[-1], y[0].shape[-1])
    x, y = ((ut3_operations._widen_modes(z[0], N),) + tuple(z[1:]) for z in (x, y))
    # a matrix goes into x; close the closed legs: each then has one real slot, slot 0, so closing it again with ones changes nothing
    x, y, *legs = _absorb_boundary_matrices(x, y, left_boundary, right_boundary)
    x, y = (ut3_operations.ut3_squash_tails(z, *legs) for z in (x, y))
    if not use_orthogonalization:   # evened out, the products along the zipper lie between 1 and ||x|| ||y||, up to the sizes
        return ut3_inner_product(ut3_even_out(x), ut3_even_out(y), *legs)
    if jax_available and tree_contains_jax((x[:2], y[:2])):
        return _inner_jax(x[2], x[3], y[2], y[3], legs)(x[0], x[1], y[0], y[1])
    return _inner_value(x, y, legs)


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

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nZ, N)',      real='(mnZ[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(RZ, nZ, RZ)', real='(mRZ[i], mnZ[i], mRZ[i+1])')],
    ],  # z's masked supercores, the legs prepared
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(R, n, R)', real='(mR[i], mn[i], mR[i+1])')],
    ],  # theta's masked supercores
    Literal['open', 'ones'],  # the kernel's boundary argument, both legs: 'ones' or 'open'
]:  # R = r and RZ = rZ with 'ones' on both legs; else both are max(r, rZ), the same real slots
    """What the ragged kernels take for the uniform ``<z, Phi(theta)>``. With ``'ones'`` on both legs: the masked
    cores, closed with ones by the kernel. Otherwise both are padded to one width ``r``, each of z's legs is
    contracted with the uniform boundary matrix (:py:func:`ut3_zipper_boundary`), which leaves it in theta's
    slots, and the kernel contracts the legs slot by slot (``'open'``); the caller cuts the output back to
    theta's width."""
    if all(isinstance(b, str) and b == 'ones' for b in (left_boundary, right_boundary)):
        return _masked_core_pair(z), _masked_core_pair(theta), 'ones'
    xnp, _, _ = get_backend(True, tree_contains_jax((z[:2], theta[:2], left_boundary, right_boundary)))
    Q_L, Q_R = (xnp.asarray(Q) for Q in _leg_matrices(left_boundary, right_boundary, z[3][1], theta[3][1], z[1]))
    r = Q_L.shape[-1]
    z = ut3_operations.ut3_widened(z, z[0].shape[-2], r)
    theta = ut3_operations.ut3_widened(theta, theta[0].shape[-2], r)
    z_tk, z_tt = _masked_core_pair(z)
    G0_Caib = contractions.contract('Cxa,Cxib->Caib', Q_L, z_tt[0])
    z_tt = xnp.concatenate([G0_Caib[None], z_tt[1:]], axis=0)
    Gf_Caib = contractions.contract('Caix,Cxb->Caib', z_tt[-1], Q_R)
    z_tt = xnp.concatenate([z_tt[:-1], Gf_Caib[None]], axis=0)
    return (z_tk, z_tt), _masked_core_pair(theta), 'open'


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
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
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
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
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
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs r = rZ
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
