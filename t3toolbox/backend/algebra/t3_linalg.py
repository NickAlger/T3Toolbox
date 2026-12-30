# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Linear algebra on ragged t3 data, defined w.r.t. the REPRESENTED dense tensor.

``t3_add``/``t3_scale``/``t3_inner_product``/``t3_norm``/``t3_mult`` and the ``t3m_*`` forms
simulate operations on the dense tensor, using the cores only as a computational device (add
concatenates ranks; nothing here is corewise). ``t3_sum_stack`` is the rank-growing tensor sum
over a stack -- not the rank-preserving corewise core sum. The exception, marked by its name, is the
inner product's derivatives in the cores: ``t3_inner_product_corewise_transpose`` (the gradient of
``theta -> <z, Phi(theta)>``) and ``t3_inner_product_corewise_hessian[_from_sweep]`` (its Hessian applied to
directions, the exact Riemannian Hessian's T3-T3 term), with ``t3_precompute_inner_product_sweep``.
"""
import numpy as np
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import math

from t3toolbox.backend.algebra.t3_operations import tt_squash_tails
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.t3_orthogonalization as ragged_orth
import t3toolbox.backend.algebra.t3_svd as ragged_t3svd
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types

if jax_available:          # stop_gradient needs jax itself, not only jnp
    import jax

__all__ = [
    't3_add',
    't3_direct_sum',
    't3_sum_stack',
    't3_even_out',
    't3_scale',
    't3_inner_product',
    't3_norm',
    't3_mult',
    't3m_form_then_round',
    't3m_inplace_fused',
    't3m_swap',
    't3_plus_scalar',
    't3_inner_product_corewise_transpose',
    't3_precompute_inner_product_sweep',
    't3_inner_product_corewise_hessian',
    't3_inner_product_corewise_hessian_from_sweep',
]


def t3_add(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i]+ny[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], nx[i]+ny[i], q[i+1])')],
]:  # q[i] = rx[i] + ry[i] for 0 < i < d, q[0] = rx[0] = ry[0], q[d] = rx[d] = ry[d]
    """The sum of two Tucker tensor trains, as matrices of tensors between their boundary legs: the inner ranks add, and
    the boundary legs are shared, so they must have the same sizes (``ValueError``).

    It is right whatever stands beyond the legs: closed with any vectors, or left open, the result is the sum of the
    operands closed or left open in the same way. :py:func:`t3_direct_sum` joins the legs instead.
    """
    s = match_types(t3_add, locals())
    for side, k in (('left', 0), ('right', -1)):
        if s['rx'][k] != s['ry'][k]:
            raise ValueError('t3_add: a sum shares its boundary legs, and the %s leg of x has size %d where that of y has %d. '
                             't3_direct_sum joins the legs; t3_squash_tails closes them.' % (side, s['rx'][k], s['ry'][k]))
    tucker_cores, tt_cores = t3_direct_sum(x, y)
    return tucker_cores, _share_boundary_legs(tt_cores, 2)


def _share_boundary_legs(
        tt_cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='S+(q[i], m[i], q[i+1])')],  # q[0], q[d]: multiples of k
        k:         int,                                                                              # the chains summed
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='S+(p[i], m[i], p[i+1])')]:  # p[i] = q[i], but p[0] = q[0]/k, p[d] = q[d]/k
    """The direct sum of ``k`` chains with the ``k`` parts of each boundary leg made one: the sum of the chains."""
    s = match_types(_share_boundary_legs, locals())
    cores = list(tt_cores)
    r0, n, r = cores[0].shape[-3:]
    cores[0] = cores[0].reshape(s['S'] + (k, r0 // k, n, r)).sum(axis=-4)
    r, n, rd = cores[-1].shape[-3:]
    cores[-1] = cores[-1].reshape(s['S'] + (r, n, k, rd // k)).sum(axis=-2)
    return tuple(cores)


def t3_direct_sum(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i]+ny[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i]+ry[i], nx[i]+ny[i], rx[i+1]+ry[i+1])')],
]:
    """The direct sum of the chains ``x`` and ``y``: every rank adds, the boundary legs included.

    As matrices of tensors between their two legs it is block diagonal, ``x`` in one block and ``y`` in the other. So it
    is the sum for pieces of a chain: the direct sums of the pieces, joined, are the sum of the wholes. For
    the sum of two tensors, whose legs are shared, see :py:func:`t3_add`. Closed with ones the two are equal.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.backend.algebra.t3_linalg import t3_direct_sum
    >>> np.random.seed(0)
    >>> x, y = (t3t.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 2, 2, 2), (1, 2, 3, 2, 1)) for _ in range(2))
    >>> left  = t3t.TuckerTensorTrain(*t3_direct_sum(x.segment(0, 2).data, y.segment(0, 2).data))
    >>> right = t3t.TuckerTensorTrain(*t3_direct_sum(x.segment(2, 4).data, y.segment(2, 4).data))
    >>> print(np.allclose(t3t.TuckerTensorTrain.concatenate([left, right]).to_dense(), x.to_dense() + y.to_dense()))
    True
    """
    s = match_types(t3_direct_sum, locals())
    C, nx, rx, ny, ry = s['C'], s['nx'], s['rx'], s['ny'], s['ry']
    use_jax = tree_contains_jax((x, y))
    xnp, xmap, _ = get_backend(False, use_jax)

    #
    tucker_cores_x, tt_cores_x = x
    tucker_cores_y, tt_cores_y = y

    tucker_cores_z = [xnp.concatenate([Bx, By], axis=-2) for Bx, By in zip(tucker_cores_x, tucker_cores_y)]

    tt_cores_z = []

    dtype = xnp.result_type(*tt_cores_x, *tt_cores_y)
    for i in range(s['d']):
        G000 = tt_cores_x[i]
        G001 = xnp.zeros(C + (rx[i], nx[i], ry[i + 1]), dtype=dtype)
        G010 = xnp.zeros(C + (rx[i], ny[i], rx[i + 1]), dtype=dtype)
        G011 = xnp.zeros(C + (rx[i], ny[i], ry[i + 1]), dtype=dtype)
        G100 = xnp.zeros(C + (ry[i], nx[i], rx[i + 1]), dtype=dtype)
        G101 = xnp.zeros(C + (ry[i], nx[i], ry[i + 1]), dtype=dtype)
        G110 = xnp.zeros(C + (ry[i], ny[i], rx[i + 1]), dtype=dtype)
        G111 = tt_cores_y[i]
        Gz = xnp.block([[[G000, G001], [G010, G011]], [[G100, G101], [G110, G111]]])
        tt_cores_z.append(Gz)

    return tuple(tucker_cores_z), tuple(tt_cores_z)


def t3_sum_stack(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        axis: Union[int, Sequence[int], None] = None,  # the axes of C summed over; None sums them all
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='S+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='S+(q[i], m[i], q[i+1])')],
]:  # S what is kept of C, k the elements summed: m[i] = k n[i], q[i] = k r[i] for 0 < i < d, q[0] = r[0], q[d] = r[d]
    """Sum the dense tensors represented by a stacked Tucker tensor train over stack axes.

    This is the genuine tensor sum (summing the represented dense tensors), NOT a corewise sum
    of the core arrays. The summed-over stack axes are removed; any remaining stack axes are kept.

    Ranks grow: summing over stack axes whose sizes multiply to S multiplies every Tucker rank and every
    inner TT rank by S. This is the S-fold generalization of t3_add (which is the S=2 case): the stack is folded
    into the Tucker ranks (by merging) and into the TT ranks (block-diagonally), and the S chains share their
    boundary legs, which keep their sizes (:doc:`/boundary_legs`).
    """
    s = match_types(t3_sum_stack, locals())
    stack_shape = s['C']
    tucker_cores, tt_cores = x

    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    #
    m = len(stack_shape)
    summed_axes = stacking._stack_axes(axis, m, 't3_sum_stack')

    if len(summed_axes) == 0: # nothing to sum over
        return tuple(B.copy() for B in tucker_cores), tuple(G.copy() for G in tt_cores)

    kept_axes = [k for k in range(m) if k not in summed_axes]
    KS = tuple(stack_shape[k] for k in kept_axes) # kept stack shape
    S = math.prod([stack_shape[a] for a in summed_axes]) # total size of summed stack axes

    I_ss = xnp.eye(S, dtype=xnp.result_type(*tucker_cores, *tt_cores))

    def _gather_summed_axes(core):  # a core, its summed stack axes gathered into one after the kept ones
        own_axes = list(range(m, core.ndim))
        core = xnp.transpose(core, kept_axes + summed_axes + own_axes)
        own_shape = core.shape[len(kept_axes) + len(summed_axes):]
        return core.reshape(KS + (S,) + own_shape)

    summed_tucker_cores = []
    for B in tucker_cores:
        B_KSsio = _gather_summed_axes(B) # KS + (S, ni, Ni)
        ni, Ni = B_KSsio.shape[-2:]
        B_new = B_KSsio.reshape(KS + (S * ni, Ni)) # merge S into Tucker rank
        summed_tucker_cores.append(B_new)

    summed_tt_cores = []
    for G in tt_cores:
        G_KSsaib = _gather_summed_axes(G) # KS + (S, rLi, ni, rRi)
        rLi, ni, rRi = G_KSsaib.shape[-3:]
        G_block = xnp.einsum('...saib,sx,sy,sz->...xayizb', G_KSsaib, I_ss, I_ss, I_ss) # block diagonal in s
        G_new = G_block.reshape(KS + (S * rLi, S * ni, S * rRi))
        summed_tt_cores.append(G_new)

    return tuple(summed_tucker_cores), _share_boundary_legs(summed_tt_cores, S)


def _evening_factors(
        norms: Annotated[NDArray, Spec(shape='(m,)+C')],  # m = 2d: the norms of the d Tucker cores, then of the d TT cores
) -> Annotated[NDArray, Spec(shape='(m,)+C')]:  # powers of 2 with product 1 over the cores; all ones where a core is zero
    """Numbers that bring the norms near one another. Powers of 2, so that multiplying by them rounds
    nothing. A Tucker core's number depends on its own norm and the mean, so tied factors get one number and stay tied; the TT cores
    take up what the rounding leaves. The tensor does not depend on them, so jax does not differentiate them (the norm of a zero
    core has no gradient)."""
    match_types(_evening_factors, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax(norms))
    if is_jax_ndarray(norms):
        norms = jax.lax.stop_gradient(norms)
    is_zero = norms == 0
    logs = xnp.log2(xnp.where(is_zero, 1.0, norms))
    wanted = xnp.mean(logs, axis=0) - logs
    d = norms.shape[0] // 2
    tucker = xnp.round(wanted[:d])
    left_over = (xnp.sum(wanted[:d], axis=0) - xnp.sum(tucker, axis=0)) / d                # spread over the TT cores
    running = xnp.round(xnp.cumsum(wanted[d:] + left_over, axis=0))                        # rounded so, all exponents
    exponents = xnp.concatenate([tucker, running[:1], running[1:] - running[:-1]], axis=0)  #   still sum to 0
    factors = xnp.ldexp(xnp.ones((), dtype=norms.dtype), exponents.astype(int))
    return xnp.where(xnp.any(is_zero, axis=0), xnp.ones((), dtype=norms.dtype), factors)


def t3_even_out(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
    """The same tensor with the scale spread evenly: every core multiplied by a power of 2, so that their norms agree
    within a factor of 2 or so. Tucker factors tied between modes stay tied. An element of the stack with a zero core is left as it is.

    For the difference of two T3s of nearly the same tensor; ``x - y`` of the frontend does it. A left-orthogonal T3 holds its scale in the last core and
    a right-orthogonal one in the first, and in the difference of the two the rounding errors grow like
    ``eps ||x||**2``; evened out first, like ``eps ||x||``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.backend.algebra.t3_linalg as t3_linalg
    >>> np.random.seed(0)
    >>> x = 1e8 * t3t.TuckerTensorTrain.randn((8, 9, 10), (4, 5, 4), (1, 4, 4, 1))
    >>> left, right = x.t3svd()[0], x.reverse().t3svd()[0].reverse()          # one tensor
    >>> def norm_of_difference(x, y):
    ...     return t3_linalg.t3_norm(t3_linalg.t3_add(x, t3_linalg.t3_scale(y, -1.0)))
    >>> evened = norm_of_difference(t3_linalg.t3_even_out(left.data), t3_linalg.t3_even_out(right.data))
    >>> print(bool(norm_of_difference(left.data, right.data) < 1e-12 * x.norm()), bool(evened < 1e-12 * x.norm()))
    False True
    """
    s = match_types(t3_even_out, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax(x))
    tucker_cores, tt_cores = x
    norms = []
    for A, n_axes in [(B, 2) for B in tucker_cores] + [(G, 3) for G in tt_cores]:
        largest = linalg._largest_magnitude(A, n_axes)
        scaled = A / largest                                    # squared in place of A, whose squares may overflow
        norms.append(largest.reshape(s['C']) * xnp.sqrt(xnp.sum(scaled * scaled, axis=tuple(range(-n_axes, 0)))))
    f = _evening_factors(xnp.stack(norms))
    d = s['d']
    return (tuple(f[i][..., None, None] * B for i, B in enumerate(tucker_cores)),
            tuple(f[d + i][..., None, None, None] * G for i, G in enumerate(tt_cores)))


def t3_scale(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
    ],
    Spec(properties='squashed if x, minimal ranks if x, orthogonal(tt[d-1]) if x')
]:  # the last TT core times s; the Tucker cores copies
    """Multiply a Tucker tensor train by a number, or each tensor of a stack by its own number.

    A number ``s`` (shape ``()``) scales every tensor of the stack. A stack of numbers (shape ``C``) lines up with
    the stack axes: tensor ``c`` is scaled by ``s[c]``. For one stack axis and three modes,
    ``t3_to_dense(t3_scale(x, s))`` is ``s[:, None, None, None] * t3_to_dense(x)``, which is not numpy's alignment
    of ``t3_to_dense(x) * s``.

    The number goes into the last TT core, so Tucker factors tied between modes stay tied (:doc:`/sharing`).
    """
    p = match_types(t3_scale, locals())
    s_C111 = s if p.took['s'] == 'shape=()' else s[..., None, None, None]  # a stack of numbers, against a core's three axes
    tucker_cores, tt_cores = x
    return tuple(B.copy() for B in tucker_cores), tuple(G.copy() for G in tt_cores[:-1]) + (tt_cores[-1] * s_C111,)


def _require_legs_agree(
        who:   str,                             # the function, for its refusal
        s:     TypeMatch,                       # its parse
        a:     Tuple[str, str],                 # one operand: its argument and its bond family
        b:     Tuple[str, str],                 # the other operand, likewise
        ends:  Sequence[Tuple[str, int, Any]],  # (side, bond, boundary argument) of each end
) -> None:
    """At each end, ``'open'`` contracts the leg of ``a`` with the leg of ``b``, so the two need one size; ``'ones'``
    closes each with ones of its own size, and a matrix between them has a size for each (its type says so). On the
    uniform layer a leg's size is its padded width. Raises ``ValueError`` naming ``who``, the boundary argument and
    both operands."""
    uniform = s.tags.get('form') == 'uniform'
    for side, bond, boundary in ends:
        if not tt_operations.tt_boundary_is_open(boundary):
            continue
        legs = (s.pads[a[0]][a[1]], s.pads[b[0]][b[1]]) if uniform else (s[a[1]][bond], s[b[1]][bond])
        if legs[0] != legs[1]:
            raise ValueError("%s: %s_boundary is 'open' and contracts the %s legs of %s and %s, so they need one size; "
                             '%s has a leg of %d and %s of %d.' % (who, side, side, a[0], b[0], a[0], legs[0], b[0], legs[1]))


def _absorb_boundary_matrices(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx[0], ry0) | C+(rx[0], ry0)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx[d], ryd) | C+(rx[d], ryd)')]],
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], nx[i], q[i+1])')],
    ],
    Literal['open', 'ones'],
    Literal['open', 'ones'],
]:  # q = rx, but the matrix's other size at an end that has one
    """The matrix between the legs of ``x`` and ``y`` contracted into the end core of ``x``, whose leg is then ``y``'s and
    meets it open: ``x`` and the two boundary arguments that are left."""
    tucker_cores, tt_cores = tuple(x[0]), list(x[1])
    xnp, _, _ = get_backend(False, tree_contains_jax((x, left_boundary, right_boundary)))
    C = tt_cores[0].shape[:-3]
    if not isinstance(left_boundary, str):
        M_Cxa = xnp.broadcast_to(left_boundary, C + left_boundary.shape[-2:])
        tt_cores[0], left_boundary = contractions.contract('Cxa,Cxib->Caib', M_Cxa, tt_cores[0]), 'open'
    if not isinstance(right_boundary, str):
        M_Cxb = xnp.broadcast_to(right_boundary, C + right_boundary.shape[-2:])
        tt_cores[-1], right_boundary = contractions.contract('Caix,Cxb->Caib', tt_cores[-1], M_Cxb), 'open'
    return (tucker_cores, tuple(tt_cores)), left_boundary, right_boundary


def _zipper_end(
        boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]],
        stack:     Annotated[Tuple[int, ...], Spec(value='K+C')],
        side:      Literal['left', 'right'],
        xnp,
) -> Dict[str, Any]:  # the keyword arguments of the zipper from that end: a matrix is where it starts
    if isinstance(boundary, str):
        return {side + '_boundary': boundary}
    return {'start': xnp.broadcast_to(boundary, stack + boundary.shape[-2:])}


def t3_inner_product(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx[0], ry[0]) | C+(rx[0], ry[0])')]
        ] = 'ones',  # 'open' needs ry[0] = rx[0]
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx[d], ry[d]) | C+(rx[d], ry[d])')]
        ] = 'ones',  # 'open' needs ry[d] = rx[d]

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of the tensors of two Tucker tensor trains.

    What the rest of both networks contributes at an end is a matrix ``M`` between the legs of ``x`` and ``y``:
    ``sum_ab M[a, b] <x_a, y_b>``. ``'open'`` is the identity, the leg contracted between the operands (their sizes must
    agree); ``'ones'`` is ``1 1^T``, each leg closed with ones of its own size. Closed with a vector ``a`` for ``x``
    and ``b`` for ``y`` it is ``a b^T``. See :doc:`/boundary_legs`.
    """
    s = match_types(t3_inner_product, locals())
    _require_legs_agree('t3_inner_product', s, ('x', 'rx'), ('y', 'ry'),
                        (('left', 0, left_boundary), ('right', s['d'], right_boundary)))
    use_jax = tree_contains_jax((x, y, left_boundary, right_boundary))
    xnp, _, _ = get_backend(False, use_jax)

    # A matrix goes into x; close what is closed (such an end then has size 1); an open end is contracted between them.
    x, left_boundary, right_boundary = _absorb_boundary_matrices(x, left_boundary, right_boundary)
    x = (x[0], tt_squash_tails(x[1], left_boundary, right_boundary))
    y = (y[0], tt_squash_tails(y[1], left_boundary, right_boundary))

    if use_orthogonalization:
        x = ragged_orth.t3_left_orthogonalize(x)
        y = ragged_orth.t3_left_orthogonalize(y)
    else:   # evened out, the products along the zipper lie between 1 and ||x|| ||y||, up to the sizes
        x, y = t3_even_out(x), t3_even_out(y)

    tucker_cores_x, tt_cores_x = x
    tucker_cores_y, tt_cores_y = y

    r0 = x[1][0].shape[-3]                          # the left leg, contracted between x and y; 1 at a closed end
    M_sp = xnp.broadcast_to(xnp.eye(r0, dtype=xnp.result_type(*tt_cores_x, *tt_cores_y)), s['C'] + (r0, r0))
    for Bx_ai, Gx_sat, By_bi, Gy_pbq in zip(tucker_cores_x, tt_cores_x, tucker_cores_y, tt_cores_y):
        tmp_ab = xnp.einsum('...ai,...bi->...ab', Bx_ai, By_bi)
        tmp_sbt = xnp.einsum('...sat,...ab->...sbt', Gx_sat, tmp_ab)
        tmp_pbt = xnp.einsum('...sp,...sbt->...pbt', M_sp, tmp_sbt)
        tmp_tq = xnp.einsum('...pbt,...pbq->...tq', tmp_pbt, Gy_pbq)
        M_sp = tmp_tq

    result = xnp.einsum('...tt->...', M_sp)   # the trace: the closed ends have size 1
    return result


def t3_norm(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt (Frobenius) norm of the tensor of a Tucker tensor train.

    A closed end is first contracted with its vector; with an open end (``'open'``) it is the norm of the
    tensor with that leg as an axis. See :doc:`/boundary_legs`.
    """
    match_types(t3_norm, locals())
    use_jax = tree_contains_jax((x, left_boundary, right_boundary))
    xnp, _, _ = get_backend(False, use_jax)

    #
    x = (x[0], tt_squash_tails(x[1], left_boundary, right_boundary))
    if use_orthogonalization:
        x = ragged_orth.t3_left_orthogonalize(x)    # orthonormal as 3-tensors, the left leg included
        Gf = x[1][-1]
        largest = linalg._largest_magnitude(Gf, 3)
        scaled = Gf / largest                       # squared in place of Gf, whose squares may overflow
        return largest[..., 0, 0, 0] * xnp.sqrt((scaled * scaled).sum(axis=(-3, -2, -1)))   # Don't sum over stacked axes

    # honor the flag: the raw zipper; the closed ends have size 1 now
    return xnp.sqrt(xnp.abs(t3_inner_product(x, x, 'open', 'open', use_orthogonalization=False)))


def t3_mult(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i]*ny[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i]*ry[i], nx[i]*ny[i], rx[i+1]*ry[i+1])')],
]:  # squashed if x and y are
    """Pointwise multiply Tucker tensor trains x and y, yielding a Tucker tensor train with multiplied ranks.

    This is the conventional "dumb" algorithm which does not do intermediate rank truncation.
    Ideally, we should also implement the newer "TTM" algorithm at some point.
    """
    s = match_types(t3_mult, locals())
    d, C, N, nx, rx, ny, ry = s['d'], s['C'], s['N'], s['nx'], s['rx'], s['ny'], s['ry']
    use_jax = tree_contains_jax((x, y))
    xnp, xmap, _ = get_backend(False, use_jax)

    #
    tucker_cores_x, tt_cores_x = x
    tucker_cores_y, tt_cores_y = y

    tucker_cores_xy = tuple(xnp.einsum('...io,...jo->...ijo', tucker_cores_x[i], tucker_cores_y[i])
                            .reshape(C + (nx[i] * ny[i], N[i])) for i in range(d))
    tt_cores_xy = tuple(xnp.einsum('...aib,...ujv->...auijbv', tt_cores_x[i], tt_cores_y[i])
                        .reshape(C + (rx[i] * ry[i], nx[i] * ny[i], rx[i + 1] * ry[i + 1])) for i in range(d))

    return tucker_cores_xy, tt_cores_xy


def t3m_form_then_round(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],

        max_tucker_ranks:  Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
        max_tt_ranks:      Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,

        rtol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
]:  # no truncation asked: m[i] = nx[i] ny[i], q[i] = rx[i] ry[i]; else no larger, but q[0], q[d] the same, and left-orthogonal
    '''Elementwise product ``x ⊙ y`` -- method (a): form the full product, then round.

    Forms the full Khatri-Rao/Kronecker product (:py:func:`t3_mult`, multiplied ranks) and, if any
    truncation is requested, rounds it with :py:func:`t3svd`; with no truncation it returns the exact
    full product directly. The forming step is embarrassingly parallel (no sweep) but materializes the
    whole product -- see ``docs/ttm_t3m_ht_note.tex`` for the cost trade-off vs the fused / swap methods.
    Stack-aware with max-rank truncation; ``rtol``/``atol`` require unstacked. The boundary legs are kept, multiplied, and
    not truncated: a cap at an end of ``max_tt_ranks`` is not read.
    '''
    match_types(t3m_form_then_round, locals())
    product = t3_mult(x, y)
    if max_tucker_ranks is None and max_tt_ranks is None and rtol is None and atol is None:
        return product
    rounded, _, _ = ragged_t3svd.t3svd(
        product, max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks, rtol=rtol, atol=atol)    # the boundary legs are kept
    return rounded


def t3m_inplace_fused(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
        ],
        y: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
        ],

        max_tucker_ranks:  Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
        max_tt_ranks:      Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,

        rtol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
]:  # no truncation asked: m[i] = nx[i] ny[i], q[i] = rx[i] ry[i]; else no larger, but q[0], q[d] the same, and left-orthogonal
    '''Elementwise product ``x ⊙ y`` -- method (b): a fused left-to-right sweep that truncates as it
    goes, never materializing the full product (the workhorse; see ``docs/ttm_t3m_ht_note.tex``).

    Right-orthogonalizes the two central TTs separately (the Kronecker of right-canonical cores is
    right-canonical, so the product's central TT is right-canonical without being formed), then sweeps
    left to right carrying the *separate* ``(r_x, r_y)`` bonds. At each mode it builds the product core
    on the fly, then does the **joint** per-site T3 truncation (the Tucker rank, weighted by the
    canonical environment, then the TT bond) -- both truncations are optimal because the right side is
    right-canonical. ``O(d·r⁴)``, memory ``O(r̃·n²·r²)`` (one site). Stack-aware with max-rank
    truncation; ``rtol``/``atol`` require unstacked. No truncation requested -> the exact full product. The boundary
    legs are kept, multiplied, and not truncated: a cap at an end of ``max_tt_ranks`` is not read.
    '''
    s = match_types(t3m_inplace_fused, locals())
    if max_tucker_ranks is None and max_tt_ranks is None and rtol is None and atol is None:
        return t3_mult(x, y)

    Bx, Gx = x
    By, Gy = y
    d = s['d']
    use_jax = tree_contains_jax((x, y))
    xnp, _, _ = get_backend(False, use_jax)
    mtr = ranks.normalize_max_ranks(max_tucker_ranks, d, 't3m_inplace_fused', 'max_tucker_ranks')
    mrr = ranks.normalize_max_ranks(max_tt_ranks, d + 1, 't3m_inplace_fused', 'max_tt_ranks')

    # Right-orthogonalize each central TT (the product's central TT is then implicitly right-canonical).
    Gx = orth.tt_right_orthogonalize(Gx)
    Gy = orth.tt_right_orthogonalize(Gy)

    stack = s['C']
    out_tucker = []
    out_tt = []
    # left center: [center_bond, r_x, r_y]. The product's left leg is the pair of the operands' legs, x's varying slowest
    r0x, r0y = Gx[0].shape[-3], Gy[0].shape[-3]
    carry = xnp.broadcast_to(xnp.eye(r0x * r0y, dtype=Gx[0].dtype).reshape(r0x * r0y, r0x, r0y), stack + (r0x * r0y, r0x, r0y))
    for ii in range(d):
        Gxi, Gyi, Bxi, Byi = Gx[ii], Gy[ii], Bx[ii], By[ii]
        t = carry.shape[-3]
        nA, cA = Gxi.shape[-2], Gxi.shape[-1]
        nB, cB = Gyi.shape[-2], Gyi.shape[-1]
        N = Bxi.shape[-1]
        P, C2 = nA * nB, cA * cB

        # Product core at this site: contract the carry with the two central cores.
        site = xnp.einsum('...tab,...anc,...bme->...tnmce', carry, Gxi, Gyi)  # [t, nA, nB, cA, cB]
        site = site.reshape(stack + (t, P, C2))                               # [t, n^2, r^2]

        # Tucker factor W = B_x ⊙ B_y; orthonormalize (full SVD, no truncation): W = Uw diag(sw) Vt.
        W = xnp.einsum('...nx,...mx->...nmx', Bxi, Byi).reshape(stack + (P, N))
        Uw, sw, Vt = linalg.truncated_svd(W)
        Btilde_full = Vt                                     # row-orthonormal Tucker factor [k, N]
        Mw = xnp.einsum('...pk,...k->...pk', Uw, sw)         # remainder [n^2, k] -> into the site
        site = xnp.einsum('...tpc,...pk->...tkc', site, Mw)  # [t, k, r^2]
        k = site.shape[-2]

        # Joint Tucker truncation (weighted by the canonical environment t and r^2): SVD over the
        # tucker leg.  site -> [k, t*r^2].
        env = xnp.moveaxis(site, -2, -3).reshape(stack + (k, t * C2))
        Qt, st, Vt2 = linalg.truncated_svd(env, max_rank=mtr[ii], rtol=rtol, atol=atol)
        ntil = Qt.shape[-1]
        out_tucker.append(xnp.einsum('...kr,...kN->...rN', Qt, Btilde_full))   # [ntil, N]
        site = (xnp.einsum('...r,...rc->...rc', st, Vt2)                       # [ntil, t*r^2]
                .reshape(stack + (ntil, t, C2)))
        site = xnp.moveaxis(site, -3, -2)                                      # [t, ntil, r^2]

        if ii < d - 1:
            # Joint TT-bond truncation: SVD over (t, ntil) vs r^2.
            A = site.reshape(stack + (t * ntil, C2))
            Ac, sc, Vc = linalg.truncated_svd(A, max_rank=mrr[ii + 1], rtol=rtol, atol=atol)
            rnew = Ac.shape[-1]
            out_tt.append(Ac.reshape(stack + (t, ntil, rnew)))
            carry = (xnp.einsum('...r,...rc->...rc', sc, Vc)
                     .reshape(stack + (rnew, cA, cB)))                          # next carry [rnew, r_x, r_y]
        else:
            out_tt.append(site.reshape(stack + (t, ntil, C2)))  # C2: the right leg, kept whole

    return tuple(out_tucker), tuple(out_tt)


def _t3m_swap_pair(
        eL: Tuple[
            Annotated[NDArray, Spec(name='G', shape='stack+(a, nL, b)')],
            Annotated[NDArray, Spec(name='B', shape='stack+(nL, NL)')],
            Annotated[int, Spec(name='mode', shape='()')],
        ],  # the left element of the chain, a list [G, B, mode]: a TT core, its Tucker core, its mode
        eR: Tuple[
            Annotated[NDArray, Spec(name='G', shape='stack+(b, nR, c)')],
            Annotated[NDArray, Spec(name='B', shape='stack+(nR, NR)')],
            Annotated[int, Spec(name='mode', shape='()')],
        ],  # the right element, likewise

        push:      Literal['left', 'right'],  # which side the orthogonality center lands on
        max_rank:  Optional[int],
        rtol:      Optional[float],           # tail tolerance, as in truncated_svd; requires stack = ()
        atol:      Optional[float],           # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='G', shape='stack+(a, nR, q)')],
        Annotated[NDArray, Spec(name='B', shape='stack+(nR, NR)')],
        Annotated[int, Spec(name='mode', shape='()')],
    ],  # the new left element, a list: eR's mode
    Tuple[
        Annotated[NDArray, Spec(name='G', shape='stack+(q, nL, c)')],
        Annotated[NDArray, Spec(name='B', shape='stack+(nL, NL)')],
        Annotated[int, Spec(name='mode', shape='()')],
    ],  # the new right element, a list: eL's mode
]:
    '''Swap two adjacent T3M chain elements via a centered truncated SVD.

    The two central cores share their middle bond; contracting and re-splitting with the
    physical legs grouped the other way swaps the legs (and their Tucker factors / mode
    labels ride along). ``push`` controls where the singular values -- hence the
    orthogonality center -- land, so the caller keeps the center co-located with the swap.
    '''
    GL, BL, mL = eL
    GR, BR, mR = eR
    xnp, _, _ = get_backend(False, is_jax_ndarray(GL) or is_jax_ndarray(GR))

    stack = GL.shape[:-3]
    a, nL, b = GL.shape[-3:]
    _, nR, c = GR.shape[-3:]
    T = xnp.einsum('...anb,...bmc->...anmc', GL, GR)            # stack+(a, nL, nR, c)
    T = xnp.moveaxis(T, -3, -2)                                 # stack+(a, nR, nL, c)
    M = T.reshape(stack + (a * nR, nL * c))
    U, s, Vt = linalg.truncated_svd(M, max_rank=max_rank, rtol=rtol, atol=atol)
    rp = s.shape[-1]
    if push == 'right':
        newGL = U.reshape(stack + (a, nR, rp))                  # left-orth, physical nR
        newGR = (s[..., :, None] * Vt).reshape(stack + (rp, nL, c))
    else:                                                       # push left -> center at left core
        newGL = (U * s[..., None, :]).reshape(stack + (a, nR, rp))
        newGR = Vt.reshape(stack + (rp, nL, c))                 # right-orth, physical nL
    return [newGL, BR, mR], [newGR, BL, mL]                     # Tucker factors / modes swap


def _t3m_contract_pair(
        eL: Tuple[
            Annotated[NDArray, Spec(name='G', shape='stack+(a, nA, b)')],
            Annotated[NDArray, Spec(name='B', shape='stack+(nA, N)')],
            Annotated[int, Spec(name='mode', shape='()')],
        ],  # a_i, a list [G, B, mode]: a TT core, its Tucker core, its mode
        eR: Tuple[
            Annotated[NDArray, Spec(name='G', shape='stack+(b, nB, c)')],
            Annotated[NDArray, Spec(name='B', shape='stack+(nB, N)')],
            Annotated[int, Spec(name='mode', shape='()')],
        ],  # b_i, likewise, at the same mode

        max_tucker_rank:  Optional[int],
        rtol:             Optional[float],  # tail tolerance, as in truncated_svd; requires stack = ()
        atol:             Optional[float],  # tail tolerance, as in truncated_svd; requires stack = ()
) -> Tuple[
    Annotated[NDArray, Spec(name='G', shape='stack+(a, m, c)')],
    Annotated[NDArray, Spec(name='B', shape='stack+(m, N)')],
    Annotated[int, Spec(name='mode', shape='()')],
]:  # m_i, a list, at the same mode
    '''Merge a same-mode pair (a_i, b_i) into the product core m_i.

    COPY-merges the Tucker factors (row-wise Khatri-Rao) and fuses the central cores, then
    applies the joint per-site Tucker truncation (the leg ``nA*nB`` weighted by the
    canonical environment of both bonds, as ``t3svd`` does). With the center at the pair the
    environment is orthonormal, so the truncation is optimal; m_i is left as the new center.
    '''
    Ga, Ba, mi = eL
    Gb, Bb, _  = eR
    xnp, _, _ = get_backend(False, is_jax_ndarray(Ga) or is_jax_ndarray(Gb))

    stack = Ga.shape[:-3]
    aL, nA, b = Ga.shape[-3:]
    _, nB, c = Gb.shape[-3:]
    N = Ba.shape[-1]
    P = nA * nB
    site = xnp.einsum('...anb,...bmc->...anmc', Ga, Gb).reshape(stack + (aL, P, c))
    W = xnp.einsum('...nx,...mx->...nmx', Ba, Bb).reshape(stack + (P, N))   # Khatri-Rao Tucker factor
    Uw, sw, Vt = linalg.truncated_svd(W)                       # lossless orthonormalize of W
    Btilde_full = Vt                                           # [k, N]
    Mw = Uw * sw[..., None, :]                                 # [P, k] -> folded into the site
    site = xnp.einsum('...apc,...pk->...akc', site, Mw)        # [aL, k, c]
    k = site.shape[-2]
    env = xnp.moveaxis(site, -2, -3).reshape(stack + (k, aL * c))           # weighted env (both bonds orth)
    Qt, st, Vt2 = linalg.truncated_svd(env, max_rank=max_tucker_rank, rtol=rtol, atol=atol)
    ntil = st.shape[-1]
    Btilde = xnp.einsum('...kr,...kN->...rN', Qt, Btilde_full)              # [ntil, N] new Tucker factor
    site = (st[..., :, None] * Vt2).reshape(stack + (ntil, aL, c))
    site = xnp.moveaxis(site, -3, -2)                          # [aL, ntil, c] = m_i central core (center)
    return [site, Btilde, mi]


def _t3m_move_center(
        chain:  List[list],  # of [G, B, mode], as in _t3m_swap_pair; the TT cores crossed are replaced in place
        frm:    int,         # the center's index in the chain
        to:     int,         # where it goes
) -> int:                    # to
    '''Move the orthogonality center from index ``frm`` to ``to`` with no truncation.

    Re-gauges the central cores in between (left/right SVD-pair steps), leaving the cores it
    crosses orthogonal toward the new center. Cheap relative to the swaps; keeps every later
    truncation centered.
    '''
    if to > frm:
        for p in range(frm, to):
            nGL, nGR, _ = linalg.left_svd_pair(chain[p][0], chain[p + 1][0])
            chain[p][0], chain[p + 1][0] = nGL, nGR
    elif to < frm:
        for p in range(frm, to, -1):
            nGL, nGR, _ = linalg.right_svd_pair(chain[p - 1][0], chain[p][0])
            chain[p - 1][0], chain[p][0] = nGL, nGR
    return to


_KEEP_WIDE_LEGS = "The methods 'inplace_fused' and 'form_then_round' keep wide legs; squash_tails closes them."


def t3m_swap(
        x: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(nx[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(rx[i], nx[i], rx[i+1])')],
            ],
            Spec(limitations='squashed if max_tucker_ranks, squashed if max_tt_ranks, squashed if rtol, squashed if atol')
        ],
        y: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')],
            ],
            Spec(limitations='squashed if max_tucker_ranks, squashed if max_tt_ranks, squashed if rtol, squashed if atol')
        ],

        max_tucker_ranks:  Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]] = None,
        max_tt_ranks:      Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d+1')]] = None,

        rtol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()
        atol:  Optional[float] = None,  # tail tolerance, as in truncated_svd; requires C = ()

        oversample: float = 1,  # >= 1; the relaxation of the in-process caps and tolerances
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
]:  # no truncation asked: m[i] = nx[i] ny[i], q[i] = rx[i] ry[i]; else no larger, and right-orthogonal, or
   #   left-orthogonal where the t3svd cleanup runs
    '''Elementwise product ``x ⊙ y`` -- method (c): the swap-based TTM generalization, for
    ``r ≫ d`` (huge TT bonds, few modes); ``O(d²·r³)`` compute, ``O(r̃²)`` memory.

    Concatenates the two central TTs into a length-``2d`` chain (the second reversed so
    matching modes meet in ``d(d-1)/2`` swaps), keeps each core's Tucker factor riding on its
    leg, then for each mode (``d-1`` down to ``0``) bubbles the matching pair adjacent via
    **gauge-centered truncating swaps** and merges them (Khatri-Rao Tucker factor + joint
    weighted-Tucker truncation). The orthogonality center is tracked explicitly so every
    swap/merge SVD is locally optimal; the Tucker factors are down-orthogonalized up front.

    Because the merged Tucker leg of the last-merged mode is full-rank while its bonds are set
    (a tension absent from pure-TT TTM -- see ``docs/ttm_t3m_ht_note.tex``), in-process
    truncation is only quasi-optimal. ``oversample = k`` resolves this: intermediate ranks are
    capped at ``k×`` the target (tolerances at ``/k``) purely to bound memory, and a single
    ``t3svd`` cleanup at the exact targets does the decisive truncation. ``k=1`` (default) skips
    the cleanup (aggressive corner; with ``rtol`` the uncleaned per-step tolerances accumulate to
    ~``d·rtol`` overall -- use ``oversample>1`` for tighter tolerance-based quality); ``k≈3``
    recovers ``t3svd`` quality; a per-position
    ``max_tt_ranks`` sequence also triggers the cleanup (the swaps cannot honor per-position
    bonds). Stack-aware with max-rank truncation; ``rtol``/``atol`` require unstacked. No
    truncation requested -> the exact full product. A truncated product needs boundary legs of size 1 (``ValueError``
    otherwise), a limitation of this method.
    '''
    s = match_types(t3m_swap, locals(), notes={'x': _KEEP_WIDE_LEGS, 'y': _KEEP_WIDE_LEGS})
    if max_tucker_ranks is None and max_tt_ranks is None and rtol is None and atol is None:
        return t3_mult(x, y)
    if oversample < 1:
        raise ValueError('t3m_swap: oversample must be >= 1, got %r' % (oversample,))

    Bx, Gx = x
    By, Gy = y
    d = s['d']

    mtr = ranks.normalize_max_ranks(max_tucker_ranks, d, 't3m_swap', 'max_tucker_ranks')        # exact targets
    mrr = ranks.normalize_max_ranks(max_tt_ranks, d + 1, 't3m_swap', 'max_tt_ranks')
    osc = lambda c: None if c is None else int(math.ceil(oversample * c))
    mtr_in = tuple(osc(c) for c in mtr)
    nn = [r for r in mrr if r is not None]
    mrr_in = osc(max(nn)) if nn else None                      # uniform in-process bond cap
    rtol_in = None if rtol is None else rtol / oversample
    atol_in = None if atol is None else atol / oversample

    # The seam contraction below pairs the two operands' right legs with each other, and y's left leg ends up at the
    # right end of the chain: this is the product only where every leg has size 1, which the signature asks for.

    # Leaves -> root (fold Tucker weight into the central TTs), then build/gauge the chain.
    Bx, Gx = ragged_orth.t3_down_orthogonalize_tucker_cores((Bx, Gx))
    By, Gy = ragged_orth.t3_down_orthogonalize_tucker_cores((By, Gy))
    Gx_o = orth.tt_left_orthogonalize(list(Gx))
    Gy_o = orth.tt_right_orthogonalize(tt_operations.tt_reverse(list(Gy)))
    By_rev = list(By[::-1])
    chain = [[Gx_o[i], Bx[i], i] for i in range(d)] \
          + [[Gy_o[j], By_rev[j], d - 1 - j] for j in range(d)]
    center = d - 1                                              # seam pair = (d-1, d)

    for i in range(d - 1, -1, -1):
        if i < d - 1:
            center = _t3m_move_center(chain, center, d - 1)     # to right end of merged block
            for p in range(d - 1, i, -1):                       # bubble b_i left to idx i+1
                chain[p], chain[p + 1] = _t3m_swap_pair(
                    chain[p], chain[p + 1], 'left', mrr_in, rtol_in, atol_in)
                center = p
        chain = chain[:i] + [_t3m_contract_pair(
            chain[i], chain[i + 1], mtr_in[i], rtol_in, atol_in)] + chain[i + 2:]
        center = i

    tucker_cores = tuple(e[1] for e in chain)
    tt_cores = tuple(e[0] for e in chain)

    # per-position bond caps (a list, tuple OR ndarray -- np.ndim, not typ.Sequence, which an ndarray is not)
    need_cleanup = (oversample > 1) or (max_tt_ranks is not None and np.ndim(max_tt_ranks) > 0)
    if need_cleanup:
        rounded, _, _ = ragged_t3svd.t3svd(
            (tucker_cores, tt_cores),
            max_tt_ranks=max_tt_ranks, max_tucker_ranks=max_tucker_ranks, rtol=rtol, atol=atol)
        return rounded
    return tucker_cores, tt_cores


def t3_plus_scalar(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        s: Annotated[Union[float, NDArray], Spec(shape='() | C')],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',  # not zero
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',  # not zero
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+1, N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i]+1, q[i+1])')],
]:  # q[i] = r[i] + 1 for 0 < i < d, q[0] = r[0], q[d] = r[d]
    """Add a number to every entry of a Tucker tensor train, or to each tensor of a stack its own number.

    A number ``s`` (shape ``()``) is added to every tensor of the stack; a stack of numbers (shape ``C``) lines up
    with the stack axes, as in :py:func:`t3_scale`: for one stack axis and three modes,
    ``t3_to_dense(t3_plus_scalar(x, s))`` is ``t3_to_dense(x) + s[:, None, None, None]``.

    On a boundary leg wider than 1 the number has a meaning only once one says what stands beyond the leg. The result
    keeps the legs of ``x``, and closed with these boundary vectors its entries are larger by ``s``. Many tensors are;
    this is the smallest change, spread over the leg along the closing vector ``a``, as ``a / (a . a)``. At an open leg
    every slot gets the number: with both open, ``s`` is added to every entry of ``t3_to_dense(x, 'open', 'open')``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.backend.algebra.t3_linalg import t3_plus_scalar
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 3))
    >>> a, b = np.random.randn(2), np.random.randn(3)
    >>> y = t3t.TuckerTensorTrain(*t3_plus_scalar(x.data, 1.5, a, b))
    >>> print(y.tt_ranks, np.allclose(y.to_dense(a, b), x.to_dense(a, b) + 1.5))
    (2, 3, 3, 3) True
    """
    p = match_types(t3_plus_scalar, locals())
    xnp, _, _ = get_backend(False, tree_contains_jax((x, s, left_boundary, right_boundary)))
    C, d, dtype = p['C'], p['d'], xnp.result_type(*x[1])

    def along_leg(boundary, size, side):   # C+(size,): what closes to 1; at an open leg, ones
        if tt_operations.tt_boundary_is_open(boundary):
            return xnp.ones(C + (size,), dtype=dtype)
        if size == 0:
            raise ValueError('t3_plus_scalar: the %s boundary leg has size 0, so no T3 with that leg has nonzero entries '
                             'once it is closed.' % side)
        a = xnp.ones((size,), dtype=dtype) if isinstance(boundary, str) else boundary
        return xnp.broadcast_to(a / xnp.sum(a * a, axis=-1, keepdims=True), C + (size,)).astype(dtype)

    tucker_ones = tuple(xnp.ones(C + (1, N), dtype=B.dtype) for N, B in zip(p['N'], x[0]))
    tt_ones = [xnp.ones(C + (1, 1, 1), dtype=dtype) for _ in range(d)]
    tt_ones[0] = along_leg(left_boundary, p['r'][0], 'left')[..., :, None, None] * tt_ones[0]
    tt_ones[-1] = tt_ones[-1] * along_leg(right_boundary, p['r'][-1], 'right')[..., None, None, :]
    return t3_add(x, t3_scale((tucker_ones, tuple(tt_ones)), s))


# --------------------------------------------------------------------------------------------------
# The inner product <z, Phi(theta)> as a function of the cores: its gradient and Hessian
# (the T3-T3 term of the exact Riemannian Hessian)
# --------------------------------------------------------------------------------------------------


def _inner_product_rebasis_step(
        x: Tuple[
            Annotated[NDArray, Spec(name='G', shape='stack+(a, nZ, b)')],  # z's TT core
            Annotated[NDArray, Spec(name='B', shape='stack+(nZ, N)')],     # z's Tucker core
            Annotated[NDArray, Spec(name='D', shape='C+(nD, N)')],         # the frame's down core
        ],  # at one mode; stack is K+C, or none
) -> Tuple[
    Annotated[NDArray, Spec(name='G2', shape='K+C+(a, nD, b)')],  # z's TT core in the down core's basis
]:
    """Re-express one TT core of ``z`` in the frame's down-Tucker basis, for
    :py:func:`_inner_product_frame_transpose`. Closure-free map body --
    ``docs/contributor/scan_body_principles.md``."""
    G_other, B_other, D = x
    xnp, _, _ = get_backend(False, tree_contains_jax(x))
    BD = xnp.einsum('...iz,...xz->...ix', B_other, D)
    G_other2 = xnp.einsum('...aib,...ix->...axb', G_other, BD)
    return (G_other2,)


def _inner_product_coordinates_step(
        x: Tuple[
            Annotated[NDArray, Spec(name='ZL', shape='K+C+(a, rL)')],       # the environments left and right of the mode
            Annotated[NDArray, Spec(name='ZR', shape='K+C+(b, rR)')],
            Annotated[NDArray, Spec(name='G',  shape='stack+(a, nZ, b)')],  # z's TT and Tucker cores
            Annotated[NDArray, Spec(name='B',  shape='stack+(nZ, N)')],
            Annotated[NDArray, Spec(name='U',  shape='C+(rL, nU, rR)')],    # the frame's up and down cores
            Annotated[NDArray, Spec(name='D',  shape='C+(nD, N)')],
        ],  # at one mode; stack is K+C, or none
) -> Tuple[
    Annotated[NDArray, Spec(name='H', shape='K+C+(rL, nD, rR)')],  # the TT coordinate at that mode, not gauged
    Annotated[NDArray, Spec(name='V', shape='K+C+(nU, N)')],       # the Tucker coordinate at that mode, not gauged
]:
    """One core of :py:func:`_inner_product_frame_transpose`. Closure-free map body --
    ``docs/contributor/scan_body_principles.md``."""
    ZL, ZR, G, B, U, D = x
    xnp, _, _ = get_backend(False, tree_contains_jax(x))
    env = xnp.einsum('...ax,...aib,...by->...xiy', ZL, G, ZR)
    BD = xnp.einsum('...io,...jo->...ij', B, D)
    H = xnp.einsum('...xiy,...ij->...xjy', env, BD)
    M = xnp.einsum('...xiy,...xjy->...ij', env, U)
    V = xnp.einsum('...ij,...io->...jo', M, B)
    return H, V


def _inner_product_frame_transpose(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        z: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='stack+(nZ[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='stack+(rZ[i], nZ[i], rZ[i+1])')],
        ],  # stack is K+C, or none: one z for every frame
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[0], rL[0]) | C+(rZ[0], rL[0])')]
        ] = 'ones',  # 'open' needs rL[0] = rZ[0]
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[d], rR[d]) | C+(rZ[d], rR[d])')]
        ] = 'ones',  # 'open' needs rR[d] = rZ[d]
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],            # not gauged
    Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],  # not gauged
]:
    """The frame transpose of the inner product with ``z``: ``E^T z``, the coordinates of ``<z, term>``
    against every single-core-replacement term of the frame (``E`` maps coordinates to the tangent sum).

    Gauged, at an orthogonal frame, this is the orthogonal tangent-space projection of ``z``
    (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_project_t3_onto_tangent_space`); at the corewise
    frame ``(B, G, G, G)`` it is the core gradient of ``<z, Phi(theta)>``
    (:py:func:`t3_inner_product_corewise_transpose`). Algorithm: re-express ``z``'s TT cores in the frame's
    down basis, zip them against the left/right chains, and contract each one-hole environment with the
    core's two coordinate slots. ``z`` may carry an extra leading stack ``K`` over the frame's ``C`` (one
    projection per stacked ``z``): the ``'...'`` einsums broadcast the frame over it. The boundary
    arguments close the legs of ``z`` and of the frame's chains as in the inner product
    (:py:func:`t3_inner_product`).
    """
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    outer_tt_cores = up_tt_cores

    other_tucker_cores, other_tt_cores = z

    use_jax = tree_contains_jax((frame, z, left_boundary, right_boundary))
    xnp, xmap, _ = get_backend(False, use_jax)

    # Re-express the other T3's TT cores in the frame's down-Tucker basis.
    (other_tt_cores2,) = xmap(
        _inner_product_rebasis_step, (other_tt_cores, other_tucker_cores, down_tucker_cores),
    )

    # The zippers over the whole chains, less their far ends: the environment left of core i is the
    # zipper's i-th matrix, right of it the (i+1)-th (a zipper over d - 1 cores cannot start at d = 1).
    stack = other_tt_cores[0].shape[:-3]
    zipper_left2right = tt_operations.tt_zipper_left_to_right(
        other_tt_cores2, left_tt_cores, **_zipper_end(left_boundary, stack, 'left', xnp))[:-1]
    zipper_right2left = tt_operations.tt_zipper_right_to_left(
        other_tt_cores2, right_tt_cores, **_zipper_end(right_boundary, stack, 'right', xnp))[1:]

    ungauged_tt_coordinates, ungauged_tucker_coordinates = xmap(
        _inner_product_coordinates_step,
        (zipper_left2right, zipper_right2left, other_tt_cores, other_tucker_cores, outer_tt_cores, down_tucker_cores),
    )
    return ungauged_tucker_coordinates, ungauged_tt_coordinates


def t3_inner_product_corewise_transpose(
        z: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='K+C+(nZ[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='K+C+(rZ[i], nZ[i], rZ[i+1])')],
        ],
        core_pair: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],

        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[0], r[0]) | C+(rZ[0], r[0])')]
        ] = 'ones',  # 'open' needs r[0] = rZ[0]
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[d], r[d]) | C+(rZ[d], r[d])')]
        ] = 'ones',  # 'open' needs r[d] = rZ[d]
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='the Tucker gradients', len='d', elm_shape='K+C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='the TT gradients',     len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
]:
    """The gradient of ``theta -> <z, Phi(theta)>`` with respect to the raw cores ``theta = core_pair``.

    The inner product closes the boundary legs as :py:func:`t3_inner_product` does with the same
    arguments (:doc:`/boundary_legs`).

    The corewise transpose of the inner product: the frame transpose of ``<z, .>`` at the corewise frame
    ``(B, G, G, G)`` -- the substitution ``(U, L, R) -> G`` applied to the T3-to-T3 tangent projection. The
    result has the shapes of ``theta``'s cores (a raw tuple, a gradient -- not a tensor). In the exact
    Riemannian Hessian it is the one-hole of the term ``-<grad f, Phi(theta)>``, whose derivative
    :py:func:`t3_inner_product_corewise_hessian` is. Stack ``C`` on both operands.

    Examples
    --------
    Every core enters ``Phi`` exactly once, so ``<z, Phi(theta)>`` is homogeneous of degree ``2d`` in the
    cores and Euler's identity pins the gradient: ``<grad, theta> = 2d <z, Phi(theta)>``.

    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> import t3toolbox.backend.algebra.t3_constructors as t3k
    >>> import t3toolbox.backend.algebra.t3_linalg as t3la
    >>> np.random.seed(0)
    >>> theta = t3k.t3_corewise_randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> z = t3k.t3_corewise_randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1))
    >>> grad = t3la.t3_inner_product_corewise_transpose(z, theta)
    >>> print([g.shape for g in grad[0]], [g.shape for g in grad[1]])
    [(2, 5), (3, 6), (2, 7)] [(1, 2, 2), (2, 3, 2), (2, 2, 1)]
    >>> print(bool(np.isclose(cw.corewise_dot(grad, theta), 6 * t3la.t3_inner_product(z, theta))))
    True
    """
    s = match_types(t3_inner_product_corewise_transpose, locals())
    _require_legs_agree('t3_inner_product_corewise_transpose', s, ('z', 'rZ'), ('core_pair', 'r'),
                        (('left', 0, left_boundary), ('right', s['d'], right_boundary)))
    return _inner_product_frame_transpose(fv_conversions.t3_corewise_frame(core_pair), z,
                                          left_boundary, right_boundary)


def t3_precompute_inner_product_sweep(
        z: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(nZ[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(rZ[i], nZ[i], rZ[i+1])')],
        ],
        core_pair: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],

        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[0], r[0]) | C+(rZ[0], r[0])')]
        ] = 'ones',  # 'open' needs r[0] = rZ[0]
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[d], r[d]) | C+(rZ[d], r[d])')]
        ] = 'ones',  # 'open' needs r[d] = rZ[d]
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(name='zB',  len='d', elm_shape='C+(nZ[i], n[i])')],           # z's Tucker cores against theta's
    Annotated[RaggedOrUniform, Spec(name='G2',  len='d', elm_shape='C+(rZ[i], n[i], rZ[i+1])')],  # z's TT cores in theta's basis
    Annotated[RaggedOrUniform, Spec(name='ZL',  len='d', elm_shape='C+(rZ[i], r[i])')],           # left environments
    Annotated[RaggedOrUniform, Spec(name='ZR',  len='d', elm_shape='C+(rZ[i+1], r[i+1])')],       # right environments
    Annotated[RaggedOrUniform, Spec(name='env', len='d', elm_shape='C+(r[i], nZ[i], r[i+1])')],   # one-hole environments
]:
    """The ``(z, theta)``-dependent part of :py:func:`t3_inner_product_corewise_hessian`, computed once.

    ``zB_i = B_z,i B_i^T``; ``G2_i = G_z,i x_2 zB_i`` (``z``'s TT cores re-expressed in ``theta``'s Tucker
    basis); ``ZL`` / ``ZR`` the left-to-right / right-to-left zippers of ``G2`` against ``theta``'s TT
    chain, started from the boundary arguments as in :py:func:`t3_inner_product` (``ZL_i`` is everything
    left of core ``i``, ``ZR_i`` everything right of it); and
    ``env_i = ZL_i G_z,i ZR_i``, the one-hole environment of core ``i``. These are exactly the
    intermediates of the gradient :py:func:`t3_inner_product_corewise_transpose`
    (``dG_i = env_i x_2 zB_i``, ``dB_i = <env_i, G_i>^T B_z,i``); the Hessian differentiates each of them
    along a direction. In a Newton-CG inner solve ``z`` and ``theta`` are fixed while the direction varies,
    so this is the per-frame sweep and only the dotted terms are per matvec. Stack ``C``.

    **Polymorphic** over ragged core tuples and uniform supercores (``(d,)+C+(...)``: ``d``-prefixed grouped
    contractions, the zippers' uniform scan; each returned family is then one supercore). Mask-free by
    contract: a caller with masks masks ``z`` and ``theta`` first.
    """
    s = match_types(t3_precompute_inner_product_sweep, locals())
    _require_legs_agree('t3_precompute_inner_product_sweep', s, ('z', 'rZ'), ('core_pair', 'r'),
                        (('left', 0, left_boundary), ('right', s['d'], right_boundary)))
    z_tucker, z_tt = z
    tucker_cores, tt_cores = core_pair
    is_uniform = s['form'] == 'uniform'            # uniform: supercores, d-prefixed contractions
    xnp, _, _ = get_backend(is_uniform, tree_contains_jax((z, core_pair, left_boundary, right_boundary)))
    d = s['d']

    if is_uniform:
        zB = contractions.contract('dCzn,dCun->dCzu', z_tucker, tucker_cores)
        G2 = contractions.contract('dCazb,dCzu->dCaub', z_tt, zB)
    else:
        zB = tuple(contractions.contract('Czn,Cun->Czu', z_tucker[ii], tucker_cores[ii]) for ii in range(d))
        G2 = tuple(contractions.contract('Cazb,Czu->Caub', z_tt[ii], zB[ii]) for ii in range(d))
    # the zippers over the whole chains, less their far ends (as in the gradient)
    ZL = tt_operations.tt_zipper_left_to_right(G2, tt_cores, **_zipper_end(left_boundary, s['C'], 'left', xnp))[:-1]
    ZR = tt_operations.tt_zipper_right_to_left(G2, tt_cores, **_zipper_end(right_boundary, s['C'], 'right', xnp))[1:]
    if is_uniform:
        ZL, ZR = xnp.stack(ZL, axis=0), xnp.stack(ZR, axis=0)
        env = contractions.contract('dCxa,dCxzc,dCcb->dCazb', ZL, z_tt, ZR)
    else:
        env = tuple(contractions.contract('Cxa,Cxzc,Ccb->Cazb', ZL[ii], z_tt[ii], ZR[ii]) for ii in range(d))
    return zB, G2, ZL, ZR, env


def t3_inner_product_corewise_hessian(
        z: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(nZ[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(rZ[i], nZ[i], rZ[i+1])')],
        ],
        core_pair: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        core_directions: Tuple[
            Annotated[RaggedOrUniform, Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],

        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[0], r[0]) | C+(rZ[0], r[0])')]
        ] = 'ones',  # 'open' needs r[0] = rZ[0]
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ[d], r[d]) | C+(rZ[d], r[d])')]
        ] = 'ones',  # 'open' needs r[d] = rZ[d]
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(n[i], N[i])')],          # Tucker block of K_z theta_hat
    Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],  # TT block of K_z theta_hat
]:
    """The core-coordinate Hessian of ``theta -> <z, Phi(theta)>`` applied to ``theta_hat``:

    ``K_z theta_hat = d/ds grad_theta <z, Phi(theta + s theta_hat)> |_{s=0}``,

    the derivative of :py:func:`t3_inner_product_corewise_transpose` along the directions. A **two-hole**
    sweep: every environment of the gradient gains its "exactly one core replaced by its direction"
    companion (the tangent zippers :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_zipper_tangent_left_to_right`
    / ``_right_to_left``, and ``zB``, ``G2`` along the Tucker directions), and each output block takes the
    product rule. Exact (no finite differences), symmetric (``<a, K_z b> = <b, K_z a>``: it is a Hessian),
    linear in ``z``, and of the cost of a few gradients per direction.

    In the exact Riemannian Hessian it is the tangential-curvature term: with ``z = grad f`` (a
    doubled-rank T3) and ``theta_hat`` a lifted tangent, ``K_{grad f}`` is what turns the ambient
    second-order term ``<A^T r, d^2 Phi>`` into its normal part (the Weingarten map; Absil, Mahony &
    Trumpf (2013), "An extrinsic look at the Riemannian Hessian", via the second-fundamental-form identity
    ``<W(xi, N), eta> = <N, d^2 Phi[xi_hat, eta_hat]>``). This one-shot form computes the per-``(z, theta)``
    sweep itself; reuse it across directions with :py:func:`t3_precompute_inner_product_sweep` +
    :py:func:`t3_inner_product_corewise_hessian_from_sweep`.

    Batching: ``z`` and ``theta`` carry ``C``; the directions (and the result) ``K + C`` -- one
    Hessian-vector product per direction at the shared point. The boundary arguments close the legs as
    in :py:func:`t3_inner_product` (:doc:`/boundary_legs`).

    Examples
    --------
    The Hessian is the derivative of the gradient (a polynomial along the line, so a central difference
    agrees to ``O(h^2)``), and it is symmetric:

    >>> import numpy as np
    >>> import t3toolbox.backend.base.corewise as cw
    >>> import t3toolbox.backend.algebra.t3_constructors as t3k
    >>> import t3toolbox.backend.algebra.t3_linalg as t3la
    >>> np.random.seed(0)
    >>> theta = t3k.t3_corewise_randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> z = t3k.t3_corewise_randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1))
    >>> a, b = (t3k.t3_corewise_randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> Ka = t3la.t3_inner_product_corewise_hessian(z, theta, a)
    >>> h = 1e-4
    >>> shift = lambda s: cw.corewise_add(theta, cw.corewise_scale(a, s))
    >>> fd = cw.corewise_scale(cw.corewise_sub(t3la.t3_inner_product_corewise_transpose(z, shift(h)),
    ...                                        t3la.t3_inner_product_corewise_transpose(z, shift(-h))), 0.5 / h)
    >>> print(bool(cw.corewise_norm(cw.corewise_sub(Ka, fd)) < 1e-6 * cw.corewise_norm(Ka)))
    True
    >>> Kb = t3la.t3_inner_product_corewise_hessian(z, theta, b)
    >>> print(bool(np.isclose(cw.corewise_dot(b, Ka), cw.corewise_dot(a, Kb))))
    True
    """
    s = match_types(t3_inner_product_corewise_hessian, locals())
    _require_legs_agree('t3_inner_product_corewise_hessian', s, ('z', 'rZ'), ('core_pair', 'r'),
                        (('left', 0, left_boundary), ('right', s['d'], right_boundary)))
    sweep = t3_precompute_inner_product_sweep(z, core_pair, left_boundary, right_boundary)
    return t3_inner_product_corewise_hessian_from_sweep(z, core_pair, core_directions, sweep)


def t3_inner_product_corewise_hessian_from_sweep(
        z: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(nZ[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(rZ[i], nZ[i], rZ[i+1])')],
        ],
        core_pair: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        core_directions: Tuple[
            Annotated[RaggedOrUniform, Spec(name='dB', len='d', elm_shape='K+C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='dG', len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],
        ],
        sweep: Tuple[
            Annotated[RaggedOrUniform, Spec(name='zB',  len='d', elm_shape='C+(nZ[i], n[i])')],
            Annotated[RaggedOrUniform, Spec(name='G2',  len='d', elm_shape='C+(rZ[i], n[i], rZ[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='ZL',  len='d', elm_shape='C+(rZ[i], r[i])')],
            Annotated[RaggedOrUniform, Spec(name='ZR',  len='d', elm_shape='C+(rZ[i+1], r[i+1])')],
            Annotated[RaggedOrUniform, Spec(name='env', len='d', elm_shape='C+(r[i], nZ[i], r[i+1])')],
        ],  # t3_precompute_inner_product_sweep(z, core_pair, ...)
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(n[i], N[i])')],          # Tucker block of K_z theta_hat
    Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(r[i], n[i], r[i+1])')],  # TT block of K_z theta_hat
]:
    """:py:func:`t3_inner_product_corewise_hessian` with the ``(z, theta)`` sweep precomputed
    (:py:func:`t3_precompute_inner_product_sweep`): only the direction-dependent (dotted) terms run here.

    Per core ``i``, with dots the derivatives along ``theta_hat``:
    ``zBdot_i = B_z,i Bdot_i^T``, ``G2dot_i = G_z,i x_2 zBdot_i``; the tangent zippers ``ZLdot``, ``ZRdot``
    of ``(G2, G)`` along ``(G2dot, Gdot)``; ``envdot_i = ZLdot_i G_z,i ZR_i + ZL_i G_z,i ZRdot_i``; then
    ``(K theta_hat)_{G_i} = envdot_i x_2 zB_i + env_i x_2 zBdot_i`` and
    ``(K theta_hat)_{B_i} = (<envdot_i, G_i> + <env_i, Gdot_i>)^T B_z,i``.

    **Polymorphic** like the sweep (uniform supercores in, supercores out, every core in one ``d``-prefixed
    contraction). Mask-free by contract: a second derivative multiplies a direction's padded slot into real
    slots, so a caller with masks masks ``z``, ``theta`` AND ``theta_hat`` first, and masks the output
    (an example: :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_inner_product_corewise_hessian_from_sweep`).
    """
    s = match_types(t3_inner_product_corewise_hessian_from_sweep, locals())
    zB, G2, ZL, ZR, env = sweep
    z_tucker, z_tt = z
    tucker_cores, tt_cores = core_pair
    tucker_dirs, tt_dirs = core_directions
    is_uniform = s['form'] == 'uniform'            # uniform: supercores, d-prefixed contractions
    xnp, _, _ = get_backend(is_uniform, tree_contains_jax((z, core_pair, core_directions)))
    d = s['d']

    if is_uniform:
        zBd = contractions.contract('dCzn,dKCun->dKCzu', z_tucker, tucker_dirs)
        G2d = contractions.contract('dCazb,dKCzu->dKCaub', z_tt, zBd)
    else:
        zBd = tuple(contractions.contract('Czn,KCun->KCzu', z_tucker[ii], tucker_dirs[ii]) for ii in range(d))
        G2d = tuple(contractions.contract('Cazb,KCzu->KCaub', z_tt[ii], zBd[ii]) for ii in range(d))
    if d == 1:      # no chain: the boundary environments do not move
        KC = s['K'] + s['C']
        ZLd = (xnp.zeros(KC + ZL[0].shape[-2:], dtype=ZL[0].dtype),)
        ZRd = (xnp.zeros(KC + ZR[0].shape[-2:], dtype=ZL[0].dtype),)
    else:
        ZLd = tt_operations.tt_zipper_tangent_left_to_right(G2[:-1], tt_cores[:-1], G2d[:-1], tt_dirs[:-1],
                                                            zippers=ZL)
        ZRd = tt_operations.tt_zipper_tangent_right_to_left(G2[1:], tt_cores[1:], G2d[1:], tt_dirs[1:],
                                                            zippers=ZR)

    if is_uniform:                                 # the same product rule, every core at once
        ZLd, ZRd = xnp.stack(ZLd, axis=0), xnp.stack(ZRd, axis=0)
        envd = (contractions.contract('dKCxa,dCxzc,dCcb->dKCazb', ZLd, z_tt, ZR)
                + contractions.contract('dCxa,dCxzc,dKCcb->dKCazb', ZL, z_tt, ZRd))
        tt_out = (contractions.contract('dKCazb,dCzu->dKCaub', envd, zB)
                  + contractions.contract('dCazb,dKCzu->dKCaub', env, zBd))
        Md = (contractions.contract('dKCazb,dCaub->dKCzu', envd, tt_cores)
              + contractions.contract('dCazb,dKCaub->dKCzu', env, tt_dirs))
        return contractions.contract('dKCzu,dCzn->dKCun', Md, z_tucker), tt_out

    tucker_out, tt_out = [], []
    for ii in range(d):
        envd = (contractions.contract('KCxa,Cxzc,Ccb->KCazb', ZLd[ii], z_tt[ii], ZR[ii])
                + contractions.contract('Cxa,Cxzc,KCcb->KCazb', ZL[ii], z_tt[ii], ZRd[ii]))
        tt_out.append(contractions.contract('KCazb,Czu->KCaub', envd, zB[ii])
                      + contractions.contract('Cazb,KCzu->KCaub', env[ii], zBd[ii]))
        Md = (contractions.contract('KCazb,Caub->KCzu', envd, tt_cores[ii])
              + contractions.contract('Cazb,KCaub->KCzu', env[ii], tt_dirs[ii]))
        tucker_out.append(contractions.contract('KCzu,Czn->KCun', Md, z_tucker[ii]))
    return tuple(tucker_out), tuple(tt_out)
