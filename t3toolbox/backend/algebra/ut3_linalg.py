# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Linear algebra on uniform supercores (dense-tensor semantics).

``ut3_scale``/``ut3_direct_sum``/``ut3_direct_sum_stack``/``ut3_inner``/``ut3_norm`` and what they stand on take the supercores alone, every slot real.
The masks of the direct sums are ``ut3_direct_sum_masks`` and ``ut3_direct_sum_stack_masks`` in
:py:mod:`~t3toolbox.backend.algebra.ut3_masking`; those of ``ut3_scale`` do not change. The uniform twins of the core-coordinate gradient and
Hessian of ``<z, Phi(theta)>`` (``ut3_inner_product_corewise_*``, the exact Riemannian Hessian's T3-T3 term) take the masks too.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.tt_orthogonalization as tt_orthogonalization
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
    'ut3_direct_sum',
    'ut3_direct_sum_stack',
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
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
]:
    """The same tensor with the scale spread evenly over the cores: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_even_out`, whose docstring says what for. The masks do not change. The size of a
    core is taken over all its slots, so mask a uniform T3 first
    (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks`)."""
    s = match_types(ut3_even_out, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    tk, tt = cores
    largest_tk, largest_tt = linalg._largest_magnitude(tk, 2), linalg._largest_magnitude(tt, 3)
    scaled_tk, scaled_tt = tk / largest_tk, tt / largest_tt      # squared in place of tk, tt, whose squares may overflow
    norms = xnp.concatenate([largest_tk[..., 0, 0] * xnp.sqrt(xnp.sum(scaled_tk * scaled_tk, axis=(-2, -1))),
                             largest_tt[..., 0, 0, 0] * xnp.sqrt(xnp.sum(scaled_tt * scaled_tt, axis=(-3, -2, -1)))])
    f = t3_linalg._evening_factors(norms)
    d = s['d']
    return f[:d][..., None, None] * tk, f[d:][..., None, None, None] * tt


def ut3_scale(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    ],
    Spec(properties='orthogonal(tt[d-1]) if cores')
]:  # the last TT core times s
    """Scale a uniform Tucker tensor train by a number, or each tensor of a stack by its own number (scales the
    last TT supercore slice, so tied Tucker factors stay tied). The masks do not change.

    A stack of numbers (shape ``C``) lines up with the stack axes, as in
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_scale`: tensor ``c`` is scaled by ``s[c]``.
    """
    p = match_types(ut3_scale, locals())
    tk, tt = cores
    s_C111 = s if p.took['s'] == 'shape=()' else s[..., None, None, None]  # a stack of numbers, against a core's three axes
    xnp, _, _ = get_backend(True, tree_contains_jax((cores, s)))
    return tk, xnp.concatenate([tt[:-1], s_C111 * tt[-1:]], axis=0)


def ut3_direct_sum(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)')],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx+ny, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx+ry, nx+ny, rx+ry)')],
]:  # not squashed
    """The direct sum of two uniform chains: their bonds and boundary legs joined end to end, the slots of ``x`` first. The uniform twin
    of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_direct_sum`. The two may have different Tucker and TT widths, but one mode
    width ``N``. The masks: :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_masks`.

    It is how uniform T3s are added. Closed by ``x``'s and ``y``'s closing vectors joined end to end, ``(a_x, a_y)`` and ``(b_x, b_y)``, it is the
    sum of the two closed tensors; closed with ones, the default, the sum of the two closed with ones. See :doc:`/boundary_legs`.
    """
    s = match_types(ut3_direct_sum, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((x, y)))
    (tk_x, tt_x), (tk_y, tt_y) = x, y
    rx, nx = tt_x.shape[-1], tt_x.shape[-2]
    ry, ny = tt_y.shape[-1], tt_y.shape[-2]
    Z = lambda a, b, c: xnp.zeros((s['d'],) + s['C'] + (a, b, c), dtype=xnp.result_type(tt_x, tt_y))
    z_tt = xnp.block([
        [[tt_x,            Z(rx, nx, ry)], [Z(rx, ny, rx), Z(rx, ny, ry)]],
        [[Z(ry, nx, rx),   Z(ry, nx, ry)], [Z(ry, ny, rx), tt_y]],
    ])
    return xnp.concatenate([tk_x, tk_y], axis=-2), z_tt


def ut3_direct_sum_stack(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        axis: Union[int, Sequence[int], None] = None,  # the axes of C summed over; None sums them all
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+S+(m, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+S+(q, m, q)')],
]:  # S what is kept of C; m = k n, q = k r, k the elements summed
    """The direct sum of the elements of a stack over some of its axes, or over the whole stack: :py:func:`ut3_direct_sum` of
    one after the other, the last axis summed varying fastest. The rest of the stack is kept. The masks:
    :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_direct_sum_stack_masks`.

    Closed with ones, the default, it is the sum of the elements closed with ones. In general the closing vectors of the
    elements are joined end to end, as the legs are: for one environment ``a``, ``np.tile(a, k)`` (:doc:`/boundary_legs`).
    """
    s = match_types(ut3_direct_sum_stack, locals())
    C = s['C']
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    summed = stacking._stack_axes(axis, len(C), 'ut3_direct_sum_stack')
    tk, tt = (stacking._summed_axes_last(a, summed, len(C)) for a in cores)      # (d,)+S+(k,)+(n, N), (d,)+S+(k,)+(r, n, r)
    lead, (k, n, N), r = tk.shape[:-3], tk.shape[-3:], tt.shape[-1]
    I_kk = xnp.eye(k, dtype=tt.dtype)
    blocks = xnp.einsum('...saib,sx,sy,sz->...xayizb', tt, I_kk, I_kk, I_kk)     # block-diagonal in s
    return tk.reshape(lead + (k * n, N)), blocks.reshape(lead + (k * r, k * n, k * r))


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
        boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(kx, ky) | C+(kx, ky)')]],  # kx = rx, ky = ry
        C:         Annotated[Sequence[int], Spec(value='C')],           # the stack of x and y
        rx:        int,                                                 # the width of x's leg
        ry:        int,                                                 # and of y's; 'open' needs rx = ry
        side:      Literal['left', 'right'],                            # which end
        like:      NDArray,                                             # its dtype; numpy or jax
        who:       str = 'ut3_zipper_boundary',                         # the caller named in an error
) -> Annotated[NDArray, Spec(shape='C+(rx, ry)')]:  # a word gives a host array; may be a read-only broadcast view
    """The matrix a uniform zipper of ``x`` against ``y`` starts from (left) or ends on (right), at one boundary leg.

    ``'ones'`` is ones; a matrix is itself, for every element of the stack; for an open leg (``'open'``) it is the identity, slot ``k`` of
    ``x`` against slot ``k`` of ``y``, whose widths must then agree. It is the uniform form of the start of
    :py:func:`~t3toolbox.backend.algebra.tt_operations.tt_zipper_left_to_right` (pass it as ``start=``). Between two chains whose cores
    are masked, what it holds at slots that are not real does not matter. See :doc:`/boundary_legs`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_linalg as ut3la
    >>> ut3la.ut3_zipper_boundary('open', (), 2, 2, 'left', np.zeros(1)).tolist()
    [[1.0, 0.0], [0.0, 1.0]]
    >>> ut3la.ut3_zipper_boundary('ones', (), 2, 3, 'left', np.zeros(1)).tolist()
    [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    >>> ut3la.ut3_zipper_boundary('open', (), 2, 3, 'left', np.zeros(1))
    Traceback (most recent call last):
    ...
    ValueError: ut3_zipper_boundary: left_boundary is 'open' and joins the left legs of x and y slot by slot, so they need one width; they are 2 and 3 slots wide. ut3_widened brings them to one
    """
    match_types(ut3_zipper_boundary, locals())
    shape = tuple(C) + (rx, ry)
    if tt_operations.tt_boundary_is_open(boundary):
        if rx != ry:
            raise ValueError("%s: %s_boundary is 'open' and joins the %s legs of x and y slot by slot, so they need one width; they are %d and %d "
                             'slots wide. ut3_widened brings them to one' % (who, side, side, rx, ry))
        return np.broadcast_to(np.eye(rx, dtype=like.dtype), shape)
    if isinstance(boundary, str):
        return np.ones(shape, dtype=like.dtype)
    _require_leg_widths(boundary, rx, ry, side)
    xnp, _, _ = get_backend(False, tree_contains_jax((boundary, like)))
    return xnp.broadcast_to(xnp.asarray(boundary, dtype=like.dtype), shape)


def _require_leg_widths(
        M:     NDArray,                   # the matrix between two legs
        rx:    int,                       # their widths
        ry:    int,
        side:  Literal['left', 'right'],  # which end
) -> None:
    if M.shape[-2:] != (rx, ry):
        raise ValueError('%s_boundary has shape %s, where the legs are %d and %d slots wide: a matrix between two uniform legs has '
                         'their widths, real slots or not' % (side, M.shape, rx, ry))


def ut3_inner_product(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)')],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)')],
        ],
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs rx = ry
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs rx = ry
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains by the plain zipper (no
    orthogonalization; :py:func:`ut3_inner` is the stable form).

    The boundary arguments act as in :py:func:`ut3_inner`, and so does its warning: this function sees no masks, so with an ``'open'``
    leg the caller compares the real slots of the two legs (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_require_same_slots`),
    or legs that do not fit are summed over the slots real in both, with no error.
    """
    s = match_types(ut3_inner_product, locals())
    xnp, _, xscan = get_backend(True, tree_contains_jax((x, y, left_boundary, right_boundary)))
    big_x = t3_operations.t3_absorb_tucker_into_tt(*x)             # (d,)+C+(rx, N, rx)
    big_y = t3_operations.t3_absorb_tucker_into_tt(*y)

    C, rx, ry = s['C'], big_x.shape[-1], big_y.shape[-1]
    M0 = ut3_zipper_boundary(left_boundary, C, rx, ry, 'left', big_x, 'ut3_inner_product')
    M_end = ut3_zipper_boundary(right_boundary, C, rx, ry, 'right', big_x, 'ut3_inner_product')
    Mf, _ = xscan(_ut3_inner_product_step, xnp.asarray(M0, dtype=xnp.result_type(big_x, big_y)), (big_x, big_y))
    return contractions.contract('Cab,Cab->C', Mf, M_end)


def ut3_norm_orthogonalized(
        cores: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
            ],
            Spec(properties='orthogonal(tt[d-1])')
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # the norm of the tensor with both boundary legs open
    """Hilbert-Schmidt norm of a left-orthogonal uniform T3 (Tucker cores down-orthogonal, every TT core but
    the last left-orthogonal), read off its last TT core: the Frobenius norm of that core over all its legs.

    It is the norm with both boundary legs open, which is the norm of the closed tensor when each leg has one
    real slot; :py:func:`ut3_norm` closes the legs and orthogonalizes first. Mirrors the ragged ``t3_norm``. For a T3 with masks,
    orthogonal on its real slots, mask the supercores first.
    """
    match_types(ut3_norm_orthogonalized, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(cores))
    Gf = cores[1][-1]                              # last TT core, C+(r, n, r)
    largest = linalg._largest_magnitude(Gf, 3)
    scaled = Gf / largest                          # squared in place of Gf, whose squares may overflow
    return largest[..., 0, 0, 0] * xnp.sqrt((scaled * scaled).sum(axis=(-3, -2, -1)))   # over all its legs; keep the stack


def _ut3_left_orthogonalized(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(m, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, m, r)')],
    ],
    Spec(properties='orthogonal(tt[d-1])')
]:  # m = min(n, N); down-orthogonal Tucker cores, then left-orthogonal TT cores
    """The two-step chain the norm fast path assumes: down-orthogonalize the Tucker supercores, then
    left-orthogonalize the TT supercores, on every slot. Order matters, and neither step alone suffices.

    A masked chain has zero rows and columns, so its blocks are rank deficient. That does not matter to a value: a block is the product of its
    two factors whatever basis the SVD completes the first one with."""
    tk, tt = ut3_orthogonalization.down_orthogonalize_tucker_supercores(*cores)
    return tk, tt_orthogonalization.tt_left_orthogonalize(tt)


# --------------------------------------------------------------------------------------------------
# ut3_norm / ut3_inner: the orthogonalize-then-reduce twins of the ragged t3_norm / t3_inner_product, with
# an autodiff rule that keeps the SVD out of the derivative.
#
# The VALUE goes through the SVD-based left-orthogonalization (precise: the norm of an orthogonal chain is
# the norm of its last core). Differentiating THROUGH that path is not an option: jax's SVD JVP carries
# 1/(s_i^2 - s_j^2) terms, and a masked uniform train has several exactly-zero singular values, so every
# gradient came out NaN. The derivative is instead the exact multilinear rule
#     d||T(x)|| = <T(x) / ||T(x)||, dT>,   d<T(x), T(y)> = <dT_x, T(y)> + <T(x), dT_y>,
# with dT the directional derivative of the represented tensor along the core perturbation, obtained by
# jax.jvp of the zipper inner product with the ORTHOGONALIZED other side held fixed: the zipper is plain
# einsums (exact derivative), one operand is orthonormal (well conditioned), and the SVD only ever sees
# primals. Eigenvalue-sensitivity-based derivatives are future work.
# --------------------------------------------------------------------------------------------------
def _norm_value(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # ‖T(cores)‖, both legs open; the precise path
    return ut3_norm_orthogonalized(_ut3_left_orthogonalized(cores))


def _norm_jvp(primals, tangents):  # (cores,), (their directions,) -> (‖T‖, its derivative)
    orthogonalized = _ut3_left_orthogonalized(*primals)                       # primals only: no SVD derivative
    norm = ut3_norm_orthogonalized(orthogonalized)
    unit = ut3_scale(orthogonalized, 1.0 / norm)
    _, d_norm = jax.jvp(lambda cores: ut3_inner_product(unit, cores, 'open', 'open'), primals, tangents)
    return norm, d_norm


def _inner_value(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)')],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)')],
        ],
        legs: Tuple[Literal['open', 'ones'], Literal['open', 'ones']],  # the two boundary arguments
) -> Annotated[NDArray, Spec(shape='C')]:  # <T(x), T(y)>, both orthogonalized first
    return ut3_inner_product(_ut3_left_orthogonalized(x), _ut3_left_orthogonalized(y), *legs)


def _inner_jvp(legs, primals, tangents):  # (x, y), (their directions) -> (<T(x), T(y)>, its derivative)
    (x, y), (dx, dy) = primals, tangents
    xo, yo = _ut3_left_orthogonalized(x), _ut3_left_orthogonalized(y)
    _, d_y = jax.jvp(lambda cores: ut3_inner_product(xo, cores, *legs), (y,), (dy,))
    _, d_x = jax.jvp(lambda cores: ut3_inner_product(cores, yo, *legs), (x,), (dx,))
    return ut3_inner_product(xo, yo, *legs), d_x + d_y


if jax_available:
    _norm_jax = jax.custom_jvp(_norm_value)
    _norm_jax.defjvp(_norm_jvp)
    _inner_jax = jax.custom_jvp(_inner_value, nondiff_argnums=(2,))           # the legs are words, static
    _inner_jax.defjvp(_inner_jvp)


def ut3_norm(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # orthogonalize first, the stable path
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt norm of a uniform Tucker tensor train -- the twin of the ragged ``t3_norm``.

    A closed leg is first contracted with its vector (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`);
    with an open leg (``'open'``) it is the norm of the tensor with that leg as an axis. See :doc:`/boundary_legs`. Every slot is
    real here: for a uniform T3 with masks, mask its supercores first (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks`).

    ``use_orthogonalization=True`` (default) then left-orthogonalizes and reads the last core's norm
    (numerically stable; the zipper alternative accumulates roundoff along the chain); its jax derivative is
    the exact multilinear rule above, so ``jax.grad`` through it is finite at a masked chain, whose cores are rank deficient.
    It is the derivative in every slot, so not zero at all slots that are not real: mask a gradient, or differentiate through the masking.
    ``False`` is the raw zipper ``sqrt(<x, x>)`` (cheaper, less stable; differentiable by plain autodiff).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
    >>> from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
    >>> from t3toolbox.backend.algebra.ut3_linalg import ut3_norm
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
    >>> np.random.seed(0)
    >>> cores = ut3_apply_masks(ut3_constructors.ut3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
    >>> print(np.isclose(ut3_norm(cores), np.linalg.norm(ut3_to_dense(cores))))
    True
    """
    match_types(ut3_norm, locals())
    cores = ut3_operations.ut3_squash_tails(cores, left_boundary, right_boundary)   # a closed leg: slot 0 alone
    if not use_orthogonalization:
        xnp, _, _ = get_backend(True, tree_contains_jax(cores))
        even = ut3_even_out(cores)      # the products along the zipper then lie between 1 and ||x||^2, up to the sizes
        return xnp.sqrt(xnp.abs(ut3_inner_product(even, even, 'open', 'open')))
    return (_norm_jax if tree_contains_jax(cores) else _norm_value)(cores)


def _ut3_difference_norm(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, nx, r)')],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, ny, r)')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # the norm of x - y, both boundary legs open
    """The norm of the difference of two uniform T3s with their boundary legs open, slot ``k`` of ``x``'s leg with slot ``k`` of ``y``'s,
    so at one width ``r``. The caller compares the real slots of legs with masks
    (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_require_same_slots`).

    It is the norm of one chain, the direct sum of ``x`` and ``-y`` with the two blocks of each leg added slot for slot, so it is accurate to
    rounding of the larger norm, where ``<x, x> - 2 <x, y> + <y, y>`` would keep half the digits. The chain stays in here: a sum
    that shares the legs is no operation on uniform chains (:doc:`/boundary_legs`)."""
    match_types(_ut3_difference_norm, locals())
    tk, tt = ut3_direct_sum(ut3_even_out(x), ut3_scale(ut3_even_out(y), -1.0))
    xnp, _, _ = get_backend(True, is_jax_ndarray(tt))
    r = x[1].shape[-1]
    E_xa = np.concatenate([np.eye(r, 2 * r, dtype=tt.dtype)] * 2, axis=0)                  # HOST: slot k of either block to slot k
    first = contractions.contract('xa,Cxib->Caib', E_xa, tt[0])
    tt = xnp.concatenate([first[None], tt[1:]], axis=0)
    last = contractions.contract('Caix,xb->Caib', tt[-1], E_xa)
    tt = xnp.concatenate([tt[:-1], last[None]], axis=0)
    return ut3_norm((tk, tt), 'open', 'open')


def _masked_to_meet(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, Nx)',     real='(mnx[i], N[i])')],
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
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
        who:             str,  # the caller named in an error
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, M)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(qx, nx, qx)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, M)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(qy, ny, qy)')],
    ],
    Union[Literal['open', 'ones'], NDArray],  # the boundary arguments for them
    Union[Literal['open', 'ones'], NDArray],
]:  # M = max(Nx, Ny); qx = rx and qy = ry, but both max(rx, ry) if a leg is open
    """What a caller with masks does before two T3s are paired by a function without: where a leg is ``'open'`` the same slots must be
    real in both (``ValueError`` otherwise); both are masked, and brought to one mode width, and to one TT width if a leg is open. A matrix
    between two legs grows with them, by zeros."""
    is_open = [tt_operations.tt_boundary_is_open(b) for b in (left_boundary, right_boundary)]
    rx, ry = x[1].shape[-1], y[1].shape[-1]
    for end, side, boundary in ((0, 'left', left_boundary), (-1, 'right', right_boundary)):
        if not isinstance(boundary, str):
            _require_leg_widths(boundary, rx, ry, side)              # here, so that the error has the legs' own widths
        elif is_open[end]:
            ut3_masking.ut3_require_same_slots(x[3][1][end], y[3][1][end], 'the %s leg of x' % side, 'the %s leg of y' % side, who)
    N = max(x[0].shape[-1], y[0].shape[-1])
    x, y = ((ut3_operations._widen_modes(tk, N), tt) for tk, tt in map(ut3_masking.ut3_apply_masks, (x, y)))
    if not any(is_open) or rx == ry:
        return x, y, left_boundary, right_boundary
    r = max(rx, ry)
    return (ut3_operations.ut3_widened(x, r=r), ut3_operations.ut3_widened(y, r=r),
            *(b if isinstance(b, str) else _padded_to(b, r) for b in (left_boundary, right_boundary)))


def _padded_to(
        M:  Annotated[NDArray, Spec(shape='S+(a, b)')],  # a, b <= r
        r:  int,
) -> Annotated[NDArray, Spec(shape='S+(r, r)')]:  # zeros appended
    xnp, _, _ = get_backend(False, is_jax_ndarray(M))
    return xnp.pad(M, [(0, 0)] * (M.ndim - 2) + [(0, r - k) for k in M.shape[-2:]])


def _absorb_boundary_matrices(x, y, left_boundary, right_boundary):  # uniform supercores; two boundary arguments
    """A matrix between the legs of ``x`` and ``y`` contracted into the end core of ``x``, whose leg is then ``y``'s: ``x``
    and ``y`` at one padded bond width, and the two boundary arguments, each matrix now ``'open'``."""
    if isinstance(left_boundary, str) and isinstance(right_boundary, str):
        return x, y, left_boundary, right_boundary
    M_Cxa, M_Cxb = _leg_matrices(x[1], y[1], left_boundary, right_boundary)
    r = M_Cxa.shape[-1]                                                  # the wider of the two
    xnp, _, _ = get_backend(True, tree_contains_jax((x, left_boundary, right_boundary)))
    (tk, tt), y = ut3_operations.ut3_widened(x, r=r), ut3_operations.ut3_widened(y, r=r)
    if not isinstance(left_boundary, str):
        tt = xnp.concatenate([contractions.contract('Cxa,Cxib->Caib', M_Cxa, tt[0])[None], tt[1:]], axis=0)
        left_boundary = 'open'
    if not isinstance(right_boundary, str):
        tt = xnp.concatenate([tt[:-1], contractions.contract('Caix,Cxb->Caib', tt[-1], M_Cxb)[None]], axis=0)
        right_boundary = 'open'
    return (tk, tt), y, left_boundary, right_boundary


def _leg_matrices(
        tt_x:            Annotated[NDArray, Spec(shape='(d,)+C+(rx, nx, rx)')],
        tt_y:            Annotated[NDArray, Spec(shape='(d,)+C+(ry, ny, ry)')],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]],
) -> Tuple[
    Annotated[NDArray, Spec(shape='C+(r, r)')],
    Annotated[NDArray, Spec(shape='C+(r, r)')],
]:  # r = max(rx, ry)
    """The matrices between the two legs of ``x`` and ``y`` at each end (:py:func:`ut3_zipper_boundary`), zeros appended to the
    width that both have once widened."""
    C, rx, ry = tt_x.shape[1:-3], tt_x.shape[-1], tt_y.shape[-1]
    r = max(rx, ry)
    return tuple(_padded_to(ut3_zipper_boundary(b, C, rx, ry, side, tt_x, 'ut3_inner_product'), r)
                 for b, side in ((left_boundary, 'left'), (right_boundary, 'right')))


def ut3_inner(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nx, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rx, nx, rx)')],
        ],
        y: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(ny, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)')],
        ],
        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs rx = ry
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rx, ry) | C+(rx, ry)')]
        ] = 'ones',  # 'open' needs rx = ry

        *,
        use_orthogonalization: bool = True,  # orthogonalize both first, the stable path
) -> Annotated[NDArray, Spec(shape='C')]:
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains -- the twin of the ragged
    ``t3_inner_product``. ``'ones'`` closes each operand's leg with ones, a matrix as wide as the two legs
    stands between them, ``'open'`` contracts the leg between the operands, slot ``k`` with slot ``k``, so the two need one width
    (:doc:`/boundary_legs`). See :py:func:`ut3_norm` for the orthogonalization / autodiff story.

    **Every slot is real here.** For uniform T3s with masks, mask both first
    (:py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_apply_masks`). Where a leg is ``'open'``, also compare the real slots of the two
    legs, :py:func:`~t3toolbox.backend.algebra.ut3_masking.ut3_require_same_slots`: this function sees no masks, so legs that do not
    fit are summed over the slots real in both, **with no error**. (Two widths: :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_widened`.)
    :py:meth:`UniformTuckerTensorTrain.inner <t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.inner>` does all of this.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
    >>> from t3toolbox.backend.algebra.ut3_linalg import ut3_inner
    >>> from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks, ut3_require_same_slots
    >>> np.random.seed(0)
    >>> x, y = (ut3_constructors.ut3_corewise_randn((4, 5, 6), (2, 3, 2), (left, 3, 3, 1)) for left in (2, 1))    # y's left leg has one real slot
    >>> open_left = ut3_inner(ut3_apply_masks(x), ut3_apply_masks(y), 'open')          # no error: slot 0, the one real in both
    >>> ut3_require_same_slots(x[3][1][0], y[3][1][0], 'the left leg of x', 'the left leg of y', 'my_function')
    Traceback (most recent call last):
    ...
    ValueError: my_function: the left leg of x and the left leg of y do not fit: their real slots differ at slots [1] ([1, 1, 0] and [1, 0, 0]). Slot k of one leg is joined to slot k of the other, so the same slots must be real in both.
    """
    match_types(ut3_inner, locals())
    # a matrix goes into x; close the closed legs: each is then slot 0 alone, so closing it again with ones changes nothing
    x, y, *legs = _absorb_boundary_matrices(x, y, left_boundary, right_boundary)
    x, y = (ut3_operations.ut3_squash_tails(z, *legs) for z in (x, y))
    if not use_orthogonalization:   # evened out, the products along the zipper lie between 1 and ||x|| ||y||, up to the sizes
        return ut3_inner_product(ut3_even_out(x), ut3_even_out(y), *legs)
    return (_inner_jax if tree_contains_jax((x, y)) else _inner_value)(x, y, tuple(legs))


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
    z_cores, theta_cores, *legs = _masked_to_meet(z, theta, left_boundary, right_boundary, 'ut3_inner_product')
    Q_L, Q_R = (xnp.asarray(Q) for Q in _leg_matrices(z_cores[1], theta_cores[1], *legs))
    r = Q_L.shape[-1]
    z_tk, z_tt = ut3_operations.ut3_widened(z_cores, r=r)
    G0_Caib = contractions.contract('Cxa,Cxib->Caib', Q_L, z_tt[0])
    z_tt = xnp.concatenate([G0_Caib[None], z_tt[1:]], axis=0)
    Gf_Caib = contractions.contract('Caix,Cxb->Caib', z_tt[-1], Q_R)
    z_tt = xnp.concatenate([z_tt[:-1], Gf_Caib[None]], axis=0)
    return (z_tk, z_tt), ut3_operations.ut3_widened(theta_cores, r=r), 'open'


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
        ] = 'ones',  # 'open' needs the same slots real in z and theta
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs the same slots real in z and theta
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
        ] = 'ones',  # 'open' needs the same slots real in z and theta
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs the same slots real in z and theta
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
        ] = 'ones',  # 'open' needs the same slots real in z and theta
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rZ, r) | C+(rZ, r)')]
        ] = 'ones',  # 'open' needs the same slots real in z and theta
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
