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
import typing as typ
import math

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import match_types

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
    'ut3_inner',
    'ut3_weighted_norm',
    'ut3_weighted_inner',
    'ut3_inner_product_corewise_transpose',
    'ut3_precompute_inner_product_sweep',
    'ut3_inner_product_corewise_hessian',
    'ut3_inner_product_corewise_hessian_from_sweep',
]

# A uniform-T3 .data tuple: (tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask)).
# `shape` is a static int tuple; the two rank masks are HOST bool, static structure (numpy, never
# traced); the supercores are xnp data.
UT3Data = typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray]]


def ut3_scale(
        x:  UT3Data,  # a uniform T3, as UniformTuckerTensorTrain.data holds it
        s,            # shape=() | shape=C
) -> UT3Data:         # s * x, with x's shape and masks
    """Scale a uniform Tucker tensor train by a number, or each tensor of a stack by its own number (scales the
    last Tucker supercore slice; shape and masks unchanged).

    A stack of numbers (shape ``C``) lines up with the stack axes, as in
    :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_scale`: tensor ``c`` is scaled by ``s[c]``.
    """
    tk, tt, shape, masks = x
    p = match_types('ut3_scale', tucker_supercore=(tk, 'uniform, len=d, elm_shape=C+(n[i], N[i])'),
                    s=(s, 'shape=() | shape=C'))
    s_C11 = s if p.took['s'] == 'shape=()' else s[..., None, None]  # a stack of numbers, against a core's two axes
    use_jax = tree_contains_jax(x[:2])
    xnp, _, _ = get_backend(True, use_jax)
    scaled = xnp.concatenate([tk[:-1], s_C11 * tk[-1:]], axis=0)
    return scaled, tt, shape, masks


def ut3_add(x: UT3Data, y: UT3Data) -> UT3Data:  # z = x + y (ranks add; NOT squashed)
    """Add two uniform Tucker tensor trains (direct sum): concatenate Tucker supercores along the rank
    axis, block-diagonalize the TT supercores, and concatenate the masks (``shape`` via OR). Vectorized
    over ``(d,)+stack`` (the ``xnp.block`` acts on the last 3 axes). ``x``,``y`` need not share padded
    ``n``/``r``; only ``N``, ``d``, ``stack_shape`` must match (the frontend enforces that).
    """
    use_jax = tree_contains_jax((x[:2], y[:2]))
    xnp, _, _ = get_backend(True, use_jax)

    tk_x, tt_x, shape, (tkm_x, ttm_x) = x
    tk_y, tt_y, _,     (tkm_y, ttm_y) = y
    require_concrete_masks(tkm_x, ttm_x, tkm_y, ttm_y)  # masks are host, not traced

    d = tk_x.shape[0]
    stack = tk_x.shape[1:-2]
    rx, nx = tt_x.shape[-1], tt_x.shape[-2]
    ry, ny = tt_y.shape[-1], tt_y.shape[-2]

    z_tk = xnp.concatenate([tk_x, tk_y], axis=-2)

    Z = lambda a, b, c: xnp.zeros((d,) + stack + (a, b, c))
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


def ut3_sum_stack(x: UT3Data) -> UT3Data:  # sum over ALL stack axes -> unstacked UT3; legs S times wider
    """Sum the represented dense tensors over the whole stack (the genuine tensor sum, not a corewise
    sum): fold the stack ``S`` into the Tucker rank (merge) and into the TT ranks (block-diagonal over
    all three TT axes via three identities), and likewise reshape the masks. ``S``-fold generalization of
    :py:func:`ut3_add`: the result is the direct sum of the ``S`` chains, the boundary legs included, so closed
    with ones it is the sum of the tensors closed with ones (:doc:`/boundary_legs`).
    """
    use_jax = tree_contains_jax(x[:2])
    xnp, _, _ = get_backend(True, use_jax)

    tk, tt, shape, (tkm, ttm) = x
    require_concrete_masks(tkm, ttm)  # masks are host, not traced
    d = tk.shape[0]
    stack = tk.shape[1:-2]
    if len(stack) == 0:
        return x
    S = math.prod(stack)

    n, N = tk.shape[-2:]
    rL, nt, rR = tt.shape[-3:]
    I_S = xnp.eye(S)

    new_tk = tk.reshape((d, S, n, N)).reshape((d, S * n, N))                       # merge S into Tucker rank
    tt_dSaib = tt.reshape((d, S, rL, nt, rR))
    tt_block = xnp.einsum('dsaib,sx,sy,sz->dxayizb', tt_dSaib, I_S, I_S, I_S)      # block-diagonal in s
    new_tt = tt_block.reshape((d, S * rL, S * nt, S * rR))

    new_tkm = tkm.reshape((d, S * n))                                              # masks reshape the same way
    new_ttm = ttm.reshape((d + 1, S * rR))
    return new_tk, new_tt, shape, (new_tkm, new_ttm)


def _ut3_inner_product_step(
        M_ab:   NDArray,                      # carry: stack_shape+(rx_i, ry_i)
        G_x_y:  typ.Tuple[NDArray, NDArray],  # (Gx, Gy) for one mode, each stack+(rL, N, rR)
) -> typ.Tuple[NDArray, typ.Tuple[int]]:      # (next carry, (0,) -- only the terminal carry is used)
    '''One mode of the zipper of :py:func:`ut3_inner_product`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((M_ab, G_x_y)))   # only xnp; it ignores the flag
    Gx_aob, Gy_cod = G_x_y
    M_cd = xnp.einsum('...ab,...aoc,...bod->...cd', M_ab, Gx_aob, Gy_cod)
    return M_cd, (0,)


def ut3_zipper_boundary(
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # a boundary argument; an array has the leg's real length
        mask_x:   NDArray,                                        # HOST bool, C+(rx,): x's end mask at this leg
        mask_y:   NDArray,                                        # HOST bool, C+(ry,): y's end mask at this leg
        side:     typ.Literal['left', 'right'],                   # which end
        like:     NDArray,                                        # a supercore: dtype and numpy or jax
) -> NDArray:  # C+(rx, ry): what the zipper of x against y starts from (left) or ends on (right)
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
    if boundary is None:
        E_x = ut3_masking.ut3_end_slots(mask_x, side)
        E_y = ut3_masking.ut3_end_slots(mask_y, side)
        if E_x.shape[-2] != E_y.shape[-2]:
            raise ValueError('an open %s boundary leg is contracted between the operands, so its real lengths '
                             'must agree; got %d and %d' % (side, E_x.shape[-2], E_y.shape[-2]))
        return np.einsum('...ka,...kb->...ab', E_x, E_y).astype(like.dtype)    # HOST: static structure
    v_x = ut3_masking.ut3_boundary_vector(boundary, mask_x, side, like)
    v_y = ut3_masking.ut3_boundary_vector(boundary, mask_y, side, like)
    return v_x[..., :, None] * v_y[..., None, :]


def ut3_inner_product(
        x:              UT3Data,                                                 # (tucker_supercore, tt_supercore, shape, masks)
        y:              UT3Data,                                                 # same shape; ranks, masks and padding may differ
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> NDArray:  # HS inner product, shape=stack_shape
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains by the plain zipper (no
    orthogonalization; :py:func:`ut3_inner` is the stable form).

    The boundary arguments act as in :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product`:
    ``'ones'`` closes each operand's leg with ones, an array of the leg's real length closes both, ``None``
    contracts the leg between the operands real slot by real slot. See :doc:`/boundary_legs`.
    """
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
        x:  UT3Data,   # (tucker_supercore, tt_supercore, shape, masks); left-orthogonal
) -> NDArray:          # HS norm of the tensor with both boundary legs open, shape=stack_shape
    """Hilbert-Schmidt norm of a left-orthogonal uniform T3 (Tucker cores down-orthogonal, every TT core but
    the last left-orthogonal), read off its last TT core: the Frobenius norm of that core over all its legs.

    It is the norm with both boundary legs open, which is the norm of the closed tensor when each leg has one
    real slot; :py:func:`ut3_norm` closes the legs and orthogonalizes first. Mirrors the ragged ``t3_norm``.
    """
    use_jax = tree_contains_jax(x[:2])
    xnp, _, _ = get_backend(True, use_jax)

    _, mtt = ut3_masking.ut3_apply_masks(x)
    Gf = mtt[-1]                                   # last TT core, stack+(r, n, r)
    norm_sq = (Gf * Gf).sum(axis=(-3, -2, -1))     # over all its legs; keep the stack
    return xnp.sqrt(xnp.abs(norm_sq))


def _ut3_left_orthogonalized(data: UT3Data) -> UT3Data:  # down-orth the Tucker, then left-orth the TT
    """The two-step chain the norm fast path assumes: down-orthogonalize the Tucker supercores, then
    left-orthogonalize the TT supercores. Order matters, and neither step alone suffices.

    (Asymmetry worth knowing: the ragged backend's ``t3_norm``/``t3_inner_product`` orthogonalize
    internally behind a ``use_orthogonalization`` flag, but the uniform backend exposes only the
    already-orthogonalized fast path ``ut3_norm_orthogonalized`` and leaves this composition to the
    frontend -- so there is no ``ut3_norm``/``ut3_inner`` twin to delegate to here. That gap is an
    unfinished port rather than a design decision, and filling it means promoting this helper; it is
    **wanted eventually, low priority** -- logged in
    ``docs/contributor/deferred_and_rejected.md``. This helper keeps the chain in one place meanwhile.)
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
def _norm_sq_value(x: UT3Data):                  # ‖T(x)‖², precise path
    n = ut3_norm_orthogonalized(_ut3_left_orthogonalized(x))
    return n * n


def _inner_value(x: UT3Data, y: UT3Data):        # <T(x), T(y)>, legs open, both orthogonalized first
    return ut3_inner_product(_ut3_left_orthogonalized(x), _ut3_left_orthogonalized(y), None, None)


def _norm_sq_jax(shape, masks):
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


def _inner_jax(shape_x, masks_x, shape_y, masks_y):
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
        x:                     UT3Data,                                                  # (tucker_supercore, tt_supercore, shape, masks)
        use_orthogonalization: bool = True,                                              # True: orthogonalize first, the stable path

        left_boundary:         typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary:        typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> NDArray:  # HS norm of the tensor closed or open as given, shape=stack_shape
    """Hilbert-Schmidt norm of a uniform Tucker tensor train -- the twin of the ragged ``t3_norm``.

    A closed leg is first contracted with its vector (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`);
    with an open leg (``None``) it is the norm of the tensor with that leg as an axis. See :doc:`/boundary_legs`.
    ``use_orthogonalization=True`` (default) then left-orthogonalizes and reads the last core's norm
    (numerically stable; the zipper alternative accumulates roundoff along the chain); its jax derivative is
    the exact multilinear rule above, so ``jax.grad`` through it is finite on any padded train.
    ``False`` is the raw zipper ``sqrt(<x, x>)`` (cheaper, less stable; differentiable by plain autodiff)."""
    x = ut3_operations.ut3_squash_tails(x, left_boundary, right_boundary)   # a closed leg: one real slot
    tk, tt, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tk, tt)))
    if not use_orthogonalization:
        return xnp.sqrt(xnp.abs(ut3_inner_product(x, x, None, None)))
    if jax_available and tree_contains_jax((tk, tt)):
        return xnp.sqrt(xnp.abs(_norm_sq_jax(shape, masks)(tk, tt)))
    return xnp.sqrt(xnp.abs(_norm_sq_value(x)))


def ut3_inner(
        x:                     UT3Data,                                                  # (tucker_supercore, tt_supercore, shape, masks)
        y:                     UT3Data,                                                  # same shape; ranks, masks and padding may differ
        use_orthogonalization: bool = True,                                              # True: orthogonalize both first (stable)

        left_boundary:         typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary:        typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> NDArray:  # HS inner product <T(x), T(y)>, shape=stack_shape
    """Hilbert-Schmidt inner product of two uniform Tucker tensor trains -- the twin of the ragged
    ``t3_inner_product``. ``'ones'`` closes each operand's leg with ones, an array of the leg's real length
    closes both, ``None`` contracts the leg between the operands, whose real lengths must agree
    (:doc:`/boundary_legs`). See :py:func:`ut3_norm` for the orthogonalization / autodiff story."""
    # close the closed legs (each then has one real slot), so what is left is the inner product with legs open
    x = ut3_operations.ut3_squash_tails(x, left_boundary, right_boundary)
    y = ut3_operations.ut3_squash_tails(y, left_boundary, right_boundary)
    if not use_orthogonalization:
        return ut3_inner_product(x, y, None, None)
    if jax_available and tree_contains_jax((x[:2], y[:2])):
        return _inner_jax(x[2], x[3], y[2], y[3])(x[0], x[1], y[0], y[1])
    return _inner_value(x, y)


def ut3_weighted_norm(
        x:       UT3Data,                              # (tucker_supercore, tt_supercore, shape, masks)
        weights: ut3_operations.UT3WeightsData,        # (tucker_weight_supercore, tt_weight_supercore, masks)
        use_orthogonalization: bool = True,            # for numerical stability
) -> NDArray:                                          # weighted HS norm, shape=stack_shape
    """Weighted Hilbert-Schmidt norm of a uniform Tucker tensor train -- the norm of the fully-weighted
    network, ``norm(absorb(x, weights))``. Uniform twin of ``t3_weighted_norm``.

    The plain norm **squares** the inserted diagonals, so ``weights = 1/sigma`` penalises by
    ``1/sigma^2``. Absorbing breaks any orthogonality ``x`` had (that is what the weights do), so the
    orthogonalization here runs on the *weighted* train, as in ragged.

    Weighting does not mask, but the norm does: the reduction is the existing plain uniform norm, which
    masks its own input on entry -- so the garbage padding ``absorb`` passes through is zeroed there,
    where reductions are, not here (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    **Precondition:** ``weights``' masks must equal ``x``'s masks
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_weights_consistent`); the frontend enforces it.
    """
    weighted = ut3_operations.ut3_absorb_weights(x, weights)
    return ut3_norm(weighted, use_orthogonalization)


def ut3_weighted_inner(
        x_A:       UT3Data,                        # (tucker_supercore, tt_supercore, shape, masks) of A
        weights_A: ut3_operations.UT3WeightsData,  # weights of A
        x_B:       UT3Data,                        # (tucker_supercore, tt_supercore, shape, masks) of B
        weights_B: ut3_operations.UT3WeightsData,  # weights of B
        use_orthogonalization: bool = True,        # for numerical stability
) -> NDArray:                                      # weighted HS inner, shape=stack_shape
    """Weighted Hilbert-Schmidt inner product ``<absorb(A, weights_A), absorb(B, weights_B)>`` of two
    weighted uniform Tucker tensor trains. Uniform twin of ``t3_weighted_inner``.

    A and B must share physical ``shape`` (the same ambient space); their ranks, masks and weights may
    differ from each other. Each operand's weights must match *its own* object's masks
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_weights_consistent`); the frontend enforces it.
    """
    weighted_A = ut3_operations.ut3_absorb_weights(x_A, weights_A)
    weighted_B = ut3_operations.ut3_absorb_weights(x_B, weights_B)
    return ut3_inner(weighted_A, weighted_B, use_orthogonalization)


# --------------------------------------------------------------------------------------------------
# The inner product <z, Phi(theta)> as a function of the cores: its gradient and Hessian (the T3-T3 term
# of the exact Riemannian Hessian). The uniform twins of t3_linalg's: mask z and theta (and the direction
# theta_hat, with theta's masks) on entry, delegate to the polymorphic ragged kernels, re-mask the output.
# --------------------------------------------------------------------------------------------------
def _masked_core_pair(
        data:  UT3Data,                   # a uniform T3's .data
) -> typ.Tuple[NDArray, NDArray]:         # its masked (tucker_supercore, tt_supercore)
    return tuple(ut3_masking.ut3_apply_masks(data))


def _masked_directions(
        core_directions:  typ.Tuple[NDArray, NDArray],   # bare raw direction supercores, stack K + C
        theta:            UT3Data,                       # the point the directions are at (its C masks)
) -> typ.Tuple[NDArray, NDArray]:                        # the directions masked with THETA's masks (broadcast over K)
    return tuple(ut3_masking.ut3_apply_masks((core_directions[0], core_directions[1], theta[2], theta[3])))


def _corewise_inputs(
        z:              UT3Data,                                        # the fixed uniform T3, stack C
        theta:          UT3Data,                                        # the point, stack C
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(kd,) or C+(kd,); kd real slots
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],                                         # z's masked supercores
    typ.Tuple[NDArray, NDArray],                                         # theta's masked supercores
    typ.Optional[str],                                                   # the kernel's boundary argument, both legs
]:
    """What the ragged kernels take for the uniform ``<z, Phi(theta)>``. With ``'ones'`` on both legs: the masked
    cores, closed with ones by the kernel. Otherwise both are padded to one width ``r``, each of z's legs is
    contracted with the uniform boundary matrix (:py:func:`ut3_zipper_boundary`), which leaves it in theta's
    slots, and the kernel contracts the legs slot by slot (``None``); the caller cuts the output back to
    theta's width."""
    if all(isinstance(b, str) and not tt_operations.tt_boundary_is_open(b) for b in (left_boundary, right_boundary)):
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
        grads:  typ.Tuple[NDArray, NDArray],  # (Tucker, TT) supercores, (d,)+K+C+(n, N), (d,)+K+C+(R, n, R)
        theta:  UT3Data,                      # the point: its masks and width r <= R
) -> typ.Tuple[NDArray, NDArray]:             # at theta's width, masked with theta's masks
    r = theta[1].shape[-1]
    tt = grads[1][..., :r, :, :r]
    return tuple(ut3_masking.ut3_apply_masks((grads[0], tt, theta[2], theta[3])))


def ut3_inner_product_corewise_transpose(
        z:              UT3Data,                                                  # the fixed uniform T3, stack C
        theta:          UT3Data,                                                  # the point (its raw cores are the variables), stack C

        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> typ.Tuple[
    NDArray,                              # tucker gradient supercore, (d,)+C+(n, N)
    NDArray,                              # tt gradient supercore,     (d,)+C+(r, n, r)
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_transpose`: the
    gradient of ``theta -> <z, Phi(theta)>`` with respect to ``theta``'s raw supercores, the legs closed as in
    :py:func:`ut3_inner` with the same boundary arguments (:doc:`/boundary_legs`). ``z`` and ``theta`` are
    masked on entry with their own masks; the output is re-masked with ``theta``'s, so its padding is exactly
    zero. Per stack element, the real block is the ragged gradient of the real blocks."""
    use_jax = tree_contains_jax((z[:2], theta[:2], left_boundary, right_boundary))
    xnp, _, _ = get_backend(True, use_jax)
    z_cores, theta_cores, b = _corewise_inputs(z, theta, left_boundary, right_boundary)
    grad_tk, grad_tt = t3_linalg.t3_inner_product_corewise_transpose(z_cores, theta_cores, b, b)
    return _cut_to((xnp.stack(tuple(grad_tk), axis=0), xnp.stack(tuple(grad_tt), axis=0)), theta)


def ut3_precompute_inner_product_sweep(
        z:              UT3Data,                                                  # the fixed uniform T3, stack C
        theta:          UT3Data,                                                  # the point, stack C

        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],          # z's supercores as the kernel takes them, masked, legs prepared
    typ.Tuple[NDArray, NDArray],          # theta's masked supercores at the kernel's width
    typ.Tuple,                            # (zB, G2, ZL, ZR, env): the ragged kernel's sweep on them
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_precompute_inner_product_sweep`: the
    ``(z, theta)``-dependent intermediates of the T3-T3 two-hole, once per frame, with the legs closed as in
    :py:func:`ut3_inner` (:doc:`/boundary_legs`). ``z`` and ``theta`` are masked on entry, then the polymorphic
    sweep runs (``d``-prefixed contractions, the zippers' uniform scan). The result carries the cores the sweep
    was computed on, so :py:func:`ut3_inner_product_corewise_hessian_from_sweep` needs only it, ``theta`` and the
    directions."""
    z_cores, theta_cores, b = _corewise_inputs(z, theta, left_boundary, right_boundary)
    return z_cores, theta_cores, t3_linalg.t3_precompute_inner_product_sweep(z_cores, theta_cores, b, b)


def ut3_inner_product_corewise_hessian_from_sweep(
        z:                UT3Data,                         # the fixed uniform T3, stack C
        theta:            UT3Data,                         # the point, stack C
        core_directions:  typ.Tuple[NDArray, NDArray],     # bare raw direction supercores theta_hat, stack K + C
        sweep:            typ.Tuple,                       # ut3_precompute_inner_product_sweep(z, theta, ...)
) -> typ.Tuple[
    NDArray,                                               # Tucker block of K_z theta_hat, (d,)+K+C+(n, N)
    NDArray,                                               # TT block of K_z theta_hat,     (d,)+K+C+(r, n, r)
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
        z:                UT3Data,                         # the fixed uniform T3, stack C
        theta:            UT3Data,                         # the point, stack C
        core_directions:  typ.Tuple[NDArray, NDArray],     # bare raw direction supercores theta_hat, stack K + C

        left_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> typ.Tuple[NDArray, NDArray]:                          # (Tucker, TT) blocks of K_z theta_hat, K + C, re-masked
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_linalg.t3_inner_product_corewise_hessian` (the one-shot
    form: the sweep computed here); see :py:func:`ut3_inner_product_corewise_hessian_from_sweep`. The boundary
    arguments close the legs as in :py:func:`ut3_inner` (:doc:`/boundary_legs`)."""
    sweep = ut3_precompute_inner_product_sweep(z, theta, left_boundary, right_boundary)
    return ut3_inner_product_corewise_hessian_from_sweep(z, theta, core_directions, sweep)
