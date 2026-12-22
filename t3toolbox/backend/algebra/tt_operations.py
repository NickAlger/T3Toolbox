# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Operations on bare tensor-train chains (the ``tt`` family).

A "tt chain" is the TT core sequence alone -- no Tucker cores, no masks: ragged (a ``len=d``
tuple of ``stack_shape+(rLi,ni,rR(i+1))`` arrays) or uniform (one ``(d,)+stack_shape+(r,n,r)``
supercore). Every public function here is polymorphic over the two (inferred via
``is_ndarray``), following the shared-sweep precedent of ``tt_orthogonalization``; the ragged
name doubles as the polymorphic name, so there is no separate ``utt_`` twin.
"""
import numpy as np
import typing as typ

from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg

__all__ = [
    'tt_boundary_is_open',
    'tt_boundary_vector',
    'tt_require_open_or_size_one',
    'tt_reverse',
    'tt_squash_tails',
    'tt_change_core_shapes',
    'tt_zipper_left_to_right',
    'tt_zipper_right_to_left',
    'tt_zipper_tangent_left_to_right',
    'tt_zipper_tangent_right_to_left',
]


def tt_boundary_is_open(
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # a boundary argument
) -> bool:
    """True if a boundary argument leaves its leg open (``None``); False if it closes it.

    Raises ``ValueError`` for a string other than ``'ones'`` and ``TypeError`` for anything that is not
    ``None``, ``'ones'`` or an array. See :doc:`/boundary_legs`.
    """
    if boundary is None:
        return True
    if isinstance(boundary, str):
        if boundary != 'ones':
            raise ValueError("a boundary argument is an array, None or 'ones'; got the string %r" % (boundary,))
        return False
    if not is_ndarray(boundary):
        raise TypeError("a boundary argument is an array, None or 'ones'; got %s" % type(boundary).__name__)
    return False


def tt_boundary_vector(
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # a boundary argument; an array has shape (r,) or C+(r,)
        end_core: NDArray,                                        # the end core carrying the leg, shape=C+(rL, n, rR)
        side:     typ.Literal['left', 'right'],                   # 'left': the leg rL; 'right': the leg rR
) -> typ.Optional[NDArray]:  # the closing vector, shape=C+(r,); None if the leg is open
    """The vector that closes one boundary leg of a chain, or ``None`` if the leg is open.

    ``'ones'`` gives the ones vector, an array is broadcast to the core's stack ``C``, ``None`` gives
    ``None``. A wrong size or stack raises ``ValueError`` (a structural error, in every mode); a wrong
    type as in :py:func:`tt_boundary_is_open`. numpy or jax is inferred from the core and the array.
    See :doc:`/boundary_legs`.
    """
    if tt_boundary_is_open(boundary):
        return None
    stack_shape = end_core.shape[:-3]
    size = end_core.shape[-3] if side == 'left' else end_core.shape[-1]
    use_jax = is_jax_ndarray(end_core) or (not isinstance(boundary, str) and is_jax_ndarray(boundary))
    xnp, _, _ = get_backend(False, use_jax)
    if isinstance(boundary, str):
        return xnp.ones(stack_shape + (size,), dtype=end_core.dtype)
    if boundary.shape not in ((size,), stack_shape + (size,)):
        raise ValueError(
            'the %s boundary vector has shape %s; the leg needs shape (%d,) or stack_shape + (%d,) = %s'
            % (side, boundary.shape, size, size, stack_shape + (size,)))
    return xnp.broadcast_to(boundary, stack_shape + (size,))


def tt_require_open_or_size_one(
        boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # the boundary argument of that leg
        size:      int,                                            # the leg's size (uniform: its most real slots)
        side:      typ.Literal['left', 'right'],                   # which end
        needs:     str,                                            # the call that needs that end core orthogonal
        open_hint: typ.Optional[str] = None,                       # how to keep the leg open; default side_boundary=None
) -> None:
    """Raise ``ValueError`` if a call that needs the end core at ``side`` orthogonal would close a leg wider than 1.

    Closing a boundary leg contracts its vector into the end core, which voids any orthogonality of that core
    unless the leg has size 1. A structural check on sizes only, so it runs in every mode and under ``jit``.
    See :doc:`/boundary_legs`.
    """
    if tt_boundary_is_open(boundary) or size <= 1:
        return
    raise ValueError(
        '%s needs the %s end core orthogonal, but the %s boundary leg is closed and has size %d: closing it '
        'contracts a vector into that core, which voids its orthogonality. Keep the leg open (%s), or squash '
        'first (squash_tails) and drop the claim of orthogonality.'
        % (needs, side, side, size, open_hint or '%s_boundary=None' % side))


def tt_reverse(
        tt_cores: typ.Union[
            typ.Sequence[NDArray],  # ragged. len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
            NDArray,                # uniform. shape=(d,)+stack_shape+(r,n,r)
        ],
) -> typ.Union[
    typ.Tuple[NDArray, ...],  # reversed cores. len=d, elm_shape=stack_shape+(rR(i+1),ni,rLi)
    NDArray,                  # reversed supercore. shape=(d,)+stack_shape+(r,n,r)
]:
    """Reverse a tensor-train chain: reverse the mode order and swap the two bond axes of each core.
    """
    if is_ndarray(tt_cores):
        return tt_cores[::-1].swapaxes(-3, -1)
    return tuple(G.swapaxes(-3, -1) for G in tt_cores[::-1])


def tt_squash_tails(
        tt_cores:       typ.Union[
            typ.Sequence[NDArray],  # ragged. len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
            NDArray,                # uniform. shape=(d,)+stack_shape+(r,n,r)
        ],
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rd,) or stack_shape+(rd,)
) -> typ.Union[
    typ.Tuple[NDArray, ...],  # ragged: a closed end has size 1. len=d, elm_shape=stack_shape+(r0',n0,r1),...,(r(d-1),n(d-1),rd')
    NDArray,                  # uniform: same shape; a closed end's leg contracted into slot 0, the rest zeroed
]:
    """Contract the boundary vectors into the end cores, so that each closed end has size 1.

    ``G0 <- sum_a b_L[a] G0[a, :, :]`` and ``G(d-1) <- sum_b G(d-1)[:, :, b] b_R[b]``, each keeping its
    contracted leg as an axis of size 1. The tensor closed with ones afterwards is the tensor closed with
    the given vectors before. An end given ``None`` is left as it is. See :doc:`/boundary_legs`.

    A uniform supercore has no masks, so here a leg has the padded size ``r`` and a closing vector has
    shape ``(r,)`` or ``stack_shape + (r,)``; the supercore keeps its shape, with the contracted leg in
    slot 0 and the other slots of that end zero. Closing the real slots of a masked uniform T3 is
    :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`.
    """
    if is_ndarray(tt_cores):
        return _tt_squash_tails_uniform(tt_cores, left_boundary, right_boundary)
    return _tt_squash_tails_ragged(tt_cores, left_boundary, right_boundary)


def _tt_squash_tails_ragged(
        tt_cores:       typ.Sequence[NDArray],                          # len=d, elm_shape=C+(rLi,ni,rR(i+1))
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(r0,) or C+(r0,)
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(rd,) or C+(rd,)
) -> typ.Tuple[NDArray, ...]:  # len=d, elm_shape=C+(rLi,ni,rR(i+1)); a closed end has size 1
    """The ragged path of :py:func:`tt_squash_tails`."""
    tt_cores = tuple(tt_cores)

    b_L_Ca = tt_boundary_vector(left_boundary, tt_cores[0], 'left')
    if b_L_Ca is not None:
        G0_Cib = contractions.contract('Ca,Caib->Cib', b_L_Ca, tt_cores[0])
        tt_cores = (G0_Cib[..., None, :, :],) + tt_cores[1:]

    b_R_Cb = tt_boundary_vector(right_boundary, tt_cores[-1], 'right')
    if b_R_Cb is not None:
        Gf_Cai = contractions.contract('Caib,Cb->Cai', tt_cores[-1], b_R_Cb)
        tt_cores = tt_cores[:-1] + (Gf_Cai[..., None],)

    return tt_cores


def _tt_squash_tails_uniform(
        tt_supercore:   NDArray,                                        # shape=(d,)+C+(rl,n,rr)
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(rl,) or C+(rl,)
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(rr,) or C+(rr,)
) -> NDArray:  # shape=(d,)+C+(rl,n,rr); a closed end's leg contracted into slot 0, its other slots zero
    """The uniform path of :py:func:`tt_squash_tails`. With ``d = 1`` both ends are the one core. The two bond legs
    may have different padded widths (a frame's up store, ``(rL, n, rR)``)."""
    G = tt_supercore
    e0_left = np.eye(G.shape[-3], dtype=G.dtype)[0]                   # slot 0 of the padded left leg, HOST
    e0_right = np.eye(G.shape[-1], dtype=G.dtype)[0]                  # slot 0 of the padded right leg, HOST

    b_L_Ca = tt_boundary_vector(left_boundary, G[0], 'left')
    if b_L_Ca is not None:
        xnp, _, _ = get_backend(True, tree_contains_jax((G, b_L_Ca)))
        G0_Cib = contractions.contract('Ca,Caib->Cib', b_L_Ca, G[0])
        G0_Caib = e0_left[:, None, None] * G0_Cib[..., None, :, :]
        G = xnp.concatenate([G0_Caib[None], G[1:]], axis=0)

    b_R_Cb = tt_boundary_vector(right_boundary, G[-1], 'right')
    if b_R_Cb is not None:
        xnp, _, _ = get_backend(True, tree_contains_jax((G, b_R_Cb)))
        Gf_Cai = contractions.contract('Caib,Cb->Cai', G[-1], b_R_Cb)
        Gf_Caib = Gf_Cai[..., None] * e0_right
        G = xnp.concatenate([G[:-1], Gf_Caib[None]], axis=0)

    return G


def tt_change_core_shapes(
        tt_cores:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
        new_tucker_ranks: typ.Sequence[int],      # len=d
        new_tt_ranks:     typ.Sequence[int],      # len=d+1
) -> typ.Tuple[NDArray, ...]:  # resized tt_cores. len=d, elm_shape=stack_shape+(new_rLi,new_ni,new_rR(i+1))
    """Increase/decrease Tucker and/or TT ranks for TT cores using zero padding/truncation.
    """
    use_jax = tree_contains_jax(tt_cores)
    xnp, xmap, _ = get_backend(False, use_jax)

    #
    old_tucker_ranks = [G.shape[-2] for G in tt_cores]
    old_tt_ranks = [G.shape[-3] for G in tt_cores] + [tt_cores[-1].shape[-1]]

    num_cores = len(tt_cores)
    stack_shape = tt_cores[0].shape[:-3]

    delta_tucker_ranks  = [n_new - n_old for n_new, n_old in zip(new_tucker_ranks, old_tucker_ranks)]
    delta_tt_ranks      = [r_new - r_old for r_new, r_old in zip(new_tt_ranks, old_tt_ranks)]

    new_tt_cores = []
    for ii in range(num_cores):
        stack_pad = ((0,0),)*len(stack_shape)
        pad = stack_pad + (
            (0,delta_tt_ranks[ii]),
            (0,delta_tucker_ranks[ii]),
            (0,delta_tt_ranks[ii+1]),
        )
        # new_G = xnp.pad(tt_cores[ii], pad)
        new_G = linalg.pad_or_truncate(tt_cores[ii], pad)
        new_tt_cores.append(new_G)

    return tuple(new_tt_cores)


def _tt_zipper_step(
        Z:     NDArray,                      # carry: stack_shape+(rAi, rBi)
        GA_GB: typ.Tuple[NDArray, NDArray],  # (A_i, B_i): stack+(rAi,ni,rA(i+1)) ; stack+(rBi,ni,rB(i+1))
) -> typ.Tuple[NDArray, typ.Tuple[NDArray]]:   # (next carry, (Z,))
    '''One core of the sweep of :py:func:`tt_zipper_left_to_right`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((Z, GA_GB)))   # only xnp; it ignores the flag
    GA, GB = GA_GB
    Z_next = xnp.einsum('...ij,...iak,...jal->...kl', Z, GA, GB)
    return Z_next, (Z,)


def _tt_zipper_start(
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # shape=(r,) or C+(r,)
        A0:       NDArray,                                        # end core of A, shape=C+(rA, n, .)
        B0:       NDArray,                                        # end core of B, shape=C+(rB, n, .)
) -> NDArray:  # Z_0, shape=C+(rA, rB)
    """The zipper's start at the left legs of ``A0`` and ``B0``: ``a b^T`` with each leg closed by the
    boundary argument (``'ones'`` closes each with ones of its own size), or the identity when the leg is
    open (contracted between the chains, so ``rA == rB`` is required)."""
    if tt_boundary_is_open(boundary):
        if A0.shape[-3] != B0.shape[-3]:
            raise ValueError('an open boundary leg is contracted between the two chains, so its sizes must '
                             'agree; got %d and %d' % (A0.shape[-3], B0.shape[-3]))
        xnp, _, _ = get_backend(False, tree_contains_jax((A0, B0)))
        ss = np.broadcast_shapes(A0.shape[:-3], B0.shape[:-3])
        return xnp.broadcast_to(xnp.eye(A0.shape[-3], dtype=A0.dtype), ss + (A0.shape[-3],) * 2)
    a_Cx = tt_boundary_vector(boundary, A0, 'left')
    b_Cy = tt_boundary_vector(boundary, B0, 'left')
    return a_Cx[..., :, None] * b_Cy[..., None, :]


def tt_zipper_left_to_right(
        coresA:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))

        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
        start:          typ.Optional[NDArray] = None,                            # Z_0 itself, shape=stack_shape+(rA0, rB0)
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rAi, rBi)
    """Accumulate left-to-right the partial contractions of two TT chains sharing tensor indices.

    Returns d+1 matrices Z_i; Z_0 is the left boundary and Z_(i+1) contracts Z_i with cores A_i, B_i.
    ``left_boundary`` sets ``Z_0``: ``'ones'`` closes each chain's left leg with ones of its own size, an
    array closes both with that vector (``Z_0 = b b^T``), ``None`` contracts the leg between the chains
    (``Z_0 = I``, the sizes must agree). See :doc:`/boundary_legs`. ``start``, when given, is ``Z_0`` and
    ``left_boundary`` is not read (a uniform chain: :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_zipper_boundary`;
    it carries the full stack, which the scan keeps).

    Stack-aware. **Polymorphic over the representation** (the scan reuse rule): a ragged
    core tuple gives a ragged ``xscan`` and a tuple of d+1 matrices; a uniform TT *supercore*
    (``(d,)+stack+(rA, n, rB)``, detected as a bare ndarray) gives the uniform ``xscan`` over the leading
    mode axis -- still returned as a tuple of d+1 matrices (the caller stacks if it wants a supercore).
    """
    is_uniform = is_ndarray(coresA)   # uniform: ONE supercore; ragged: a tuple of cores
    Z0 = _tt_zipper_start(left_boundary, coresA[0], coresB[0]) if start is None else start
    use_jax = tree_contains_jax((coresA, coresB, Z0))
    xnp, _, xscan = get_backend(is_uniform, use_jax)

    Zf, (ZZ_first,) = xscan(_tt_zipper_step, Z0, (coresA, coresB))
    return tuple(ZZ_first) + (Zf,)


def tt_zipper_right_to_left(
        coresA:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))

        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rd,) or stack_shape+(rd,)
        start:          typ.Optional[NDArray] = None,                            # Z_d itself, shape=stack_shape+(rAd, rBd)
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rA(i+1), rB(i+1))
    """As :py:func:`tt_zipper_left_to_right`, accumulating right-to-left from ``right_boundary`` (or from ``start``).
    Polymorphic via :py:func:`tt_reverse` (ragged core tuple or uniform supercore)."""
    rev = tt_zipper_left_to_right(tt_reverse(coresA), tt_reverse(coresB), left_boundary=right_boundary, start=start)
    return rev[::-1]


def _tt_zipper_tangent_step(
        Zdot:   NDArray,                    # carry: K+C+(rAi, rBi)
        data:   typ.Tuple[NDArray, NDArray, NDArray,
                          NDArray, NDArray],  # (Z_i, A_i, B_i, Adot_i, Bdot_i): C ; C ; C ; K+C ; K+C
) -> typ.Tuple[NDArray, typ.Tuple[NDArray]]:  # (next carry, (Zdot,))
    '''One core of :py:func:`tt_zipper_tangent_left_to_right`: the product rule of
    ``Z_(i+1) = Z_i A_i B_i`` (carry, A-direction and B-direction terms). Closure-free scan body --
    ``docs/contributor/scan_body_principles.md`` (``contract`` dispatches on its own operands).'''
    Z, A, B, Adot, Bdot = data
    Zdot_next = (contractions.contract('KCij,Ciak,Cjal->KCkl', Zdot, A, B)
                 + contractions.contract('Cij,KCiak,Cjal->KCkl', Z, Adot, B)
                 + contractions.contract('Cij,Ciak,KCjal->KCkl', Z, A, Bdot))
    return Zdot_next, (Zdot,)


def tt_zipper_tangent_left_to_right(
        coresA:     typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=C+(rAi, ni, rA(i+1))
        coresB:     typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=C+(rBi, ni, rB(i+1))
        coresA_dot: typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=K+C+(rAi, ni, rA(i+1))
        coresB_dot: typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=K+C+(rBi, ni, rB(i+1))

        zippers:    typ.Optional[typ.Sequence[NDArray]] = None,  # len=d+1, elm_shape=C+(rAi, rBi); None -> computed
) -> typ.Tuple[NDArray, ...]:  # zipper tangents, len=d+1, elm_shape=K+C+(rAi, rBi); the first is 0
    """The directional derivative of :py:func:`tt_zipper_left_to_right` along both chains.

    With ``Z = tt_zipper_left_to_right(A, B)`` (``Z_0`` the boundary ones, ``Z_(i+1) = Z_i A_i B_i``), this
    returns ``Zdot_i = d/ds Z_i(A + s Adot, B + s Bdot)`` at ``s = 0``: ``Zdot_0 = 0`` and, by the product
    rule, ``Zdot_(i+1) = Zdot_i A_i B_i + Z_i Adot_i B_i + Z_i A_i Bdot_i`` -- one scan, three grouped terms
    per core. It is the "exactly one core replaced" companion of a zipper that a two-hole (second
    directional derivative) sweep carries beside the one-hole environment.

    Batching: the chains and the zippers carry ``C``; the two direction chains carry the same ``K + C``
    (a stack of directions at one point), which the tangents inherit. ``zippers`` may be passed when the
    caller already holds them (a precomputed sweep); ``None`` computes them.

    **Polymorphic over the representation**, like its parent: a ragged core tuple or a uniform TT
    supercore (``(d,)+stack+(r, n, r)``). Named like its parent too -- the chain helpers keep descriptive
    names (a cataloged exception, ``docs/naming_conventions.md``).

    Examples
    --------
    The tangent agrees with a central difference of the zipper (to the difference's ``O(h^2)``):

    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.tt_operations as tto
    >>> np.random.seed(0)
    >>> shapes_A, shapes_B = [(1, 3, 2), (2, 4, 3), (3, 2, 1)], [(1, 3, 3), (3, 4, 2), (2, 2, 1)]
    >>> A = tuple(np.random.randn(*s) for s in shapes_A)
    >>> B = tuple(np.random.randn(*s) for s in shapes_B)
    >>> Ad = tuple(np.random.randn(5, *s) for s in shapes_A)              # K = (5,) directions
    >>> Bd = tuple(np.random.randn(5, *s) for s in shapes_B)
    >>> Zdot = tto.tt_zipper_tangent_left_to_right(A, B, Ad, Bd)
    >>> print([z.shape for z in Zdot])
    [(5, 1, 1), (5, 2, 3), (5, 3, 2), (5, 1, 1)]
    >>> h = 1e-3
    >>> zipper_at = lambda t: tto.tt_zipper_left_to_right([a + t * ad[0] for a, ad in zip(A, Ad)],
    ...                                                   [b + t * bd[0] for b, bd in zip(B, Bd)])
    >>> print(all(np.allclose(zd[0], (p - m) / (2 * h))
    ...           for zd, p, m in zip(Zdot, zipper_at(h), zipper_at(-h))))
    True
    """
    is_uniform = is_ndarray(coresA)   # uniform: ONE supercore; ragged: a tuple of cores
    use_jax = tree_contains_jax((coresA, coresB, coresA_dot, coresB_dot, zippers))
    xnp, _, xscan = get_backend(is_uniform, use_jax)

    if zippers is None:
        zippers = tt_zipper_left_to_right(coresA, coresB)
    d = len(coresA)
    zippers_in = xnp.stack(tuple(zippers[:d])) if is_uniform else tuple(zippers[:d])

    ss = np.broadcast_shapes(coresA_dot[0].shape[:-3], coresB_dot[0].shape[:-3])   # K + C
    Zdot0 = xnp.zeros(ss + (coresA[0].shape[-3], coresB[0].shape[-3]))
    Zdot_f, (ZZdot_first,) = xscan(_tt_zipper_tangent_step, Zdot0,
                                   (zippers_in, coresA, coresB, coresA_dot, coresB_dot))
    return tuple(ZZdot_first) + (Zdot_f,)


def tt_zipper_tangent_right_to_left(
        coresA:     typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=C+(rAi, ni, rA(i+1))
        coresB:     typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=C+(rBi, ni, rB(i+1))
        coresA_dot: typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=K+C+(rAi, ni, rA(i+1))
        coresB_dot: typ.Union[typ.Sequence[NDArray], NDArray],  # len=d, elm_shape=K+C+(rBi, ni, rB(i+1))

        zippers:    typ.Optional[typ.Sequence[NDArray]] = None,  # len=d+1, elm_shape=C+(rA(i+1), rB(i+1)); None -> computed
) -> typ.Tuple[NDArray, ...]:  # zipper tangents, len=d+1, elm_shape=K+C+(rA(i+1), rB(i+1)); the last is 0
    """As :py:func:`tt_zipper_tangent_left_to_right`, for :py:func:`tt_zipper_right_to_left` (``zippers``
    are that function's output). Polymorphic via :py:func:`tt_reverse`."""
    rev = tt_reverse
    rev_zippers = None if zippers is None else tuple(zippers)[::-1]
    out = tt_zipper_tangent_left_to_right(rev(coresA), rev(coresB), rev(coresA_dot), rev(coresB_dot),
                                          zippers=rev_zippers)
    return out[::-1]
