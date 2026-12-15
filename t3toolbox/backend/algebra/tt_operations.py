# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Operations on bare tensor-train chains (the ``tt`` family).

A "tt chain" is the TT core sequence alone -- no Tucker cores, no masks: ragged (a ``len=d``
tuple of ``C+(r[i], n[i], r[i+1])`` arrays) or uniform (one ``(d,)+C+(r, n, r)``
supercore). Every public function here is polymorphic over the two (the parse of its arguments says
which form it was given), following the shared-sweep precedent of ``tt_orthogonalization``; the ragged
name doubles as the polymorphic name, so there is no separate ``utt_`` twin.

``tt_boundary_is_open``, ``tt_boundary_vector``, ``require_open_or_size_one`` and ``tt_require_open_or_size_one``
are internal to the library.
"""
import numpy as np
import typing as typ

from t3toolbox.backend.base.common import *
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.type_patterns import match_types

__all__ = [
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
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (r,) | C+(r,)
        end_core: NDArray,                                        # shape=C+(a, n, b); the leg r is a on the left, b on the right
        side:     typ.Literal['left', 'right'],                   # which end
) -> typ.Optional[NDArray]:                                       # None | shape=C+(r,); None at an open end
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


def require_open_or_size_one(
        who:      str,                           # the function that needs the leg open or of size 1
        side:     typ.Literal['left', 'right'],  # which end
        is_open:  bool,                          # whether the leg is open: its boundary argument is None
        size:     int,                           # the leg's size
        why:      str,                           # why the function needs it, and the ways out: sentences
) -> None:
    """Raise ``ValueError`` if a boundary leg is closed and wider than 1.

    Some functions are right only where each leg is open or of size 1: closing a wider leg contracts a vector into
    the end core, which a metric or a claim of orthogonality cannot see through. The caller's parse supplies the
    plain values (``s['left_open']``, the leg's size), and ``why`` says what the caller needs and how to get it. A
    structural check on sizes only, so it runs in every mode and under ``jit``. See :doc:`/boundary_legs`.

    >>> import t3toolbox.backend.algebra.tt_operations as tto
    >>> tto.require_open_or_size_one('my_function', 'right', False, 1, 'It needs the end core orthogonal.')
    >>> tto.require_open_or_size_one('my_function', 'right', False, 3, 'It needs the end core orthogonal.')
    Traceback (most recent call last):
        ...
    ValueError: my_function: the right boundary leg is closed and has size 3. It needs the end core orthogonal.
    """
    if is_open or size <= 1:
        return
    raise ValueError('%s: the %s boundary leg is closed and has size %d. %s' % (who, side, size, why))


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
        tt_cores: typ.Union[typ.Sequence[NDArray], NDArray],  # ragged or uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])
) -> typ.Union[typ.Tuple[NDArray, ...], NDArray]:            # ragged or uniform, len=d, elm_shape=stack+(a[i], m[i], b[i+1]); reversed
    """Reverse a tensor-train chain: reverse the mode order and swap the two bond axes of each core.

    Core ``i`` of the result is core ``d-1-i`` of the input with its bond axes swapped, so its shape is
    ``stack+(rR[d-i], n[d-1-i], rL[d-1-i])``. The cores need not form a chain (a tangent's TT coordinates, ``(rL[i], nD[i], rR[i+1])``, reverse the same way);
    a ragged sequence gives a tuple, a uniform supercore a supercore.
    """
    s = match_types('tt_reverse', tt_cores=(tt_cores, 'ragged or uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])'))
    if s['form'] == 'uniform':
        return tt_cores[::-1].swapaxes(-3, -1)
    return tuple(G.swapaxes(-3, -1) for G in tt_cores[::-1])


def tt_squash_tails(
        tt_cores:        typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (rL[0],) | stack+(rL[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (rR[d],) | stack+(rR[d],)
) -> typ.Union[typ.Tuple[NDArray, ...], NDArray]:                                # ragged or uniform, len=d, elm_shape=stack+(sL[i], n[i], sR[i+1]); see below
    """Contract the boundary vectors into the end cores, so that each closed end has size 1.

    ``G0 <- sum_a b_L[a] G0[a, :, :]`` and ``G(d-1) <- sum_b G(d-1)[:, :, b] b_R[b]``, each keeping its
    contracted leg as an axis of size 1. The tensor closed with ones afterwards is the tensor closed with
    the given vectors before. An end given ``None`` is left as it is. See :doc:`/boundary_legs`.

    The result has the sizes of ``tt_cores`` except at a closed end of a ragged chain, where the leg has size 1:
    ``sL[0]`` is 1 or ``rL[0]``, ``sR[d]`` is 1 or ``rR[d]``. The cores need not form a chain: only the two end
    cores are touched (a tangent's TT coordinates, ``(rL[i], nD[i], rR[i+1])``, are squashed the same way).

    A uniform supercore has no masks, so here a leg has the padded size and a closing vector has that
    length, with no stack or the supercore's; the supercore keeps its shape, with the contracted leg in
    slot 0 and the other slots of that end zero. Closing the real slots of a masked uniform T3 is
    :py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`.
    """
    s = match_types('tt_squash_tails',
                    tt_cores=(tt_cores, 'ragged or uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])'),
                    left_boundary=(left_boundary, "'ones' | None | (rL[0],) | stack+(rL[0],)"),
                    right_boundary=(right_boundary, "'ones' | None | (rR[d],) | stack+(rR[d],)"))
    if s['form'] == 'uniform':
        return _tt_squash_tails_uniform(tt_cores, left_boundary, right_boundary)
    return _tt_squash_tails_ragged(tt_cores, left_boundary, right_boundary)


def _tt_squash_tails_ragged(
        tt_cores:        typ.Sequence[NDArray],                          # len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (rL[0],) | stack+(rL[0],)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (rR[d],) | stack+(rR[d],)
) -> typ.Tuple[NDArray, ...]:                                            # len=d, elm_shape=stack+(sL[i], n[i], sR[i+1]); sL[0] = 1 at a closed end, else as given
    """The ragged path of :py:func:`tt_squash_tails`, after its parse."""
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
        tt_supercore:    NDArray,                                        # uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1])
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (rL[0],) | stack+(rL[0],); rL[0] the padded width
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (rR[d],) | stack+(rR[d],); rR[d] the padded width
) -> NDArray:                                                            # uniform, len=d, elm_shape=stack+(rL[i], n[i], rR[i+1]); a closed leg in slot 0
    """The uniform path of :py:func:`tt_squash_tails`, after its parse. With ``d = 1`` both ends are the one core.
    The two bond legs may have different padded widths (a frame's up store, ``(rL, n, rR)``)."""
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
        tt_cores:          typ.Sequence[NDArray],  # len=d, elm_shape=C+(r[i], n[i], r[i+1])
        new_tucker_ranks:  typ.Sequence[int],      # value=(new_n[0],...,new_n[d-1])
        new_tt_ranks:      typ.Sequence[int],      # value=(new_r[0],...,new_r[d])
) -> typ.Tuple[NDArray, ...]:                      # len=d, elm_shape=C+(new_r[i], new_n[i], new_r[i+1])
    """Increase/decrease Tucker and/or TT ranks for TT cores using zero padding/truncation.
    """
    s = match_types('tt_change_core_shapes', tt_cores=(tt_cores, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'),
                    new_tucker_ranks=(new_tucker_ranks, 'value=(new_n[0],...,new_n[d-1])'),
                    new_tt_ranks=(new_tt_ranks, 'value=(new_r[0],...,new_r[d])'))
    d, n, r, new_n, new_r = s['d'], s['n'], s['r'], s['new_n'], s['new_r']
    stack_pad = ((0, 0),) * len(s['C'])
    return tuple(linalg.pad_or_truncate(tt_cores[i], stack_pad + ((0, new_r[i] - r[i]),
                                                                  (0, new_n[i] - n[i]),
                                                                  (0, new_r[i + 1] - r[i + 1])))
                 for i in range(d))


def _tt_zipper_step(
        Z:      NDArray,                      # the carry: shape=K+C+(a, b)
        GA_GB:  typ.Tuple[NDArray, NDArray],  # core i of each chain, A then B
) -> typ.Tuple[NDArray, typ.Tuple[NDArray]]:  # the next carry, and Z
    '''One core of the sweep of :py:func:`tt_zipper_left_to_right`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((Z, GA_GB)))   # only xnp; it ignores the flag
    GA, GB = GA_GB
    Z_next = xnp.einsum('...ij,...iak,...jal->...kl', Z, GA, GB)
    return Z_next, (Z,)


# The two chains of a zipper: chain A may carry a stack K of its own in front of the stack C of chain B.
_ZIPPER_A = 'ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'
_ZIPPER_B = 'ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'
_ZIPPER_BOUNDARY = "'ones' | None | (r,) | C+(r,)"


def _one_form(
        coresA:  typ.Union[typ.Sequence[NDArray], NDArray],  # ragged or uniform
        coresB:  typ.Union[typ.Sequence[NDArray], NDArray],  # ragged or uniform
) -> typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
               typ.Union[typ.Sequence[NDArray], NDArray]]:   # the two; coresB ragged where it was the one supercore
    """The zippers are handed a tuple for ``A`` and a supercore for ``B`` on one path:
    ``t3_linalg._inner_product_frame_transpose`` called from ``ut3_linalg.py`` (``ut3_inner_product_corewise_transpose``)
    with a uniform frame. A supercore read as a tuple of its cores gives the numbers that path always had. The path
    is to be repaired in stage B5 of the matcher arc (``dev/validator/PLAN.md`` section 12); until then the zippers
    accept that one mix. The other (a supercore for ``A``, a tuple for ``B``) is left to the parse, which refuses it."""
    if not is_ndarray(coresA) and is_ndarray(coresB):
        return coresA, tuple(coresB)
    return coresA, coresB


def _zipper_end_legs(
        s:     'TypeMatch',     # the zipper's parse
        bond:  int,             # 0 or d: the end
) -> typ.Tuple[int, int]:       # the sizes of the two chains' legs at that end; on a uniform chain, the pads
    if s['form'] == 'uniform':
        return s.pads['coresA']['rA'], s.pads['coresB']['rB']
    return s['rA'][bond], s['rB'][bond]


def _tt_zipper_start(
        who:       str,                                            # the zipper, for its refusal
        name:      str,                                            # the boundary argument's name
        boundary:  typ.Union[NDArray, None, typ.Literal['ones']],  # 'ones' | None | (r,) | C+(r,)
        KC:        typ.Tuple[int, ...],                            # value=K+C: the stack of chain A
        rA:        int,                                            # chain A's leg at that end
        rB:        int,                                            # chain B's leg at that end
        like:      typ.Tuple[NDArray, NDArray],                    # the end core of each chain at that end
) -> NDArray:                                                      # shape=K+C+(rA, rB)
    """A zipper's first matrix at one end, ``a b^T``, from the boundary argument: ``'ones'`` closes each leg with
    ones of its own size; a vector closes both legs, so their sizes must be its size; ``None`` contracts the leg of
    ``A`` with the leg of ``B`` (the identity), so their sizes must agree. ``like`` gives the dtype, and numpy or
    jax. See :doc:`/boundary_legs`."""
    xnp, _, _ = get_backend(False, tree_contains_jax((like, boundary)))
    if isinstance(boundary, str):
        return xnp.ones(KC + (rA, rB), dtype=xnp.result_type(like[0].dtype, like[1].dtype))
    r = rA if boundary is None else boundary.shape[-1]
    if (rA, rB) != (r, r):
        raise ValueError(
            '%s: %s %s both legs at that end, so they need one size; coresA has a leg of %d and coresB of %d.'
            % (who, name, 'is None and contracts' if boundary is None else 'has shape %s and closes' % (boundary.shape,),
               rA, rB))
    if boundary is None:
        return xnp.broadcast_to(xnp.eye(r, dtype=like[0].dtype), KC + (r, r))
    b_Cr = boundary
    return xnp.broadcast_to(b_Cr[..., :, None] * b_Cr[..., None, :], KC + (r, r))


def tt_zipper_left_to_right(
        coresA:         typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])
        coresB:         typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])

        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (r,) | C+(r,)
        start:          typ.Optional[NDArray] = None,                            # None | shape=K+C+(rA[0], rB[0])
) -> typ.Tuple[NDArray, ...]:                                                    # len=d+1, elm_shape=K+C+(rA[i], rB[i])
    """Accumulate left-to-right the partial contractions of two TT chains sharing tensor indices.

    Returns d+1 matrices Z_i; Z_0 is the left boundary and Z_(i+1) contracts Z_i with cores A_i, B_i.
    ``left_boundary`` sets ``Z_0``: ``'ones'`` closes each chain's left leg with ones of its own size, an
    array closes both with that vector (``Z_0 = b b^T``, so both legs have its size), ``None`` contracts the leg
    between the chains (``Z_0 = I``, the sizes must agree). See :doc:`/boundary_legs`. ``start``, when given, is
    ``Z_0`` and ``left_boundary`` is not read (a uniform chain:
    :py:func:`~t3toolbox.backend.algebra.ut3_linalg.ut3_zipper_boundary`; it carries the full stack, which the
    scan keeps).

    Chain ``A`` may carry a stack ``K`` in front of the stack ``C`` of chain ``B`` (a stack of T3s against one
    frame); the matrices then carry ``K+C``, and a closing vector with the stack ``C`` is shared by ``K``.

    **Polymorphic over the representation** (the scan reuse rule): a ragged
    core tuple gives a ragged ``xscan`` and a tuple of d+1 matrices; a uniform TT *supercore*
    (``(d,)+K+C+(rA, n, rA)``) gives the uniform ``xscan`` over the leading
    mode axis -- still returned as a tuple of d+1 matrices (the caller stacks if it wants a supercore). A leg's
    size there is its padded width.
    """
    coresA, coresB = _one_form(coresA, coresB)
    s = match_types('tt_zipper_left_to_right', coresA=(coresA, _ZIPPER_A), coresB=(coresB, _ZIPPER_B),
                    left_boundary=(left_boundary, _ZIPPER_BOUNDARY),
                    start=(start, 'None | shape=K+C+(rA[0], rB[0])'))
    if start is None:
        rA0, rB0 = _zipper_end_legs(s, 0)
        start = _tt_zipper_start('tt_zipper_left_to_right', 'left_boundary', left_boundary, s['K'] + s['C'],
                                 rA0, rB0, (coresA[0], coresB[0]))
    is_uniform = s['form'] == 'uniform'
    xnp, _, xscan = get_backend(is_uniform, tree_contains_jax((coresA, coresB, start)))

    Zf, (ZZ_first,) = xscan(_tt_zipper_step, start, (coresA, coresB))
    return tuple(ZZ_first) + (Zf,)


def tt_zipper_right_to_left(
        coresA:          typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])
        coresB:          typ.Union[typ.Sequence[NDArray], NDArray],               # ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])

        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # 'ones' | None | (r,) | C+(r,)
        start:           typ.Optional[NDArray] = None,                            # None | shape=K+C+(rA[d], rB[d])
) -> typ.Tuple[NDArray, ...]:                                                     # len=d+1, elm_shape=K+C+(rA[i], rB[i])
    """As :py:func:`tt_zipper_left_to_right`, accumulating right-to-left from ``right_boundary`` (or from ``start``):
    matrix ``i`` contracts everything right of bond ``i``. Polymorphic via :py:func:`tt_reverse` (ragged core tuple
    or uniform supercore)."""
    coresA, coresB = _one_form(coresA, coresB)
    s = match_types('tt_zipper_right_to_left', coresA=(coresA, _ZIPPER_A), coresB=(coresB, _ZIPPER_B),
                    right_boundary=(right_boundary, _ZIPPER_BOUNDARY),
                    start=(start, 'None | shape=K+C+(rA[d], rB[d])'))
    if start is None:
        rAd, rBd = _zipper_end_legs(s, s['d'])
        start = _tt_zipper_start('tt_zipper_right_to_left', 'right_boundary', right_boundary, s['K'] + s['C'],
                                 rAd, rBd, (coresA[-1], coresB[-1]))
    rev = tt_zipper_left_to_right(tt_reverse(coresA), tt_reverse(coresB), start=start)
    return rev[::-1]


def _tt_zipper_tangent_step(
        Zdot:  NDArray,                                                 # the carry: shape=K+C+(a, b)
        data:  typ.Tuple[NDArray, NDArray, NDArray, NDArray, NDArray],  # the zipper matrix i, core i of each chain, and their directions
) -> typ.Tuple[NDArray, typ.Tuple[NDArray]]:                            # the next carry, and Zdot
    '''One core of :py:func:`tt_zipper_tangent_left_to_right`: the product rule of
    ``Z_(i+1) = Z_i A_i B_i`` (carry, A-direction and B-direction terms). Closure-free scan body --
    ``docs/contributor/scan_body_principles.md`` (``contract`` dispatches on its own operands).'''
    Z, A, B, Adot, Bdot = data
    Zdot_next = (contractions.contract('KCij,Ciak,Cjal->KCkl', Zdot, A, B)
                 + contractions.contract('Cij,KCiak,Cjal->KCkl', Z, Adot, B)
                 + contractions.contract('Cij,Ciak,KCjal->KCkl', Z, A, Bdot))
    return Zdot_next, (Zdot,)


# The four chains and the zippers of a tangent zipper: the directions carry a stack K in front of the stack C.
_TANGENT_A = 'ragged or uniform, len=d, elm_shape=C+(rA[i], n[i], rA[i+1])'
_TANGENT_B = 'ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'
_TANGENT_A_DOT = 'ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'
_TANGENT_B_DOT = 'ragged or uniform, len=d, elm_shape=K+C+(rB[i], n[i], rB[i+1])'
# The zipper matrices: as the zipper returns them, a sequence, whatever the chains' form; or stacked into one array.
_TANGENT_ZIPPERS = 'None | len=d+1, elm_shape=C+(rA[i], rB[i]) | uniform, len=d+1, elm_shape=C+(rA[i], rB[i])'


def _zippers_in_form(
        zippers:  typ.Optional[typ.Sequence[NDArray]],             # None, or the zipper matrices in either form
        coresA:   typ.Union[typ.Sequence[NDArray], NDArray],       # a chain in either form
) -> typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]]:      # the zippers in the form of coresA
    """The zippers as :py:func:`tt_zipper_left_to_right` returns them, a tuple, stacked into one array beside
    uniform chains: the same matrices in a looser container."""
    if zippers is None or not is_ndarray(coresA) or is_ndarray(zippers):
        return zippers
    xnp, _, _ = get_backend(True, tree_contains_jax(zippers))
    return xnp.stack(tuple(zippers), axis=0)


def tt_zipper_tangent_left_to_right(
        coresA:      typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=C+(rA[i], n[i], rA[i+1])
        coresB:      typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])
        coresA_dot:  typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])
        coresB_dot:  typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=K+C+(rB[i], n[i], rB[i+1])

        zippers:     typ.Union[typ.Sequence[NDArray], NDArray, None] = None,  # None | len=d+1, elm_shape=C+(rA[i], rB[i]) |
                                                                              #   uniform, len=d+1, elm_shape=C+(rA[i], rB[i])
) -> typ.Tuple[NDArray, ...]:                                            # len=d+1, elm_shape=K+C+(rA[i], rB[i]); the first is 0
    """The directional derivative of :py:func:`tt_zipper_left_to_right` along both chains.

    With ``Z = tt_zipper_left_to_right(A, B)`` (``Z_0`` the boundary ones, ``Z_(i+1) = Z_i A_i B_i``), this
    returns ``Zdot_i = d/ds Z_i(A + s Adot, B + s Bdot)`` at ``s = 0``: ``Zdot_0 = 0`` and, by the product
    rule, ``Zdot_(i+1) = Zdot_i A_i B_i + Z_i Adot_i B_i + Z_i A_i Bdot_i`` -- one scan, three grouped terms
    per core. It is the "exactly one core replaced" companion of a zipper that a two-hole (second
    directional derivative) sweep carries beside the one-hole environment.

    Batching: the chains and the zippers carry ``C``; the two direction chains carry the same ``K + C``
    (a stack of directions at one point), which the tangents inherit. ``zippers`` may be passed when the
    caller already holds them (a precomputed sweep: the tuple the zipper returns, or its matrices stacked);
    ``None`` computes them.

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
    s = match_types('tt_zipper_tangent_left_to_right', coresA=(coresA, _TANGENT_A), coresB=(coresB, _TANGENT_B),
                    coresA_dot=(coresA_dot, _TANGENT_A_DOT), coresB_dot=(coresB_dot, _TANGENT_B_DOT),
                    zippers=(zippers, _TANGENT_ZIPPERS))
    zippers = _zippers_in_form(zippers, coresA)
    is_uniform = s['form'] == 'uniform'
    use_jax = tree_contains_jax((coresA, coresB, coresA_dot, coresB_dot, zippers))
    xnp, _, xscan = get_backend(is_uniform, use_jax)

    if zippers is None:
        zippers = tt_zipper_left_to_right(coresA, coresB)
    d = s['d']
    zippers_in = xnp.stack(tuple(zippers[:d])) if is_uniform else tuple(zippers[:d])

    rA0, rB0 = (s.pads['coresA']['rA'], s.pads['coresB']['rB']) if is_uniform else (s['rA'][0], s['rB'][0])
    Zdot0 = xnp.zeros(s['K'] + s['C'] + (rA0, rB0))
    Zdot_f, (ZZdot_first,) = xscan(_tt_zipper_tangent_step, Zdot0,
                                   (zippers_in, coresA, coresB, coresA_dot, coresB_dot))
    return tuple(ZZdot_first) + (Zdot_f,)


def tt_zipper_tangent_right_to_left(
        coresA:      typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=C+(rA[i], n[i], rA[i+1])
        coresB:      typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])
        coresA_dot:  typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])
        coresB_dot:  typ.Union[typ.Sequence[NDArray], NDArray],          # ragged or uniform, len=d, elm_shape=K+C+(rB[i], n[i], rB[i+1])

        zippers:     typ.Union[typ.Sequence[NDArray], NDArray, None] = None,  # None | len=d+1, elm_shape=C+(rA[i], rB[i]) |
                                                                              #   uniform, len=d+1, elm_shape=C+(rA[i], rB[i])
) -> typ.Tuple[NDArray, ...]:                                            # len=d+1, elm_shape=K+C+(rA[i], rB[i]); the last is 0
    """As :py:func:`tt_zipper_tangent_left_to_right`, for :py:func:`tt_zipper_right_to_left` (``zippers``
    are that function's output). Polymorphic via :py:func:`tt_reverse`."""
    match_types('tt_zipper_tangent_right_to_left', coresA=(coresA, _TANGENT_A), coresB=(coresB, _TANGENT_B),
                coresA_dot=(coresA_dot, _TANGENT_A_DOT), coresB_dot=(coresB_dot, _TANGENT_B_DOT),
                zippers=(zippers, _TANGENT_ZIPPERS))
    zippers = _zippers_in_form(zippers, coresA)
    rev = tt_reverse
    rev_zippers = None if zippers is None else zippers[::-1]
    out = tt_zipper_tangent_left_to_right(rev(coresA), rev(coresB), rev(coresA_dot), rev(coresB_dot),
                                          zippers=rev_zippers)
    return out[::-1]
