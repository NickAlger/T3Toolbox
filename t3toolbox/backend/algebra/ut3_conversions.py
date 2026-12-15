# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Ragged <-> uniform <-> dense conversions of plain T3 data.

``t3_to_ut3``/``ut3_to_t3``/``ut3_to_dense`` -- the seam the uniform equivalence contract is
stated through: ``to_uniform -> op -> to_ragged == op_ragged`` on real parts, garbage
don't-care (``docs/uniform_equivalence_contract.md``). ``t3weights_to_ut3weights`` /
``ut3weights_to_t3weights`` are the same seam for the weighted layer, and are how every uniform
weight op is tested against its ragged twin.
"""
import numpy as np
import typing as typ

import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.t3_operations as t3_ops
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_pads_cover
import t3toolbox.backend.base.contractions as contractions

__all__ = [
    'ut3_corewise_from_t3',
    't3_to_ut3',
    'ut3_to_t3',
    'ut3_to_dense',
    't3weights_to_ut3weights',
    'ut3weights_to_t3weights',
]


def t3_to_ut3(
        x: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_cores, len=d, elm_shape=stack_shape+(ni, Ni)
            typ.Sequence[NDArray],  # tt_cores,     len=d, elm_shape=stack_shape+(ri, ni, r(i+1))
        ],
        N: int = None,              # padded mode dim   (default max(Ni)); pass to force a larger pad
        n: int = None,              # padded Tucker rank (default max(tucker_ranks))
        r: int = None,              # padded TT rank    (default max(tt_ranks))
) -> typ.Tuple[
    NDArray,                          # tucker_supercore, shape=(d,)+stack_shape+(n,N)
    NDArray,                          # tt_supercore,     shape=(d,)+stack_shape+(r,n,r)
    typ.Tuple[int, ...],              # shape = (N0,...,N(d-1)), static int tuple
    typ.Tuple[NDArray, NDArray],      # (tucker_edge_mask, tt_edge_mask), HOST bool, static
]:
    """Convert a (ragged) TuckerTensorTrain core pair to uniform supercores + shape + masks (nested .data).

    Pads each core to common sizes ``(n, N)`` / ``(r, n, r)``, stacks the ``d`` cores onto a leading
    axis, and records the real extent as prefix masks. The boundary legs are kept as they are
    (:doc:`/boundary_legs`). ``use_jax`` is inferred from the input cores for
    the SUPERCORES; the masks are always numpy (host) structure (``docs/contributor/uniform_pytree_composition.md``).
    """
    use_jax = tree_contains_jax(x)
    xnp, _, _ = get_backend(False, use_jax)

    tucker_cores, tt_cores = x
    stack_shape = tucker_cores[0].shape[:-2]
    ones_stack = np.ones(stack_shape, dtype=int)  # np: ranks are mask (host) metadata, not supercore data

    shape        = tuple(B.shape[-1] for B in tucker_cores)
    tucker_ranks = np.stack([B.shape[-2] * ones_stack for B in tucker_cores])                  # (d,)   + stack
    tt_ranks     = np.stack([G.shape[-3] * ones_stack for G in tt_cores]
                            + [tt_cores[-1].shape[-1] * ones_stack])                            # (d+1,) + stack

    d = len(shape)
    N = max(shape)                if N is None else N
    n = int(np.max(tucker_ranks)) if n is None else n
    r = int(np.max(tt_ranks))     if r is None else r
    require_pads_cover([('N', N, max(shape)), ('n', n, int(np.max(tucker_ranks))), ('r', r, int(np.max(tt_ranks)))],
                       hint=' To truncate deliberately, use TuckerTensorTrain.resize (by slicing) or t3svd.')

    padded_shape        = (N,) * d
    padded_tucker_ranks = (n,) * d
    padded_tt_ranks     = (r,) * (d + 1)

    padded_tucker_cores = t3_ops.tucker_change_core_shapes(tucker_cores, padded_shape, padded_tucker_ranks)
    padded_tt_cores     = tt_operations.tt_change_core_shapes(tt_cores, padded_tucker_ranks, padded_tt_ranks)

    tucker_supercore = xnp.stack(padded_tucker_cores)
    tt_supercore     = xnp.stack(padded_tt_cores)

    masks = ut3_masking.ut3_make_masks(tucker_ranks, tt_ranks, n, r)
    return tucker_supercore, tt_supercore, shape, masks


def ut3_to_dense(
        x:              typ.Tuple[
            NDArray,                          # tucker_supercore
            NDArray,                          # tt_supercore
            typ.Tuple[int, ...],              # shape, static int tuple
            typ.Tuple[NDArray, NDArray],      # (tucker_edge_mask, tt_edge_mask), HOST bool, static
        ],
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(k0,) or C+(k0,); k0 real slots
        right_boundary: typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(kd,) or C+(kd,); kd real slots
) -> NDArray:  # shape=stack_shape+[(k0,)]+(N0,...,N(d-1))+[(kd,)]; a bracketed leg is present when open
    """The dense tensor of a uniform Tucker tensor train, with its boundary legs closed or open as given.

    The uniform twin of :py:func:`~t3toolbox.backend.algebra.t3_conversions.t3_to_dense`. A closing vector
    has the leg's real length (the real slots of its end mask, which may have gaps); an open leg is an axis
    of that length, the real slots in order. See :doc:`/boundary_legs`.

    Jitting this functionally (no frontend): close over the host masks as constants and trace only the
    supercores. Tracing the whole ``.data`` instead would put the masks among the traced args, which the
    guard rejects (``docs/contributor/uniform_pytree_composition.md``):

    >>> import numpy as np, jax
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
    >>> np.random.seed(0)
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))).to_jax()
    >>> tk, tt, shape, masks = ux.data                          # shape ints + HOST bool masks, static
    >>> dense_from_supercores = lambda a, b: ut3_conversions.ut3_to_dense((a, b, shape, masks))
    >>> dense = jax.jit(dense_from_supercores)(tk, tt)  # RIGHT: masks closed over, supercores traced
    >>> bool(np.allclose(dense, ux.to_dense()))
    True
    >>> jax.jit(ut3_conversions.ut3_to_dense)(ux.data)  # WRONG: masks are traced args   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: uniform masks must be concrete host (numpy) arrays, ...
    """
    masked_tucker, masked_tt = ut3_masking.ut3_apply_masks(x)
    ttm = x[3][1]
    b_L = ut3_masking.ut3_boundary_vector(left_boundary, ttm[0], 'left', masked_tt)
    b_R = ut3_masking.ut3_boundary_vector(right_boundary, ttm[-1], 'right', masked_tt)
    T = t3_conversions.t3_to_dense_chain(masked_tucker, masked_tt, b_L, b_R)   # stack+[(r,)]+(N,)*d+[(r,)]
    stack_shape = masked_tucker.shape[1:-2]
    shape = x[2]                                             # static int tuple (N0,...,N(d-1))
    lead = len(stack_shape) + (1 if b_L is None else 0)                # the stack, and an open left leg
    T = T[(slice(None),) * lead + tuple(slice(0, Ni) for Ni in shape)]
    # An open leg is an axis over the padded slots: keep its real slots, in order (the mask may have gaps).
    if b_R is None:
        E_R = ut3_masking.ut3_end_slots(ttm[-1], 'right').astype(T.dtype)  # C+(kd, r)
        T = contractions.contract('CXb,Ckb->CXk', T, E_R)
    if b_L is None:
        E_L = ut3_masking.ut3_end_slots(ttm[0], 'left').astype(T.dtype)   # C+(k0, r)
        T = contractions.contract('CaX,Cka->CkX', T, E_L)
    return T


def ut3_corewise_from_t3(
        x:           typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray]],  # point, stack C
        directions:  typ.Tuple[
            typ.Sequence[NDArray],  # dB, len=d, elm_shape=S+(ni, Ni): the real Tucker ranks of x
            typ.Sequence[NDArray],  # dG, len=d, elm_shape=S+(ri, ni, r(i+1)): the real TT ranks of x
        ],
) -> typ.Tuple[NDArray, NDArray]:   # (dB_sc, dG_sc) in x's padded shapes and slots, stack S, the padding zero
    """Ragged core directions placed in the real slots of the uniform point ``x``: the supercores whose real entries,
    read through ``x``'s masks, are the given arrays. ``S`` ends with ``x``'s stack ``C``; every element of ``C`` must
    have the arrays' ranks (``x``'s real slot counts), which may sit at gaps. The inverse is :py:func:`ut3_to_t3` on
    the supercores with ``x``'s masks over ``S``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
    >>> np.random.seed(0)
    >>> x, y = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=3)
    >>> dB, dG = ut3_conversions.ut3_corewise_from_t3(ux.data, y.data)
    >>> print(dG.shape)
    (3, 3, 4, 3)
    >>> back = ut3_conversions.ut3_to_t3((dB, dG) + ux.data[2:])
    >>> print(all(np.array_equal(a, b) for a, b in zip(back[1], y.tt_cores)))
    True
    """
    tkm, ttm = x[3]
    shape = tuple(x[2])
    n, r, N = x[0].shape[-2], x[1].shape[-1], x[0].shape[-1]
    dB, dG = directions
    d = len(dB)
    C = tuple(tkm.shape[1:-1])
    S = tuple(np.shape(dB[0]))[:-2]
    if len(S) < len(C) or S[len(S) - len(C):] != C:
        raise ValueError('ut3_corewise_from_t3: the directions\' stack %s must end with the point\'s stack %s' % (S, C))
    counts_n = tkm.sum(axis=-1)                                     # (d,)+C
    counts_r = ttm.sum(axis=-1)                                     # (d+1,)+C
    want_n = np.array([np.shape(b)[-2] for b in dB]).reshape((d,) + (1,) * len(C))
    want_r = np.array([np.shape(dG[0])[-3]] + [np.shape(g)[-1] for g in dG]).reshape((d + 1,) + (1,) * len(C))
    if not (np.all(counts_n == want_n) and np.all(counts_r == want_r)
            and all(np.shape(b)[-1] == shape[i] for i, b in enumerate(dB))):
        raise ValueError('ut3_corewise_from_t3: the directions have core shapes %s; the point has real ranks %s, %s '
                         'and shape %s on every stack element' % (
                             [np.shape(g)[len(S):] for g in dG], counts_n.reshape(d, -1)[:, 0].tolist(),
                             counts_r.reshape(d + 1, -1)[:, 0].tolist(), shape))
    pB, pG, _, _ = t3_to_ut3((tuple(dB), tuple(dG)), N=N, n=n, r=r)   # real entries in the prefix slots, stack S
    xnp, _, _ = get_backend(True, tree_contains_jax((pB, pG)))
    n_K = len(S) - len(C)
    over = lambda m: np.broadcast_to(m.reshape(m.shape[:1] + (1,) * n_K + m.shape[1:]), m.shape[:1] + S + m.shape[-1:])
    mk, ml, mr = over(tkm), over(ttm[:-1]), over(ttm[1:])
    source = lambda m: np.where(m, np.cumsum(m, axis=-1) - 1, 0)   # target slot -> its prefix slot (junk where padded)
    expand = lambda idx, axis, ndim: np.expand_dims(idx, tuple(a for a in range(-ndim, 0) if a != axis))
    B = xnp.take_along_axis(pB, expand(source(mk), -2, 2), axis=-2)
    G = xnp.take_along_axis(pG, expand(source(ml), -3, 3), axis=-3)
    G = xnp.take_along_axis(G, expand(source(mk), -2, 3), axis=-2)
    G = xnp.take_along_axis(G, expand(source(mr), -1, 3), axis=-1)
    real_B = mk[..., :, None]
    real_G = ml[..., :, None, None] & mk[..., None, :, None] & mr[..., None, None, :]
    zero = lambda a: xnp.zeros((), dtype=a.dtype)
    return xnp.where(real_B, B, zero(B)), xnp.where(real_G, G, zero(G))


def ut3_to_t3(
        x: typ.Tuple[
            NDArray,                          # tucker_supercore
            NDArray,                          # tt_supercore
            typ.Tuple[int, ...],              # shape, static int tuple
            typ.Tuple[NDArray, NDArray],      # (tucker_edge_mask, tt_edge_mask)
        ],
) -> typ.Union[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (tucker_cores, tt_cores), if unstacked
    typ.Tuple,                                                     # else a nested tree (shape stack_shape) of those
]:
    """Convert uniform supercores + masks back to ragged TuckerTensorTrain core pairs.

    Unstacked: returns one ``(tucker_cores, tt_cores)``. Stacked: returns a nested tuple (shaped like
    ``stack_shape``) of such pairs -- a *tree*, since a varying-rank stack has no single stacked
    ``TuckerTensorTrain`` (``docs/uniform_ranks_and_varieties.md``). The real sub-blocks are selected *through
    the rank masks* (boolean indexing, ascending order) rather than by slicing a prefix, since an edge mask
    may be gappy after ``+``/``x`` (``docs/uniform_masks_vs_ranks.md``).
    """
    tucker_supercore, tt_supercore, shape, (tucker_masks, tt_masks) = x
    require_concrete_masks(tucker_masks, tt_masks)  # host masks: the boolean index must be concrete

    stack_shape = tucker_supercore.shape[1:-2]

    if not stack_shape:  # unstacked -> one ragged T3
        # Index each rank axis straight with its boolean mask: it selects the real slots in ascending
        # order, which is what a gappy mask needs (a rank mask may scatter after +/x, so a prefix slice
        # would be wrong). The physical `shape` IS a contiguous prefix, so it slices [:Ni].
        tk_m = list(tucker_masks)
        tt_m = list(tt_masks)

        tucker_cores = tuple(
            B[m][:, :Ni]
            for m, Ni, B in zip(tk_m, shape, list(tucker_supercore))
        )
        tt_cores = tuple(
            G[ml][:, ma][:, :, mr]
            for ml, ma, mr, G in zip(tt_m[:-1], tk_m, tt_m[1:], list(tt_supercore))
        )
        return tucker_cores, tt_cores

    all_t3s = []
    for ii in range(tucker_supercore.shape[1]):
        xi = (
            tucker_supercore[:, ii],
            tt_supercore[:, ii],
            shape,
            (tucker_masks[:, ii], tt_masks[:, ii]),
        )
        all_t3s.append(ut3_to_t3(xi))
    return tuple(all_t3s)


def t3weights_to_ut3weights(
        weights: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_weights, len=d,   elm_shape=stack_shape+(ni,)
            typ.Sequence[NDArray],  # tt_weights,     len=d+1, elm_shape=stack_shape+(ri,)
        ],
        n: int = None,              # padded Tucker rank (default max(tucker rank)); pass to force a larger pad
        r: int = None,              # padded TT rank     (default max(tt rank))
) -> typ.Tuple[
    NDArray,                      # tucker_weight_supercore, shape=(d,)  +stack_shape+(n,)
    NDArray,                      # tt_weight_supercore,     shape=(d+1,)+stack_shape+(r,)
    typ.Tuple[NDArray, NDArray],  # (tucker_edge_mask, tt_edge_mask), HOST bool, static
]:
    """Pack a ragged ``T3Weights`` core pair into uniform weight supercores + masks (the ``.data`` layout).

    The weight twin of :py:func:`t3_to_ut3`, and much simpler: a weight is one vector per edge, so there
    is nothing to pad but the last axis and no physical ``shape`` at all (weights live only on internal
    edges). Each vector is zero-padded to the common width and the real extent recorded as a prefix mask.

    The **zero** pad matters and is not a free choice: masking downstream works by multiplication, so the
    fill must stay finite (``docs/uniform_equivalence_contract.md``), and zero is the layer's canonical
    clean padding. It is emphatically *not* an identity for weighting -- absorbing a zero-padded weight
    zeroes the padding of the object it weights, which is exactly right (that padding is don't-care), but
    it is why ``ut3_reciprocal_weights`` cannot naively divide (``1/0 = inf``).

    Pass ``n``/``r`` to match the padding of the object these weights will pair with; the defaults pad
    tightly to the weights' own max rank. ``use_jax`` is inferred for the SUPERCORES; the masks are always
    numpy (host) structure.
    """
    use_jax = tree_contains_jax(weights)
    xnp, _, _ = get_backend(False, use_jax)

    tucker_weights, tt_weights = weights
    d = len(tucker_weights)
    stack_shape = tucker_weights[0].shape[:-1]
    ones_stack = np.ones(stack_shape, dtype=int)  # np: ranks are (host) structure, not supercore data

    tucker_ranks = np.stack([w.shape[-1] * ones_stack for w in tucker_weights])  # (d,)   + stack
    tt_ranks     = np.stack([w.shape[-1] * ones_stack for w in tt_weights])      # (d+1,) + stack

    n = int(np.max(tucker_ranks)) if n is None else n
    r = int(np.max(tt_ranks))     if r is None else r
    require_pads_cover([('n', n, int(np.max(tucker_ranks))), ('r', r, int(np.max(tt_ranks)))])

    def pad_to(ws, width):
        out = []
        for w in ws:
            pad = ((0, 0),) * len(stack_shape) + ((0, width - w.shape[-1]),)
            out.append(xnp.pad(w, pad))
        return xnp.stack(out)

    tucker_weight_supercore = pad_to(tucker_weights, n)
    tt_weight_supercore     = pad_to(tt_weights, r)

    # prefix_mask, not the masking layer: weighting and masking each call the shared primitive.
    masks = (prefix_mask(tucker_ranks, n), prefix_mask(tt_ranks, r))
    return tucker_weight_supercore, tt_weight_supercore, masks


def ut3weights_to_t3weights(
        weights: typ.Tuple[
            NDArray,                      # tucker_weight_supercore, (d,)  +stack_shape+(n,)
            NDArray,                      # tt_weight_supercore,     (d+1,)+stack_shape+(r,)
            typ.Tuple[NDArray, NDArray],  # (tucker_edge_mask, tt_edge_mask)
        ],
) -> typ.Union[
    typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]],  # (tucker_weights, tt_weights), if unstacked
    typ.Tuple,                                                     # else a nested tree (shaped stack_shape)
]:
    """Convert uniform weight supercores + masks back to ragged ``T3Weights`` core pairs.

    The weight twin of :py:func:`ut3_to_t3`. Two things to know: an edge mask may be **gappy** after
    concat/Kronecker (``docs/uniform_masks_vs_ranks.md``), so the real slots are selected *through the
    mask* rather than by slicing a prefix -- boolean indexing does exactly that, in ascending order; and a
    **stacked** weight returns a *tree* of ragged weights rather than one stacked weight, since a
    varying-rank stack has no single ragged representation (``docs/uniform_ranks_and_varieties.md``).
    """
    tucker_weight_supercore, tt_weight_supercore, (tucker_mask, tt_mask) = weights
    require_concrete_masks(tucker_mask, tt_mask)  # host masks: the boolean index must be concrete

    stack_shape = tucker_weight_supercore.shape[1:-1]

    if not stack_shape:  # unstacked -> one ragged weight pair
        # Index straight with the boolean mask: it selects the real slots in ascending order, which is
        # what a gappy mask needs and what the ragged twin's ordering expects. (numpy and jax both accept
        # a CONCRETE host bool index -- and the masks always are, by construction.)
        tucker_out = tuple(w[m] for m, w in zip(list(tucker_mask), list(tucker_weight_supercore)))
        tt_out = tuple(w[m] for m, w in zip(list(tt_mask), list(tt_weight_supercore)))
        return tucker_out, tt_out

    return tuple(
        ut3weights_to_t3weights((
            tucker_weight_supercore[:, ii],
            tt_weight_supercore[:, ii],
            (tucker_mask[:, ii], tt_mask[:, ii]),
        ))
        for ii in range(tucker_weight_supercore.shape[1])
    )
