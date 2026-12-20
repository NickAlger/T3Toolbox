# The R7 sketch: the unshared uniform T3-SVD written once, pad-safe always, as close to the ragged loop as scan allows.
import numpy as np
import typing as typ
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.algebra.ut3_svd import _cap_ranks
from t3toolbox.backend.base.common import *


def _kron_mask(a, b):  # (..., p), (..., q) -> (..., p*q): the real slots of a flattened pair of edges
    k = a[..., :, None] & b[..., None, :]
    return k.reshape(k.shape[:-2] + (-1,))


def _t3svd_step(Y_Cxa, x):
    '''One mode of the T3-SVD sweep: push the bond remainder in, truncate the Tucker edge, truncate the TT bond.'''
    B_Cio, G_Caib, row1, col1, keep_n, row2, col2, keep_r = x
    xnp = get_backend(True, tree_contains_jax((Y_Cxa, B_Cio, G_Caib)))[0]
    C, r, n = G_Caib.shape[:-3], G_Caib.shape[-1], G_Caib.shape[-2]

    G_Cxib = contractions.contract('Cxa,Caib->Cxib', Y_Cxa, G_Caib)
    # Tucker edge: SVD of the up-matricization (x b, i); keep the first nS triplets
    U, s_tk, Vt = linalg.pad_safe_svd(G_Cxib.swapaxes(-2, -1).reshape(C + (r * r, n)), row1, col1)
    k = n - s_tk.shape[-1]                                            # pad to width n: fixed shapes under scan
    U, s_tk, Vt = (xnp.pad(U, [(0, 0)] * (U.ndim - 1) + [(0, k)]), xnp.pad(s_tk, [(0, 0)] * (s_tk.ndim - 1) + [(0, k)]),
                   xnp.pad(Vt, [(0, 0)] * (Vt.ndim - 2) + [(0, k), (0, 0)]))
    s_tk = s_tk * keep_n                                              # the Tucker truncation
    B_Cuo = contractions.contract('Cui,Cio->Cuo', Vt, B_Cio)
    G_Cxub = (U * s_tk[..., None, :]).reshape(C + (r, r, n)).swapaxes(-1, -2)
    # TT bond: SVD of the left unfolding (x u, b); keep the first r_out triplets
    U, s_tt, Vt = linalg.pad_safe_svd(G_Cxub.reshape(C + (r * n, r)), row2, col2)
    s_tt = s_tt * keep_r                                              # the TT truncation
    return s_tt[..., :, None] * Vt, (B_Cuo, U.reshape(C + (r, n, r)), s_tk, s_tt)


def ut3svd_sketch(data, max_tucker_ranks=None, max_tt_ranks=None, assume_orthogonal=False):
    B, G = ut3_masking.ut3_apply_masks(data)                         # zero padding in: pad_safe_svd's precondition
    shape, (tkm, ttm) = data[2], data[3]
    xnp, _, xscan = get_backend(True, tree_contains_jax((B, G)))
    d, C = B.shape[0], B.shape[1:-2]
    n, N, r = B.shape[-2], B.shape[-1], G.shape[-1]
    G = tt_operations.tt_squash_tails(G)

    # host: the sweep's ranks, step by step (ranks.compute_raw_sweep_ranks, unrolled for the per-step masks)
    cap_n = _cap_ranks(tkm.sum(axis=-1), max_tucker_ranks, d)
    cap_r = _cap_ranks(ttm.sum(axis=-1), max_tt_ranks, d + 1)
    one = np.ones(C, dtype=int)
    bond_in = np.stack([one] + list(ttm.sum(axis=-1)[1:-1]) + [one])   # squashed tails
    n0 = np.minimum(tkm.sum(axis=-1), np.asarray(shape).reshape((d,) + (1,) * len(C)))   # after down-orth
    rr = bond_in.copy()
    for i in range(d - 1, 0, -1):                                     # after right-orth
        rr[i] = np.minimum(rr[i], n0[i] * rr[i + 1])
    n_out, r_out = [], [rr[0]]
    for i in range(d):                                                # the L->R sweep, each edge capped
        n_out.append(np.minimum(np.minimum(n0[i], r_out[i] * rr[i + 1]), cap_n[i]))
        r_out.append(np.minimum(np.minimum(r_out[i] * n_out[i], rr[i + 1]), cap_r[i + 1]))
    n_out, r_out = np.stack(n_out), np.stack(r_out)
    P = prefix_mask
    steps = (_kron_mask(P(r_out[:-1], r), P(rr[1:], r)), P(n0, n), P(n_out, n),         # Tucker SVD: rows, cols, keep
             _kron_mask(P(r_out[:-1], r), P(n_out, n)), P(rr[1:], r), P(r_out[1:], r))  # TT SVD:     rows, cols, keep

    if not assume_orthogonal:                                         # right-orthogonalize, pad-safe
        B, G = ut3_orthogonalization.down_orthogonalize_tucker_supercores(
            B, G, row_mask=P(np.asarray(shape).reshape((d,) + (1,) * len(C)), N), col_mask=tkm)
        G = orth.tt_right_orthogonalize(G, pad_masks=ut3_orthogonalization._tt_left_sweep_pad_masks(
            P(bond_in, r)[::-1], P(n0, G.shape[-2])[::-1], rr[::-1]))
        k = n - B.shape[-2]                                           # pad back to width n
        B = xnp.pad(B, [(0, 0)] * (B.ndim - 2) + [(0, k), (0, 0)])
        G = xnp.pad(G, [(0, 0)] * (G.ndim - 2) + [(0, k), (0, 0)])

    _, s0, _ = xnp.linalg.svd(G[0].reshape(C + (r, n * r)), full_matrices=False)   # the first bond's spectrum
    Y0 = xnp.broadcast_to(xnp.eye(r), C + (r, r))
    Yf, (B, G, s_tk, s_tt) = xscan(_t3svd_step, Y0, (B, G) + steps)
    G = xnp.concatenate([G[:-1], contractions.contract('Caib,Cbc->Caic', G[-1], Yf)[None]], axis=0)

    n2, r2 = int(np.max(n_out)), int(np.max(r_out))
    s_tt = xnp.concatenate([xnp.pad(s0, [(0, 0)] * (s0.ndim - 1) + [(0, r - s0.shape[-1])])[None], s_tt], axis=0)
    return ((B[..., :n2, :], G[..., :r2, :n2, :r2], shape, (P(n_out, n2), P(r_out, r2))),
            s_tk[..., :n2], s_tt[..., :r2])
