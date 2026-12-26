"""PROTOTYPE: the functions of uniform T3s that take masks. Stack shape C = () only.

Each takes (u, m) with m numpy or traced, reads nothing of u outside m, returns zeros outside the output masks, and
keeps widths that depend only on the input widths. from_t3 and to_t3 are host only.
"""
import numpy as np
import jax
import jax.numpy as jnp

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.tt_orthogonalization as tt_orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orth
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_svd as ut3_svd

from uniform import UniformT3, Masks

def _prefix(counts, width):
    return jnp.arange(width) < counts[..., None]


def _pairs(a, b):
    """The mask of a product index: a[..., i] & b[..., j], flattened."""
    return (a[..., :, None] & b[..., None, :]).reshape(a.shape[:-1] + (a.shape[-1] * b.shape[-1],))


def _pad(a, axis, width):
    """Zeros appended to one axis, up to `width`."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, width - a.shape[axis])
    return jnp.pad(a, pad)


def _masked_arrays(u, m):
    um = u.masked(m)
    return (jnp.asarray(um.tucker_supercore), jnp.asarray(um.tt_supercore),
            jnp.asarray(m.tucker_edge_mask), jnp.asarray(m.tt_edge_mask))


# --------------------------------------------------------------------------------------- change of form

def from_t3(x, n, r):
    """A ragged T3 padded to widths (max N_i, n, r), and its masks. Host."""
    tk, tt, shape, (tkm, ttm) = ut3_conversions.t3_to_ut3(x.data, n=n, r=r)
    return UniformT3(tk, tt), Masks(shape, tkm, ttm)


def to_t3(u, m):
    """The ragged T3 of the marked slots, ascending. Host, concrete masks."""
    data = (np.asarray(u.tucker_supercore), np.asarray(u.tt_supercore), m.shape,
            (np.asarray(m.tucker_edge_mask), np.asarray(m.tt_edge_mask)))
    return t3.TuckerTensorTrain(*ut3_conversions.ut3_to_t3(data))


def to_dense(u, m, left_boundary='ones', right_boundary='ones'):
    """The dense tensor cut to m.shape; an open leg stays r wide."""
    um = u.masked(m)

    def close(b, end):
        if isinstance(b, str):
            return end.astype(um.tt_supercore.dtype) if b == 'ones' else b
        return b * end

    return um.to_dense(close(left_boundary, m.left_end()), close(right_boundary, m.right_end()), m.shape)


# --------------------------------------------------------------------------------------- orthogonalization

def down_orthogonalize(u, m):
    """Orthonormal Tucker cores on the marked slots."""
    tk, tt, tkm, ttm = _masked_arrays(u, m)
    shape = jnp.asarray(m.shape)
    new_ranks = jnp.minimum(tkm.sum(axis=-1), shape)
    new_tk, new_tt = ut3_orth.down_orthogonalize_tucker_supercores(
        tk, tt, row_mask=_prefix(shape, u.N), col_mask=tkm, out_mask=_prefix(new_ranks, min(u.n, u.N)))
    new = UniformT3(_pad(new_tk, -2, u.n), _pad(new_tt, -2, u.n))
    return new, Masks(m.shape, _prefix(new_ranks, u.n), ttm)


def up_orthogonalize(u, m):
    """TT cores orthonormal as outer factors, the weight moved down into the Tucker cores."""
    tk, tt, tkm, ttm = _masked_arrays(u, m)
    tt_ranks = ttm.sum(axis=-1)
    new_ranks = jnp.minimum(tkm.sum(axis=-1), tt_ranks[:-1] * tt_ranks[1:])
    new_tk, new_tt = ut3_orth.up_orthogonalize_tt_supercores(
        tk, tt, row_mask=_pairs(ttm[:-1], ttm[1:]), col_mask=tkm, out_mask=_prefix(new_ranks, min(u.r * u.r, u.n)))
    new = UniformT3(_pad(new_tk, -2, u.n), _pad(new_tt, -2, u.n))
    return new, Masks(m.shape, _prefix(new_ranks, u.n), ttm)


def left_orthogonalize(u, m):
    """TT cores 0..d-2 left-orthogonal on the marked slots."""
    tk, tt, tkm, ttm = _masked_arrays(u, m)
    tt_ranks, tucker_ranks = ttm.sum(axis=-1), tkm.sum(axis=-1)

    def recurrence(q, x):                                  # q[i+1] = min(q[i] n[i], r[i+1])
        n_i, r_next = x
        q_next = jnp.minimum(q * n_i, r_next)
        return q_next, q_next

    _, q = jax.lax.scan(recurrence, tt_ranks[0], (tucker_ranks[:-1], tt_ranks[1:-1]))
    interior = _prefix(q, u.r)
    left = jnp.concatenate([ttm[:1], interior])            # step 0 reads the leg's own mask
    new_tt = tt_orth.tt_left_orthogonalize(tt, pad_masks=(_pairs(left[:u.d - 1], tkm[:-1]), ttm[1:-1], interior))
    new_ttm = jnp.concatenate([ttm[:1], interior, ttm[-1:]])
    return UniformT3(tk, new_tt), Masks(m.shape, tkm, new_ttm)


def right_orthogonalize(u, m):
    """TT cores 1..d-1 right-orthogonal on the marked slots: the left sweep of the reversed chain."""
    u2, m2 = left_orthogonalize(u.reverse(), m.reverse())
    return u2.reverse(), m2.reverse()


# --------------------------------------------------------------------------------------- T3-SVD

def t3svd(u, m, max_tucker_ranks, max_tt_ranks):
    """Truncated T3-SVD at the input widths. -> (u2, m2, ss_tucker (d, n), ss_tt (d+1, r)).
    The legs are never capped, and their slots stay where they are."""
    d, n, r = u.d, u.n, u.r
    tk, tt, tkm, ttm = _masked_arrays(u, m)
    u1, m1 = UniformT3(tk, tt), Masks(m.shape, tkm, ttm)
    r_in = m1.tt_ranks()
    cap_n = jnp.minimum(m1.tucker_ranks(), jnp.maximum(jnp.asarray(max_tucker_ranks), 0))
    cap_r = jnp.minimum(r_in, jnp.maximum(jnp.asarray(max_tt_ranks), 0))
    cap_r = cap_r.at[0].set(r_in[0]).at[d].set(r_in[d])            # the legs are never capped

    u1, m1 = right_orthogonalize(*down_orthogonalize(u1, m1))
    tk, tt = u1.tucker_supercore, u1.tt_supercore
    n0, rr = m1.tucker_ranks(), m1.tt_ranks()

    # the masks of each step of the left-to-right pass, and the ranks it gives
    rin, new_n, new_r, step_masks = rr[0], [], [rr[0]], []
    for i in range(d):
        lm = ttm[0] if i == 0 else _prefix(rin, r)                  # a leg keeps its slots, gaps and all
        rm = ttm[d] if i == d - 1 else _prefix(rr[i + 1], r)
        nS = jnp.minimum(jnp.minimum(n0[i], rin * rr[i + 1]), cap_n[i])
        step_masks.append((_pairs(lm, rm), _prefix(n0[i], n), _pairs(lm, _prefix(nS, n)), rm))
        rin = jnp.minimum(jnp.minimum(rin * nS, rr[i + 1]), cap_r[i + 1])
        new_n.append(nS)
        new_r.append(rin)
    new_n = jnp.stack(new_n)
    new_r = jnp.stack(new_r).at[d].set(r_in[d])
    step_masks = tuple(jnp.stack(column) for column in zip(*step_masks))

    ss_tt0 = jnp.linalg.svd(tt[0].reshape((r, n * r)), compute_uv=False)   # r of them
    frame_masks, tt_masks = _prefix(new_n, n), _prefix(new_r, r)   # the ranks, not the caps: else the step keeps
                                                                  # completion columns beyond the ranks
    Yf, (B, G, ss_tucker, ss_tt) = jax.lax.scan(
        ut3_svd._ut3svd_step_pad_safe, jnp.eye(r, dtype=tt.dtype),
        (tk, tt, frame_masks, tt_masks[1:]) + step_masks)
    G = jnp.concatenate([G[:-1], jnp.einsum('iaj,jk->iak', G[-1], Yf)[None]])
    ss_tt = jnp.concatenate([(ss_tt0 * tt_masks[0])[None], ss_tt])

    new_ttm = jnp.concatenate([ttm[:1], _prefix(new_r[1:-1], r), ttm[-1:]])
    return UniformT3(B, G), Masks(m.shape, frame_masks, new_ttm), ss_tucker, ss_tt
