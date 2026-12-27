"""PROTOTYPE: the tangent layer over the unbundled uniform T3 (../STATEMENT.md). Stack shapes C = () and K = () only.

A UniformFrame is four arrays, a FrameMasks is passed beside it. Coordinates and centers are bare pairs (V, H).
The boundary legs may be wide and gappy; no function here moves their slots. d >= 2.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import jax
import jax.numpy as jnp

import t3toolbox.backend.algebra.tt_orthogonalization as tt_orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orth
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.linalg as linalg

from uniform import UniformT3, Masks
from functions import t3svd, _prefix, _pairs


@dataclass(frozen=True)
class UniformFrame:
    """The four stores of a frame."""
    down:  object   # D (d, nD, N)
    up:    object   # U (d, rL, nU, rR)
    left:  object   # L (d, rL, nD, rL)
    right: object   # R (d, rR, nD, rR)

    def masked(self, fm):
        """Zeros outside the marked slots."""
        mode = np.arange(self.down.shape[-1]) < np.asarray(fm.shape)[:, None]
        lm, rm = fm.left, fm.right
        return UniformFrame(
            jnp.einsum('dxN,dx,dN->dxN', self.down, fm.down, mode),
            jnp.einsum('daxb,da,dx,db->daxb', self.up, lm[:-1], fm.up, rm[1:]),
            jnp.einsum('daxb,da,dx,db->daxb', self.left, lm[:-1], fm.down, lm[1:]),
            jnp.einsum('daxb,da,dx,db->daxb', self.right, rm[:-1], fm.down, rm[1:]))


@dataclass(frozen=True)
class FrameMasks:
    """The slots in use on a frame's edges. `shape` is static; the four masks may be traced."""
    shape: Tuple[int, ...]
    down:  object   # (d, nD)
    up:    object   # (d, nU)
    left:  object   # (d+1, r)
    right: object   # (d+1, r)

    def masked(self, coordinates):
        """Coordinates or centers (V, H) with zeros outside the marked slots."""
        V, H = coordinates
        mode = np.arange(V.shape[-1]) < np.asarray(self.shape)[:, None]
        return (jnp.einsum('dxN,dx,dN->dxN', V, self.up, mode),
                jnp.einsum('daxb,da,dx,db->daxb', H, self.left[:-1], self.down, self.right[1:]))


jax.tree_util.register_dataclass(UniformFrame, data_fields=['down', 'up', 'left', 'right'], meta_fields=[])
jax.tree_util.register_dataclass(FrameMasks, data_fields=['down', 'up', 'left', 'right'], meta_fields=['shape'])


# --------------------------------------------------------------------------------------- orthogonal representations

def frame_ranks(shape, tucker_ranks, tt_ranks):
    """compute_orthogonal_representation_ranks in jax.numpy: (down (d,), up (d,), left (d+1,), right (d+1,))."""
    d = len(shape)
    down = jnp.minimum(tucker_ranks, jnp.asarray(shape))
    left = [tt_ranks[0]]
    for i in range(d - 1):
        left.append(jnp.minimum(left[i] * down[i], tt_ranks[i + 1]))
    left.append(jnp.minimum(left[d - 1] * down[d - 1], tt_ranks[d]))
    right = list(left)
    right[d] = tt_ranks[d]
    for i in range(d - 1, 0, -1):
        right[i] = jnp.minimum(left[i], down[i] * right[i + 1])
    right[0] = jnp.minimum(left[0], down[0] * right[1])
    left, right = jnp.stack(left), jnp.stack(right)
    up = jnp.minimum(down, left[:-1] * right[1:])
    return down, up, left, right


def _sweep_pad_masks(bond_masks, mid_masks, new_ranks):
    """_tt_left_sweep_pad_masks in jax.numpy: (rows, cols, outs) of the d-1 steps."""
    d, r = mid_masks.shape[0], bond_masks.shape[-1]
    running = jnp.concatenate([bond_masks[:1], _prefix(new_ranks[1:d - 1], r)])
    return _pairs(running, mid_masks[:-1]), bond_masks[1:d], _prefix(new_ranks[1:d], r)


def _first(mask):
    """The first marked slot, one-hot."""
    return mask & (jnp.cumsum(mask) == 1)


def _end_core(X, rows, cols, out):
    """fv_conversions._end_core with traced masks: the left-orthonormal factor of the last remainder (a, n, b)."""
    a, n, b = X.shape
    pair = rows[:, None] & cols[None, :]
    M = X.reshape((a * n, b)) * pair
    m = M.sum(axis=-1)                                                  # the one marked column, if the leg has one
    big = jnp.max(jnp.abs(m))
    m = m / jnp.where(big > 0, big, 1.0)
    norm = jnp.linalg.norm(m)
    m = jnp.where(norm > 0, m / jnp.where(norm > 0, norm, 1.0), _first(rows))
    normalized = m[:, None] * _first(out)[None, :]
    U, _, _ = linalg.pad_safe_svd(M, rows, cols)
    U = jnp.pad(U, ((0, 0), (0, b - U.shape[-1])))
    return jnp.where(cols.sum() == 1, normalized, U * out).reshape((a, n, b))


def frame_at(u, m):
    """The orthogonal representations of the T3 (u, m): (frame, centers (V, H), frame masks)."""
    um = u.masked(m)
    tk, tt = jnp.asarray(um.tucker_supercore), jnp.asarray(um.tt_supercore)
    tkm, ttm = jnp.asarray(m.tucker_edge_mask), jnp.asarray(m.tt_edge_mask)
    N, n, r = u.N, u.n, u.r
    nD, nU, _, _ = ufv_masking.ufv_frame_widths(N, n, r)
    shape = jnp.asarray(m.shape)
    down, up, left, right = frame_ranks(m.shape, tkm.sum(axis=-1), ttm.sum(axis=-1))

    interior = lambda q: jnp.concatenate([ttm[:1], _prefix(q[1:-1], r), ttm[-1:]])
    left_masks, right_masks = interior(left), interior(right)           # the chains before their end steps
    D_mask = _prefix(down, nD)

    D, tt_d = ut3_orth.down_orthogonalize_tucker_supercores(
        tk, tt, row_mask=_prefix(shape, N), col_mask=tkm, out_mask=D_mask)
    L = tt_orth.tt_left_orthogonalize(tt_d, pad_masks=_sweep_pad_masks(ttm, D_mask, left))
    R, H = tt_orth.tt_right_orthogonalize(
        L, return_coordinate_cores=True,
        pad_masks=_sweep_pad_masks(left_masks[::-1], D_mask[::-1], right[::-1]))
    V, U = ut3_orth.up_orthogonalize_tt_supercores(
        D, H, row_mask=_pairs(left_masks[:-1], right_masks[1:]), col_mask=D_mask, out_mask=_prefix(up, nU))

    last_left = _end_core(H[-1], _pairs(left_masks[-2], D_mask[-1]), ttm[-1], _prefix(left[-1], r))
    flip = lambda G: G.swapaxes(-3, -1)
    first_right = flip(_end_core(flip(H[0]), _pairs(right_masks[1], D_mask[0]), ttm[0], _prefix(right[0], r)))
    L = jnp.concatenate([L[:-1], last_left[None]])
    R = jnp.concatenate([first_right[None], R[1:]])

    fm = FrameMasks(
        m.shape, D_mask, _prefix(up, nU),
        jnp.concatenate([ttm[:1], _prefix(left[1:], r)]),
        jnp.concatenate([_prefix(right[:-1], r), ttm[-1:]]))
    return UniformFrame(D, U, L, R), (V, H), fm


# --------------------------------------------------------------------------------------- the T3 of a tangent

def _full_frame_data(frame):
    """The frame as today's backend tuple with every slot in use: constants."""
    d, nD, N = frame.down.shape
    nU, r = frame.up.shape[-2], frame.up.shape[-1]
    ones = lambda rows, width: np.ones((rows, width), bool)
    return (frame.down, frame.up, frame.left, frame.right, (N,) * d,
            (ones(d, nD), ones(d, nU), ones(d + 1, r), ones(d + 1, r)))


def tangent_chain(frame, centers, coordinates):
    """The point shifted by the tangent, as the two-block chain at every site, the ends included:

        Tucker core [D; V],   TT core  [[L, H], [0, R]] at the slots of D,  [[0, U], [0, 0]] at those of V,

    with Hc[d-1] added to the last H. Widths (nD+nU, 2r). Its legs are two blocks wide: it is closed with
    (a, 0) on the left (the first block, L's leg) and (0, b) on the right (the second block, R's leg)."""
    V, H = coordinates
    H = H.at[-1].add(centers[1][-1])
    D, U, L, R = frame.down, frame.up, frame.left, frame.right
    d, rL, nD, rR = H.shape
    nU = U.shape[-2]
    zero = lambda a, n, b: jnp.zeros((d, a, n, b), H.dtype)
    at_D = jnp.concatenate([jnp.concatenate([L, H], axis=3),
                            jnp.concatenate([zero(rR, nD, rL), R], axis=3)], axis=1)
    at_V = jnp.concatenate([jnp.concatenate([zero(rL, nU, rL), U], axis=3), zero(rR, nU, rL + rR)], axis=1)
    return UniformT3(jnp.concatenate([D, V], axis=1), jnp.concatenate([at_D, at_V], axis=2))


def tangent_chain_masks(fm):
    """The masks of tangent_chain's result: [left basis | right basis] on every bond, the two legs included. Both
    blocks of a leg are in use (the second block of the left leg holds R[0], the first of the right leg L[d-1]),
    so the chain cuts and joins like any other. Which tensor it is depends on how it is closed: tangent_closing."""
    return Masks(fm.shape, jnp.concatenate([fm.down, fm.up], axis=-1), jnp.concatenate([fm.left, fm.right], axis=-1))


def tangent_closing(fm, a=None, b=None):
    """The environment in which tangent_chain's result is the point shifted by the tangent: (a, 0) on the left
    and (0, b) on the right, for closing vectors a, b of the point (default: ones on the marked slots of its legs).
    The default environment of a chain, ones, is NOT this one: a tangent chain has no default closing."""
    a = fm.left[0].astype(float) if a is None else a
    b = fm.right[-1].astype(float) if b is None else b
    return jnp.concatenate([a, jnp.zeros(fm.right.shape[-1])]), jnp.concatenate([jnp.zeros(fm.left.shape[-1]), b])


def _shifted_tensor_masks(fm):
    """tangent_chain_masks with each leg restricted to the block the shifted tensor uses: the first on the left,
    the second on the right. Masking with these and closing with ones is closing with tangent_closing(fm)."""
    none = jnp.zeros((1, fm.left.shape[-1]), bool)
    first = jnp.concatenate([fm.left[:1], none], axis=-1)
    inner_bonds = jnp.concatenate([fm.left[1:-1], fm.right[1:-1]], axis=-1)
    last = jnp.concatenate([none, fm.right[-1:]], axis=-1)
    return Masks(fm.shape, jnp.concatenate([fm.down, fm.up], axis=-1), jnp.concatenate([first, inner_bonds, last]))


def retract(frame, centers, coordinates, fm, n, r):
    """x + v truncated by the T3-SVD to the frame's ranks, cut to the widths (n, r): (u, m).

    The legs are axes of the truncation. The result's left leg is the first block of the chain's left leg and
    its right leg the second block of the chain's right leg, so its end masks are the point's."""
    chain = tangent_chain(frame.masked(fm), fm.masked(centers), fm.masked(coordinates))
    tt_caps = jnp.concatenate([fm.left[:-1].sum(axis=-1), fm.right[-1:].sum(axis=-1)])
    u, m, _, _ = t3svd(chain, _shifted_tensor_masks(fm), fm.down.sum(axis=-1), tt_caps)   # the legs restricted to their blocks
    right_leg = slice(fm.left.shape[-1], fm.left.shape[-1] + r)
    tt, ttm = u.tt_supercore, m.tt_edge_mask
    G = tt[:, :r, :n, :r].at[-1].set(tt[-1, :r, :n, right_leg])
    Gm = ttm[:, :r].at[-1].set(ttm[-1, right_leg])
    return UniformT3(u.tucker_supercore[:, :n], G), Masks(m.shape, m.tucker_edge_mask[:, :n], Gm)


# --------------------------------------------------------------------------------------- gradient and metric

def riemannian_gradient(frame, centers, fm, ww, b):
    """The gauged coordinates of grad f, f(x) = 0.5 sum((x.apply(ww) - b)**2), and f at the point."""
    frame, centers = frame.masked(fm), fm.masked(centers)
    zero = tuple(jnp.zeros_like(c) for c in centers)

    chain_masks = _shifted_tensor_masks(fm)                     # with ones: the closing of tangent_closing(fm)

    def misfit(coordinates):
        return 0.5 * jnp.sum((tangent_chain(frame, centers, coordinates).masked(chain_masks).apply(ww) - b) ** 2)

    f, g = jax.value_and_grad(misfit)(zero)
    g = utv_operations.utv_orthogonal_gauge_projection(_full_frame_data(frame), fm.masked(g))
    return fm.masked(g), f


def inner(a, b, fm):
    """Inner product of two gauged tangents at one orthonormal frame."""
    return sum(jnp.vdot(x, y) for x, y in zip(fm.masked(a), fm.masked(b)))
