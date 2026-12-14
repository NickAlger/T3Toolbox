"""Shared plain-numpy helpers for the scout calculations (ragged layer, no stack axes).

Conventions (today's library):
  T3: B[i] (n_i, N_i), G[i] (r_i, n_i, r_(i+1)).
  frame (D, U, L, R): D[i] (nD_i, N_i); U[i] (rL_i, nU_i, rR_(i+1)); L[i] (rL_i, nD_i, rL_(i+1));
  R[i] (rR_i, nD_i, rR_(i+1)). Today's L[d-1] and R[0] are carriers (= Hc[d-1], Hc[0]).
  centers (Vc, Hc): Vc[i] (nU_i, N_i); Hc[i] (rL_i, nD_i, rR_(i+1)).

Run every script with
  PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python <script>
"""
import numpy as np

from t3toolbox.backend.algebra import fv_conversions as fvc

E = lambda s, *ops: np.einsum(s, *ops, optimize=True)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = max(np.abs(b).max() if b.size else 0.0, np.abs(a).max() if a.size else 0.0)
    return float(np.abs(a - b).max() / s) if s else float(np.abs(a - b).max() if a.size else 0.0)


def sizes(d, open_left=1, open_right=1):
    """All sizes different. N mode sizes, n Tucker ranks, r TT ranks with the given boundary sizes."""
    N = (5, 6, 7, 8)[:d]
    n = (2, 3, 4, 3)[:d]
    inner = (2, 5, 3)[:d - 1]
    r = (open_left,) + inner + (open_right,)
    return N, n, r


def random_t3(rng, N, n, r):
    d = len(N)
    B = tuple(rng.standard_normal((n[i], N[i])) for i in range(d))
    G = tuple(rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d))
    return B, G


def chain_open(cores, tucker=None):
    """Dense of a chain of 3-tensors, boundary legs kept: (r0, N0, ..., N(d-1), rd). tucker[i] (n_i, N_i) absorbed."""
    T = None
    for i, G in enumerate(cores):
        if tucker is not None:
            G = E('aib,iN->aNb', G, tucker[i])
        T = G if T is None else np.tensordot(T, G, axes=([-1], [0]))
    return T


def close(T, a=None, b=None):
    """Close the boundary legs of an open tensor (first and last axis) with vectors a, b (None: keep)."""
    if b is not None:
        T = np.tensordot(T, b, axes=([-1], [0]))
    if a is not None:
        T = np.tensordot(a, T, axes=([0], [0]))
    return T


def close_ones(T):
    return close(T, np.ones(T.shape[0]), np.ones(T.shape[-1]))


def today(B, G, squash=True):
    """Today's frame (d cores per store, carriers at L[d-1], R[0]) and centers."""
    return fvc.t3_orthogonal_representations((B, G), squash_tails=squash)


def left_split(H, how='svd'):
    """H (a, n, b) -> (Q (a, n, k), T (k, b)), Q orthonormal as an (a n) x k matrix, k = min(a n, b)."""
    a, n, b = H.shape
    M = H.reshape(a * n, b)
    if how == 'svd':
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        return U.reshape(a, n, -1), s[:, None] * Vt
    Q, Rm = np.linalg.qr(M)
    sg = np.sign(np.diag(Rm)); sg[sg == 0] = 1
    return (Q * sg).reshape(a, n, -1), sg[:, None] * Rm


def right_split(H, how='svd'):
    """H (a, n, b) -> (T (a, k), Q (k, n, b)), Q orthonormal as a k x (n b) matrix, k = min(a, n b)."""
    a, n, b = H.shape
    Qt, Tt = left_split(H.reshape(a, n * b).T.reshape(n * b, 1, a), how)
    k = Qt.shape[-1]
    return Tt.T, Qt.reshape(n, b, k).transpose(2, 0, 1)


def genuine(frame, centers, how='svd'):
    """Replace the carriers by genuine end cores. Returns (D, U, L, R), T_first (r0 x k0), T_last (kd x rd)."""
    D, U, L, R = frame
    Vc, Hc = centers
    d = len(D)
    QL, Td = left_split(Hc[d - 1], how)
    T0, QR = right_split(Hc[0], how)
    Lg = tuple(L[:d - 1]) + (QL,)
    Rg = (QR,) + tuple(R[1:])
    return (D, U, Lg, Rg), T0, Td


def left_orth_res(Q):
    a, n, b = Q.shape
    M = Q.reshape(a * n, b)
    return float(np.abs(M.T @ M - np.eye(b)).max())


def right_orth_res(Q):
    a, n, b = Q.shape
    M = Q.reshape(a, n * b)
    return float(np.abs(M @ M.T - np.eye(a)).max())


def bond_centers(frame, centers):
    """T_b, b = 0..d, from a genuine frame and the centers: T_(b+1) = <L_b, Hc_b>, T_b = <Hc_b, R_b>.
    Returns (from_left, from_right): from_left[b] for b = 1..d, from_right[b] for b = 0..d-1 (None elsewhere)."""
    D, U, L, R = frame
    Hc = centers[1]
    d = len(D)
    fl = [None] * (d + 1)
    fr = [None] * (d + 1)
    for i in range(d):
        fl[i + 1] = E('aib,aic->bc', L[i], Hc[i])
        fr[i] = E('aib,cib->ac', Hc[i], R[i])
    return fl, fr


def tangent_terms_open(frame, coords):
    """The 2d hole terms of a tangent, each with boundary legs kept: list of (r0, N..., rd) arrays (TT terms first)."""
    D, U, L, R = frame
    V, H = coords
    d = len(D)
    terms = []
    for i in range(d):
        cores = list(L[:i]) + [H[i]] + list(R[i + 1:])
        terms.append(chain_open(cores, D))
    for i in range(d):
        cores = list(L[:i]) + [U[i]] + list(R[i + 1:])
        tk = list(D[:i]) + [V[i]] + list(D[i + 1:])
        terms.append(chain_open(cores, tk))
    return terms


def tangent_open(frame, coords):
    return sum(tangent_terms_open(frame, coords))


def random_coords(rng, centers, K=()):
    Vc, Hc = centers
    return (tuple(rng.standard_normal(K + x.shape) for x in Vc), tuple(rng.standard_normal(K + x.shape) for x in Hc))


def coord_dot(u, v):
    return sum(float(np.sum(a * b)) for a, b in zip(u[0] + u[1], v[0] + v[1]))


def table(title, header, rows):
    """Print a markdown table."""
    print('\n### ' + title + '\n')
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for r in rows:
        print('| ' + ' | '.join(fmt(x) for x in r) + ' |')


def fmt(x):
    if isinstance(x, float):
        return '%.1e' % x if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else ('%.4g' % x)
    return str(x)
