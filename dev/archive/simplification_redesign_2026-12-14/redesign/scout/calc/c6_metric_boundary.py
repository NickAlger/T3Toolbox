"""Claim 6: the metric and the boundary. A frame orthonormal as 3-tensors with wide open legs; gauged tangents.

(a) coordinate dot vs the open inner product (legs contracted between the operands) and vs the closed-with-ones one;
(b) after squashing with closing vectors (contract into the end cores, re-orthogonalize, re-gauge) the coordinate dot
    is the closed inner product;
(c) the Riesz map / ambient projection Pi . Phi^T against the dense orthogonal projector, open and closed;
(d) the oblique projection P: keeps the open tensor, and gauges.
"""
import numpy as np
from common import *
from t3toolbox.backend.algebra import tv_operations as tvo

rng = np.random.default_rng(6)


def phi_matrix(frame, centers, closer=None):
    """Columns: the tensor of each unit coordinate (open, or closed by closer)."""
    shapes = [x.shape for x in centers[0]] + [x.shape for x in centers[1]]
    sizes_ = [int(np.prod(s)) for s in shapes]
    d = len(centers[0])
    cols = []
    for k, (s, m) in enumerate(zip(shapes, sizes_)):
        for j in range(m):
            e = np.zeros(m); e[j] = 1
            V = [np.zeros(x.shape) for x in centers[0]]
            H = [np.zeros(x.shape) for x in centers[1]]
            if k < d:
                V[k] = e.reshape(s)
            else:
                H[k - d] = e.reshape(s)
            T = tangent_open(frame, (tuple(V), tuple(H)))
            cols.append((T if closer is None else closer(T)).ravel())
    return np.array(cols).T, shapes


def unflatten(vec, shapes, d):
    out, k = [], 0
    for s in shapes:
        m = int(np.prod(s)); out.append(vec[k:k + m].reshape(s)); k += m
    return tuple(out[:d]), tuple(out[d:])


def flatten(c):
    return np.concatenate([x.ravel() for x in c[0] + c[1]])


def projector(A):
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    k = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :k] @ U[:, :k].T, k


def gauge_res(frame, c):
    D, U, L, R = frame
    V, H = c
    d = len(D)
    res = [np.abs(V[i] @ D[i].T).max() for i in range(d)]
    res += [np.abs(E('aib,aic->bc', L[i], H[i])).max() for i in range(d - 1)]
    return max(res)


rows_a, rows_c = [], []
for d in (1, 2, 4):
    for a0, ad in ((1, 1), (2, 3), (4, 4)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        frame_old, centers = today(B, G, squash=False)
        frame, _, _ = genuine(frame_old, centers)
        u = tvo.tv_oblique_gauge_projection(frame, random_coords(rng, centers))
        v = tvo.tv_oblique_gauge_projection(frame, random_coords(rng, centers))
        Tu, Tv = tangent_open(frame, u), tangent_open(frame, v)
        cd = coord_dot(u, v)
        open_ip = float(np.sum(Tu * Tv))
        closed_ip = float(np.sum(close_ones(Tu) * close_ones(Tv)))
        rows_a.append((d, (a0, ad), gauge_res(frame, u), cd, open_ip, closed_ip, abs(cd - open_ip) / abs(open_ip),
                       abs(cd - closed_ip) / abs(closed_ip)))
        # (c) Riesz: Phi Pi Phi^T z vs the dense orthogonal projector, open and closed
        if d <= 2 or a0 <= 2:
            A, shapes = phi_matrix(frame, centers)
            Popen, k = projector(A)
            z = rng.standard_normal(A.shape[0])
            gam = unflatten(A.T @ z, shapes, d)
            pg = tvo.tv_orthogonal_gauge_projection(frame, gam)
            e_open = rel(A @ flatten(pg), Popen @ z)
            Ac, _ = phi_matrix(frame, centers, close_ones)
            Pc, kc = projector(Ac)
            zc = rng.standard_normal(Ac.shape[0])
            gamc = unflatten(Ac.T @ zc, shapes, d)
            pgc = tvo.tv_orthogonal_gauge_projection(frame, gamc)
            e_closed = rel(Ac @ flatten(pgc), Pc @ zc)
            # (d) oblique: open tensor kept, result gauged
            w = random_coords(rng, centers)
            pw = tvo.tv_oblique_gauge_projection(frame, w)
            e_obl = rel(tangent_open(frame, pw), tangent_open(frame, w))
            rows_c.append((d, (a0, ad), A.shape[1], k, kc, e_open, e_closed, e_obl, gauge_res(frame, pw)))

table('6a. Coordinate dot of two gauged tangents vs the open and the closed inner products '
      '(frame orthonormal as 3-tensors, legs open)',
      ['d', '(r0, rd)', 'gauge residual', 'coordinate dot', 'open <u, v>', 'closed-with-ones <u, v>',
       'rel |dot - open|', 'rel |dot - closed|'], rows_a)
table('6c/6d. Riesz map (Phi Pi Phi^T) against the dense orthogonal projector; oblique projection P',
      ['d', '(r0, rd)', '# coordinates', 'dim T (open)', 'dim T (closed with ones)',
       'Phi Pi Phi^T z vs proj, open', 'same, closed with ones', 'P keeps the open tensor', 'P gauge residual'], rows_c)

# (b) squashing: contract closing vectors into the point's end cores, re-orthogonalize (boundary 1), re-gauge
rows = []
for d in (1, 2, 4):
    for a0, ad in ((2, 3), (4, 4)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        a, b = rng.standard_normal(r[0]), rng.standard_normal(r[-1])
        frame_old, centers = today(B, G, squash=False)
        frame, _, _ = genuine(frame_old, centers)
        u = tvo.tv_oblique_gauge_projection(frame, random_coords(rng, centers))
        v = tvo.tv_oblique_gauge_projection(frame, random_coords(rng, centers))
        Tu, Tv = close(tangent_open(frame, u), a, b), close(tangent_open(frame, v), a, b)
        closed_ip = float(np.sum(Tu * Tv))
        G2 = list(G)
        G2[0] = E('a,aib->ib', a, G2[0])[None]
        G2[-1] = E('aib,b->ai', G2[-1], b)[..., None]
        frame_s, centers_s = today(B, tuple(G2), squash=True)
        us = tvo.tv_project_dense_onto_tangent_space(frame_s, Tu)
        vs = tvo.tv_project_dense_onto_tangent_space(frame_s, Tv)
        lossless = max(rel(tvo.tv_to_dense(frame_s, us), Tu), rel(tvo.tv_to_dense(frame_s, vs), Tv))
        cd_s = coord_dot(us, vs)
        cd_open = coord_dot(u, v)
        # naive squash: contract (a, b) into the frame's and the coordinates' boundary legs, nothing else
        D, U, L, R = frame
        sq = lambda X, i: (E('a,...aib->...ib', a, X)[..., None, :, :] if i == 0 else X)
        sqr = lambda X, i: (E('...aib,b->...ai', X, b)[..., None] if i == d - 1 else X)
        fn = (D, tuple(sqr(sq(U[i], i), i) for i in range(d)), (sq(L[0], 0),) + tuple(L[1:]),
              tuple(R[:-1]) + (sqr(R[-1], d - 1),))
        un = (u[0], tuple(sqr(sq(u[1][i], i), i) for i in range(d)))
        vn = (v[0], tuple(sqr(sq(v[1][i], i), i) for i in range(d)))
        same = rel(tangent_open(fn, un)[0, ..., 0], Tu)
        orth_n = max(left_orth_res(fn[2][0]), right_orth_res(fn[3][-1]))
        cd_n = coord_dot(un, vn)
        rows.append((d, (a0, ad), lossless, gauge_res(frame_s, us), cd_s, closed_ip, abs(cd_s - closed_ip) / abs(closed_ip),
                     cd_open, abs(cd_open - closed_ip) / abs(closed_ip), same, orth_n,
                     abs(cd_n - closed_ip) / abs(closed_ip)))
table('6b. Squash with closing vectors (a, b): the closed tangent re-expressed at the squashed point\'s frame',
      ['d', '(r0, rd)', 'closed tangent lies in the squashed tangent space (re-expression residual)', 'gauge residual',
       'coordinate dot after squashing', 'closed <u, v>', 'rel diff', 'coordinate dot before (open frame)',
       'rel diff to closed', 'naive squash (contract only): tensor kept', 'naive: end-core orth residual',
       'naive: rel |coord dot - closed|'], rows)
