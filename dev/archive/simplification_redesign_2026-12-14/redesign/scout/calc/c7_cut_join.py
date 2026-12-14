"""Claim 7: cut and join. Slicing the stores of a T3, a frame (genuine end cores), a base point and a tangent to
sites a..b; concatenating two pieces."""
import numpy as np
from common import *
from t3toolbox.backend.algebra import tv_operations as tvo

rng = np.random.default_rng(7)


def sl(stores, a, b):
    return tuple(tuple(s[a:b + 1]) for s in stores)


def cat(p, q):
    return tuple(tuple(x) + tuple(y) for x, y in zip(p, q))


def gauge_res(frame, c):
    D, U, L, R = frame
    V, H = c
    d = len(D)
    res = [np.abs(V[i] @ D[i].T).max() for i in range(d)]
    res += [np.abs(E('aib,aic->bc', L[i], H[i])).max() for i in range(d - 1)]
    return max(res) if res else 0.0


rows_t3, rows_bp, rows_tan = [], [], []
for d in (2, 4):
    for a0, ad in ((1, 1), (2, 3)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        X = chain_open(G, B)
        frame_old, centers = today(B, G, squash=(a0 == 1))
        frame, T0, Td = genuine(frame_old, centers)
        D, U, L, R = frame
        Vc, Hc = centers
        fl, _ = bond_centers(frame, centers)
        T = [T0] + [fl[b] for b in range(1, d)] + [Td]
        v = tvo.tv_oblique_gauge_projection(frame, random_coords(rng, centers))
        Tv = tangent_open(frame, v)
        for a in range(d):
            for b in range(a, d):
                # ---- T3: the piece is the chain of its cores, legs open; joins by contracting the shared bond
                piece = chain_open(G[a:b + 1], B[a:b + 1])
                if b < d - 1:
                    rest = chain_open(G[b + 1:], B[b + 1:])
                    head = chain_open(G[:b + 1], B[:b + 1])
                    rows_t3.append((d, (a0, ad), (a, b), piece.shape,
                                    rel(np.tensordot(head, rest, axes=([-1], [0])), X) if a == 0 else '',
                                    rel(cat(sl((B, G), 0, b), sl((B, G), b + 1, d - 1))[1][b], G[b])))
                # ---- base point: frame slice + centers slice
                fs = sl(frame, a, b)
                cs = sl(centers, a, b)
                orth = max([left_orth_res(q) for q in fs[2]] + [right_orth_res(q) for q in fs[3]])
                # the slice's own open tensor: y = L_a..L_b T_(b+1) = T_a R_a..R_b
                y1 = np.tensordot(chain_open(fs[2], fs[0]), T[b + 1], axes=([-1], [0]))
                y2 = np.tensordot(T[a], chain_open(fs[3], fs[0]), axes=([-1], [0]))
                # the piece of x: L_<a^T x R_>b^T
                Y = X
                if a > 0:
                    Y = np.tensordot(chain_open(L[:a], D[:a]), Y, axes=(list(range(a + 1)), list(range(a + 1))))
                if b < d - 1:
                    Rr = chain_open(R[b + 1:], D[b + 1:])
                    k = Rr.ndim - 1
                    Y = np.tensordot(Y, Rr, axes=(list(range(Y.ndim - k, Y.ndim)), list(range(1, k + 1))))
                # every site center of the slice is a center of y
                wc = 0.0
                for i in range(b - a + 1):
                    cores = list(fs[2][:i]) + [cs[1][i]] + list(fs[3][i + 1:])
                    wc = max(wc, rel(chain_open(cores, fs[0]), y1))
                    cores = list(fs[2][:i]) + [fs[1][i]] + list(fs[3][i + 1:])
                    tk = list(fs[0][:i]) + [cs[0][i]] + list(fs[0][i + 1:])
                    wc = max(wc, rel(chain_open(cores, tk), y1))
                # joining two base-point pieces at m: the pieces' tensors y1, y2 do not multiply to the whole piece
                join = ''
                if b > a:
                    m = a
                    yl = np.tensordot(chain_open(L[a:m + 1], D[a:m + 1]), T[m + 1], axes=([-1], [0]))
                    yr = np.tensordot(T[m + 1], chain_open(R[m + 1:b + 1], D[m + 1:b + 1]), axes=([-1], [0]))
                    prod = np.tensordot(yl, yr, axes=([-1], [0]))
                    tinv = np.linalg.pinv(T[m + 1])
                    prod2 = np.tensordot(np.tensordot(yl, tinv, axes=([-1], [0])), yr, axes=([-1], [0]))
                    join = '%.1e / %.1e' % (rel(prod, y1), rel(prod2, y1))
                rows_bp.append((d, (a0, ad), (a, b), y1.shape, orth, rel(y1, y2), rel(y1, Y), wc, join))
                # ---- tangent slice: holes a..b of the slice frame; the whole is the block product
                vs = sl(v, a, b)
                tsl = tangent_open(fs, vs)
                # the slice's part of the whole: L_<a . t_slice . R_>b
                part = tsl
                if a > 0:
                    part = np.tensordot(chain_open(L[:a], D[:a]), part, axes=([-1], [0]))
                if b < d - 1:
                    part = np.tensordot(part, chain_open(R[b + 1:], D[b + 1:]), axes=([-1], [0]))
                holes = tangent_terms_open(frame, v)
                want = sum(holes[i] for i in range(a, b + 1)) + sum(holes[d + i] for i in range(a, b + 1))
                cd = coord_dot(vs, vs)
                rows_tan.append((d, (a0, ad), (a, b), tsl.shape, rel(part, want), gauge_res(fs, vs),
                                 abs(cd - np.sum(tsl * tsl)) / cd))
        # joining tangents: concatenated coordinates are the whole; two separately gauged pieces are not gauged whole
        if d >= 2:
            m = d // 2 - 1
            w = random_coords(rng, centers)
            p1 = tvo.tv_oblique_gauge_projection(sl(frame, 0, m), sl(w, 0, m))
            p2 = tvo.tv_oblique_gauge_projection(sl(frame, m + 1, d - 1), sl(w, m + 1, d - 1))
            wj = cat(p1, p2)
            Tj = tangent_open(frame, wj)
            rows_tan.append((d, (a0, ad), 'join at %d|%d' % (m, m + 1), Tj.shape,
                             rel(Tj, tangent_open(frame, w)), gauge_res(frame, wj),
                             abs(coord_dot(wj, wj) - np.sum(Tj * Tj)) / coord_dot(wj, wj)))

table('7a. T3: a slice of the stores is a T3 with open legs; joining contracts the shared bond',
      ['d', '(r0, rd)', 'sites a..b', 'piece open shape', 'head(0..b) . rest(b+1..) vs x', 'concatenated stores vs whole'],
      rows_t3)
table('7b. Base point: frame slice (genuine end cores) + centers slice. y = L_a..L_b T_(b+1)',
      ['d', '(r0, rd)', 'sites a..b', 'y shape', 'slice orthonormality residual', 'y vs T_a R_a..R_b',
       'y vs L_<a^T x R_>b^T (the piece of x)', 'every Hc_i, Vc_i of the slice is a center of y',
       'join at a|a+1: y_left . y_right vs y / with T^+ between'], rows_bp)
table('7c. Tangent: slice = holes a..b, legs open. Last rows: two pieces gauged separately, then concatenated',
      ['d', '(r0, rd)', 'sites a..b', 'slice tensor shape', 'L_<a . slice . R_>b vs holes a..b of the whole',
       'gauge residual (slice frame)', 'rel |coord dot - open <t, t>|'], rows_tan)
