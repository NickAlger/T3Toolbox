"""Claim 5: boundary vectors. to_dense closed with ones, open, and closed with given vectors; the same for a tangent;
sums (block-diagonal cores) and elementwise products (Kronecker cores) with their closing vectors."""
import numpy as np
from common import *
from t3toolbox.backend.algebra import t3_conversions as t3c
from t3toolbox.backend.algebra import t3_linalg as t3l
from t3toolbox.backend.algebra import tv_operations as tvo

rng = np.random.default_rng(5)


def dense_einsum(B, G, a, b):
    """Plain einsum, one core at a time; a, b None = keep the leg."""
    d = len(B)
    T = np.eye(G[0].shape[0]) if a is None else a[None, :]       # (out-left, r0)
    T = T.reshape(T.shape[0], T.shape[1])
    for i in range(d):
        T = np.einsum('x...a,aib,iN->x...Nb', T, G[i], B[i])
    if b is not None:
        T = T @ b
    if a is not None:
        T = T[0]
    return T


rows = []
for d in (1, 2, 4):
    N, n, r = sizes(d, 2, 3)
    B, G = random_t3(rng, N, n, r)
    a, b = rng.standard_normal(r[0]), rng.standard_normal(r[-1])
    lib_closed = t3c.t3_to_dense((B, G))
    lib_open = t3c.t3_to_dense((B, G), squash_tails=False)
    e_ones = rel(dense_einsum(B, G, np.ones(r[0]), np.ones(r[-1])), lib_closed)
    e_open = rel(dense_einsum(B, G, None, None), lib_open)
    shp = dense_einsum(B, G, None, None).shape
    shp_a = dense_einsum(B, G, a, None).shape
    e_ab = rel(dense_einsum(B, G, a, b), close(lib_open, a, b))
    # the same vectors contracted into the end cores, then today's to_dense (ones): equal
    G2 = list(G)
    G2[0] = E('a,aib->ib', a, G2[0])[None]
    G2[-1] = E('aib,b->ai', G2[-1], b)[..., None]
    e_sq = rel(t3c.t3_to_dense((B, tuple(G2))), close(lib_open, a, b))
    rows.append((d, r, shp, shp_a, e_ones, e_open, e_ab, e_sq))
table('5a. A T3 with boundary legs (2, 3): closed with ones, open, closed with given vectors',
      ['d', 'r', 'open shape', 'left closed with a, right open', 'ones vs t3_to_dense', 'open vs t3_to_dense(squash=False)',
       'closed with (a, b) vs open contracted', 'vectors squashed into end cores, then t3_to_dense'], rows)

# tangents with open boundary coordinates
rows = []
for d in (1, 2, 4):
    N, n, r = sizes(d, 2, 3)
    B, G = random_t3(rng, N, n, r)
    frame, centers = today(B, G, squash=False)
    v = random_coords(rng, centers)
    T = tangent_open(frame, v)
    a, b = rng.standard_normal(T.shape[0]), rng.standard_normal(T.shape[-1])
    lib = tvo.tv_to_dense(frame, v)
    # closing vectors contracted into every core with a boundary leg: L[0], U[0], H[0] on the left; R[d-1], U[d-1],
    # H[d-1] on the right (the end cores L[d-1], R[0] enter no term)
    D, U, L, R = frame
    V, H = v
    sq = lambda X, i: (E('a,aib->ib', a, X)[None] if i == 0 else X)
    sqr = lambda X, i: (E('aib,b->ai', X, b)[..., None] if i == d - 1 else X)
    U2 = tuple(sqr(sq(U[i], i), i) for i in range(d))
    H2 = tuple(sqr(sq(H[i], i), i) for i in range(d))
    L2 = (sq(L[0], 0),) + tuple(L[1:])
    R2 = tuple(R[:-1]) + (sqr(R[-1], d - 1),)
    t_sq = tangent_open((D, U2, L2, R2), (V, H2))
    rows.append((d, T.shape, rel(close_ones(T), lib), rel(close(T, a, b), t_sq[0, ..., 0])))
table('5b. A tangent\'s tensor with the coordinates\' boundary legs (frame with open legs (2, 3))',
      ['d', 'open tangent shape', 'closed with ones vs tv_to_dense', 'closed with (a, b) vs vectors squashed into frame and coordinates'],
      rows)

# sums and products
rows = []
for d in (1, 2, 4):
    N, n, rx = sizes(d, 2, 3)
    ry = (3,) + tuple(x + 1 for x in rx[1:-1]) + (2,)
    Bx, Gx = random_t3(rng, N, n, rx)
    By, Gy = random_t3(rng, N, tuple(x + 1 for x in n), ry)
    ax, bx = rng.standard_normal(rx[0]), rng.standard_normal(rx[-1])
    ay, by = rng.standard_normal(ry[0]), rng.standard_normal(ry[-1])
    Xo, Yo = chain_open(Gx, Bx), chain_open(Gy, By)
    Bs, Gs = t3l.t3_add((Bx, Gx), (By, Gy))
    So = chain_open(Gs, Bs)
    e_sum_ones = rel(close_ones(So), close_ones(Xo) + close_ones(Yo))
    e_sum_vec = rel(close(So, np.concatenate([ax, ay]), np.concatenate([bx, by])), close(Xo, ax, bx) + close(Yo, ay, by))
    e_sum_open = So.shape
    Bm, Gm = t3l.t3_mult((Bx, Gx), (By, Gy))
    Mo = chain_open(Gm, Bm)
    e_mul_ones = rel(close_ones(Mo), close_ones(Xo) * close_ones(Yo))
    e_mul_vec = rel(close(Mo, np.kron(ax, ay), np.kron(bx, by)), close(Xo, ax, bx) * close(Yo, ay, by))
    # the open product: legs are the Kronecker legs
    Xo_ = Xo.reshape(Xo.shape[0], -1, Xo.shape[-1]); Yo_ = Yo.reshape(Yo.shape[0], -1, Yo.shape[-1])
    kron_open = E('aNb,cNe->acNbe', Xo_, Yo_).reshape(rx[0] * ry[0], *N, rx[-1] * ry[-1])
    e_mul_open = rel(Mo, kron_open)
    rows.append((d, rx, ry, e_sum_open, e_sum_ones, e_sum_vec, Mo.shape, e_mul_ones, e_mul_vec, e_mul_open))
table('5c. Sum (t3_add, block-diagonal at every site) and elementwise product (t3_mult, Kronecker cores)',
      ['d', 'rx', 'ry', 'sum open shape', 'sum closed with ones vs x + y', 'sum closed with [a_x; a_y], [b_x; b_y]',
       'product open shape', 'product closed with ones vs x * y', 'product closed with kron(a_x, a_y), kron(b_x, b_y)',
       'open product vs Kronecker of open legs'], rows)
