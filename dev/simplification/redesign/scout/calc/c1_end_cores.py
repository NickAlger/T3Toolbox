"""Claim 1: genuine end cores by one more orthogonalization step, at boundary 1, with open legs, and at
degenerate points."""
import numpy as np
from common import *
from t3toolbox.backend.algebra import tv_operations as tvo

rng = np.random.default_rng(1)

# ---------------------------------------------------------------- boundary 1
rows = []
for d in (1, 2, 4):
    N, n, r = sizes(d)
    B, G = random_t3(rng, N, n, r)
    X = chain_open(G, B)
    frame, centers = today(B, G)
    for how in ('svd', 'qr'):
        (D, U, L, R), T0, Td = genuine(frame, centers, how)
        lres = max(left_orth_res(Q) for Q in L)
        rres = max(right_orth_res(Q) for Q in R)
        nx = np.linalg.norm(X)
        chain = chain_open(L, D)                      # closed: boundary sizes are 1
        rows.append((d, how, lres, rres, T0.shape, float(T0.ravel()[0]), Td.shape, float(Td.ravel()[0]), nx,
                     rel(chain * Td.item(), X), rel(chain, X / nx) if Td.item() > 0 else rel(chain, -X / nx)))
table('1a. Boundary 1: genuine end cores from today\'s carriers',
      ['d', 'split', 'max left-orth res (all d L)', 'max right-orth res (all d R)', 'T_0 shape', 'T_0', 'T_d shape',
       'T_d', '||x||', 'rel |L-chain*T_d - x|', 'rel |L-chain - sign*x/||x|| |'], rows)

# sign statistics of the plain SVD split
neg = 0
for s in range(200):
    rr = np.random.default_rng(1000 + s)
    N, n, r = sizes(2)
    B, G = random_t3(rr, N, n, r)
    _, _, Td = genuine(*today(B, G), how='svd')
    neg += Td.item() < 0
print('\nplain numpy SVD split, 200 random d=2 points: T_d < 0 in %d of them' % neg)

# ---------------------------------------------------------------- open boundary legs
rows = []
rows2 = []
for d in (1, 2, 4):
    for (a0, ad) in ((2, 3), (3, 2), (4, 4)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        X = chain_open(G, B)                       # (r0, N..., rd)
        frame, centers = today(B, G, squash=False)
        (D, U, L, R), T0, Td = genuine(frame, centers)
        lres = max(left_orth_res(Q) for Q in L)
        rres = max(right_orth_res(Q) for Q in R)
        Xl = np.tensordot(chain_open(L, D), Td, axes=([-1], [0]))
        Xr = np.tensordot(T0, chain_open(R, D), axes=([-1], [0]))
        # singular values of T_d, T_0 against the boundary unfoldings of the open tensor
        sd = np.linalg.svd(Td, compute_uv=False)
        s0 = np.linalg.svd(T0, compute_uv=False)
        ud = np.linalg.svd(X.reshape(-1, X.shape[-1]), compute_uv=False)[:len(sd)]
        u0 = np.linalg.svd(X.reshape(X.shape[0], -1), compute_uv=False)[:len(s0)]
        rows.append((d, (a0, ad), 'L: ' + str([q.shape for q in L]), 'R: ' + str([q.shape for q in R]),
                     T0.shape, Td.shape, lres, rres, rel(Xl, X), rel(Xr, X), rel(sd, ud), rel(s0, u0)))
table('1b. Open boundary legs (r0, rd) > 1, orthogonalized as 3-tensors toward the open leg',
      ['d', '(r0, rd)', 'left store shapes', 'right store shapes', 'T_0 shape', 'T_d shape', 'L orth res',
       'R orth res', 'rel |L-chain T_d - x_open|', 'rel |T_0 R-chain - x_open|',
       'rel sv(T_d) vs sv of x at bond d', 'rel sv(T_0) vs sv of x at bond 0'], rows)

# non-minimal open boundary: rd > rL_(d-1) * n_(d-1)
rows = []
for d, r, n_ in ((1, (2, 9), (3,)), (2, (1, 2, 7), (2, 3)), (2, (5, 2, 1), (2, 3))):
    N = (5, 6, 7, 8)[:d]
    B = tuple(rng.standard_normal((n_[i], N[i])) for i in range(d))
    G = tuple(rng.standard_normal((r[i], n_[i], r[i + 1])) for i in range(d))
    X = chain_open(G, B)
    frame, centers = today(B, G, squash=False)
    (D, U, L, R), T0, Td = genuine(frame, centers)
    Xl = np.tensordot(chain_open(L, D), Td, axes=([-1], [0]))
    Xr = np.tensordot(T0, chain_open(R, D), axes=([-1], [0]))
    rows.append((d, r, n_, 'Hc: ' + str([h.shape for h in centers[1]]), 'L: ' + str([q.shape for q in L]),
                 'R: ' + str([q.shape for q in R]), T0.shape, Td.shape,
                 max(left_orth_res(Q) for Q in L), max(right_orth_res(Q) for Q in R), rel(Xl, X), rel(Xr, X)))
table('1c. Non-minimal boundary legs (a boundary leg wider than the bond it can reach)',
      ['d', 'r (input)', 'n', 'centers', 'left store', 'right store', 'T_0', 'T_d', 'L orth', 'R orth',
       'L-chain T_d vs x', 'T_0 R-chain vs x'], rows)

# ---------------------------------------------------------------- the end cores enter no tangent term
rows = []
for d in (1, 2, 4):
    N, n, r = sizes(d, 2, 3)
    B, G = random_t3(rng, N, n, r)
    frame, centers = today(B, G, squash=False)
    D, U, L, R = frame
    v = random_coords(rng, centers)
    t1 = tangent_open(frame, v)
    L2 = tuple(L[:-1]) + (rng.standard_normal(L[-1].shape),)
    R2 = (rng.standard_normal(R[0].shape),) + tuple(R[1:])
    t2 = tangent_open((D, U, L2, R2), v)
    lib = tvo.tv_to_dense(frame, v)
    rows.append((d, rel(t1, t2), rel(close_ones(t1), lib)))
table('1d. L[d-1] and R[0] enter no hole term (replaced by random arrays)',
      ['d', 'rel change of the open tangent tensor', 'mine closed with ones vs tv_to_dense'], rows)

# ---------------------------------------------------------------- degenerate points
def degenerate(label, B, G, squash):
    X = chain_open(G, B)
    frame, centers = today(B, G, squash=squash)
    out = []
    for how in ('svd', 'qr'):
        (D, U, L, R), T0, Td = genuine(frame, centers, how)
        Xl = np.tensordot(chain_open(L, D), Td, axes=([-1], [0]))
        Xr = np.tensordot(T0, chain_open(R, D), axes=([-1], [0]))
        sd = np.linalg.svd(Td, compute_uv=False)
        ok = np.all(np.isfinite(L[-1])) and np.all(np.isfinite(R[0]))
        out.append((label, how, 'Hc[d-1] ' + str(centers[1][-1].shape), 'L[d-1] ' + str(L[-1].shape),
                     'T_d ' + str(Td.shape), np.array2string(sd, precision=2, max_line_width=60), ok,
                     max(left_orth_res(Q) for Q in L), max(right_orth_res(Q) for Q in R),
                     rel(Xl, X) if np.abs(X).max() > 0 else float(np.abs(Xl - X).max()),
                     rel(Xr, X) if np.abs(X).max() > 0 else float(np.abs(Xr - X).max())))
    return out

rows = []
N, n, r = (5, 6, 7), (2, 3, 4), (1, 2, 4, 1)
B, G = random_t3(rng, N, n, r)
# rank-deficient: bond 2 has true rank 1 (G[1] has rank-1 right unfolding)
G1 = np.einsum('ai,b->aib', rng.standard_normal((2, 3)), rng.standard_normal(4))
rows += degenerate('rank-deficient (bond 2 rank 1), boundary 1', B, (G[0], G1, G[2]), True)
# non-minimal: TT ranks above what the modes allow
Gn = (rng.standard_normal((1, 2, 6)), rng.standard_normal((6, 3, 9)), rng.standard_normal((9, 4, 1)))
rows += degenerate('non-minimal ranks (1,6,9,1), boundary 1', B, Gn, True)
# zero tensor
Gz = tuple(np.zeros_like(g) for g in G)
rows += degenerate('zero tensor, boundary 1', B, Gz, True)
# open boundary, rank-deficient at the boundary: rd = 3 but x has rank 1 at bond d
Go = (rng.standard_normal((2, 2, 2)), rng.standard_normal((2, 3, 4)),
      np.einsum('ai,b->aib', rng.standard_normal((4, 4)), rng.standard_normal(3)))
rows += degenerate('open (2,3), rank 1 at bond d', B, Go, False)
Goz = tuple(np.zeros_like(g) for g in Go)
rows += degenerate('zero tensor, open (2,3)', B, Goz, False)
table('1e. Degenerate points: is the extra step defined, and what is free',
      ['point', 'split', 'carrier', 'genuine L[d-1]', 'T_d', 'sv(T_d)', 'finite', 'L orth', 'R orth',
       'L-chain T_d vs x', 'T_0 R-chain vs x'], rows)

# freedom: at the zero tensor any unit L[d-1] (boundary 1) reproduces x = 0 and leaves every tangent unchanged
frame, centers = today(B, Gz, squash=True)
(D, U, L, R), T0, Td = genuine(frame, centers)
v = random_coords(rng, centers)
q = rng.standard_normal(L[-1].shape); q /= np.linalg.norm(q)
t1 = tangent_open((D, U, L, R), v)
t2 = tangent_open((D, U, tuple(L[:-1]) + (q,), R), v)
print('\nzero tensor: T_d = %r; replacing L[d-1] by another unit core changes the tangent by %.1e and x by %.1e'
      % (Td.item(), rel(t1, t2), float(np.abs(np.tensordot(chain_open(tuple(L[:-1]) + (q,), D), Td, axes=([-1], [0]))).max())))
