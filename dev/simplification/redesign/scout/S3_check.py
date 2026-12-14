"""Plain-numpy checks for S3_engine.md (the sampling engine under the working design). Reads nothing of the library.

Run: /home/nick/miniconda3/envs/t3toolbox/bin/python S3_check.py
Each check prints one line: what it compares and the worst relative difference (or the shapes it shows).
"""
import numpy as np

rng = np.random.default_rng(0)
d, N, n, W = 4, (5, 6, 7, 4), (2, 3, 4, 2), 3
r = (7, 3, 4, 3, 7)                                # the T3's bond ranks; boundary legs large, so the end bases differ
rel = lambda a, b: np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)

# ---- a point (D, G) with orthonormal Tucker cores, and a frame made by full sweeps (genuine end cores) ----------
D = [np.linalg.qr(rng.standard_normal((N[i], n[i])))[0].T for i in range(d)]          # (n_i, N_i), rows orthonormal
G = [rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d)]

def left_sweep(G):
    L, carry = [], G[0]
    for i in range(d):
        a, k, b = carry.shape
        Q, T = np.linalg.qr(carry.reshape(a * k, b))
        L.append(Q.reshape(a, k, Q.shape[1]))
        if i < d - 1:
            carry = np.einsum('ab,bkc->akc', T, G[i + 1])
    return L, T                                     # T = T_d: (left_ranks[d], r_d); the point is L_0..L_(d-1) T_d

def right_sweep(G):
    R, carry = [None] * d, G[d - 1]
    for i in reversed(range(d)):
        a, k, b = carry.shape
        Q, T = np.linalg.qr(carry.reshape(a, k * b).T)
        R[i] = Q.T.reshape(Q.shape[1], k, b)
        if i > 0:
            carry = np.einsum('akb,cb->akc', G[i - 1], T)
    return R, T.T                                   # T_0: (r_0, right_ranks[0]); the point is T_0 R_0 .. R_(d-1)

L, T_d = left_sweep(G)
R, T_0 = right_sweep(G)
U = [rng.standard_normal((L[i].shape[0], n[i] + 1, R[i].shape[2])) for i in range(d)]     # any up cores
Hc_last = np.einsum('akb,bc->akc', L[d - 1], T_d)  # the last TT center: L[d-1] times T_d, shape (lr[d-1], n, r_d)
Gpt = L[:d - 1] + [Hc_last]                         # option (i): the point's own T3 cores, left-canonical
left_ranks = [c.shape[0] for c in L] + [L[-1].shape[2]]
right_ranks = [c.shape[0] for c in R] + [R[-1].shape[2]]
print('left_ranks', left_ranks, ' right_ranks', right_ranks, ' (bond 0 in L and bond d in R are the tensor legs)')

b_left, b_right = rng.standard_normal(r[0]), rng.standard_normal(r[d])
ww = [rng.standard_normal((W, N[i])) for i in range(d)]
xi = [np.einsum('ko,wo->wk', D[i], ww[i]) for i in range(d)]


def dense(cores, tucker, bl, br):
    """The dense tensor; bl or br None keeps that leg (first or last axis)."""
    x = cores[0]
    for c in cores[1:]:
        x = np.einsum('...a,akb->...kb', x, c)          # (r0, n0, ..., n_(d-1), rd)
    for i, B in enumerate(tucker):
        x = np.moveaxis(np.tensordot(x, B, axes=(1 + i, 0)), -1, 1 + i)
    if bl is not None:
        x = np.tensordot(bl, x, axes=(0, 0))[None]
    if br is not None:
        x = np.tensordot(x, br, axes=(-1, 0))[..., None]
    return x                                          # (bl or 1, N..., br or 1)


def dense_apply(x):                                   # x: (A, N..., B) -> (W, A, B)
    out = np.einsum('a' + 'ijkl'[:d] + 'b,' + ','.join('w' + 'ijkl'[i] for i in range(d)) + '->wab', x, *ww)
    return out


def left_chain(cores, start, first=0):                # start: W+(a,) or W+(A,a) (an open leg carried)
    mu = [start]
    for i, c in enumerate(cores):
        mu.append(np.einsum('w...a,akb,wk->w...b', mu[-1], c, xi[first + i]))
    return mu


def right_chain(cores, start, first=0):
    nu = [start]
    for i in reversed(range(len(cores))):
        nu.insert(0, np.einsum('akb,wk,w...b->w...a', cores[i], xi[first + i], nu[0]))
    return nu


x_closed = dense(G, D, b_left, b_right)
z_dense = dense_apply(x_closed)[:, 0, 0]

# ---- C1: apply z by (i) and by (ii) ------------------------------------------------------------------------------
mu = left_chain(L, np.tile(b_left, (W, 1)))           # the frame's L chain, d + 1 entries
z_i = np.einsum('wa,akb,wk,b->w', mu[d - 1], Gpt[d - 1], xi[d - 1], b_right)       # closing step through Hc[d-1]
z_ii = mu[d] @ (T_d @ b_right)                        # (ii): the L chain closed by T_d b_right
T_from = np.einsum('akb,akc->bc', L[d - 1], Hc_last)  # T_d recovered from the data: needs L[d-1] orthonormal
print('C1 apply z: (i) %.1e, (ii) with T_d %.1e, (ii) with T_d = L[d-1]^T Hc[d-1] %.1e'
      % (rel(z_i, z_dense), rel(z_ii, z_dense), rel(mu[d] @ (T_from @ b_right), z_dense)))
L_bad = L[:d - 1] + [rng.standard_normal(L[d - 1].shape)]      # a frame whose last left core is any array
mu_bad = left_chain(L_bad, np.tile(b_left, (W, 1)))
T_bad = np.einsum('akb,akc->bc', L_bad[d - 1], Hc_last)
print('   the same point with L[d-1] not orthonormal: (i) %.1e, (ii) %.1e'
      % (rel(np.einsum('wa,akb,wk,b->w', mu_bad[d - 1], Hc_last, xi[d - 1], b_right), z_dense),
         rel(mu_bad[d] @ (T_bad @ b_right), z_dense)))

# ---- C2: pairing mu[i] with nu_L[i] (the point's right chain over Gpt) -------------------------------------------
nu_L = right_chain(Gpt, np.tile(b_right, (W, 1)))
pairs = [np.einsum('wa,wa->w', mu[i], nu_L[i]) for i in range(d)]
print('C2 mu[i].nu_L[i], i = 0..d-1: worst %.1e;  at bond d: mu[d] %s, nu_L[d] %s (different bases)'
      % (max(rel(p, z_dense) for p in pairs), mu[d].shape[1:], nu_L[d].shape[1:]))

# ---- C3: a tangent on genuine end cores; L[d-1] and R[0] change nothing --------------------------------------------
H = [rng.standard_normal((left_ranks[i], n[i], right_ranks[i + 1])) for i in range(d)]
V = [rng.standard_normal((n[i] + 1, N[i])) for i in range(d)]


def Jp_apply(L, R):
    mu = left_chain(L, np.tile(b_left, (W, 1)))
    xiU = [np.einsum('ko,wo->wk', V[i], ww[i]) for i in range(d)]
    m = np.zeros((W, right_ranks[0]))                 # mu_R_dot[0]: the second part of the left pair [b_left, 0]
    for i in range(d):
        m = (np.einsum('wa,akb,wk->wb', m, R[i], xi[i]) + np.einsum('wa,akb,wk->wb', mu[i], H[i], xi[i])
             + np.einsum('wa,akb,wk->wb', mu[i], U[i], xiU[i]))
    return m @ b_right                                # mu_R_dot[d] closed by b_right


def tangent_dense():
    total = 0
    for j in range(d):
        total = total + dense(L[:j] + [H[j]] + R[j + 1:], D, b_left, b_right)
        total = total + dense(L[:j] + [U[j]] + R[j + 1:], D[:j] + [V[j]] + D[j + 1:], b_left, b_right)
    return dense_apply(total)[:, 0, 0]


Jp_ref = tangent_dense()
L2 = L[:d - 1] + [rng.standard_normal(L[d - 1].shape)]
R2 = [rng.standard_normal(R[0].shape)] + R[1:]
print('C3 apply Jp on the block chain: %.1e; with L[d-1] and R[0] replaced by noise: %.1e'
      % (rel(Jp_apply(L, R), Jp_ref), rel(Jp_apply(L2, R2), Jp_ref)))

# ---- C4: open legs on a T3 (apply): z with both legs, and the adjoint with the seed carrying them -----------------
x_open = dense(G, D, None, None)
z_open_dense = dense_apply(x_open)                    # (W, r0, rd)
mu_o = left_chain(G, np.tile(np.eye(r[0]), (W, 1, 1)))          # mu[0] = I: the left leg carried as an axis
z_open = np.einsum('wAb,bc->wAc', mu_o[d], np.eye(r[d]))       # right open: mu[d] itself
c = rng.standard_normal(z_open.shape)                 # the seed: one number per sample and per (a, b)
nu_t = right_chain(G, c)                              # nu_tilde[d] = the seed: right leg b, left leg A carried
blocks = [np.einsum('wAa,wk,wAb->akb', mu_o[i], xi[i], nu_t[i + 1]) for i in range(d)]   # A contracted here
Gdot = [rng.standard_normal(g.shape) for g in G]
Jz = sum(dense_apply(dense(G[:j] + [Gdot[j]] + G[j + 1:], D, None, None)) for j in range(d))   # exact: linear per core
lhs = np.sum(c * Jz)
rhs = sum(np.sum(bk * gd) for bk, gd in zip(blocks, Gdot))
print('C4 open legs: z (W, r0, rd) %s vs dense %.1e; adjoint <c, J Gdot> = sum <H_tilde, Gdot>: %.1e'
      % (z_open.shape, rel(z_open, z_open_dense), abs(lhs - rhs) / abs(rhs)))

# ---- C5: two segments of a T3, the data passed across the cut ----------------------------------------------------
e = 2
muA = left_chain(G[:e], np.tile(b_left, (W, 1)))      # segment A: sites 0 .. e-1, outgoing mu[e]
nuB = right_chain(G[e:], np.tile(b_right, (W, 1)), e)    # segment B: sites e .. d-1, outgoing nu[e] (its first entry)
muB = left_chain(G[e:], muA[-1], e)                      # B's left chain from the incoming per-sample data
nuA = right_chain(G[:e], nuB[0])                      # A's right chain from the incoming per-sample data
zB = muB[-1] @ b_right
seed = rng.standard_normal(W)
whole_mu = left_chain(G, np.tile(b_left, (W, 1)))
whole_nu = right_chain(G, np.outer(seed, b_right))
g_whole = [np.einsum('wa,wk,wb->akb', whole_mu[i], xi[i], whole_nu[i + 1]) for i in range(d)]
nuB_t = right_chain(G[e:], np.outer(seed, b_right), e); nuA_t = right_chain(G[:e], nuB_t[0])
g_seg = ([np.einsum('wa,wk,wb->akb', muA[i], xi[i], nuA_t[i + 1]) for i in range(e)]
         + [np.einsum('wa,wk,wb->akb', muB[i], xi[e + i], nuB_t[i + 1]) for i in range(d - e)])
print('C5 segments cut at bond %d: z %.1e; the blocks of g %.1e; the incoming data is per sample: %s'
      % (e, rel(zB, z_dense), max(rel(a, b) for a, b in zip(g_seg, g_whole)), muA[-1].shape))
