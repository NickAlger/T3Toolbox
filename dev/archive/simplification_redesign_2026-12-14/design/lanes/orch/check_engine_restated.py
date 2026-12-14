"""The restated engine formulas of SPEC section 5, on the frame's own stores (d - 1 left and right cores),
against dense computations. No placeholder core, no carrier."""
import numpy as np
from t3toolbox.backend.algebra import fv_conversions as fvc, tv_operations as tvo

rng = np.random.default_rng(0)
N, n, r = (5, 6, 4, 7), (3, 4, 2, 5), (1, 3, 4, 3, 1)
d = len(N)
B = tuple(rng.standard_normal((n[i], N[i])) for i in range(d))
G = tuple(rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d))
(D, U, L_old, R_old), (Vc, Hc) = fvc.t3_orthogonal_representations((B, G))
L, R = L_old[:-1], R_old[1:]                       # the design's stores
assert len(L) == len(R) == d - 1

V = tuple(rng.standard_normal(v.shape) for v in Vc)   # coordinates, not gauged
H = tuple(rng.standard_normal(h.shape) for h in Hc)
w = tuple(rng.standard_normal(N[i]) for i in range(d))

X = np.einsum('ai,bj,ck,dl,xay,ybz,zcu,udv->ijkl', *B, *G)
dense_v = tvo.tv_to_dense((D, U, L_old, R_old), (V, H))
full = lambda T: np.einsum('ijkl,i,j,k,l->', T, *w)

xi = [D[i] @ w[i] for i in range(d)]
xi_U_dot = [V[i] @ w[i] for i in range(d)]
step = lambda carry, core, x: np.einsum('a,aib,i->b', carry, core, x)

mu = [np.ones(1)]
for i in range(d - 1):
    mu.append(step(mu[i], L[i], xi[i]))
nu = [None] * d
nu[d - 1] = np.ones(1)
for i in range(d - 1, 0, -1):
    nu[i - 1] = np.einsum('aib,i,b->a', R[i - 1], xi[i], nu[i])
assert len(mu) == len(nu) == d

z = step(mu[d - 1], Hc[d - 1], xi[d - 1])
print('z = mu[d-1] Hc[d-1] xi[d-1]            vs dense:', abs(z.item() - full(X)))
for i in range(d):
    zi = np.einsum('a,aib,i,b->', mu[i], Hc[i], xi[i], nu[i])
    zv = np.einsum('a,aub,u,b->', mu[i], U[i], Vc[i] @ w[i], nu[i])
    print(f'   any center in its slot, site {i}: TT {abs(zi - full(X)):.1e}  Tucker {abs(zv - full(X)):.1e}')

s = [step(mu[i], H[i], xi[i]) + np.einsum('a,aub,u->b', mu[i], U[i], xi_U_dot[i]) for i in range(d)]
m = [np.zeros(1), s[0]]                             # the first step is the source alone
for i in range(1, d - 1):
    m.append(step(m[i], R[i - 1], xi[i]) + s[i])
assert len(m) == d
Jp_close = step(m[d - 1], R[d - 2], xi[d - 1]) + s[d - 1]
Jp_eta = sum(np.einsum('b,b->', s[i], nu[i]) for i in range(d))
print('Jp, closing step of the dot sweep       vs dense:', abs(Jp_close.item() - full(dense_v)))
print('Jp, sum over sites of s[i] nu[i]        vs dense:', abs(Jp_eta - full(dense_v)))

# the old engine's chains, for comparison: its mu has d + 1 entries, the last through the carrier
mu_old = [np.ones(1)]
for i in range(d):
    mu_old.append(step(mu_old[i], L_old[i], xi[i]))
print('new mu == old mu[:d]:', all(np.array_equal(a, b) for a, b in zip(mu, mu_old[:d])),
      '  old mu[d] is z:', abs(mu_old[d].item() - z.item()))
