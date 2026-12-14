"""Three ways to solve the Gauss-Newton system, on a small dense model of the situation.

X = R^n: coordinate arrays.  N: the gauge directions (kernel of the coordinates-to-tangent map).
G: the gauged subspace, a complement of N that is NOT N-perp.  Q: an orthonormal basis of G.  Pi = Q Q^T.
A: X -> Y*, the Jacobian on coordinates; it kills N.  M: Y* -> Y, symmetric positive definite.
H = A^T M A  (T -> T*, symmetric),   b = -A^T M r  (in T*, i.e. in N-perp).

(a) vanilla CG on        Pi H Pi p = Pi b          the maintainer's sandwiched system on arrays
(b) preconditioned CG on H p = b, preconditioner Pi  the typed Newton system, Riesz map as preconditioner
(c) vanilla CG on        H p = b                    no Pi anywhere
"""
import numpy as np
rng = np.random.default_rng(0)
n, k, ny = 12, 4, 30
m = n - k
N = np.linalg.qr(rng.standard_normal((n, k)))[0]
Q = np.linalg.qr(rng.standard_normal((n, m)))[0]            # G = col(Q), a generic complement of N
Pi = Q @ Q.T
P = Q @ np.linalg.solve(np.hstack([Q, N]), np.eye(n))[:m]   # oblique projector onto G along N
assert np.allclose(P @ N, 0) and np.allclose(P @ Q, Q)
A = rng.standard_normal((ny, n)) @ P                        # kills N
w = rng.uniform(0.5, 2.0, ny); M = np.diag(w)
r = rng.standard_normal(ny)
H, b = A.T @ M @ A, -A.T @ M @ r
print('G is not N-perp:', np.linalg.norm(Q.T @ N))

def cg(apply, rhs, steps):
    x = np.zeros(n); res = rhs.copy(); p = res.copy(); out = []
    for _ in range(steps):
        Hp = apply(p); a = (res @ res) / (p @ Hp); x = x + a * p
        new = res - a * Hp; p = new + (new @ new) / (res @ res) * p; res = new; out.append(x.copy())
    return out

def pcg(apply, rhs, precond, steps):
    x = np.zeros(n); res = rhs.copy(); z = precond(res); p = z.copy(); out = []
    for _ in range(steps):
        Hp = apply(p); a = (res @ z) / (p @ Hp); x = x + a * p
        new = res - a * Hp; znew = precond(new); p = znew + (new @ znew) / (res @ z) * p
        res, z = new, znew; out.append(x.copy())
    return out

steps = m
xa = cg(lambda p: Pi @ (H @ (Pi @ p)), Pi @ b, steps)
xb = pcg(lambda p: H @ p, b, lambda c: Pi @ c, steps)
xc = cg(lambda p: H @ p, b, steps)
print('(a) vs (b), every iterate:', max(np.linalg.norm(u - v) for u, v in zip(xa, xb)))
print('(b) iterates are gauged (in G):', max(np.linalg.norm(u - Pi @ u) for u in xb))
exact = Q @ np.linalg.solve(Q.T @ H @ Q, Q.T @ b)
print('(a) converged to the gauged solution:', np.linalg.norm(xa[-1] - exact))
print('(c) final iterate, as arrays, vs (a):', np.linalg.norm(xc[-1] - xa[-1]))
print('(c) final iterate, as a tangent vector (gauged with P), vs (a):', np.linalg.norm(P @ xc[-1] - xa[-1]))
print('(c) vs (a) as tangent vectors, iterate by iterate:',
      [float(np.round(np.linalg.norm(P @ u - v), 3)) for u, v in zip(xc, xa)])
print('first direction: (a) Pi b   (c) b as a vector, gauged: differ by',
      np.linalg.norm(Pi @ b - P @ b) / np.linalg.norm(Pi @ b))
