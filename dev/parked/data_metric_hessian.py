"""Rank-1 matrices X = a b^T, f = 0.5 |A vec(X) - y|^2. Curvature seeded by the residual left after the Gauss-Newton step."""
import numpy as np
rng = np.random.default_rng(3); m, n = 4, 3
A0 = rng.standard_normal((30, m * n)); y = A0 @ np.outer(rng.standard_normal(m), rng.standard_normal(n)).ravel(); y = y + 0.5 * np.linalg.norm(y) / 30**.5 * rng.standard_normal(30)
def parts(A, a, b, S=np.eye(m * n)):                 # S: another basis of the whole space of matrices
    dX = np.concatenate([np.stack([np.outer(e, b).ravel() for e in np.eye(m)], 1), np.stack([np.outer(a, e).ravel() for e in np.eye(n)], 1)], 1)
    r = A @ np.outer(a, b).ravel() - y; J = A @ dX
    t = np.linalg.lstsq(J, r, rcond=1e-10)[0]
    return J, r, r - J @ t, dX
def K(A, c, p):                                      # <c, A d2X(p, p)>
    return c @ A @ (2 * np.outer(p[:m], p[m:])).ravel()
a, b = rng.standard_normal(m), rng.standard_normal(n); p = rng.standard_normal(m + n); vert = np.concatenate([a, -b])
J, r, rperp, _ = parts(A0, a, b)
print('second derivative along one tangent, three lifts')
for name, c in (('residual r', r), ('residual left after the Gauss-Newton step', rperp)):
    print('  %-44s' % name, ['%.6f' % (np.sum((J @ q)**2) + K(A0, c, q)) for q in (p, p + vert, p - 2 * vert)])
def iterate(mode, steps=9):
    a_, b_ = astar + 0.15 * da, bstar + 0.15 * db; out = []
    for _ in range(steps):
        J, r, rp, dX = parts(A0, a_, b_); H = J.T @ J
        if mode != 'GN':
            C = (rp @ A0).reshape(m, n); H = H + np.block([[np.zeros((m, m)), C], [C.T, np.zeros((n, n))]])
        s = -np.linalg.lstsq(H, J.T @ r, rcond=1e-9)[0]; a_, b_ = a_ + s[:m], b_ + s[m:]
        out.append(np.linalg.norm(np.outer(a_, b_) - Xstar))
    return out
astar, bstar = a, b
for _ in range(400):
    J, r, _, _ = parts(A0, astar, bstar); s = -np.linalg.lstsq(J, r, rcond=1e-10)[0]; astar, bstar = astar + .7 * s[:m], bstar + .7 * s[m:]
Xstar = np.outer(astar, bstar); da, db = rng.standard_normal(m), rng.standard_normal(n)
print('distance to the solution, per step')
for mode in ('GN', 'with the curvature'): print('  %-20s' % mode, ' '.join('%.0e' % e for e in iterate(mode)))
