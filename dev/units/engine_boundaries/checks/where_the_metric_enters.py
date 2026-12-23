"""The second derivative of f on the rank-1 matrices X = a b^T, along ONE tangent vector p = da b^T + a db^T, computed from lifts
(da + s a, db - s b), which all represent p. f = 0.5 |X - Y|^2, df = X - Y. Numpy only."""
import numpy as np
rng = np.random.default_rng(0); a, b, da, db = (rng.standard_normal(k) for k in (4, 3, 4, 3)); X = np.outer(a, b)
p = np.outer(da, b) + np.outer(a, db)
basis = [np.outer(e, b) for e in np.eye(4)] + [np.outer(a, e) for e in np.eye(3)]
T = np.linalg.svd(np.array([t.ravel() for t in basis]).T)[0][:, :6]                  # the tangent space, as columns
def second(c, s):                                                                    # <p, p> + <c, (d/dt)^2 X(t)>
    return np.sum(p * p) + np.sum(c * 2 * np.outer(da + s * a, db - s * b))
def tangent_part(df, G):                                                             # the G-gradient on the manifold, as a covector on
    t = T @ np.linalg.solve(T.T @ G @ T, T.T @ df.ravel())                           # the whole space: it agrees with df on tangents
    return (G @ t).reshape(df.shape)
Q = rng.standard_normal((12, 12)); other = Q @ Q.T + np.eye(12); hs = np.eye(12)
row = lambda name, f: print('%-66s' % name, '  '.join('%9.4f' % f(s) for s in (0., 1., -2.)))
print('%-66s' % 'lift s =', '  '.join('%9s' % s for s in ('0', '1', '-2')))
df = X - rng.standard_normal(X.shape)
row('not critical: d2(f o Phi) alone, no metric', lambda s: second(df, s))
row('not critical: df less its tangent part, usual metric', lambda s: second(df - tangent_part(df, hs), s))
row('not critical: df less its tangent part, another metric', lambda s: second(df - tangent_part(df, other), s))
n = df - tangent_part(df, hs)                                                        # a df that vanishes on the tangent space
row('critical point: d2(f o Phi) alone, no metric', lambda s: second(n, s))
row('critical point: corrected with another metric', lambda s: second(n - tangent_part(n, other), s))
