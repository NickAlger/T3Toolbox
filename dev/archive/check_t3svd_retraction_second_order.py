"""Is the T3-SVD retraction (HOSVD on the Tucker layer, then TT-SVD of the core) a second-order
retraction on the fixed-rank T3 manifold?  Test: tangential part of the acceleration of
t -> R_X(t xi) must vanish.  Tangent projectors are built from the Jacobian of the
parameterisation (no hand formulas), so this is an independent check."""
import numpy as np

rng = np.random.default_rng(1)
d = 4
n = (5, 6, 6, 5)
r = (2, 3, 3, 2)
rho = (2, 3, 2)


def unfold(T, k):
    return np.moveaxis(T, k, 0).reshape(T.shape[k], -1)


def fold(M, k, shape):
    shp = list(shape); nk = shp.pop(k)
    return np.moveaxis(M.reshape([nk] + shp), 0, k)


def mode_prod(T, M, k):
    return fold(M @ unfold(T, k), k, T.shape[:k] + (M.shape[0],) + T.shape[k + 1:])


def tt_full(cores):
    T = cores[0]                      # (1, r1, rho1)
    for C in cores[1:]:
        T = np.tensordot(T, C, axes=([-1], [0]))
    return T.reshape(T.shape[1:-1])


def tucker(G, Us):
    X = G
    for k, U in enumerate(Us):
        X = mode_prod(X, U, k)
    return X


def phi(params):
    Us, cores = params
    return tucker(tt_full(cores), Us)


def hosvd(Y, ranks):
    Us = []
    for k in range(Y.ndim):
        Uk, _, _ = np.linalg.svd(unfold(Y, k), full_matrices=False)
        Us.append(Uk[:, :ranks[k]])
    G = Y
    for k, U in enumerate(Us):
        G = mode_prod(G, U.T, k)
    return G, Us


def tt_svd(G, ranks):
    cores = []
    C = G.reshape(1, -1)
    rprev = 1
    for k in range(G.ndim - 1):
        C = C.reshape(rprev * G.shape[k], -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        U, s, Vt = U[:, :ranks[k]], s[:ranks[k]], Vt[:ranks[k]]
        cores.append(U.reshape(rprev, G.shape[k], ranks[k]))
        C = (s[:, None] * Vt)
        rprev = ranks[k]
    cores.append(C.reshape(rprev, G.shape[-1], 1))
    return cores


def t3_svd_retraction(Y):
    G, Us = hosvd(Y, r)
    return tucker(tt_full(tt_svd(G, rho)), Us)


def hosvd_only_retraction(Y):          # Tucker-manifold retraction, for comparison
    G, Us = hosvd(Y, r)
    return tucker(G, Us)


# ---- random point on the T3 manifold (orthonormal factors, TT core)
Us = [np.linalg.qr(rng.standard_normal((n[k], r[k])))[0] for k in range(d)]
cores = tt_svd(rng.standard_normal(r), rho)   # well-conditioned TT core of exact ranks rho
params = (Us, cores)
X = phi(params)


# ---- tangent projector from the Jacobian of the parameterisation
def flatten(p):
    return np.concatenate([a.ravel() for a in p[0]] + [c.ravel() for c in p[1]])


def unflatten(v, like):
    out_U, out_C, i = [], [], 0
    for a in like[0]:
        out_U.append(v[i:i + a.size].reshape(a.shape)); i += a.size
    for c in like[1]:
        out_C.append(v[i:i + c.size].reshape(c.shape)); i += c.size
    return (out_U, out_C)


def jacobian(p, eps=1e-6):
    v0 = flatten(p)
    cols = []
    for i in range(v0.size):
        e = np.zeros_like(v0); e[i] = eps
        cols.append((phi(unflatten(v0 + e, p)) - phi(unflatten(v0 - e, p))).ravel() / (2 * eps))
    return np.array(cols).T


J = jacobian(params)
Q, s, _ = np.linalg.svd(J, full_matrices=False)
rank = int(np.sum(s > 1e-8 * s[0]))
print(f"Jacobian singular values: max {s[0]:.3e}, min nonzero {s[rank-1]:.3e}, next {s[rank]:.3e}")
Q = Q[:, :rank]
rr = (1,) + tuple(rho) + (1,)
expected_dim = sum(n[k] * r[k] - r[k] * r[k] for k in range(d)) + \
    sum(rr[k] * r[k] * rr[k + 1] for k in range(d)) - sum(x * x for x in rho)
print(f"tangent space dim from Jacobian = {rank}, expected = {expected_dim}")
P = lambda Z: (Q @ (Q.T @ Z.ravel())).reshape(n)

# random tangent vector
xi = P(rng.standard_normal(n))
xi /= np.linalg.norm(xi)

print("\nTangential / normal parts of the retraction acceleration (should -> 0 for 2nd order):")
for name, R in [("T3-SVD (HOSVD + TT-SVD)", t3_svd_retraction)]:
    for h in [4e-2, 2e-2, 1e-2, 5e-3]:
        acc = (R(X + h * xi) - 2 * X + R(X - h * xi)) / h ** 2
        acc2 = (R(X + 2*h * xi) - 2 * X + R(X - 2*h * xi)) / (2*h) ** 2
        rich = (4 * acc - acc2) / 3
        print(f"  {name}: h={h:.1e}  |P acc| = {np.linalg.norm(P(acc)):.3e}  |P acc_richardson| = {np.linalg.norm(P(rich)):.3e}   |acc| = {np.linalg.norm(acc):.3e}")

# For contrast: a deliberately first-order retraction = parameterisation retraction
# R(t xi) = Phi(theta + t theta_dot), with theta_dot the minimum-norm lift of xi.
theta_dot = np.linalg.lstsq(J, xi.ravel(), rcond=None)[0]
v0 = flatten(params)
Rparam = lambda t: phi(unflatten(v0 + t * theta_dot, params))
print("\nContrast — parameterisation retraction (expected first order only):")
for h in [1e-2, 5e-3]:
    acc = (Rparam(h) - 2 * X + Rparam(-h)) / h ** 2
    print(f"  h={h:.1e}  |P acc| = {np.linalg.norm(P(acc)):.3e}   |acc| = {np.linalg.norm(acc):.3e}")

# Also: FD Hessian of a quadratic objective along both retractions vs explicit formula
m = 80
A = rng.standard_normal((m, X.size)); y = rng.standard_normal(m)
f = lambda Y: 0.5 * np.sum((A @ Y.ravel() - y) ** 2)
egrad = (A.T @ (A @ X.ravel() - y)).reshape(n)
Nf = egrad - P(egrad)
# second fundamental form via acceleration of the parameterisation curve (normal part)
h = 5e-3
acc_param = (Rparam(h) - 2 * X + Rparam(-h)) / h ** 2
II = acc_param - P(acc_param)
hess_riem = np.sum((A @ xi.ravel()) ** 2) + np.vdot(Nf, II)
hess_param = np.sum((A @ xi.ravel()) ** 2) + np.vdot(egrad, acc_param)
d2 = lambda fn: (fn(h) - 2 * fn(0.0) + fn(-h)) / h ** 2
print("\nQuadratic forms:")
print(f"  Gauss-Newton |A xi|^2                               = {np.sum((A @ xi.ravel()) ** 2):.6f}")
print(f"  Riemannian Hessian  |A xi|^2 + <N, II(xi,xi)>        = {hess_riem:.6f}")
print(f"  FD d2/dt2 f(T3-SVD retraction)                       = {d2(lambda t: f(t3_svd_retraction(X + t * xi))):.6f}")
print(f"  level-1 (parameter-space) |A xi|^2 + <egrad, D2Phi>  = {hess_param:.6f}")
print(f"  FD d2/dt2 f(parameterisation retraction)             = {d2(lambda t: f(Rparam(t))):.6f}")
print(f"  |Riemannian grad| = {np.linalg.norm(P(egrad)):.3f},  |normal part N| = {np.linalg.norm(Nf):.3f}")
