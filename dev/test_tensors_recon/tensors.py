"""Example tensors made from formulas or small solvers. Reconnaissance, not library code.

TENSORS maps a name to (family, source, make). make() returns a dense array, on a grid small enough for SVDs. A tensor whose entries
are a function of the index (most of them) could be sampled at any size without forming it; the solvers could not.
Grids are uniform midpoints of the box. "own" as a source: a standard object, in a form chosen here."""
import itertools, math
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.special import ndtr

TENSORS = {}
def add(name, family, source):
    def keep(fn): TENSORS[name] = (family, source, fn); return fn
    return keep
def mid(a, b, N): return a + (b - a) * (np.arange(N) + .5) / N
def on(f, box, N):                                       # f of the coordinates, on the grid of the box
    return np.broadcast_to(f(*np.meshgrid(*[mid(a, b, N) for a, b in box], indexing='ij', sparse=True)), (N,) * len(box)).astype(float)
def fun(name, family, source, box, N, f): TENSORS[name] = (family, source, lambda: on(f, box, N))
S = sum
def prod(xs): return math.prod(xs)

# ---------------------------------------------------------------- structured
A = 'structured'
fun('Hilbert 1/(1+i+..)', A, 'Shi-Townsend 2021', [(-.5, 7.5)] * 6, 8, lambda *x: 1 / (1 + S(x)))
fun('1/norm(i)', A, 'Steinlechner 2016', [(.5, 8.5)] * 6, 8, lambda *x: 1 / np.sqrt(S(t * t for t in x)))
fun('exp(-norm x)', A, 'Steinlechner 2016', [(0, 1)] * 6, 8, lambda *x: np.exp(-np.sqrt(S(t * t for t in x))))
fun('sin of sum', A, 'Gorodetsky-Jakeman 2018', [(-1, 1)] * 6, 8, lambda *x: np.sin(S(x)))
fun('cos(20 xyz)', A, 'own, after Shi-Townsend', [(0, 1)] * 3, 40, lambda x, y, z: np.cos(20 * x * y * z))
fun('max(x)', A, 'own', [(0, 1)] * 6, 8, lambda *x: np.maximum.reduce(np.broadcast_arrays(*x)))
fun('log of sum', A, 'own', [(.01, 1)] * 6, 8, lambda *x: np.log(S(x)))
fun('indicator of a simplex', A, 'own', [(0, 1)] * 6, 8, lambda *x: S(x) < 3)
fun('indicator of a ball', A, 'own', [(-1, 1)] * 6, 8, lambda *x: S(t * t for t in x) < 2)
fun('Coulomb, two particles', 'physics', 'own', [(0, 1)] * 3 + [(1.05, 2.05)] + [(0, 1)] * 2, 8, lambda a, b, c, x, y, z: 1 / np.sqrt((a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2))
fun('Yukawa, overlapping boxes', 'physics', 'own', [(0, 1)] * 3 + [(.03, 1.03)] * 3, 8, lambda a, b, c, x, y, z: (lambda q: np.exp(-q) / q)(np.sqrt((a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2)))

def pairs(order): return lambda *x: S(S((x[order[k]] * x[order[k + 1]]) ** m for m in range(4)) for k in range(0, 8, 2))
fun('sum of pairs, in order', A, 'Grelier-Nouy-Chevreuil 2018', [(-1, 1)] * 8, 4, pairs((0, 1, 2, 3, 4, 5, 6, 7)))
fun('sum of pairs, far apart', A, 'Grelier-Nouy-Chevreuil 2018', [(-1, 1)] * 8, 4, pairs((0, 4, 1, 5, 2, 6, 3, 7)))
def tree(x): return x[0] if len(x) == 1 else (2 + tree(x[:len(x) // 2]) * tree(x[len(x) // 2:])) ** 2 / 9
fun('tree of compositions', A, 'Grelier-Nouy-Chevreuil 2018', [(-1, 1)] * 8, 4, lambda *x: tree(x))

# ---------------------------------------------------------------- engineering models, VLSE
B, V = 'engineering', 'VLSE'
@add('OTL circuit', B, V + ', Gorodetsky-Jakeman')
def _():
    def f(b1, b2, rf, c1, c2, be):
        v, q = 12 * b2 / (b1 + b2), be * (c2 + 9)
        return (v + .74) * q / (q + rf) + 11.35 * rf / (q + rf) + .74 * rf * q / ((q + rf) * c1)
    return on(f, [(50, 150), (25, 70), (.5, 3), (1.2, 2.5), (.25, 1.2), (50, 300)], 8)
@add('piston', B, V + ', TT-ANOVA-ALS')
def _():
    def f(M, s, V0, k, P0, Ta, T0):
        a = P0 * s + 19.62 * M - k * V0 / s
        v = s / (2 * k) * (np.sqrt(a * a + 4 * k * P0 * V0 / T0 * Ta) - a)
        return 2 * np.pi * np.sqrt(M / (k + s * s * P0 * V0 / T0 * Ta / v ** 2))
    return on(f, [(30, 60), (.005, .02), (.002, .01), (1000, 5000), (9e4, 1.1e5), (290, 296), (340, 360)], 6)
fun('borehole', B, V + ', Poussot-Vassal #30', [(.05, .15), (100, 50000), (63070, 115600), (990, 1110), (63.1, 116), (700, 820), (1120, 1680), (9855, 12045)], 5,
    lambda rw, r, Tu, Hu, Tl, Hl, L, K: 2 * np.pi * Tu * (Hu - Hl) / (np.log(r / rw) * (1 + 2 * L * Tu / (np.log(r / rw) * rw ** 2 * K) + Tu / Tl)))
fun('wing weight', B, V + ', Gorodetsky-Jakeman', [(150, 200), (220, 300), (6, 10), (-10, 10), (16, 45), (.5, 1), (.08, .18), (2.5, 6), (1700, 2500), (.025, .08)], 4,
    lambda Sw, Wf, a, la, q, l, tc, Nz, Wd, Wp: (lambda c: .036 * Sw ** .758 * Wf ** .0035 * (a / c ** 2) ** .6 * q ** .006 * l ** .04 * (100 * tc / c) ** -.3 * (Nz * Wd) ** .49 + Sw * Wp)(np.cos(np.radians(la))))
@add('robot arm', B, V)
def _():
    def f(*x):
        th, L = x[:4], x[4:]; ang = list(itertools.accumulate(th))
        return np.hypot(S(l * np.cos(a) for l, a in zip(L, ang)), S(l * np.sin(a) for l, a in zip(L, ang)))
    return on(f, [(0, 2 * np.pi)] * 4 + [(0, 1)] * 4, 5)
fun('short column', B, V + ' (box chosen here)', [(5, 15), (15, 25), (3, 7), (1200, 2800), (200, 800)], 10, lambda b, h, Y, M, P: 1 - 4 * M / (b * h * h * Y) - (P / (b * h * Y)) ** 2)
fun('Friedman', B, V, [(0, 1)] * 5, 10, lambda a, b, c, d, e: 10 * np.sin(np.pi * a * b) + 20 * (c - .5) ** 2 + 10 * d + 5 * e)
fun('Dette-Pepelyshev 8-D', B, V, [(0, 1)] * 8, 5, lambda *x: 4 * (x[0] - 2 + 8 * x[1] - 8 * x[1] ** 2) ** 2 + (3 - 4 * x[1]) ** 2 + 16 * np.sqrt(x[2] + 1) * (2 * x[2] - 1) ** 2 + S(i * np.log(1 + S(x[2:i])) for i in range(4, 9)))
fun('Gramacy-Lee 2009', B, V, [(0, 1)] * 6, 8, lambda a, b, c, d, e, f: np.exp(np.sin((.9 * (a + .48)) ** 10)) + b * c + d + 0 * (e + f))
fun('Ishigami', B, V, [(-np.pi, np.pi)] * 3, 40, lambda a, b, c: np.sin(a) + 7 * np.sin(b) ** 2 + .1 * c ** 4 * np.sin(a))
fun('Sobol g', B, V, [(0, 1)] * 6, 8, lambda *x: prod((abs(4 * t - 2) + (i - 1) / 2) / (1 + (i - 1) / 2) for i, t in enumerate(x)))

# ---------------------------------------------------------------- optimization test functions
C, T = 'optimization', 'teneva_bm, VLSE'
def opt(name, a, b, f, d=6, N=8): fun(name, C, T, [(a, b)] * d, N, f)
opt('Ackley', -32.768, 32.768, lambda *x: -20 * np.exp(-.2 * np.sqrt(S(t * t for t in x) / len(x))) - np.exp(S(np.cos(2 * np.pi * t) for t in x) / len(x)) + 20 + np.e)
opt('Alpine', -10, 10, lambda *x: S(abs(t * np.sin(t) + .1 * t) for t in x))
opt('Dixon-Price', -10, 10, lambda *x: (x[0] - 1) ** 2 + S((i + 1) * (2 * x[i] ** 2 - x[i - 1]) ** 2 for i in range(1, len(x))))
opt('Griewank', -600, 600, lambda *x: S(t * t for t in x) / 4000 - prod(np.cos(t / np.sqrt(i + 1)) for i, t in enumerate(x)) + 1)
opt('Michalewicz', 0, np.pi, lambda *x: -S(np.sin(t) * np.sin((i + 1) * t * t / np.pi) ** 20 for i, t in enumerate(x)))
opt('Rastrigin', -5.12, 5.12, lambda *x: S(10 + t * t - 10 * np.cos(2 * np.pi * t) for t in x))
opt('Rosenbrock', -2.048, 2.048, lambda *x: S(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2 for i in range(len(x) - 1)))
opt('Schaffer', -100, 100, lambda *x: S(.5 + (np.sin(np.sqrt(x[i] ** 2 + x[i + 1] ** 2)) ** 2 - .5) / (1 + .001 * (x[i] ** 2 + x[i + 1] ** 2)) ** 2 for i in range(len(x) - 1)))
opt('Schwefel', -500, 500, lambda *x: 418.9829 * len(x) - S(t * np.sin(np.sqrt(abs(t))) for t in x))
opt('Salomon', -100, 100, lambda *x: (lambda q: 1 - np.cos(2 * np.pi * q) + .1 * q)(np.sqrt(S(t * t for t in x))))
opt('Zakharov', -5, 10, lambda *x: (lambda q: S(t * t for t in x) + q ** 2 + q ** 4)(S(.5 * (i + 1) * t for i, t in enumerate(x))))

# ---------------------------------------------------------------- Genz integrands; rational functions
rng = np.random.default_rng(0); c6, w6 = rng.random(6), rng.random(6); c6 = c6 / c6.sum()
def gz(name, f): fun('Genz ' + name, 'Genz', 'Genz 1984, VLSE', [(0, 1)] * 6, 8, f)
gz('oscillatory', lambda *x: np.cos(2 * np.pi * w6[0] + 9 * S(c * t for c, t in zip(c6, x))))
gz('product peak', lambda *x: prod(1 / ((7.25 * c) ** -2 + (t - w) ** 2) for c, w, t in zip(c6, w6, x)))
gz('corner peak', lambda *x: (1 + 1.85 * S(c * t for c, t in zip(c6, x))) ** -7.)
gz('discontinuous', lambda *x: np.where((x[0] > .5) | (x[1] > .5), 0, np.exp(4.3 * S(c * t for c, t in zip(c6, x)))))
R, P = 'rational', 'Poussot-Vassal 2025 '
fun('sum over cosines', R, P + '#27 (box here)', [(-4, 4)] * 5, 10, lambda *x: S(x) / (10 + S(np.cos(t) for t in x)))
fun('exp(product)/quartic', R, P + '#22 (box here)', [(-1, 1)] * 4, 16, lambda a, b, c, d: np.exp(a * b * c * d) / (a * a + b * b - c * d + 3))
fun('10-variable rational', R, P + '#46 (box here)', [(1, 3)] * 10, 4, lambda a, b, c, d, e, f, g, h, i, j: 1 / (a + b * b * c + d + e + f + g * h + i * i + j))

# ---------------------------------------------------------------- probability
D = 'probability'
def gauss(Q): return lambda *x: np.exp(-.5 * S(Q[i, j] * x[i] * x[j] for i in range(len(x)) for j in range(len(x))))
idx = np.arange(6)
fun('Gaussian, chain correlation .9', D, 'Rohrbach et al. 2022', [(-3, 3)] * 6, 8, gauss(np.linalg.inv(.9 ** abs(idx[:, None] - idx))))
W_ = np.random.default_rng(1).standard_normal((6, 6))
fun('Gaussian, random covariance', D, 'Rohrbach et al. 2022', [(-3, 3)] * 6, 8, gauss(W_ @ W_.T / 6 + .1 * np.eye(6)))
fun('Rosenbrock density', D, 'after Dolgov et al. 2020 (milder)', [(-2, 2)] * 6, 8, lambda *x: np.exp(-.5 * S(x[i] ** 2 + (x[i + 1] + x[i] ** 2) ** 2 for i in range(5))))
M_ = np.random.default_rng(2).uniform(-2, 2, (5, 6))
fun('mixture of 5 Gaussians', D, 'own', [(-3, 3)] * 6, 8, lambda *x: S(np.exp(-2 * S((t - m) ** 2 for t, m in zip(x, mu))) for mu in M_))
fun('Student t, joint', D, 'own', [(-4, 4)] * 6, 8, lambda *x: (1 + S(t * t for t in x) / 3) ** -4.5)
def spins(d): return np.array(list(itertools.product((-1, 1), repeat=d)))
def edges(a, b): return [(i * b + j, i * b + j + 1) for i in range(a) for j in range(b - 1)] + [(i * b + j, i * b + j + b) for i in range(a - 1) for j in range(b)]
TENSORS['Ising 3x5, Gibbs weights'] = (D, 'own', lambda: np.exp(.4407 * S(spins(15)[:, i] * spins(15)[:, j] for i, j in edges(3, 5))).reshape((2,) * 15))
@add('spin glass, Gibbs weights', D, 'own')
def _():
    s, J = spins(14), np.triu(np.random.default_rng(3).standard_normal((14, 14)), 1) / 14 ** .5
    return np.exp(np.einsum('si,ij,sj->s', s, J, s)).reshape((2,) * 14)

# ---------------------------------------------------------------- physics, differential equations
F = 'physics'
fun('Henon-Heiles potential', F, 'Nouy 2019', [(-3, 3)] * 6, 8, lambda *x: .5 * S(t * t for t in x) + .2 * S(x[i] * x[i + 1] ** 2 - x[i] ** 3 for i in range(5)) + .0025 * S((x[i] + x[i + 1] ** 2) ** 2 for i in range(5)))
fun('two-stream distribution', F, 'kinetic theory (own form)', [(0, 1)] * 3 + [(-5, 5)] * 3, 8, lambda x, y, z, u, v, w: (1 + .1 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y) + .05 * np.cos(2 * np.pi * z)) * (np.exp(-.5 * (u - 2) ** 2) + np.exp(-.5 * (u + 2) ** 2)) * np.exp(-.5 * (v * v + w * w)))
fun('Maxwellian, varying flow', F, 'kinetic theory (own form)', [(0, 1)] * 3 + [(-5, 5)] * 3, 8, lambda x, y, z, u, v, w: (lambda Te: Te ** -1.5 * np.exp(-((u - np.sin(2 * np.pi * x)) ** 2 + (v - np.cos(2 * np.pi * y)) ** 2 + w * w) / (2 * Te)))(1 + .5 * np.sin(2 * np.pi * (x + y + z))))
fun('moving front', F, 'own', [(0, 1), (0, 1), (.5, 1.5), (.005, .05)], 16, lambda x, t, c, e: .5 * (1 - np.tanh((x - c * t) / (2 * e))))
@add('Poisson solution, 3-D', F, 'Shi-Townsend 2021')
def _():
    N = 40; k = np.arange(1, N + 1); Q = np.sqrt(2 / (N + 1)) * np.sin(np.pi * np.outer(k, k) / (N + 1)); l = 4 * np.sin(np.pi * k / 2 / (N + 1)) ** 2
    u = np.einsum('ai,bj,ck,ijk->abc', Q, Q, Q, np.einsum('ia,jb,kc->ijk', Q, Q, Q) / (l[:, None, None] + l[:, None] + l), optimize=True)
    return u
@add('cookie problem, 4 disks', F, 'Steinlechner 2016, TT-ANOVA-ALS')
def _():                                                 # finite volumes on 24 x 24, mean temperature; p in [1/2, 2]
    n, N = 24, 8; x = (np.arange(n) + .5) / n; X, Y = np.meshgrid(x, x, indexing='ij'); rho = 1 / 10
    disk = np.zeros((n, n), int)
    for m, (s, t) in enumerate(itertools.product((1, 2), (1, 2))): disk[(X - rho * (4 * s - 1)) ** 2 + (Y - rho * (4 * t - 1)) ** 2 < rho ** 2] = m + 1
    def solve(p):
        a = np.array((1.,) + p)[disk]; I = np.arange(n * n).reshape(n, n); diag = np.zeros((n, n)); r, c, v = [], [], []
        for ax in (0, 1):
            a0, a1 = np.moveaxis(a, ax, 0)[:-1], np.moveaxis(a, ax, 0)[1:]; h = 2 * a0 * a1 / (a0 + a1)
            i0, i1 = np.moveaxis(I, ax, 0)[:-1], np.moveaxis(I, ax, 0)[1:]; g = np.moveaxis(diag, ax, 0)
            g[:-1] += h; g[1:] += h; g[0] += 2 * np.moveaxis(a, ax, 0)[0]; g[-1] += 2 * np.moveaxis(a, ax, 0)[-1]
            r += [i0.ravel(), i1.ravel()]; c += [i1.ravel(), i0.ravel()]; v += [-h.ravel()] * 2
        K = sp.csc_matrix((np.concatenate(v + [diag.ravel()]), (np.concatenate(r + [I.ravel()]), np.concatenate(c + [I.ravel()]))))
        return spl.spsolve(K, np.full(n * n, 1 / n ** 2)).mean()
    return np.array([solve(p) for p in itertools.product(mid(.5, 2, N), repeat=4)]).reshape((N,) * 4)
@add('toggle switch, stationary', F, 'after Dolgov-Khoromskij 2015')
def _():                                                 # two genes that repress each other: copy numbers of both, over two parameters
    N, out = 24, []
    for al in mid(8, 20, 12):
        for be in mid(1, 3, 12):
            I = np.arange(N * N).reshape(N, N); m = np.arange(N); up = al / (1 + (m / 4.) ** be); r, c, v = [], [], []
            for to, fr, rate in ((I[1:], I[:-1], np.tile(up, (N - 1, 1))), (I[:, 1:], I[:, :-1], np.tile(up[:, None], (1, N - 1))),
                                 (I[:-1], I[1:], np.tile(m[1:, None], (1, N))), (I[:, :-1], I[:, 1:], np.tile(m[1:], (N, 1)))):
                r += [to.ravel(), fr.ravel()]; c += [fr.ravel()] * 2; v += [rate.ravel(), -rate.ravel()]
            K = sp.csc_matrix((np.concatenate(v).astype(float), (np.concatenate(r), np.concatenate(c)))).tolil(); K[0] = 1.
            out.append(spl.spsolve(K.tocsc(), np.eye(1, N * N)[0]).reshape(N, N))
    return np.array(out).reshape(12, 12, N, N)

# ---------------------------------------------------------------- quantum states (2 x ... x 2)
Q = 'quantum'
def ground(d, bonds, jx, jz, hx):                        # spin 1/2: sum jx (XX + YY) + jz ZZ over bonds, hx X at each site
    s, I = spins(d), np.arange(2 ** d); w = 2 ** np.arange(d)[::-1]; H = sp.diags(sum(jz * s[:, i] * s[:, j] for i, j in bonds).astype(float)).tocsr()
    for i, j in bonds if jx else ():
        k = I[s[:, i] != s[:, j]]; H = H + sp.csr_matrix((np.full(len(k), 2. * jx), (k, k ^ (w[i] + w[j]))), shape=H.shape)
    for i in range(d) if hx else (): H = H + sp.csr_matrix((np.full(len(I), float(hx)), (I, I ^ w[i])), shape=H.shape)
    return spl.eigsh(H, k=1, which='SA', v0=np.random.default_rng(0).standard_normal(2 ** d))[1][:, 0].reshape((2,) * d)
chain = lambda d: [(i, i + 1) for i in range(d - 1)]
TENSORS['Heisenberg chain, ground state'] = (Q, 'standard', lambda: ground(14, chain(14), 1, 1, 0))
TENSORS['Heisenberg 3x4, ground state'] = (Q, 'standard', lambda: ground(12, edges(3, 4), 1, 1, 0))
TENSORS['critical Ising chain, ground state'] = (Q, 'standard', lambda: ground(14, chain(14), 0, -1, -1))
def special(d, on_): x = np.zeros((2,) * d); [x.__setitem__(i, 1.) for i in on_]; return x
TENSORS['GHZ state'] = (Q, 'standard', lambda: special(12, [(0,) * 12, (1,) * 12]))
TENSORS['W state'] = (Q, 'standard', lambda: special(12, [tuple(int(i == j) for i in range(12)) for j in range(12)]))

# ---------------------------------------------------------------- combinatorial, finance, derivatives, quantized
G = 'combinatorial'
@add('matrix multiplication 4x4', G, 'FROSTT')
def _():
    x = np.zeros((16,) * 3)
    for i, j, k in itertools.product(range(4), repeat=3): x[4 * i + j, 4 * j + k, 4 * k + i] = 1
    return x
TENSORS['determinant 6x6'] = (G, 'standard', lambda: _det(6))
def _det(d):
    x = np.zeros((d,) * d)
    for p in itertools.permutations(range(d)): x[p] = np.linalg.det(np.eye(d)[list(p)])
    return x
@add('QUBO energy, max-cut', G, 'teneva_bm')
def _():
    s, J = (spins(14) + 1) / 2, np.triu(np.random.default_rng(4).random((14, 14)) < .5, 1)
    return np.einsum('si,ij,sj->s', s, J * 1., 1 - s).reshape((2,) * 14) + np.einsum('si,ij,sj->s', 1 - s, J * 1., s).reshape((2,) * 14)
H = 'finance'
fun('basket call payoff', H, 'after Glau et al. 2020', [(60, 140)] * 6, 8, lambda *x: np.maximum(S(x) / 6 - 100, 0))
fun('Black-Scholes price', H, 'Glau et al. 2020 (own box)', [(60, 140), (80, 120), (.1, 2), (.1, .6), (0, .08)], 10, lambda s, K, T, v, r: (lambda d: s * ndtr(d) - K * np.exp(-r * T) * ndtr(d - v * np.sqrt(T)))((np.log(s / K) + (r + v * v / 2) * T) / (v * np.sqrt(T))))
Y = 'derivatives, moments'
@add('4th cumulant, softmax', Y, 'own')
def _():                                                 # 4th derivative of log sum exp(A x): symmetric
    A_ = np.random.default_rng(5).standard_normal((40, 14)) / np.arange(1, 15); p = np.exp(A_[:, 0]); p /= p.sum(); A_ = A_ - p @ A_
    m4 = np.einsum('s,sa,sb,sc,sd->abcd', p, A_, A_, A_, A_, optimize=True); c = np.einsum('s,sa,sb->ab', p, A_, A_)
    return m4 - np.einsum('ab,cd->abcd', c, c) - np.einsum('ac,bd->abcd', c, c) - np.einsum('ad,bc->abcd', c, c)
@add('3rd derivative, log-permeability', Y, 'own (Bayesian inversion)')
def _():                                                 # u(1) of -(e^m u')' = 1, u(0) = 0, flux 0 at 1, along smooth modes of m: 3rd derivative at 0
    N, s = 24, mid(0, 1, 400); phi = np.array([np.sqrt(2) * np.cos(np.pi * k * s) / (1 + k) ** 2 for k in range(N)])
    return -np.einsum('s,as,bs,cs->abc', (1 - s) / 400, phi, phi, phi, optimize=True)
Z = 'quantized, 2^18 points'
def qtt(name, f): TENSORS['QTT ' + name] = (Z, 'after QTCI literature', lambda: f((np.arange(2 ** 18) + .5) / 2 ** 18).reshape((2,) * 18))
qtt('x^x', lambda t: t ** t)
qtt('oscillating with peaks', lambda t: np.cos(300 * t * t) * np.exp(-3 * t) + np.exp(-1e6 * (t - .3) ** 2))
qtt('Weierstrass', lambda t: S(.6 ** k * np.cos(7 ** k * np.pi * t) for k in range(12)))
qtt('Brownian path', lambda t: np.cumsum(np.random.default_rng(6).standard_normal(len(t))))

# ---------------------------------------------------------------- controls
K = 'control'
def rand_t3(decay, noise=0., d=6, N=8, n=4, r=6):
    g = np.random.default_rng(7); x = np.ones((1, 1))
    for i in range(d):
        rr = 1 if i == d - 1 else r; core = np.einsum('anb,nk->akb', g.standard_normal((x.shape[-1], n, rr)) * decay ** np.arange(rr), np.linalg.qr(g.standard_normal((N, n)))[0].T)
        x = np.einsum('xa,akb->xkb', x, core).reshape(-1, rr)
    x = x.reshape((N,) * d); return x + noise * np.sqrt(np.mean(x ** 2)) * g.standard_normal(x.shape)
TENSORS['random T3 (4; 6), flat'] = (K, 'own', lambda: rand_t3(1.))
TENSORS['random T3 (4; 6), decaying'] = (K, 'own', lambda: rand_t3(.2))
TENSORS['random T3 + 1% noise'] = (K, 'own', lambda: rand_t3(1., .01))
TENSORS['white noise'] = (K, 'own', lambda: np.random.default_rng(8).standard_normal((8,) * 6))
