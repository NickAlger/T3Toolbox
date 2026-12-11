"""Are the transposes Banach-space transposes, with no metric? A test by change of coordinates.

If J: X -> Y* and J^T: Y -> X* are typed as their signatures say, then under an INVERTIBLE, NON-ORTHOGONAL change of
basis A_i of each mode space V_i (and a rescaling s -> s/ell of the jet variable) every array must move by the law of
its declared type, and the transpose computed in the new coordinates must be the old result moved by X*'s law. A
hidden Euclidean identification (V_i with V_i*, or P with P*) would hold only for orthogonal A_i and ell = 1.

    vectors      w in V_i, c in V_i:      w' = A w            (arrays: w @ A.T)
    covectors    z in V_i*:               z' = A^{-T} z       (arrays: z @ inv(A))
    the point    D_i (nD, N), V_i (nU, N): mode leg in V_i*   (arrays: D @ inv(A))
    X* blocks    dual to V_i:             (arrays: Vblock @ A.T);  the TT blocks do not move
    jets         P: slot k times ell^k;   P*: slot k times ell^-k
"""
import numpy as np
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply_
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.t3_conversions import t3_to_dense

rng = np.random.default_rng(0)
shape, d = (4, 5, 6), 3
x = t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
frame, v0 = t3_orthogonal_representations(x)
p = tuple([rng.standard_normal(a.shape) for a in part] for part in v0)           # a direction: (V, H)
A = [rng.standard_normal((N, N)) + 3 * np.eye(N) for N in shape]                 # invertible, not orthogonal
Ai = [np.linalg.inv(a) for a in A]
print('cond(A_i):', [round(float(np.linalg.cond(a)), 1) for a in A], ' ||A^T A - I||:', [round(float(np.linalg.norm(a.T @ a - np.eye(len(a)))), 1) for a in A])

def rel(a, b):
    num = sum(float(np.linalg.norm(u - v)) for u, v in zip(a, b)); den = sum(float(np.linalg.norm(v)) for v in b)
    return num / den
def pair(a, b):
    return sum(float(np.sum(u * v)) for u, v in zip(a, b))
def jet_scale(arrs, ell, power, m):                 # slot k of each leading jet axis times ell^(power*k)
    out = []
    for a in arrs:
        for ax in range(m):
            k = np.arange(a.shape[ax]).reshape((-1,) + (1,) * (a.ndim - ax - 1))
            a = a * float(ell) ** (power * k)
        out.append(a)
    return out

frame2 = ([D @ ai for D, ai in zip(frame[0], Ai)],) + tuple(frame[1:])
p2 = ([V @ ai for V, ai in zip(p[0], Ai)], p[1])

for order, ell in (((), 1.0), ((2,), 1.7)):
    m = len(order)
    F_in = (2,) * m                                  # affine input jets
    ww = [rng.standard_normal(F_in + (7, N)) for N in shape]
    ww2 = jet_scale([w @ a.T for w, a in zip(ww, A)], ell, +1, m)                # vectors; P_in: slot k times ell^k
    print('\n=== order = %s, jet rescaling ell = %s' % (order, ell))

    Jp = probing.tv_probe(frame, p, ww, order)
    Jp2 = probing.tv_probe(frame2, p2, ww2, order)
    print('J p  moves as P (x) V_i* (covector, slot k * ell^k):   %.1e' % rel(Jp2, jet_scale([z @ ai for z, ai in zip(Jp, Ai)], ell, +1, m)))

    c = [rng.standard_normal(z.shape) for z in Jp]                               # any c in Y, not a J p
    Vb, Hb = probing.tv_probe_transpose(frame, ww, c, order)
    print('<c, J p> = <J^T c, p>  (plain pairings):                %.1e' % abs(pair(c, Jp) - pair(Vb, p[0]) - pair(Hb, p[1])))

    c_vec = jet_scale([ci @ a.T for ci, a in zip(c, A)], ell, -1, m)             # c as P* (x) V_i:  vector, ell^-k
    Vb2, Hb2 = probing.tv_probe_transpose(frame2, ww2, c_vec, order)
    print('J^T c, c moved as P* (x) V_i:   V blocks as X*: %.1e   H blocks unmoved: %.1e'
          % (rel(Vb2, [v @ a.T for v, a in zip(Vb, A)]), rel(Hb2, Hb)))

    c_cov = jet_scale([ci @ ai for ci, ai in zip(c, Ai)], ell, -1, m)            # control: c moved as a covector
    Vb3, Hb3 = probing.tv_probe_transpose(frame2, ww2, c_cov, order)
    print('   control, c moved as a COVECTOR of V_i:        %.1e   %.1e   (must fail)'
          % (rel(Vb3, [v @ a.T for v, a in zip(Vb, A)]), rel(Hb3, Hb)))
    if m:
        c_jet = jet_scale([ci @ a.T for ci, a in zip(c, A)], ell, +1, m)         # control: c's slots moved as P
        Vb4, Hb4 = probing.tv_probe_transpose(frame2, ww2, c_jet, order)
        print('   control, c moved as a JET (P, not P*):        %.1e   %.1e   (must fail)'
              % (rel(Vb4, [v @ a.T for v, a in zip(Vb, A)]), rel(Hb4, Hb)))

    x2 = ([B @ ai for B, ai in zip(x[0], Ai)], x[1])                             # the corewise transpose, at the point
    Tb, Gb = probing.t3_probe_corewise_transpose(x, ww, c, order)
    Tb2, Gb2 = probing.t3_probe_corewise_transpose(x2, ww2, c_vec, order)
    print('corewise J^T c:   Tucker blocks as X*: %.1e   TT blocks unmoved: %.1e'
          % (rel(Tb2, [t @ a.T for t, a in zip(Tb, A)]), rel(Gb2, Gb)))

    ca = rng.standard_normal(F_in[:0] + tuple(n + 1 for n in order) + (7,))      # apply: c in P*, one number per slot
    Va, Ha = apply_.tv_apply_transpose(frame, ww, ca, order)
    Va2, Ha2 = apply_.tv_apply_transpose(frame2, ww2, jet_scale([ca], ell, -1, m)[0], order)
    print('apply J^T c:      V blocks as X*: %.1e   H blocks unmoved: %.1e'
          % (rel(Va2, [v @ a.T for v, a in zip(Va, A)]), rel(Ha2, Ha)))

print('\n=== the ambient transpose (no jets)')
ww = [rng.standard_normal((7, N)) for N in shape]
c = [rng.standard_normal((7, N)) for N in shape]
ww2, c2 = [w @ a.T for w, a in zip(ww, A)], [ci @ a.T for ci, a in zip(c, A)]
def cp_dense(factors):                               # factors[k]: W + (R, N_k)  ->  W + (N_0, N_1, N_2)
    return np.einsum('wra,wrb,wrc->wabc', *factors)
R1 = cp_dense(probing.t3_probe_ambient_transpose(ww, c))
R2 = cp_dense(probing.t3_probe_ambient_transpose(ww2, c2))
as_vectors = np.einsum('wabc,ia,jb,kc->wijk', R1, *A)                             # moved as (x) V_i
as_T = np.einsum('wabc,ai,bj,ck->wijk', R1, *Ai)                                  # moved as the tensor T itself moves
T, T2 = t3_to_dense(x), t3_to_dense(([B @ ai for B, ai in zip(x[0], Ai)], x[1]))
print('the tensor T moves with inv(A) on every mode (check):        %.1e' % rel([T2], [np.einsum('abc,ai,bj,ck->ijk', T, *Ai)]))
print('ambient J^T c moves as (x) V_i, the DUAL of where T lives:   %.1e' % rel([R2], [as_vectors]))
print('ambient J^T c moves as T does:                               %.1e   (fails: to read it as a tensor like T needs a metric)' % rel([R2], [as_T]))
