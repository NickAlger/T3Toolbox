"""Why the metric's formula, the dot product of gauged coordinates, belongs to the open environment (and to 1 at size 1)."""
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
np.random.seed(0); M = t3m.MANIFOLD; op = dict(left_boundary=None, right_boundary=None)
x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 2)); f = M.base_point(x, **op).frame
u, v = M.randn(f, **op), M.randn(f, **op); U, V = u.to_dense(**op), v.to_dense(**op); a, b = np.ones(3), np.ones(2)
print('coordinate dot       ', float(u.coordinate_dot(v)))
print('summed over the legs ', float(np.sum(U * V)))
print('closed with ones     ', float(np.sum(np.einsum('a,aijkb,b', a, U, b) * np.einsum('a,aijkb,b', a, V, b))))
D, L = f.down_tucker_cores, f.left_tt_cores          # the left basis up to bond 1: Q_(a i) j
Q = np.einsum('anj,ni->aij', L[0], D[0])
print('Q^T Q, leg summed    ', np.round(np.einsum('aij,aik->jk', Q, Q), 6).tolist())
print('Q^T Q, leg closed    ', np.round(np.einsum('a,aij,b,bik->jk', a, Q, a, Q), 3).tolist())
# the tangents that the closed ends cannot see
import t3toolbox.tangent_vectors as bvf
n = sum(np.size(c) for s in u.coordinates for c in s); basis = []
shapes = [[c.shape for c in s] for s in u.coordinates]
for k in range(n):
    e = np.zeros(n); e[k] = 1; out, p = [], 0
    for s in shapes:
        part = []
        for q in s: m = int(np.prod(q)); part.append(e[p:p+m].reshape(q)); p += m
        out.append(tuple(part))
    basis.append(bvf.T3Tangent(f, tuple(out)).to_dense(**op))
B = np.stack(basis); r = lambda A: np.linalg.matrix_rank(A.reshape(n, -1), tol=1e-9)
print('dimension of the tangent space', r(B), '; seen through the closed ends', r(np.einsum('a,naijkb,b->nijk', a, B, b)))
# the closed metric, the right way: close the point, take ITS orthonormal frame, move the vectors there
g = M.base_point(x.squash_tails(a, b)).frame; uc, vc = (M.transport(w.squash_tails(a, b), g) for w in (u, v))
print('dot after squash + new frame  ', float(uc.coordinate_dot(vc)))
