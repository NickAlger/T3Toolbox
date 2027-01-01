"""The test of the cut: one alignment step of a chain, and the same step done on two pieces of it that exchange messages.

A piece runs the four sweeps of ``_align_step`` with the same bodies. The one difference is where they start: at the cut, from what the neighbour found there; for a still
environment, from nothing. First pass: x, s at the cut. Second pass: f, z at the cut.

Run it with PYTHONPATH at the root of the repository. It calls private functions of ``backend/algebra/augmented_frames.py``, as they were on 2026-12-31."""
import itertools
import numpy as np
import t3toolbox.backend.algebra.augmented_frames as af
import t3toolbox.backend.algebra.ranks as rk
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations

ranks_of = lambda f: (tuple(c.shape[0] for c in f[0]), tuple(c.shape[1] for c in f[1]), tuple(c.shape[0] for c in f[2]) + (f[2][-1].shape[2],), tuple(c.shape[0] for c in f[3]) + (f[3][-1].shape[2],))

class Piece:
    def __init__(self, frame, old, coordinates, new_ranks):
        self.frame, self.old, (self.V, self.H), self.new = frame, old, coordinates, new_ranks
        self.r, self.o, self.d = ranks_of(frame), ranks_of(old), len(frame[0])

    def still(self):                                   # what a still environment says: (x, s) at the right and the left leg, (f, z) at the left and the right leg
        (_, _, rL, rR), (_, _, oL, oR), (_, _, qL, qR) = self.r, self.o, self.new
        return ((np.zeros((rL[-1] - oL[-1], rR[-1])), np.zeros((rL[-1] - oL[-1], 0))), (np.zeros((rR[0] - oR[0], rL[0])), np.zeros((rR[0] - oR[0], 0))),
                (np.eye(qL[0], rL[0]), np.zeros((qL[0], rR[0] - oR[0]))), (np.eye(qR[-1], rR[-1]), np.zeros((qR[-1], rL[-1] - oL[-1]))))

    def far_left(self, at_right_leg):                  # first pass, from right to left: x, s of L at every bond, 0 (what this piece says to its left neighbour) included
        (D, U, L, R), (_, oU, oL, _), H = self.frame, self.o, self.H
        self.x_U = [af._far_side_of_up((self.V[i][oU[i]:], D[i])) for i in range(self.d)]
        self.x_L = [None] * self.d + [at_right_leg]
        for i in reversed(range(self.d)):
            self.x_L[i], _ = af._far_side_of_left(self.x_L[i+1], (H[i][oL[i]:], U[i][oL[i]:, oU[i]:], L[i][oL[i]:, :, oL[i+1]:], R[i], *self.x_U[i]))
        return self.x_L[0]

    def far_right(self, at_left_leg):
        (_, U, L, R), (_, oU, _, oR), H = self.frame, self.o, self.H
        self.x_R = [at_left_leg] + [None] * self.d
        for i in range(self.d):
            self.x_R[i+1], _ = af._far_side_of_right(self.x_R[i], (H[i][..., oR[i+1]:], U[i][:, oU[i]:, oR[i+1]:], R[i][oR[i]:, :, oR[i+1]:], L[i], *self.x_U[i]))
        return self.x_R[self.d]

    def align_down(self):
        (D, U, L, R), (oD, oU, oL, oR), H = self.frame, self.o, self.H
        self.down = []
        for i in range(self.d):
            x, s = af._far_side_of_down((H[i][:, oD[i]:], L[i][:, oD[i]:, oL[i+1]:], R[i][oR[i]:, oD[i]:], U[i], *self.x_L[i+1], *self.x_R[i]))
            self.down.append(af._align_down_core((D[i][oD[i]:], [self.V[i][oU[i]:]], [x[:, oU[i]:]], [s], self.old[0][i], self.new[0][i], True)))

    def align_left(self, at_left_leg):                 # second pass: f, z at every bond, d (what it says to its right neighbour) included
        (_, U, L, R), (_, oU, oL, oR), H, (mD, _, qL, _) = self.frame, self.o, self.H, self.new
        self.f_L, self.left = [at_left_leg], []
        for i in range(self.d):
            x, s = self.x_L[i+1]
            carry, (_, _, core, _) = af._align_left_core(self.f_L[i], (L[i][..., oL[i+1]:], H[i][..., oR[i+1]:], U[i][:, oU[i]:, oR[i+1]:], R[i][oR[i]:, :, oR[i+1]:],
                self.down[i][1], self.down[i][2][0], x[:, oR[i+1]:], s, af._padded(self.old[2][i], (qL[i], mD[i], 0), 'right'), qL[i+1], True))
            self.f_L.append(carry); self.left.append(core)
        return self.f_L[self.d]

    def align_right(self, at_right_leg):
        (_, U, L, R), (_, oU, oL, oR), H, (mD, _, _, qR) = self.frame, self.o, self.H, self.new
        self.f_R, self.right = [None] * self.d + [at_right_leg], [None] * self.d
        for i in reversed(range(self.d)):
            x, s = self.x_R[i]
            self.f_R[i], (_, _, self.right[i], _) = af._align_right_core(self.f_R[i+1], (R[i][oR[i]:], H[i][oL[i]:], U[i][oL[i]:, oU[i]:], L[i][oL[i]:, :, oL[i+1]:],
                self.down[i][1], self.down[i][2][0], x[:, oL[i]:], s, af._padded(self.old[3][i], (0, mD[i], qR[i+1]), 'left'), qR[i], True))
        return self.f_R[0]

    def result(self):
        (_, U, L, R), (oD, oU, oL, oR), H, (_, mU, qL, qR), up = self.frame, self.o, self.H, self.new, []
        for i in range(self.d):
            x, s = self.x_U[i]
            up.append(af._align_up_core((U[i][:, oU[i]:], H[i][:, oD[i]:], L[i][:, oD[i]:, oL[i+1]:], R[i][oR[i]:, oD[i]:], *self.f_L[i], *self.f_R[i+1], x[:, oD[i]:], s,
                af._padded(self.old[1][i], (qL[i], 0, qR[i+1]), 'middle'), mU[i], True))[0])
        return [D[0] for D in self.down], up, self.left, self.right

def alone(p):                                          # in a still environment
    right, left, f_left, f_right = p.still()
    p.far_left(right); p.far_right(left); p.align_down(); p.align_left(f_left); p.align_right(f_right)
    return p.result()

def together(a, b):                                    # a on the left, b on the right; the outer ends are still
    a.x_U = [af._far_side_of_up((a.V[i][a.o[1][i]:], a.frame[0][i])) for i in range(a.d)]
    a.far_left(b.far_left(b.still()[0])); b.far_right(a.far_right(a.still()[1]))
    a.align_down(); b.align_down()
    b.align_left(a.align_left(a.still()[2])); a.align_right(b.align_right(b.still()[3]))
    return [x + y for x, y in zip(a.result(), b.result())]

def spans(f):
    D, U, L, R = f; d = len(D); Q, P = [np.eye(L[0].shape[0])], [np.eye(R[-1].shape[2])]
    for i in range(d): Q.append(np.einsum('xa,anb,nN->xNb', Q[i], L[i], D[i]).reshape(-1, L[i].shape[2])); P.insert(0, np.einsum('anb,nN,yb->Nya', R[d-1-i], D[d-1-i], P[0]).reshape(-1, R[d-1-i].shape[0]))
    up = [np.einsum('xa,aub,yb->xyu', Q[i], U[i], P[i+1]).reshape(-1, U[i].shape[1]) for i in range(d)]
    return {'D': [x.T @ x for x in D], 'U': [x @ x.T for x in up], 'L': [x @ x.T for x in Q[1:]], 'R': [x @ x.T for x in P[:-1]]}
distance = lambda f, g: {k: ' '.join('%.0e' % np.linalg.norm(p - q) for p, q in zip(spans(f)[k], spans(g)[k])) for k in 'DULR'}

if __name__ == '__main__':
    rng = np.random.default_rng(0); N = (5, 6, 7, 5, 6); d = len(N)
    old = t3_orthogonal_representations(t3.TuckerTensorTrain(tuple(rng.standard_normal((2, n)) for n in N), tuple(rng.standard_normal(s) for s in ((1, 2, 2), (2, 2, 3), (3, 2, 2), (2, 2, 2), (2, 2, 1)))).data)[0]
    wide = rk.compute_orthogonal_representation_ranks(N, (4,) * d, (1, 4, 6, 6, 4, 1)); target = rk.compute_orthogonal_representation_ranks(N, (3,) * d, (1, 3, 5, 4, 3, 1))
    f = af.fv_augment_frame(old, *wide)[0]
    v = tuple(rng.standard_normal((U.shape[1], n)) for U, n in zip(f[1], N)), tuple(rng.standard_normal((f[2][i].shape[0], f[0][i].shape[0], f[3][i].shape[2])) for i in range(d))
    part = lambda x, i, j: tuple(c[i:j] for c in x); bonds = lambda k, i, j: (k[0][i:j], k[1][i:j], k[2][i:j+1], k[3][i:j+1])
    for name, new in (('the same ranks', wide), ('the cut to lower ranks', target)):
        whole = af._align_step(f, old, v, *new)[0]
        for c in (1, 2, 3, 4):
            pieces = lambda: [Piece(part(f, i, j), part(old, i, j), part(v, i, j), bonds(new, i, j)) for i, j in ((0, c), (c, d))]
            exact = max(float(x) for s in distance(together(*pieces()), whole).values() for x in s.split())
            print('%s, chain cut at bond %d: two pieces with messages against the whole, largest distance of a subspace %.0e' % (name, c, exact))
    a, b = pieces()
    print('\nfor comparison, cut at bond 2, each piece in a still environment, distance by core:')
    c = 2; print(distance([x + y for x, y in zip(*(alone(p) for p in [Piece(part(f, i, j), part(old, i, j), part(v, i, j), bonds(target, i, j)) for i, j in ((0, c), (c, d))]))], whole))
