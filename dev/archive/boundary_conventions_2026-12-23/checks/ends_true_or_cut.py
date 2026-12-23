"""Option 3: a chain knows which of its ends are cut. A true end has no leg (stored as an axis of size 1); a cut end has a leg of any size,
0 and 1 included. Plain numpy, TT cores only, one leading stack axis C. No function below asks for the size of a leg."""
import dataclasses as dc
import numpy as np
E, rng = np.einsum, np.random.default_rng(0)
R = lambda *s: rng.standard_normal(s)

@dc.dataclass(frozen=True)
class Chain:
    cores: tuple                       # C + (r, N, r')
    cut: tuple = (False, False)        # which ends are cut: one fact for the whole stack
    masks: tuple = None                # padded: the real slots of the two end legs, C + (r,)
    def __post_init__(self):
        for cut, r in zip(self.cut, (self.cores[0].shape[1], self.cores[-1].shape[3])):
            if not cut and r != 1 and self.masks is None: raise ValueError('a true end has no leg; got one of size %d: a cut end?' % r)
    d = property(lambda s: len(s.cores))
    def dense(x, a=None, b=None):      # an axis for each cut end, unless its vector is given
        T = x.cores[0]
        for g in x.cores[1:]: T = E('c...a,canb->c...nb', T, g)
        for v, at in ((b, -1), (a, 1)):
            if v is not None: T = E('c...r,cr->c...', np.moveaxis(T, at, -1), np.broadcast_to(v, (T.shape[0], T.shape[at])))
        return T.reshape(T.shape[:1] + tuple(n for n, keep in zip(T.shape[1:], [x.cut[0]] * (a is None) + [True] * x.d + [x.cut[1]] * (b is None)) if keep))
    def segment(x, i, j): return Chain(x.cores[i:j], (x.cut[0] or i > 0, x.cut[1] or j < x.d))
    def apply(x, w):                   # W + C + the legs of the cut ends
        T = None
        for g, u in zip(x.cores, w): s = E('canb,wn->wcab', g, u); T = s if T is None else E('wcab,wcbd->wcad', T, s)
        return T[(slice(None), slice(None), slice(None) if x.cut[0] else 0, slice(None) if x.cut[1] else 0)]
def join(x, y):
    if x.cut[1] != y.cut[0]: raise ValueError('a cut end does not join a true end')
    return Chain(x.cores + y.cores, (x.cut[0], y.cut[1]))            # two true ends: the outer product
def add(x, y, legs=None):              # 'shared' or 'joined', said only where an end is cut
    if x.cut != y.cut: raise ValueError('ends of different kinds')
    if any(x.cut) and legs is None: raise ValueError("cut ends: legs='shared' or 'joined'")
    out = []
    for i, (g, h) in enumerate(zip(x.cores, y.cores)):
        C, a, n, b = g.shape; _, p, _, q = h.shape
        z = np.zeros((C, a + p, n, b + q)); z[:, :a, :, :b] = g; z[:, a:, :, b:] = h
        if i == 0 and not (x.cut[0] and legs == 'joined'): z = z[:, :a] + z[:, a:]
        if i == x.d - 1 and not (x.cut[1] and legs == 'joined'): z = z[..., :b] + z[..., b:]
        out.append(z)
    return Chain(tuple(out), x.cut)
ok = lambda a, b: a.shape == b.shape and np.allclose(a, b)
N, C = (3, 4, 2, 3), 2
print('the same code at every rank of the bond it cuts, stack of 2:')
for r in (0, 1, 2, 5):
    x, y = (Chain((R(C, 1, 3, 2), R(C, 2, 4, r), R(C, r, 2, 2), R(C, 2, 3, 1))) for _ in range(2)); w = [R(6, n) for n in N]
    p, q = x.segment(0, 2), x.segment(2, 4); P, Q = p.dense(), q.dense()
    print('  rank %d: piece' % r, P.shape, '| join', ok(join(p, q).dense(), x.dense()), '| dense by pieces', ok(E('cijr,crkl->cijkl', P, Q), x.dense()),
          '| apply by pieces', ok(E('wcr,wcr->wc', p.apply(w[:2]), q.apply(w[2:])), x.apply(w)),
          '| sum', ok(add(x, y).dense(), x.dense() + y.dense()), '| sum by pieces', ok(join(add(p, y.segment(0, 2), 'joined'), add(q, y.segment(2, 4), 'joined')).dense(), x.dense() + y.dense()),
          '| shared', ok(add(p, y.segment(0, 2), 'shared').dense(), P + y.segment(0, 2).dense()))
x = Chain((R(C, 1, 3, 1), R(C, 1, 4, 1), R(C, 1, 2, 1), R(C, 1, 3, 1)))
print('rank 1 everywhere: the chain', x.dense().shape, ', its piece', x.segment(1, 3).dense().shape, ', the piece in its environment', x.segment(1, 3).dense(a=R(C, 1), b=R(C, 1)).shape)
one = Chain((R(C, 1, 3, 1),)); print('one site:', one.dense().shape, '; cut on both sides', Chain((R(C, 2, 3, 4),), (True, True)).dense().shape)
for f, what in ((lambda: join(x, x.segment(1, 4)), 'a true end joined to a cut end of size 1'), (lambda: Chain((R(C, 2, 3, 1),)), 'a wide leg not declared'), (lambda: add(x.segment(1, 3), x.segment(1, 3)), 'a sum of pieces, not said which')):
    try: f(); print('accepted:', what)
    except ValueError as e: print('refused:', what, '--', e)
# padded: leg sizes 1 and 3 in one stack, width 4, a gap: what is stated is the end, not the size
m = np.array([[0, 1, 0, 0], [1, 0, 1, 1]], bool); G = np.where(m[:, :, None, None], R(2, 4, 3, 1), 0)
u = Chain((G,), (True, False), masks=(m, np.ones((2, 1), bool)))
print('padded, legs of 1 and 3 in one stack: the cut end gives', u.dense().shape, 'with its mask; closed with a vector in the slots', u.dense(a=R(2, 4)).shape)
print('padded, a true end: one real slot in each element, wherever it is: a fact of the masks, checked once when the chain is made')
