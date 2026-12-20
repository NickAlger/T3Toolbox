"""PROTOTYPE demo: the contracts of real library functions, matched against real arguments."""
import sys, timeit
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, Struct

from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

T3 = Struct(tucker_cores='len=d, elm_shape=C+(n_i,N_i)',
            tt_cores='len=d, elm_shape=C+(r_i,n_i,r_(i+1))')
FRAME = Struct(D='len=d, elm_shape=C+(nD_i,N_i)', U='len=d, elm_shape=C+(rL_i,nU_i,rR_(i+1))',
               L='len=d, elm_shape=C+(rL_i,nD_i,rL_(i+1))', R='len=d, elm_shape=C+(rR_i,nD_i,rR_(i+1))')
VARIATIONS = Struct(V='len=d, elm_shape=K+C+(nU_i,N_i)', H='len=d, elm_shape=K+C+(rL_i,nD_i,rR_(i+1))')
WW = 'len=d, elm_shape=F_in_i+W+(N_i,)'

np.random.seed(0)
x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
ww = [np.random.randn(7, N) for N in (4, 5, 6)]

def show(label, f):
    try:
        print('%-34s -> %r' % (label, f()))
    except (TypeError, ValueError) as e:
        print('%-34s -> %s: %s' % (label, type(e).__name__, e))

print('--- t3_probe(x, ww, order)')
probe = lambda x, ww, m=0: match_shapes('t3_probe', x=(x, T3), ww=(ww, WW), given={'len_F_in': m})
show('good', lambda: probe(x, ww))
show('good, a jet axis', lambda: probe(x, [np.random.randn(2, 7, N) for N in (4, 5, 6)], 1))
show('ww too short', lambda: probe(x, ww[:2]))
show('mode size', lambda: probe(x, ww[:2] + [np.zeros((7, 9))]))
show('W differs by mode', lambda: probe(x, ww[:2] + [np.zeros((8, 6))]))
show('ndim differs by mode', lambda: probe(x, ww[:2] + [np.zeros((3, 7, 6))]))
show('packed ww', lambda: probe(x, np.zeros((3, 7, 6))))
show('cores swapped', lambda: probe((x[1], x[0]), ww))
bad = (x[0], (x[1][0], x[1][1][..., :1], x[1][2]))
show('bond mismatch', lambda: probe(bad, ww))
show('stack mismatch', lambda: probe(((x[0][0][:1],) + tuple(x[0][1:]), x[1]), ww))

print('--- tv_probe(frame, variations, ww)')
frame, variations = t3_orthogonal_representations(tuple(tuple(c[0] for c in cs) for cs in x))
K = lambda v: tuple(tuple(np.stack([c, c, c]) for c in cs) for cs in v)
tv = lambda fr, va, ww: match_shapes('tv_probe', frame=(fr, FRAME), variations=(va, VARIATIONS), ww=(ww, WW),
                                     given={'len_F_in': 0})
show('good, K=()', lambda: tv(frame, variations, ww))
show('good, K=(3,)', lambda: tv(frame, K(variations), ww))

print('--- check_probe_data(y, sample, order, stack_shape)')
data = lambda y, sample, order, C=(): match_shapes(
    'check_probe_data', y=(y, 'len=d, elm_shape=F+W+~C+(N_i,)'), sample=(sample, WW),
    given={'F': tuple(n + 1 for n in order), 'C': C, 'len_F_in': len(order)})
line = [np.random.randn(2, 7, N) for N in (4, 5, 6)]
show('good', lambda: data([np.zeros((3, 7, N)) for N in (4, 5, 6)], line, (2,)))
show('good, shared over C', lambda: data([np.zeros((3, 7, 1, N)) for N in (4, 5, 6)], line, (2,), (2,)))
show('wrong box', lambda: data([np.zeros((2, 7, N)) for N in (4, 5, 6)], line, (2,)))
show('C neither 1 nor 2', lambda: data([np.zeros((3, 7, 5, N)) for N in (4, 5, 6)], line, (2,), (2,)))
show('two patterns of size-1 C', lambda: data([np.zeros((3, 7, c, N)) for c, N in zip((1, 2, 1), (4, 5, 6))], line, (2,), (2,)))

print('--- an underdetermined split: contract("WCo,WCa->Cao")')
zo, za = np.ones((5, 2, 3)), np.ones((5, 2, 6))
show('no len', lambda: match_shapes('f', zo=(zo, 'W+C+(o,)'), za=(za, 'W+C+(a,)')))
show('no len, ask for W', lambda: match_shapes('f', zo=(zo, 'W+C+(o,)'), za=(za, 'W+C+(a,)')).W)
show('len_W=1', lambda: match_shapes('f', zo=(zo, 'W+C+(o,)'), za=(za, 'W+C+(a,)'), given={'len_W': 1}))

print('--- a uniform mask')
show('HOST bool', lambda: match_shapes('f', mask=(np.ones((4, 3), bool), 'shape=(d1,)+C+(r,), HOST bool')))
show('float mask', lambda: match_shapes('f', mask=(np.ones((4, 3)), 'shape=(d1,)+C+(r,), HOST bool')))

print('--- cost per call (d=3)')
n = 20000
t = timeit.timeit(lambda: probe(x, ww), number=n) / n
print('match_shapes, t3_probe contract:   %.1f us' % (1e6 * t))
t = timeit.timeit(lambda: tv(frame, variations, ww), number=n) / n
print('match_shapes, tv_probe contract:   %.1f us' % (1e6 * t))
import t3toolbox.backend.probing as probing
x1 = tuple(tuple(c[0] for c in cs) for cs in x)
t = timeit.timeit(lambda: probing.t3_probe(x1, ww), number=2000) / 2000
print('t3_probe itself (tiny arrays):     %.1f us' % (1e6 * t))
