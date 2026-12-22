"""PROTOTYPE: three library functions rewritten on match_shapes, run beside the originals on good and bad inputs.
Nothing here is library code; the originals are imported and left alone."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, Struct

import t3toolbox.backend.packing as packing
from t3toolbox.backend.common import get_backend, tree_contains_jax
from t3toolbox.backend import t3_linalg
from t3toolbox.backend.t3_constructors import t3_corewise_randn

T3 = Struct(tucker_cores='len=d, elm_shape=C+(ni,Ni)', tt_cores='len=d, elm_shape=C+(ri,ni,r(i+1))')


# ---------------------------------------------------------------- 1. pack_vectors: 24 lines of checks -> 7
def pack_vectors(vectors, N=None, len_P=0):
    len_P = packing._read_int(len_P, 'pack_vectors: len_P')
    s = match_shapes('pack_vectors', vectors=(vectors, 'len=d, elm_shape=F_in_i+lead+(Ni,)'),
                     given={'len_F_in': len_P})
    if s.d == 0:
        raise ValueError('pack_vectors: vectors has no mode (an empty %s)' % type(vectors).__name__)
    N = max(s.N_i) if N is None else packing._read_int(N, 'pack_vectors: N')
    if N < max(s.N_i):
        raise ValueError('pack_vectors: N = %d is below the largest width, %d (padding never cuts a mode)'
                         % (N, max(s.N_i)))
    F_in = tuple(max(f[j] for f in s.F_in_i) for j in range(len_P))
    xnp, _, _ = get_backend(False, tree_contains_jax(vectors))
    return xnp.stack([xnp.pad(xnp.asarray(v), tuple((0, a - b) for a, b in zip(F_in, f))
                              + ((0, 0),) * s.len('lead') + ((0, N - n),))
                      for v, f, n in zip(vectors, s.F_in_i, s.N_i)])


# ---------------------------------------------------------------- 2. t3_inner_product: no check today -> 1 line
def t3_inner_product(x, y):
    match_shapes('t3_inner_product', x=(x, T3), y=(y, Struct(tucker_cores='len=d, elm_shape=C+(nyi,Ni)',
                                                                tt_cores='len=d, elm_shape=C+(ryi,nyi,ry(i+1))')))
    return t3_linalg.t3_inner_product(x, y)


# ---------------------------------------------------------------- 3. check_probe_data: ~60 lines with its helpers -> 3
def check_probe_data(y, sample, order, stack_shape=()):
    match_shapes('check_probe_data', sample=(sample, 'len=d, elm_shape=F_in_i+W+(Ni,)'),
                 y=(y, 'len=d, elm_shape=F+W+~C+(Ni,)'),
                 given={'len_F_in': len(order), 'F': tuple(n + 1 for n in order), 'C': tuple(stack_shape)})


def both(label, old, new):
    out = []
    for f in (old, new):
        try:
            r = f()
            out.append('ok' if r is None else 'ok, shape %s' % (getattr(r, 'shape', ''),))
        except (TypeError, ValueError, IndexError) as e:
            out.append('%s: %s' % (type(e).__name__, str(e)[:210]))
    print('%s\n    today:    %s\n    contract: %s' % (label, out[0], out[1]))


np.random.seed(0)
y = [np.ones((3, 4)), np.ones((3, 5))]
line, still = np.ones((2, 3, 4)), np.ones((1, 3, 5))
print('=== pack_vectors')
both('good', lambda: packing.pack_vectors(y), lambda: pack_vectors(y))
both('good, N=8', lambda: packing.pack_vectors(y, N=8), lambda: pack_vectors(y, N=8))
both('good, jets of their own sizes', lambda: packing.pack_vectors([line, still], len_P=1), lambda: pack_vectors([line, still], len_P=1))
assert np.array_equal(packing.pack_vectors([line, still], len_P=1), pack_vectors([line, still], len_P=1))
both('jet shape forgotten', lambda: packing.pack_vectors([line, still]), lambda: pack_vectors([line, still]))
both('N cuts a mode', lambda: packing.pack_vectors(y, N=4), lambda: pack_vectors(y, N=4))
both('one array', lambda: packing.pack_vectors(np.ones((2, 3, 5))), lambda: pack_vectors(np.ones((2, 3, 5))))
both('a string member', lambda: packing.pack_vectors([y[0], 'a']), lambda: pack_vectors([y[0], 'a']))
both('too few axes', lambda: packing.pack_vectors([y[0], np.float64(1.0)]), lambda: pack_vectors([y[0], np.float64(1.0)]))
both('empty', lambda: packing.pack_vectors([]), lambda: pack_vectors([]))

print('=== t3_inner_product')
x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
x2 = t3_corewise_randn((4, 5, 6), (3, 3, 3), (1, 3, 3, 1))
both('good, other ranks', lambda: t3_linalg.t3_inner_product(x, x2), lambda: t3_inner_product(x, x2))
both('d=3 against d=2', lambda: t3_linalg.t3_inner_product(x, t3_corewise_randn((4, 5), (2, 3), (1, 2, 1))),
     lambda: t3_inner_product(x, t3_corewise_randn((4, 5), (2, 3), (1, 2, 1))))
both('mode sizes', lambda: t3_linalg.t3_inner_product(x, t3_corewise_randn((4, 5, 7), (2, 3, 2), (1, 2, 2, 1))),
     lambda: t3_inner_product(x, t3_corewise_randn((4, 5, 7), (2, 3, 2), (1, 2, 2, 1))))
both('cores swapped', lambda: t3_linalg.t3_inner_product(x, (x2[1], x2[0])), lambda: t3_inner_product(x, (x2[1], x2[0])))

print('=== check_probe_data')
ww = [np.random.randn(7, N) for N in (4, 5, 6)]
jets = [np.random.randn(2, 7, N) for N in (4, 5, 6)]
Y = lambda *lead: [np.zeros(lead + (N,)) for N in (4, 5, 6)]
both('good', lambda: packing.check_probe_data(Y(3, 7), jets, (2,)), lambda: check_probe_data(Y(3, 7), jets, (2,)))
both('good, shared over C', lambda: packing.check_probe_data(Y(3, 7, 1), jets, (2,), (2,)), lambda: check_probe_data(Y(3, 7, 1), jets, (2,), (2,)))
both('wrong box', lambda: packing.check_probe_data(Y(2, 7), jets, (2,)), lambda: check_probe_data(Y(2, 7), jets, (2,)))
both('stack forgotten', lambda: packing.check_probe_data(Y(3, 7, 2), jets, (2,)), lambda: check_probe_data(Y(3, 7, 2), jets, (2,)))
both('a size-1 W', lambda: packing.check_probe_data(Y(3, 1), jets, (2,)), lambda: check_probe_data(Y(3, 1), jets, (2,)))
both('packed y', lambda: packing.check_probe_data(np.zeros((3, 3, 7, 6)), jets, (2,)), lambda: check_probe_data(np.zeros((3, 3, 7, 6)), jets, (2,)))
both('a mode size', lambda: packing.check_probe_data(Y(3, 7)[:2] + [np.zeros((3, 7, 9))], jets, (2,)), lambda: check_probe_data(Y(3, 7)[:2] + [np.zeros((3, 7, 9))], jets, (2,)))
