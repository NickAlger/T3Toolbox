"""PROTOTYPE demo: (1) the frontend validate() methods as contracts, on the same bad inputs; (2) under jax.jit and
jax.vmap; (3) the cost of a first call (no cached solution) and of a repeated one; (4) silent zip truncation caught."""
import sys, timeit
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import shapespec
from shapespec import match_shapes, Struct

import t3toolbox as t3
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend import t3_linalg, t3_conversions

T3 = Struct(tucker_cores='len=d, elm_shape=C+(n_i,N_i)', tt_cores='len=d, elm_shape=C+(r_i,n_i,r_(i+1))')

def both(label, data):
    out = []
    for f in (lambda: t3.TuckerTensorTrain(*data), lambda: match_shapes('TuckerTensorTrain', x=(data, T3))):
        try:
            f(); out.append('ok')
        except (TypeError, ValueError, IndexError) as e:
            out.append('%s: %s' % (type(e).__name__, ' | '.join(str(e).split('\n'))[:230]))
    print('%s\n    validate():   %s\n    match_shapes: %s' % (label, out[0], out[1]))

np.random.seed(0)
x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
B, G = x
print('=== 1. TuckerTensorTrain.validate (43 lines) against one contract')
both('good', x)
both('unequal counts', (B, G[:2]))
both('bond chain', (B, (G[0], G[1][:, :, :1], G[2])))
both('tucker/tt rank', ((B[0], B[1][:2], B[2]), G))
both('stack', ((B[0][None], B[1], B[2]), G))
both('a 2-axis tt core', (B, (G[0], G[1][0], G[2])))
both('empty', ((), ()))

print('=== 2. under jax.jit and jax.vmap (shapes are static: the match runs at trace time)')
import jax, jax.numpy as jnp
calls = []
def f(tucker, tt):
    s = match_shapes('f', x=((tucker, tt), T3))
    calls.append((s.d, s.C, s.N_i))
    return sum(jnp.sum(c) for c in tucker) + sum(jnp.sum(c) for c in tt)
jf = jax.jit(f)
jf(B, G); jf(B, G)
print('jit: traced %d time(s) for 2 calls; bindings at trace time: %s' % (len(calls), calls[-1]))
try:
    jf(B, (G[0], G[1][:, :, :1], G[2]))
except ValueError as e:
    print('jit, bad bond: ValueError:', str(e)[:150])
xs = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(7,))
calls.clear()
jax.vmap(f)(*[tuple(jnp.asarray(c) for c in cs) for cs in xs])
print('vmap over a stack C=(7,): inside, the contract sees C = %s (a group of zero axes: the same contract)' % (calls[-1][1],))

print('=== 3. cost')
n = 20000
t_hit = timeit.timeit(lambda: match_shapes('f', x=(x, T3)), number=n) / n
def miss():
    shapespec._CACHE.clear()
    match_shapes('f', x=(x, T3))
t_miss = timeit.timeit(miss, number=2000) / 2000
def cold():
    shapespec._CACHE.clear(); shapespec._group_lengths.cache_clear()
    match_shapes('f', x=(x, T3))
t_cold = timeit.timeit(cold, number=500) / 500
t_val = timeit.timeit(lambda: t3.TuckerTensorTrain(B, G), number=n) / n
A = np.ones((2, 4, 3)); v = np.ones((5, 2, 3))
t_einsum = timeit.timeit(lambda: np.einsum('cio,wco->wci', A, v), number=n) / n
from t3toolbox.backend.contractions import contract
t_contract = timeit.timeit(lambda: contract('Cio,WCo->WCi', A, v), number=n) / n
t_norm = timeit.timeit(lambda: t3_linalg.t3_inner_product(x, x), number=2000) / 2000
print('match_shapes(T3), shapes seen before:        %6.1f us' % (1e6 * t_hit))
print('match_shapes(T3), new sizes, same ndims:     %6.1f us' % (1e6 * t_miss))
print('match_shapes(T3), new ndims (solves lengths):%6.1f us' % (1e6 * t_cold))
print('TuckerTensorTrain(B, G) with validate():     %6.1f us' % (1e6 * t_val))
print('np.einsum on tiny arrays:                    %6.1f us' % (1e6 * t_einsum))
print('contract on the same:                        %6.1f us' % (1e6 * t_contract))
print('t3_inner_product(x, x), tiny:                %6.1f us' % (1e6 * t_norm))

print('=== 4. the silent wrong answers of today (zip truncation)')
y2 = t3_corewise_randn((4, 5), (2, 3), (1, 2, 1))
print('t3_inner_product(d=3, d=2) today returns:', float(t3_linalg.t3_inner_product(x, y2)))
try:
    match_shapes('t3_inner_product', x=(x, T3), y=(y2, T3))
except ValueError as e:
    print('with the contract x: T3, y: T3 ->', e)
print('t3_to_dense(2 tucker cores, 3 tt cores) today returns shape:', t3_conversions.t3_to_dense((B[:2], G)).shape)
try:
    match_shapes('t3_to_dense', x=((B[:2], G), T3))
except ValueError as e:
    print('with the contract x: T3 ->', e)
