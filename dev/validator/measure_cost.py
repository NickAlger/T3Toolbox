"""Stage A1 of the matcher arc: the cost of `match_types` against a hand-written check of the same facts.

Two calls: a T3 (`T3`), and a frame with coordinates (`FRAME`, `COORDINATES`). Two situations: the same shapes
again (the cache answers), and sizes never seen before with the same numbers of axes (the full parse; the linear
system of the numbers of axes is remembered). The hand-written checks below read the same containers, counts,
numbers of axes and sizes, and return the same values. Times are the best of several repeats, per call.

    PYTHONPATH=$PWD python dev/validator/measure_cost.py > dev/validator/measure_cost.out.txt
"""
import timeit

import numpy as np

import t3toolbox.backend.base.type_patterns as type_patterns
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.backend.algebra.algebra_types import T3, FRAME, COORDINATES


def t3_by_hand(x):
    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise TypeError('x must be a tuple (tucker_cores, tt_cores)')
    tucker_cores, tt_cores = x
    if not isinstance(tucker_cores, (tuple, list)) or not isinstance(tt_cores, (tuple, list)):
        raise TypeError('the cores must be sequences')
    d = len(tucker_cores)
    if len(tt_cores) != d:
        raise ValueError('len(tt_cores) != d')
    C = tucker_cores[0].shape[:-2]
    N, n, r = [], [], [tt_cores[0].shape[-3]]
    for i in range(d):
        B, G = tucker_cores[i].shape, tt_cores[i].shape
        if len(B) != len(C) + 2 or len(G) != len(C) + 3 or B[:-2] != C or G[:-3] != C:
            raise ValueError('stack')
        if G[-2] != B[-2] or G[-3] != r[-1]:
            raise ValueError('ranks')
        N.append(B[-1])
        n.append(B[-2])
        r.append(G[-1])
    return d, C, tuple(N), tuple(n), tuple(r)


def frame_and_coordinates_by_hand(frame, coordinates):
    if not isinstance(frame, (tuple, list)) or len(frame) != 4:
        raise TypeError('frame must be a tuple (down, up, left, right)')
    if not isinstance(coordinates, (tuple, list)) or len(coordinates) != 2:
        raise TypeError('coordinates must be a tuple (V, H)')
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    if not (len(U) == len(L) == len(R) == len(V) == len(H) == d):
        raise ValueError('lengths')
    C = D[0].shape[:-2]
    KC = V[0].shape[:-2]
    K = KC[:len(KC) - len(C)]
    if KC[len(K):] != C:
        raise ValueError('the stack of the coordinates does not end in the stack of the frame')
    N, nD, nU, rL, rR = [], [], [], [L[0].shape[-3]], [R[0].shape[-3]]
    for i in range(d):
        Di, Ui, Li, Ri, Vi, Hi = D[i].shape, U[i].shape, L[i].shape, R[i].shape, V[i].shape, H[i].shape
        if (len(Di) != len(C) + 2 or len(Ui) != len(C) + 3 or len(Li) != len(C) + 3 or len(Ri) != len(C) + 3
                or len(Vi) != len(KC) + 2 or len(Hi) != len(KC) + 3):
            raise ValueError('numbers of axes')
        if Di[:-2] != C or Ui[:-3] != C or Li[:-3] != C or Ri[:-3] != C or Vi[:-2] != KC or Hi[:-3] != KC:
            raise ValueError('stack')
        if Li[-3] != rL[-1] or Ui[-3] != rL[-1] or Hi[-3] != rL[-1] or Ri[-3] != rR[-1]:
            raise ValueError('the bonds on the left')
        if Li[-2] != Di[-2] or Ri[-2] != Di[-2] or Hi[-2] != Di[-2] or Vi[-2] != Ui[-2] or Vi[-1] != Di[-1]:
            raise ValueError('the Tucker ranks, or the mode size')
        if Ui[-1] != Ri[-1] or Hi[-1] != Ri[-1]:
            raise ValueError('the bonds on the right')
        N.append(Di[-1])
        nD.append(Di[-2])
        nU.append(Ui[-2])
        rL.append(Li[-1])
        rR.append(Ri[-1])
    return d, C, K, tuple(N), tuple(nD), tuple(nU), tuple(rL), tuple(rR)


def t3(k, d=3, C=(2,)):
    n, N, r = [3 + k + i for i in range(d)], [10 + i for i in range(d)], [2 + i for i in range(d + 1)]
    return ([np.zeros(C + (n[i], N[i])) for i in range(d)], [np.zeros(C + (r[i], n[i], r[i + 1])) for i in range(d)])


def frame_and_coordinates(k, d=3, C=(2,), K=(5,)):
    N, nD, nU = [10 + i for i in range(d)], [3 + k + i for i in range(d)], [4 + k + i for i in range(d)]
    rL, rR = [2 + i for i in range(d + 1)], [3 + i for i in range(d + 1)]
    frame = ([np.zeros(C + (nD[i], N[i])) for i in range(d)],
             [np.zeros(C + (rL[i], nU[i], rR[i + 1])) for i in range(d)],
             [np.zeros(C + (rL[i], nD[i], rL[i + 1])) for i in range(d)],
             [np.zeros(C + (rR[i], nD[i], rR[i + 1])) for i in range(d)])
    coordinates = ([np.zeros(K + C + (nU[i], N[i])) for i in range(d)],
                   [np.zeros(K + C + (rL[i], nD[i], rR[i + 1])) for i in range(d)])
    return frame, coordinates


def best(call, number, setup=lambda: None, repeat=7):
    return min(timeit.repeat(call, setup=setup, number=number, repeat=repeat)) / number


def measure(label, make, by_hand, by_matcher, n_new=300):
    first = make(0)
    assert tuple(by_hand(*first)) == tuple(by_matcher(*first)), (by_hand(*first), by_matcher(*first))
    hand = best(lambda: by_hand(*first), 5000)
    repeated = best(lambda: by_matcher(*first), 5000)
    fresh = [make(k) for k in range(1, n_new + 1)]                       # sizes never seen: new keys, the same axes
    new = best(lambda: [by_matcher(*args) for args in fresh], 1, setup=type_patterns._CACHE.clear) / n_new
    print('%-38s  by hand %6.2f us   repeated shapes %6.2f us (%4.1fx)   new sizes %7.2f us (%5.1fx)'
          % (label, hand * 1e6, repeated * 1e6, repeated / hand, new * 1e6, new / hand))


def match_t3(x):
    s = match_types('f', x=(x, T3))
    return s['d'], s['C'], s['N'], s['n'], s['r']


def match_frame_and_coordinates(frame, coordinates):
    s = match_types('f', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES))
    return s['d'], s['C'], s['K'], s['N'], s['nD'], s['nU'], s['rL'], s['rR']


print('match_types against a hand-written check of the same facts (times per call; ratios to the hand-written check)\n')
for d in (3, 10):
    measure('a T3, d = %d (%d arrays)' % (d, 2 * d), lambda k: (t3(k, d),), lambda x: t3_by_hand(x), match_t3)
    measure('a frame with coordinates, d = %d (%d arrays)' % (d, 6 * d), lambda k: frame_and_coordinates(k, d),
            frame_and_coordinates_by_hand, match_frame_and_coordinates)
print('\nThe same by array size: the cost goes by the number of arrays, not their sizes.')
small, large = t3(0), ([np.zeros((2, 30, 1000)) for _ in range(3)], [np.zeros((2, 40, 30, 40)) for _ in range(3)])
for label, x in (('small arrays', small), ('large arrays', large)):
    match_t3(x)
    print('    a T3, d = 3, %s: repeated shapes %5.2f us' % (label, best(lambda: match_t3(x), 5000) * 1e6))

# The library's own checks of the same objects today: the frontend classes' validate methods.
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m


def new_sizes(match, objects):
    return best(lambda: [match(o) for o in objects], 1, setup=type_patterns._CACHE.clear, repeat=5) / len(objects)


print("\nAgainst the frontend classes' validate methods, on objects built by the library (d = 3, C = (2,), K = (5,)):")
np.random.seed(0)
xs = [t3.TuckerTensorTrain.randn((10, 11, 12 + k), (3, 4, 5), (1, 2, 6, 1), stack_shape=(2,)) for k in range(40)]
points = [bvf.t3_orthogonal_representations(x) for x in xs]
tangents = [t3m.MANIFOLD.randn(point.frame, tangent_stack_shape=(5,)) for point in points]
x, tangent = xs[0], tangents[0]
match_x = lambda x: match_types('f', x=(x.data, T3))
match_tangent = lambda v: match_types('f', frame=(v.frame.data, FRAME), coordinates=(v.coordinates, COORDINATES))
for label, validate, match, first, objects in (
        ('TuckerTensorTrain.validate against T3', x.validate, match_x, x, xs),
        ('T3Tangent.validate against FRAME, COORDINATES', tangent.validate, match_tangent, tangent, tangents)):
    match(first)
    by_class, repeated, new = best(validate, 3000), best(lambda: match(first), 3000), new_sizes(match, objects)
    print('    %-46s validate %6.2f us   repeated shapes %6.2f us (%4.1fx)   new sizes %7.2f us (%5.1fx)'
          % (label, by_class * 1e6, repeated * 1e6, repeated / by_class, new * 1e6, new / by_class))
