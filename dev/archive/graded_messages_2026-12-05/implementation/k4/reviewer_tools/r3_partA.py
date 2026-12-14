#!/usr/bin/env python3
"""K4, third reviewer: my own checks of part A's new code, written from the design (note rev. 4 §3, §7.1; prose §0 to
§3, §4 preamble, §4.5 to §4.7) before reading the build. Every oracle is independent of the code under test: arrays
written out with np.zeros and slices, the ragged layer, dense einsums of to_dense(), the documented norm test.

    PYTHONPATH=<tree> python -B r3_partA.py [-v] [--only A,B,...]

Each row prints `ok`, `FAIL` (a stated property does not hold), `INFO` (a behaviour to read; no verdict) or `N/A`
(the tree lacks the object). Sections:
  P  PackedVectors at the edges: P1 to P7 (words), widths 0, d = 1, N above every width, jet axes, numpy / jax /
     mixed members, numpy-integer sizes, zero padding out, finite junk in, views and copies as the texts say
  J  its pytree: flatten / unflatten, tree_map, jit (same sizes one trace, other sizes a new one, the output's sizes),
     grad, vmap of the whole object (in_axes=1), eval_shape, pickle, copy, deepcopy
  Q  equality: == and hash refused, allclose (0-d, numpy and jax, under jit, norm-relative against the written-out
     test on both sides of the threshold, junk-blind, other N, one verdict for a stacked object, P8 / P9), and
     corewise_equal (a Python bool, False on padding / type / d, never raises)
  B  the frontend batch: B0 to B7n, B13 (words), pack with and without N (and on a batch of y only / a full weight
     only), unpack (the laws against written-out members), check (the same verdict as the backend's on the ragged
     batch), take against the ragged take, n_measurements, data_metric (the written-out formula; junk in r's padding
     gives zero padding), repr, .data, its pytree under jit
  U  the uniform methods, part A's contract: today's forms give today's result type; a PackedVectors gives a
     PackedVectors exactly for the probe-type outputs, with the tensor's sizes and zero padding, the values of the
     ragged layer (jets of differing jet sizes, N = 8, mixed ww / c forms); U4, U5, U6 words; unscale_coordinates
  E  where a batch enters (local_model, newton_cg + val_batch, mc_sgd + draw), part A's paths: packed frontend batch
     on a uniform point = the backend batch's objective; ragged frontend / backend batch on a uniform point as today;
     E3, E4, E5 (words); a packed batch's structural error raised by the batch's check, before the engine
Exit status 0; the printed record is the result.
"""
import copy
import dataclasses as dc
import math
import pickle
import sys
import traceback
import warnings

import numpy as np

warnings.simplefilter('ignore')
import jax
import jax.numpy as jnp

import t3toolbox as t3t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.fitting as fit
import t3toolbox.backend.fitting as bfit

VERB = '-v' in sys.argv
ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(',')) if '--only' in sys.argv else None
PV = getattr(ut3, 'PackedVectors', None)
FB = fit.LeastSquaresBatch if fit.LeastSquaresBatch is not bfit.LeastSquaresBatch else None
COUNT = {'ok': 0, 'FAIL': 0, 'INFO': 0, 'N/A': 0}


def row(sec, name, verdict, detail=''):
    if ONLY and sec not in ONLY:
        return
    COUNT[verdict] += 1
    if verdict != 'ok' or VERB:
        print('%-4s %s  %-78s %s' % (verdict, sec, name[:78], str(detail)[:150]))


def check(sec, name, fn):
    '''fn() returns True (ok); ('INFO', text) (INFO); anything else is a FAIL, shown as its detail (so a row written
    `cond or 'detail'` fails with the detail); an exception is a FAIL with its words.'''
    if ONLY and sec not in ONLY:
        return
    try:
        r = fn()
    except Exception as e:      # noqa: BLE001
        row(sec, name, 'FAIL', '%s: %s' % (type(e).__name__, str(e)[:140]))
        if VERB:
            traceback.print_exc()
        return
    if r is True:
        row(sec, name, 'ok')
    elif isinstance(r, tuple) and r and r[0] == 'INFO':
        row(sec, name, 'INFO', r[1])
    else:
        row(sec, name, 'FAIL', r if r not in (False, None) else '')


def raises(sec, name, fn, exc, words):
    '''A refusal: fn() raises exc whose message holds each of words (the text before the first ';' is the rule).'''
    if ONLY and sec not in ONLY:
        return
    try:
        fn()
    except Exception as e:      # noqa: BLE001
        msg = str(e)
        if type(e) is exc and all(w in msg for w in words):
            row(sec, name, 'ok')
        else:
            row(sec, name, 'FAIL', 'got %s: %s' % (type(e).__name__, msg[:140]))
        return
    row(sec, name, 'FAIL', 'returned (accepted)')


def hand_pack(vs, N, lead_pad=None):
    '''packed by hand: np.zeros and a slice per mode (the oracle of pack)'''
    lead = lead_pad if lead_pad is not None else np.shape(vs[0])[:-1]
    out = np.zeros((len(vs),) + tuple(lead) + (N,))
    for i, v in enumerate(vs):
        out[(i,) + tuple(slice(0, s) for s in np.shape(v))] = v
    return out


def junk(array, sizes, value=1e3):
    '''a copy of a packed numpy array with every padded slot of the edge set to value'''
    a = np.array(array, copy=True)
    for i, n in enumerate(sizes):
        a[i, ..., n:] = value
    return a


def pad_is_zero(pv):
    a = np.asarray(pv.array)
    return all(not np.any(a[i, ..., n:]) for i, n in enumerate(pv.mode_sizes))


np.random.seed(0)
SHAPE = (4, 5, 6)
X = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
UX = ut3.UniformTuckerTensorTrain.from_t3(X)
UX8 = ut3.UniformTuckerTensorTrain.from_t3(X, N=8)
DENSE = X.to_dense()
WW = [np.random.randn(3, n) for n in SHAPE]           # W = (3,)
YY = [np.random.randn(3, n) for n in SHAPE]


def dense_probe(ww):
    '''z_i = the dense tensor contracted with ww_j on every mode j != i, W = (3,)'''
    out = []
    for i in range(3):
        others = [j for j in range(3) if j != i]
        sub = 'abc'
        spec = '%s,%s,%s->w%s' % (sub, 'w' + sub[others[0]], 'w' + sub[others[1]], sub[i])
        out.append(np.einsum(spec, DENSE, WW[others[0]], WW[others[1]]))
    return out


def close(a, b, tol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and np.linalg.norm(a - b) <= tol * max(1.0, np.linalg.norm(b)))


# ===================================================================================================== P
def section_P():
    if PV is None:
        row('P', 'PackedVectors', 'N/A')
        return
    a = np.zeros((3, 7, 6))
    raises('P', 'P1 a list as array', lambda: PV([np.zeros(6)] * 3, (6, 6, 6)), TypeError,
           ['PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got', 'PackedVectors.pack(vectors)'])
    raises('P', 'P1 an int as array', lambda: PV(3, (6,)), TypeError, ['PackedVectors: array is one array'])
    raises('P', 'P2 ndim 1', lambda: PV(np.zeros(3), (1, 1, 1)), ValueError,
           ['PackedVectors: array has shape (3,); it has at least the mode axis and the edge'])
    raises('P', 'P3 d = 0', lambda: PV(np.zeros((0, 6)), ()), ValueError,
           ['PackedVectors: array has shape (0, 6): no mode (d >= 1)'])
    raises('P', 'P4 sizes an array', lambda: PV(a, np.array([4, 5, 6])), TypeError,
           ['PackedVectors: mode_sizes is a tuple or a list of integers, (N_0, ..., N_(d-1)); got a ndarray'])
    raises('P', 'P5 a float size', lambda: PV(a, (4.0, 5, 6)), TypeError,
           ['PackedVectors: each entry of mode_sizes is an integer; got 4.0'])
    raises('P', 'P5 a bool size', lambda: PV(a, (True, 5, 6)), TypeError, ['each entry of mode_sizes is an integer'])
    raises('P', 'P6 two sizes for d = 3', lambda: PV(a, (4, 5)), ValueError,
           ['PackedVectors: mode_sizes has 2 sizes, where the array has d = 3 modes (shape (3, 7, 6))'])
    raises('P', 'P7 a size above N', lambda: PV(a, (4, 5, 7)), ValueError,
           ['PackedVectors: mode size 2 is 7, outside [0, N] with N = 6 the width of the array'])
    raises('P', 'P7 a negative size', lambda: PV(a, (4, -1, 6)), ValueError, ['mode size 1 is -1, outside [0, N]'])
    raises('P', 'P4 before P1 (sizes read first)', lambda: PV([1, 2], np.array([1])), TypeError, ['mode_sizes'])
    raises('P', 'K1 pack a PackedVectors', lambda: PV.pack(PV.pack(WW)), TypeError,
           ['PackedVectors.pack: vectors is the ragged form, a tuple or a list of d arrays, one per mode; got a '
            'PackedVectors (packed already)'])
    raises('P', 'K2 pack one array', lambda: PV.pack(hand_pack(WW, 6)), TypeError,
           ['got one array: wrap a packed array with its mode sizes, PackedVectors(array, mode_sizes)'])
    raises('P', 'K3 pack a dict', lambda: PV.pack({0: WW[0]}), TypeError, ['PackedVectors.pack: vectors is the ragged '
                                                                          'form', 'got a dict'])
    raises('P', 'K4 pack order=1', lambda: PV.pack(WW, order=1), TypeError, ['PackedVectors.pack: order is the jet'])
    raises('P', 'K5 N below a width, its own words', lambda: PV.pack(WW, N=5), ValueError,
           ['PackedVectors.pack: N = 5 is below the width of vectors[2], 6'])
    raises('P', 'K5 members disagree before the edge', lambda: PV.pack([np.zeros((3, 4)), np.zeros((2, 5))]),
           ValueError, ['PackedVectors.pack: '])

    p = PV.pack(WW)
    check('P', 'pack == hand-packed, sizes, N, d', lambda: np.array_equal(p.array, hand_pack(WW, 6))
          and p.mode_sizes == SHAPE and p.N == 6 and p.d == 3 and type(p.N) is int and type(p.d) is int)
    check('P', 'pack N=10: hand-packed, padding zero', lambda: np.array_equal(PV.pack(WW, N=10).array,
                                                                            hand_pack(WW, 10)))
    check('P', 'pack is a new array (no shared memory with a member)',
          lambda: not any(np.shares_memory(p.array, w) for w in WW))
    u = p.unpack()
    check('P', 'unpack == the members, a tuple', lambda: isinstance(u, tuple)
          and all(np.array_equal(x, w) for x, w in zip(u, WW)))
    check('P', 'unpack on numpy is views (the text says so)', lambda: all(np.shares_memory(x, p.array) for x in u))
    check('P', 'unpack reads no padding (junk there)', lambda: all(
        np.array_equal(x, w) for x, w in zip(PV(junk(p.array, SHAPE), SHAPE).unpack(), WW)))
    z0 = [np.zeros((3, 0)), np.random.randn(3, 2)]
    check('P', 'a width of 0', lambda: PV.pack(z0).mode_sizes == (0, 2) and [x.shape for x in PV.pack(z0).unpack()]
          == [(3, 0), (3, 2)])
    check('P', 'd = 1', lambda: PV.pack([WW[0]]).array.shape == (1, 3, 4) and np.array_equal(
        PV.pack([WW[0]]).unpack()[0], WW[0]))
    line, still = np.random.randn(2, 3, 4), np.random.randn(1, 3, 5)
    pj = PV.pack([line, still], order=(1,))
    expect = np.zeros((2, 2, 3, 5))
    expect[0, :, :, :4] = line
    expect[1, :1, :, :] = still
    check('P', 'jets of sizes 2 and 1, order (1,): the zero coefficient written out',
          lambda: np.array_equal(pj.array, expect) and pj.mode_sizes == (4, 5))
    check('P', 'jets unpack: the largest jet size, extra coefficient zero',
          lambda: pj.unpack()[1].shape == (2, 3, 5) and not np.any(pj.unpack()[1][1]))
    raises('P', 'jets of other sizes without order: refused', lambda: PV.pack([line, still]), ValueError, [])
    check('P', 'numpy-integer sizes normalized to Python ints', lambda: all(
        type(n) is int for n in PV(p.array, tuple(np.int64(n) for n in SHAPE)).mode_sizes))
    check('P', 'a list of sizes normalized to a tuple', lambda: PV(p.array, list(SHAPE)).mode_sizes == SHAPE)
    pjx = PV.pack([jnp.asarray(w) for w in WW])
    check('P', 'jax members: a jax array, the same values', lambda: isinstance(pjx.array, jax.Array)
          and np.allclose(np.asarray(pjx.array), p.array))
    pmix = PV.pack([WW[0], jnp.asarray(WW[1]), WW[2]])
    check('P', 'numpy and jax members mixed: jax out (the text: "jax if a member is")',
          lambda: isinstance(pmix.array, jax.Array))
    check('P', 'jax unpack: jax arrays of the widths', lambda: all(
        isinstance(x, jax.Array) and x.shape == w.shape for x, w in zip(pjx.unpack(), WW)))
    check('P', 'ShapeDtypeStruct passes the structure check', lambda: PV(jax.ShapeDtypeStruct((3, 7, 6), np.float64),
                                                                         SHAPE).N == 6)
    check('P', 'frozen: setattr refused', lambda: _refused(lambda: setattr(p, 'mode_sizes', (1, 1, 1))))
    check('P', 'dc.replace(array=) keeps the sizes', lambda: dc.replace(p, array=2 * p.array).mode_sizes == SHAPE)
    raises('P', 'dc.replace with a bad array re-validates', lambda: dc.replace(p, array=np.zeros((2, 7, 6))),
           ValueError, ['mode_sizes has 3 sizes'])
    r = repr(p)
    check('P', 'repr: sizes, N, shape, dtype; no values', lambda: 'mode_sizes=(4, 5, 6)' in r and 'N=6' in r
          and '(3, 3, 6)' in r and 'float64' in r and str(round(float(WW[0][0, 0]), 4))[:5] not in r or r)
    check('P', 'no __len__ / __iter__ / __array__', lambda: not any(hasattr(p, k) for k in
                                                                    ('__len__', '__iter__', '__array__')))
    check('P', 'no shape attribute (numpy must not read one)', lambda: not hasattr(p, 'shape'))


def _refused(fn):
    try:
        fn()
    except Exception:           # noqa: BLE001
        return True
    return False


# ===================================================================================================== J
def section_J():
    if PV is None:
        row('J', 'pytree', 'N/A')
        return
    p = PV.pack(WW)
    leaves, tdef = jax.tree_util.tree_flatten(p)
    check('J', 'flatten: one leaf, the array', lambda: len(leaves) == 1 and leaves[0] is p.array)
    check('J', 'unflatten: the same sizes', lambda: jax.tree_util.tree_unflatten(tdef, [2 * p.array]).mode_sizes
          == SHAPE)
    check('J', 'tree_map: a PackedVectors of the same sizes', lambda: jax.tree_util.tree_map(lambda a: 2 * a, p)
          .mode_sizes == SHAPE)
    other = PV.pack([np.random.randn(3, n) for n in (4, 5, 5)], N=6)
    check('J', 'treedefs: same sizes equal, other sizes differ', lambda: jax.tree_util.tree_structure(PV.pack(YY))
          == tdef and jax.tree_util.tree_structure(other) != tdef)
    uxj = UX.to_jax() if hasattr(UX, 'to_jax') else UX
    traces = []

    def f(u, q):
        traces.append(1)
        return u.probe(q)
    jf = jax.jit(f)
    q1, q2 = PV.pack([jnp.asarray(w) for w in WW]), PV.pack([jnp.asarray(y) for y in YY])
    out = jf(uxj, q1)
    jf(uxj, q2)
    check('J', 'jit probe: a second sample of the same sizes, one trace', lambda: len(traces) == 1 or len(traces))
    check('J', 'jit probe: the output a PackedVectors of the tensor\'s sizes',
          lambda: isinstance(out, PV) and out.mode_sizes == SHAPE)
    traces.clear()
    g = jax.jit(lambda q: (traces.append(1), q.array.sum())[1])
    g(q1)
    g(PV(q1.array, (4, 5, 5)))
    check('J', 'other mode sizes, same array: a new trace (the sizes are the key)', lambda: len(traces) == 2
          or 'traces %d' % len(traces))
    raises('J', 'other sizes refused under jit (U4, two static tuples)', lambda: jf(uxj, PV(q1.array, (4, 5, 5))),
           ValueError, ['ww has the mode sizes (4, 5, 5), where this tensor has the shape (4, 5, 6)'])
    gr = jax.grad(lambda q: jnp.sum(uxj.probe(q).array ** 2))(q1)
    check('J', 'grad: a PackedVectors, the sizes, the padding gradient zero', lambda: isinstance(gr, PV)
          and gr.mode_sizes == SHAPE and pad_is_zero(gr))
    vm = jax.vmap(lambda q: uxj.probe(q).array, in_axes=1, out_axes=1)(q1)
    check('J', 'vmap of the whole object, in_axes=1 (W): equals the unmapped call',
          lambda: np.allclose(np.asarray(vm), np.asarray(uxj.probe(q1).array)))
    es = jax.eval_shape(lambda u, q: u.probe(q), uxj, q1)
    check('J', 'eval_shape of probe: a PackedVectors of the sizes', lambda: isinstance(es, PV)
          and es.mode_sizes == SHAPE and tuple(es.array.shape) == (3, 3, 6))
    check('J', 'pickle round trip: corewise_equal', lambda: pickle.loads(pickle.dumps(p)).corewise_equal(p))
    check('J', 'copy and deepcopy: corewise_equal', lambda: copy.copy(p).corewise_equal(p)
          and copy.deepcopy(p).corewise_equal(p))


# ===================================================================================================== Q
def section_Q():
    if PV is None:
        row('Q', 'equality', 'N/A')
        return
    a = PV.pack(WW)
    raises('Q', '== refused (another object), naming allclose and corewise_equal', lambda: a == PV.pack(WW), TypeError,
           ['allclose', 'corewise_equal'])
    raises('Q', 'hash refused', lambda: hash(a), TypeError, [])

    def oracle(u, v, rtol, atol):
        du = [x - y for x, y in zip(u.unpack(), v.unpack())]
        diff = math.sqrt(sum(float(np.linalg.norm(x)) ** 2 for x in du))
        nu = math.sqrt(sum(float(np.linalg.norm(x)) ** 2 for x in u.unpack()))
        nv = math.sqrt(sum(float(np.linalg.norm(x)) ** 2 for x in v.unpack()))
        return diff <= atol + rtol * max(nu, nv)
    norm = math.sqrt(sum(float(np.linalg.norm(w)) ** 2 for w in WW))
    for eps, name in ((0.5e-6, 'just inside'), (2e-6, 'just outside')):
        bumped = [w.copy() for w in WW]
        bumped[1][0, 0] += eps * norm
        b = PV(junk(hand_pack(bumped, 8), SHAPE), SHAPE)               # another N, junk in the padding
        r = a.allclose(b, rtol=1e-6)
        check('Q', 'allclose %s the threshold (N 6 vs 8, junk): the written-out test' % name,
              lambda: bool(r) == oracle(a, b, 1e-6, 0.0) or 'got %s' % r)
    r = a.allclose(PV.pack(WW, N=8))
    check('Q', 'allclose: 0-d, numpy', lambda: np.ndim(r) == 0 and isinstance(r, (np.ndarray, np.bool_))
          and bool(r) or '%r' % type(r))
    check('Q', 'allclose atol: a zero object against a tiny one', lambda: bool(
        PV.pack([0 * w for w in WW]).allclose(PV.pack([1e-12 * w for w in WW]), atol=1e-9)) and not bool(
        PV.pack([0 * w for w in WW]).allclose(PV.pack([1e-12 * w for w in WW]))))
    aj = PV.pack([jnp.asarray(w) for w in WW])
    rj = aj.allclose(aj)
    check('Q', 'allclose: a jax 0-d for jax arrays', lambda: isinstance(rj, jax.Array) and rj.shape == ())
    check('Q', 'allclose under jax.jit', lambda: bool(jax.jit(lambda u, v: u.allclose(v))(aj, aj)))
    stacked = PV.pack([np.random.randn(2, 3, n) for n in SHAPE])
    check('Q', 'one verdict for a stacked object', lambda: np.ndim(stacked.allclose(stacked)) == 0)
    raises('Q', 'P8 other not a PackedVectors', lambda: a.allclose(tuple(WW)), TypeError,
           ['PackedVectors.allclose: other is a PackedVectors; got a tuple (ragged)'])
    raises('Q', 'P9 other mode sizes', lambda: a.allclose(PV.pack([np.zeros((3, n)) for n in (4, 5, 5)])),
           ValueError, ['PackedVectors.allclose: other has the mode sizes (4, 5, 5), where this has (4, 5, 6)'])
    raises('Q', 'P9 other lead', lambda: a.allclose(PV.pack([np.zeros((2, n)) for n in SHAPE])), ValueError,
           ["other's array has shape"])
    ce = a.corewise_equal(PV.pack(WW))
    check('Q', 'corewise_equal: a Python bool, True for an equal copy', lambda: type(ce) is bool and ce)
    check('Q', 'corewise_equal: False for junk in the padding', lambda: a.corewise_equal(
        PV(junk(a.array, SHAPE), SHAPE)) is False)
    check('Q', 'corewise_equal: False for another N', lambda: a.corewise_equal(PV.pack(WW, N=8)) is False)
    check('Q', 'corewise_equal: False for a tuple, never raises', lambda: a.corewise_equal(tuple(WW)) is False)
    check('Q', 'corewise_equal: False for another d, never raises', lambda: a.corewise_equal(PV.pack(WW[:2])) is False)
    check('Q', 'corewise_equal: False for other sizes, same array', lambda: a.corewise_equal(
        PV(a.array, (4, 5, 5))) is False)


# ===================================================================================================== B
def section_B():
    if PV is None or FB is None:
        row('B', 'frontend batch', 'N/A', 'the frontend class is absent (the export still the backend\'s)')
        return
    W = 'LeastSquaresBatch'
    raises('B', 'B0 unknown kind', lambda: FB('probes', (), WW, YY), ValueError,
           ["t3toolbox.fitting.LeastSquaresBatch: unknown kind 'probes'"])
    raises('B', 'B1 a bare-array sample', lambda: FB('probe', (), hand_pack(WW, 6), YY), TypeError,
           ['t3toolbox.fitting.LeastSquaresBatch: the sample of the probe kind is a tuple or a list of d arrays'])
    raises('B', 'B2 a PackedVectors index', lambda: FB('entries', (), PV.pack([np.zeros((3, 1))] * 3),
                                                       np.zeros(3)), TypeError, ['index of the entries kind'])
    raises('B', 'B3 apply y as a tuple', lambda: FB('apply', (), WW, (np.zeros(3),)), TypeError,
           ['is one array (it has no mode axis'])
    raises('B', 'B4 sample ragged, y packed', lambda: FB('probe', (), WW, PV.pack(YY)), TypeError,
           ['the per-mode members of a batch are in one form'])
    raises('B', 'B5 y of other sizes', lambda: FB('probe', (), PV.pack(WW), PV.pack(
        [np.zeros((3, n)) for n in (4, 5, 5)], N=6)), ValueError,
        ['t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), where the sample has (4, 5, 6)'])
    raises('B', 'B6 y of another N', lambda: FB('probe', (), PV.pack(WW), PV.pack(YY, N=8)), ValueError,
           ['the data y is packed to N = 8, where the sample is packed to N = 6'])
    rb = FB('probe', (), WW, YY, block_weight=np.array([1.0, 2.0, 3.0]),
            full_weight=[np.random.rand(1, n) for n in SHAPE])
    pb = rb.pack()
    raises('B', 'B7 pack a packed batch', lambda: pb.pack(), TypeError,
           ['t3toolbox.fitting.LeastSquaresBatch.pack: this batch is packed already'])
    raises('B', 'B7u unpack a ragged batch', lambda: rb.unpack(), TypeError,
           ['t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already'])
    nob = FB('apply', (), None, np.zeros(3))
    raises('B', 'B7n pack, no per-mode member', lambda: nob.pack(), ValueError,
           ['this batch has no per-mode member (no sample): there is nothing to pack'])
    raises('B', 'B7n unpack, no per-mode member', lambda: nob.unpack(), ValueError, ['nothing to unpack'])
    raises('B', 'B8 pack N below a width, its own words', lambda: rb.pack(N=5), ValueError,
           ['t3toolbox.fitting.LeastSquaresBatch.pack: '])
    raises('B', 'B13 ==', lambda: pb == rb.pack(), TypeError, ['t3toolbox.fitting.LeastSquaresBatch: == is not defined'])
    check('B', 'pack: members PackedVectors equal to the hand-packed, sizes, N', lambda: isinstance(pb.sample, PV)
          and np.array_equal(pb.sample.array, hand_pack(WW, 6)) and np.array_equal(pb.y.array, hand_pack(YY, 6))
          and np.array_equal(pb.full_weight.array, hand_pack(rb.full_weight, 6))
          and pb.sample.mode_sizes == SHAPE and pb.block_weight is rb.block_weight)
    check('B', 'pack(N=9): every member at 9', lambda: {m.array.shape[-1] for m in (rb.pack(N=9).sample,
                                                                                     rb.pack(N=9).y)} == {9})
    for which in ('y', 'full_weight'):
        kw = {'y': dict(y=YY), 'full_weight': dict(y=None, full_weight=YY)}[which]
        only = FB('probe', (), None, kw.get('y'), full_weight=kw.get('full_weight'))
        check('B', 'pack(N=None) on a probe batch of %s only (S1), round trip' % which, lambda: all(
            np.array_equal(a_, b_) for a_, b_ in zip(getattr(only.pack().unpack(), which), YY))
            and getattr(only.pack(), which).N == 6)
    back = pb.unpack()
    check('B', 'unpack(pack(b)) == b member by member', lambda: all(
        all(np.array_equal(u, v) for u, v in zip(getattr(back, f), getattr(rb, f)))
        for f in ('sample', 'y', 'full_weight')) and back.block_weight is rb.block_weight)
    jy = [junk(m.array, SHAPE) for m in (pb.sample, pb.y)]
    pj = FB('probe', (), PV(jy[0], SHAPE), PV(jy[1], SHAPE))
    check('B', 'pack(unpack(p)) has zero padding where p held junk', lambda: pad_is_zero(pj.unpack().pack().y))
    idx = np.array([0, 2])
    tr, tp = rb.take(idx), pb.take(idx)
    check('B', 'take: the ragged take, unpacked; scale n/b; drawn indices', lambda: all(
        np.array_equal(u, v) for u, v in zip(tp.unpack().y, tr.y)) and float(tp.minibatch_scale) == 3 / 2
        and np.array_equal(tp.drawn_indices, idx) and isinstance(tp, FB) and tp.y.mode_sizes == SHAPE)
    check('B', 'n_measurements = prod(W)', lambda: pb.n_measurements == 3 and rb.n_measurements == 3)
    check('B', '.data: the backend class, bare arrays', lambda: type(pb.data) is bfit.LeastSquaresBatch
          and type(pb.data.sample) is np.ndarray)
    r = [np.random.randn(3, n) for n in SHAPE]
    expect = [rb.block_weight[i] ** 2 * rb.full_weight[i] ** 2 * r[i] for i in range(3)]
    mr = pb.data_metric(PV(junk(hand_pack(r, 6), SHAPE), SHAPE))
    check('B', 'data_metric packed: the written-out formula; zero padding with junk in r', lambda: isinstance(mr, PV)
          and mr.mode_sizes == SHAPE and pad_is_zero(mr) and all(close(u, v) for u, v in zip(mr.unpack(), expect)))
    check('B', 'data_metric ragged: the written-out formula', lambda: all(close(u, v) for u, v in
                                                                         zip(rb.data_metric(r), expect)))
    check('B', 'data_metric drawn: gamma', lambda: all(close(u, 1.5 * v[idx]) for u, v in
                                                       zip(tp.data_metric(PV.pack([x[idx] for x in r])).unpack(),
                                                           expect)))
    raises('B', 'B9 data_metric packed, r ragged', lambda: pb.data_metric(r), TypeError,
           ['t3toolbox.fitting.LeastSquaresBatch.data_metric: r is a PackedVectors'])
    raises('B', 'B10 data_metric packed, r other N', lambda: pb.data_metric(PV.pack(r, N=8)), ValueError,
           ['r is packed to N = 8, where the batch is padded to N = 6'])
    raises('B', 'B11 data_metric ragged, r packed', lambda: rb.data_metric(PV.pack(r)), TypeError,
           ['r is in the form of the batch'])
    raises('B', 'B12 check packed, other shape', lambda: pb.check((4, 5, 7)), ValueError,
           ['t3toolbox.fitting.LeastSquaresBatch.check: the batch has the mode sizes (4, 5, 6), where shape is'])
    bad = [('y of another W', dict(y=[np.zeros((2, n)) for n in SHAPE])),
           ('block weight of shape (2,)', dict(block_weight=np.ones(2))),
           ('full weight of another W', dict(full_weight=[np.ones((2, n)) for n in SHAPE]))]
    for name, kw in bad:
        args = dict(y=YY, block_weight=None, full_weight=None)
        args.update(kw)
        ragged = FB('probe', (), WW, args['y'], block_weight=args['block_weight'], full_weight=args['full_weight'])
        verdicts = []
        for b in (ragged.data, ragged.pack()):
            try:
                b.check(SHAPE)
                verdicts.append('accepted')
            except Exception as e:      # noqa: BLE001
                verdicts.append('%s: %s' % (type(e).__name__, str(e)))
        check('B', 'check, %s: packed gives the backend\'s verdict on the ragged batch' % name,
              lambda: verdicts[0] == verdicts[1] or ' | '.join(v[:70] for v in verdicts))
    check('B', 'repr frontend packed / ragged; backend', lambda: repr(pb) == "t3toolbox.fitting.LeastSquaresBatch("
          "kind='probe', order=(), packed, mode_sizes=(4, 5, 6), N=6)" and repr(rb).endswith('ragged)')
          and repr(rb.data) == "t3toolbox.backend.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)"
          or '%s | %s' % (repr(pb), repr(rb.data)))
    eb = FB('entries', (), (np.array([3, 0]), np.array([1, 4]), np.array([2, 5])), np.zeros(2))
    ep = eb.pack()
    check('B', 'entries pack: the index one array (d,)+W; unpack: the tuple', lambda: np.array_equal(
        ep.sample, np.array([[3, 0], [1, 4], [2, 5]])) and [i.tolist() for i in ep.unpack().sample]
        == [[3, 0], [1, 4], [2, 5]])
    traces = []
    jf = jax.jit(lambda b: (traces.append(1), b.data_metric(b.y))[1])
    jb = FB('probe', (), PV.pack([jnp.asarray(w) for w in WW]), PV.pack([jnp.asarray(y) for y in YY]))
    jf(jb)
    jf(FB('probe', (), PV.pack([jnp.asarray(y) for y in YY]), PV.pack([jnp.asarray(w) for w in WW])))
    check('B', 'jit of a packed batch: a second of the same sizes, one trace', lambda: len(traces) == 1
          or 'traces %d' % len(traces))
    check('B', 'jit unpack: the ragged batch', lambda: [a_.shape for a_ in jax.jit(lambda b: b.unpack())(jb).y]
          == [(3, n) for n in SHAPE])


# ===================================================================================================== U
def section_U():
    if PV is None:
        row('U', 'uniform methods', 'N/A')
        return
    pw, py = PV.pack(WW), PV.pack(YY)
    check('U', 'probe: ragged in -> a tuple (today)', lambda: isinstance(UX.probe(WW), tuple))
    check('U', 'probe: bare packed in -> an array (today)', lambda: isinstance(UX.probe(hand_pack(WW, 6)), np.ndarray))
    z = UX.probe(pw)
    check('U', 'probe: PackedVectors in -> one, the sizes, zero padding, the dense values', lambda: isinstance(z, PV)
          and z.mode_sizes == SHAPE and pad_is_zero(z) and all(close(u, v) for u, v in zip(z.unpack(),
                                                                                           dense_probe(WW))))
    zj = UX.probe(PV(junk(pw.array, SHAPE), SHAPE))
    check('U', 'probe: finite junk in ww\'s padding changes nothing', lambda: zj.corewise_equal(z) or
          (bool(zj.allclose(z)) and ('INFO', 'equal values, not bitwise')))
    check('U', 'apply: PackedVectors in -> an array, the ragged value', lambda: close(UX.apply(pw), X.apply(WW)))
    z8 = UX8.probe(PV.pack(WW, N=8))
    check('U', 'N = 8: probe equal to the ragged probe', lambda: z8.N == 8 and all(
        close(u, v) for u, v in zip(z8.unpack(), X.probe(WW))))
    raises('U', 'U4 probe, other sizes', lambda: UX.probe(PV(pw.array, (4, 5, 5))), ValueError,
           ['UniformTuckerTensorTrain.probe: ww has the mode sizes (4, 5, 5), where this tensor has the shape '
            '(4, 5, 6)'])
    raises('U', 'U5 probe, another N', lambda: UX.probe(PV.pack(WW, N=8)), ValueError,
           ['UniformTuckerTensorTrain.probe: ww is packed to N = 8, where this tensor is padded to N = 6; repack it '
            'with PackedVectors.pack(ww.unpack(), N=6)'])
    raises('U', 'U4 probe_corewise_transpose, c other sizes', lambda: UX.probe_corewise_transpose(
        pw, PV(py.array, (4, 5, 5))), ValueError, ['c has the mode sizes (4, 5, 5)'])
    line = [np.random.randn(2, 3, n) for n in SHAPE[:2]] + [np.random.randn(1, 3, SHAPE[2])]
    zl = UX.probe(PV.pack(line, order=(1,)), order=(1,))
    full_line = [line[0], line[1], np.concatenate([line[2], np.zeros((1, 3, SHAPE[2]))])]
    check('U', 'jets of differing jet sizes, order (1,): the ragged probe on the zero-filled jets', lambda: all(
        close(u, v) for u, v in zip(zl.unpack(), X.probe(full_line, (1,)))))
    g_ref = X.probe_corewise_transpose(WW, YY)
    for name, ww_, c_ in (('both PackedVectors', pw, py), ('ww PackedVectors, c ragged', pw, YY),
                          ('ww ragged, c PackedVectors', WW, py)):
        check('U', 'probe_corewise_transpose, %s: the ragged gradient (dense of the cores)' % name,
              lambda: _same_grad(UX.probe_corewise_transpose(ww_, c_), g_ref))
    import t3toolbox.uniform_manifold as ut3m
    frame = ut3m.UNIFORM_MANIFOLD.frame(UX)
    tv = ut3m.UNIFORM_MANIFOLD.randn(frame) if frame is not None else None
    if tv is None:
        row('U', 'UT3Tangent rows', 'N/A', 'no frame constructor found')
    else:
        rv = tv.to_t3tangent()
        zt = tv.probe(pw)
        check('U', 'UT3Tangent.probe: a PackedVectors of the sizes, the ragged tangent\'s probe', lambda: isinstance(
            zt, PV) and zt.mode_sizes == SHAPE and pad_is_zero(zt) and all(close(u, w) for u, w in zip(
                zt.unpack(), rv.probe(WW))))
        check('U', 'UT3Tangent.apply: the ragged tangent\'s apply', lambda: close(tv.apply(pw), rv.apply(WW)))
        for name, ww_, c_ in (('both PackedVectors', pw, py), ('ww ragged, c PackedVectors', WW, py)):
            check('U', 'UT3Tangent.probe_transpose, %s: today\'s ragged path, dense' % name, lambda: close(
                ut3m.UT3Tangent.probe_transpose(frame, ww_, c_).to_dense(),
                ut3m.UT3Tangent.probe_transpose(frame, WW, YY).to_dense()))
        raises('U', 'U4 UT3Tangent.probe_transpose, c other sizes (noun: the frame)', lambda: ut3m.UT3Tangent.probe_transpose(
            frame, pw, PV(py.array, (4, 5, 5))), ValueError, ["UT3Tangent.probe_transpose: c has the mode sizes (4, 5, 5), "
                                                              "where the frame has the shape (4, 5, 6)"])
    s = [10.0 ** np.random.randn(n) for n in SHAPE]
    check('U', 'unscale_coordinates: PackedVectors (d, N) = the ragged scales', lambda: np.allclose(
        UX.unscale_coordinates(PV.pack(s)).to_dense(), UX.unscale_coordinates(s).to_dense()))
    raises('U', 'U6 unscale_coordinates (d, k, N)', lambda: UX.unscale_coordinates(PV.pack([np.ones((2, n)) for n in
                                                                                         SHAPE])), ValueError,
           ['UniformTuckerTensorTrain.unscale_coordinates: scales has shape (3, 2, 6); one scale per coordinate, '
            'packed (d, N)'])


def _same_grad(g, g_ref):
    '''a uniform gradient pair against the ragged cores' gradient: unpad by the ragged shapes'''
    tb, tt = (np.asarray(a) for a in g)
    rb, rt = g_ref
    ok = all(close(tb[i][tuple(slice(0, s) for s in np.shape(rb[i]))], rb[i]) for i in range(3))
    ok = ok and all(close(tt[i][tuple(slice(0, s) for s in np.shape(rt[i]))], rt[i]) for i in range(3))
    return ok


# ===================================================================================================== E
def section_E():
    if PV is None or FB is None:
        row('E', 'entries of a batch', 'N/A')
        return
    oracle = t3t.LeastSquaresOracle()
    yy = X.probe(WW)
    bb = bfit.LeastSquaresBatch('probe', (), WW, yy)
    rb = FB('probe', (), WW, yy)
    pb = rb.pack()
    x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)))
    G = t3t.UNIFORM_COREWISE
    f_ref = 0.5 * sum(float(np.sum((zi - yi) ** 2)) for zi, yi in zip(x0.to_t3().probe(WW), yy))   # written out
    check('E', 'the backend batch on a uniform point (today\'s path, kept in part A)', lambda: close(
        fit.local_model(G, oracle, bb, x0).objective_value, f_ref, 1e-12))
    check('E', 'packed frontend batch on a uniform point: f written out', lambda: close(
        fit.local_model(G, oracle, pb, x0).objective_value, f_ref, 1e-12))
    check('E', 'ragged frontend batch on a uniform point: runs as today', lambda: close(
        fit.local_model(G, oracle, rb, x0).objective_value, f_ref, 1e-12))
    check('E', 'packed batch at N = 8 on a point padded to 8', lambda: close(fit.local_model(
        G, oracle, rb.pack(N=8), ut3.UniformTuckerTensorTrain.from_t3(x0.to_t3(), N=8)).objective_value, f_ref, 1e-12))
    raises('E', 'E3 packed batch of other sizes', lambda: fit.local_model(G, oracle, FB(
        'probe', (), PV(pb.sample.array, (4, 5, 5)), PV(pb.y.array, (4, 5, 5))), x0), ValueError,
        ['local_model: the batch has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)'])
    raises('E', 'E4 packed batch of another N', lambda: fit.local_model(G, oracle, rb.pack(N=8), x0), ValueError,
           ['local_model: the batch is packed to N = 8, where the point is padded to N = 6; pack its ragged form '
            'with batch.pack(N=6)'])
    raises('E', 'E5 packed batch on a ragged point', lambda: fit.local_model(t3t.COREWISE, oracle, pb, X), TypeError,
           ['local_model: a TuckerTensorTrain takes a ragged batch; the batch is packed (for a '
            'UniformTuckerTensorTrain): batch.unpack() is the ragged batch'])
    check('E', 'ragged frontend batch on a ragged point: f written out', lambda: close(
        fit.local_model(t3t.COREWISE, oracle, rb, X).objective_value,
        0.5 * sum(float(np.sum((zi - yi) ** 2)) for zi, yi in zip(X.probe(WW), yy)), 1e-12))
    badW = FB('probe', (), PV.pack(WW), PV.pack([np.zeros((2, n)) for n in SHAPE]))
    try:
        fit.local_model(G, oracle, badW, x0)
        row('E', 'a packed batch\'s structural error (y of another W) raised by its check', 'FAIL', 'accepted')
    except Exception as e:      # noqa: BLE001
        tb = traceback.extract_tb(e.__traceback__)
        by = [fr.name for fr in tb]
        row('E', 'a packed batch\'s structural error (y of another W) raised by its check, not the engine',
            'ok' if 'check' in by and 'sampling_variables' not in by else 'FAIL', '%s; %s' % (by[-3:], str(e)[:80]))
    xr, st = t3t.newton_cg(G, oracle, pb, x0, val_batch=pb, max_newton=2)
    check('E', 'newton_cg, a packed batch and val_batch: a UniformTuckerTensorTrain',
          lambda: isinstance(xr, ut3.UniformTuckerTensorTrain))
    raises('E', 'E4 newton_cg val_batch of another N', lambda: t3t.newton_cg(G, oracle, pb, x0, val_batch=rb.pack(N=8),
                                                                              max_newton=1), ValueError,
           ['newton_cg: the validation batch is packed to N = 8'])
    rng = np.random.default_rng(0)
    xs, _ = t3t.mc_sgd(G, oracle, pb, x0, rng, 2, draw=lambda g: pb.take(g.choice(3, 2, replace=False)), max_iter=2)
    check('E', 'mc_sgd, a draw returning packed frontend batches', lambda: isinstance(xs, ut3.UniformTuckerTensorTrain))
    raises('E', 'mc_sgd, a draw of another N: E4 (the batch a draw returned)', lambda: t3t.mc_sgd(
        G, oracle, pb, x0, rng, 2, draw=lambda g: rb.pack(N=8).take(np.array([0, 1])), max_iter=1), ValueError,
        ['mc_sgd: the batch a draw returned is packed to N = 8'])
    xg, _ = t3t.mc_sgd(t3t.COREWISE, oracle, rb, X, rng, 2, draw=lambda g: rb.take(np.array([0, 1])), max_iter=2)
    check('E', 'mc_sgd ragged, a draw returning ragged frontend batches', lambda: isinstance(xg, t3.TuckerTensorTrain))


for sec in ('P', 'J', 'Q', 'B', 'U', 'E'):
    try:
        globals()['section_' + sec]()
    except Exception as e:      # noqa: BLE001
        row(sec, 'SECTION ABORTED', 'FAIL', '%s: %s' % (type(e).__name__, str(e)[:140]))
        if VERB:
            traceback.print_exc()
print('rows: %s' % COUNT)
