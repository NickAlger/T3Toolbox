"""Reviewer 7: the refusal table, the dtype matrix and the numpy-or-jax rule of K1 part 3's public functions, from the
signed-off texts (`k1/prose_edits.md` §2.2 to §2.5, §2.9; note §4.4, §4.5; decision P3-3: a container of the wrong kind
is a TypeError, a shape a ValueError). Only for part 3's tree.

    PYTHONPATH=<part 3 tree> python -B part3_refusals.py [--only refusals,check_data,dtypes,jax] [-v]

refusals: every input the texts say a function refuses, with the exception type, and (in the same table) what it must
    accept: a full weight's size-1 axes between F and the edge, a size-1 K, a packed r with a packed full weight, a list
    for a tuple, an entries block as a number or a 0-d array. A row prints its message with -v; a few rows also
    check a phrase the texts or the tests rely on (unpack_vectors; the function's name).
check_data: the new rule for y (exact but for C axes of 1; one C pattern across the modes, naming np.broadcast_to),
    the messages the tests match on, check_weight unchanged (still passes an edge of 1 until part 4).
dtypes: the public metrics and converters on r int64 / float32 / float64 x each weight absent, int64, float32,
    float64 x the scale: each result array's dtype is the lowest floating precision of its r array and the weights
    given (default float when none), bitwise the rule written out (metric_dtype_matrix.model); ragged modes of
    different precision keep their own; the inverse casts the dual jet first. A mutant taking the dtype from r
    alone (M8) fails here on r float64 with a float32 weight.
jax: each new function with a jax block weight (and, separately, a jax full weight or y) beside numpy data returns
    jax; a numpy float64 r with a jax float32 weight gives float32; each runs under jax.jit with the arrays traced.
"""
import argparse
import itertools
import os
import sys

import numpy as np

import t3toolbox.backend.jets as jets

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metric_dtype_matrix import model, rule_dtype   # noqa: E402  (the dtype rule, written out; reviewer 5's)

FAILS = []
COUNT = [0]
VERBOSE = [False]


def report(label, ok, detail=''):
    COUNT[0] += 1
    if not ok:
        FAILS.append(label)
        print('FAIL', label, detail)


def expect(label, call, exc, phrase=None):
    '''exc None: must not raise. Else must raise exactly that type (TypeError and ValueError are told apart).'''
    try:
        call()
    except Exception as e:                      # noqa: BLE001
        if VERBOSE[0]:
            print('   %-70s %s: %s' % (label[:70], type(e).__name__, str(e)[:150]))
        if exc is None:
            report(label, False, 'raised %s: %s' % (type(e).__name__, str(e)[:200]))
        else:
            report(label, type(e) is exc, 'raised %s, expected %s: %s' % (type(e).__name__, exc.__name__,
                                                                         str(e)[:200]))
            if phrase is not None:
                report(label + ' [message names %r]' % phrase, phrase in str(e), str(e)[:200])
        return
    report(label, exc is None, 'did not raise (expected %s)' % (getattr(exc, '__name__', exc),))


rng = np.random.default_rng(3)
pos = lambda *s: 0.5 + rng.random(s)


def refusals():
    PM, AM, EM = jets.probe_data_metric, jets.apply_data_metric, jets.entries_data_metric
    order, F = (1,), (2,)                       # d = 2 = n + 1: the E3b coincidence
    W, C, Ns = (3,), (2,), (4, 5)
    d = 2
    r = [rng.standard_normal(F + W + C + (N,)) for N in Ns]
    packed = np.zeros((d,) + F + W + C + (5,))
    for i, a in enumerate(r):
        packed[i, ..., :a.shape[-1]] = a
    b = pos(d, *F)
    f = [pos(*(F + W + C + (N,))) for N in Ns]
    f_packed = np.zeros_like(packed) + 1.0
    T, V = TypeError, ValueError
    rows = [
        # ---------------------------------------------------------------- probe_data_metric
        ('probe metric: good, ragged', lambda: PM(order, r, b, f, None), None),
        ('probe metric: good, packed with a packed full weight', lambda: PM(order, packed, b, f_packed, 2.0), None),
        ('probe metric: lists for tuples', lambda: PM(order, list(r), b, list(f), None), None),
        ('probe metric: full weight W and C of 1', lambda: PM(order, r, b, [pos(2, 1, 1, N) for N in Ns], None), None),
        ('probe metric: full weight with a size-1 K (r with K)',
         lambda: PM(order, [rng.standard_normal((2, 3, 4, 2, N)) for N in Ns], b,
                    [pos(2, 3, 1, 2, N) for N in Ns], None), None),
        ('probe metric: packed full weight W, C of 1', lambda: PM(order, packed, b, pos(2, 2, 1, 1, 5), None), None),
        ('probe metric: scale a 0-d array', lambda: PM(order, r, None, None, np.asarray(0.5)), None),
        ('probe metric: order an int', lambda: PM(1, r, None, None, None), T),
        ('probe metric: order a list', lambda: PM([1], r, None, None, None), T),
        ('probe metric: order a bool entry', lambda: PM((True,), r, None, None, None), T),
        ('probe metric: order negative', lambda: PM((-1,), r, None, None, None), V),
        ('probe metric: r with no mode (empty tuple)', lambda: PM(order, (), None, None, None), V),
        ('probe metric: an array of r with a size-1 slot axis (F = 2)',
         lambda: PM(order, [r[0][:1], r[1]], None, None, None), V),
        ('probe metric: a size-1 slot axis of r, with a block weight (would broadcast)',
         lambda: PM(order, [a[:1] for a in r], b, None, None), V),
        ('probe metric: an array of r of rank m (no edge)', lambda: PM(order, [np.ones(2), np.ones(2)], None, None,
                                                                      None), V),
        ('probe metric: packed r of rank m + 1', lambda: PM(order, np.ones((2, 2)), None, None, None), V),
        ('probe metric: packed r with a wrong slot axis', lambda: PM(order, np.ones((2, 3, 3, 5)), None, None, None), V),
        ('probe metric: block (n+1,) at d = n+1 (E3b)', lambda: PM(order, r, np.array([1.0, 2.0]), None, None), V,
         'probe_data_metric'),
        ('probe metric: block (1,)+F (a mode axis of 1)', lambda: PM(order, r, pos(1, 2), None, None), V),
        ('probe metric: block (d,)+F+(1,)', lambda: PM(order, r, pos(2, 2, 1), None, None), V),
        ('probe metric: block F+(d,) at d != F', lambda: PM((2,), [np.ones((3, 3, N)) for N in Ns], pos(3, 2), None,
                                                            None), V),
        ('probe metric: block a tuple', lambda: PM(order, r, tuple(b), None, None), T),
        ('probe metric: block a list', lambda: PM(order, r, [list(x) for x in b], None, None), T),
        ('probe metric: block weight a Python float', lambda: PM(order, r, 2.0, None, None), V),
        ('probe metric: ragged r, packed full weight (a mix)', lambda: PM(order, r, None, f_packed[:, ..., :4], None),
         T),
        ('probe metric: packed r, tuple full weight (a mix)', lambda: PM(order, packed, None, tuple(f), None), T),
        ('probe metric: full weight with another count of arrays', lambda: PM(order, r, None, f[:1], None), V),
        ('probe metric: full weight of another rank', lambda: PM(order, r, None, [x[..., 0] for x in f], None), V),
        ('probe metric: full weight with a jet axis of 1', lambda: PM(order, r, None, [x[:1] for x in f], None), V),
        ('probe metric: full weight with an edge of 1', lambda: PM(order, r, None, [x[..., :1] for x in f], None), V),
        ('probe metric: full weight with a middle axis neither 1 nor full',
         lambda: PM(order, r, None, [pos(2, 2, 2, N) for N in Ns], None), V),
        ('probe metric: full weight of mode 1 with mode 0\'s edge', lambda: PM(order, r, None, [f[0], f[0]], None), V),
        ('probe metric: packed full weight with a mode axis of 1', lambda: PM(order, packed, None, f_packed[:1], None),
         V),
        ('probe metric: packed full weight with an edge of 1', lambda: PM(order, packed, None, f_packed[..., :1], None),
         V),
        ('probe metric: packed full weight with a jet axis of 1', lambda: PM(order, packed, None, f_packed[:, :1],
                                                                            None), V),
        ('probe metric: scale of shape (2,)', lambda: PM(order, r, None, None, np.ones(2)), V),
        # ---------------------------------------------------------------- apply_data_metric
        ('apply metric: good, full weight W of 1', lambda: AM(order, np.ones(F + W), pos(*F), pos(2, 1), None), None),
        ('apply metric: good, full weight with a size-1 K', lambda: AM(order, np.ones(F + W + (2,) + C), pos(*F),
                                                                       pos(2, 3, 1, 2), None), None),
        ('apply metric: order an int', lambda: AM(1, np.ones(F + W), None, None, None), T),
        ('apply metric: r a tuple', lambda: AM(order, tuple(np.ones(F + W)), None, None, None), T),
        ('apply metric: r a list', lambda: AM(order, [np.ones(W)] * 2, None, None, None), T),
        ('apply metric: r of rank < m', lambda: AM((1, 1), np.ones(2), None, None, None), V),
        ('apply metric: r with a size-1 slot axis', lambda: AM(order, np.ones((1,) + W), pos(*F), None, None), V),
        ('apply metric: r with a wrong slot axis', lambda: AM(order, np.ones((3,) + W), None, None, None), V),
        ('apply metric: block (d,)+F', lambda: AM(order, np.ones(F + W), pos(2, 2), None, None), V),
        ('apply metric: block of shape (1,) at F = (2,)', lambda: AM(order, np.ones(F + W), pos(1), None, None), V),
        ('apply metric: block a tuple', lambda: AM(order, np.ones(F + W), (1.0, 2.0), None, None), T),
        ('apply metric: full weight a tuple', lambda: AM(order, np.ones(F + W), None, (np.ones(W),) * 2, None), T),
        ('apply metric: full weight of another rank', lambda: AM(order, np.ones(F + W), None, np.ones(F), None), V),
        ('apply metric: full weight with a jet axis of 1', lambda: AM(order, np.ones(F + W), None, np.ones((1,) + W),
                                                                      None), V),
        ('apply metric: full weight, other axis neither 1 nor full',
         lambda: AM(order, np.ones(F + W), None, np.ones(F + (2,)), None), V),
        ('apply metric: scale of shape (1,)', lambda: AM(order, np.ones(F + W), None, None, np.ones(1)), V),
        # ---------------------------------------------------------------- entries_data_metric
        ('entries metric: good, block a number', lambda: EM(np.ones(W + C), 2.0, pos(1, 2), None), None),
        ('entries metric: good, block 0-d', lambda: EM(np.ones(W + C), np.asarray(2.0), None, 1.0), None),
        ('entries metric: good, an integer block', lambda: EM(np.ones(W), 2, None, None), None),
        ('entries metric: r a tuple', lambda: EM(tuple(np.ones(W)), None, None, None), T),
        ('entries metric: block of shape (1,)', lambda: EM(np.ones(W), np.ones(1), None, None), V),
        ('entries metric: block a tuple', lambda: EM(np.ones(W), (2.0,), None, None), T),
        ('entries metric: full weight a tuple', lambda: EM(np.ones(W), None, (np.ones(W),), None), T),
        ('entries metric: full weight of another rank', lambda: EM(np.ones(W + C), None, np.ones(W), None), V),
        ('entries metric: full weight, an axis neither 1 nor full', lambda: EM(np.ones(W), None, np.ones(2), None),
         V),
        ('entries metric: scale of shape (2,)', lambda: EM(np.ones(W), None, None, np.ones(2)), V),
    ]
    # ---------------------------------------------------------------- the converters (forward and inverse alike)
    for name, fn in (('probe forward', jets.probe_jet_to_dual_jet), ('probe inverse', jets.probe_dual_jet_to_jet)):
        rows += [
            (name + ': good, lists', lambda fn=fn: fn(order, list(r), b, list(f)), None),
            (name + ': good, W and C of 1', lambda fn=fn: fn(order, r, b, [pos(2, 1, 1, N) for N in Ns]), None),
            (name + ': good, a jet with K, full weight K of 1',
             lambda fn=fn: fn(order, [rng.standard_normal((2, 3, 4, N)) for N in Ns], b, [pos(2, 3, 1, N) for N in Ns]),
             None),
            (name + ': good, no jets', lambda fn=fn: fn((), [np.ones((3, N)) for N in Ns], pos(2), None), None),
            (name + ': a packed jet', lambda fn=fn: fn(order, packed, b, None), T, 'unpack_vectors'),
            (name + ': a packed full weight with a ragged jet', lambda fn=fn: fn(order, r, b, f_packed), T),
            (name + ': order an int', lambda fn=fn: fn(1, r, None, None), T),
            (name + ': order negative', lambda fn=fn: fn((-1,), r, None, None), V),
            (name + ': no mode', lambda fn=fn: fn(order, (), None, None), V),
            (name + ': a jet array that does not lead with F', lambda fn=fn: fn(order, [r[0][:1], r[1]], None, None), V),
            (name + ': block (n+1,) at d = n+1 (E3b)', lambda fn=fn: fn(order, r, np.array([1.0, 2.0]), None), V),
            (name + ': block a tuple', lambda fn=fn: fn(order, r, tuple(b), None), T),
            (name + ': full weight, another count', lambda fn=fn: fn(order, r, None, f[:1]), V),
            (name + ': full weight, another rank', lambda fn=fn: fn(order, r, None, [x[..., 0] for x in f]), V),
            (name + ': full weight, a jet axis of 1', lambda fn=fn: fn(order, r, None, [x[:1] for x in f]), V),
            (name + ': full weight, an edge of 1', lambda fn=fn: fn(order, r, None, [x[..., :1] for x in f]), V),
            (name + ': full weight, a middle axis neither', lambda fn=fn: fn(order, r, None,
                                                                          [pos(2, 2, 2, N) for N in Ns]), V),
        ]
    for name, fn in (('apply forward', jets.apply_jet_to_dual_jet), ('apply inverse', jets.apply_dual_jet_to_jet)):
        rows += [
            (name + ': good', lambda fn=fn: fn(order, np.ones(F + W), pos(*F), pos(2, 1)), None),
            (name + ': good, K of 1 in the full weight', lambda fn=fn: fn(order, np.ones(F + W + (2,)), None,
                                                                          pos(2, 3, 1)), None),
            (name + ': the jet a tuple', lambda fn=fn: fn(order, tuple(np.ones(F + W)), None, None), T),
            (name + ': block a tuple', lambda fn=fn: fn(order, np.ones(F + W), (1.0, 2.0), None), T),
            (name + ': full weight a list', lambda fn=fn: fn(order, np.ones(F + W), None, [np.ones(W)] * 2), T),
            (name + ': order an int', lambda fn=fn: fn(1, np.ones(F + W), None, None), T),
            (name + ': the jet with a wrong slot axis', lambda fn=fn: fn(order, np.ones((3,) + W), None, None), V),
            (name + ': block (d,)+F', lambda fn=fn: fn(order, np.ones(F + W), pos(2, 2), None), V),
            (name + ': full weight, a jet axis of 1', lambda fn=fn: fn(order, np.ones(F + W), None, np.ones((1,) + W)),
             V),
            (name + ': full weight, another rank', lambda fn=fn: fn(order, np.ones(F + W), None, np.ones(F)), V),
        ]
    # ---------------------------------------------------------------- the derivative functions
    DB, PP, PA = (jets.derivative_block_weight_to_taylor, jets.prepare_probe_derivative_data,
                  jets.prepare_apply_derivative_data)
    y = [rng.standard_normal((3,) + W + (N,)) for N in Ns]     # order (2,): F = (3,)
    rows += [
        ('dbw: good, (d,)+F', lambda: DB((2,), pos(2, 3)), None),
        ('dbw: good, F', lambda: DB((2,), pos(3)), None),
        ('dbw: good, no jets, a number table', lambda: DB((), pos(4)), None),
        ('dbw: a tuple', lambda: DB((2,), (1.0, 2.0, 3.0)), T),
        ('dbw: a list', lambda: DB((2,), [1.0, 2.0, 3.0]), T),
        ('dbw: rank m + 2', lambda: DB((2,), pos(2, 2, 3)), V),
        ('dbw: rank m - 1 (0-d at one variable)', lambda: DB((2,), np.asarray(1.0)), V),
        ('dbw: trailing axis not F (F + (1,), a weight of the type of z)', lambda: DB((3,), np.ones((4, 1))), V,
         'derivative_block_weight_to_taylor'),
        ('dbw: order an int', lambda: DB(2, pos(3)), T),
        ('prepare probe: good, lists', lambda: PP((2,), list(y), pos(2, 3), list(y)), None),
        ('prepare probe: y a packed array', lambda: PP((2,), np.ones((2, 3, 3, 5))), T, 'unpack_vectors'),
        ('prepare probe: validation a packed array', lambda: PP((2,), y, None, np.ones((2, 3, 3, 5))), T,
         'unpack_vectors'),
        ('prepare probe: y not leading with F', lambda: PP((2,), [x[:2] for x in y]), V),
        ('prepare probe: validation not leading with F', lambda: PP((2,), y, None, [x[:2] for x in y]), V),
        ('prepare probe: validation with another count', lambda: PP((2,), y, None, y[:1]), V),
        ('prepare probe: block F only', lambda: PP((2,), y, pos(3)), V),
        ('prepare probe: block (n+1,) at d = n+1 ... at (1,)',
         lambda: PP((1,), [x[:2] for x in y], np.array([1.0, 2.0])), V),
        ('prepare probe: block a tuple', lambda: PP((2,), y, tuple(pos(2, 3))), T),
        ('prepare probe: order an int', lambda: PP(2, y), T),
        ('prepare probe: order negative', lambda: PP((-1,), y), V),
        ('prepare apply: good', lambda: PA((2,), np.ones((3,) + W), pos(3), np.ones((3,) + W)), None),
        ('prepare apply: y a tuple', lambda: PA((2,), tuple(np.ones((3,) + W))), T),
        ('prepare apply: validation a list', lambda: PA((2,), np.ones((3,) + W), None, [np.ones(W)] * 3), T),
        ('prepare apply: block a tuple', lambda: PA((2,), np.ones((3,) + W), (1.0, 2.0, 3.0)), T),
        ('prepare apply: y not leading with F', lambda: PA((2,), np.ones((2,) + W)), V),
        ('prepare apply: validation not leading with F', lambda: PA((2,), np.ones((3,) + W), None, np.ones((2,) + W)),
         V),
        ('prepare apply: block (d,)+F', lambda: PA((2,), np.ones((3,) + W), pos(2, 3)), V),
        ('prepare apply: order an int', lambda: PA(2, np.ones((3,) + W)), T),
    ]
    for row in rows:
        expect(*row)
    print('refusal table: %d rows' % len(rows))


def check_data_rows():
    ww = [rng.standard_normal((7, N)) for N in (4, 5, 6)]
    line = jets.affine_jet(ww, [rng.standard_normal((7, N)) for N in (4, 5, 6)])     # order (2,): F = (3,), W = (7,)
    CD = jets.check_data
    V = ValueError
    rows = [
        ('check_data apply: exact', lambda: CD('apply', (2,), line, np.zeros((3, 7))), None),
        ('check_data apply: C of 1', lambda: CD('apply', (2,), line, np.zeros((3, 7, 1)), stack_shape=(2,)), None),
        ('check_data apply: C full', lambda: CD('apply', (2,), line, np.zeros((3, 7, 2)), stack_shape=(2,)), None),
        ('check_data apply: W of 1', lambda: CD('apply', (2,), line, np.zeros((3, 1))), V, 'the data y'),
        ('check_data apply: W of 1 [of the type of z]', lambda: CD('apply', (2,), line, np.zeros((3, 1))), V,
         'of the type of z'),
        ('check_data apply: W of 1 [the rule stated]', lambda: CD('apply', (2,), line, np.zeros((3, 1))), V,
         'each C axis may be 1'),
        ('check_data apply: a jet axis of 1', lambda: CD('apply', (2,), line, np.zeros((1, 7))), V),
        ('check_data apply: W and C of 1', lambda: CD('apply', (2,), line, np.zeros((3, 1, 1)), stack_shape=(2,)), V),
        ('check_data apply: a stacked y without its stack', lambda: CD('apply', (2,), line, np.zeros((3, 7, 2))), V),
        ('check_data probe: exact', lambda: CD('probe', (2,), line, [np.zeros((3, 7, N)) for N in (4, 5, 6)]), None),
        ('check_data probe: one C pattern of 1', lambda: CD('probe', (2,), line,
                                                            [np.zeros((3, 7, 1, N)) for N in (4, 5, 6)],
                                                            stack_shape=(2,)), None),
        ('check_data probe: modes with different C patterns',
         lambda: CD('probe', (2,), line, [np.zeros((3, 7, 1 if i else 2, N)) for i, N in enumerate((4, 5, 6))],
                    stack_shape=(2,)), V, 'np.broadcast_to'),
        ('check_data probe: an edge of 1', lambda: CD('probe', (2,), line, [np.zeros((3, 7, 1)) for _ in range(3)]),
         V, '(mode 0) has shape'),
        ('check_data probe: W of 1 in one mode', lambda: CD('probe', (2,), line,
                                                            [np.zeros((3, 1 if i == 2 else 7, N))
                                                             for i, N in enumerate((4, 5, 6))]), V, '(mode 2) has shape'),
        ('check_data probe: a jet axis of 1', lambda: CD('probe', (2,), line, [np.zeros((1, 7, N)) for N in (4, 5, 6)]),
         V),
        ('check_data probe: two arrays', lambda: CD('probe', (2,), line, [np.zeros((3, 7, N)) for N in (4, 5)]), V),
        ('check_data entries: W of 1', lambda: CD('entries', (), np.stack([rng.integers(0, 3, 5)] * 3), np.zeros(1)),
         V),
        ('check_data entries: exact', lambda: CD('entries', (), np.stack([rng.integers(0, 3, 5)] * 3), np.zeros(5)),
         None),
        ('check_weight unchanged in part 3: an edge of 1 passes',
         lambda: jets.check_weight('probe', (2,), line, np.ones((3, 1, 7, 1))), None),
        ('check_weight unchanged in part 3: a probe blocks_to_weight weight passes',
         lambda: jets.check_weight('probe', (2,), line, jets.blocks_to_weight('probe', (2,), pos(3, 3),
                                                                             [np.zeros((3, 7, N)) for N in (4, 5, 6)])),
         None),
    ]
    # a mode-leading probe y where every N_i is equal
    ww2 = [rng.standard_normal((7, 5)) for _ in range(3)]
    line2 = jets.affine_jet(ww2, [rng.standard_normal((7, 5)) for _ in range(3)])
    rows += [('check_data probe: a mode-leading array, every N_i equal',
              lambda: CD('probe', (2,), line2, np.zeros((3, 3, 7, 5))), None),
             ('check_data probe: a mode-leading array with an edge of 1',
              lambda: CD('probe', (2,), line2, np.zeros((3, 3, 7, 1))), V)]
    for row in rows:
        expect(*row)
    print('check_data table: %d rows' % len(rows))


DT = {'int64': np.int64, 'float32': np.float32, 'float64': np.float64}


def dtypes():
    mk = lambda t, s: None if t is None else ((rng.integers(1, 4, s) if t == 'int64' else pos(*s)).astype(DT[t]))
    same = lambda a, b: (np.asarray(a).dtype == np.asarray(b).dtype and np.asarray(a).shape == np.asarray(b).shape
                         and np.asarray(a).tobytes() == np.asarray(b).tobytes())
    F, W = (3,), (4,)
    n = 0
    for rt, bt, ft, gm in itertools.product(('int64', 'float32', 'float64'), (None, 'int64', 'float32', 'float64'),
                                            (None, 'int64', 'float32', 'float64'), (None, 'py', 'f64', 'f32')):
        gamma = {None: None, 'py': 2.5, 'f64': np.float64(2.5), 'f32': np.asarray(2.5, dtype=np.float32)}[gm]
        label = 'r %s block %s full %s gamma %s' % (rt, bt, ft, gm)
        # apply
        r, b, f = mk(rt, F + W), mk(bt, F), mk(ft, F + (1,))
        n += 1
        report('apply metric dtype/bits ' + label, same(jets.apply_data_metric((2,), r, b, f, gamma),
                                                         model(r, b, f, gamma, 1)))
        # entries: the block a 0-d array of its dtype
        re_, be, fe = mk(rt, W), (None if b is None else np.asarray(b[0])), mk(ft, W)
        report('entries metric dtype/bits ' + label, same(jets.entries_data_metric(re_, be, fe, gamma),
                                                           model(re_, be, fe, gamma, 0)))
        # probe ragged, modes of different precision (mode 0 as rt, mode 1 float32), and packed
        rp = [mk(rt, F + W + (5,)), mk('float32', F + W + (6,))]
        bp = mk(bt, (2,) + F)
        fp = None if ft is None else [mk(ft, F + (1, 5)), mk(ft, F + (1, 6))]
        got = jets.probe_data_metric((2,), rp, bp, fp, gamma)
        for i in range(2):
            report('probe metric mode %d dtype/bits %s' % (i, label),
                   same(got[i], model(rp[i], None if bp is None else bp[i], None if fp is None else fp[i], gamma, 1)))
        pk = mk(rt, (2,) + F + W + (6,))
        fk = mk(ft, (2,) + F + (1, 6))
        report('probe metric packed dtype/bits ' + label, same(jets.probe_data_metric((2,), pk, bp, fk, gamma),
                                                                model(pk, bp, fk, gamma, 2)))
        if gm is None:
            # the converters: forward = flip(model); the inverse casts the dual jet first, then / (b*b * f*f)
            dual = jets.apply_jet_to_dual_jet((2,), r, b, f)
            report('apply forward dtype/bits ' + label, same(dual, np.flip(model(r, b, f, None, 1), axis=0)))
            dualp = jets.probe_jet_to_dual_jet((2,), rp, bp, fp)
            for i in range(2):
                report('probe forward mode %d dtype/bits %s' % (i, label),
                       same(dualp[i], np.flip(model(rp[i], None if bp is None else bp[i],
                                                    None if fp is None else fp[i], None, 1), axis=0)))
            back = jets.apply_dual_jet_to_jet((2,), r, b, f)
            if b is None and f is None:
                report('apply inverse with no weight: the turn back alone (values) ' + label,
                       np.array_equal(np.asarray(back), np.flip(r, axis=0)))
            else:
                dt = rule_dtype(r, b, f)
                diag = model(np.ones((1, 1), dt), b, f, None, 1)
                with np.errstate(all='ignore'):
                    want = np.flip(np.asarray(r, dt), axis=0) / diag
                report('apply inverse dtype/bits ' + label, same(back, want),
                       '%s vs %s' % (np.asarray(back).dtype, want.dtype))
    print('dtype matrix: %d pairings' % n)
    # M8's signature: a float64 r with a float32 block weight is float32, every public metric
    r64, b32 = pos(3, 4), pos(3).astype(np.float32)
    report('M8 trap: apply metric, r float64, block float32 -> float32',
           jets.apply_data_metric((2,), r64, b32, None, None).dtype == np.float32)
    report('M8 trap: probe metric ragged -> float32',
           jets.probe_data_metric((2,), [pos(3, 4, 5)], b32[None], None, None)[0].dtype == np.float32)
    report('M8 trap: entries metric -> float32',
           jets.entries_data_metric(pos(4), np.float32(2.0), None, None).dtype == np.float32)
    report('M8 trap: the forward converter -> float32',
           jets.apply_jet_to_dual_jet((2,), r64, b32, None).dtype == np.float32)
    report('M8 trap: the inverse converter -> float32',
           jets.apply_dual_jet_to_jet((2,), r64, b32, None).dtype == np.float32)


def jax_rows():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        print('jax absent: skipped')
        return
    is_jax = lambda x: all(isinstance(a, jax.Array) for a in (x if isinstance(x, tuple) else (x,)) if a is not None)
    F, W, Ns = (3,), (4,), (5, 6)
    r = [rng.standard_normal(F + W + (N,)) for N in Ns]
    ra = rng.standard_normal(F + W)
    re_ = rng.standard_normal(W)
    b, ba = pos(2, 3), pos(3)
    f = [pos(3, 1, N) for N in Ns]
    jb, jba = jnp.asarray(b), jnp.asarray(ba)
    cases = [
        ('probe metric', lambda bb: jets.probe_data_metric((2,), r, bb, None, None), jb),
        ('probe metric packed', lambda bb: jets.probe_data_metric((2,), np.zeros((2, 3, 4, 6)), bb, None, None), jb),
        ('apply metric', lambda bb: jets.apply_data_metric((2,), ra, bb, None, None), jba),
        ('entries metric', lambda bb: jets.entries_data_metric(re_, bb, None, None), jnp.asarray(2.0)),
        ('probe forward', lambda bb: jets.probe_jet_to_dual_jet((2,), r, bb, None), jb),
        ('probe inverse', lambda bb: jets.probe_dual_jet_to_jet((2,), r, bb, None), jb),
        ('apply forward', lambda bb: jets.apply_jet_to_dual_jet((2,), ra, bb, None), jba),
        ('apply inverse', lambda bb: jets.apply_dual_jet_to_jet((2,), ra, bb, None), jba),
        ('derivative_block_weight_to_taylor', lambda bb: jets.derivative_block_weight_to_taylor((2,), bb), jb),
        ('prepare probe', lambda bb: jets.prepare_probe_derivative_data((2,), r, bb, r), jb),
        ('prepare apply', lambda bb: jets.prepare_apply_derivative_data((2,), ra, bb, ra), jba),
    ]
    for label, call, arg in cases:
        try:
            out = call(arg)
            outs = out if isinstance(out, tuple) else (out,)
            flat = [x for o in outs for x in (o if isinstance(o, tuple) else (o,))]
            report('jax %s: a jax block weight beside numpy data gives jax everywhere' % label, is_jax(tuple(flat)),
                   str([type(x).__name__ for x in flat]))
            report('jax %s: float32 (capped at jax\'s float)' % label,
                   all(x.dtype == np.float32 for x in flat if x is not None), str([x.dtype for x in flat if x is not None]))
        except Exception as e:                  # noqa: BLE001
            report('jax %s runs' % label, False, '%s: %s' % (type(e).__name__, str(e)[:200]))
        try:
            jitted = jax.jit(call)(arg)
            report('jax.jit %s runs with the block weight traced' % label, True)
            eager = call(np.asarray(arg))
            a = [x for o in (jitted if isinstance(jitted, tuple) else (jitted,))
                 for x in (o if isinstance(o, tuple) else (o,)) if x is not None]
            e_ = [x for o in (eager if isinstance(eager, tuple) else (eager,))
                  for x in (o if isinstance(o, tuple) else (o,)) if x is not None]
            report('jax.jit %s: the numbers' % label, all(np.allclose(np.asarray(p), np.asarray(q), rtol=1e-5)
                                                         for p, q in zip(a, e_)))
        except Exception as e:                  # noqa: BLE001
            report('jax.jit %s runs' % label, False, '%s: %s' % (type(e).__name__, str(e)[:200]))
    # a jax full weight (or y, validation) beside numpy data, and the data traced
    more = [
        ('probe metric, jax full weight', lambda: jets.probe_data_metric((2,), r, None, [jnp.asarray(x) for x in f],
                                                                         None)),
        ('probe metric, jax scale', lambda: jets.probe_data_metric((2,), r, None, None, jnp.asarray(2.0))),
        ('apply forward, jax full weight', lambda: jets.apply_jet_to_dual_jet((2,), ra, None, jnp.asarray(pos(3, 1)))),
        ('prepare probe, jax validation only', lambda: jets.prepare_probe_derivative_data(
            (2,), r, None, [jnp.asarray(x) for x in r])),
        ('prepare apply, jax y', lambda: jets.prepare_apply_derivative_data((2,), jnp.asarray(ra))),
    ]
    for label, call in more:
        try:
            out = call()
            flat = [x for o in (out if isinstance(out, tuple) else (out,))
                    for x in (o if isinstance(o, tuple) else (o,)) if x is not None]
            report('jax %s: jax out' % label, is_jax(tuple(flat)), str([type(x).__name__ for x in flat]))
        except Exception as e:                  # noqa: BLE001
            report('jax %s runs' % label, False, '%s: %s' % (type(e).__name__, str(e)[:200]))
    # the data traced under jit
    try:
        jax.jit(lambda rr: jets.probe_data_metric((2,), rr, jb, None, None))(tuple(jnp.asarray(x) for x in r))
        jax.jit(lambda yy: jets.prepare_probe_derivative_data((2,), yy))(tuple(jnp.asarray(x) for x in r))
        jax.jit(lambda yy: (jets.check_data('apply', (2,), [jnp.ones((3, 4, n)) for n in (2, 3)], yy), 0)[1])(
            jnp.ones((3, 4)))
        report('jax.jit with the data traced (metric, prepare, check_data)', True)
    except Exception as e:                      # noqa: BLE001
        report('jax.jit with the data traced', False, '%s: %s' % (type(e).__name__, str(e)[:200]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', help='refusals,check_data,dtypes,jax')
    ap.add_argument('-v', action='store_true')
    args = ap.parse_args()
    VERBOSE[0] = args.v
    only = set(args.only.split(',')) if args.only else {'refusals', 'check_data', 'dtypes', 'jax'}
    if 'refusals' in only:
        refusals()
    if 'check_data' in only:
        check_data_rows()
    if 'dtypes' in only:
        dtypes()
    if 'jax' in only:
        jax_rows()
    print('%d checks, %d failed' % (COUNT[0], len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
