"""PYTHONPATH=<a tree with backend/packing.py> python -B builder_attack.py

The K2 builder's own attack on k2/packing_draft.py (run on the scratch prototype, PYTHONPATH=proto)."""
import numpy as np
import jax
import jax.numpy as jnp
import t3toolbox.backend.packing as P
import t3toolbox.backend.jets as jets
import t3toolbox.backend.common as common

results = []


def run(label, fn, expect=None):
    """expect: None (pass), or an exception type; prints the type and message."""
    try:
        out = fn()
        got = None
        msg = repr(out)[:110] if out is not None else ''
    except Exception as e:  # noqa
        got = type(e)
        msg = str(e)[:160]
    ok = (got is expect) if expect is not None else (got is None)
    results.append(ok)
    print('%-4s %-58s %-12s %s' % ('ok' if ok else 'BAD', label, got.__name__ if got else '-', msg))


rng = np.random.default_rng(0)
shape = (4, 5, 6)
ww = [rng.standard_normal((7, N)) for N in shape]

print('--- pack_vectors')
run('d = 1', lambda: P.pack_vectors([np.ones((3, 4))]).shape)
run('W = ()', lambda: P.pack_vectors([np.ones(4), np.ones(5)]).shape)
run('a mode size of 0', lambda: P.pack_vectors([np.ones((3, 0)), np.ones((3, 5))]).shape)
run('all widths 0', lambda: P.pack_vectors([np.ones((3, 0)), np.ones((3, 0))]).shape)
run('empty W axis (0,)', lambda: P.pack_vectors([np.ones((0, 4)), np.ones((0, 5))]).shape)
run('N larger', lambda: P.pack_vectors(ww, N=9).shape)
run('N numpy int', lambda: P.pack_vectors(ww, N=np.int64(9)).shape)
run('N = 6.0', lambda: P.pack_vectors(ww, N=6.0), TypeError)
run('N = True', lambda: P.pack_vectors(ww, N=True), TypeError)
run('N jax 0-d', lambda: P.pack_vectors(ww, N=jnp.array(9)), TypeError)
run('N below a width', lambda: P.pack_vectors(ww, N=5), ValueError)
run('N negative', lambda: P.pack_vectors(ww, N=-1), ValueError)
run('len_P negative', lambda: P.pack_vectors(ww, len_P=-1), ValueError)
run('len_P bool', lambda: P.pack_vectors(ww, len_P=True), TypeError)
run('len_P too many', lambda: P.pack_vectors(ww, len_P=2), ValueError)
run('jet sizes by mode len_P=1', lambda: P.pack_vectors([np.ones((2, 3, 4)), np.ones((1, 3, 5))], len_P=1).shape)
run('jet sizes by mode len_P=2', lambda: P.pack_vectors([np.ones((2, 1, 3, 4)), np.ones((1, 3, 3, 5))], len_P=2).shape)
run('empty list', lambda: P.pack_vectors([]), ValueError)
run('an array', lambda: P.pack_vectors(np.ones((3, 4))), TypeError)
run('a generator', lambda: P.pack_vectors(w for w in ww), TypeError)
run('None', lambda: P.pack_vectors(None), TypeError)
run('a list member', lambda: P.pack_vectors([[1.0, 2.0], np.ones(2)]), TypeError)
run('a 0-d member', lambda: P.pack_vectors([np.ones(()), np.ones(())]), ValueError)
run('np scalar member (a 0-d array: no edge)', lambda: P.pack_vectors([np.float64(1.0)]), ValueError)
run('Python float member', lambda: P.pack_vectors([1.0, 2.0]), ValueError)
run('a dict member', lambda: P.pack_vectors([{}, np.ones(2)]), TypeError)
run('disagreeing lead', lambda: P.pack_vectors([np.ones((3, 4)), np.ones((2, 5))]), ValueError)
run('lead 1 vs 3 (no broadcast)', lambda: P.pack_vectors([np.ones((3, 4)), np.ones((1, 5))]), ValueError)
run('different rank', lambda: P.pack_vectors([np.ones((3, 4)), np.ones((5,))]), ValueError)
# new array, never a view
for label, vs in [('d=1 N=width', [np.arange(4.0)]), ('len_P=1 no fill', [np.ones((2, 4)), np.ones((2, 4))])]:
    out = P.pack_vectors(vs, len_P=1 if 'len_P' in label else 0)
    before = [v.copy() for v in vs]
    out[...] = -7
    run('new array: ' + label, lambda: None if all(np.array_equal(a, b) for a, b in zip(vs, before))
        else (_ for _ in ()).throw(AssertionError('input changed')))
# padding exactly +0, values exact, dtype promotion
vs = [rng.standard_normal((2, 3, 4)).astype(np.float32), rng.standard_normal((1, 3, 6))]
out = P.pack_vectors(vs, N=8, len_P=1)
ref = np.zeros((2, 2, 3, 8))
ref[0, :2, :, :4] = vs[0]
ref[1, :1, :, :6] = vs[1]
run('values by loops, float32 + float64 -> float64', lambda: None if (np.array_equal(out, ref) and out.dtype == np.float64
    and not np.signbit(out[ref == 0]).any()) else (_ for _ in ()).throw(AssertionError(out.dtype)))
# jax
jout = P.pack_vectors([jnp.ones((3, 4)), np.ones((3, 5))])
run('jax member in -> jax out', lambda: None if common.is_jax_ndarray(jout) else (_ for _ in ()).throw(AssertionError()))
run('under jit, N and len_P static', lambda: jax.jit(lambda a, b: P.pack_vectors([a, b], N=7, len_P=1))(
    jnp.ones((2, 3, 4)), jnp.ones((1, 3, 5))).shape)

print('--- unpack_vectors')
packed = P.pack_vectors(ww, N=8)
run('round trip', lambda: None if all(np.array_equal(a, b) for a, b in zip(P.unpack_vectors(packed, shape), ww)) else 1/0)
run('views on numpy', lambda: all(np.shares_memory(a, packed) for a in P.unpack_vectors(packed, shape)))
run('N_i = 0', lambda: [a.shape for a in P.unpack_vectors(packed, (0, 5, 8))])
run('size above N', lambda: P.unpack_vectors(packed, (4, 5, 9)), ValueError)
run('negative size', lambda: P.unpack_vectors(packed, (4, -1, 6)), ValueError)
run('too few sizes', lambda: P.unpack_vectors(packed, (4, 5)), ValueError)
run('sizes an array', lambda: P.unpack_vectors(packed, np.array(shape)), TypeError)
run('sizes float', lambda: P.unpack_vectors(packed, (4.0, 5, 6)), TypeError)
run('a tuple', lambda: P.unpack_vectors(tuple(ww), shape), TypeError)
run('1-d array', lambda: P.unpack_vectors(np.ones(3), (1, 1, 1)), ValueError)
run('0-d array', lambda: P.unpack_vectors(np.ones(()), ()), ValueError)
run('None', lambda: P.unpack_vectors(None, shape), TypeError)
run('under jit', lambda: [a.shape for a in jax.jit(lambda p: P.unpack_vectors(p, shape))(jnp.asarray(packed))])
run('jax eager -> jax', lambda: all(common.is_jax_ndarray(a) for a in P.unpack_vectors(jnp.asarray(packed), shape)))

print('--- pack_index / unpack_index')
idx = np.nonzero(np.ones((2, 3, 4)))
run('np.nonzero', lambda: P.pack_index(idx).shape)
run('list of ints, W = ()', lambda: P.pack_index([9, 4, 7]).tolist())
run('list of lists', lambda: P.pack_index([[1, 2], [3, 4], [5, 6]]).shape)
run('np int scalar members', lambda: P.pack_index([np.int64(1), np.int32(2)]).dtype)
run('jax members', lambda: P.pack_index([jnp.arange(3), jnp.arange(3)]).shape)
run('jax + int members', lambda: P.pack_index([jnp.arange(3), [0, 1, 2]]).dtype)
run('int32 + int64 numpy', lambda: P.pack_index([np.arange(3, dtype=np.int32), np.arange(3)]).dtype)
run('under jit', lambda: jax.jit(lambda a, b: P.pack_index([a, b]))(jnp.arange(3), jnp.arange(3)).shape)
run('an array', lambda: P.pack_index(np.zeros((3, 2), int)), TypeError)
run('empty', lambda: P.pack_index([]), ValueError)
run('(2,) and (1,)', lambda: P.pack_index([np.arange(2), np.arange(1)]), ValueError)
run('float member', lambda: P.pack_index([np.arange(2.0), np.arange(2)]), ValueError)
run('bool member', lambda: P.pack_index([np.array([True, False]), np.arange(2)]), ValueError)
run('Python bool member', lambda: P.pack_index([True, 1]), ValueError)
run('empty-list members', lambda: P.pack_index([[], []]), ValueError)
run('a string member (D1: TypeError?)', lambda: P.pack_index(['a', 1]), ValueError)
run('a None member (D1: TypeError?)', lambda: P.pack_index([None, 1]), ValueError)
run('a generator', lambda: P.pack_index(i for i in (1, 2)), TypeError)
run('d = 1 new array', lambda: (lambda a: (P.pack_index([a]).__setitem__(0, 99), a.tolist())[1])(np.arange(3)))
run('unpack_index', lambda: [i.tolist() for i in P.unpack_index(np.array([[0, 3], [1, 1]]))])
run('unpack_index bool', lambda: P.unpack_index(np.array([[True], [False]])), ValueError)
run('unpack_index 0-d', lambda: P.unpack_index(np.array(3)), ValueError)
run('unpack_index tuple', lambda: P.unpack_index(idx), TypeError)
run('unpack_index under jit', lambda: len(jax.jit(P.unpack_index)(jnp.zeros((3, 2), int))))

print('--- form_of')
run('NamedTuple', lambda: P.form_of(__import__('collections').namedtuple('T', 'a b')(np.ones(2), np.ones(3))))
run('range', lambda: P.form_of(range(3)), TypeError)
run('np.float64', lambda: P.form_of(np.float64(1.0)), TypeError)
run('tracer', lambda: jax.jit(lambda a: (P.form_of(a) == 'packed') * a)(jnp.ones(2)).tolist())

print('--- check_vectors / check_index')
run('good', lambda: P.check_vectors(ww, (), shape))
run('generator', lambda: P.check_vectors((w for w in ww), (), shape), TypeError)
run('None', lambda: P.check_vectors(None, (), shape), TypeError)
run('packed', lambda: P.check_vectors(P.pack_vectors(ww), (), shape), TypeError)
run('shape array', lambda: P.check_vectors(ww, (), np.array(shape)), TypeError)
run('order list', lambda: P.check_vectors(ww, [1], shape), TypeError)
run('a jet axis of 0', lambda: P.check_vectors([np.ones((0, 7, N)) for N in shape], (1,), shape), ValueError)
run('under jit, good', lambda: jax.jit(lambda *a: (P.check_vectors(list(a), (), shape), a[0])[1])(*ww).shape)
run('check_index good', lambda: P.check_index(idx, (2, 3, 4)))
run('check_index None', lambda: P.check_index(None, (2, 3, 4)), TypeError)
run('check_index list of lists', lambda: P.check_index([[1], [2], [3]], (2, 3, 4)))

print('--- the data checkers')
run('probe good', lambda: P.check_probe_data([np.zeros((7, N)) for N in shape], ww, ()))
run('probe y generator', lambda: P.check_probe_data((np.zeros((7, N)) for N in shape), ww, ()), TypeError)
run('probe y None', lambda: P.check_probe_data(None, ww, ()), TypeError)
run('apply y tuple', lambda: P.check_apply_data((np.zeros(7),), ww, ()), TypeError)
run('apply packed sample', lambda: P.check_apply_data(np.zeros(7), P.pack_vectors(ww), ()), TypeError)
run('entries packed index', lambda: P.check_entries_data(np.zeros(24), np.stack(idx)), TypeError)
run('entries index of ints', lambda: P.check_entries_data(np.zeros(()), [1, 2, 3]))
run('entries index lists', lambda: P.check_entries_data(np.zeros(2), [[1, 0], [2, 0], [3, 0]]))
run('stack_shape list', lambda: P.check_apply_data(np.zeros((7, 2)), ww, (), [2]))
run('stack_shape 2', lambda: P.check_apply_data(np.zeros((7, 2)), ww, (), 2), TypeError)
run('probe sample empty', lambda: P.check_probe_data([], [], ()), ValueError)
run('probe d differs', lambda: P.check_probe_data([np.zeros((7, 4))], ww, ()), ValueError)
run('full weight W of 1', lambda: P.check_probe_full_weight([np.ones((1, N)) for N in shape], ww, ()))
run('y W of 1', lambda: P.check_probe_data([np.ones((1, N)) for N in shape], ww, ()), ValueError)
run('y C of 1', lambda: P.check_probe_data([np.ones((7, 1, N)) for N in shape], ww, (), (3,)))
run('y pattern differs', lambda: P.check_probe_data([np.ones((7, 1, 4)), np.ones((7, 3, 5)), np.ones((7, 1, 6))],
                                                   ww, (), (3,)), ValueError)
run('apply y jax under jit', lambda: jax.jit(lambda y, *a: (P.check_apply_data(y, list(a), ()), y)[1])(
    jnp.zeros(7), *ww).shape)
run('probe y under jit, bad', lambda: jax.jit(lambda *a: (P.check_probe_data(list(a[:3]), list(a[3:]), ()), a[0])[1])(
    *[jnp.zeros((6, N)) for N in shape], *ww), ValueError)

print('--- RaggedOrPacked, affine_jet, xcat')
run('xcat([a], [])', lambda: type(common.xcat([1], [])).__name__)
run('xcat([], [a])', lambda: type(common.xcat([], [1])).__name__)
run('affine_jet m=0 list', lambda: type(jets.affine_jet(list(ww))).__name__)
run('affine_jet m=0 array', lambda: type(jets.affine_jet(np.ones((2, 3)))).__name__)
run('affine_jet array beside list', lambda: jets.affine_jet(ww, np.ones((3, 7, 6))), TypeError)
run('affine_jet list beside array', lambda: jets.affine_jet(np.ones((3, 7, 6)), ww), TypeError)
run('xcat array + tuple', lambda: common.xcat(np.ones(2), (1,)), TypeError)


print('--- R2-1: numbers are 0-d arrays; objects with their own .shape are not')
import t3toolbox as t3


class Shaped:
    def __init__(self, a, shape):
        self.a, self.shape = a, shape


x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
z_entries = x.entries(np.array([1, 2, 3]))
z_apply = x.apply([np.ones(N) for N in shape])
run('the library z of entries at W = () is a %s' % type(z_entries).__name__, lambda: None)
run('check_entries_data(its own z)', lambda: P.check_entries_data(z_entries, (1, 2, 3)))
run('check_apply_data(its own z)', lambda: P.check_apply_data(z_apply, [np.ones(N) for N in shape], ()))
run('check_probe_data(its own z, W = ())', lambda: P.check_probe_data(list(x.probe([np.ones(N) for N in shape])),
                                                                     [np.ones(N) for N in shape], ()))
run('a Python float full weight, entries', lambda: P.check_entries_full_weight(2.0, (1, 2, 3)))
run('a numpy float full weight, apply', lambda: P.check_apply_full_weight(np.float32(2.0), [np.ones(N) for N in shape], ()))
run('a number apply y where W = (7,)', lambda: P.check_apply_data(1.0, ww, ()), ValueError)
run('a number as a probe mode', lambda: P.check_probe_data([1.0, np.zeros((7, 5)), np.zeros((7, 6))], ww, ()), ValueError)
run('a Python float input-jet member', lambda: P.check_vectors([1.0, ww[1], ww[2]], (), shape), ValueError)
run('Shaped apply y', lambda: P.check_apply_data(Shaped(np.zeros(3), (7,)), ww, ()), TypeError)
run('Shaped probe y', lambda: P.check_probe_data([Shaped(0, (7, N)) for N in shape], ww, ()), TypeError)
run('Shaped vectors', lambda: P.check_vectors([Shaped(0, (7, N)) for N in shape], (), shape), TypeError)
run('Shaped full weight entries', lambda: P.check_entries_full_weight(Shaped(0, ()), (1, 2, 3)), TypeError)
run('Shaped pack_vectors', lambda: P.pack_vectors([Shaped(0, (7, N)) for N in shape]), TypeError)
run('np.str_ y: not a number (F4)', lambda: P.check_entries_data(np.str_('a'), (1, 2, 3)), TypeError)
run('np.bool_ full weight: a number', lambda: P.check_entries_full_weight(np.bool_(True), (1, 2, 3)))
run('np.complex128 y: a number', lambda: P.check_entries_data(np.complex128(1j), (1, 2, 3)))

print('--- B1: neither form, to every public function that takes a per-mode object; no message names form_of')
neither = [None, (w for w in ww), 3.0, {'a': 1}, range(3)]
calls = {
    'pack_vectors': lambda v: P.pack_vectors(v),
    'unpack_vectors': lambda v: P.unpack_vectors(v, shape),
    'pack_index': lambda v: P.pack_index(v),
    'unpack_index': lambda v: P.unpack_index(v),
    'check_vectors': lambda v: P.check_vectors(v, (), shape),
    'check_index': lambda v: P.check_index(v, shape),
    'check_probe_data y': lambda v: P.check_probe_data(v, ww, ()),
    'check_probe_data sample': lambda v: P.check_probe_data([np.zeros((7, N)) for N in shape], v, ()),
    'check_apply_data sample': lambda v: P.check_apply_data(np.zeros(7), v, ()),
    'check_entries_data index': lambda v: P.check_entries_data(np.zeros(24), v),
    'check_probe_full_weight': lambda v: P.check_probe_full_weight(v, ww, ()),
    'check_apply_full_weight sample': lambda v: P.check_apply_full_weight(np.ones(1), v, ()),
    'check_entries_full_weight index': lambda v: P.check_entries_full_weight(np.ones(1), v),
}
for name, call in calls.items():
    for v in neither:
        if name.startswith('unpack') and isinstance(v, float):
            continue
        try:
            call(v)
            got = None
        except Exception as e:  # noqa
            got = e
        ok = isinstance(got, TypeError) and not str(got).startswith('form_of') and 'form_of' not in str(got)
        results.append(ok)
        if not ok:
            print('BAD  %s(%s): %r' % (name, type(v).__name__, got))
print('     (%d neither-form calls checked)' % (len(calls) * len(neither) - 2))
run('message: pack_vectors(None)', lambda: P.pack_vectors(None), TypeError)
run('message: check_entries_data packed index', lambda: P.check_entries_data(np.zeros(24), np.stack(idx)), TypeError)
run('message: check_apply_data packed sample', lambda: P.check_apply_data(np.zeros(7), P.pack_vectors(ww), ()), TypeError)
run('form_of itself keeps its TypeError', lambda: P.form_of(None), TypeError)

print('--- B2, B3')
run('check_vectors no mode', lambda: P.check_vectors([], (), ()), ValueError)
run('check_index no mode', lambda: P.check_index([], ()), ValueError)
run('mode_sizes entry message', lambda: P.unpack_vectors(packed, (4.0, 5, 6)), TypeError)

print('--- R2-2: affine_jet members')
run('a direction of lists', lambda: jets.affine_jet(ww, [w.tolist() for w in ww]), TypeError)
run('ww of lists', lambda: jets.affine_jet([w.tolist() for w in ww], ww), TypeError)
run('numbers as 0-d members', lambda: [a.shape for a in jets.affine_jet([1.0, np.float64(2.0)], [3.0, 4.0])])
run('a number beside an array', lambda: jets.affine_jet([1.0, ww[1]], [ww[0], ww[1]]), ValueError)

print('--- F2, F3, F5 (the second reviewer)')
nums = [1.0, 2.0, 3.0]
run('probe y against a sample of numbers', lambda: P.check_probe_data([np.zeros(1)] * 3, nums, ()), ValueError)
run('probe full weight against a sample of numbers', lambda: P.check_probe_full_weight([np.zeros(1)] * 3, nums, ()),
    ValueError)
run('apply y against a sample of Shaped', lambda: P.check_apply_data(np.zeros(7), [Shaped(0, (7, N)) for N in shape], ()),
    TypeError)
run('apply y against a sample whose W disagree', lambda: P.check_apply_data(np.zeros(7), [ww[0], np.zeros((3, 5)), ww[2]],
                                                                            ()), ValueError)
run('entries y against an index of floats', lambda: P.check_entries_data(np.zeros(2), [np.zeros(2)] * 3), ValueError)
run('pack_index of an uneven nested list', lambda: P.pack_index([[[1, 2], [3]], [[1, 2], [3, 4]]]), ValueError)
run('unpack_vectors of no mode', lambda: P.unpack_vectors(np.zeros((0, 4)), ()), ValueError)
run('unpack_index of no mode', lambda: P.unpack_index(np.zeros((0, 2), int)), ValueError)

print('\n%d of %d as expected' % (sum(results), len(results)))
