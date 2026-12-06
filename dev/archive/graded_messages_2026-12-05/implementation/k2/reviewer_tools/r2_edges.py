#!/usr/bin/env python3
"""K2, second reviewer: packing's contract at the edges, by index loops of my own, and every refusal with its type
and its message (written before the build, from the plan §1.1, §3.1, the note §2.1 and rulings 85, 88, 89).

    PYTHONPATH=<tree> python -B r2_edges.py [--messages FILE] [--verbose]

Parts (each line `ok` or `FAIL`; exit 1 on a FAIL):
  pack      pack_vectors against an np.ndindex walk (no numpy broadcasting in the oracle): d = 1, 3; W = (), (0,),
            (2, 3); a width of 0, all widths 0; len_P 0, 1, 2 with jet sizes that differ by mode; N None, max, larger;
            float32 beside float64, int, bool, complex; values and dtype exact, every padded slot +0 (sign bit), a new
            array (no shared memory; writing into it leaves the inputs); unpack(pack(v)) == v (len_P = 0), zero-extended
            on the jet axes (len_P > 0); unpack gives views on numpy (documented)
  index     pack_index against the loop; ints, lists, np.nonzero, int32 with int64; a new array; unpack_index inverts
  jax       jax members, mixed numpy/jax members (jax out); under jax.jit with traced members; the checkers on tracers
  numbers   R2-1: the library's own apply/entries z at W = () (a numpy scalar) passes check_*_data; a Python float and
            a numpy scalar full weight pass at W = (); a number member of input jets is a ValueError (no axes); an
            object whose .shape is not its array's is a TypeError everywhere one array is due
  refusals  a table: (call, expected type); every message printed to --messages for reading, and checked not to name
            a function the caller did not call (`form_of:` through another function) and not to be an internal error
  neither   every object that is neither form (generator, None, int, float, numpy scalar, str, dict, range, set, an
            object with .shape, an object with .array and .mode_sizes) to every per-mode argument of every public
            function: a TypeError, its message free of `form_of`
"""
import io
import numbers
import sys
import traceback

import numpy as np

VERBOSE = '--verbose' in sys.argv
MSGFILE = sys.argv[sys.argv.index('--messages') + 1] if '--messages' in sys.argv else None

import t3toolbox.backend.packing as packing

fails, n_ok = [], [0]
messages = io.StringIO()


def check(label, cond, detail=''):
    if cond:
        n_ok[0] += 1
        if VERBOSE:
            print('ok   ', label)
    else:
        fails.append(label + ((': ' + detail) if detail else ''))
        print('FAIL ', label, detail)


def raises(label, fn, exc_type, caller=None, must_contain=()):
    '''fn() raises exactly exc_type (not a subclass of something else); the message recorded; it must not name
    `form_of:` unless caller == 'form_of'; it must contain each string of must_contain.'''
    try:
        fn()
    except Exception as e:                          # noqa: BLE001 -- the type is the thing checked
        msg = str(e)
        messages.write('%-70s %s: %s\n' % (label, type(e).__name__, msg))
        check(label + ' -> ' + exc_type.__name__, type(e) is exc_type,
              'got %s: %s' % (type(e).__name__, msg[:160]))
        if caller != 'form_of':
            check(label + ' (message does not name form_of)', 'form_of:' not in msg, msg[:160])
        for s in must_contain:
            check(label + ' (message contains %r)' % s, s in msg, msg[:160])
        return
    messages.write('%-70s PASSED (no exception)\n' % label)
    check(label + ' -> ' + exc_type.__name__, False, 'no exception')


def passes(label, fn):
    try:
        fn()
        check(label + ' passes', True)
    except Exception as e:                          # noqa: BLE001
        check(label + ' passes', False, '%s: %s' % (type(e).__name__, str(e)[:160]))


# ---------------------------------------------------------------------------------------------------- the oracles

def loop_pack(vectors, N, len_P):
    '''My packer: np.ndindex over every member, every slot written explicitly; returns (packed, written mask).'''
    arrays = [np.asarray(v) for v in vectors]
    d = len(arrays)
    F_in = tuple(max(a.shape[j] for a in arrays) for j in range(len_P))
    lead = arrays[0].shape[len_P:-1]
    if N is None:
        N = max(a.shape[-1] for a in arrays)
    dtype = np.result_type(*arrays)
    out = np.zeros((d,) + F_in + lead + (N,), dtype=dtype)
    written = np.zeros(out.shape, dtype=bool)
    for i, a in enumerate(arrays):
        for idx in np.ndindex(*a.shape):
            out[(i,) + idx] = a[idx]
            written[(i,) + idx] = True
    return out, written


def zero_padding(packed, written):
    pad = np.asarray(packed)[~written]
    if pad.dtype.kind in 'fc':
        return bool(np.all(pad == 0) and not np.any(np.signbit(pad.real)) and
                    (pad.dtype.kind != 'c' or not np.any(np.signbit(pad.imag))))
    return bool(np.all(pad == 0))


def bitwise(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in 'fc':
        return bool(np.array_equal(a.view(np.uint8), b.view(np.uint8)))
    return bool(np.array_equal(a, b))


rng = np.random.default_rng(0)


def member(shape, dtype):
    if np.dtype(dtype).kind == 'b':
        return rng.random(shape) > 0.5
    if np.dtype(dtype).kind in 'iu':
        return rng.integers(-5, 5, size=shape).astype(dtype)
    if np.dtype(dtype).kind == 'c':
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    return (rng.standard_normal(shape) + 0.5).astype(dtype)   # no exact zeros among the values


# ---------------------------------------------------------------------------------------------------- pack

def part_pack():
    jet_sizes = {0: [(), (), ()], 1: [(2,), (1,), (3,)], 2: [(2, 1), (1, 3), (2, 2)]}
    for d in (1, 3):
        for widths in ((4, 5, 6), (0, 3, 2), (0, 0, 0)):
            widths = widths[:d]
            for lead in ((), (0,), (2, 3)):
                for len_P in (0, 1, 2):
                    for N in (None, max(widths), max(widths) + 3):
                        for dtypes in (('float64',) * 3, ('float32', 'float64', 'float32'), ('int64',) * 3,
                                       ('bool',) * 3, ('complex128', 'float32', 'float64')):
                            vs = [member(jet_sizes[len_P][i] + lead + (widths[i],), dtypes[i]) for i in range(d)]
                            before = [v.copy() for v in vs]
                            label = 'pack d=%d widths=%s lead=%s len_P=%d N=%s %s' % (d, widths, lead, len_P, N,
                                                                                       dtypes[:d])
                            try:
                                got = packing.pack_vectors(vs, N=N, len_P=len_P)
                            except Exception as e:      # noqa: BLE001
                                check(label, False, '%s: %s' % (type(e).__name__, e))
                                continue
                            want, written = loop_pack(vs, N, len_P)
                            ok = bitwise(got, want) and zero_padding(got, written)
                            ok = ok and not any(np.shares_memory(got, v) for v in vs)
                            got[...] = 7 if got.dtype.kind != 'b' else True
                            ok = ok and all(bitwise(v, b) for v, b in zip(vs, before))
                            check(label, ok)
                            # unpack(pack(v))
                            packed = packing.pack_vectors(vs, N=N, len_P=len_P)
                            back = packing.unpack_vectors(packed, tuple(widths))
                            if len_P == 0:
                                ok = all(bitwise(b, v.astype(packed.dtype)) for b, v in zip(back, vs))
                            else:
                                ok = True
                                for b, v in zip(back, vs):
                                    ext, _ = loop_pack([v], None, 0)            # v itself
                                    sl = tuple(slice(0, s) for s in v.shape[:len_P])
                                    rest = np.ones(b.shape, bool)
                                    rest[sl] = False
                                    ok = ok and bitwise(b[sl], v.astype(packed.dtype)) and bool(np.all(b[rest] == 0))
                                    ok = ok and b.shape[:len_P] == packed.shape[1:1 + len_P]
                            ok = ok and all(np.shares_memory(b, packed) for b in back if b.size)
                            check(label + ' unpack(pack)', ok)
    # list and tuple in, the same out; a NamedTuple is ragged
    vs = [member((2, n), 'float64') for n in (3, 4)]
    check('pack: list and tuple give the same', bitwise(packing.pack_vectors(vs), packing.pack_vectors(tuple(vs))))
    # N given as a numpy integer
    check('pack: N a numpy int64', packing.pack_vectors(vs, N=np.int64(6)).shape == (2, 2, 6))


# ---------------------------------------------------------------------------------------------------- index

def part_index():
    W = (2, 3)
    idx = tuple(rng.integers(0, n, size=W) for n in (4, 5, 6))
    for members, label in ((idx, 'tuple of int64 arrays'), (list(idx), 'list'),
                           (tuple(m.astype(np.int32) for m in idx), 'int32'),
                           ((idx[0].astype(np.int32), idx[1], idx[2]), 'int32 with int64'),
                           ([m.tolist() for m in idx], 'lists of lists'),
                           (np.nonzero(np.ones((2, 3, 4))), 'np.nonzero')):
        got = packing.pack_index(members)
        want = np.zeros((len(members),) + np.shape(members[0]), dtype=np.result_type(*[np.asarray(m) for m in members]))
        for i, m in enumerate(members):
            m = np.asarray(m)
            for j in np.ndindex(*m.shape):
                want[(i,) + j] = m[j]
        ok = bitwise(got, want) and not any(np.shares_memory(got, m) for m in members if isinstance(m, np.ndarray))
        back = packing.unpack_index(got)
        ok = ok and len(back) == len(members) and all(bitwise(b, want[i]) for i, b in enumerate(back))
        ok = ok and all(np.shares_memory(b, got) for b in back if b.size)
        check('index: ' + label, ok)
    got = packing.pack_index([9, 4, 7])
    check('index: ints, W = ()', got.shape == (3,) and got.dtype.kind == 'i' and got.tolist() == [9, 4, 7])
    got = packing.pack_index((np.array([1]),))
    check('index: d = 1', got.shape == (1, 1))


# ---------------------------------------------------------------------------------------------------- jax

def part_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        print('jax absent: part jax skipped')
        return
    vs = [member((2, 3, n), 'float32') for n in (4, 5, 6)]
    jet = [member(s + (3, n), 'float32') for s, n in (((2,), 4), ((1,), 5), ((3,), 6))]
    for label, members in (('jax members', [jnp.asarray(v) for v in vs]),
                           ('mixed numpy/jax', [vs[0], jnp.asarray(vs[1]), vs[2]])):
        got = packing.pack_vectors(members, N=8)
        want, written = loop_pack(vs, 8, 0)
        check('jax: pack ' + label, isinstance(got, jax.Array) and bitwise(np.asarray(got), want)
              and zero_padding(np.asarray(got), written))
        back = packing.unpack_vectors(got, (4, 5, 6))
        check('jax: unpack ' + label, all(isinstance(b, jax.Array) for b in back)
              and all(bitwise(np.asarray(b), v) for b, v in zip(back, vs)))
    f = jax.jit(lambda *m: packing.pack_vectors(list(m), N=7, len_P=1))
    got = f(*[jnp.asarray(v) for v in jet])
    want, written = loop_pack(jet, 7, 1)
    check('jax: pack under jit, len_P=1', bitwise(np.asarray(got), want) and zero_padding(np.asarray(got), written))
    g = jax.jit(lambda p: packing.unpack_vectors(p, (4, 5, 6)))
    back = g(jnp.asarray(want))
    check('jax: unpack under jit', [b.shape for b in back] == [(3, 3, 4), (3, 3, 5), (3, 3, 6)])
    h = jax.jit(lambda *m: packing.pack_index(list(m)))
    idx = [jnp.asarray(rng.integers(0, n, size=(5,))) for n in (4, 5, 6)]
    check('jax: pack_index under jit', np.array_equal(np.asarray(h(*idx)), np.stack([np.asarray(i) for i in idx])))
    check('jax: unpack_index under jit', len(jax.jit(packing.unpack_index)(jnp.stack(idx))) == 3)

    def traced_checks(*m):
        packing.check_vectors(list(m), (), (4, 5, 6))
        packing.check_probe_data(list(m), list(m), ())
        packing.check_probe_full_weight([a[:1] for a in m], list(m), ())
        try:
            packing.check_vectors(list(m), (), (4, 5, 7))
        except ValueError:
            pass
        else:
            raise AssertionError('a wrong width passed under jit')
        return m[0]
    try:
        jax.jit(traced_checks)(*[jnp.asarray(v[0]) for v in vs])
        check('jax: the checkers on tracers', True)
    except Exception as e:                          # noqa: BLE001
        check('jax: the checkers on tracers', False, '%s: %s' % (type(e).__name__, e))
    # a traced apply y at W = () (a 0-d tracer)
    try:
        jax.jit(lambda y: (packing.check_apply_data(y, [jnp.ones(n) for n in (4, 5, 6)], ()), y)[1])(jnp.float32(1))
        check('jax: a 0-d traced apply y at W = ()', True)
    except Exception as e:                          # noqa: BLE001
        check('jax: a 0-d traced apply y at W = ()', False, '%s: %s' % (type(e).__name__, e))


# ---------------------------------------------------------------------------------------------------- numbers

class FakeShape:
    shape = (7,)


class FakeShape0:
    shape = ()


class FakePacked:
    def __init__(self):
        self.array = np.zeros((3, 7, 6))
        self.mode_sizes = (4, 5, 6)


def part_numbers():
    import t3toolbox as t3
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    ww1 = [np.random.randn(n) for n in x.shape]                         # W = ()
    z_apply = x.apply(ww1)
    z_entries = x.entries(np.array([1, 2, 3]))
    messages.write('library z at W = (): apply %s, entries %s\n' % (type(z_apply).__name__, type(z_entries).__name__))
    passes('numbers: the library apply z at W = () (%s)' % type(z_apply).__name__,
           lambda: packing.check_apply_data(z_apply, ww1, ()))
    passes('numbers: the library entries z at W = () (%s)' % type(z_entries).__name__,
           lambda: packing.check_entries_data(z_entries, (1, 2, 3), ()))
    passes('numbers: a Python float apply full weight at W = ()', lambda: packing.check_apply_full_weight(2.0, ww1, ()))
    passes('numbers: a numpy float32 entries full weight', lambda: packing.check_entries_full_weight(
        np.float32(2.0), (1, 2, 3), ()))
    passes('numbers: a Python int entries y', lambda: packing.check_entries_data(3, (1, 2, 3), ()))
    raises('numbers: a Python float apply y at W = (7,)', lambda: packing.check_apply_data(
        2.0, [np.ones((7, n)) for n in x.shape], ()), ValueError)
    raises('numbers: a Python float input-jet member', lambda: packing.check_vectors(
        [1.0] + ww1[1:], (), x.shape), ValueError)
    raises('numbers: a numpy scalar probe mode', lambda: packing.check_probe_data(
        [np.float64(1.0)] + ww1[1:], ww1, ()), ValueError)
    raises('numbers: pack_vectors of numpy scalars', lambda: packing.pack_vectors([np.float64(1.0)] * 3), ValueError)
    for fake, label in ((FakeShape(), '.shape (7,)'), (FakeShape0(), '.shape ()')):
        ww7 = [np.ones((7, n)) for n in x.shape]
        raises('fake %s as apply y' % label, lambda: packing.check_apply_data(fake, ww7, ()), TypeError)
        raises('fake %s as apply full weight' % label, lambda: packing.check_apply_full_weight(fake, ww7, ()),
               TypeError)
        raises('fake %s as entries y' % label, lambda: packing.check_entries_data(fake, ([1] * 7, [2] * 7, [3] * 7)),
               TypeError)
        raises('fake %s as a probe mode' % label, lambda: packing.check_probe_data([fake] + ww7[1:], ww7, ()),
               TypeError)
        raises('fake %s as an input-jet member' % label, lambda: packing.check_vectors([fake] + ww7[1:], (), x.shape),
               TypeError)
        raises('fake %s as a pack_vectors member' % label, lambda: packing.pack_vectors([fake] + ww7[1:]), TypeError)
    # an object of the right look but no number: a numpy string scalar is an np.generic
    try:
        packing.check_apply_data(np.str_('a'), ww1, ())
        messages.write('np.str_ as apply y at W = (): PASSED (a numpy string scalar is accepted as data)\n')
    except Exception as e:                          # noqa: BLE001
        messages.write('np.str_ as apply y at W = (): %s: %s\n' % (type(e).__name__, e))


# ---------------------------------------------------------------------------------------------------- refusals

def part_refusals():
    shape = (4, 5, 6)
    ww = [np.ones((7, n)) for n in shape]
    y = [np.ones((7, n)) for n in shape]
    P = packing.pack_vectors(ww)
    rows = [
        ('pack_vectors: an array', lambda: packing.pack_vectors(P), TypeError),
        ('pack_vectors: empty list', lambda: packing.pack_vectors([]), ValueError),
        ('pack_vectors: N below a width', lambda: packing.pack_vectors(ww, N=5), ValueError),
        ('pack_vectors: N negative', lambda: packing.pack_vectors(ww, N=-1), ValueError),
        ('pack_vectors: N a float', lambda: packing.pack_vectors(ww, N=6.0), TypeError),
        ('pack_vectors: N True', lambda: packing.pack_vectors(ww, N=True), TypeError),
        ('pack_vectors: len_P -1', lambda: packing.pack_vectors(ww, len_P=-1), ValueError),
        ('pack_vectors: len_P 1.0', lambda: packing.pack_vectors(ww, len_P=1.0), TypeError),
        ('pack_vectors: len_P = ndim', lambda: packing.pack_vectors(ww, len_P=2), ValueError),
        ('pack_vectors: lead disagrees', lambda: packing.pack_vectors([ww[0], np.ones((6, 5)), ww[2]]), ValueError),
        ('pack_vectors: lead (1,) vs (7,) (no broadcast)', lambda: packing.pack_vectors(
            [ww[0], np.ones((1, 5)), ww[2]]), ValueError),
        ('pack_vectors: a list member', lambda: packing.pack_vectors([ww[0].tolist(), ww[1], ww[2]]), TypeError),
        ('unpack_vectors: a tuple', lambda: packing.unpack_vectors(tuple(ww), shape), TypeError),
        ('unpack_vectors: a 1-d array', lambda: packing.unpack_vectors(np.zeros(3), shape), ValueError),
        ('unpack_vectors: a 0-d array', lambda: packing.unpack_vectors(np.zeros(()), shape), ValueError),
        ('unpack_vectors: too few sizes', lambda: packing.unpack_vectors(P, (4, 5)), ValueError),
        ('unpack_vectors: too many sizes', lambda: packing.unpack_vectors(P, (4, 5, 6, 6)), ValueError),
        ('unpack_vectors: a size above N', lambda: packing.unpack_vectors(P, (4, 5, 7)), ValueError),
        ('unpack_vectors: a negative size', lambda: packing.unpack_vectors(P, (4, -1, 6)), ValueError),
        ('unpack_vectors: a float size', lambda: packing.unpack_vectors(P, (4, 5.0, 6)), TypeError),
        ('unpack_vectors: sizes an array', lambda: packing.unpack_vectors(P, np.array(shape)), TypeError),
        ('pack_index: an array', lambda: packing.pack_index(np.zeros((3, 2), int)), TypeError),
        ('pack_index: empty', lambda: packing.pack_index(()), ValueError),
        ('pack_index: a float member', lambda: packing.pack_index([np.ones(2), np.ones(2, int), np.ones(2, int)]),
         ValueError),
        ('pack_index: a bool member', lambda: packing.pack_index([np.ones(2, bool)] * 3), ValueError),
        ('pack_index: (2,) and (1,) (no broadcast)', lambda: packing.pack_index(
            [np.ones(2, int), np.ones(1, int), np.ones(2, int)]), ValueError),
        ('pack_index: ranks 1 and 2', lambda: packing.pack_index([np.ones(2, int), np.ones((1, 2), int)]),
         ValueError),
        ('pack_index: a ragged nested list', lambda: packing.pack_index([[1, [2, 3]], [1, 2]]), ValueError),
        ('unpack_index: a tuple', lambda: packing.unpack_index((1, 2, 3)), TypeError),
        ('unpack_index: a 0-d array', lambda: packing.unpack_index(np.array(3)), ValueError),
        ('unpack_index: a float array', lambda: packing.unpack_index(np.ones((3, 2))), ValueError),
        ('check_vectors: packed', lambda: packing.check_vectors(P, (), shape), TypeError),
        ('check_vectors: d = 0', lambda: packing.check_vectors([], (), ()), ValueError),
        ('check_vectors: count', lambda: packing.check_vectors(ww[:2], (), shape), ValueError),
        ('check_vectors: a width', lambda: packing.check_vectors(ww, (), (4, 5, 7)), ValueError),
        ('check_vectors: shape an array', lambda: packing.check_vectors(ww, (), np.array(shape)), TypeError),
        ('check_vectors: shape with a float', lambda: packing.check_vectors(ww, (), (4, 5, 6.0)), TypeError),
        ('check_vectors: order a list', lambda: packing.check_vectors(ww, [1], shape), TypeError),
        ('check_vectors: order negative', lambda: packing.check_vectors(ww, (-1,), shape), ValueError),
        ('check_vectors: jet axis of 0 slots', lambda: packing.check_vectors(
            [np.ones((0, 7, n)) for n in shape], (1,), shape), ValueError),
        ('check_vectors: W disagrees', lambda: packing.check_vectors([ww[0], np.ones((6, 5)), ww[2]], (), shape),
         ValueError),
        ('check_vectors: a nested-list member', lambda: packing.check_vectors([ww[0].tolist()] + ww[1:], (), shape),
         TypeError),
        ('check_index: d = 0', lambda: packing.check_index([], ()), ValueError),
        ('check_index: an array', lambda: packing.check_index(np.zeros((3, 2), int), shape), TypeError,
         ('tuple(index)',)),
        ('check_index: count', lambda: packing.check_index([1, 2], shape), ValueError),
        ('check_index: a float member', lambda: packing.check_index([1.0, 2, 3], shape), ValueError),
        ('check_index: shapes (7,) and (1,)', lambda: packing.check_index(
            [np.ones(7, int), np.ones(1, int), np.ones(7, int)], shape), ValueError),
        ('check_probe_data: packed y', lambda: packing.check_probe_data(packing.pack_vectors(y), ww, ()), TypeError),
        ('check_probe_data: packed sample', lambda: packing.check_probe_data(y, P, ()), TypeError),
        ('check_probe_data: empty sample', lambda: packing.check_probe_data([], [], ()), ValueError),
        ('check_probe_data: y count', lambda: packing.check_probe_data(y[:2], ww, ()), ValueError),
        ('check_probe_data: a list mode', lambda: packing.check_probe_data([y[0].tolist()] + y[1:], ww, ()),
         TypeError),
        ('check_probe_data: stack_shape=2', lambda: packing.check_probe_data(y, ww, (), 2), TypeError),
        ('check_probe_data: stack_shape an array', lambda: packing.check_probe_data(y, ww, (), np.array([2])),
         TypeError),
        ('check_probe_data: W of 1', lambda: packing.check_probe_data([np.ones((1, n)) for n in shape], ww, ()),
         ValueError),
        ('check_apply_data: a tuple y', lambda: packing.check_apply_data(tuple(np.ones(7) for _ in range(3)), ww, ()),
         TypeError),
        ('check_apply_data: packed sample', lambda: packing.check_apply_data(np.ones(7), P, ()), TypeError),
        ('check_entries_data: packed index', lambda: packing.check_entries_data(
            np.ones(2), np.zeros((3, 2), int)), TypeError, ('tuple(index)',)),
        ('check_entries_data: empty index', lambda: packing.check_entries_data(np.ones(()), ()), ValueError),
        ('check_probe_full_weight: K axis', lambda: packing.check_probe_full_weight(
            [np.ones((1, 1, n)) for n in shape], ww, ()), ValueError),
        ('check_probe_full_weight: modes disagree', lambda: packing.check_probe_full_weight(
            [np.ones((1, 4)), np.ones((7, 5)), np.ones((7, 6))], ww, ()), ValueError, ('np.broadcast_to',)),
    ]
    for row in rows:
        label, fn, exc = row[:3]
        raises('refusal: ' + label, fn, exc, must_contain=row[3] if len(row) > 3 else ())
    # the sample assumed good: a bad sample member reaching a data checker (no internal error may leak)
    bad_samples = (([1.0, 2.0, 3.0], 'a sample of Python floats'),
                   ([np.float64(1.0)] * 3, 'a sample of numpy scalars'),
                   ([FakeShape()] * 3, 'a sample of fake-shape objects'))
    for s, label in bad_samples:
        for fname, call in (('check_probe_data', lambda s=s: packing.check_probe_data([np.ones(4)] * 3, s, ())),
                            ('check_apply_data', lambda s=s: packing.check_apply_data(np.ones(()), s, ())),
                            ('check_probe_full_weight', lambda s=s: packing.check_probe_full_weight(
                                [np.ones(4)] * 3, s, ()))):
            try:
                call()
                messages.write('%-70s PASSED\n' % ('bad sample: %s, %s' % (label, fname)))
            except (TypeError, ValueError) as e:
                messages.write('%-70s %s: %s\n' % ('bad sample: %s, %s' % (label, fname), type(e).__name__, e))
            except Exception as e:                  # noqa: BLE001
                check('bad sample: %s to %s raises a TypeError or a ValueError' % (label, fname), False,
                      '%s: %s' % (type(e).__name__, e))


# ---------------------------------------------------------------------------------------------------- neither form

def _gen():
    yield np.ones(4)


def part_neither():
    shape = (4, 5, 6)
    ww = [np.ones((7, n)) for n in shape]
    P = packing.pack_vectors(ww)
    objects = (('a generator', _gen), ('None', lambda: None), ('an int', lambda: 3), ('a float', lambda: 3.0),
               ('a numpy scalar', lambda: np.float64(1.0)), ('a str', lambda: 'abc'), ('a dict', lambda: {0: ww[0]}),
               ('a range', lambda: range(3)), ('a set', lambda: {1, 2, 3}), ('a fake .shape', FakeShape),
               ('a PackedVectors-like', FakePacked))
    for label, make in objects:
        calls = [('form_of', lambda o: packing.form_of(o), 'form_of'),
                 ('pack_vectors', lambda o: packing.pack_vectors(o), None),
                 ('unpack_vectors', lambda o: packing.unpack_vectors(o, shape), None),
                 ('pack_index', lambda o: packing.pack_index(o), None),
                 ('unpack_index', lambda o: packing.unpack_index(o), None),
                 ('check_vectors', lambda o: packing.check_vectors(o, (), shape), None),
                 ('check_index', lambda o: packing.check_index(o, shape), None),
                 ('check_probe_data y', lambda o: packing.check_probe_data(o, ww, ()), None),
                 ('check_probe_data sample', lambda o: packing.check_probe_data(ww, o, ()), None),
                 ('check_apply_data sample', lambda o: packing.check_apply_data(np.ones(7), o, ()), None),
                 ('check_entries_data index', lambda o: packing.check_entries_data(np.ones(7), o), None),
                 ('check_probe_full_weight fw', lambda o: packing.check_probe_full_weight(o, ww, ()), None),
                 ('check_probe_full_weight sample', lambda o: packing.check_probe_full_weight(ww, o, ()), None),
                 ('check_apply_full_weight sample', lambda o: packing.check_apply_full_weight(np.ones(7), o, ()),
                  None),
                 ('check_entries_full_weight index', lambda o: packing.check_entries_full_weight(np.ones(7), o),
                  None)]
        if label not in ('an int', 'a float', 'a numpy scalar'):       # numbers are legal apply/entries data
            calls += [('check_apply_data y', lambda o: packing.check_apply_data(o, ww, ()), None),
                      ('check_entries_data y', lambda o: packing.check_entries_data(o, ([1] * 7,) * 3), None),
                      ('check_apply_full_weight fw', lambda o: packing.check_apply_full_weight(o, ww, ()), None),
                      ('check_entries_full_weight fw', lambda o: packing.check_entries_full_weight(
                          o, ([1] * 7,) * 3), None)]
        for fname, call, caller in calls:
            raises('neither: %s to %s' % (label, fname), lambda: call(make()), TypeError, caller=caller)
    check('neither: a NamedTuple is ragged', packing.form_of(np.nonzero(np.ones(3))) == 'ragged')
    check('neither: a 0-d array is packed', packing.form_of(np.zeros(())) == 'packed')
    check('neither: an empty tuple is ragged', packing.form_of(()) == 'ragged')


if __name__ == '__main__':
    for part in (part_pack, part_index, part_jax, part_numbers, part_refusals, part_neither):
        try:
            part()
        except Exception:                           # noqa: BLE001
            fails.append(part.__name__ + ' crashed')
            traceback.print_exc()
    if MSGFILE:
        with open(MSGFILE, 'w') as fh:
            fh.write(messages.getvalue())
    print('%d checks ok, %d failed' % (n_ok[0], len(fails)))
    print('RESULT:', 'PASS' if not fails else 'FAIL')
    sys.exit(1 if fails else 0)
