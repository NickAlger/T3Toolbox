#!/usr/bin/env python3
"""K2 reviewer: K2's packers and unpackers against my own dense loops, and the refusals they owe.

    PYTHONPATH=<tree> python -B k2_packers_dense.py [--api new|old] [--jax] [--verbose]

--api new (default): t3toolbox.backend.packing.{form_of, pack_vectors, unpack_vectors, pack_index, unpack_index}
                     with the plan's §3.1 signatures (edit NEW below if the design renames anything).
--api old:           ut3_operations.pack_vectors / unpack_vectors (today's), to validate the loops; the rows the old
                     functions are not expected to meet (refusals, index, form_of) are reported, not judged.

The loops never call a numpy function that broadcasts: every packed slot is written from an explicit np.ndindex walk
over each member, and every padded slot is checked to be exactly +0 (np.signbit false). What is checked:
  pack      values bitwise; padding (the edge beyond N_i, and the jet slots beyond F_in_i) exactly +0; the shape
            (d,)+F_in_max+lead+(N,); the dtype numpy's promotion of the members' (or the design's rule); jax in -> jax out
  unpack    unpack(pack(v)) == v bitwise (len_P = 0) or v zero-extended on its jet axes (len_P > 0, the plan's §1.1);
            the members' shapes lead+(N_i,); a width of 0
  canonical pack(unpack(P, sizes), N) has zero padding although P's padding held junk (1e3, inf, nan)
  index     pack_index(tuple of d int arrays of one W) == np.stack, int dtype kept; unpack_index inverts it;
            members given as Python ints (W = ()) and as lists
  refusals  each a (label, call, expected exception type) row: the plan's (N too small, members that disagree) and the
            ones today's functions get wrong silently (unpack with too few widths, a width above N, a negative width;
            d = 0; a single array given to a packer, a tuple to an unpacker; len_P out of range; non-integral N;
            an index member of float or bool dtype; index members whose W differ, 1 against 3 included)
  form_of   every container the plan's K2 test list names (tuple, list, numpy and jax arrays of any rank, a tracer under
            jit, a generator, Python and numpy scalars, None, a dict, an object with .array and .mode_sizes / .shape)
Exit 1 on a failed check.
"""
import itertools
import sys

import numpy as np

API = sys.argv[sys.argv.index('--api') + 1] if '--api' in sys.argv else 'new'
USE_JAX = '--jax' in sys.argv
VERBOSE = '--verbose' in sys.argv
FAIL = []
N_CHECKS = [0]


def check(cond, what):
    N_CHECKS[0] += 1
    if not cond:
        FAIL.append(what)
        print('FAIL:', what)
    elif VERBOSE:
        print('ok  :', what)


def load():
    if API == 'old':
        import t3toolbox.backend.ut3_operations as uo
        return dict(pack=uo.pack_vectors, unpack=uo.unpack_vectors, pack_index=None, unpack_index=None, form_of=None)
    import t3toolbox.backend.packing as P
    return dict(pack=P.pack_vectors, unpack=P.unpack_vectors, pack_index=P.pack_index, unpack_index=P.unpack_index,
                form_of=P.form_of)


def dense_pack(vectors, N, len_P):
    d = len(vectors)
    F = tuple(max(np.shape(v)[j] for v in vectors) for j in range(len_P))
    lead = tuple(np.shape(vectors[0])[len_P:-1])
    dtype = np.result_type(*[np.asarray(v).dtype for v in vectors])
    out = np.zeros((d,) + F + lead + (N,), dtype=dtype)
    written = np.zeros(out.shape, dtype=bool)
    for i, v in enumerate(vectors):
        v = np.asarray(v)
        for idx in np.ndindex(*v.shape):
            out[(i,) + idx] = v[idx]
            written[(i,) + idx] = True
    return out, written


def members(rng, d, len_P, lead, widths, dtype, jet_sizes=None):
    out = []
    for i in range(d):
        js = tuple(jet_sizes[i]) if jet_sizes is not None else (2,) * len_P
        a = rng.standard_normal(js + lead + (widths[i],))
        if np.issubdtype(dtype, np.integer):
            a = np.round(10 * a)
        out.append(a.astype(dtype))
    return out


def run_pack(f):
    rng = np.random.default_rng(7)
    xp = None
    if USE_JAX:
        import jax.numpy as jnp
        xp = jnp
    for d, widths in ((1, (5,)), (2, (4, 4)), (3, (4, 5, 6)), (4, (3, 1, 6, 2)), (3, (4, 0, 6))):
        for lead in ((), (3,), (2, 3), (0,), (1, 3)):
            for len_P, jets in ((0, None), (1, [(2,), (1,), (3,), (2,)][:d]), (2, [(2, 1), (1, 3), (2, 2), (1, 1)][:d])):
                for N in (None, max(widths) + 2):
                    for dtype in (np.float64, np.float32, np.int64, np.complex128):
                        vs = members(rng, d, len_P, lead, widths, dtype, jets)
                        if xp is not None:
                            vs = [xp.asarray(v) for v in vs]
                        tag = 'd=%d widths=%s lead=%s len_P=%d N=%s %s%s' % (d, widths, lead, len_P, N,
                                                                         np.dtype(dtype).name, ' jax' if xp else '')
                        Nn = max(widths) if N is None else N
                        try:
                            got = f['pack'](vs, N, len_P) if N is not None else f['pack'](vs, len_P=len_P)
                        except Exception as exc:
                            check(False, 'pack raised on a good input: %s: %s: %s' % (tag, type(exc).__name__, exc))
                            continue
                        exp, written = dense_pack([np.asarray(v) for v in vs], Nn, len_P)
                        g = np.asarray(got)
                        check(g.shape == exp.shape, 'pack shape %s: %s vs %s' % (tag, g.shape, exp.shape))
                        if g.shape != exp.shape:
                            continue
                        if xp is None:
                            check(g.dtype == exp.dtype, 'pack dtype %s: %s vs %s' % (tag, g.dtype, exp.dtype))
                            check(np.array_equal(g, exp), 'pack values bitwise %s' % tag)
                        else:
                            check(type(got).__module__.startswith('jax'), 'jax in, jax out %s' % tag)
                            check(np.array_equal(g[written], np.asarray(exp, dtype=g.dtype)[written]),
                                  'pack values %s' % tag)
                        pad = g[~written]
                        check(np.all(pad == 0) and not np.any(np.signbit(np.real(pad))),
                              'pack padding exactly +0 %s' % tag)
                        # unpack
                        un = f['unpack'](got, widths)
                        check(isinstance(un, tuple) and len(un) == d, 'unpack returns a tuple of d %s' % tag)
                        for i, (u, v) in enumerate(zip(un, vs)):
                            v = np.asarray(v)
                            if len_P == 0:
                                check(np.shape(u) == v.shape and np.array_equal(np.asarray(u), v),
                                      'unpack(pack(v))[%d] == v %s' % (i, tag))
                            else:
                                ext = np.zeros(exp.shape[1:1 + len_P] + v.shape[len_P:], v.dtype)
                                ext[tuple(slice(0, s) for s in v.shape)] = v
                                check(np.shape(u) == ext.shape and np.array_equal(np.asarray(u), ext),
                                      'unpack(pack(v))[%d] == v zero-extended on its jet axes %s' % (i, tag))
                        # canonical out, from junk padding
                        if xp is None and np.issubdtype(exp.dtype, np.floating):
                            for junk in (1e3, np.inf, np.nan):
                                P = np.array(exp)
                                P[..., Nn:] = junk                         # nothing beyond N here; junk the edges:
                                for i, w in enumerate(widths):
                                    P[i, ..., w:] = junk
                                re = f['pack'](f['unpack'](P, widths), Nn, 0) if len_P == 0 else None
                                if re is not None:
                                    tail = np.concatenate([np.ravel(np.asarray(re)[i, ..., w:]) for i, w in
                                                           enumerate(widths)])
                                    check(np.all(tail == 0), 'pack(unpack(P)) canonical with junk %r %s' % (junk, tag))


def run_refusals(f):
    rng = np.random.default_rng(3)
    ww = [rng.standard_normal((3, n)) for n in (4, 5, 6)]
    P = np.asarray(f['pack'](ww, 7, 0))
    rows = [
        ('pack: N below the largest width', lambda: f['pack'](ww, 5, 0), 'ValueError'),
        ('pack: N = 0', lambda: f['pack'](ww, 0, 0), 'ValueError'),
        ('pack: N a float', lambda: f['pack'](ww, 6.0, 0), 'TypeError'),
        ('pack: N a numpy integer (accepted)', lambda: f['pack'](ww, np.int64(7), 0), 'ACCEPT'),
        ('pack: d = 0', lambda: f['pack']([], None, 0), 'ValueError'),
        ('pack: members whose W differ', lambda: f['pack']([ww[0], ww[1][:2], ww[2]], None, 0), 'ValueError'),
        ('pack: W of 1 against 3 (no broadcasting)', lambda: f['pack']([ww[0], ww[1][:1], ww[2]], None, 0),
         'ValueError'),
        ('pack: members of different rank', lambda: f['pack']([ww[0], ww[1][0], ww[2]], None, 0), 'ValueError'),
        ('pack: a single (packed) array', lambda: f['pack'](P, None, 0), 'TypeError'),
        ('pack: a generator', lambda: f['pack']((w for w in ww), None, 0), 'TypeError'),
        ('pack: a member that is a list', lambda: f['pack']([w.tolist() for w in ww], None, 0), 'TypeError'),
        ('pack: a 0-d member', lambda: f['pack']([np.float64(1.0)] * 3, None, 0), 'ValueError'),
        ('pack: len_P beyond the members\' axes', lambda: f['pack'](ww, None, 2), 'ValueError'),
        ('pack: len_P negative', lambda: f['pack'](ww, None, -1), 'ValueError'),
        ('unpack: fewer widths than d', lambda: f['unpack'](P, (4, 5)), 'ValueError'),
        ('unpack: more widths than d', lambda: f['unpack'](P, (4, 5, 6, 7)), 'ValueError'),
        ('unpack: a width above N', lambda: f['unpack'](P, (4, 5, 9)), 'ValueError'),
        ('unpack: a negative width', lambda: f['unpack'](P, (4, -1, 6)), 'ValueError'),
        ('unpack: a width of 0 (accepted)', lambda: f['unpack'](P, (4, 0, 6)), 'ACCEPT'),
        ('unpack: a tuple given', lambda: f['unpack'](tuple(ww), (4, 5, 6)), 'TypeError'),
        ('unpack: a 1-d array (no edge after the modes)', lambda: f['unpack'](np.zeros(3), (1, 1, 1)), 'ValueError'),
    ]
    if f['pack_index'] is not None:
        idx = [rng.integers(0, n, size=(7,)) for n in (4, 5, 6)]
        rows += [
            ('pack_index: d int arrays of one W (accepted)', lambda: f['pack_index'](tuple(idx)), 'ACCEPT'),
            ('pack_index: a list of Python ints, W = () (accepted)', lambda: f['pack_index']([1, 2, 3]), 'ACCEPT'),
            ('pack_index: a list of lists (accepted)', lambda: f['pack_index']([list(i) for i in idx]), 'ACCEPT'),
            ('pack_index: W differ', lambda: f['pack_index']((idx[0], idx[1][:3], idx[2])), 'ValueError'),
            ('pack_index: W of 1 against 7 (no broadcasting)', lambda: f['pack_index']((idx[0], idx[1][:1], idx[2])),
             'ValueError'),
            ('pack_index: a float member', lambda: f['pack_index']((idx[0], idx[1].astype(float), idx[2])),
             'ValueError'),
            ('pack_index: a bool member', lambda: f['pack_index']((idx[0], idx[1] > 2, idx[2])), 'ValueError'),
            ('pack_index: d = 0', lambda: f['pack_index'](()), 'ValueError'),
            ('pack_index: one (d,)+W array', lambda: f['pack_index'](np.stack(idx)), 'TypeError'),
            ('unpack_index: a tuple given', lambda: f['unpack_index'](tuple(idx)), 'TypeError'),
            ('unpack_index: a 0-d array', lambda: f['unpack_index'](np.asarray(3)), 'ValueError'),
        ]
    for label, fn, expected in rows:
        try:
            fn()
            got = 'ACCEPT'
        except (ValueError, TypeError) as exc:
            got = type(exc).__name__
        except Exception as exc:
            got = 'CRASH:%s' % type(exc).__name__
        if API == 'old':
            print('%-55s old: %s (the design owes %s)' % (label, got, expected))
        else:
            check(got == expected, 'refusal %s: expected %s, got %s' % (label, expected, got))
    if f['pack_index'] is not None:
        idx = tuple(rng.integers(0, n, size=(2, 3)).astype(np.int32) for n in (4, 5, 6))
        got = f['pack_index'](idx)
        check(np.array_equal(np.asarray(got), np.stack(idx)) and np.asarray(got).dtype == np.int32,
              'pack_index == stack, int32 kept')
        back = f['unpack_index'](got)
        check(isinstance(back, tuple) and len(back) == 3 and all(np.array_equal(np.asarray(b), i)
                                                                for b, i in zip(back, idx)), 'unpack_index inverts')
        g = np.asarray(f['pack_index']((1, 2, 3)))
        check(g.shape == (3,) and np.issubdtype(g.dtype, np.integer), 'pack_index of Python ints: (d,), int')


def run_form_of(f):
    if f['form_of'] is None:
        return
    class Packed:                       # a stand-in for the frontend's PackedVectors
        def __init__(self, a):
            self.array, self.mode_sizes = a, (4, 5, 6)
    class Shaped:                       # the critic's E5 object: .shape is not the array's
        def __init__(self, a):
            self.array, self.shape = a, (4, 5, 6)
    rows = [((np.zeros(3),), 'ragged'), ([np.zeros(3)], 'ragged'), ((), 'ragged'), ([], 'ragged'),
            (np.zeros(()), 'packed'), (np.zeros(3), 'packed'), (np.zeros((3, 4, 5)), 'packed'),
            ((w for w in [1]), 'TypeError'), (1.0, 'TypeError'), (3, 'TypeError'), (np.float64(1.0), 'TypeError'),
            (None, 'TypeError'), ({0: np.zeros(3)}, 'TypeError'), (Packed(np.zeros((3, 6))), 'TypeError'),
            (Shaped(np.zeros((3, 6))), 'TypeError'), ('abc', 'TypeError'), (range(3), 'TypeError')]
    try:
        import jax
        import jax.numpy as jnp
        rows.append((jnp.zeros((3, 4)), 'packed'))
        rows.append((jnp.zeros(()), 'packed'))
        traced = jax.jit(lambda a: jnp.zeros(()) if f['form_of'](a) == 'packed' else jnp.ones(()))(jnp.zeros(3))
        check(float(traced) == 0.0, 'form_of: a tracer under jit is packed')
        traced = jax.jit(lambda a, b: jnp.zeros(()) if f['form_of']((a, b)) == 'ragged' else jnp.ones(()))(
            jnp.zeros(3), jnp.zeros(4))
        check(float(traced) == 0.0, 'form_of: a tuple of tracers under jit is ragged (no np.shape of the container)')
    except ImportError:
        pass
    for value, expected in rows:
        try:
            got = f['form_of'](value)
        except TypeError:
            got = 'TypeError'
        except Exception as exc:
            got = 'CRASH:%s' % type(exc).__name__
        check(got == expected, 'form_of(%s): expected %s, got %s' % (type(value).__name__, expected, got))


def main():
    f = load()
    run_pack(f)
    run_refusals(f)
    run_form_of(f)
    print('%d checks, %d failed' % (N_CHECKS[0], len(FAIL)))
    print('RESULT:', 'PASS' if not FAIL else 'FAIL (%d)' % len(FAIL))
    return not FAIL


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
