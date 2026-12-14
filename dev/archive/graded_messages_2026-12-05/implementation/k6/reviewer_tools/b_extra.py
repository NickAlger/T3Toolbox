"""K6, build reviewer (Claude), 2026-12-04: bar (2) of part A on inputs the designer's battery may not have.

    PYTHONPATH=<tree with both names: part A> python -B b_extra.py [--x64]

Each case calls today's kind-switched function and the kind-first one on the SAME objects and compares, leaf by
leaf: the container (tuple / list / array / number), the array module, the dtype, the shape, the bytes (`tobytes`)
and whether a result leaf IS an input leaf. The inputs the battery (k6/battery.py) does not have, or has only in part:
an empty stack (W = (0,), and W = (3, 0)); jet shapes with zeros and three variables ((0,), (0, 0), (1, 0, 2)); one
mode (d = 1) of size 1; float16, complex128 and int32 data; mixed precisions (float32 data with float64 scales or
lengths, and the reverse); a length as an int, a numpy scalar, a 0-d array, a list per variable, a jax 0-d array; jax
float32 eager and under `jit` (every array traced, the frontend included), and with `--x64` jax float64. Also the
shape each docstring states: the block norms' shapes ((d,)+F, F, ()), and every other result in the input's shapes.
Prints one line per difference and a total; exit 1 on any difference.
"""
import itertools
import sys

import numpy as np

X64 = '--x64' in sys.argv
try:
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', X64)
except ImportError:                                                     # pragma: no cover
    jax = jnp = None

import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.jets as jets
import t3toolbox.fitting as fitting

ORDERS = [(), (0,), (2,), (0, 0), (1, 0, 2)]
STACKS = [(0,), (3, 0), (2,)]
SHAPES = [(1,), (3, 2)]
DTYPES = ['float64', 'float32', 'float16', 'complex128', 'int32']
F_of = lambda order: tuple(n + 1 for n in order)                       # noqa: E731

n_cases = n_diff = n_raised = 0
raised = []
problems = []


def leaves(v, out):
    if isinstance(v, (tuple, list)):
        out.append(('C', type(v).__name__, len(v)))
        for e in v:
            leaves(e, out)
    else:
        out.append(v)
    return out


def describe(v, inputs):
    out = []
    for leaf in leaves(v, []):
        if isinstance(leaf, tuple) and leaf and leaf[0] == 'C':
            out.append(leaf)
            continue
        is_in = any(leaf is i for i in inputs)
        if hasattr(leaf, 'dtype'):
            mod = type(leaf).__module__.split('.')[0]
            a = np.asarray(leaf)
            out.append((mod, str(a.dtype), a.shape, a.tobytes(), is_in))
        else:
            out.append((type(leaf).__name__, repr(leaf), is_in))
    return out


class Raised(tuple):
    def __new__(cls, *a):
        return tuple.__new__(cls, a)


def check(label, old, new, inputs, shape_claim=None):
    """Run both; compare; `shape_claim(result)` -> None or a message."""
    global n_cases, n_diff, n_raised
    n_cases += 1
    a = b = None
    try:
        a = old()
    except Exception as e:                                             # noqa: BLE001
        a = Raised(type(e).__name__, '')
    try:
        b = new()
    except Exception as e:                                             # noqa: BLE001
        b = Raised(type(e).__name__, str(e)[:200])
    if isinstance(a, Raised) or isinstance(b, Raised):
        if not (isinstance(a, Raised) and isinstance(b, Raised)):
            n_diff += 1
            problems.append('%s: old %s, new %s' % (label, a if isinstance(a, Raised) else 'ran',
                                                    b if isinstance(b, Raised) else 'ran'))
        else:
            n_raised += 1
            raised.append('%s: both raise %s / %s' % (label, a[0], b))
        return
    da, db = describe(a, inputs), describe(b, inputs)
    if da != db:
        n_diff += 1
        problems.append('%s: differ (%d vs %d leaves); first %s' % (
            label, len(da), len(db), next(((x[:3], y[:3]) for x, y in zip(da, db) if x != y), None)))
    if shape_claim is not None:
        msg = shape_claim(b)
        if msg:
            n_diff += 1
            problems.append('%s: shape claim: %s' % (label, msg))


def make(rng, shape, dtype):
    a = rng.standard_normal(shape)
    if dtype.startswith('complex'):
        a = a + 1j * rng.standard_normal(shape)
    if dtype.startswith('int'):
        a = np.round(4 * a)
    return a.astype(dtype)


def numpy_cases():
    rng = np.random.default_rng(6)
    for order, W, shape, dtype, cont in itertools.product(ORDERS, STACKS, SHAPES, DTYPES, ('tuple', 'list')):
        F = F_of(order)
        C = tuple if cont == 'tuple' else list
        yp = C(make(rng, F + W + (N,), dtype) for N in shape)
        ya = make(rng, F + W, dtype)
        tag = 'o=%s W=%s d=%d %s %s' % (order, W, len(shape), dtype, cont)
        for stem, mod in (('derivatives_to_taylor', jets), ('taylor_to_derivatives', jets)):
            check('%s probe %s' % (stem, tag), lambda: getattr(mod, stem)('probe', order, yp),
                  lambda: getattr(mod, 'probe_' + stem)(order, yp), list(yp),
                  lambda r: None if [np.shape(x) for x in r] == [np.shape(x) for x in yp] else 'shapes')
            if cont == 'tuple':
                check('%s apply %s' % (stem, tag), lambda: getattr(mod, stem)('apply', order, ya),
                      lambda: getattr(mod, 'apply_' + stem)(order, ya), [ya],
                      lambda r: None if np.shape(r) == np.shape(ya) else 'shape')
        check('norms probe %s' % tag, lambda: prep.data_block_norms('probe', order, yp),
              lambda: prep.probe_data_block_norms(order, yp), list(yp),
              lambda r: None if np.shape(r) == (len(shape),) + F else 'shape %s' % (np.shape(r),))
        if cont == 'tuple':
            check('norms apply %s' % tag, lambda: prep.data_block_norms('apply', order, ya),
                  lambda: prep.apply_data_block_norms(order, ya), [ya],
                  lambda r: None if np.shape(r) == F else 'shape %s' % (np.shape(r),))
            if order == ():
                ye = make(rng, W, dtype)
                check('norms entries %s' % tag, lambda: prep.data_block_norms('entries', (), ye),
                      lambda: prep.entries_data_block_norms(ye), [ye],
                      lambda r: None if np.shape(r) == () else 'shape %s' % (np.shape(r),))
        if dtype in ('float16', 'complex128'):
            continue
        # the rescalings: a sample of input jets of their own sizes per mode
        Fin = [tuple(n + 1 + i for n in order) for i in range(len(shape))]
        ww = C(make(rng, Fin[i] + W + (N,), dtype) for i, N in enumerate(shape))
        sc = C((10.0 ** rng.uniform(-1, 1, N)).astype('float32' if dtype == 'float64' else 'float64') for N in shape)
        if order:
            m = len(order)
            for length in (2, np.float32(0.5), np.asarray(3.0), [2.0] * m, tuple(range(2, 2 + m)),
                           np.arange(2.0, 2.0 + m)):
                lt = '%s len=%s' % (tag, type(length).__name__)
                check('direction probe %s' % lt, lambda: prep.rescale_direction('probe', order, ww, yp, length),
                      lambda: prep.probe_rescale_direction(order, ww, yp, length), list(ww) + list(yp))
                if cont == 'tuple':
                    check('direction apply %s' % lt, lambda: prep.rescale_direction('apply', order, ww, ya, length),
                          lambda: prep.apply_rescale_direction(order, ww, ya, length), list(ww) + [ya])
        for front, mod in (('backend', prep), ('frontend', fitting)):
            check('coordinates %s probe %s' % (front, tag),
                  lambda: mod.rescale_coordinates('probe', order, ww, yp, sc),
                  lambda: mod.probe_rescale_coordinates(order, ww, yp, sc), list(ww) + list(yp) + list(sc))
            if cont == 'tuple':
                check('coordinates %s apply %s' % (front, tag),
                      lambda: mod.rescale_coordinates('apply', order, ww, ya, sc),
                      lambda: mod.apply_rescale_coordinates(order, ww, ya, sc), list(ww) + [ya] + list(sc))


def jax_cases():
    if jnp is None:
        return
    rng = np.random.default_rng(7)
    for order, W, shape in itertools.product(ORDERS, [(0,), (2,)], SHAPES):
        F = F_of(order)
        yp = tuple(jnp.asarray(rng.standard_normal(F + W + (N,))) for N in shape)
        ya = jnp.asarray(rng.standard_normal(F + W))
        ww = tuple(jnp.asarray(rng.standard_normal(F + W + (N,))) for N in shape)
        sc = tuple(jnp.asarray(10.0 ** rng.uniform(-1, 1, N)) for N in shape)
        tag = 'jax o=%s W=%s d=%d' % (order, W, len(shape))
        pairs = [
            ('to_taylor probe', lambda o, y: jets.derivatives_to_taylor('probe', o, y),
             lambda o, y: jets.probe_derivatives_to_taylor(o, y), (yp,)),
            ('to_taylor apply', lambda o, y: jets.derivatives_to_taylor('apply', o, y),
             lambda o, y: jets.apply_derivatives_to_taylor(o, y), (ya,)),
            ('to_derivatives probe', lambda o, y: jets.taylor_to_derivatives('probe', o, y),
             lambda o, y: jets.probe_taylor_to_derivatives(o, y), (yp,)),
            ('to_derivatives apply', lambda o, y: jets.taylor_to_derivatives('apply', o, y),
             lambda o, y: jets.apply_taylor_to_derivatives(o, y), (ya,)),
            ('norms probe', lambda o, y: prep.data_block_norms('probe', o, y),
             lambda o, y: prep.probe_data_block_norms(o, y), (yp,)),
            ('norms apply', lambda o, y: prep.data_block_norms('apply', o, y),
             lambda o, y: prep.apply_data_block_norms(o, y), (ya,)),
            ('coordinates probe', lambda o, w, y, s: prep.rescale_coordinates('probe', o, w, y, s),
             lambda o, w, y, s: prep.probe_rescale_coordinates(o, w, y, s), (ww, yp, sc)),
            ('coordinates apply', lambda o, w, y, s: prep.rescale_coordinates('apply', o, w, y, s),
             lambda o, w, y, s: prep.apply_rescale_coordinates(o, w, y, s), (ww, ya, sc)),
            ('f-coordinates probe', lambda o, w, y, s: fitting.rescale_coordinates('probe', o, w, y, s),
             lambda o, w, y, s: fitting.probe_rescale_coordinates(o, w, y, s), (ww, yp, sc)),
            ('f-coordinates apply', lambda o, w, y, s: fitting.rescale_coordinates('apply', o, w, y, s),
             lambda o, w, y, s: fitting.apply_rescale_coordinates(o, w, y, s), (ww, ya, sc)),
        ]
        if order:
            L = jnp.asarray(2.5)
            pairs += [
                ('direction probe', lambda o, w, y, l: prep.rescale_direction('probe', o, w, y, l),
                 lambda o, w, y, l: prep.probe_rescale_direction(o, w, y, l), (ww, yp, L)),
                ('direction apply', lambda o, w, y, l: prep.rescale_direction('apply', o, w, y, l),
                 lambda o, w, y, l: prep.apply_rescale_direction(o, w, y, l), (ww, ya, L)),
            ]
        for name, old, new, args in pairs:
            flat_in = [a for x in args for a in (x if isinstance(x, tuple) else (x,))]
            check('%s eager %s' % (name, tag), lambda: old(order, *args), lambda: new(order, *args), flat_in)
            jo = jax.jit(lambda *a, _f=old: _f(order, *a))
            jn = jax.jit(lambda *a, _f=new: _f(order, *a))
            check('%s jit %s' % (name, tag), lambda: jo(*args), lambda: jn(*args), [])
        if order == ():
            ye = jnp.asarray(rng.standard_normal(W))
            check('norms entries eager %s' % tag, lambda: prep.data_block_norms('entries', (), ye),
                  lambda: prep.entries_data_block_norms(ye), [ye])
            check('norms entries jit %s' % tag, lambda: jax.jit(lambda y: prep.data_block_norms('entries', (), y))(ye),
                  lambda: jax.jit(prep.entries_data_block_norms)(ye), [])


if __name__ == '__main__':
    numpy_cases()
    jax_cases()
    for p in problems:
        print(p)
    for r in raised[:20]:
        print(r)
    print('b_extra (x64=%s): %d cases, %d differ, %d both raise' % (X64, n_cases, n_diff, n_raised))
    sys.exit(1 if n_diff else 0)
