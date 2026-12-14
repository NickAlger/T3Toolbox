"""K6's battery: each kind-first function against the function it replaces, on the same ragged inputs, bitwise.

Usage (PYTHONPATH = the tree under test; numpy, plus jax eager and under jit):

    python -B battery.py inprocess              # a tree with both names (part A): old and new called side by side
    python -B battery.py save FILE              # a tree with the old names (the base): records every old result
    python -B battery.py compare FILE           # a tree with the new names (part A, R, the build): new against FILE

A case is one call: the old function with its kind (`derivatives_to_taylor('probe', order, jets)`) and the new one
without (`probe_derivatives_to_taylor(order, jets)`), on inputs regenerated from a seed per case, so that `save` and
`compare` see the same arrays. Compared, leaf by leaf: the container (tuple, list, array, number), the array module
(numpy or jax), the dtype, the shape and the bytes (`tobytes`, so a signed zero or a nan pattern counts); and whether
each output leaf IS the input it came from (`is`), where today's function returns an input as it is. The entries
kind's converters have no successor (the entries kind has no jets): recorded apart, as "the data as given".
"""
import itertools
import pickle
import sys

import numpy as np

import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.jets as jets
import t3toolbox.fitting as fitting

try:
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', False)
except ImportError:                                                      # pragma: no cover
    jax = jnp = None

SHAPES = {1: (4,), 3: (4, 5, 6)}
ORDERS = ((), (1,), (3,), (1, 2), (2, 0))
STACKS = (((7,), ()), ((), ()), ((2, 3), ()), ((7,), (2,)))             # (W, the stacks after W: [K] + C)
DTYPES = ('float64', 'float32', 'int64')


def F_of(order):
    return tuple(n + 1 for n in order)


def arrays(rng, kind, order, W, X, shape, dtype, container):
    """Data of the type of z: probe one array per mode F+W+X+(Ni,) in `container`; apply one array F+W+X."""
    def one(s):
        a = rng.standard_normal(s) * 3
        return a.astype(dtype) if dtype != 'int64' else np.rint(a).astype(np.int64)
    if kind == 'probe':
        return container(one(F_of(order) + W + X + (N,)) for N in shape)
    return one(F_of(order) + W + X)


def input_jets(rng, order, W, shape, sizes, dtype, container):
    """Input jets of jet sizes per mode `sizes` (F_in_i), W + (Ni,) after them."""
    return container(rng.standard_normal(tuple(s) + W + (N,)).astype(dtype) for s, N in zip(sizes, shape))


def jaxify(tree):
    """Every numpy array of a nest of tuples and lists on jax; the kind, the order and Python numbers as they are."""
    if isinstance(tree, np.ndarray):
        return jnp.asarray(tree)
    if isinstance(tree, (tuple, list)):
        return type(tree)(jaxify(v) for v in tree)
    return tree


def cases():
    """(label, old (name, args), new (module, name, args), inputs whose identity is tracked)."""
    out = []
    seed = 0
    for d, shape in SHAPES.items():
        for order, (W, X), dtype in itertools.product(ORDERS, STACKS, DTYPES):
            for kind in ('probe', 'apply'):
                for container in ((list, tuple) if kind == 'probe' else (list,)):
                    seed += 1
                    rng = np.random.default_rng(seed)
                    y = arrays(rng, kind, order, W, X, shape, dtype, container)
                    tag = '%s d=%d order=%s W=%s X=%s %s %s' % (kind, d, order, W, X, dtype, container.__name__)
                    for old, new in (('derivatives_to_taylor', '%s_derivatives_to_taylor' % kind),
                                     ('taylor_to_derivatives', '%s_taylor_to_derivatives' % kind)):
                        out.append((old + ' ' + tag, ('jets', old, (kind, order, y)), ('jets', new, (order, y)), y))
                    out.append(('data_block_norms ' + tag, ('prep', 'data_block_norms', (kind, order, y)),
                                ('prep', '%s_data_block_norms' % kind, (order, y)), y))
                    if dtype == 'int64':
                        continue
                    # the rescalings: input jets of the box F, of a line (2,)*m, and of sizes of their own per mode
                    m = len(order)
                    for sizes_label, sizes in (('F', [F_of(order)] * d), ('line', [(2,) * m] * d),
                                               ('mixed', [tuple(1 + (i + j) % 3 for j in range(m)) for i in range(d)])):
                        sample = input_jets(rng, order, W, shape, sizes, dtype, container if kind == 'probe' else list)
                        scales = [10.0 ** rng.uniform(-1, 1, size=N) for N in shape]
                        if container is tuple:
                            scales = tuple(scales)
                        t2 = tag + ' sample=' + sizes_label
                        out.append(('rescale_coordinates ' + t2, ('prep', 'rescale_coordinates', (kind, order, sample, y, scales)),
                                    ('prep', '%s_rescale_coordinates' % kind, (order, sample, y, scales)), (sample, y)))
                        out.append(('fitting.rescale_coordinates ' + t2,
                                    ('fitting', 'rescale_coordinates', (kind, order, sample, y, scales)),
                                    ('fitting', '%s_rescale_coordinates' % kind, (order, sample, y, scales)), (sample, y)))
                        if m:
                            for length in (2.0, np.asarray(0.5), (3.0,) * m, np.linspace(0.5, 2.0, m)):
                                out.append(('rescale_direction %s length=%r' % (t2, length),
                                            ('prep', 'rescale_direction', (kind, order, sample, y, length)),
                                            ('prep', '%s_rescale_direction' % kind, (order, sample, y, length)),
                                            (sample, y)))
        # K1's functions whose readers or body part R rewrites (the same name before and after): legal inputs only
        for order, (W, X), dtype in itertools.product(ORDERS, STACKS[:2], ('float64', 'float32')):
            for kind in ('probe', 'apply'):
                seed += 1
                rng = np.random.default_rng(seed)
                y = arrays(rng, kind, order, W, X, shape, dtype, list)
                v = arrays(rng, kind, order, W, X, shape, dtype, list)
                lead = (d,) if kind == 'probe' else ()
                block = 0.5 + rng.random(lead + F_of(order))
                tag = '%s d=%d order=%s W=%s X=%s %s' % (kind, d, order, W, X, dtype)
                name = 'prepare_%s_derivative_data' % kind
                for label, args in (('', (order, y)), (' block', (order, y, block)), (' block validation', (order, y, block, v))):
                    out.append((name + label + ' ' + tag, ('jets', name, args), ('jets', name, args), (y, v)))
                for stem in ('data_metric', 'jet_to_dual_jet', 'dual_jet_to_jet'):
                    name = '%s_%s' % (kind, stem)
                    args = (order, y, block, None, 2.0) if stem == 'data_metric' else (order, y, block, None)
                    out.append((name + ' ' + tag, ('jets', name, args), ('jets', name, args), y))
                ww0 = [rng.standard_normal(W + (N,)).astype(dtype) for N in shape]
                pp0 = [rng.standard_normal(W + (N,)).astype(dtype) for N in shape]
                out.append(('affine_jet ' + tag, ('jets', 'affine_jet', (ww0, pp0)), ('jets', 'affine_jet', (ww0, pp0)), ww0))
        # the entries kind's block norms (the old converters' entries branch has no successor: recorded apart)
        for W, X in STACKS:
            for dtype in DTYPES:
                seed += 1
                rng = np.random.default_rng(seed)
                y = arrays(rng, 'apply', (), W, X, shape, dtype, list)
                out.append(('data_block_norms entries d=%d W=%s X=%s %s' % (d, W, X, dtype),
                            ('prep', 'data_block_norms', ('entries', (), y)),
                            ('prep', 'entries_data_block_norms', (y,)), y))
    return out


def jax_cases(base):
    """A subset on jax: every function at the jet shapes (2,) and (1, 2), float32, eager and under jit (the arrays
    traced, the order and the kind static)."""
    out = []
    for label, old, new, tracked in base:
        if ('float32' in label and ' d=3 ' in label and ('order=(1, 2)' in label or 'order=(3,)' in label)
                and 'W=(7,) X=()' in label and 'sample=mixed' not in label and "length=array(0.5)" not in label):
            j_old = (old[0], old[1], jaxify(old[2]))
            j_new = (new[0], new[1], jaxify(new[2]))
            out.append(('jax ' + label, j_old, j_new, None))
            out.append(('jit ' + label, ('jit',) + j_old[:2] + (j_old[2],), ('jit',) + j_new[:2] + (j_new[2],), None))
    return out


MODULES = {'jets': jets, 'prep': prep, 'fitting': fitting}


def call(spec):
    if spec[0] == 'jit':
        _, mod, name, args = spec
        fn = getattr(MODULES[mod], name)
        is_static = lambda a: isinstance(a, (str, float)) or (
            isinstance(a, tuple) and all(isinstance(v, (int, float)) for v in a))   # the kind, the order, a length
        dynamic = [i for i, a in enumerate(args) if not is_static(a)]

        def f(*dyn):
            full = list(args)
            for i, v in zip(dynamic, dyn):
                full[i] = v
            return fn(*full)
        return jax.jit(f)(*[args[i] for i in dynamic])
    mod, name, args = spec
    return getattr(MODULES[mod], name)(*args)


def leaves(out, tracked):
    """The leaves of a result with their container path, and for each whether it IS a tracked input leaf."""
    flat_in = []

    def walk_in(v):
        if isinstance(v, (tuple, list)):
            for u in v:
                walk_in(u)
        else:
            flat_in.append(v)
    if tracked is not None:
        walk_in(tracked)
    rows = []

    def walk(v, path):
        if isinstance(v, (tuple, list)):
            rows.append((path, type(v).__name__, len(v)))
            for k, u in enumerate(v):
                walk(u, path + (k,))
        elif v is None:                                                     # (an object array's bytes are an address)
            rows.append((path, 'None'))
        else:
            module = 'jax' if (jax is not None and isinstance(v, jax.Array)) else type(v).__module__.split('.')[0]
            a = np.asarray(v)
            rows.append((path, type(v).__name__, module, str(a.dtype), a.shape, a.tobytes(),
                         any(v is u for u in flat_in)))
    walk(out, ())
    return rows


def run(base):
    results = {}
    for label, old, new, tracked in base:
        for which, spec in (('old', old), ('new', new)):
            try:
                results[(label, which)] = ('ok', leaves(call(spec), tracked))
            except Exception as e:                                         # noqa: BLE001
                results[(label, which)] = ('raise', type(e).__name__, str(e))
    return results


def report(pairs):
    n = bad = 0
    for label, a, b in pairs:
        n += 1
        if a != b:
            bad += 1
            print('DIFFERS:', label)
            print('   old:', str(a)[:300])
            print('   new:', str(b)[:300])
    print('%d cases compared, %d differ' % (n, bad))
    return bad


def main():
    mode = sys.argv[1]
    base = cases()
    allc = base + (jax_cases(base) if jax is not None else [])
    print('# battery %s: %d cases (%d numpy, %d jax)' % (mode, len(allc), len(base), len(allc) - len(base)))
    assert len({label for label, _, _, _ in allc}) == len(allc), 'two cases share a label'
    if mode == 'inprocess':
        r = run(allc)
        bad = report([(label, r[(label, 'old')], r[(label, 'new')]) for label, _, _, _ in allc])
        raised = sum(1 for k, v in r.items() if v[0] == 'raise')
        print('calls that raised (old or new): %d' % raised)
        for k, v in r.items():
            if v[0] == 'raise':
                print('  RAISED', k, v[1:])
        # the entries kind's converters: no successor; the old ones return the data as given
        y = np.arange(7.0)
        for name in ('derivatives_to_taylor', 'taylor_to_derivatives'):
            out = getattr(jets, name)('entries', (), y)
            print('entries %s: the data as given: %s' % (name, out is y))
        sys.exit(1 if bad else 0)
    if mode == 'save':
        r = {label: v for (label, which), v in run([(l, o, o, t) for l, o, _, t in allc]).items() if which == 'old'}
        pickle.dump(r, open(sys.argv[2], 'wb'))
        print('saved %d results' % len(r))
    if mode == 'compare':
        saved = pickle.load(open(sys.argv[2], 'rb'))
        r = {label: v for (label, which), v in run([(l, n, n, t) for l, _, n, t in allc]).items() if which == 'new'}
        sys.exit(1 if report([(label, saved[label], r[label]) for label, _, _, _ in allc]) else 0)


if __name__ == '__main__':
    main()
