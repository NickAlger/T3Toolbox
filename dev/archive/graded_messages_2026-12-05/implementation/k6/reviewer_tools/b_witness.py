"""K6, build reviewer (Claude), 2026-12-04: the per-test values witness at K6's functions, for part T (and A, R).

Part T converts the call forms of the tests (a literal kind becomes the kind-first name; a kind passed as a variable
dispatches through a dict). The risk is a conversion that calls the wrong kind's function, or the wrong converter
(to_taylor <-> to_derivatives), in a test that still passes (an assertRaises, a round trip, a loop that skips a case).
This plugin records, per test node, every OUTERMOST call of a K6 function, by its OLD or its NEW name, normalized to
one canonical key, so that the same test before and after the conversion gives the same record:

    canonical = (operation, kind, order, inputs hash, result hash | RAISE <type>)
    operation: to_taylor | to_derivatives | block_norms | direction | coordinates | f_coordinates (the frontend's)
    old  derivatives_to_taylor(kind, order, jets)        -> (to_taylor, kind, order, (jets,))
    new  probe_derivatives_to_taylor(order, jets)        -> (to_taylor, 'probe', order, (jets,))
    new  entries_data_block_norms(y)                     -> (block_norms, 'entries', (), (y,))

The hash of a value: its container (tuple / list / array module / number type / None / a dataclass's fields), dtype,
shape and bytes, recursively; a jax tracer is 'T<shape,dtype>' (a traced call hashes structure only). A result also
records which of its leaves ARE input leaves (identity: `apply_rescale_coordinates` returns `y` itself). A raise is
recorded by type, its words apart (words are expected to differ between an old and a new function: reported, not
counted as a value change). Calls made from inside another K6 call (the frontend calling the backend) are not
recorded: only the test's own call.

    B6W=<prefix> PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p b_witness [-n 2]
    python3 b_witness.py compare <prefixA> <prefixB> [-v]

Records: <prefix>.<worker>.jsonl, one line per node: {"node": ..., "calls": [[canonical..., name, words], ...]}.
compare classes each node: SAME (identical call lists, names included), SAME-VALUES (the same values through other
names, raise words equal once the called name is read as <f>: a right conversion), REORDERED (the same multiset),
WORDS (the same values, raise words differ), DIFFER (a value, a kind, an operation or a call count differs: read each), ONLY-A / ONLY-B (a node
with K6 calls on one side only, or absent).
"""
import collections
import dataclasses
import functools
import glob
import hashlib
import json
import os
import sys
import threading

_OPS_OLD = {                        # old name -> (operation, the number of leading (kind, order) args)
    'derivatives_to_taylor': 'to_taylor',
    'taylor_to_derivatives': 'to_derivatives',
    'data_block_norms': 'block_norms',
    'rescale_direction': 'direction',
    'rescale_coordinates': 'coordinates',
}
_OPS_NEW = {}
for _kind in ('probe', 'apply'):
    for _old, _op in _OPS_OLD.items():
        _OPS_NEW['%s_%s' % (_kind, _old)] = (_op, _kind)
_OPS_NEW['entries_data_block_norms'] = ('block_norms', 'entries')

_state = threading.local()
_calls = []


def _h(v, inputs=None, path='r'):
    """A hash string of a value (recursive); `inputs`: {id(leaf): path} of the call's inputs, for identity flags."""
    tag = ''
    if inputs is not None and id(v) in inputs and not isinstance(v, (int, float, str, type(None), bool)):
        tag = '=IN[%s]' % inputs[id(v)]
    if isinstance(v, (tuple, list)):
        return '%s(%s)%s' % ('T' if isinstance(v, tuple) else 'L',
                             ','.join(_h(e, inputs, '%s.%d' % (path, i)) for i, e in enumerate(v)), tag)
    if v is None or isinstance(v, (bool, int, float, complex, str)):
        return '%s:%r' % (type(v).__name__, v)
    mod = type(v).__module__.split('.')[0]
    if hasattr(v, 'shape') and hasattr(v, 'dtype'):
        try:
            import numpy as np
            if mod in ('jax', 'jaxlib'):
                try:
                    a = np.asarray(v)
                except Exception:                                  # noqa: BLE001 -- a tracer
                    return 'Tr<%s,%s>%s' % (tuple(v.shape), v.dtype, tag)
            else:
                a = np.asarray(v)
            if a.dtype == object:
                return 'obj<%s>%s' % (a.shape, tag)
            digest = hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
            return '%s<%s,%s,%s>%s' % ('J' if mod in ('jax', 'jaxlib') else type(v).__name__, a.shape, a.dtype, digest,
                                       tag)
        except Exception as e:                                     # noqa: BLE001
            return '?%s' % type(e).__name__
    if dataclasses.is_dataclass(v):
        return '%s{%s}%s' % (type(v).__name__, ','.join(
            '%s=%s' % (f.name, _h(getattr(v, f.name), inputs, path + '.' + f.name)) for f in dataclasses.fields(v)),
            tag)
    if callable(v):
        return 'fn:%s' % getattr(v, '__name__', type(v).__name__)
    return '%s:?' % type(v).__name__


def _leaf_ids(v, path, out):
    if isinstance(v, (tuple, list)):
        for i, e in enumerate(v):
            _leaf_ids(e, '%s.%d' % (path, i), out)
    out.setdefault(id(v), path)
    return out


def _canonical(fn, name, args, kwargs):
    """(operation, kind, order, rest-args) of a call by an old or a new name: the arguments bound to the function's
    signature (positional and keyword alike), in the signature's order, `kind` and `order` taken out."""
    import inspect
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        named = list(bound.arguments.items())
    except TypeError:                                              # a wrong call: recorded as given (it raises)
        named = [('a%d' % i, a) for i, a in enumerate(args)] + sorted(kwargs.items())
    d = dict(named)
    if name in _OPS_OLD:
        op, kind, order = _OPS_OLD[name], d.pop('kind', None), d.pop('order', None)
    else:
        (op, kind), order = _OPS_NEW[name], d.pop('order', ())
    rest = [v for k, v in named if k in d]
    return op, kind, order, rest, None


def _wrap(fn, name, frontend):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        depth = getattr(_state, 'depth', 0)
        if depth:
            return fn(*args, **kwargs)
        _state.depth = 1
        try:
            op, kind, order, rest, _ = _canonical(fn, name, args, dict(kwargs))
            if frontend:
                op = 'f_' + op
            inputs = {}
            for i, a in enumerate(rest):
                _leaf_ids(a, 'a%d' % i, inputs)
            key_in = '%s|%s|%s|%s' % (op, kind, _h(order), ';'.join(_h(a) for a in rest))
            try:
                out = fn(*args, **kwargs)
            except Exception as e:                                 # noqa: BLE001 -- recorded, then raised again
                _calls.append([key_in, 'RAISE %s' % type(e).__name__, name, ' '.join(str(e).split())[:400]])
                raise
            _calls.append([key_in, _h(out, inputs), name, ''])
            return out
        finally:
            _state.depth = 0
    wrapper.__b6w__ = True
    return wrapper


def _install():
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.fitting as fitting
    targets = {}                                                   # id(function object) -> wrapper
    for mod in (jets, prep):
        for name in list(_OPS_OLD) + list(_OPS_NEW):
            fn = getattr(mod, name, None)
            if fn is not None and not getattr(fn, '__b6w__', False):
                targets[id(fn)] = (fn, _wrap(fn, name, False))
    for name in ('rescale_coordinates', 'probe_rescale_coordinates', 'apply_rescale_coordinates'):
        fn = getattr(fitting, name, None)                          # the frontend's own (not the backend's re-export)
        if fn is not None and id(fn) not in targets and getattr(fn, '__module__', '') == 't3toolbox.fitting':
            targets[id(fn)] = (fn, _wrap(fn, name, True))
    n = 0
    for modname, mod in list(sys.modules.items()):
        if not modname.startswith('t3toolbox') or mod is None:
            continue
        for attr, value in list(vars(mod).items()):
            if id(value) in targets and targets[id(value)][0] is value:
                setattr(mod, attr, targets[id(value)][1])
                n += 1
    return n


def _out_path():
    prefix = os.environ.get('B6W')
    if not prefix:
        return None
    return '%s.%s.jsonl' % (prefix, os.environ.get('PYTEST_XDIST_WORKER', 'main'))


def pytest_configure(config):
    n = _install()
    path = _out_path()
    if path and os.path.exists(path):
        os.remove(path)
    sys.stderr.write('b_witness: %d bindings wrapped\n' % n)


def pytest_runtest_setup(item):
    del _calls[:]


def pytest_runtest_teardown(item):
    path = _out_path()
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps({'node': item.nodeid, 'calls': list(_calls)}) + '\n')
    del _calls[:]


# ------------------------------------------------------------------------------------------------- compare


def _load(prefix):
    out = {}
    for path in sorted(glob.glob(prefix + '.*.jsonl')):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out[r['node']] = r['calls']
    return out


def compare(pa, pb, verbose=False):
    A, B = _load(pa), _load(pb)
    classes = collections.defaultdict(list)
    for node in sorted(set(A) | set(B)):
        a, b = A.get(node), B.get(node)
        if not a and not b:
            classes['NONE'].append(node)
            continue
        if not a or not b:
            classes['ONLY-A' if a else 'ONLY-B'].append((node, len(a or b), len(b or []) if a else len(a or [])))
            continue
        va, vb = [c[:2] for c in a], [c[:2] for c in b]
        if a == b:
            classes['SAME'].append(node)
        elif va == vb:
            words = [(x[2], x[3], y[2], y[3]) for x, y in zip(a, b)
                     if x[3].replace(x[2], '<f>') != y[3].replace(y[2], '<f>')]
            classes['WORDS' if words else 'SAME-VALUES'].append((node, words[:2]))
        elif sorted(map(tuple, va)) == sorted(map(tuple, vb)):
            classes['REORDERED'].append((node, len(va)))
        else:
            ca, cb = collections.Counter(map(tuple, va)), collections.Counter(map(tuple, vb))
            gone, come = ca - cb, cb - ca
            classes['DIFFER'].append((node, len(va), len(vb), sorted(gone)[:2], sorted(come)[:2]))
    for cls in ('DIFFER', 'ONLY-A', 'ONLY-B', 'REORDERED', 'WORDS', 'SAME-VALUES', 'SAME', 'NONE'):
        items = classes.get(cls, [])
        print('== %s: %d' % (cls, len(items)))
        if cls in ('SAME', 'NONE', 'SAME-VALUES') and not verbose:
            continue
        for it in items:
            if cls == 'DIFFER':
                node, na, nb, gone, come = it
                print('   %s  calls %d -> %d' % (node, na, nb))
                for g in gone:
                    print('      - %s' % ' => '.join(x[:300] for x in g))
                for c in come:
                    print('      + %s' % ' => '.join(x[:300] for x in c))
            else:
                print('   %s' % (it,))
    n_calls = sum(len(v) for v in A.values()), sum(len(v) for v in B.values())
    print('calls recorded: A %d, B %d; nodes with calls: A %d, B %d'
          % (n_calls[0], n_calls[1], sum(1 for v in A.values() if v), sum(1 for v in B.values() if v)))


def names(prefix):
    """Which names the recorded calls went through (old or new), per node file."""
    A = _load(prefix)
    c = collections.Counter()
    for node, calls in A.items():
        for x in calls:
            c[(node.split('::')[0], x[2])] += 1
    for (f, n), v in sorted(c.items()):
        print('%-55s %-32s %d' % (f, n, v))


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3], '-v' in sys.argv)
    elif sys.argv[1] == 'names':
        names(sys.argv[2])
    else:
        print(__doc__)
