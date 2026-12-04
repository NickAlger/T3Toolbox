"""K6 part T's value witness: a pytest plugin (``-p k6T_witness``, this folder on PYTHONPATH) that wraps today's five
kind-switched functions and their kind-first successors (backend and frontend) and records, per test node, every
call: a canonical name (today's ``f(kind, ...)`` as ``<kind>_f``; the frontend's own functions with a ``frontend:``
prefix), a hash of the arguments without the kind (container types, array module, dtype, shape, bytes), and a hash
of the result (likewise; a raise as its exception type). A tracer is recorded by its shape and dtype.

Run each test file once on part A's tree and once on part T's, then ``python k6T_witness.py compare A.jsonl T.jsonl``:
per node, the two sequences of records must be equal. A call converted to the wrong kind's function changes the
canonical name (and, mostly, the result), so it shows as a difference; a call left on today's form on both sides
shows as equal records under today's name (``kind`` kept in the name).

The global RNGs are seeded per node id (``random`` and ``numpy.random``), the same on both trees.
"""
import functools
import hashlib
import json
import os
import random
import sys
import zlib

import numpy as np

OUT = os.environ.get('K6T_WITNESS_OUT')
_current = ['<collection>']
_records = {}

OLD = {'jets': ('derivatives_to_taylor', 'taylor_to_derivatives'),
       'data_preparation': ('data_block_norms', 'rescale_direction', 'rescale_coordinates')}
NEW = {'jets': ('probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
                'apply_taylor_to_derivatives'),
       'data_preparation': ('probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',
                            'probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates',
                            'apply_rescale_coordinates')}
FRONT_OLD = ('rescale_coordinates',)
FRONT_NEW = ('probe_rescale_coordinates', 'apply_rescale_coordinates')


def _leaf(x):
    try:
        import jax
        if isinstance(x, jax.core.Tracer):
            return ['tracer', list(np.shape(x)), str(x.dtype)]
        if isinstance(x, jax.Array):
            a = np.asarray(x)
            return ['jax', str(a.dtype), list(a.shape), hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()]
    except ImportError:
        pass
    if isinstance(x, (np.ndarray, np.generic)):
        a = np.asarray(x)
        if a.dtype == object:
            return ['object-array', list(a.shape), [_h(v) for v in a.ravel()]]
        return ['numpy', type(x).__name__, str(a.dtype), list(a.shape),
                hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()]
    if x is None or isinstance(x, (bool, int, float, complex, str)):
        return [type(x).__name__, repr(x)]
    if hasattr(x, 'array') and hasattr(x, 'unpack'):                      # a PackedVectors
        return [type(x).__name__, _h(x.array), repr(getattr(x, 'mode_sizes', None))]
    return ['other', type(x).__name__]


def _h(x):
    if isinstance(x, (tuple, list)):
        return [type(x).__name__, [_h(v) for v in x]]
    return _leaf(x)


def _digest(x):
    return hashlib.sha1(json.dumps(_h(x)).encode()).hexdigest()[:16]


def _wrap(fn, canon_of, via):
    def wrapped(*args, **kwargs):
        name, rest = canon_of(args)
        arg_digest = _digest([list(rest), sorted(kwargs.items())])
        try:
            out = fn(*args, **kwargs)
        except BaseException as e:
            _records.setdefault(_current[0], []).append([name, arg_digest, 'raise:' + type(e).__name__, via])
            raise
        _records.setdefault(_current[0], []).append([name, arg_digest, _digest(out), via])
        return out
    return functools.update_wrapper(wrapped, fn)


def _old_canon(stem, front=False):
    def canon(args):
        kind = args[0] if args else '?'
        rest = args[1:]
        if stem == 'data_block_norms' and kind == 'entries' and len(rest) == 2 and rest[0] == ():
            rest = rest[1:]                     # entries_data_block_norms(y): the entries kind's order () dropped
        return ('frontend:' if front else '') + '%s_%s' % (kind, stem), rest
    return canon


def _new_canon(name, front=False):
    def canon(args):
        return ('frontend:' if front else '') + name, args
    return canon


def install():
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.fitting as fitting
    mods = {'jets': jets, 'data_preparation': prep}
    for key, mod in mods.items():
        for stem in OLD[key]:
            w = _wrap(getattr(mod, stem), _old_canon(stem), 'old')
            setattr(mod, stem, w)
            if stem != 'rescale_coordinates' and hasattr(fitting, stem):
                setattr(fitting, stem, w)
        for name in NEW[key]:
            w = _wrap(getattr(mod, name), _new_canon(name), 'new')
            setattr(mod, name, w)
            if name not in FRONT_NEW and hasattr(fitting, name):
                setattr(fitting, name, w)
    for stem in FRONT_OLD:
        setattr(fitting, stem, _wrap(getattr(fitting, stem), _old_canon(stem, front=True), 'old'))
    for name in FRONT_NEW:
        setattr(fitting, name, _wrap(getattr(fitting, name), _new_canon(name, front=True), 'new'))


install()


def pytest_runtest_setup(item):
    _current[0] = item.nodeid
    seed = zlib.crc32(item.nodeid.encode())
    random.seed(seed)
    np.random.seed(seed)


def pytest_runtest_teardown(item, nextitem):
    _current[0] = '<between>'


def pytest_sessionfinish(session, exitstatus):
    if OUT:
        with open(OUT, 'w') as f:
            for node in sorted(_records):
                f.write(json.dumps([node, _records[node]]) + '\n')


def compare(a_path, b_path):
    load = lambda p: {node: recs for node, recs in (json.loads(line) for line in open(p))}
    a, b = load(a_path), load(b_path)
    same = differ = 0
    via = {}
    for node in sorted(set(a) | set(b)):
        for x, y in zip(a.get(node) or [], b.get(node) or []):
            via[(x[3], y[3])] = via.get((x[3], y[3]), 0) + 1
        ra = [r[:3] for r in a.get(node) or []] if node in a else None
        rb = [r[:3] for r in b.get(node) or []] if node in b else None
        if ra == rb:
            same += 1
            continue
        differ += 1
        print('DIFFER', node, 'records', len(ra or []), len(rb or []))
        for i, (x, y) in enumerate(zip(ra or [], rb or [])):
            if x != y:
                print('   first difference at', i, x, y)
                break
    calls = sum(len(r) for r in a.values())
    names = {}
    for recs in b.values():
        for name, _, _, _ in recs:
            names[name] = names.get(name, 0) + 1
    print('nodes: %d same, %d differ; calls recorded (A) %d, (T) %d' % (same, differ, calls,
                                                                       sum(len(r) for r in b.values())))
    print('calls by canonical name on T:', json.dumps(dict(sorted(names.items()))))
    print('calls by (A, T) function: ' + ', '.join('%s->%s %d' % (k[0], k[1], n) for k, n in sorted(via.items())))
    return differ


if __name__ == '__main__' and len(sys.argv) == 4 and sys.argv[1] == 'compare':
    sys.exit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
